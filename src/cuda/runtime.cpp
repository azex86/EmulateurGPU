// gpuemu — libcudart.so.12 / libcudart.so.13 émulées : API runtime CUDA
//
// Ce fichier est compilé deux fois : GPUEMU_CUDART_MAJOR=12 (ABI CUDA 12.x) et
// GPUEMU_CUDART_MAJOR=13 (ABI CUDA 13.x : cudaDeviceProp réorganisée,
// __cudaGetKernel/__cudaLaunchKernel, cudaStreamGetCaptureInfo à 7 arguments...).
//
// Comme le vrai runtime, cette bibliothèque s'appuie sur l'API driver
// (libcuda.so.1, ici celle de gpuemu) : contexte primaire par appareil,
// enregistrement des fatbins par le code hôte généré par le compilateur
// (__cudaRegisterFatBinary/__cudaRegisterFunction...), chargement paresseux des
// modules et lancement via cuLaunchKernel.
#include <atomic>
#include <map>
#include <dlfcn.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda.h"
#include "cuda_runtime_api.h"

// Points d'entrée privés de libcuda (gpuemu)
extern "C" CUresult gpuemu_enqueue(CUstream s, void (*fn)(void*), void* data, void (*dtor)(void*));
extern "C" CUresult gpuemu_graph_keep(CUgraph g, void (*release)(void*), void* arg);
extern "C" CUresult cuStreamBeginCaptureToGraph(CUstream h, CUgraph g, const CUgraphNode* deps, const void* edges, size_t n,
                                                CUstreamCaptureMode mode);
extern "C" CUresult cuGraphAddChildGraphNode(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, CUgraph child);
extern "C" CUresult cuGraphNodeGetDependencies(CUgraphNode h, CUgraphNode* deps, size_t* nd);
#include "cudart13.h"
#include "gpuemu/common.h"

using namespace gpuemu;

#define API GPUEMU_EXPORT

namespace {

#ifndef GPUEMU_CUDART_MAJOR
#define GPUEMU_CUDART_MAJOR 12
#endif
constexpr int kRuntimeVersion = GPUEMU_CUDART_MAJOR >= 13 ? 13020 : 12080;

// ---------------------------------------------------------------------------
// État
// ---------------------------------------------------------------------------
constexpr uint32_t kKernelMagic = 0x4b524e4c, kLibMagic = 0x4c494252;

struct FatbinReg {
  uint32_t magic = kLibMagic;
  const void* image = nullptr;
  std::string owned;           // copie de l'image (bibliothèques chargées par cudaLibraryLoadData)
  std::vector<CUmodule> mods;  // par appareil (chargement paresseux)
  bool needs_eager = false;
  std::mutex mu;
};

// Noyau indépendant de l'appareil (sert aussi de cudaKernel_t)
struct FuncReg {
  uint32_t magic = kKernelMagic;
  FatbinReg* fb = nullptr;
  std::string name;
  std::vector<CUfunction> fns;  // par appareil
};

struct VarReg {
  FatbinReg* fb = nullptr;
  std::string name;
  size_t size = 0;
  bool managed = false;
  void** managed_ptr = nullptr;
};

struct Runtime {
  std::mutex mu;
  std::vector<std::unique_ptr<FatbinReg>> fatbins;
  std::unordered_map<const void*, std::unique_ptr<FuncReg>> funcs;  // fonction hôte -> enregistrement
  std::unordered_map<const void*, std::unique_ptr<VarReg>> vars;    // variable hôte -> enregistrement
  std::unordered_map<const void*, std::unique_ptr<FuncReg>> handles; // poignées cudaKernel_t (bibliothèques)
  std::unordered_map<const void*, FuncReg*> kptr;                    // toute poignée de noyau valide
  std::unordered_map<const void*, std::unique_ptr<FatbinReg>> libs;   // cudaLibrary_t
  std::vector<CUcontext> primary;                                   // contexte primaire par appareil
  int ndev = -1;
  CUresult init_res = CUDA_SUCCESS;
  std::once_flag init_once;
  unsigned dev_flags = 0;
};

Runtime& R() {
  static Runtime* r = new Runtime();
  return *r;
}

thread_local int t_dev = 0;
thread_local cudaError_t t_last = cudaSuccess;

struct CallCfg {
  dim3 grid, block;
  size_t shmem;
  void* stream;
};
thread_local gpuemu::TlsBox<std::vector<CallCfg>> t_cfg_box;
thread_local gpuemu::TlsBox<std::vector<uint8_t>> t_args_box;  // API de lancement historique
#define t_cfg (t_cfg_box.get())
#define t_args (t_args_box.get())

cudaError_t to_rt(CUresult r) {
  switch (r) {
    case CUDA_SUCCESS: return cudaSuccess;
    case CUDA_ERROR_INVALID_CONTEXT: return cudaErrorDeviceUninitialized;
    case CUDA_ERROR_NOT_FOUND: return cudaErrorSymbolNotFound;
    case CUDA_ERROR_INVALID_HANDLE: return cudaErrorInvalidResourceHandle;
    case CUDA_ERROR_NO_BINARY_FOR_GPU: return cudaErrorNoKernelImageForDevice;
    default: return (cudaError_t)(int)r;  // les autres codes coïncident
  }
}

cudaError_t ret(cudaError_t e) {
  if (e != cudaSuccess) t_last = e;
  return e;
}
cudaError_t retc(CUresult r) { return ret(to_rt(r)); }

cudaError_t rt_init() {
  Runtime& rt = R();
  std::call_once(rt.init_once, [&] {
    rt.init_res = cuInit(0);
    int n = 0;
    if (rt.init_res == CUDA_SUCCESS) cuDeviceGetCount(&n);
    rt.ndev = n;
    rt.primary.assign((size_t)n, nullptr);
  });
  if (rt.init_res == CUDA_ERROR_NO_DEVICE) return cudaErrorNoDevice;
  if (rt.init_res != CUDA_SUCCESS) return cudaErrorInsufficientDriver;
  return cudaSuccess;
}

// Rend le contexte primaire de l'appareil courant actif sur ce thread
cudaError_t rt_ctx() {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return e;
  Runtime& rt = R();
  int dev = t_dev;
  if (dev < 0 || dev >= rt.ndev) return cudaErrorInvalidDevice;
  CUcontext c;
  {
    std::lock_guard<std::mutex> lk(rt.mu);
    c = rt.primary[(size_t)dev];
    if (!c) {
      CUresult r = cuDevicePrimaryCtxRetain(&c, dev);
      if (r != CUDA_SUCCESS) return to_rt(r);
      if (rt.dev_flags) cuDevicePrimaryCtxSetFlags_v2(dev, rt.dev_flags);
      rt.primary[(size_t)dev] = c;
    }
  }
  CUcontext cur = nullptr;
  cuCtxGetCurrent(&cur);
  if (cur != c) cuCtxSetCurrent(c);
  return cudaSuccess;
}

#define ENTER()                                     \
  do {                                              \
    cudaError_t _e = rt_ctx();                      \
    if (_e != cudaSuccess) return ret(_e);          \
  } while (0)

CUmodule module_for(FatbinReg* fb, int dev, cudaError_t* err) {
  std::lock_guard<std::mutex> lk(fb->mu);
  if (fb->mods.size() <= (size_t)dev) fb->mods.resize((size_t)dev + 1, nullptr);
  if (!fb->mods[(size_t)dev]) {
    CUmodule m = nullptr;
    CUresult r = cuModuleLoadData(&m, fb->image);
    if (r != CUDA_SUCCESS) {
      if (err) *err = r == CUDA_ERROR_NO_BINARY_FOR_GPU ? cudaErrorNoKernelImageForDevice : to_rt(r);
      return nullptr;
    }
    fb->mods[(size_t)dev] = m;
  }
  return fb->mods[(size_t)dev];
}

// Retrouve l'enregistrement d'un noyau à partir d'une fonction hôte ou d'une poignée cudaKernel_t
FuncReg* find_kernel(const void* p) {
  Runtime& rt = R();
  std::lock_guard<std::mutex> lk(rt.mu);
  auto it = rt.funcs.find(p);
  if (it != rt.funcs.end()) return it->second.get();
  auto h = rt.kptr.find(p);
  if (h != rt.kptr.end()) return h->second;
  return nullptr;
}

cudaError_t func_for_reg(FuncReg* fr, CUfunction* out);

cudaError_t func_for(const void* hostFun, CUfunction* out) {
  FuncReg* fr = find_kernel(hostFun);
  if (!fr) return cudaErrorInvalidDeviceFunction;
  return func_for_reg(fr, out);
}

cudaError_t func_for_reg(FuncReg* fr, CUfunction* out) {
  int dev = t_dev;
  {
    std::lock_guard<std::mutex> lk(fr->fb->mu);
    if (fr->fns.size() > (size_t)dev && fr->fns[(size_t)dev]) {
      *out = fr->fns[(size_t)dev];
      return cudaSuccess;
    }
  }
  cudaError_t e = cudaSuccess;
  CUmodule m = module_for(fr->fb, dev, &e);
  if (!m) return e;
  CUfunction f = nullptr;
  CUresult r = cuModuleGetFunction(&f, m, fr->name.c_str());
  if (r != CUDA_SUCCESS) return cudaErrorInvalidDeviceFunction;
  std::lock_guard<std::mutex> lk(fr->fb->mu);
  if (fr->fns.size() <= (size_t)dev) fr->fns.resize((size_t)dev + 1, nullptr);
  fr->fns[(size_t)dev] = f;
  *out = f;
  return cudaSuccess;
}

cudaError_t var_for(const void* hostVar, CUdeviceptr* dptr, size_t* size) {
  Runtime& rt = R();
  VarReg* vr;
  {
    std::lock_guard<std::mutex> lk(rt.mu);
    auto it = rt.vars.find(hostVar);
    if (it == rt.vars.end()) return cudaErrorInvalidSymbol;
    vr = it->second.get();
  }
  cudaError_t e = cudaSuccess;
  CUmodule m = module_for(vr->fb, t_dev, &e);
  if (!m) return e;
  CUresult r = cuModuleGetGlobal_v2(dptr, size, m, vr->name.c_str());
  return r == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidSymbol;
}

CUstream cs(cudaStream_t s) { return (CUstream)s; }

// Opération hôte copiée (copie 2D/3D, memset 3D...) : exécutée sur le flux ou enregistrée en capture
template <class F>
cudaError_t enqueue(cudaStream_t s, F f) {
  auto* data = new F(std::move(f));
  CUresult r = gpuemu_enqueue(cs(s), [](void* d) { (*(F*)d)(); }, data, [](void* d) { delete (F*)d; });
  return r == CUDA_SUCCESS ? cudaSuccess : ret(to_rt(r));
}

}  // namespace

extern "C" {

// ===========================================================================
// Enregistrement par le code hôte généré (nvcc / clang)
// ===========================================================================
API void** __cudaRegisterFatBinary(void* fatCubin) {
  auto fb = std::make_unique<FatbinReg>();
  fb->image = fatCubin;
  void** h = (void**)fb.get();
  std::lock_guard<std::mutex> lk(R().mu);
  R().fatbins.push_back(std::move(fb));
  return h;
}

API void __cudaRegisterFatBinaryEnd(void** handle) {
  auto* fb = (FatbinReg*)handle;
  if (!fb || !fb->needs_eager) return;
  // Variables managées : le module doit être chargé pour fournir leur adresse
  if (rt_ctx() != cudaSuccess) return;
  cudaError_t e;
  if (!module_for(fb, t_dev, &e)) return;
  std::lock_guard<std::mutex> lk(R().mu);
  for (auto& kv : R().vars) {
    VarReg* v = kv.second.get();
    if (v->fb != fb || !v->managed || !v->managed_ptr) continue;
    CUdeviceptr p = 0;
    size_t sz = 0;
    if (cuModuleGetGlobal_v2(&p, &sz, fb->mods[(size_t)t_dev], v->name.c_str()) == CUDA_SUCCESS) {
      // La variable managée est représentée par un pointeur vers sa zone de stockage
      *v->managed_ptr = (void*)(uintptr_t)p;
    }
  }
}

API void __cudaUnregisterFatBinary(void** handle) {
  // Les modules restent chargés jusqu'à la fin du processus (ordre de destruction incertain)
}

API void __cudaRegisterFunction(void** handle, const char* hostFun, char* deviceFun, const char* deviceName,
                                int thread_limit, uint3* tid, uint3* bid, dim3* bDim, dim3* gDim, int* wSize) {
  auto fr = std::make_unique<FuncReg>();
  fr->fb = (FatbinReg*)handle;
  fr->name = deviceFun ? deviceFun : deviceName;
  std::lock_guard<std::mutex> lk(R().mu);
  R().kptr[fr.get()] = fr.get();
  R().funcs[(const void*)hostFun] = std::move(fr);
}

API void __cudaRegisterVar(void** handle, char* hostVar, char* deviceAddress, const char* deviceName, int ext,
                           size_t size, int constant, int global) {
  auto vr = std::make_unique<VarReg>();
  vr->fb = (FatbinReg*)handle;
  vr->name = deviceAddress ? deviceAddress : deviceName;
  vr->size = size;
  std::lock_guard<std::mutex> lk(R().mu);
  R().vars[(const void*)hostVar] = std::move(vr);
}

API void __cudaRegisterManagedVar(void** handle, void** hostVarPtrAddress, char* deviceAddress, const char* deviceName,
                                  int ext, size_t size, int constant, int global) {
  auto vr = std::make_unique<VarReg>();
  vr->fb = (FatbinReg*)handle;
  vr->name = deviceAddress ? deviceAddress : deviceName;
  vr->size = size;
  vr->managed = true;
  vr->managed_ptr = hostVarPtrAddress;
  ((FatbinReg*)handle)->needs_eager = true;
  std::lock_guard<std::mutex> lk(R().mu);
  R().vars[(const void*)hostVarPtrAddress] = std::move(vr);
}

API void __cudaRegisterTexture(void** handle, const void* hostVar, const void** deviceAddress, const char* deviceName,
                               int dim, int norm, int ext) {
  GE_DEBUG("cudart", "texture « %s » enregistrée (non supportée)", deviceName ? deviceName : "?");
}

API void __cudaRegisterSurface(void** handle, const void* hostVar, const void** deviceAddress, const char* deviceName,
                               int dim, int ext) {}

API char __cudaInitModule(void** handle) { return 1; }

API unsigned __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shmem, void* stream) {
  t_cfg.push_back({grid, block, shmem, stream});
  return 0;
}

API cudaError_t __cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* shmem, void* stream) {
  if (t_cfg.empty()) return cudaErrorMissingConfiguration;
  CallCfg c = t_cfg.back();
  t_cfg.pop_back();
  if (grid) *grid = c.grid;
  if (block) *block = c.block;
  if (shmem) *shmem = c.shmem;
  if (stream) *(void**)stream = c.stream;
  return cudaSuccess;
}

// ===========================================================================
// Erreurs et versions
// ===========================================================================
API cudaError_t cudaGetLastError(void) {
  cudaError_t e = t_last;
  t_last = cudaSuccess;
  return e;
}
API cudaError_t cudaPeekAtLastError(void) { return t_last; }

API const char* cudaGetErrorName(cudaError_t e) {
  switch (e) {
#define N(x) case x: return #x;
    N(cudaSuccess) N(cudaErrorInvalidValue) N(cudaErrorMemoryAllocation) N(cudaErrorInitializationError)
    N(cudaErrorCudartUnloading) N(cudaErrorInvalidConfiguration) N(cudaErrorInvalidPitchValue) N(cudaErrorInvalidSymbol)
    N(cudaErrorInvalidHostPointer) N(cudaErrorInvalidDevicePointer) N(cudaErrorInvalidTexture)
    N(cudaErrorInvalidMemcpyDirection) N(cudaErrorInsufficientDriver) N(cudaErrorCallRequiresNewerDriver)
    N(cudaErrorMissingConfiguration) N(cudaErrorInvalidDeviceFunction) N(cudaErrorNoDevice) N(cudaErrorInvalidDevice)
    N(cudaErrorStartupFailure) N(cudaErrorInvalidKernelImage) N(cudaErrorDeviceUninitialized)
    N(cudaErrorNoKernelImageForDevice) N(cudaErrorUnsupportedLimit) N(cudaErrorPeerAccessUnsupported)
    N(cudaErrorInvalidPtx) N(cudaErrorInvalidSource) N(cudaErrorFileNotFound) N(cudaErrorInvalidResourceHandle)
    N(cudaErrorIllegalState) N(cudaErrorSymbolNotFound) N(cudaErrorNotReady) N(cudaErrorIllegalAddress)
    N(cudaErrorLaunchOutOfResources) N(cudaErrorLaunchTimeout) N(cudaErrorPeerAccessAlreadyEnabled)
    N(cudaErrorPeerAccessNotEnabled) N(cudaErrorContextIsDestroyed) N(cudaErrorAssert)
    N(cudaErrorHostMemoryAlreadyRegistered) N(cudaErrorHostMemoryNotRegistered) N(cudaErrorIllegalInstruction)
    N(cudaErrorMisalignedAddress) N(cudaErrorLaunchFailure) N(cudaErrorCooperativeLaunchTooLarge)
    N(cudaErrorNotPermitted) N(cudaErrorNotSupported) N(cudaErrorStreamCaptureUnsupported) N(cudaErrorUnknown)
#undef N
    default: return "unrecognized error code";
  }
}

API const char* cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInitializationError: return "initialization error";
    case cudaErrorCudartUnloading: return "driver shutting down";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument";
    case cudaErrorInvalidPitchValue: return "invalid pitch argument";
    case cudaErrorInvalidSymbol: return "invalid device symbol";
    case cudaErrorInvalidHostPointer: return "invalid host pointer";
    case cudaErrorInvalidDevicePointer: return "invalid device pointer";
    case cudaErrorInvalidMemcpyDirection: return "invalid copy direction for memcpy";
    case cudaErrorInsufficientDriver: return "CUDA driver version is insufficient for CUDA runtime version";
    case cudaErrorMissingConfiguration: return "__global__ function call is not configured";
    case cudaErrorInvalidDeviceFunction: return "invalid device function";
    case cudaErrorNoDevice: return "no CUDA-capable device is detected";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
    case cudaErrorInvalidKernelImage: return "device kernel image is invalid";
    case cudaErrorDeviceUninitialized: return "invalid device context";
    case cudaErrorNoKernelImageForDevice: return "no kernel image is available for execution on the device";
    case cudaErrorInvalidPtx: return "a PTX JIT compilation failed";
    case cudaErrorInvalidResourceHandle: return "invalid resource handle";
    case cudaErrorSymbolNotFound: return "named symbol not found";
    case cudaErrorNotReady: return "device not ready";
    case cudaErrorIllegalAddress: return "an illegal memory access was encountered";
    case cudaErrorMisalignedAddress: return "misaligned address";
    case cudaErrorLaunchOutOfResources: return "too many resources requested for launch";
    case cudaErrorLaunchTimeout: return "the launch timed out and was terminated";
    case cudaErrorAssert: return "device-side assert triggered";
    case cudaErrorIllegalInstruction: return "an illegal instruction was encountered";
    case cudaErrorLaunchFailure: return "unspecified launch failure";
    case cudaErrorNotSupported: return "operation not supported";
    case cudaErrorNotPermitted: return "operation not permitted";
    case cudaErrorPeerAccessAlreadyEnabled: return "peer access is already enabled";
    case cudaErrorPeerAccessNotEnabled: return "peer access has not been enabled";
    case cudaErrorHostMemoryAlreadyRegistered: return "part or all of the requested memory range is already mapped";
    case cudaErrorHostMemoryNotRegistered: return "pointer does not correspond to a registered memory region";
    case cudaErrorStreamCaptureUnsupported: return "operation not permitted when stream is capturing";
    case cudaErrorUnknown: return "unknown error";
    default: return "unrecognized error code";
  }
}

API cudaError_t cudaDriverGetVersion(int* v) {
  if (!v) return ret(cudaErrorInvalidValue);
  if (cuDriverGetVersion(v) != CUDA_SUCCESS) *v = 0;
  return cudaSuccess;
}
API cudaError_t cudaRuntimeGetVersion(int* v) {
  if (!v) return ret(cudaErrorInvalidValue);
  *v = kRuntimeVersion;
  return cudaSuccess;
}

API cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** fp, unsigned int ver, unsigned long long flags,
                                                 enum cudaDriverEntryPointQueryResult* st) {
  if (!symbol || !fp) return ret(cudaErrorInvalidValue);
  cudaError_t e = rt_init();
  if (e != cudaSuccess && e != cudaErrorNoDevice) return ret(e);
  CUdriverProcAddressQueryResult r;
  CUresult res = cuGetProcAddress_v2(symbol, fp, (int)ver, flags, &r);
  if (st) *st = (enum cudaDriverEntryPointQueryResult)r;
  if (res != CUDA_SUCCESS && st) return cudaSuccess;
  return res == CUDA_SUCCESS ? cudaSuccess : ret(cudaErrorSymbolNotFound);
}
API cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** fp, unsigned long long flags,
                                        enum cudaDriverEntryPointQueryResult* st) {
  return cudaGetDriverEntryPointByVersion(symbol, fp, kRuntimeVersion, flags, st);
}

API cudaError_t cudaGetExportTable(const void** table, const void* id) { return ret(cudaErrorNotSupported); }

// ===========================================================================
// Appareils
// ===========================================================================
API cudaError_t cudaGetDeviceCount(int* count) {
  if (!count) return ret(cudaErrorInvalidValue);
  cudaError_t e = rt_init();
  *count = e == cudaSuccess ? R().ndev : 0;
  return ret(e);
}

API cudaError_t cudaGetDevice(int* device) {
  if (!device) return ret(cudaErrorInvalidValue);
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  *device = t_dev;
  return cudaSuccess;
}

API cudaError_t cudaSetDevice(int device) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  if (device < 0 || device >= R().ndev) return ret(cudaErrorInvalidDevice);
  t_dev = device;
  return ret(rt_ctx());
}

API cudaError_t cudaInitDevice(int device, unsigned int deviceFlags, unsigned int flags) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  if (device < 0 || device >= R().ndev) return ret(cudaErrorInvalidDevice);
  int old = t_dev;
  t_dev = device;
  e = rt_ctx();
  t_dev = old;
  rt_ctx();
  return ret(e);
}

API cudaError_t cudaSetValidDevices(int* arr, int len) { return cudaSuccess; }

API cudaError_t cudaSetDeviceFlags(unsigned int flags) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  R().dev_flags = flags & ~(unsigned)cudaDeviceMapHost;
  cuDevicePrimaryCtxSetFlags_v2(t_dev, R().dev_flags);
  return cudaSuccess;
}

API cudaError_t cudaGetDeviceFlags(unsigned int* flags) {
  if (!flags) return ret(cudaErrorInvalidValue);
  *flags = R().dev_flags | cudaDeviceMapHost;
  return cudaSuccess;
}

API cudaError_t cudaDeviceGetAttribute(int* value, enum cudaDeviceAttr attr, int device) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  if (!value) return ret(cudaErrorInvalidValue);
  if (device < 0 || device >= R().ndev) return ret(cudaErrorInvalidDevice);
  return retc(cuDeviceGetAttribute(value, (CUdevice_attribute)attr, device));
}

static int attr(CUdevice_attribute a, int dev) {
  int v = 0;
  cuDeviceGetAttribute(&v, a, dev);
  return v;
}

API cudaError_t cudaGetDeviceProperties_v2(struct cudaDeviceProp* p, int dev) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  if (!p) return ret(cudaErrorInvalidValue);
  if (dev < 0 || dev >= R().ndev) return ret(cudaErrorInvalidDevice);
  memset(p, 0, sizeof *p);
  cuDeviceGetName(p->name, sizeof p->name, dev);
  cuDeviceGetUuid((CUuuid*)&p->uuid, dev);
  size_t total = 0;
  cuDeviceTotalMem_v2(&total, dev);
  p->totalGlobalMem = total;
  p->sharedMemPerBlock = (size_t)attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, dev);
  p->regsPerBlock = attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK, dev);
  p->warpSize = attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE, dev);
  p->memPitch = (size_t)attr(CU_DEVICE_ATTRIBUTE_MAX_PITCH, dev);
  p->maxThreadsPerBlock = attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, dev);
  p->maxThreadsDim[0] = attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, dev);
  p->maxThreadsDim[1] = attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, dev);
  p->maxThreadsDim[2] = attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, dev);
  p->maxGridSize[0] = attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, dev);
  p->maxGridSize[1] = attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, dev);
  p->maxGridSize[2] = attr(CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, dev);
  p->clockRate = attr(CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
  p->totalConstMem = (size_t)attr(CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY, dev);
  p->major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  p->minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  p->textureAlignment = (size_t)attr(CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT, dev);
  p->texturePitchAlignment = (size_t)attr(CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT, dev);
  p->deviceOverlap = attr(CU_DEVICE_ATTRIBUTE_GPU_OVERLAP, dev);
  p->multiProcessorCount = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
  p->kernelExecTimeoutEnabled = attr(CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT, dev);
  p->integrated = attr(CU_DEVICE_ATTRIBUTE_INTEGRATED, dev);
  p->canMapHostMemory = attr(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, dev);
  p->computeMode = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_MODE, dev);
  p->maxTexture1D = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH, dev);
  p->maxTexture1DMipmap = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH, dev);
  p->maxTexture1DLinear = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LINEAR_WIDTH, dev);
  p->maxTexture2D[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH, dev);
  p->maxTexture2D[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT, dev);
  p->maxTexture2DMipmap[0] = p->maxTexture2DMipmap[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH, dev);
  p->maxTexture2DLinear[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH, dev);
  p->maxTexture2DLinear[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT, dev);
  p->maxTexture2DLinear[2] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH, dev);
  p->maxTexture2DGather[0] = p->maxTexture2DGather[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH, dev);
  p->maxTexture3D[0] = p->maxTexture3D[1] = p->maxTexture3D[2] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH, dev);
  p->maxTexture3DAlt[0] = p->maxTexture3DAlt[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE, dev);
  p->maxTexture3DAlt[2] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE, dev);
  p->maxTextureCubemap = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH, dev);
  p->maxTexture1DLayered[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH, dev);
  p->maxTexture1DLayered[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS, dev);
  p->maxTexture2DLayered[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH, dev);
  p->maxTexture2DLayered[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT, dev);
  p->maxTexture2DLayered[2] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS, dev);
  p->maxTextureCubemapLayered[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH, dev);
  p->maxTextureCubemapLayered[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS, dev);
  p->maxSurface1D = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH, dev);
  p->maxSurface2D[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH, dev);
  p->maxSurface2D[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT, dev);
  p->maxSurface3D[0] = p->maxSurface3D[1] = p->maxSurface3D[2] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH, dev);
  p->maxSurface1DLayered[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH, dev);
  p->maxSurface1DLayered[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS, dev);
  p->maxSurface2DLayered[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH, dev);
  p->maxSurface2DLayered[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT, dev);
  p->maxSurface2DLayered[2] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS, dev);
  p->maxSurfaceCubemap = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH, dev);
  p->maxSurfaceCubemapLayered[0] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH, dev);
  p->maxSurfaceCubemapLayered[1] = attr(CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS, dev);
  p->surfaceAlignment = (size_t)attr(CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT, dev);
  p->concurrentKernels = attr(CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, dev);
  p->ECCEnabled = attr(CU_DEVICE_ATTRIBUTE_ECC_ENABLED, dev);
  p->pciBusID = attr(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, dev);
  p->pciDeviceID = attr(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, dev);
  p->pciDomainID = attr(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, dev);
  p->tccDriver = attr(CU_DEVICE_ATTRIBUTE_TCC_DRIVER, dev);
  p->asyncEngineCount = attr(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, dev);
  p->unifiedAddressing = attr(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING, dev);
  p->memoryClockRate = attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, dev);
  p->memoryBusWidth = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
  p->l2CacheSize = attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
  p->persistingL2CacheMaxSize = attr(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE, dev);
  p->maxThreadsPerMultiProcessor = attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, dev);
  p->streamPrioritiesSupported = attr(CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED, dev);
  p->globalL1CacheSupported = attr(CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED, dev);
  p->localL1CacheSupported = attr(CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED, dev);
  p->sharedMemPerMultiprocessor = (size_t)attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR, dev);
  p->regsPerMultiprocessor = attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, dev);
  p->managedMemory = attr(CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, dev);
  p->isMultiGpuBoard = attr(CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD, dev);
  p->multiGpuBoardGroupID = attr(CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID, dev);
  p->hostNativeAtomicSupported = attr(CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED, dev);
  p->singleToDoublePrecisionPerfRatio = attr(CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO, dev);
  p->pageableMemoryAccess = attr(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, dev);
  p->concurrentManagedAccess = attr(CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS, dev);
  p->computePreemptionSupported = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED, dev);
  p->canUseHostPointerForRegisteredMem = attr(CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, dev);
  p->cooperativeLaunch = attr(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, dev);
  p->cooperativeMultiDeviceLaunch = attr(CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH, dev);
  p->sharedMemPerBlockOptin = (size_t)attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
  p->pageableMemoryAccessUsesHostPageTables = attr(CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES, dev);
  p->directManagedMemAccessFromHost = attr(CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST, dev);
  p->maxBlocksPerMultiProcessor = attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR, dev);
  p->accessPolicyMaxWindowSize = attr(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, dev);
  p->reservedSharedMemPerBlock = (size_t)attr(CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK, dev);
  p->hostRegisterSupported = attr(CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED, dev);
  p->sparseCudaArraySupported = attr(CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED, dev);
  p->hostRegisterReadOnlySupported = attr(CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED, dev);
  p->timelineSemaphoreInteropSupported = attr(CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED, dev);
  p->memoryPoolsSupported = attr(CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED, dev);
  p->gpuDirectRDMASupported = attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED, dev);
  p->gpuDirectRDMAFlushWritesOptions = (unsigned)attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS, dev);
  p->gpuDirectRDMAWritesOrdering = attr(CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING, dev);
  p->memoryPoolSupportedHandleTypes = (unsigned)attr(CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES, dev);
  p->deferredMappingCudaArraySupported = attr(CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED, dev);
  p->ipcEventSupported = attr(CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED, dev);
  p->clusterLaunch = attr(CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH, dev);
  p->unifiedFunctionPointers = attr(CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS, dev);
  return cudaSuccess;
}

#undef cudaGetDeviceProperties
#if GPUEMU_CUDART_MAJOR >= 13
// CUDA 13 : cudaGetDeviceProperties (sans suffixe) utilise la nouvelle disposition
API cudaError_t cudaGetDeviceProperties(void* out, int dev) {
  auto* q = (gpuemu::cudart13::DeviceProp*)out;
  if (!q) return ret(cudaErrorInvalidValue);
  cudaDeviceProp p;
  cudaError_t e = cudaGetDeviceProperties_v2(&p, dev);
  if (e != cudaSuccess) return e;
  memset(q, 0, sizeof *q);
#define CP(f) q->f = p.f
#define CPA(f) memcpy(q->f, p.f, sizeof q->f)
  CPA(name); q->uuid = p.uuid; CPA(luid); CP(luidDeviceNodeMask); CP(totalGlobalMem); CP(sharedMemPerBlock);
  CP(regsPerBlock); CP(warpSize); CP(memPitch); CP(maxThreadsPerBlock); CPA(maxThreadsDim); CPA(maxGridSize);
  CP(totalConstMem); CP(major); CP(minor); CP(textureAlignment); CP(texturePitchAlignment); CP(multiProcessorCount);
  CP(integrated); CP(canMapHostMemory); CP(maxTexture1D); CP(maxTexture1DMipmap); CPA(maxTexture2D);
  CPA(maxTexture2DMipmap); CPA(maxTexture2DLinear); CPA(maxTexture2DGather); CPA(maxTexture3D); CPA(maxTexture3DAlt);
  CP(maxTextureCubemap); CPA(maxTexture1DLayered); CPA(maxTexture2DLayered); CPA(maxTextureCubemapLayered);
  CP(maxSurface1D); CPA(maxSurface2D); CPA(maxSurface3D); CPA(maxSurface1DLayered); CPA(maxSurface2DLayered);
  CP(maxSurfaceCubemap); CPA(maxSurfaceCubemapLayered); CP(surfaceAlignment); CP(concurrentKernels); CP(ECCEnabled);
  CP(pciBusID); CP(pciDeviceID); CP(pciDomainID); CP(tccDriver); CP(asyncEngineCount); CP(unifiedAddressing);
  CP(memoryBusWidth); CP(l2CacheSize); CP(persistingL2CacheMaxSize); CP(maxThreadsPerMultiProcessor);
  CP(streamPrioritiesSupported); CP(globalL1CacheSupported); CP(localL1CacheSupported); CP(sharedMemPerMultiprocessor);
  CP(regsPerMultiprocessor); CP(managedMemory); CP(isMultiGpuBoard); CP(multiGpuBoardGroupID);
  CP(hostNativeAtomicSupported); CP(pageableMemoryAccess); CP(concurrentManagedAccess); CP(computePreemptionSupported);
  CP(canUseHostPointerForRegisteredMem); CP(cooperativeLaunch); CP(sharedMemPerBlockOptin);
  CP(pageableMemoryAccessUsesHostPageTables); CP(directManagedMemAccessFromHost); CP(maxBlocksPerMultiProcessor);
  CP(accessPolicyMaxWindowSize); CP(reservedSharedMemPerBlock); CP(hostRegisterSupported); CP(sparseCudaArraySupported);
  CP(hostRegisterReadOnlySupported); CP(timelineSemaphoreInteropSupported); CP(memoryPoolsSupported);
  CP(gpuDirectRDMASupported); CP(gpuDirectRDMAFlushWritesOptions); CP(gpuDirectRDMAWritesOrdering);
  CP(memoryPoolSupportedHandleTypes); CP(deferredMappingCudaArraySupported); CP(ipcEventSupported); CP(clusterLaunch);
  CP(unifiedFunctionPointers);
#undef CP
#undef CPA
  q->deviceNumaConfig = attr((CUdevice_attribute)130, dev);
  q->deviceNumaId = attr((CUdevice_attribute)131, dev);
  q->mpsEnabled = 0;
  q->hostNumaId = attr((CUdevice_attribute)134, dev);
  q->gpuPciDeviceID = (unsigned)attr((CUdevice_attribute)139, dev);
  q->gpuPciSubsystemID = (unsigned)attr((CUdevice_attribute)140, dev);
  return cudaSuccess;
}
#else
// Ancien point d'entrée : disposition CUDA 11 (s'arrête à reservedSharedMemPerBlock)
API cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp* prop, int dev) {
  if (!prop) return ret(cudaErrorInvalidValue);
  cudaDeviceProp full;
  cudaError_t e = cudaGetDeviceProperties_v2(&full, dev);
  if (e != cudaSuccess) return e;
  memcpy(prop, &full, offsetof(cudaDeviceProp, reservedSharedMemPerBlock) + sizeof(size_t));
  return cudaSuccess;
}
#endif

API cudaError_t cudaChooseDevice(int* device, const struct cudaDeviceProp* prop) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  if (!device || !prop) return ret(cudaErrorInvalidValue);
  int best = 0, best_score = -1;
  for (int d = 0; d < R().ndev; d++) {
    int maj = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d), mn = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d);
    int score = (maj > prop->major || (maj == prop->major && mn >= prop->minor)) ? 2 : 0;
    if (score > best_score) {
      best_score = score;
      best = d;
    }
  }
  *device = best;
  return cudaSuccess;
}

API cudaError_t cudaDeviceGetPCIBusId(char* id, int len, int device) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  return retc(cuDeviceGetPCIBusId(id, len, device));
}
API cudaError_t cudaDeviceGetByPCIBusId(int* device, const char* id) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  return retc(cuDeviceGetByPCIBusId(device, id));
}
API cudaError_t cudaDeviceSynchronize(void) {
  ENTER();
  return retc(cuCtxSynchronize());
}
API cudaError_t cudaThreadSynchronize(void) { return cudaDeviceSynchronize(); }
API cudaError_t cudaDeviceReset(void) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  cuDevicePrimaryCtxReset_v2(t_dev);
  t_last = cudaSuccess;
  return cudaSuccess;
}
API cudaError_t cudaThreadExit(void) { return cudaDeviceReset(); }
API cudaError_t cudaDeviceSetLimit(enum cudaLimit limit, size_t value) {
  ENTER();
  return retc(cuCtxSetLimit((CUlimit)limit, value));
}
API cudaError_t cudaDeviceGetLimit(size_t* v, enum cudaLimit limit) {
  ENTER();
  return retc(cuCtxGetLimit(v, (CUlimit)limit));
}
API cudaError_t cudaDeviceGetCacheConfig(enum cudaFuncCache* c) {
  ENTER();
  return retc(cuCtxGetCacheConfig((CUfunc_cache*)c));
}
API cudaError_t cudaDeviceSetCacheConfig(enum cudaFuncCache c) {
  ENTER();
  return retc(cuCtxSetCacheConfig((CUfunc_cache)c));
}
API cudaError_t cudaDeviceGetSharedMemConfig(enum cudaSharedMemConfig* c) {
  ENTER();
  return retc(cuCtxGetSharedMemConfig((CUsharedconfig*)c));
}
API cudaError_t cudaDeviceSetSharedMemConfig(enum cudaSharedMemConfig c) {
  ENTER();
  return retc(cuCtxSetSharedMemConfig((CUsharedconfig)c));
}
API cudaError_t cudaDeviceGetStreamPriorityRange(int* least, int* greatest) {
  ENTER();
  return retc(cuCtxGetStreamPriorityRange(least, greatest));
}
API cudaError_t cudaDeviceGetP2PAttribute(int* v, enum cudaDeviceP2PAttr a, int s, int d) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  return retc(cuDeviceGetP2PAttribute(v, (CUdevice_P2PAttribute)a, s, d));
}
API cudaError_t cudaDeviceCanAccessPeer(int* can, int dev, int peer) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  return retc(cuDeviceCanAccessPeer(can, dev, peer));
}
API cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned int flags) {
  ENTER();
  if (peer < 0 || peer >= R().ndev) return ret(cudaErrorInvalidDevice);
  return cudaSuccess;
}
API cudaError_t cudaDeviceDisablePeerAccess(int peer) {
  ENTER();
  return cudaSuccess;
}
API cudaError_t cudaDeviceGetDefaultMemPool(cudaMemPool_t* pool, int dev) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  return retc(cuDeviceGetDefaultMemPool((CUmemoryPool*)pool, dev));
}
API cudaError_t cudaDeviceGetMemPool(cudaMemPool_t* pool, int dev) { return cudaDeviceGetDefaultMemPool(pool, dev); }
API cudaError_t cudaDeviceSetMemPool(int dev, cudaMemPool_t pool) { return cudaSuccess; }
API cudaError_t cudaDeviceFlushGPUDirectRDMAWrites(int target, int scope) { return cudaSuccess; }

// ===========================================================================
// Flux et événements
// ===========================================================================
API cudaError_t cudaStreamCreateWithPriority(cudaStream_t* s, unsigned int flags, int prio) {
  ENTER();
  return retc(cuStreamCreateWithPriority((CUstream*)s, flags, prio));
}
API cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int flags) { return cudaStreamCreateWithPriority(s, flags, 0); }
API cudaError_t cudaStreamCreate(cudaStream_t* s) { return cudaStreamCreateWithPriority(s, 0, 0); }
API cudaError_t cudaStreamGetPriority(cudaStream_t s, int* p) { return retc(cuStreamGetPriority(cs(s), p)); }
API cudaError_t cudaStreamGetFlags(cudaStream_t s, unsigned int* f) { return retc(cuStreamGetFlags(cs(s), f)); }
API cudaError_t cudaStreamGetId(cudaStream_t s, unsigned long long* id) { return retc(cuStreamGetId(cs(s), id)); }
API cudaError_t cudaStreamDestroy(cudaStream_t s) { return retc(cuStreamDestroy_v2(cs(s))); }
API cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned int f) {
  return retc(cuStreamWaitEvent(cs(s), (CUevent)e, f));
}
API cudaError_t cudaStreamAddCallback(cudaStream_t s, cudaStreamCallback_t cb, void* ud, unsigned int f) {
  if (!cb) return ret(cudaErrorInvalidValue);
  CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
  cuStreamIsCapturing(cs(s), &st);
  if (st != CU_STREAM_CAPTURE_STATUS_NONE) return ret(cudaErrorStreamCaptureUnsupported);
  cb(s, cudaSuccess, ud);
  return cudaSuccess;
}
API cudaError_t cudaLaunchHostFunc(cudaStream_t s, cudaHostFn_t fn, void* ud) {
  if (!fn) return ret(cudaErrorInvalidValue);
  return retc(cuLaunchHostFunc(cs(s), (CUhostFn)fn, ud));
}
API cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  ENTER();
  return retc(cuStreamSynchronize(cs(s)));
}
API cudaError_t cudaStreamQuery(cudaStream_t s) {
  ENTER();
  CUresult r = cuStreamQuery(cs(s));
  return r == CUDA_SUCCESS ? cudaSuccess : retc(r);
}
API cudaError_t cudaStreamAttachMemAsync(cudaStream_t s, void* p, size_t len, unsigned int flags) { return cudaSuccess; }
API cudaError_t cudaStreamBeginCapture(cudaStream_t s, enum cudaStreamCaptureMode mode) {
  ENTER();
  return retc(cuStreamBeginCapture_v2(cs(s), (CUstreamCaptureMode)mode));
}
API cudaError_t cudaStreamBeginCapture_v2(cudaStream_t s, enum cudaStreamCaptureMode mode) { return cudaStreamBeginCapture(s, mode); }
API cudaError_t cudaStreamBeginCaptureToGraph(cudaStream_t s, cudaGraph_t g, const cudaGraphNode_t* deps,
                                              const void* data, size_t n, enum cudaStreamCaptureMode mode) {
  ENTER();
  return retc(cuStreamBeginCaptureToGraph(cs(s), (CUgraph)g, (const CUgraphNode*)deps, data, n, (CUstreamCaptureMode)mode));
}
API cudaError_t cudaStreamEndCapture(cudaStream_t s, cudaGraph_t* g) { return retc(cuStreamEndCapture(cs(s), (CUgraph*)g)); }
API cudaError_t cudaStreamIsCapturing(cudaStream_t s, enum cudaStreamCaptureStatus* st) {
  return retc(cuStreamIsCapturing(cs(s), (CUstreamCaptureStatus*)st));
}
static cudaError_t capture_info(cudaStream_t s, enum cudaStreamCaptureStatus* st, unsigned long long* id, cudaGraph_t* g,
                                const cudaGraphNode_t** deps, const void** edges, size_t* n) {
  if (edges) *edges = nullptr;
  cuuint64_t cid = 0;
  CUresult r = cuStreamGetCaptureInfo_v2(cs(s), (CUstreamCaptureStatus*)st, &cid, (CUgraph*)g, (const CUgraphNode**)deps, n);
  if (id) *id = cid;
  return retc(r);
}
#if GPUEMU_CUDART_MAJOR >= 13
API cudaError_t cudaStreamGetCaptureInfo(cudaStream_t s, enum cudaStreamCaptureStatus* st, unsigned long long* id,
                                         cudaGraph_t* g, const cudaGraphNode_t** deps, const void** edges, size_t* n) {
  return capture_info(s, st, id, g, deps, edges, n);
}
API cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t s, cudaGraphNode_t* deps, const void* data, size_t n,
                                                    unsigned int flags) {
  return retc(cuStreamUpdateCaptureDependencies(cs(s), (CUgraphNode*)deps, n, flags));
}
#else
API cudaError_t cudaStreamGetCaptureInfo(cudaStream_t s, enum cudaStreamCaptureStatus* st, unsigned long long* id) {
  return capture_info(s, st, id, nullptr, nullptr, nullptr, nullptr);
}
API cudaError_t cudaStreamUpdateCaptureDependencies(cudaStream_t s, cudaGraphNode_t* deps, size_t n, unsigned int flags) {
  return retc(cuStreamUpdateCaptureDependencies(cs(s), (CUgraphNode*)deps, n, flags));
}
API cudaError_t cudaStreamUpdateCaptureDependencies_v2(cudaStream_t s, cudaGraphNode_t* deps, const void* data, size_t n,
                                                       unsigned int flags) {
  return retc(cuStreamUpdateCaptureDependencies(cs(s), (CUgraphNode*)deps, n, flags));
}
#endif
API cudaError_t cudaStreamGetCaptureInfo_v2(cudaStream_t s, enum cudaStreamCaptureStatus* st, unsigned long long* id,
                                            cudaGraph_t* g, const cudaGraphNode_t** deps, size_t* n) {
  return capture_info(s, st, id, g, deps, nullptr, n);
}
API cudaError_t cudaStreamGetCaptureInfo_v3(cudaStream_t s, enum cudaStreamCaptureStatus* st, unsigned long long* id,
                                            cudaGraph_t* g, const cudaGraphNode_t** deps, const void** edges, size_t* n) {
  return capture_info(s, st, id, g, deps, edges, n);
}
API cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode* mode) {
  static thread_local enum cudaStreamCaptureMode cur = cudaStreamCaptureModeGlobal;
  if (!mode) return ret(cudaErrorInvalidValue);
  std::swap(cur, *mode);
  return cudaSuccess;
}

API cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int flags) {
  ENTER();
  return retc(cuEventCreate((CUevent*)e, flags));
}
API cudaError_t cudaEventCreate(cudaEvent_t* e) { return cudaEventCreateWithFlags(e, 0); }
API cudaError_t cudaEventRecordWithFlags(cudaEvent_t e, cudaStream_t s, unsigned int flags) {
  return retc(cuEventRecordWithFlags((CUevent)e, cs(s), flags));
}
API cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) { return cudaEventRecordWithFlags(e, s, 0); }
API cudaError_t cudaEventQuery(cudaEvent_t e) { return retc(cuEventQuery((CUevent)e)); }
API cudaError_t cudaEventSynchronize(cudaEvent_t e) { return retc(cuEventSynchronize((CUevent)e)); }
API cudaError_t cudaEventDestroy(cudaEvent_t e) { return retc(cuEventDestroy_v2((CUevent)e)); }
API cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  return retc(cuEventElapsedTime(ms, (CUevent)a, (CUevent)b));
}
API cudaError_t cudaEventElapsedTime_v2(float* ms, cudaEvent_t a, cudaEvent_t b) { return cudaEventElapsedTime(ms, a, b); }

// ===========================================================================
// Exécution
// ===========================================================================
API cudaError_t cudaLaunchKernel(const void* func, dim3 grid, dim3 block, void** args, size_t shmem, cudaStream_t stream) {
  ENTER();
  CUfunction f;
  cudaError_t e = func_for(func, &f);
  if (e != cudaSuccess) return ret(e);
  if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z) return ret(cudaErrorInvalidConfiguration);
  CUresult r = cuLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, (unsigned)shmem, cs(stream), args, nullptr);
  if (r == CUDA_ERROR_INVALID_VALUE) return ret(cudaErrorInvalidConfiguration);
  return retc(r);
}

API cudaError_t cudaLaunchKernel_ptsz(const void* func, dim3 grid, dim3 block, void** args, size_t shmem, cudaStream_t stream) {
  return cudaLaunchKernel(func, grid, block, args, shmem, stream);
}

API cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t* cfg, const void* func, void** args) {
  if (!cfg) return ret(cudaErrorInvalidValue);
  return cudaLaunchKernel(func, cfg->gridDim, cfg->blockDim, args, cfg->dynamicSmemBytes, cfg->stream);
}

API cudaError_t cudaLaunchCooperativeKernel(const void* func, dim3 grid, dim3 block, void** args, size_t shmem,
                                            cudaStream_t stream) {
  return cudaLaunchKernel(func, grid, block, args, shmem, stream);
}

// --- CUDA 13 : lancement via poignée de noyau (code généré par nvcc 13) -----
API cudaError_t __cudaGetKernel(cudaKernel_t* k, const void* hostFun) {
  if (!k) return cudaErrorInvalidValue;
  FuncReg* fr = find_kernel(hostFun);
  if (!fr) return cudaErrorInvalidDeviceFunction;
  *k = (cudaKernel_t)fr;
  return cudaSuccess;
}

static cudaError_t launch_reg(FuncReg* fr, dim3 grid, dim3 block, void** args, size_t shmem, cudaStream_t stream) {
  ENTER();
  if (!fr) return ret(cudaErrorInvalidDeviceFunction);
  CUfunction f;
  cudaError_t e = func_for_reg(fr, &f);
  if (e != cudaSuccess) return ret(e);
  if (!grid.x || !grid.y || !grid.z || !block.x || !block.y || !block.z) return ret(cudaErrorInvalidConfiguration);
  CUresult r = cuLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, (unsigned)shmem, cs(stream), args, nullptr);
  if (r == CUDA_ERROR_INVALID_VALUE) return ret(cudaErrorInvalidConfiguration);
  return retc(r);
}

API cudaError_t __cudaLaunchKernel(cudaKernel_t k, dim3 grid, dim3 block, void** args, size_t shmem, cudaStream_t stream) {
  return launch_reg(find_kernel((const void*)k), grid, block, args, shmem, stream);
}
API cudaError_t __cudaLaunchKernel_ptsz(cudaKernel_t k, dim3 grid, dim3 block, void** args, size_t shmem,
                                        cudaStream_t stream) {
  return __cudaLaunchKernel(k, grid, block, args, shmem, stream);
}

// --- Bibliothèques (cudaLibrary_t) -------------------------------------------
static size_t image_size(const void* img) {
  const uint8_t* p = (const uint8_t*)img;
  uint32_t magic;
  memcpy(&magic, p, 4);
  if (magic == 0x466243b1) {  // enveloppe fatbin
    const void* inner;
    memcpy(&inner, p + 8, sizeof inner);
    return 0;  // l'enveloppe pointe vers des données persistantes
  }
  if (magic == 0xBA55ED50) {
    uint16_t hs;
    uint64_t fs;
    memcpy(&hs, p + 6, 2);
    memcpy(&fs, p + 8, 8);
    return hs + fs;
  }
  if (p[0] == 0x7f && p[1] == 'E' && p[2] == 'L' && p[3] == 'F') {
    uint64_t shoff;
    uint16_t shentsize, shnum;
    memcpy(&shoff, p + 0x28, 8);
    memcpy(&shentsize, p + 0x3a, 2);
    memcpy(&shnum, p + 0x3c, 2);
    return shoff + (size_t)shentsize * shnum;
  }
  return strlen((const char*)p) + 1;  // PTX
}

API cudaError_t cudaLibraryLoadData(cudaLibrary_t* lib, const void* code, void* jo, void** jv, unsigned int nj, void* lo,
                                    void** lv, unsigned int nl) {
  ENTER();
  if (!lib || !code) return ret(cudaErrorInvalidValue);
  auto fb = std::make_unique<FatbinReg>();
  size_t n = image_size(code);
  if (n) {
    fb->owned.assign((const char*)code, n);
    fb->image = fb->owned.data();
  } else {
    fb->image = code;
  }
  cudaError_t e = cudaSuccess;
  if (!module_for(fb.get(), t_dev, &e)) return ret(e);
  FatbinReg* h = fb.get();
  std::lock_guard<std::mutex> lk(R().mu);
  R().libs[h] = std::move(fb);
  *lib = (cudaLibrary_t)h;
  return cudaSuccess;
}

API cudaError_t cudaLibraryLoadFromFile(cudaLibrary_t* lib, const char* file, void* jo, void** jv, unsigned int nj,
                                        void* lo, void** lv, unsigned int nl) {
  std::string data;
  if (!file || !read_file(file, data)) return ret(cudaErrorFileNotFound);
  data.push_back('\0');
  return cudaLibraryLoadData(lib, data.data(), jo, jv, nj, lo, lv, nl);
}

static FatbinReg* lib_ref(cudaLibrary_t l) {
  std::lock_guard<std::mutex> lk(R().mu);
  auto it = R().libs.find((const void*)l);
  return it == R().libs.end() ? nullptr : it->second.get();
}

API cudaError_t cudaLibraryUnload(cudaLibrary_t l) {
  std::lock_guard<std::mutex> lk(R().mu);
  return R().libs.erase((const void*)l) ? cudaSuccess : ret(cudaErrorInvalidResourceHandle);
}

API cudaError_t cudaLibraryGetKernel(cudaKernel_t* k, cudaLibrary_t l, const char* name) {
  ENTER();
  FatbinReg* fb = lib_ref(l);
  if (!k || !name) return ret(cudaErrorInvalidValue);
  if (!fb) return ret(cudaErrorInvalidResourceHandle);
  cudaError_t e = cudaSuccess;
  CUmodule m = module_for(fb, t_dev, &e);
  if (!m) return ret(e);
  CUfunction f;
  if (cuModuleGetFunction(&f, m, name) != CUDA_SUCCESS) return ret(cudaErrorSymbolNotFound);
  auto fr = std::make_unique<FuncReg>();
  fr->fb = fb;
  fr->name = name;
  FuncReg* h = fr.get();
  std::lock_guard<std::mutex> lk(R().mu);
  R().kptr[h] = h;
  R().handles[h] = std::move(fr);
  *k = (cudaKernel_t)h;
  return cudaSuccess;
}

API cudaError_t cudaLibraryGetKernelCount(unsigned int* count, cudaLibrary_t l) {
  ENTER();
  FatbinReg* fb = lib_ref(l);
  if (!count) return ret(cudaErrorInvalidValue);
  if (!fb) return ret(cudaErrorInvalidResourceHandle);
  cudaError_t e = cudaSuccess;
  CUmodule m = module_for(fb, t_dev, &e);
  if (!m) return ret(e);
  return retc(cuModuleGetFunctionCount(count, m));
}

API cudaError_t cudaLibraryEnumerateKernels(cudaKernel_t* ks, unsigned int n, cudaLibrary_t l) {
  return ret(cudaErrorNotSupported);
}

API cudaError_t cudaLibraryGetGlobal(void** dptr, size_t* bytes, cudaLibrary_t l, const char* name) {
  ENTER();
  FatbinReg* fb = lib_ref(l);
  if (!fb) return ret(cudaErrorInvalidResourceHandle);
  cudaError_t e = cudaSuccess;
  CUmodule m = module_for(fb, t_dev, &e);
  if (!m) return ret(e);
  CUdeviceptr p = 0;
  CUresult r = cuModuleGetGlobal_v2(&p, bytes, m, name);
  if (r != CUDA_SUCCESS) return ret(cudaErrorSymbolNotFound);
  if (dptr) *dptr = (void*)(uintptr_t)p;
  return cudaSuccess;
}

API cudaError_t cudaLibraryGetManaged(void** dptr, size_t* bytes, cudaLibrary_t l, const char* name) {
  return cudaLibraryGetGlobal(dptr, bytes, l, name);
}

API cudaError_t cudaLibraryGetUnifiedFunction(void** fptr, cudaLibrary_t l, const char* sym) {
  return ret(cudaErrorSymbolNotFound);
}

API cudaError_t cudaKernelSetAttributeForDevice(cudaKernel_t k, enum cudaFuncAttribute a, int value, int device) {
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  FuncReg* fr = find_kernel((const void*)k);
  if (!fr) return ret(cudaErrorInvalidDeviceFunction);
  int old = t_dev;
  t_dev = device;
  e = rt_ctx();
  CUfunction f = nullptr;
  if (e == cudaSuccess) e = func_for_reg(fr, &f);
  CUresult r = e == cudaSuccess ? cuFuncSetAttribute(f, (CUfunction_attribute)a, value) : CUDA_SUCCESS;
  t_dev = old;
  rt_ctx();
  if (e != cudaSuccess) return ret(e);
  return retc(r);
}

API cudaError_t cudaKernelGetAttribute(int* value, enum cudaFuncAttribute a, cudaKernel_t k, int device) {
  ENTER();
  FuncReg* fr = find_kernel((const void*)k);
  if (!fr || !value) return ret(cudaErrorInvalidValue);
  CUfunction f;
  cudaError_t e = func_for_reg(fr, &f);
  if (e != cudaSuccess) return ret(e);
  return retc(cuFuncGetAttribute(value, (CUfunction_attribute)a, f));
}

// --- Graphes, objets utilisateur, IPC d'événements : non supportés ----------

// ===========================================================================
// Graphes CUDA (implémentés par le pilote)
// ===========================================================================
}  // extern "C"
namespace {
// Références d'objets utilisateur détenues par un graphe (libérées avec le graphe et ses exécutables)
struct GraphObjRef {
  cudaUserObject_t obj;
  std::atomic<long> count;
};
std::mutex g_gobj_mu;
std::map<cudaGraph_t, std::vector<GraphObjRef*>> g_gobj;

CUDA_MEMCPY3D to_cu3d(const cudaMemcpy3DParms& p) {
  CUDA_MEMCPY3D c;
  memset(&c, 0, sizeof c);
  c.srcXInBytes = p.srcPos.x;
  c.srcY = p.srcPos.y;
  c.srcZ = p.srcPos.z;
  c.srcMemoryType = CU_MEMORYTYPE_UNIFIED;
  c.srcDevice = (CUdeviceptr)(uintptr_t)p.srcPtr.ptr;
  c.srcPitch = p.srcPtr.pitch;
  c.srcHeight = p.srcPtr.ysize;
  c.dstXInBytes = p.dstPos.x;
  c.dstY = p.dstPos.y;
  c.dstZ = p.dstPos.z;
  c.dstMemoryType = CU_MEMORYTYPE_UNIFIED;
  c.dstDevice = (CUdeviceptr)(uintptr_t)p.dstPtr.ptr;
  c.dstPitch = p.dstPtr.pitch;
  c.dstHeight = p.dstPtr.ysize;
  c.WidthInBytes = p.extent.width;
  c.Height = p.extent.height;
  c.Depth = p.extent.depth;
  return c;
}
}  // namespace
extern "C" {

API cudaError_t cudaGraphCreate(cudaGraph_t* g, unsigned int flags) {
  ENTER();
  return retc(cuGraphCreate((CUgraph*)g, flags));
}
API cudaError_t cudaGraphDestroy(cudaGraph_t g) {
  {
    std::lock_guard<std::mutex> lk(g_gobj_mu);
    g_gobj.erase(g);
  }
  return retc(cuGraphDestroy((CUgraph)g));
}
API cudaError_t cudaGraphClone(cudaGraph_t* out, cudaGraph_t g) { return retc(cuGraphClone((CUgraph*)out, (CUgraph)g)); }
API cudaError_t cudaGraphAddKernelNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, size_t nd,
                                       const struct cudaKernelNodeParams* p) {
  ENTER();
  if (!p) return ret(cudaErrorInvalidValue);
  CUfunction f;
  cudaError_t e = func_for(p->func, &f);
  if (e != cudaSuccess) return ret(e);
  CUDA_KERNEL_NODE_PARAMS k;
  memset(&k, 0, sizeof k);
  k.func = f;
  k.gridDimX = p->gridDim.x;
  k.gridDimY = p->gridDim.y;
  k.gridDimZ = p->gridDim.z;
  k.blockDimX = p->blockDim.x;
  k.blockDimY = p->blockDim.y;
  k.blockDimZ = p->blockDim.z;
  k.sharedMemBytes = p->sharedMemBytes;
  k.kernelParams = p->kernelParams;
  k.extra = p->extra;
  CUresult r = cuGraphAddKernelNode_v2((CUgraphNode*)n, (CUgraph)g, (const CUgraphNode*)deps, nd, &k);
  return r == CUDA_ERROR_INVALID_VALUE ? ret(cudaErrorInvalidConfiguration) : retc(r);
}
API cudaError_t cudaGraphAddMemcpyNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, size_t nd,
                                       const struct cudaMemcpy3DParms* p) {
  if (!p || p->srcArray || p->dstArray) return ret(cudaErrorInvalidValue);
  CUDA_MEMCPY3D c = to_cu3d(*p);
  return retc(cuGraphAddMemcpyNode((CUgraphNode*)n, (CUgraph)g, (const CUgraphNode*)deps, nd, &c, nullptr));
}
API cudaError_t cudaGraphAddMemcpyNode1D(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, size_t nd, void* dst,
                                         const void* src, size_t count, enum cudaMemcpyKind kind) {
  cudaMemcpy3DParms p;
  memset(&p, 0, sizeof p);
  p.srcPtr.ptr = (void*)src;
  p.srcPtr.pitch = count;
  p.srcPtr.xsize = count;
  p.srcPtr.ysize = 1;
  p.dstPtr.ptr = dst;
  p.dstPtr.pitch = count;
  p.dstPtr.xsize = count;
  p.dstPtr.ysize = 1;
  p.extent.width = count;
  p.extent.height = 1;
  p.extent.depth = 1;
  p.kind = kind;
  return cudaGraphAddMemcpyNode(n, g, deps, nd, &p);
}
API cudaError_t cudaGraphAddMemsetNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, size_t nd,
                                       const struct cudaMemsetParams* p) {
  if (!p) return ret(cudaErrorInvalidValue);
  CUDA_MEMSET_NODE_PARAMS m;
  m.dst = (CUdeviceptr)(uintptr_t)p->dst;
  m.pitch = p->pitch;
  m.value = p->value;
  m.elementSize = p->elementSize;
  m.width = p->width;
  m.height = p->height;
  return retc(cuGraphAddMemsetNode((CUgraphNode*)n, (CUgraph)g, (const CUgraphNode*)deps, nd, &m, nullptr));
}
API cudaError_t cudaGraphAddHostNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, size_t nd,
                                     const struct cudaHostNodeParams* p) {
  if (!p) return ret(cudaErrorInvalidValue);
  CUDA_HOST_NODE_PARAMS h{(CUhostFn)p->fn, p->userData};
  return retc(cuGraphAddHostNode((CUgraphNode*)n, (CUgraph)g, (const CUgraphNode*)deps, nd, &h));
}
API cudaError_t cudaGraphAddEmptyNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, size_t nd) {
  return retc(cuGraphAddEmptyNode((CUgraphNode*)n, (CUgraph)g, (const CUgraphNode*)deps, nd));
}
API cudaError_t cudaGraphAddChildGraphNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* deps, size_t nd,
                                           cudaGraph_t child) {
  return retc(cuGraphAddChildGraphNode((CUgraphNode*)n, (CUgraph)g, (const CUgraphNode*)deps, nd, (CUgraph)child));
}
#if GPUEMU_CUDART_MAJOR >= 13
API cudaError_t cudaGraphAddDependencies(cudaGraph_t g, const cudaGraphNode_t* from, const cudaGraphNode_t* to, const void* edges,
                                         size_t n) {
  return retc(cuGraphAddDependencies((CUgraph)g, (const CUgraphNode*)from, (const CUgraphNode*)to, n));
}
API cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t* deps, void* edges, size_t* n) {
  return retc(cuGraphNodeGetDependencies((CUgraphNode)node, (CUgraphNode*)deps, n));
}
#else
API cudaError_t cudaGraphAddDependencies(cudaGraph_t g, const cudaGraphNode_t* from, const cudaGraphNode_t* to, size_t n) {
  return retc(cuGraphAddDependencies((CUgraph)g, (const CUgraphNode*)from, (const CUgraphNode*)to, n));
}
API cudaError_t cudaGraphAddDependencies_v2(cudaGraph_t g, const cudaGraphNode_t* from, const cudaGraphNode_t* to,
                                            const void* edges, size_t n) {
  return cudaGraphAddDependencies(g, from, to, n);
}
API cudaError_t cudaGraphNodeGetDependencies(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* n) {
  return retc(cuGraphNodeGetDependencies((CUgraphNode)node, (CUgraphNode*)deps, n));
}
#endif
API cudaError_t cudaGraphGetNodes(cudaGraph_t g, cudaGraphNode_t* nodes, size_t* n) {
  return retc(cuGraphGetNodes((CUgraph)g, (CUgraphNode*)nodes, n));
}
API cudaError_t cudaGraphGetRootNodes(cudaGraph_t g, cudaGraphNode_t* nodes, size_t* n) {
  return retc(cuGraphGetRootNodes((CUgraph)g, (CUgraphNode*)nodes, n));
}
API cudaError_t cudaGraphNodeGetType(cudaGraphNode_t node, enum cudaGraphNodeType* t) {
  return retc(cuGraphNodeGetType((CUgraphNode)node, (CUgraphNodeType*)t));
}
API cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags) {
  ENTER();
  return retc(cuGraphInstantiateWithFlags((CUgraphExec*)e, (CUgraph)g, flags));
}
API cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* e, cudaGraph_t g, unsigned long long flags) {
  return cudaGraphInstantiate(e, g, flags);
}
API cudaError_t cudaGraphInstantiateWithParams(cudaGraphExec_t* e, cudaGraph_t g, cudaGraphInstantiateParams* p) {
  cudaError_t r = cudaGraphInstantiate(e, g, p ? p->flags : 0);
  if (p) {
    p->errNode_out = nullptr;
    p->result_out = r == cudaSuccess ? cudaGraphInstantiateSuccess : cudaGraphInstantiateError;
  }
  return r;
}
API cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t s) {
  ENTER();
  return retc(cuGraphLaunch((CUgraphExec)e, cs(s)));
}
API cudaError_t cudaGraphUpload(cudaGraphExec_t e, cudaStream_t s) { return retc(cuGraphUpload((CUgraphExec)e, cs(s))); }
API cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { return retc(cuGraphExecDestroy((CUgraphExec)e)); }
API cudaError_t cudaGraphExecUpdate(cudaGraphExec_t e, cudaGraph_t g, cudaGraphExecUpdateResultInfo* info) {
  if (info) {
    info->result = cudaGraphExecUpdateErrorNotSupported;
    info->errorNode = nullptr;
    info->errorFromNode = nullptr;
  }
  return ret(cudaErrorGraphExecUpdateFailure);
}
API cudaError_t cudaGraphDebugDotPrint(cudaGraph_t g, const char* path, unsigned int flags) {
  return retc(cuGraphDebugDotPrint((CUgraph)g, path, flags));
}
API cudaError_t cudaGraphRetainUserObject(cudaGraph_t g, cudaUserObject_t o, unsigned int c, unsigned int f) {
  if (!o || !c) return ret(cudaErrorInvalidValue);
  if (!(f & cudaGraphUserObjectMove)) cudaUserObjectRetain(o, c);
  auto* ref = new GraphObjRef{o, {(long)c}};
  CUresult r = gpuemu_graph_keep((CUgraph)g, [](void* p) {
    auto* x = (GraphObjRef*)p;
    if (long n = x->count.exchange(0); n > 0) cudaUserObjectRelease(x->obj, (unsigned)n);
    delete x;
  }, ref);
  if (r != CUDA_SUCCESS) {
    delete ref;
    return retc(r);
  }
  std::lock_guard<std::mutex> lk(g_gobj_mu);
  g_gobj[g].push_back(ref);
  return cudaSuccess;
}
API cudaError_t cudaGraphReleaseUserObject(cudaGraph_t g, cudaUserObject_t o, unsigned int c) {
  std::lock_guard<std::mutex> lk(g_gobj_mu);
  auto it = g_gobj.find(g);
  if (it == g_gobj.end()) return ret(cudaErrorInvalidValue);
  for (GraphObjRef* x : it->second) {
    if (x->obj != o) continue;
    long take = std::min<long>(c, x->count.load());
    x->count -= take;
    if (take > 0) cudaUserObjectRelease(o, (unsigned)take);
    return cudaSuccess;
  }
  return ret(cudaErrorInvalidValue);
}

API cudaError_t cudaGraphAddNode(cudaGraphNode_t* n, cudaGraph_t g, const cudaGraphNode_t* d, const void* dd, size_t nd, void* p) {
  return ret(cudaErrorNotSupported);
}
API cudaError_t cudaGraphConditionalHandleCreate(void* h, cudaGraph_t g, unsigned int v, unsigned int f) { return ret(cudaErrorNotSupported); }
}  // extern "C"
// Objets utilisateur : compteur de références ; le destructeur est appelé quand il atteint 0
struct CUuserObject_st {
  std::atomic<long> refs;
  void* ptr;
  cudaHostFn_t destroy;
};
extern "C" {
API cudaError_t cudaUserObjectCreate(cudaUserObject_t* o, void* ptr, cudaHostFn_t destroy, unsigned int rc, unsigned int f) {
  if (!o || !destroy || rc == 0) return ret(cudaErrorInvalidValue);
  *o = new CUuserObject_st{{(long)rc}, ptr, destroy};
  return cudaSuccess;
}
API cudaError_t cudaUserObjectRetain(cudaUserObject_t o, unsigned int c) {
  if (!o || c == 0) return ret(cudaErrorInvalidValue);
  o->refs += c;
  return cudaSuccess;
}
API cudaError_t cudaUserObjectRelease(cudaUserObject_t o, unsigned int c) {
  if (!o || c == 0) return ret(cudaErrorInvalidValue);
  if ((o->refs -= c) <= 0) {
    o->destroy(o->ptr);
    delete o;
  }
  return cudaSuccess;
}
// Les graphes ne sont pas supportés : un graphe ne peut pas détenir de référence
API cudaError_t cudaDeviceGetGraphMemAttribute(int dev, int attr, void* v) {
  if (v) *(unsigned long long*)v = 0;
  return cudaSuccess;
}
API cudaError_t cudaDeviceSetGraphMemAttribute(int dev, int attr, void* v) { return cudaSuccess; }
API cudaError_t cudaDeviceGraphMemTrim(int dev) { return cudaSuccess; }
API cudaError_t cudaIpcGetEventHandle(void* h, cudaEvent_t e) { return ret(cudaErrorNotSupported); }
API cudaError_t cudaIpcOpenEventHandle(cudaEvent_t* e, char h[64]) { return ret(cudaErrorNotSupported); }
API cudaError_t cudaMemPoolSetAccess(cudaMemPool_t pool, const void* desc, size_t count) { return cudaSuccess; }
API cudaError_t cudaMemPoolGetAccess(int* flags, cudaMemPool_t pool, void* loc) {
  if (flags) *flags = 3;
  return cudaSuccess;
}

// API de lancement historique (avant CUDA 9.2)
API cudaError_t cudaConfigureCall(dim3 grid, dim3 block, size_t shmem, cudaStream_t stream) {
  t_cfg.push_back({grid, block, shmem, (void*)stream});
  t_args.clear();
  return cudaSuccess;
}
API cudaError_t cudaSetupArgument(const void* arg, size_t size, size_t offset) {
  if (t_args.size() < offset + size) t_args.resize(offset + size);
  memcpy(t_args.data() + offset, arg, size);
  return cudaSuccess;
}
API cudaError_t cudaLaunch(const void* func) {
  ENTER();
  if (t_cfg.empty()) return ret(cudaErrorMissingConfiguration);
  CallCfg c = t_cfg.back();
  t_cfg.pop_back();
  CUfunction f;
  cudaError_t e = func_for(func, &f);
  if (e != cudaSuccess) return ret(e);
  size_t sz = t_args.size();
  void* extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, t_args.data(), CU_LAUNCH_PARAM_BUFFER_SIZE, &sz, CU_LAUNCH_PARAM_END};
  return retc(cuLaunchKernel(f, c.grid.x, c.grid.y, c.grid.z, c.block.x, c.block.y, c.block.z, (unsigned)c.shmem,
                             (CUstream)c.stream, nullptr, extra));
}

API cudaError_t cudaFuncGetAttributes(struct cudaFuncAttributes* a, const void* func) {
  ENTER();
  if (!a) return ret(cudaErrorInvalidValue);
  CUfunction f;
  cudaError_t e = func_for(func, &f);
  if (e != cudaSuccess) return ret(e);
  memset(a, 0, sizeof *a);
  int v;
  cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f); a->sharedSizeBytes = (size_t)v;
  cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, f); a->constSizeBytes = (size_t)v;
  cuFuncGetAttribute(&v, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f); a->localSizeBytes = (size_t)v;
  cuFuncGetAttribute(&a->maxThreadsPerBlock, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f);
  cuFuncGetAttribute(&a->numRegs, CU_FUNC_ATTRIBUTE_NUM_REGS, f);
  cuFuncGetAttribute(&a->ptxVersion, CU_FUNC_ATTRIBUTE_PTX_VERSION, f);
  cuFuncGetAttribute(&a->binaryVersion, CU_FUNC_ATTRIBUTE_BINARY_VERSION, f);
  cuFuncGetAttribute(&a->maxDynamicSharedSizeBytes, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, f);
  cuFuncGetAttribute(&a->preferredShmemCarveout, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, f);
  return cudaSuccess;
}

API cudaError_t cudaFuncSetAttribute(const void* func, enum cudaFuncAttribute attr_, int value) {
  ENTER();
  CUfunction f;
  cudaError_t e = func_for(func, &f);
  if (e != cudaSuccess) return ret(e);
  return retc(cuFuncSetAttribute(f, (CUfunction_attribute)attr_, value));
}

API cudaError_t cudaFuncSetCacheConfig(const void* func, enum cudaFuncCache c) {
  ENTER();
  CUfunction f;
  cudaError_t e = func_for(func, &f);
  if (e != cudaSuccess) return ret(e);
  return retc(cuFuncSetCacheConfig(f, (CUfunc_cache)c));
}

API cudaError_t cudaFuncSetSharedMemConfig(const void* func, enum cudaSharedMemConfig c) {
  ENTER();
  CUfunction f;
  return ret(func_for(func, &f));
}

API cudaError_t cudaFuncGetName(const char** name, const void* func) {
  if (!name) return ret(cudaErrorInvalidValue);
  std::lock_guard<std::mutex> lk(R().mu);
  auto it = R().funcs.find(func);
  if (it == R().funcs.end()) return ret(cudaErrorInvalidDeviceFunction);
  *name = it->second->name.c_str();
  return cudaSuccess;
}

API cudaError_t cudaGetFuncBySymbol(cudaFunction_t* fp, const void* sym) {
  ENTER();
  if (!fp) return ret(cudaErrorInvalidValue);
  return ret(func_for(sym, (CUfunction*)fp));
}

API cudaError_t cudaGetKernel(cudaKernel_t* kp, const void* sym) {
  ENTER();
  if (!kp) return ret(cudaErrorInvalidValue);
  return ret(func_for(sym, (CUfunction*)kp));
}

API cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* nb, const void* func, int block, size_t dyn,
                                                                       unsigned int flags) {
  ENTER();
  CUfunction f;
  cudaError_t e = func_for(func, &f);
  if (e != cudaSuccess) return ret(e);
  return retc(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(nb, f, block, dyn, flags));
}
API cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* nb, const void* func, int block, size_t dyn) {
  return cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(nb, func, block, dyn, 0);
}
API cudaError_t cudaOccupancyAvailableDynamicSMemPerBlock(size_t* dyn, const void* func, int nb, int block) {
  ENTER();
  CUfunction f;
  cudaError_t e = func_for(func, &f);
  if (e != cudaSuccess) return ret(e);
  return retc(cuOccupancyAvailableDynamicSMemPerBlock(dyn, f, nb, block));
}

// ===========================================================================
// Mémoire
// ===========================================================================
API cudaError_t cudaMalloc(void** p, size_t size) {
  ENTER();
  if (!p) return ret(cudaErrorInvalidValue);
  if (size == 0) {
    *p = nullptr;
    return cudaSuccess;
  }
  CUdeviceptr d = 0;
  CUresult r = cuMemAlloc_v2(&d, size);
  if (r == CUDA_ERROR_OUT_OF_MEMORY) return ret(cudaErrorMemoryAllocation);
  if (r != CUDA_SUCCESS) return retc(r);
  *p = (void*)(uintptr_t)d;
  return cudaSuccess;
}

API cudaError_t cudaMallocManaged(void** p, size_t size, unsigned int flags) {
  ENTER();
  if (!p) return ret(cudaErrorInvalidValue);
  CUdeviceptr d = 0;
  CUresult r = cuMemAllocManaged(&d, size, flags);
  if (r == CUDA_ERROR_OUT_OF_MEMORY) return ret(cudaErrorMemoryAllocation);
  if (r != CUDA_SUCCESS) return retc(r);
  *p = (void*)(uintptr_t)d;
  return cudaSuccess;
}

API cudaError_t cudaHostAlloc(void** p, size_t size, unsigned int flags) {
  ENTER();
  if (!p) return ret(cudaErrorInvalidValue);
  CUresult r = cuMemHostAlloc(p, size, flags);
  if (r == CUDA_ERROR_OUT_OF_MEMORY) return ret(cudaErrorMemoryAllocation);
  return retc(r);
}
API cudaError_t cudaMallocHost(void** p, size_t size) { return cudaHostAlloc(p, size, 0); }

API cudaError_t cudaMallocPitch(void** p, size_t* pitch, size_t w, size_t h) {
  ENTER();
  if (!p || !pitch) return ret(cudaErrorInvalidValue);
  CUdeviceptr d = 0;
  CUresult r = cuMemAllocPitch_v2(&d, pitch, w, h, 4);
  if (r != CUDA_SUCCESS) return retc(r);
  *p = (void*)(uintptr_t)d;
  return cudaSuccess;
}

API cudaError_t cudaMalloc3D(struct cudaPitchedPtr* pp, struct cudaExtent ext) {
  if (!pp) return ret(cudaErrorInvalidValue);
  size_t pitch = 0;
  void* p = nullptr;
  cudaError_t e = cudaMallocPitch(&p, &pitch, ext.width, ext.height * ext.depth);
  if (e != cudaSuccess) return e;
  pp->ptr = p;
  pp->pitch = pitch;
  pp->xsize = ext.width;
  pp->ysize = ext.height;
  return cudaSuccess;
}

API cudaError_t cudaFree(void* p) {
  if (!p) return cudaSuccess;
  ENTER();
  CUresult r = cuMemFree_v2((CUdeviceptr)(uintptr_t)p);
  if (r == CUDA_ERROR_INVALID_VALUE) return ret(cudaErrorInvalidDevicePointer);
  return retc(r);
}

API cudaError_t cudaFreeHost(void* p) {
  if (!p) return cudaSuccess;
  ENTER();
  return retc(cuMemFreeHost(p));
}

API cudaError_t cudaHostRegister(void* p, size_t size, unsigned int flags) {
  ENTER();
  return retc(cuMemHostRegister_v2(p, size, flags));
}
API cudaError_t cudaHostUnregister(void* p) {
  ENTER();
  return retc(cuMemHostUnregister(p));
}
API cudaError_t cudaHostGetDevicePointer(void** pd, void* ph, unsigned int flags) {
  ENTER();
  if (!pd) return ret(cudaErrorInvalidValue);
  *pd = ph;
  return cudaSuccess;
}
API cudaError_t cudaHostGetFlags(unsigned int* f, void* p) {
  ENTER();
  return retc(cuMemHostGetFlags(f, p));
}
API cudaError_t cudaMemGetInfo(size_t* fr, size_t* tot) {
  ENTER();
  return retc(cuMemGetInfo_v2(fr, tot));
}

static cudaError_t do_copy(void* dst, const void* src, size_t n, int kind) {
  if (kind < 0 || kind > 4) return ret(cudaErrorInvalidMemcpyDirection);
  if (n == 0) return cudaSuccess;
  if (!dst || !src) return ret(cudaErrorInvalidValue);
  ENTER();
  return retc(cuMemcpy((CUdeviceptr)(uintptr_t)dst, (CUdeviceptr)(uintptr_t)src, n));
}

API cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, enum cudaMemcpyKind k) { return do_copy(dst, src, n, k); }
static cudaError_t do_copy_async(void* dst, const void* src, size_t n, int kind, cudaStream_t s) {
  if (kind < 0 || kind > 4) return ret(cudaErrorInvalidMemcpyDirection);
  if (n == 0) return cudaSuccess;
  if (!dst || !src) return ret(cudaErrorInvalidValue);
  ENTER();
  return retc(cuMemcpyAsync((CUdeviceptr)(uintptr_t)dst, (CUdeviceptr)(uintptr_t)src, n, cs(s)));
}
API cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, enum cudaMemcpyKind k, cudaStream_t s) {
  return do_copy_async(dst, src, n, k, s);
}
API cudaError_t cudaMemcpy_ptds(void* dst, const void* src, size_t n, enum cudaMemcpyKind k) { return do_copy(dst, src, n, k); }
API cudaError_t cudaMemcpyAsync_ptsz(void* dst, const void* src, size_t n, enum cudaMemcpyKind k, cudaStream_t s) {
  return do_copy_async(dst, src, n, k, s);
}
API cudaError_t cudaMemcpyPeer(void* dst, int dd, const void* src, int sd, size_t n) { return do_copy(dst, src, n, 4); }
API cudaError_t cudaMemcpyPeerAsync(void* dst, int dd, const void* src, int sd, size_t n, cudaStream_t s) {
  return do_copy_async(dst, src, n, 4, s);
}

API cudaError_t cudaMemcpy2D(void* dst, size_t dp, const void* src, size_t sp, size_t w, size_t h, enum cudaMemcpyKind k) {
  ENTER();
  if ((w > dp && h > 1) || (w > sp && h > 1)) return ret(cudaErrorInvalidPitchValue);
  for (size_t y = 0; y < h; y++) memmove((char*)dst + y * dp, (const char*)src + y * sp, w);
  return cudaSuccess;
}
API cudaError_t cudaMemcpy2DAsync(void* dst, size_t dp, const void* src, size_t sp, size_t w, size_t h,
                                  enum cudaMemcpyKind k, cudaStream_t s) {
  if ((w > dp && h > 1) || (w > sp && h > 1)) return ret(cudaErrorInvalidPitchValue);
  return enqueue(s, [=] { cudaMemcpy2D(dst, dp, src, sp, w, h, k); });
}

API cudaError_t cudaMemcpy3D(const struct cudaMemcpy3DParms* p) {
  ENTER();
  if (!p || p->srcArray || p->dstArray) return ret(cudaErrorInvalidValue);
  const cudaPitchedPtr& s = p->srcPtr;
  const cudaPitchedPtr& d = p->dstPtr;
  for (size_t z = 0; z < p->extent.depth; z++)
    for (size_t y = 0; y < p->extent.height; y++) {
      char* dst = (char*)d.ptr + ((p->dstPos.z + z) * d.ysize + p->dstPos.y + y) * d.pitch + p->dstPos.x;
      const char* src = (const char*)s.ptr + ((p->srcPos.z + z) * s.ysize + p->srcPos.y + y) * s.pitch + p->srcPos.x;
      memmove(dst, src, p->extent.width);
    }
  return cudaSuccess;
}
API cudaError_t cudaMemcpy3DAsync(const struct cudaMemcpy3DParms* p, cudaStream_t s) {
  if (!p || p->srcArray || p->dstArray) return ret(cudaErrorInvalidValue);
  cudaMemcpy3DParms c = *p;
  return enqueue(s, [c] { cudaMemcpy3D(&c); });
}

API cudaError_t cudaGetSymbolAddress(void** dp, const void* sym) {
  ENTER();
  if (!dp) return ret(cudaErrorInvalidValue);
  CUdeviceptr p;
  size_t sz;
  cudaError_t e = var_for(sym, &p, &sz);
  if (e != cudaSuccess) return ret(e);
  *dp = (void*)(uintptr_t)p;
  return cudaSuccess;
}

API cudaError_t cudaGetSymbolSize(size_t* size, const void* sym) {
  ENTER();
  if (!size) return ret(cudaErrorInvalidValue);
  CUdeviceptr p;
  cudaError_t e = var_for(sym, &p, size);
  return e == cudaSuccess ? e : ret(e);
}

API cudaError_t cudaMemcpyToSymbol(const void* sym, const void* src, size_t n, size_t off, enum cudaMemcpyKind k) {
  ENTER();
  CUdeviceptr p;
  size_t sz;
  cudaError_t e = var_for(sym, &p, &sz);
  if (e != cudaSuccess) return ret(e);
  if (off + n > sz) return ret(cudaErrorInvalidValue);
  memcpy((char*)(uintptr_t)p + off, src, n);
  return cudaSuccess;
}
API cudaError_t cudaMemcpyToSymbolAsync(const void* sym, const void* src, size_t n, size_t off, enum cudaMemcpyKind k,
                                        cudaStream_t s) {
  ENTER();
  CUdeviceptr p;
  size_t sz;
  cudaError_t e = var_for(sym, &p, &sz);
  if (e != cudaSuccess) return ret(e);
  if (off + n > sz) return ret(cudaErrorInvalidValue);
  return retc(cuMemcpyAsync(p + off, (CUdeviceptr)(uintptr_t)src, n, cs(s)));
}
API cudaError_t cudaMemcpyFromSymbol(void* dst, const void* sym, size_t n, size_t off, enum cudaMemcpyKind k) {
  ENTER();
  CUdeviceptr p;
  size_t sz;
  cudaError_t e = var_for(sym, &p, &sz);
  if (e != cudaSuccess) return ret(e);
  if (off + n > sz) return ret(cudaErrorInvalidValue);
  memcpy(dst, (const char*)(uintptr_t)p + off, n);
  return cudaSuccess;
}
API cudaError_t cudaMemcpyFromSymbolAsync(void* dst, const void* sym, size_t n, size_t off, enum cudaMemcpyKind k,
                                          cudaStream_t s) {
  ENTER();
  CUdeviceptr p;
  size_t sz;
  cudaError_t e = var_for(sym, &p, &sz);
  if (e != cudaSuccess) return ret(e);
  if (off + n > sz) return ret(cudaErrorInvalidValue);
  return retc(cuMemcpyAsync((CUdeviceptr)(uintptr_t)dst, p + off, n, cs(s)));
}

API cudaError_t cudaMemset(void* p, int v, size_t n) {
  ENTER();
  if (n && !p) return ret(cudaErrorInvalidValue);
  return retc(cuMemsetD8_v2((CUdeviceptr)(uintptr_t)p, (unsigned char)v, n));
}
API cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s) {
  ENTER();
  if (n && !p) return ret(cudaErrorInvalidValue);
  return retc(cuMemsetD8Async((CUdeviceptr)(uintptr_t)p, (unsigned char)v, n, cs(s)));
}
API cudaError_t cudaMemset2D(void* p, size_t pitch, int v, size_t w, size_t h) {
  ENTER();
  return retc(cuMemsetD2D8_v2((CUdeviceptr)(uintptr_t)p, pitch, (unsigned char)v, w, h));
}
API cudaError_t cudaMemset2DAsync(void* p, size_t pitch, int v, size_t w, size_t h, cudaStream_t s) {
  ENTER();
  return retc(cuMemsetD2D8Async((CUdeviceptr)(uintptr_t)p, pitch, (unsigned char)v, w, h, cs(s)));
}
API cudaError_t cudaMemset3D(struct cudaPitchedPtr pp, int v, struct cudaExtent ext) {
  ENTER();
  for (size_t z = 0; z < ext.depth; z++)
    for (size_t y = 0; y < ext.height; y++) memset((char*)pp.ptr + (z * pp.ysize + y) * pp.pitch, v, ext.width);
  return cudaSuccess;
}

API cudaError_t cudaMemPrefetchAsync(const void* p, size_t n, int dev, cudaStream_t s) { return cudaSuccess; }
API cudaError_t cudaMemPrefetchAsync_v2(const void* p, size_t n, void* loc, unsigned int flags, cudaStream_t s) { return cudaSuccess; }
API cudaError_t cudaMemAdvise(const void* p, size_t n, enum cudaMemoryAdvise a, int dev) { return cudaSuccess; }
API cudaError_t cudaMemAdvise_v2(const void* p, size_t n, enum cudaMemoryAdvise a, void* loc) { return cudaSuccess; }

API cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes* a, const void* ptr) {
  if (!a) return ret(cudaErrorInvalidValue);
  cudaError_t e = rt_init();
  if (e != cudaSuccess) return ret(e);
  rt_ctx();
  unsigned mt = 0;
  int dev = -2, managed = 0;
  CUdeviceptr p = (CUdeviceptr)(uintptr_t)ptr;
  if (cuPointerGetAttribute(&mt, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, p) != CUDA_SUCCESS) {
    a->type = cudaMemoryTypeUnregistered;
    a->device = -2;
    a->devicePointer = nullptr;
    a->hostPointer = (void*)ptr;
    return cudaSuccess;
  }
  cuPointerGetAttribute(&dev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, p);
  cuPointerGetAttribute(&managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, p);
  a->type = managed ? cudaMemoryTypeManaged : (mt == CU_MEMORYTYPE_HOST ? cudaMemoryTypeHost : cudaMemoryTypeDevice);
  a->device = dev;
  a->devicePointer = (void*)ptr;
  a->hostPointer = (a->type == cudaMemoryTypeDevice) ? nullptr : (void*)ptr;
  return cudaSuccess;
}

API cudaError_t cudaMallocAsync(void** p, size_t size, cudaStream_t s) { return cudaMalloc(p, size); }
API cudaError_t cudaFreeAsync(void* p, cudaStream_t s) { return cudaFree(p); }
API cudaError_t cudaMallocFromPoolAsync(void** p, size_t size, cudaMemPool_t pool, cudaStream_t s) { return cudaMalloc(p, size); }
API cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr a, void* v) {
  return retc(cuMemPoolSetAttribute((CUmemoryPool)pool, (CUmemPool_attribute)a, v));
}
API cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t pool, enum cudaMemPoolAttr a, void* v) {
  return retc(cuMemPoolGetAttribute((CUmemoryPool)pool, (CUmemPool_attribute)a, v));
}
API cudaError_t cudaMemPoolTrimTo(cudaMemPool_t pool, size_t keep) { return cudaSuccess; }

// ===========================================================================
// Divers / non supporté
// ===========================================================================
API cudaError_t cudaProfilerStart(void) { return cudaSuccess; }
API cudaError_t cudaProfilerStop(void) { return cudaSuccess; }
API cudaError_t cudaProfilerInitialize(const char*, const char*, int) { return cudaSuccess; }

API cudaError_t cudaIpcGetMemHandle(void* h, void* p) { return ret(cudaErrorNotSupported); }
API cudaError_t cudaIpcOpenMemHandle(void** p, char h[64], unsigned int flags) { return ret(cudaErrorNotSupported); }
API cudaError_t cudaIpcCloseMemHandle(void* p) { return ret(cudaErrorNotSupported); }
API cudaError_t cudaCreateTextureObject(cudaTextureObject_t* t, const void* r, const void* d, const void* v) {
  GE_WARN("cudart", "textures non supportées par gpuemu");
  return ret(cudaErrorNotSupported);
}
API cudaError_t cudaDestroyTextureObject(cudaTextureObject_t t) { return cudaSuccess; }
API cudaError_t cudaMallocArray(cudaArray_t* a, const struct cudaChannelFormatDesc* d, size_t w, size_t h, unsigned int f) {
  GE_WARN("cudart", "tableaux CUDA (cudaArray) non supportés par gpuemu");
  return ret(cudaErrorNotSupported);
}
API cudaError_t cudaFreeArray(cudaArray_t a) { return cudaSuccess; }
API struct cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, enum cudaChannelFormatKind f) {
  return cudaChannelFormatDesc{x, y, z, w, f};
}

}  // extern "C"
