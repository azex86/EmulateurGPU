// gpuemu — runtime HIP émulé : appareils, propriétés, attributs, erreurs, versions,
// contextes et accès pair à pair.
#include <dlfcn.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <set>

#include "hip_internal.h"

using namespace gpuemu;
using namespace gpuemu::hip;

namespace gpuemu::hip {

// ---------------------------------------------------------------------------
// Cible gfx -> nom d'architecture réaliste
// ---------------------------------------------------------------------------
void parse_gfx(const std::string& gfx, int* major, int* minor, int* stepping) {
  // « gfx90a » : majeur = chiffres sauf les deux derniers caractères, puis mineur, puis stepping (hex)
  *major = *minor = *stepping = 0;
  if (gfx.size() < 6 || gfx.compare(0, 3, "gfx") != 0) return;
  std::string v = gfx.substr(3);
  auto hexval = [](char c) { return isdigit((unsigned char)c) ? c - '0' : (tolower(c) - 'a' + 10); };
  *stepping = hexval(v.back());
  *minor = hexval(v[v.size() - 2]);
  *major = atoi(v.substr(0, v.size() - 2).c_str());
}

std::string make_arch_name(const std::string& gfx) {
  // Les cibles qui prennent en charge sramecc/xnack les exposent dans le « target ID »
  // (ex. MI300X : « gfx942:sramecc+:xnack- »). Les puces RDNA n'ont pas de suffixe.
  static const std::set<std::string> sramecc_xnack = {"gfx906", "gfx908", "gfx90a", "gfx940",
                                                      "gfx941", "gfx942", "gfx950"};
  static const std::set<std::string> xnack_only = {"gfx900", "gfx902", "gfx904", "gfx909", "gfx90c"};
  if (sramecc_xnack.count(gfx)) return gfx + ":sramecc+:xnack-";
  if (xnack_only.count(gfx)) return gfx + ":xnack-";
  return gfx;
}

namespace {

thread_local int t_current = 0;
thread_local hipError_t t_last_error = hipSuccess;

// Filtre de type CUDA_VISIBLE_DEVICES : liste d'index ou d'UUID séparés par des
// virgules ; l'analyse s'arrête au premier élément invalide (comme ROCm/CUDA).
std::vector<int> apply_visible(const std::vector<int>& in, const std::vector<Device>& all, const std::string& spec) {
  std::vector<int> out;
  size_t pos = 0;
  while (pos <= spec.size()) {
    size_t e = spec.find(',', pos);
    if (e == std::string::npos) e = spec.size();
    std::string item = str_trim(spec.substr(pos, e - pos));
    pos = e + 1;
    if (item.empty()) break;
    int found = -1;
    char* end = nullptr;
    long idx = strtol(item.c_str(), &end, 10);
    if (end && *end == 0) {
      if (idx < 0 || idx >= (long)in.size()) break;
      found = in[idx];
    } else {
      // UUID : « GPU-<16 hex> » (format ROCm) ou UUID complet gpuemu
      std::string u = str_lower(item);
      if (u.rfind("gpu-", 0) == 0) u = u.substr(4);
      for (int k : in)
        if (u == str_lower(all[k].unique_id_hex) || u == all[k].emu->uuid_plain) found = k;
      if (found < 0) break;
    }
    if (std::find(out.begin(), out.end(), found) != out.end()) break;  // doublon : arrêt
    out.push_back(found);
  }
  return out;
}

std::vector<Device>* build_devices() {
  auto* res = new std::vector<Device>();
  std::vector<Device> all;
  for (const EmuDevice* d : emu_devices_of(Vendor::AMD)) {
    Device dv;
    dv.emu = d;
    dv.prof = d->profile;
    dv.global_index = d->index;
    dv.gfx = d->profile->gfx_target.empty() ? "gfx942" : d->profile->gfx_target;
    dv.arch_name = make_arch_name(dv.gfx);
    parse_gfx(dv.gfx, &dv.gfx_major, &dv.gfx_minor, &dv.gfx_stepping);
    dv.cdna = dv.gfx_major == 9;
    char hex[17];
    for (int i = 0; i < 8; i++) snprintf(hex + 2 * i, 3, "%02x", d->uuid[i]);
    dv.unique_id_hex = hex;
    dv.warp_size = d->profile->warp_size ? d->profile->warp_size : (dv.cdna ? 64 : 32);
    all.push_back(dv);
  }
  std::vector<int> sel;
  for (int i = 0; i < (int)all.size(); i++) sel.push_back(i);
  std::string rocr = env_str("ROCR_VISIBLE_DEVICES");
  if (getenv("ROCR_VISIBLE_DEVICES")) sel = apply_visible(sel, all, rocr);
  const char* hv = getenv("HIP_VISIBLE_DEVICES");
  if (!hv) hv = getenv("CUDA_VISIBLE_DEVICES");
  if (hv) sel = apply_visible(sel, all, hv);
  for (int k : sel) {
    Device d = all[k];
    d.ordinal = (int)res->size();
    res->push_back(d);
  }
  GE_DEBUG(GE_HIP, "%zu appareil(s) AMD visibles par HIP", res->size());
  return res;
}

}  // namespace

const std::vector<Device>& devices() {
  static std::vector<Device>* d = build_devices();
  return *d;
}
int device_count() { return (int)devices().size(); }
const Device* device(int ordinal) {
  if (ordinal < 0 || ordinal >= device_count()) return nullptr;
  return &devices()[ordinal];
}
int current_device() { return t_current; }
void set_current_device(int ordinal) { t_current = ordinal; }

hipError_t ret(hipError_t e) {
  if (e != hipSuccess) {
    t_last_error = e;
    GE_DEBUG(GE_HIP, "erreur renvoyée : %s (%d)", hipGetErrorName(e), (int)e);
  }
  return e;
}

hipError_t check_init() { return device_count() > 0 ? hipSuccess : hipErrorNoDevice; }

}  // namespace gpuemu::hip

// ===========================================================================
// Erreurs
// ===========================================================================
namespace {
struct ErrInfo {
  hipError_t e;
  const char* name;
  const char* str;
};
// Textes identiques à ROCm 7.1 (hipGetErrorName / hipGetErrorString)
const ErrInfo kErrors[] = {
    {hipSuccess, "hipSuccess", "no error"},
    {hipErrorInvalidValue, "hipErrorInvalidValue", "invalid argument"},
    {hipErrorOutOfMemory, "hipErrorOutOfMemory", "out of memory"},
    {hipErrorNotInitialized, "hipErrorNotInitialized", "initialization error"},
    {hipErrorDeinitialized, "hipErrorDeinitialized", "driver shutting down"},
    {hipErrorProfilerDisabled, "hipErrorProfilerDisabled", "profiler disabled while using external profiling tool"},
    {hipErrorProfilerNotInitialized, "hipErrorProfilerNotInitialized", "profiler is not initialized"},
    {hipErrorProfilerAlreadyStarted, "hipErrorProfilerAlreadyStarted", "profiler already started"},
    {hipErrorProfilerAlreadyStopped, "hipErrorProfilerAlreadyStopped", "profiler already stopped"},
    {hipErrorInvalidConfiguration, "hipErrorInvalidConfiguration", "invalid configuration argument"},
    {hipErrorInvalidPitchValue, "hipErrorInvalidPitchValue", "invalid pitch argument"},
    {hipErrorInvalidSymbol, "hipErrorInvalidSymbol", "invalid device symbol"},
    {hipErrorInvalidDevicePointer, "hipErrorInvalidDevicePointer", "invalid device pointer"},
    {hipErrorInvalidMemcpyDirection, "hipErrorInvalidMemcpyDirection", "invalid copy direction for memcpy"},
    {hipErrorInsufficientDriver, "hipErrorInsufficientDriver", "driver version is insufficient for runtime version"},
    {hipErrorMissingConfiguration, "hipErrorMissingConfiguration", "__global__ function call is not configured"},
    {hipErrorPriorLaunchFailure, "hipErrorPriorLaunchFailure", "unspecified launch failure in prior launch"},
    {hipErrorInvalidDeviceFunction, "hipErrorInvalidDeviceFunction", "invalid device function"},
    {hipErrorNoDevice, "hipErrorNoDevice", "no ROCm-capable device is detected"},
    {hipErrorInvalidDevice, "hipErrorInvalidDevice", "invalid device ordinal"},
    {hipErrorInvalidImage, "hipErrorInvalidImage", "device kernel image is invalid"},
    {hipErrorInvalidContext, "hipErrorInvalidContext", "invalid device context"},
    {hipErrorContextAlreadyCurrent, "hipErrorContextAlreadyCurrent", "context is already current context"},
    {hipErrorMapFailed, "hipErrorMapFailed", "mapping of buffer object failed"},
    {hipErrorUnmapFailed, "hipErrorUnmapFailed", "unmapping of buffer object failed"},
    {hipErrorArrayIsMapped, "hipErrorArrayIsMapped", "array is mapped"},
    {hipErrorAlreadyMapped, "hipErrorAlreadyMapped", "resource already mapped"},
    {hipErrorNoBinaryForGpu, "hipErrorNoBinaryForGpu", "no kernel image is available for execution on the device"},
    {hipErrorAlreadyAcquired, "hipErrorAlreadyAcquired", "resource already acquired"},
    {hipErrorNotMapped, "hipErrorNotMapped", "resource not mapped"},
    {hipErrorNotMappedAsArray, "hipErrorNotMappedAsArray", "resource not mapped as array"},
    {hipErrorNotMappedAsPointer, "hipErrorNotMappedAsPointer", "resource not mapped as pointer"},
    {hipErrorECCNotCorrectable, "hipErrorECCNotCorrectable", "uncorrectable ECC error encountered"},
    {hipErrorUnsupportedLimit, "hipErrorUnsupportedLimit", "limit is not supported on this architecture"},
    {hipErrorContextAlreadyInUse, "hipErrorContextAlreadyInUse",
     "exclusive-thread device already in use by a different thread"},
    {hipErrorPeerAccessUnsupported, "hipErrorPeerAccessUnsupported",
     "peer access is not supported between these two devices"},
    {hipErrorInvalidKernelFile, "hipErrorInvalidKernelFile", "invalid kernel file"},
    {hipErrorInvalidGraphicsContext, "hipErrorInvalidGraphicsContext", "invalid OpenGL or DirectX context"},
    {hipErrorInvalidSource, "hipErrorInvalidSource", "device kernel image is invalid"},
    {hipErrorFileNotFound, "hipErrorFileNotFound", "file not found"},
    {hipErrorSharedObjectSymbolNotFound, "hipErrorSharedObjectSymbolNotFound", "shared object symbol not found"},
    {hipErrorSharedObjectInitFailed, "hipErrorSharedObjectInitFailed", "shared object initialization failed"},
    {hipErrorOperatingSystem, "hipErrorOperatingSystem", "OS call failed or operation not supported on this OS"},
    {hipErrorInvalidHandle, "hipErrorInvalidHandle", "invalid resource handle"},
    {hipErrorIllegalState, "hipErrorIllegalState", "the operation cannot be performed in the present state"},
    {hipErrorNotFound, "hipErrorNotFound", "named symbol not found"},
    {hipErrorNotReady, "hipErrorNotReady", "device not ready"},
    {hipErrorIllegalAddress, "hipErrorIllegalAddress", "an illegal memory access was encountered"},
    {hipErrorLaunchOutOfResources, "hipErrorLaunchOutOfResources", "too many resources requested for launch"},
    {hipErrorLaunchTimeOut, "hipErrorLaunchTimeOut", "the launch timed out and was terminated"},
    {hipErrorPeerAccessAlreadyEnabled, "hipErrorPeerAccessAlreadyEnabled", "peer access is already enabled"},
    {hipErrorPeerAccessNotEnabled, "hipErrorPeerAccessNotEnabled", "peer access has not been enabled"},
    {hipErrorSetOnActiveProcess, "hipErrorSetOnActiveProcess", "cannot set while device is active in this process"},
    {hipErrorContextIsDestroyed, "hipErrorContextIsDestroyed", "context is destroyed"},
    {hipErrorAssert, "hipErrorAssert", "device-side assert triggered"},
    {hipErrorHostMemoryAlreadyRegistered, "hipErrorHostMemoryAlreadyRegistered",
     "part or all of the requested memory range is already mapped"},
    {hipErrorHostMemoryNotRegistered, "hipErrorHostMemoryNotRegistered",
     "pointer does not correspond to a registered memory region"},
    {hipErrorLaunchFailure, "hipErrorLaunchFailure", "unspecified launch failure"},
    {hipErrorCooperativeLaunchTooLarge, "hipErrorCooperativeLaunchTooLarge", "too many blocks in cooperative launch"},
    {hipErrorNotSupported, "hipErrorNotSupported", "operation not supported"},
    {hipErrorStreamCaptureUnsupported, "hipErrorStreamCaptureUnsupported",
     "operation not permitted when stream is capturing"},
    {hipErrorStreamCaptureInvalidated, "hipErrorStreamCaptureInvalidated",
     "operation failed due to a previous error during capture"},
    {hipErrorStreamCaptureMerge, "hipErrorStreamCaptureMerge",
     "operation would result in a merge of separate capture sequences"},
    {hipErrorStreamCaptureUnmatched, "hipErrorStreamCaptureUnmatched",
     "capture was not ended in the same stream as it began"},
    {hipErrorStreamCaptureUnjoined, "hipErrorStreamCaptureUnjoined", "capturing stream has unjoined work"},
    {hipErrorStreamCaptureIsolation, "hipErrorStreamCaptureIsolation",
     "dependency created on uncaptured work in another stream"},
    {hipErrorStreamCaptureImplicit, "hipErrorStreamCaptureImplicit",
     "operation would make the legacy stream depend on a capturing blocking stream"},
    {hipErrorCapturedEvent, "hipErrorCapturedEvent",
     "operation not permitted on an event last recorded in a capturing stream"},
    {hipErrorStreamCaptureWrongThread, "hipErrorStreamCaptureWrongThread",
     "attempt to terminate a thread-local capture sequence from another thread"},
    {hipErrorGraphExecUpdateFailure, "hipErrorGraphExecUpdateFailure",
     "the graph update was not performed because it included changes which violated constraints specific to "
     "instantiated graph update"},
    {hipErrorRuntimeMemory, "hipErrorRuntimeMemory", "runtime memory call returned error"},
    {hipErrorRuntimeOther, "hipErrorRuntimeOther", "runtime call other than memory returned error"},
    {hipErrorTbd, "hipErrorTbd", "unknown error"},
};
const ErrInfo* find_err(hipError_t e) {
  for (auto& x : kErrors)
    if (x.e == e) return &x;
  return nullptr;
}
}  // namespace

GPUEMU_EXPORT const char* hipGetErrorName(hipError_t e) {
  const ErrInfo* x = find_err(e);
  return x ? x->name : "hipErrorUnknown";
}
GPUEMU_EXPORT const char* hipGetErrorString(hipError_t e) {
  const ErrInfo* x = find_err(e);
  return x ? x->str : "unknown error";
}
GPUEMU_EXPORT hipError_t hipDrvGetErrorName(hipError_t e, const char** s) {
  if (!s) return ret(hipErrorInvalidValue);
  const ErrInfo* x = find_err(e);
  if (!x && e != hipErrorUnknown) {
    *s = "hipErrorUnknown";
    return ret(hipErrorInvalidValue);
  }
  *s = x ? x->name : "hipErrorUnknown";
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDrvGetErrorString(hipError_t e, const char** s) {
  if (!s) return ret(hipErrorInvalidValue);
  const ErrInfo* x = find_err(e);
  if (!x && e != hipErrorUnknown) {
    *s = "unknown error";
    return ret(hipErrorInvalidValue);
  }
  *s = x ? x->str : "unknown error";
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipGetLastError(void) {
  hipError_t e = gpuemu::hip::t_last_error;
  gpuemu::hip::t_last_error = hipSuccess;
  return e;
}
GPUEMU_EXPORT hipError_t hipPeekAtLastError(void) { return gpuemu::hip::t_last_error; }
GPUEMU_EXPORT hipError_t hipExtGetLastError(void) { return hipGetLastError(); }

// ===========================================================================
// Initialisation, versions
// ===========================================================================
static int hip_version_number() {
  const EmuConfig& c = emu_config();
  return c.hip_version_major * 10000000 + c.hip_version_minor * 100000 + c.hip_version_patch;
}

GPUEMU_EXPORT hipError_t hipInit(unsigned int flags) {
  if (flags != 0) return ret(hipErrorInvalidValue);
  return ret(check_init());
}
GPUEMU_EXPORT hipError_t hipDriverGetVersion(int* v) {
  if (!v) return ret(hipErrorInvalidValue);
  *v = hip_version_number();
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipRuntimeGetVersion(int* v) {
  if (!v) return ret(hipErrorInvalidValue);
  *v = hip_version_number();
  return hipSuccess;
}

// hipGetProcAddress : résolution dans NOTRE bibliothèque.
static void* self_symbol(const char* name) {
  static void* self = [] {
    Dl_info info;
    if (dladdr((void*)&hipInit, &info) && info.dli_fname) return dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    return (void*)nullptr;
  }();
  return self ? dlsym(self, name) : nullptr;
}

GPUEMU_EXPORT hipError_t hipGetProcAddress(const char* symbol, void** pfn, int hipVersion, uint64_t flags,
                                           hipDriverProcAddressQueryResult* status) {
  if (!symbol || !pfn) return ret(hipErrorInvalidValue);
  *pfn = nullptr;
  void* p = nullptr;
  if (flags & 0x2) p = self_symbol((std::string(symbol) + "_spt").c_str());  // HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM
  if (!p) p = self_symbol(symbol);
  if (!p) {
    if (status) *status = HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    return ret(hipErrorNotFound);
  }
  // hipVersion (ex. 602 pour 6.2) : tous les points d'entrée exportés existent depuis
  // au plus la version de la bibliothèque ; on n'impose pas de version minimale.
  (void)hipVersion;
  *pfn = p;
  if (status) *status = HIP_GET_PROC_ADDRESS_SUCCESS;
  return hipSuccess;
}

// hipGetDriverEntryPoint (ROCm 7.1) : enum hipDriverEntryPointQueryResult identique.
GPUEMU_EXPORT hipError_t hipGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags,
                                                hipDriverProcAddressQueryResult* status) {
  return hipGetProcAddress(symbol, funcPtr, 0, flags, status);
}
GPUEMU_EXPORT hipError_t hipGetDriverEntryPoint_spt(const char* symbol, void** funcPtr, unsigned long long flags,
                                                    hipDriverProcAddressQueryResult* status) {
  return hipGetDriverEntryPoint(symbol, funcPtr, flags | 0x2, status);
}

// ===========================================================================
// Gestion des appareils
// ===========================================================================
GPUEMU_EXPORT hipError_t hipGetDeviceCount(int* count) {
  if (!count) return ret(hipErrorInvalidValue);
  *count = device_count();
  return ret(*count > 0 ? hipSuccess : hipErrorNoDevice);
}

GPUEMU_EXPORT hipError_t hipSetDevice(int id) {
  if (hipError_t e = check_init()) return ret(e);
  if (!device(id)) return ret(hipErrorInvalidDevice);
  set_current_device(id);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipGetDevice(int* id) {
  if (!id) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  *id = current_device();
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipSetValidDevices(int* arr, int len) {
  if (len < 0 || (len > 0 && !arr)) return ret(hipErrorInvalidValue);
  for (int i = 0; i < len; i++)
    if (!device(arr[i])) return ret(hipErrorInvalidDevice);
  if (len > 0) set_current_device(arr[0]);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDeviceGet(hipDevice_t* dev, int ordinal) {
  if (!dev) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  if (!device(ordinal)) return ret(hipErrorInvalidDevice);
  *dev = ordinal;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDeviceGetName(char* name, int len, hipDevice_t d) {
  if (!name || len <= 0) return ret(hipErrorInvalidValue);
  const Device* dv = device(d);
  if (!dv) return ret(hipErrorInvalidDevice);
  copy_cstr(name, (size_t)len, dv->prof->name);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t d) {
  if (!uuid) return ret(hipErrorInvalidValue);
  const Device* dv = device(d);
  if (!dv) return ret(hipErrorInvalidDevice);
  // ROCm : les 16 octets sont les caractères ASCII de l'identifiant unique (cf. rocminfo « Uuid: GPU-xxxx »).
  memcpy(uuid->bytes, dv->unique_id_hex.data(), 16);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDeviceTotalMem(size_t* bytes, hipDevice_t d) {
  if (!bytes) return ret(hipErrorInvalidValue);
  const Device* dv = device(d);
  if (!dv) return ret(hipErrorInvalidDevice);
  *bytes = dv->emu->vram_bytes;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDeviceComputeCapability(int* major, int* minor, hipDevice_t d) {
  if (!major || !minor) return ret(hipErrorInvalidValue);
  const Device* dv = device(d);
  if (!dv) return ret(hipErrorInvalidDevice);
  *major = dv->gfx_major;
  *minor = dv->gfx_minor;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDeviceGetPCIBusId(char* pciBusId, int len, int d) {
  if (!pciBusId || len <= 0) return ret(hipErrorInvalidValue);
  const Device* dv = device(d);
  if (!dv) return ret(hipErrorInvalidDevice);
  if ((size_t)len < dv->emu->pci_bus_id.size() + 1) return ret(hipErrorInvalidValue);
  copy_cstr(pciBusId, (size_t)len, dv->emu->pci_bus_id);  // « 0000:c1:00.0 » (minuscules, comme ROCm)
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDeviceGetByPCIBusId(int* d, const char* busId) {
  if (!d || !busId) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  unsigned dom = 0, bus = 0, dev = 0, fn = 0;
  int n = sscanf(busId, "%x:%x:%x.%x", &dom, &bus, &dev, &fn);
  if (n < 3) {
    dom = 0;
    n = sscanf(busId, "%x:%x.%x", &bus, &dev, &fn);
    if (n < 2) return ret(hipErrorInvalidValue);
  }
  for (auto& dv : devices())
    if ((unsigned)dv.emu->pci_domain == dom && (unsigned)dv.emu->pci_bus == bus && (unsigned)dv.emu->pci_dev == dev) {
      *d = dv.ordinal;
      return hipSuccess;
    }
  return ret(hipErrorInvalidDevice);
}

GPUEMU_EXPORT hipError_t hipDeviceSynchronize(void) {
  if (hipError_t e = check_init()) return ret(e);
  return ret(take_pending_error(current_device()));
}

GPUEMU_EXPORT hipError_t hipDeviceReset(void) {
  if (hipError_t e = check_init()) return ret(e);
  free_device_allocations(current_device());
  return hipSuccess;
}

namespace {
std::mutex g_cfg_mu;
size_t g_stack_limit = 1024;
size_t g_heap_limit = 8 << 20;
hipFuncCache_t g_cache_cfg = hipFuncCachePreferNone;
hipSharedMemConfig g_smem_cfg = hipSharedMemBankSizeFourByte;
unsigned g_device_flags = hipDeviceScheduleAuto;
std::set<std::pair<int, int>> g_peer;  // (appareil, pair) avec accès activé
}  // namespace

GPUEMU_EXPORT hipError_t hipDeviceGetLimit(size_t* v, enum hipLimit_t limit) {
  if (!v) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  std::lock_guard<std::mutex> lk(g_cfg_mu);
  switch (limit) {
    case hipLimitStackSize: *v = g_stack_limit; return hipSuccess;
    case hipLimitMallocHeapSize: *v = g_heap_limit; return hipSuccess;
    case hipLimitPrintfFifoSize: return ret(hipErrorUnsupportedLimit);  // comme ROCm 7.1
    default: return ret(hipErrorUnsupportedLimit);
  }
}

GPUEMU_EXPORT hipError_t hipDeviceSetLimit(enum hipLimit_t limit, size_t value) {
  if (hipError_t e = check_init()) return ret(e);
  std::lock_guard<std::mutex> lk(g_cfg_mu);
  switch (limit) {
    case hipLimitStackSize: g_stack_limit = value; return hipSuccess;
    case hipLimitMallocHeapSize: g_heap_limit = value; return hipSuccess;
    case hipLimitPrintfFifoSize: return hipSuccess;
    default: return ret(hipErrorUnsupportedLimit);
  }
}

GPUEMU_EXPORT hipError_t hipDeviceGetCacheConfig(hipFuncCache_t* c) {
  if (!c) return ret(hipErrorInvalidValue);
  *c = g_cache_cfg;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDeviceSetCacheConfig(hipFuncCache_t c) {
  g_cache_cfg = c;
  return ret(check_init());
}
GPUEMU_EXPORT hipError_t hipDeviceGetSharedMemConfig(hipSharedMemConfig* c) {
  if (!c) return ret(hipErrorInvalidValue);
  *c = g_smem_cfg;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDeviceSetSharedMemConfig(hipSharedMemConfig c) {
  g_smem_cfg = c;
  return ret(check_init());
}
GPUEMU_EXPORT hipError_t hipDeviceGetStreamPriorityRange(int* least, int* greatest) {
  // ROCm 7.1 : priorités 1 (basse) .. -1 (haute)
  if (least) *least = 1;
  if (greatest) *greatest = -1;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipSetDeviceFlags(unsigned flags) {
  if (hipError_t e = check_init()) return ret(e);
  if (flags & ~(unsigned)(hipDeviceScheduleMask | hipDeviceMapHost | hipDeviceLmemResizeToMax))
    return ret(hipErrorInvalidValue);
  g_device_flags = flags;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipGetDeviceFlags(unsigned int* flags) {
  if (!flags) return ret(hipErrorInvalidValue);
  *flags = g_device_flags;
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// Propriétés
// ---------------------------------------------------------------------------
namespace {
unsigned int g_hdp_regs[2] = {0, 0};  // registres HDP factices (écritures sans effet)

int number_of_xccs(const Device& d) {
  if (d.gfx == "gfx942" || d.gfx == "gfx940" || d.gfx == "gfx941" || d.gfx == "gfx950")
    return d.prof->compute_units >= 300 ? 8 : (d.prof->compute_units >= 200 ? 6 : 1);
  return 1;
}

void fill_props(const Device& d, hipDeviceProp_tR0600* p) {
  const GpuProfile& g = *d.prof;
  memset(p, 0, sizeof *p);
  copy_cstr(p->name, sizeof p->name, g.name);
  memcpy(p->uuid.bytes, d.unique_id_hex.data(), 16);
  p->totalGlobalMem = d.emu->vram_bytes;
  p->sharedMemPerBlock = g.shared_mem_per_block;
  p->regsPerBlock = g.regs_per_block;
  p->warpSize = d.warp_size;
  p->memPitch = INT_MAX;
  p->maxThreadsPerBlock = g.max_threads_per_block;
  p->maxThreadsDim[0] = p->maxThreadsDim[1] = p->maxThreadsDim[2] = 1024;  // AMD : 1024 dans les 3 dimensions
  p->maxGridSize[0] = (int)std::min<int64_t>(g.max_grid_dim[0], INT_MAX);
  p->maxGridSize[1] = (int)std::min<int64_t>(g.max_grid_dim[1], INT_MAX);
  p->maxGridSize[2] = (int)std::min<int64_t>(g.max_grid_dim[2], INT_MAX);
  p->clockRate = g.boost_clock_mhz * 1000;
  p->totalConstMem = g.const_mem;
  p->major = d.gfx_major;
  p->minor = d.gfx_minor;
  p->textureAlignment = 256;
  p->texturePitchAlignment = 256;
  p->deviceOverlap = 1;
  p->multiProcessorCount = g.compute_units;
  p->kernelExecTimeoutEnabled = 0;
  p->integrated = g.integrated ? 1 : 0;
  p->canMapHostMemory = 1;
  p->computeMode = hipComputeModeDefault;
  p->maxTexture1D = 16384;
  p->maxTexture1DMipmap = INT_MAX;
  p->maxTexture1DLinear = INT_MAX;
  p->maxTexture2D[0] = p->maxTexture2D[1] = 16384;
  p->maxTexture2DLinear[0] = p->maxTexture2DLinear[1] = 16384;
  p->maxTexture2DLinear[2] = 262144;
  p->maxTexture3D[0] = p->maxTexture3D[1] = 16384;
  p->maxTexture3D[2] = 8192;
  p->maxTexture1DLayered[0] = 16384;
  p->maxTexture1DLayered[1] = 8192;
  p->maxTexture2DLayered[0] = p->maxTexture2DLayered[1] = 16384;
  p->maxTexture2DLayered[2] = 8192;
  p->maxSurface1D = 16384;
  p->maxSurface2D[0] = p->maxSurface2D[1] = 16384;
  p->maxSurface3D[0] = p->maxSurface3D[1] = 16384;
  p->maxSurface3D[2] = 8192;
  p->maxSurface1DLayered[0] = 16384;
  p->maxSurface1DLayered[1] = 8192;
  p->maxSurface2DLayered[0] = p->maxSurface2DLayered[1] = 16384;
  p->maxSurface2DLayered[2] = 8192;
  p->surfaceAlignment = 256;
  p->concurrentKernels = 1;
  p->ECCEnabled = g.ecc ? 1 : 0;
  p->pciBusID = d.emu->pci_bus;
  p->pciDeviceID = d.emu->pci_dev;
  p->pciDomainID = d.emu->pci_domain;
  p->tccDriver = 0;
  p->asyncEngineCount = 8;
  p->unifiedAddressing = 1;
  p->memoryClockRate = g.memory_clock_mhz * 1000;
  p->memoryBusWidth = g.memory_bus_width;
  p->l2CacheSize = (int)g.l2_cache_bytes;
  p->persistingL2CacheMaxSize = (int)g.l2_cache_bytes;
  p->maxThreadsPerMultiProcessor = g.max_threads_per_cu;
  p->streamPrioritiesSupported = 1;
  p->globalL1CacheSupported = 1;
  p->localL1CacheSupported = 1;
  p->sharedMemPerMultiprocessor = g.shared_mem_per_cu;
  p->regsPerMultiprocessor = g.regs_per_cu;
  p->managedMemory = 1;
  p->isMultiGpuBoard = 0;
  p->multiGpuBoardGroupID = 0;
  p->hostNativeAtomicSupported = 1;
  p->singleToDoublePrecisionPerfRatio = 0;
  p->pageableMemoryAccess = 0;
  p->concurrentManagedAccess = 1;
  p->computePreemptionSupported = 0;
  p->canUseHostPointerForRegisteredMem = 1;
  p->cooperativeLaunch = 1;
  p->cooperativeMultiDeviceLaunch = 1;
  p->sharedMemPerBlockOptin = g.shared_mem_per_block_optin;
  p->pageableMemoryAccessUsesHostPageTables = 0;
  p->directManagedMemAccessFromHost = 0;
  p->maxBlocksPerMultiProcessor = g.max_blocks_per_cu;
  p->accessPolicyMaxWindowSize = 0;
  p->reservedSharedMemPerBlock = 0;
  p->hostRegisterSupported = 1;
  p->sparseHipArraySupported = 0;
  p->hostRegisterReadOnlySupported = 0;
  p->timelineSemaphoreInteropSupported = 0;
  p->memoryPoolsSupported = 1;
  p->gpuDirectRDMASupported = d.cdna ? 1 : 0;
  p->memoryPoolSupportedHandleTypes = 0;
  p->ipcEventSupported = 1;
  copy_cstr(p->gcnArchName, sizeof p->gcnArchName, d.arch_name);
  p->maxSharedMemoryPerMultiProcessor = g.shared_mem_per_cu;
  p->clockInstructionRate = d.gfx_major >= 10 ? 1000000 : 100000;
  uint32_t arch_bits = 0x97ff;  // valeur observée sur ROCm 7.1 (atomiques, doubles, vote/ballot/shuffle, 3D...)
  memcpy(&p->arch, &arch_bits, sizeof arch_bits);
  p->hdpMemFlushCntl = &g_hdp_regs[0];
  p->hdpRegFlushCntl = &g_hdp_regs[1];
  p->isLargeBar = 1;
  p->asicRevision = 0;  // stepping de la puce (HSA_AMD_AGENT_INFO_ASIC_REVISION), pas la révision PCI
}

void to_r0000(const hipDeviceProp_tR0600& a, const Device& d, hipDeviceProp_tR0000* b) {
  memset(b, 0, sizeof *b);
  memcpy(b->name, a.name, sizeof b->name);
  b->totalGlobalMem = a.totalGlobalMem;
  b->sharedMemPerBlock = a.sharedMemPerBlock;
  b->regsPerBlock = a.regsPerBlock;
  b->warpSize = a.warpSize;
  b->maxThreadsPerBlock = a.maxThreadsPerBlock;
  memcpy(b->maxThreadsDim, a.maxThreadsDim, sizeof b->maxThreadsDim);
  memcpy(b->maxGridSize, a.maxGridSize, sizeof b->maxGridSize);
  b->clockRate = a.clockRate;
  b->memoryClockRate = a.memoryClockRate;
  b->memoryBusWidth = a.memoryBusWidth;
  b->totalConstMem = a.totalConstMem;
  b->major = a.major;
  b->minor = a.minor;
  b->multiProcessorCount = a.multiProcessorCount;
  b->l2CacheSize = a.l2CacheSize;
  b->maxThreadsPerMultiProcessor = a.maxThreadsPerMultiProcessor;
  b->computeMode = a.computeMode;
  b->clockInstructionRate = a.clockInstructionRate;
  b->arch = a.arch;
  b->concurrentKernels = a.concurrentKernels;
  b->pciDomainID = a.pciDomainID;
  b->pciBusID = a.pciBusID;
  b->pciDeviceID = a.pciDeviceID;
  b->maxSharedMemoryPerMultiProcessor = a.maxSharedMemoryPerMultiProcessor;
  b->isMultiGpuBoard = a.isMultiGpuBoard;
  b->canMapHostMemory = a.canMapHostMemory;
  // gcnArch historique : « gfx90a » -> 910, « gfx942 » -> 942, « gfx1100 » -> 1100
  b->gcnArch = d.gfx_major * 100 + d.gfx_minor * 10 + d.gfx_stepping;
  memcpy(b->gcnArchName, a.gcnArchName, sizeof b->gcnArchName);
  b->integrated = a.integrated;
  b->cooperativeLaunch = a.cooperativeLaunch;
  b->cooperativeMultiDeviceLaunch = a.cooperativeMultiDeviceLaunch;
  b->maxTexture1DLinear = a.maxTexture1DLinear;
  b->maxTexture1D = a.maxTexture1D;
  memcpy(b->maxTexture2D, a.maxTexture2D, sizeof b->maxTexture2D);
  memcpy(b->maxTexture3D, a.maxTexture3D, sizeof b->maxTexture3D);
  b->hdpMemFlushCntl = a.hdpMemFlushCntl;
  b->hdpRegFlushCntl = a.hdpRegFlushCntl;
  b->memPitch = a.memPitch;
  b->textureAlignment = a.textureAlignment;
  b->texturePitchAlignment = a.texturePitchAlignment;
  b->kernelExecTimeoutEnabled = a.kernelExecTimeoutEnabled;
  b->ECCEnabled = a.ECCEnabled;
  b->tccDriver = a.tccDriver;
  b->cooperativeMultiDeviceUnmatchedFunc = a.cooperativeMultiDeviceUnmatchedFunc;
  b->cooperativeMultiDeviceUnmatchedGridDim = a.cooperativeMultiDeviceUnmatchedGridDim;
  b->cooperativeMultiDeviceUnmatchedBlockDim = a.cooperativeMultiDeviceUnmatchedBlockDim;
  b->cooperativeMultiDeviceUnmatchedSharedMem = a.cooperativeMultiDeviceUnmatchedSharedMem;
  b->isLargeBar = a.isLargeBar;
  b->asicRevision = a.asicRevision;
  b->managedMemory = a.managedMemory;
  b->directManagedMemAccessFromHost = a.directManagedMemAccessFromHost;
  b->concurrentManagedAccess = a.concurrentManagedAccess;
  b->pageableMemoryAccess = a.pageableMemoryAccess;
  b->pageableMemoryAccessUsesHostPageTables = a.pageableMemoryAccessUsesHostPageTables;
}
}  // namespace

GPUEMU_EXPORT hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int id) {
  if (!prop) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  const Device* d = device(id);
  if (!d) return ret(hipErrorInvalidDevice);
  fill_props(*d, prop);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipGetDevicePropertiesR0000(hipDeviceProp_tR0000* prop, int id) {
  if (!prop) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  const Device* d = device(id);
  if (!d) return ret(hipErrorInvalidDevice);
  hipDeviceProp_tR0600 a;
  fill_props(*d, &a);
  to_r0000(a, *d, prop);
  return hipSuccess;
}

// Symbole historique (binaires compilés avec ROCm <= 5.x) : disposition R0000.
#undef hipGetDeviceProperties
GPUEMU_EXPORT hipError_t hipGetDeviceProperties(hipDeviceProp_tR0000* prop, int id) {
  return hipGetDevicePropertiesR0000(prop, id);
}

static hipError_t choose_device(int* device_out, const char* name, int major, int minor, size_t mem, int mpc) {
  if (!device_out) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  int best = 0, best_score = -1;
  for (auto& d : devices()) {
    int score = 0;
    if (name && name[0] && d.prof->name == name) score += 8;
    if (major && d.gfx_major == major) score += 4;
    if (major && d.gfx_major == major && d.gfx_minor == minor) score += 2;
    if (mem && d.emu->vram_bytes >= mem) score += 1;
    if (mpc && d.prof->compute_units >= mpc) score += 1;
    if (score > best_score) {
      best_score = score;
      best = d.ordinal;
    }
  }
  *device_out = best;
  return hipSuccess;
}

#undef hipChooseDevice
GPUEMU_EXPORT hipError_t hipChooseDeviceR0600(int* dev, const hipDeviceProp_tR0600* p) {
  if (!p) return ret(hipErrorInvalidValue);
  return choose_device(dev, p->name, p->major, p->minor, p->totalGlobalMem, p->multiProcessorCount);
}
GPUEMU_EXPORT hipError_t hipChooseDeviceR0000(int* dev, const hipDeviceProp_tR0000* p) {
  if (!p) return ret(hipErrorInvalidValue);
  return choose_device(dev, p->name, p->major, p->minor, p->totalGlobalMem, p->multiProcessorCount);
}
GPUEMU_EXPORT hipError_t hipChooseDevice(int* dev, const hipDeviceProp_tR0000* p) { return hipChooseDeviceR0000(dev, p); }

// ---------------------------------------------------------------------------
// Attributs
// ---------------------------------------------------------------------------
GPUEMU_EXPORT hipError_t hipDeviceGetAttribute(int* pi, hipDeviceAttribute_t attr, int id) {
  if (!pi) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  const Device* d = device(id);
  if (!d) return ret(hipErrorInvalidDevice);
  hipDeviceProp_tR0600 p;
  fill_props(*d, &p);
  auto clamp = [](size_t v) { return (int)std::min<size_t>(v, INT_MAX); };
  switch (attr) {
    case hipDeviceAttributeEccEnabled: *pi = p.ECCEnabled; break;
    case hipDeviceAttributeAccessPolicyMaxWindowSize: *pi = p.accessPolicyMaxWindowSize; break;
    case hipDeviceAttributeAsyncEngineCount: *pi = p.asyncEngineCount; break;
    case hipDeviceAttributeCanMapHostMemory: *pi = p.canMapHostMemory; break;
    case hipDeviceAttributeCanUseHostPointerForRegisteredMem: *pi = p.canUseHostPointerForRegisteredMem; break;
    case hipDeviceAttributeClockRate: *pi = p.clockRate; break;
    case hipDeviceAttributeComputeMode: *pi = p.computeMode; break;
    case hipDeviceAttributeComputePreemptionSupported: *pi = p.computePreemptionSupported; break;
    case hipDeviceAttributeConcurrentKernels: *pi = p.concurrentKernels; break;
    case hipDeviceAttributeConcurrentManagedAccess: *pi = p.concurrentManagedAccess; break;
    case hipDeviceAttributeCooperativeLaunch: *pi = p.cooperativeLaunch; break;
    case hipDeviceAttributeCooperativeMultiDeviceLaunch: *pi = p.cooperativeMultiDeviceLaunch; break;
    case hipDeviceAttributeDeviceOverlap: *pi = p.deviceOverlap; break;
    case hipDeviceAttributeDirectManagedMemAccessFromHost: *pi = p.directManagedMemAccessFromHost; break;
    case hipDeviceAttributeGlobalL1CacheSupported: *pi = p.globalL1CacheSupported; break;
    case hipDeviceAttributeHostNativeAtomicSupported: *pi = p.hostNativeAtomicSupported; break;
    case hipDeviceAttributeIntegrated: *pi = p.integrated; break;
    case hipDeviceAttributeIsMultiGpuBoard: *pi = p.isMultiGpuBoard; break;
    case hipDeviceAttributeKernelExecTimeout: *pi = p.kernelExecTimeoutEnabled; break;
    case hipDeviceAttributeL2CacheSize: *pi = p.l2CacheSize; break;
    case hipDeviceAttributeLocalL1CacheSupported: *pi = p.localL1CacheSupported; break;
    case hipDeviceAttributeLuid: *pi = 0; break;
    case hipDeviceAttributeLuidDeviceNodeMask: *pi = 0; break;
    case hipDeviceAttributeComputeCapabilityMajor: *pi = p.major; break;
    case hipDeviceAttributeManagedMemory: *pi = p.managedMemory; break;
    case hipDeviceAttributeMaxBlocksPerMultiProcessor: *pi = p.maxBlocksPerMultiProcessor; break;
    case hipDeviceAttributeMaxBlockDimX: *pi = p.maxThreadsDim[0]; break;
    case hipDeviceAttributeMaxBlockDimY: *pi = p.maxThreadsDim[1]; break;
    case hipDeviceAttributeMaxBlockDimZ: *pi = p.maxThreadsDim[2]; break;
    case hipDeviceAttributeMaxGridDimX: *pi = p.maxGridSize[0]; break;
    case hipDeviceAttributeMaxGridDimY: *pi = p.maxGridSize[1]; break;
    case hipDeviceAttributeMaxGridDimZ: *pi = p.maxGridSize[2]; break;
    case hipDeviceAttributeMaxSurface1D: *pi = p.maxSurface1D; break;
    case hipDeviceAttributeMaxSurface1DLayered: *pi = p.maxSurface1DLayered[0]; break;
    case hipDeviceAttributeMaxSurface2D: *pi = p.maxSurface2D[0]; break;
    case hipDeviceAttributeMaxSurface2DLayered: *pi = p.maxSurface2DLayered[0]; break;
    case hipDeviceAttributeMaxSurface3D: *pi = p.maxSurface3D[0]; break;
    case hipDeviceAttributeMaxSurfaceCubemap: *pi = p.maxSurfaceCubemap; break;
    case hipDeviceAttributeMaxSurfaceCubemapLayered: *pi = p.maxSurfaceCubemapLayered[0]; break;
    case hipDeviceAttributeMaxTexture1DWidth: *pi = p.maxTexture1D; break;
    case hipDeviceAttributeMaxTexture1DLayered: *pi = p.maxTexture1DLayered[0]; break;
    case hipDeviceAttributeMaxTexture1DLinear: *pi = p.maxTexture1DLinear; break;
    case hipDeviceAttributeMaxTexture1DMipmap: *pi = p.maxTexture1DMipmap; break;
    case hipDeviceAttributeMaxTexture2DWidth: *pi = p.maxTexture2D[0]; break;
    case hipDeviceAttributeMaxTexture2DHeight: *pi = p.maxTexture2D[1]; break;
    case hipDeviceAttributeMaxTexture2DGather: *pi = p.maxTexture2DGather[0]; break;
    case hipDeviceAttributeMaxTexture2DLayered: *pi = p.maxTexture2DLayered[0]; break;
    case hipDeviceAttributeMaxTexture2DLinear: *pi = p.maxTexture2DLinear[0]; break;
    case hipDeviceAttributeMaxTexture2DMipmap: *pi = p.maxTexture2DMipmap[0]; break;
    case hipDeviceAttributeMaxTexture3DWidth: *pi = p.maxTexture3D[0]; break;
    case hipDeviceAttributeMaxTexture3DHeight: *pi = p.maxTexture3D[1]; break;
    case hipDeviceAttributeMaxTexture3DDepth: *pi = p.maxTexture3D[2]; break;
    case hipDeviceAttributeMaxTexture3DAlt: *pi = p.maxTexture3DAlt[0]; break;
    case hipDeviceAttributeMaxTextureCubemap: *pi = p.maxTextureCubemap; break;
    case hipDeviceAttributeMaxTextureCubemapLayered: *pi = p.maxTextureCubemapLayered[0]; break;
    case hipDeviceAttributeMaxThreadsDim: *pi = p.maxThreadsDim[0]; break;
    case hipDeviceAttributeMaxThreadsPerBlock: *pi = p.maxThreadsPerBlock; break;
    case hipDeviceAttributeMaxThreadsPerMultiProcessor: *pi = p.maxThreadsPerMultiProcessor; break;
    case hipDeviceAttributeMaxPitch: *pi = clamp(p.memPitch); break;
    case hipDeviceAttributeMemoryBusWidth: *pi = p.memoryBusWidth; break;
    case hipDeviceAttributeMemoryClockRate: *pi = p.memoryClockRate; break;
    case hipDeviceAttributeComputeCapabilityMinor: *pi = p.minor; break;
    case hipDeviceAttributeMultiGpuBoardGroupID: *pi = p.multiGpuBoardGroupID; break;
    case hipDeviceAttributeMultiprocessorCount: *pi = p.multiProcessorCount; break;
    case hipDeviceAttributePageableMemoryAccess: *pi = p.pageableMemoryAccess; break;
    case hipDeviceAttributePageableMemoryAccessUsesHostPageTables: *pi = p.pageableMemoryAccessUsesHostPageTables; break;
    case hipDeviceAttributePciBusId: *pi = p.pciBusID; break;
    case hipDeviceAttributePciDeviceId: *pi = p.pciDeviceID; break;
    case hipDeviceAttributePciDomainID: *pi = p.pciDomainID; break;
    case hipDeviceAttributePersistingL2CacheMaxSize: *pi = p.persistingL2CacheMaxSize; break;
    case hipDeviceAttributeMaxRegistersPerBlock: *pi = p.regsPerBlock; break;
    case hipDeviceAttributeMaxRegistersPerMultiprocessor: *pi = p.regsPerMultiprocessor; break;
    case hipDeviceAttributeReservedSharedMemPerBlock: *pi = clamp(p.reservedSharedMemPerBlock); break;
    case hipDeviceAttributeMaxSharedMemoryPerBlock: *pi = clamp(p.sharedMemPerBlock); break;
    case hipDeviceAttributeSharedMemPerBlockOptin: *pi = clamp(p.sharedMemPerBlockOptin); break;
    case hipDeviceAttributeSharedMemPerMultiprocessor: *pi = clamp(p.sharedMemPerMultiprocessor); break;
    case hipDeviceAttributeStreamPrioritiesSupported: *pi = p.streamPrioritiesSupported; break;
    case hipDeviceAttributeSurfaceAlignment: *pi = clamp(p.surfaceAlignment); break;
    case hipDeviceAttributeTextureAlignment: *pi = clamp(p.textureAlignment); break;
    case hipDeviceAttributeTexturePitchAlignment: *pi = clamp(p.texturePitchAlignment); break;
    case hipDeviceAttributeTotalConstantMemory: *pi = clamp(p.totalConstMem); break;
    case hipDeviceAttributeTotalGlobalMem: *pi = clamp(p.totalGlobalMem); break;
    case hipDeviceAttributeUnifiedAddressing: *pi = 1; break;
    case hipDeviceAttributeWarpSize: *pi = p.warpSize; break;
    case hipDeviceAttributeMemoryPoolsSupported: *pi = p.memoryPoolsSupported; break;
    case hipDeviceAttributeVirtualMemoryManagementSupported: *pi = 0; break;  // API VMM non émulée
    case hipDeviceAttributeHostRegisterSupported: *pi = p.hostRegisterSupported; break;
    case hipDeviceAttributeMemoryPoolSupportedHandleTypes: *pi = 0; break;
    // Attributs propres à AMD
    case hipDeviceAttributeClockInstructionRate: *pi = p.clockInstructionRate; break;
    case hipDeviceAttributeMaxSharedMemoryPerMultiprocessor: *pi = clamp(p.maxSharedMemoryPerMultiProcessor); break;
    case hipDeviceAttributeHdpMemFlushCntl:
      *pi = (int)(uintptr_t)p.hdpMemFlushCntl;
      break;
    case hipDeviceAttributeHdpRegFlushCntl:
      *pi = (int)(uintptr_t)p.hdpRegFlushCntl;
      break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc: *pi = 0; break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim: *pi = 0; break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim: *pi = 0; break;
    case hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem: *pi = 0; break;
    case hipDeviceAttributeIsLargeBar: *pi = p.isLargeBar; break;
    case hipDeviceAttributeAsicRevision: *pi = p.asicRevision; break;
    case hipDeviceAttributeCanUseStreamWaitValue: *pi = 1; break;
    case hipDeviceAttributeImageSupport: *pi = (d->cdna && d->gfx != "gfx906") ? 0 : 1; break;  // CDNA : pas d'images
    case hipDeviceAttributePhysicalMultiProcessorCount: *pi = p.multiProcessorCount; break;
    case hipDeviceAttributeFineGrainSupport: *pi = 1; break;
    case hipDeviceAttributeWallClockRate: *pi = 100000; break;  // 100 MHz (kHz)
    case hipDeviceAttributeNumberOfXccs: *pi = number_of_xccs(*d); break;
    case hipDeviceAttributeMaxAvailableVgprsPerThread:
      *pi = (d->gfx == "gfx90a" || d->gfx == "gfx942" || d->gfx == "gfx940" || d->gfx == "gfx941" ||
             d->gfx == "gfx950")
                ? 512
                : 256;
      break;
    case hipDeviceAttributePciChipId: *pi = d->prof->pci_device; break;
    // Attributs « CUDA uniquement » : ROCm 7.1 renvoie hipErrorInvalidValue
    case hipDeviceAttributeSingleToDoublePrecisionPerfRatio:
    case hipDeviceAttributeTccDriver:
    default: return ret(hipErrorInvalidValue);
  }
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// Pair à pair
// ---------------------------------------------------------------------------
GPUEMU_EXPORT hipError_t hipDeviceCanAccessPeer(int* can, int dev, int peer) {
  if (!can) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  if (!device(dev) || !device(peer)) return ret(hipErrorInvalidDevice);
  *can = dev != peer ? 1 : 0;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDeviceEnablePeerAccess(int peer, unsigned int flags) {
  if (hipError_t e = check_init()) return ret(e);
  if (flags != 0) return ret(hipErrorInvalidValue);
  int cur = current_device();
  if (!device(peer)) return ret(hipErrorInvalidDevice);
  if (peer == cur) return ret(hipErrorInvalidDevice);
  std::lock_guard<std::mutex> lk(g_cfg_mu);
  if (!g_peer.insert({cur, peer}).second) return ret(hipErrorPeerAccessAlreadyEnabled);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDeviceDisablePeerAccess(int peer) {
  if (hipError_t e = check_init()) return ret(e);
  if (!device(peer)) return ret(hipErrorInvalidDevice);
  std::lock_guard<std::mutex> lk(g_cfg_mu);
  if (!g_peer.erase({current_device(), peer})) return ret(hipErrorPeerAccessNotEnabled);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDeviceGetP2PAttribute(int* value, hipDeviceP2PAttr attr, int src, int dst) {
  if (!value) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  if (!device(src) || !device(dst) || src == dst) return ret(hipErrorInvalidDevice);
  switch (attr) {
    case hipDevP2PAttrPerformanceRank: *value = 0; break;
    case hipDevP2PAttrAccessSupported: *value = 1; break;
    case hipDevP2PAttrNativeAtomicSupported: *value = device(src)->cdna ? 1 : 0; break;
    case hipDevP2PAttrHipArrayAccessSupported: *value = 0; break;
    default: return ret(hipErrorInvalidValue);
  }
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipExtGetLinkTypeAndHopCount(int d1, int d2, uint32_t* linktype, uint32_t* hopcount) {
  if (!linktype || !hopcount) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  const Device* a = device(d1);
  const Device* b = device(d2);
  if (!a || !b || d1 == d2) return ret(hipErrorInvalidDevice);
  // hsa_amd_link_info_type_t : PCIE = 2, XGMI = 4. Les Instinct d'un même nœud sont reliées en XGMI.
  bool xgmi = a->cdna && b->cdna && a->prof == b->prof && a->prof->brand == "Instinct";
  *linktype = xgmi ? 4 : 2;
  *hopcount = 1;
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// Contextes (un contexte primaire par appareil)
// ---------------------------------------------------------------------------
struct ihipCtx_t {
  int device;
};
namespace {
std::vector<ihipCtx_t>& primary_ctx() {
  static std::vector<ihipCtx_t>* v = [] {
    auto* r = new std::vector<ihipCtx_t>();
    for (int i = 0; i < std::max(1, device_count()); i++) r->push_back(ihipCtx_t{i});
    return r;
  }();
  return *v;
}
thread_local gpuemu::TlsBox<std::vector<hipCtx_t>> t_ctx_box;
#define t_ctx_stack (t_ctx_box.get())
bool valid_ctx(hipCtx_t c) {
  auto& v = primary_ctx();
  return c >= v.data() && c < v.data() + v.size() && device(c->device);
}
}  // namespace

GPUEMU_EXPORT hipError_t hipCtxCreate(hipCtx_t* ctx, unsigned int flags, hipDevice_t dev) {
  if (!ctx) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  *ctx = &primary_ctx()[dev];
  set_current_device(dev);
  t_ctx_stack.push_back(*ctx);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxDestroy(hipCtx_t ctx) {
  if (!valid_ctx(ctx)) return ret(hipErrorInvalidContext);
  auto it = std::find(t_ctx_stack.begin(), t_ctx_stack.end(), ctx);
  if (it != t_ctx_stack.end()) t_ctx_stack.erase(it);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxGetCurrent(hipCtx_t* ctx) {
  if (!ctx) return ret(hipErrorInvalidValue);
  if (device_count() == 0) {
    *ctx = nullptr;
    return hipSuccess;
  }
  *ctx = &primary_ctx()[current_device()];
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxSetCurrent(hipCtx_t ctx) {
  if (!ctx) return hipSuccess;
  if (!valid_ctx(ctx)) return ret(hipErrorInvalidContext);
  set_current_device(ctx->device);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxPushCurrent(hipCtx_t ctx) {
  if (!valid_ctx(ctx)) return ret(hipErrorInvalidContext);
  t_ctx_stack.push_back(ctx);
  set_current_device(ctx->device);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxPopCurrent(hipCtx_t* ctx) {
  if (t_ctx_stack.empty()) return ret(hipErrorInvalidContext);
  if (ctx) *ctx = t_ctx_stack.back();
  t_ctx_stack.pop_back();
  if (!t_ctx_stack.empty()) set_current_device(t_ctx_stack.back()->device);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxGetDevice(hipDevice_t* dev) {
  if (!dev) return ret(hipErrorInvalidValue);
  if (check_init() != hipSuccess) return ret(hipErrorInvalidContext);
  *dev = current_device();
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxSynchronize(void) { return hipDeviceSynchronize(); }
GPUEMU_EXPORT hipError_t hipCtxGetApiVersion(hipCtx_t ctx, unsigned int* v) {
  if (!v) return ret(hipErrorInvalidValue);
  *v = 4;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxGetFlags(unsigned int* flags) {
  if (!flags) return ret(hipErrorInvalidValue);
  *flags = g_device_flags;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipCtxGetCacheConfig(hipFuncCache_t* c) { return hipDeviceGetCacheConfig(c); }
GPUEMU_EXPORT hipError_t hipCtxSetCacheConfig(hipFuncCache_t c) { return hipDeviceSetCacheConfig(c); }
GPUEMU_EXPORT hipError_t hipCtxGetSharedMemConfig(hipSharedMemConfig* c) { return hipDeviceGetSharedMemConfig(c); }
GPUEMU_EXPORT hipError_t hipCtxSetSharedMemConfig(hipSharedMemConfig c) { return hipDeviceSetSharedMemConfig(c); }
GPUEMU_EXPORT hipError_t hipCtxEnablePeerAccess(hipCtx_t peer, unsigned int flags) {
  if (!valid_ctx(peer)) return ret(hipErrorInvalidContext);
  return hipDeviceEnablePeerAccess(peer->device, flags);
}
GPUEMU_EXPORT hipError_t hipCtxDisablePeerAccess(hipCtx_t peer) {
  if (!valid_ctx(peer)) return ret(hipErrorInvalidContext);
  return hipDeviceDisablePeerAccess(peer->device);
}
GPUEMU_EXPORT hipError_t hipDevicePrimaryCtxRetain(hipCtx_t* pctx, hipDevice_t dev) {
  if (!pctx) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  *pctx = &primary_ctx()[dev];
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDevicePrimaryCtxRelease(hipDevice_t dev) {
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDevicePrimaryCtxReset(hipDevice_t dev) {
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  free_device_allocations(dev);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDevicePrimaryCtxGetState(hipDevice_t dev, unsigned int* flags, int* active) {
  if (!flags || !active) return ret(hipErrorInvalidValue);
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  *flags = 0;
  *active = 1;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDevicePrimaryCtxSetFlags(hipDevice_t dev, unsigned int flags) {
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  return ret(hipErrorContextAlreadyInUse);  // comme ROCm : le contexte primaire est toujours actif
}

// ---------------------------------------------------------------------------
// Divers
// ---------------------------------------------------------------------------
GPUEMU_EXPORT hipError_t hipProfilerStart(void) { return hipSuccess; }
GPUEMU_EXPORT hipError_t hipProfilerStop(void) { return hipSuccess; }
GPUEMU_EXPORT const char* hipApiName(uint32_t id) { return "unknown"; }
GPUEMU_EXPORT const char* hipGetCmdName(unsigned op) { return "Unknown"; }
GPUEMU_EXPORT hipChannelFormatDesc hipCreateChannelDesc(int x, int y, int z, int w, enum hipChannelFormatKind f) {
  hipChannelFormatDesc d;
  d.x = x;
  d.y = y;
  d.z = z;
  d.w = w;
  d.f = f;
  return d;
}
GPUEMU_EXPORT void __hipGetPCH(const char** pch, unsigned int* size) {
  if (pch) *pch = "";
  if (size) *size = 0;
}
GPUEMU_EXPORT size_t amd_dbgapi_get_build_id() { return 0; }
GPUEMU_EXPORT const char* amd_dbgapi_get_build_name() { return "gpuemu"; }
GPUEMU_EXPORT const char* amd_dbgapi_get_git_hash() { return "gpuemu"; }
GPUEMU_EXPORT int hipRegisterTracerCallback(const void* fn) { return 0; }

// Conversions demi-précision IEEE (utilisées par du code hôte compilé par hipcc)
GPUEMU_EXPORT unsigned short __gnu_f2h_ieee(float f) {
  _Float16 h = (_Float16)f;
  unsigned short r;
  memcpy(&r, &h, 2);
  return r;
}
GPUEMU_EXPORT float __gnu_h2f_ieee(unsigned short v) {
  _Float16 h;
  memcpy(&h, &v, 2);
  return (float)h;
}
