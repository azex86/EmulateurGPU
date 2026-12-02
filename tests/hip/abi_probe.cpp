// gpuemu — sonde d'ABI HIP
//
// Charge dynamiquement une libamdhip64 (la vraie ou celle de gpuemu) et vérifie
// la cohérence entre :
//   - hipGetDevicePropertiesR0600 (disposition 1472 octets),
//   - hipGetDevicePropertiesR0000 / hipGetDeviceProperties (disposition 792 octets),
//   - hipDeviceGetAttribute pour chaque valeur de hipDeviceAttribute_t,
//   - hipGetErrorName pour chaque valeur de hipError_t.
// Toute incohérence indique une erreur de disposition ou de numérotation dans
// src/hip/hip_types.h. Exécutée contre la vraie ROCm 7.1, elle a servi à valider
// ces définitions.
//
// Usage : abi_probe [chemin/vers/libamdhip64.so]  (défaut : libamdhip64.so.7)
#include <dlfcn.h>

#include <cstdio>
#include <cstring>

#include "../../src/hip/hip_types.h"

using GetPropsR0600 = hipError_t (*)(hipDeviceProp_tR0600*, int);
using GetPropsR0000 = hipError_t (*)(hipDeviceProp_tR0000*, int);
using GetAttr = hipError_t (*)(int*, hipDeviceAttribute_t, int);
using GetName = const char* (*)(hipError_t);
using GetCount = hipError_t (*)(int*);

static int g_fail = 0;
#define CHECK(cond, ...)                 \
  do {                                   \
    if (!(cond)) {                       \
      printf("ÉCHEC : " __VA_ARGS__);    \
      printf("\n");                      \
      g_fail++;                          \
    }                                    \
  } while (0)

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "libamdhip64.so.7";
  void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    printf("dlopen(%s) : %s\n", path, dlerror());
    return 2;
  }
  auto getCount = (GetCount)dlsym(h, "hipGetDeviceCount");
  auto p600 = (GetPropsR0600)dlsym(h, "hipGetDevicePropertiesR0600");
  auto p000 = (GetPropsR0000)dlsym(h, "hipGetDevicePropertiesR0000");
  auto pold = (GetPropsR0000)dlsym(h, "hipGetDeviceProperties");
  auto attr = (GetAttr)dlsym(h, "hipDeviceGetAttribute");
  auto ename = (GetName)dlsym(h, "hipGetErrorName");
  if (!getCount || !p600 || !p000 || !pold || !attr || !ename) {
    printf("symboles manquants\n");
    return 2;
  }
  int n = 0;
  if (getCount(&n) != hipSuccess || n < 1) {
    printf("aucun appareil (n=%d)\n", n);
    return 2;
  }
  printf("%d appareil(s)\n", n);

  for (int dev = 0; dev < n; dev++) {
    hipDeviceProp_tR0600 a;
    hipDeviceProp_tR0000 b, c;
    memset(&a, 0xcd, sizeof a);
    memset(&b, 0xcd, sizeof b);
    memset(&c, 0xcd, sizeof c);
    CHECK(p600(&a, dev) == hipSuccess, "R0600");
    CHECK(p000(&b, dev) == hipSuccess, "R0000");
    CHECK(pold(&c, dev) == hipSuccess, "hipGetDeviceProperties");
    printf("[%d] %s  gcnArchName=%s  CU=%d warp=%d mem=%zu cc=%d.%d pci=%04x:%02x:%02x clk=%d memclk=%d bus=%d l2=%d\n",
           dev, a.name, a.gcnArchName, a.multiProcessorCount, a.warpSize, a.totalGlobalMem, a.major, a.minor,
           a.pciDomainID, a.pciBusID, a.pciDeviceID, a.clockRate, a.memoryClockRate, a.memoryBusWidth,
           a.l2CacheSize);
    printf("     maxThreadsPerBlock=%d dims=%d,%d,%d grid=%d,%d,%d smem/blk=%zu smem/cu=%zu regs=%d asic=%d largeBar=%d\n",
           a.maxThreadsPerBlock, a.maxThreadsDim[0], a.maxThreadsDim[1], a.maxThreadsDim[2], a.maxGridSize[0],
           a.maxGridSize[1], a.maxGridSize[2], a.sharedMemPerBlock, a.maxSharedMemoryPerMultiProcessor,
           a.regsPerBlock, a.asicRevision, a.isLargeBar);

    // R0000 doit refléter les mêmes valeurs.
    CHECK(strcmp(a.name, b.name) == 0, "R0000.name");
    CHECK(strcmp(a.gcnArchName, b.gcnArchName) == 0, "R0000.gcnArchName '%s' != '%s'", b.gcnArchName, a.gcnArchName);
    CHECK(a.totalGlobalMem == b.totalGlobalMem, "R0000.totalGlobalMem");
    CHECK(a.warpSize == b.warpSize, "R0000.warpSize");
    CHECK(a.multiProcessorCount == b.multiProcessorCount, "R0000.multiProcessorCount");
    CHECK(a.clockRate == b.clockRate, "R0000.clockRate");
    CHECK(a.l2CacheSize == b.l2CacheSize, "R0000.l2CacheSize");
    CHECK(a.pciBusID == b.pciBusID, "R0000.pciBusID");
    CHECK(a.maxSharedMemoryPerMultiProcessor == b.maxSharedMemoryPerMultiProcessor, "R0000.maxSharedMemoryPerMultiProcessor");
    CHECK(a.asicRevision == b.asicRevision, "R0000.asicRevision");
    CHECK(a.pageableMemoryAccessUsesHostPageTables == b.pageableMemoryAccessUsesHostPageTables, "R0000.fin");
    CHECK(memcmp(&b, &c, sizeof b) == 0 || strcmp(b.name, c.name) == 0, "hipGetDeviceProperties != R0000");

    // Attributs : valeur attendue = champ correspondant de la structure R0600.
    struct {
      hipDeviceAttribute_t at;
      long long expected;
      const char* name;
    } tab[] = {
#define A(e, v) {e, (long long)(v), #e}
        A(hipDeviceAttributeEccEnabled, a.ECCEnabled),
        A(hipDeviceAttributeAsyncEngineCount, a.asyncEngineCount),
        A(hipDeviceAttributeCanMapHostMemory, a.canMapHostMemory),
        A(hipDeviceAttributeCanUseHostPointerForRegisteredMem, a.canUseHostPointerForRegisteredMem),
        A(hipDeviceAttributeClockRate, a.clockRate),
        A(hipDeviceAttributeComputeMode, a.computeMode),
        A(hipDeviceAttributeComputePreemptionSupported, a.computePreemptionSupported),
        A(hipDeviceAttributeConcurrentKernels, a.concurrentKernels),
        A(hipDeviceAttributeConcurrentManagedAccess, a.concurrentManagedAccess),
        A(hipDeviceAttributeCooperativeLaunch, a.cooperativeLaunch),
        A(hipDeviceAttributeCooperativeMultiDeviceLaunch, a.cooperativeMultiDeviceLaunch),
        A(hipDeviceAttributeDeviceOverlap, a.deviceOverlap),
        A(hipDeviceAttributeDirectManagedMemAccessFromHost, a.directManagedMemAccessFromHost),
        A(hipDeviceAttributeGlobalL1CacheSupported, a.globalL1CacheSupported),
        A(hipDeviceAttributeHostNativeAtomicSupported, a.hostNativeAtomicSupported),
        A(hipDeviceAttributeIntegrated, a.integrated),
        A(hipDeviceAttributeIsMultiGpuBoard, a.isMultiGpuBoard),
        A(hipDeviceAttributeKernelExecTimeout, a.kernelExecTimeoutEnabled),
        A(hipDeviceAttributeL2CacheSize, a.l2CacheSize),
        A(hipDeviceAttributeLocalL1CacheSupported, a.localL1CacheSupported),
        A(hipDeviceAttributeComputeCapabilityMajor, a.major),
        A(hipDeviceAttributeManagedMemory, a.managedMemory),
        A(hipDeviceAttributeMaxBlocksPerMultiProcessor, a.maxBlocksPerMultiProcessor),
        A(hipDeviceAttributeMaxBlockDimX, a.maxThreadsDim[0]),
        A(hipDeviceAttributeMaxBlockDimY, a.maxThreadsDim[1]),
        A(hipDeviceAttributeMaxBlockDimZ, a.maxThreadsDim[2]),
        A(hipDeviceAttributeMaxGridDimX, a.maxGridSize[0]),
        A(hipDeviceAttributeMaxGridDimY, a.maxGridSize[1]),
        A(hipDeviceAttributeMaxGridDimZ, a.maxGridSize[2]),
        A(hipDeviceAttributeMaxSurface1D, a.maxSurface1D),
        A(hipDeviceAttributeMaxTexture1DWidth, a.maxTexture1D),
        A(hipDeviceAttributeMaxTexture1DLinear, a.maxTexture1DLinear),
        A(hipDeviceAttributeMaxTexture2DWidth, a.maxTexture2D[0]),
        A(hipDeviceAttributeMaxTexture2DHeight, a.maxTexture2D[1]),
        A(hipDeviceAttributeMaxTexture3DWidth, a.maxTexture3D[0]),
        A(hipDeviceAttributeMaxTexture3DHeight, a.maxTexture3D[1]),
        A(hipDeviceAttributeMaxTexture3DDepth, a.maxTexture3D[2]),
        A(hipDeviceAttributeMaxThreadsPerBlock, a.maxThreadsPerBlock),
        A(hipDeviceAttributeMaxThreadsPerMultiProcessor, a.maxThreadsPerMultiProcessor),
        A(hipDeviceAttributeMaxPitch, a.memPitch),
        A(hipDeviceAttributeMemoryBusWidth, a.memoryBusWidth),
        A(hipDeviceAttributeMemoryClockRate, a.memoryClockRate),
        A(hipDeviceAttributeComputeCapabilityMinor, a.minor),
        A(hipDeviceAttributeMultiGpuBoardGroupID, a.multiGpuBoardGroupID),
        A(hipDeviceAttributeMultiprocessorCount, a.multiProcessorCount),
        A(hipDeviceAttributePageableMemoryAccess, a.pageableMemoryAccess),
        A(hipDeviceAttributePageableMemoryAccessUsesHostPageTables, a.pageableMemoryAccessUsesHostPageTables),
        A(hipDeviceAttributePciBusId, a.pciBusID),
        A(hipDeviceAttributePciDeviceId, a.pciDeviceID),
        A(hipDeviceAttributePciDomainID, a.pciDomainID),
        A(hipDeviceAttributePersistingL2CacheMaxSize, a.persistingL2CacheMaxSize),
        A(hipDeviceAttributeMaxRegistersPerBlock, a.regsPerBlock),
        A(hipDeviceAttributeMaxRegistersPerMultiprocessor, a.regsPerMultiprocessor),
        A(hipDeviceAttributeReservedSharedMemPerBlock, a.reservedSharedMemPerBlock),
        A(hipDeviceAttributeMaxSharedMemoryPerBlock, a.sharedMemPerBlock),
        A(hipDeviceAttributeSharedMemPerBlockOptin, a.sharedMemPerBlockOptin),
        A(hipDeviceAttributeSharedMemPerMultiprocessor, a.sharedMemPerMultiprocessor),
        A(hipDeviceAttributeSingleToDoublePrecisionPerfRatio, a.singleToDoublePrecisionPerfRatio),
        A(hipDeviceAttributeStreamPrioritiesSupported, a.streamPrioritiesSupported),
        A(hipDeviceAttributeSurfaceAlignment, a.surfaceAlignment),
        A(hipDeviceAttributeTccDriver, a.tccDriver),
        A(hipDeviceAttributeTextureAlignment, a.textureAlignment),
        A(hipDeviceAttributeTexturePitchAlignment, a.texturePitchAlignment),
        A(hipDeviceAttributeTotalConstantMemory, a.totalConstMem),
        A(hipDeviceAttributeTotalGlobalMem, a.totalGlobalMem),
        A(hipDeviceAttributeUnifiedAddressing, a.unifiedAddressing),
        A(hipDeviceAttributeWarpSize, a.warpSize),
        A(hipDeviceAttributeMemoryPoolsSupported, a.memoryPoolsSupported),
        A(hipDeviceAttributeHostRegisterSupported, a.hostRegisterSupported),
        A(hipDeviceAttributeClockInstructionRate, a.clockInstructionRate),
        A(hipDeviceAttributeMaxSharedMemoryPerMultiprocessor, a.maxSharedMemoryPerMultiProcessor),
        A(hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc, a.cooperativeMultiDeviceUnmatchedFunc),
        A(hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim, a.cooperativeMultiDeviceUnmatchedGridDim),
        A(hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim, a.cooperativeMultiDeviceUnmatchedBlockDim),
        A(hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem, a.cooperativeMultiDeviceUnmatchedSharedMem),
        A(hipDeviceAttributeIsLargeBar, a.isLargeBar),
        A(hipDeviceAttributeAsicRevision, a.asicRevision),
#undef A
    };
    for (auto& t : tab) {
      int v = -12345;
      hipError_t e = attr(&v, t.at, dev);
      if (e != hipSuccess) {
        printf("  (attribut %-62s [%5d] : erreur %d)\n", t.name, (int)t.at, (int)e);
        continue;
      }
      // Les valeurs size_t > INT_MAX sont tronquées par l'API (int) : on compare modulo 2^32.
      CHECK((int)t.expected == v || (t.expected > 0x7fffffffLL && v == 0x7fffffff), "%s [%d] = %d, attendu %lld",
            t.name, (int)t.at, v, t.expected);
    }
    // Quelques attributs propres à AMD, sans champ correspondant : on les affiche.
    hipDeviceAttribute_t extra[] = {hipDeviceAttributeCanUseStreamWaitValue,  hipDeviceAttributeImageSupport,
                                    hipDeviceAttributePhysicalMultiProcessorCount, hipDeviceAttributeFineGrainSupport,
                                    hipDeviceAttributeWallClockRate,          hipDeviceAttributeNumberOfXccs,
                                    hipDeviceAttributeMaxAvailableVgprsPerThread, hipDeviceAttributePciChipId,
                                    hipDeviceAttributeVirtualMemoryManagementSupported,
                                    hipDeviceAttributeMemoryPoolSupportedHandleTypes};
    printf("     extra:");
    for (auto at : extra) {
      int v = -1;
      hipError_t e = attr(&v, at, dev);
      printf(" %d=%d%s", (int)at, v, e ? "(err)" : "");
    }
    printf("\n");
  }

  // Noms d'erreurs
  struct {
    hipError_t e;
    const char* n;
  } errs[] = {
#define E(x) {x, #x}
      E(hipSuccess), E(hipErrorInvalidValue), E(hipErrorOutOfMemory), E(hipErrorNotInitialized),
      E(hipErrorInvalidDevice), E(hipErrorNoBinaryForGpu), E(hipErrorInvalidDeviceFunction), E(hipErrorNotReady),
      E(hipErrorInvalidHandle), E(hipErrorNotSupported), E(hipErrorLaunchFailure), E(hipErrorIllegalAddress),
      E(hipErrorAssert), E(hipErrorInvalidSymbol), E(hipErrorInvalidImage), E(hipErrorPeerAccessAlreadyEnabled),
      E(hipErrorHostMemoryAlreadyRegistered), E(hipErrorGraphExecUpdateFailure), E(hipErrorTbd),
      E(hipErrorInvalidConfiguration), E(hipErrorNoDevice), E(hipErrorFileNotFound), E(hipErrorNotFound),
#undef E
  };
  for (auto& x : errs) CHECK(strcmp(ename(x.e), x.n) == 0, "hipGetErrorName(%d) = %s, attendu %s", (int)x.e, ename(x.e), x.n);

  printf(g_fail ? "%d incohérence(s)\n" : "ABI cohérente\n", g_fail);
  return g_fail ? 1 : 0;
}
