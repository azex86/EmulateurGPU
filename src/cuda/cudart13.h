// gpuemu — structures de l'ABI CUDA 13 qui diffèrent de CUDA 12.
// Disposition relevée sur les en-têtes officiels CUDA 13.2 (driver_types.h) ;
// les static_assert garantissent la compatibilité binaire.
#pragma once
#include <cstddef>

#include "cuda_runtime_api.h"

namespace gpuemu::cudart13 {

struct DeviceProp {
  char name[256];
  cudaUUID_t uuid;
  char luid[8];
  unsigned int luidDeviceNodeMask;
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  size_t memPitch;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  size_t totalConstMem;
  int major;
  int minor;
  size_t textureAlignment;
  size_t texturePitchAlignment;
  int multiProcessorCount;
  int integrated;
  int canMapHostMemory;
  int maxTexture1D;
  int maxTexture1DMipmap;
  int maxTexture2D[2];
  int maxTexture2DMipmap[2];
  int maxTexture2DLinear[3];
  int maxTexture2DGather[2];
  int maxTexture3D[3];
  int maxTexture3DAlt[3];
  int maxTextureCubemap;
  int maxTexture1DLayered[2];
  int maxTexture2DLayered[3];
  int maxTextureCubemapLayered[2];
  int maxSurface1D;
  int maxSurface2D[2];
  int maxSurface3D[3];
  int maxSurface1DLayered[2];
  int maxSurface2DLayered[3];
  int maxSurfaceCubemap;
  int maxSurfaceCubemapLayered[2];
  size_t surfaceAlignment;
  int concurrentKernels;
  int ECCEnabled;
  int pciBusID;
  int pciDeviceID;
  int pciDomainID;
  int tccDriver;
  int asyncEngineCount;
  int unifiedAddressing;
  int memoryBusWidth;
  int l2CacheSize;
  int persistingL2CacheMaxSize;
  int maxThreadsPerMultiProcessor;
  int streamPrioritiesSupported;
  int globalL1CacheSupported;
  int localL1CacheSupported;
  size_t sharedMemPerMultiprocessor;
  int regsPerMultiprocessor;
  int managedMemory;
  int isMultiGpuBoard;
  int multiGpuBoardGroupID;
  int hostNativeAtomicSupported;
  int pageableMemoryAccess;
  int concurrentManagedAccess;
  int computePreemptionSupported;
  int canUseHostPointerForRegisteredMem;
  int cooperativeLaunch;
  size_t sharedMemPerBlockOptin;
  int pageableMemoryAccessUsesHostPageTables;
  int directManagedMemAccessFromHost;
  int maxBlocksPerMultiProcessor;
  int accessPolicyMaxWindowSize;
  size_t reservedSharedMemPerBlock;
  int hostRegisterSupported;
  int sparseCudaArraySupported;
  int hostRegisterReadOnlySupported;
  int timelineSemaphoreInteropSupported;
  int memoryPoolsSupported;
  int gpuDirectRDMASupported;
  unsigned int gpuDirectRDMAFlushWritesOptions;
  int gpuDirectRDMAWritesOrdering;
  unsigned int memoryPoolSupportedHandleTypes;
  int deferredMappingCudaArraySupported;
  int ipcEventSupported;
  int clusterLaunch;
  int unifiedFunctionPointers;
  int deviceNumaConfig;
  int deviceNumaId;
  int mpsEnabled;
  int hostNumaId;
  unsigned int gpuPciDeviceID;
  unsigned int gpuPciSubsystemID;
  int hostNumaMultinodeIpcSupported;
  int reserved[56];
};

static_assert(sizeof(DeviceProp) == 1008, "cudaDeviceProp CUDA 13 : taille");
static_assert(offsetof(DeviceProp, totalConstMem) == 352, "cudaDeviceProp CUDA 13 : totalConstMem");
static_assert(offsetof(DeviceProp, multiProcessorCount) == 384, "cudaDeviceProp CUDA 13 : multiProcessorCount");
static_assert(offsetof(DeviceProp, memoryBusWidth) == 592, "cudaDeviceProp CUDA 13 : memoryBusWidth");
static_assert(offsetof(DeviceProp, sharedMemPerBlockOptin) == 672, "cudaDeviceProp CUDA 13 : sharedMemPerBlockOptin");
static_assert(offsetof(DeviceProp, reservedSharedMemPerBlock) == 696, "cudaDeviceProp CUDA 13 : reservedSharedMemPerBlock");
static_assert(offsetof(DeviceProp, unifiedFunctionPointers) == 752, "cudaDeviceProp CUDA 13 : unifiedFunctionPointers");
static_assert(offsetof(DeviceProp, gpuPciDeviceID) == 772, "cudaDeviceProp CUDA 13 : gpuPciDeviceID");
static_assert(offsetof(DeviceProp, reserved) == 784, "cudaDeviceProp CUDA 13 : reserved");
static_assert(sizeof(cudaFuncAttributes) == 144, "cudaFuncAttributes");
static_assert(sizeof(cudaPointerAttributes) == 24 || sizeof(cudaPointerAttributes) == 88, "cudaPointerAttributes");

}  // namespace gpuemu::cudart13
