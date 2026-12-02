/*
 * gpuemu — types de l'API runtime HIP (ABI compatible ROCm 6.x / 7.x)
 *
 * Ce fichier est la SOURCE UNIQUE des types HIP de gpuemu :
 *   - la bibliothèque libamdhip64.so.7 émulée l'utilise pour ses définitions ;
 *   - il est copié dans <stage>/share/gpuemu/hip/include/hip/gpuemu_hip_types.h
 *     et inclus par les en-têtes de substitution <hip/hip_runtime_api.h>.
 *
 * Les valeurs numériques (hipError_t, hipDeviceAttribute_t, ...) et la
 * disposition mémoire des structures (hipDeviceProp_tR0600 = 1472 octets,
 * hipDeviceProp_tR0000 = 792 octets) ont été vérifiées contre la vraie
 * bibliothèque ROCm 7.1 (libamdhip64.so.7.1.52801) : voir tests/hip/abi_probe.cpp.
 *
 * C et C++ compatibles (aucune dépendance autre que <stddef.h>/<stdint.h>).
 */
#ifndef GPUEMU_HIP_TYPES_H
#define GPUEMU_HIP_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define GPUEMU_HIP_STATIC_ASSERT(c, m) static_assert(c, m)
#else
#define GPUEMU_HIP_STATIC_ASSERT(c, m) _Static_assert(c, m)
#endif

/* ------------------------------------------------------------------------- */
/* Codes d'erreur (valeurs identiques à ROCm 7.1)                             */
/* ------------------------------------------------------------------------- */
typedef enum hipError_t {
  hipSuccess = 0,
  hipErrorInvalidValue = 1,
  hipErrorOutOfMemory = 2,
  hipErrorMemoryAllocation = 2, /* obsolète */
  hipErrorNotInitialized = 3,
  hipErrorInitializationError = 3, /* obsolète */
  hipErrorDeinitialized = 4,
  hipErrorProfilerDisabled = 5,
  hipErrorProfilerNotInitialized = 6,
  hipErrorProfilerAlreadyStarted = 7,
  hipErrorProfilerAlreadyStopped = 8,
  hipErrorInvalidConfiguration = 9,
  hipErrorInvalidPitchValue = 12,
  hipErrorInvalidSymbol = 13,
  hipErrorInvalidDevicePointer = 17,
  hipErrorInvalidMemcpyDirection = 21,
  hipErrorInsufficientDriver = 35,
  hipErrorMissingConfiguration = 52,
  hipErrorPriorLaunchFailure = 53,
  hipErrorInvalidDeviceFunction = 98,
  hipErrorNoDevice = 100,
  hipErrorInvalidDevice = 101,
  hipErrorInvalidImage = 200,
  hipErrorInvalidContext = 201,
  hipErrorContextAlreadyCurrent = 202,
  hipErrorMapFailed = 205,
  hipErrorMapBufferObjectFailed = 205, /* obsolète */
  hipErrorUnmapFailed = 206,
  hipErrorArrayIsMapped = 207,
  hipErrorAlreadyMapped = 208,
  hipErrorNoBinaryForGpu = 209,
  hipErrorAlreadyAcquired = 210,
  hipErrorNotMapped = 211,
  hipErrorNotMappedAsArray = 212,
  hipErrorNotMappedAsPointer = 213,
  hipErrorECCNotCorrectable = 214,
  hipErrorUnsupportedLimit = 215,
  hipErrorContextAlreadyInUse = 216,
  hipErrorPeerAccessUnsupported = 217,
  hipErrorInvalidKernelFile = 218,
  hipErrorInvalidGraphicsContext = 219,
  hipErrorInvalidSource = 300,
  hipErrorFileNotFound = 301,
  hipErrorSharedObjectSymbolNotFound = 302,
  hipErrorSharedObjectInitFailed = 303,
  hipErrorOperatingSystem = 304,
  hipErrorInvalidHandle = 400,
  hipErrorInvalidResourceHandle = 400, /* obsolète */
  hipErrorIllegalState = 401,
  hipErrorNotFound = 500,
  hipErrorNotReady = 600,
  hipErrorIllegalAddress = 700,
  hipErrorLaunchOutOfResources = 701,
  hipErrorLaunchTimeOut = 702,
  hipErrorPeerAccessAlreadyEnabled = 704,
  hipErrorPeerAccessNotEnabled = 705,
  hipErrorSetOnActiveProcess = 708,
  hipErrorContextIsDestroyed = 709,
  hipErrorAssert = 710,
  hipErrorHostMemoryAlreadyRegistered = 712,
  hipErrorHostMemoryNotRegistered = 713,
  hipErrorLaunchFailure = 719,
  hipErrorCooperativeLaunchTooLarge = 720,
  hipErrorNotSupported = 801,
  hipErrorStreamCaptureUnsupported = 900,
  hipErrorStreamCaptureInvalidated = 901,
  hipErrorStreamCaptureMerge = 902,
  hipErrorStreamCaptureUnmatched = 903,
  hipErrorStreamCaptureUnjoined = 904,
  hipErrorStreamCaptureIsolation = 905,
  hipErrorStreamCaptureImplicit = 906,
  hipErrorCapturedEvent = 907,
  hipErrorStreamCaptureWrongThread = 908,
  hipErrorGraphExecUpdateFailure = 910,
  hipErrorInvalidChannelDescriptor = 911,
  hipErrorInvalidTexture = 912,
  hipErrorUnknown = 999,
  hipErrorRuntimeMemory = 1052,
  hipErrorRuntimeOther = 1053,
  hipErrorTbd = 1054
} hipError_t;

/* ------------------------------------------------------------------------- */
/* Attributs d'appareil (numérotation ROCm 6.0+)                              */
/* ------------------------------------------------------------------------- */
typedef enum hipDeviceAttribute_t {
  hipDeviceAttributeCudaCompatibleBegin = 0,
  hipDeviceAttributeEccEnabled = hipDeviceAttributeCudaCompatibleBegin, /* 0 */
  hipDeviceAttributeAccessPolicyMaxWindowSize,                          /* 1 */
  hipDeviceAttributeAsyncEngineCount,                                   /* 2 */
  hipDeviceAttributeCanMapHostMemory,                                   /* 3 */
  hipDeviceAttributeCanUseHostPointerForRegisteredMem,                  /* 4 */
  hipDeviceAttributeClockRate,                                          /* 5 */
  hipDeviceAttributeComputeMode,                                        /* 6 */
  hipDeviceAttributeComputePreemptionSupported,                         /* 7 */
  hipDeviceAttributeConcurrentKernels,                                  /* 8 */
  hipDeviceAttributeConcurrentManagedAccess,                            /* 9 */
  hipDeviceAttributeCooperativeLaunch,                                  /* 10 */
  hipDeviceAttributeCooperativeMultiDeviceLaunch,                       /* 11 */
  hipDeviceAttributeDeviceOverlap,                                      /* 12 */
  hipDeviceAttributeDirectManagedMemAccessFromHost,                     /* 13 */
  hipDeviceAttributeGlobalL1CacheSupported,                             /* 14 */
  hipDeviceAttributeHostNativeAtomicSupported,                          /* 15 */
  hipDeviceAttributeIntegrated,                                         /* 16 */
  hipDeviceAttributeIsMultiGpuBoard,                                    /* 17 */
  hipDeviceAttributeKernelExecTimeout,                                  /* 18 */
  hipDeviceAttributeL2CacheSize,                                        /* 19 */
  hipDeviceAttributeLocalL1CacheSupported,                              /* 20 */
  hipDeviceAttributeLuid,                                               /* 21 */
  hipDeviceAttributeLuidDeviceNodeMask,                                 /* 22 */
  hipDeviceAttributeComputeCapabilityMajor,                             /* 23 */
  hipDeviceAttributeManagedMemory,                                      /* 24 */
  hipDeviceAttributeMaxBlocksPerMultiProcessor,                         /* 25 */
  hipDeviceAttributeMaxBlockDimX,                                       /* 26 */
  hipDeviceAttributeMaxBlockDimY,                                       /* 27 */
  hipDeviceAttributeMaxBlockDimZ,                                       /* 28 */
  hipDeviceAttributeMaxGridDimX,                                        /* 29 */
  hipDeviceAttributeMaxGridDimY,                                        /* 30 */
  hipDeviceAttributeMaxGridDimZ,                                        /* 31 */
  hipDeviceAttributeMaxSurface1D,                                       /* 32 */
  hipDeviceAttributeMaxSurface1DLayered,                                /* 33 */
  hipDeviceAttributeMaxSurface2D,                                       /* 34 */
  hipDeviceAttributeMaxSurface2DLayered,                                /* 35 */
  hipDeviceAttributeMaxSurface3D,                                       /* 36 */
  hipDeviceAttributeMaxSurfaceCubemap,                                  /* 37 */
  hipDeviceAttributeMaxSurfaceCubemapLayered,                           /* 38 */
  hipDeviceAttributeMaxTexture1DWidth,                                  /* 39 */
  hipDeviceAttributeMaxTexture1DLayered,                                /* 40 */
  hipDeviceAttributeMaxTexture1DLinear,                                 /* 41 */
  hipDeviceAttributeMaxTexture1DMipmap,                                 /* 42 */
  hipDeviceAttributeMaxTexture2DWidth,                                  /* 43 */
  hipDeviceAttributeMaxTexture2DHeight,                                 /* 44 */
  hipDeviceAttributeMaxTexture2DGather,                                 /* 45 */
  hipDeviceAttributeMaxTexture2DLayered,                                /* 46 */
  hipDeviceAttributeMaxTexture2DLinear,                                 /* 47 */
  hipDeviceAttributeMaxTexture2DMipmap,                                 /* 48 */
  hipDeviceAttributeMaxTexture3DWidth,                                  /* 49 */
  hipDeviceAttributeMaxTexture3DHeight,                                 /* 50 */
  hipDeviceAttributeMaxTexture3DDepth,                                  /* 51 */
  hipDeviceAttributeMaxTexture3DAlt,                                    /* 52 */
  hipDeviceAttributeMaxTextureCubemap,                                  /* 53 */
  hipDeviceAttributeMaxTextureCubemapLayered,                           /* 54 */
  hipDeviceAttributeMaxThreadsDim,                                      /* 55 */
  hipDeviceAttributeMaxThreadsPerBlock,                                 /* 56 */
  hipDeviceAttributeMaxThreadsPerMultiProcessor,                        /* 57 */
  hipDeviceAttributeMaxPitch,                                           /* 58 */
  hipDeviceAttributeMemoryBusWidth,                                     /* 59 */
  hipDeviceAttributeMemoryClockRate,                                    /* 60 */
  hipDeviceAttributeComputeCapabilityMinor,                             /* 61 */
  hipDeviceAttributeMultiGpuBoardGroupID,                               /* 62 */
  hipDeviceAttributeMultiprocessorCount,                                /* 63 */
  hipDeviceAttributeUnused1,                                            /* 64 */
  hipDeviceAttributePageableMemoryAccess,                               /* 65 */
  hipDeviceAttributePageableMemoryAccessUsesHostPageTables,             /* 66 */
  hipDeviceAttributePciBusId,                                           /* 67 */
  hipDeviceAttributePciDeviceId,                                        /* 68 */
  hipDeviceAttributePciDomainID,                                        /* 69 */
  hipDeviceAttributePersistingL2CacheMaxSize,                           /* 70 */
  hipDeviceAttributeMaxRegistersPerBlock,                               /* 71 */
  hipDeviceAttributeMaxRegistersPerMultiprocessor,                      /* 72 */
  hipDeviceAttributeReservedSharedMemPerBlock,                          /* 73 */
  hipDeviceAttributeMaxSharedMemoryPerBlock,                            /* 74 */
  hipDeviceAttributeSharedMemPerBlockOptin,                             /* 75 */
  hipDeviceAttributeSharedMemPerMultiprocessor,                         /* 76 */
  hipDeviceAttributeSingleToDoublePrecisionPerfRatio,                   /* 77 */
  hipDeviceAttributeStreamPrioritiesSupported,                          /* 78 */
  hipDeviceAttributeSurfaceAlignment,                                   /* 79 */
  hipDeviceAttributeTccDriver,                                          /* 80 */
  hipDeviceAttributeTextureAlignment,                                   /* 81 */
  hipDeviceAttributeTexturePitchAlignment,                              /* 82 */
  hipDeviceAttributeTotalConstantMemory,                                /* 83 */
  hipDeviceAttributeTotalGlobalMem,                                     /* 84 */
  hipDeviceAttributeUnifiedAddressing,                                  /* 85 */
  hipDeviceAttributeUnused2,                                            /* 86 */
  hipDeviceAttributeWarpSize,                                           /* 87 */
  hipDeviceAttributeMemoryPoolsSupported,                               /* 88 */
  hipDeviceAttributeVirtualMemoryManagementSupported,                   /* 89 */
  hipDeviceAttributeHostRegisterSupported,                              /* 90 */
  hipDeviceAttributeMemoryPoolSupportedHandleTypes,                     /* 91 */
  hipDeviceAttributeCudaCompatibleEnd = 9999,

  hipDeviceAttributeAmdSpecificBegin = 10000,
  hipDeviceAttributeClockInstructionRate = hipDeviceAttributeAmdSpecificBegin, /* 10000 */
  hipDeviceAttributeUnused3,                                    /* 10001 */
  hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,           /* 10002 */
  hipDeviceAttributeUnused4,                                    /* 10003 */
  hipDeviceAttributeUnused5,                                    /* 10004 */
  hipDeviceAttributeHdpMemFlushCntl,                            /* 10005 */
  hipDeviceAttributeHdpRegFlushCntl,                            /* 10006 */
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc,        /* 10007 */
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim,     /* 10008 */
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim,    /* 10009 */
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem,   /* 10010 */
  hipDeviceAttributeIsLargeBar,                                 /* 10011 */
  hipDeviceAttributeAsicRevision,                               /* 10012 */
  hipDeviceAttributeCanUseStreamWaitValue,                      /* 10013 */
  hipDeviceAttributeImageSupport,                               /* 10014 */
  hipDeviceAttributePhysicalMultiProcessorCount,                /* 10015 */
  hipDeviceAttributeFineGrainSupport,                           /* 10016 */
  hipDeviceAttributeWallClockRate,                              /* 10017 */
  hipDeviceAttributeNumberOfXccs,                               /* 10018 */
  hipDeviceAttributeMaxAvailableVgprsPerThread,                 /* 10019 */
  hipDeviceAttributePciChipId,                                  /* 10020 */
  hipDeviceAttributeAmdSpecificEnd = 19999,
  hipDeviceAttributeVendorSpecificBegin = 20000
} hipDeviceAttribute_t;

/* ------------------------------------------------------------------------- */
/* Propriétés d'appareil                                                      */
/* ------------------------------------------------------------------------- */
typedef struct hipDeviceArch_t {
  unsigned hasGlobalInt32Atomics : 1;
  unsigned hasGlobalFloatAtomicExch : 1;
  unsigned hasSharedInt32Atomics : 1;
  unsigned hasSharedFloatAtomicExch : 1;
  unsigned hasFloatAtomicAdd : 1;
  unsigned hasGlobalInt64Atomics : 1;
  unsigned hasSharedInt64Atomics : 1;
  unsigned hasDoubles : 1;
  unsigned hasWarpVote : 1;
  unsigned hasWarpBallot : 1;
  unsigned hasWarpShuffle : 1;
  unsigned hasFunnelShift : 1;
  unsigned hasThreadFenceSystem : 1;
  unsigned hasSyncThreadsExt : 1;
  unsigned hasSurfaceFuncs : 1;
  unsigned has3dGrid : 1;
  unsigned hasDynamicParallelism : 1;
} hipDeviceArch_t;

typedef struct hipUUID_t {
  char bytes[16];
} hipUUID;

/* Disposition « R0600 » : hipDeviceProp_t de ROCm 6.0+ (hipGetDevicePropertiesR0600). */
typedef struct hipDeviceProp_tR0600 {
  char name[256];
  hipUUID uuid;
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
  int clockRate;
  size_t totalConstMem;
  int major;
  int minor;
  size_t textureAlignment;
  size_t texturePitchAlignment;
  int deviceOverlap;
  int multiProcessorCount;
  int kernelExecTimeoutEnabled;
  int integrated;
  int canMapHostMemory;
  int computeMode;
  int maxTexture1D;
  int maxTexture1DMipmap;
  int maxTexture1DLinear;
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
  int memoryClockRate;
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
  int singleToDoublePrecisionPerfRatio;
  int pageableMemoryAccess;
  int concurrentManagedAccess;
  int computePreemptionSupported;
  int canUseHostPointerForRegisteredMem;
  int cooperativeLaunch;
  int cooperativeMultiDeviceLaunch;
  size_t sharedMemPerBlockOptin;
  int pageableMemoryAccessUsesHostPageTables;
  int directManagedMemAccessFromHost;
  int maxBlocksPerMultiProcessor;
  int accessPolicyMaxWindowSize;
  size_t reservedSharedMemPerBlock;
  int hostRegisterSupported;
  int sparseHipArraySupported;
  int hostRegisterReadOnlySupported;
  int timelineSemaphoreInteropSupported;
  int memoryPoolsSupported;
  int gpuDirectRDMASupported;
  unsigned int gpuDirectRDMAFlushWritesOptions;
  int gpuDirectRDMAWritesOrdering;
  unsigned int memoryPoolSupportedHandleTypes;
  int deferredMappingHipArraySupported;
  int ipcEventSupported;
  int clusterLaunch;
  int unifiedFunctionPointers;
  int reserved[63];
  int hipReserved[32];
  /* Membres propres à HIP */
  char gcnArchName[256];
  size_t maxSharedMemoryPerMultiProcessor;
  int clockInstructionRate;
  hipDeviceArch_t arch;
  unsigned int* hdpMemFlushCntl;
  unsigned int* hdpRegFlushCntl;
  int cooperativeMultiDeviceUnmatchedFunc;
  int cooperativeMultiDeviceUnmatchedGridDim;
  int cooperativeMultiDeviceUnmatchedBlockDim;
  int cooperativeMultiDeviceUnmatchedSharedMem;
  int isLargeBar;
  int asicRevision;
} hipDeviceProp_tR0600;

/* Disposition historique « R0000 » (ROCm <= 5.x ; symboles hipGetDeviceProperties
 * et hipGetDevicePropertiesR0000 de libamdhip64). */
typedef struct hipDeviceProp_tR0000 {
  char name[256];
  size_t totalGlobalMem;
  size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int clockRate;
  int memoryClockRate;
  int memoryBusWidth;
  size_t totalConstMem;
  int major;
  int minor;
  int multiProcessorCount;
  int l2CacheSize;
  int maxThreadsPerMultiProcessor;
  int computeMode;
  int clockInstructionRate;
  hipDeviceArch_t arch;
  int concurrentKernels;
  int pciDomainID;
  int pciBusID;
  int pciDeviceID;
  size_t maxSharedMemoryPerMultiProcessor;
  int isMultiGpuBoard;
  int canMapHostMemory;
  int gcnArch;
  char gcnArchName[256];
  int integrated;
  int cooperativeLaunch;
  int cooperativeMultiDeviceLaunch;
  int maxTexture1DLinear;
  int maxTexture1D;
  int maxTexture2D[2];
  int maxTexture3D[3];
  unsigned int* hdpMemFlushCntl;
  unsigned int* hdpRegFlushCntl;
  size_t memPitch;
  size_t textureAlignment;
  size_t texturePitchAlignment;
  int kernelExecTimeoutEnabled;
  int ECCEnabled;
  int tccDriver;
  int cooperativeMultiDeviceUnmatchedFunc;
  int cooperativeMultiDeviceUnmatchedGridDim;
  int cooperativeMultiDeviceUnmatchedBlockDim;
  int cooperativeMultiDeviceUnmatchedSharedMem;
  int isLargeBar;
  int asicRevision;
  int managedMemory;
  int directManagedMemAccessFromHost;
  int concurrentManagedAccess;
  int pageableMemoryAccess;
  int pageableMemoryAccessUsesHostPageTables;
} hipDeviceProp_tR0000;

#if defined(__x86_64__) || defined(__aarch64__)
GPUEMU_HIP_STATIC_ASSERT(sizeof(hipDeviceProp_tR0600) == 1472, "hipDeviceProp_tR0600 : taille ABI incorrecte");
GPUEMU_HIP_STATIC_ASSERT(sizeof(hipDeviceProp_tR0000) == 792, "hipDeviceProp_tR0000 : taille ABI incorrecte");
GPUEMU_HIP_STATIC_ASSERT(offsetof(hipDeviceProp_tR0600, gcnArchName) == 1160, "R0600.gcnArchName");
GPUEMU_HIP_STATIC_ASSERT(offsetof(hipDeviceProp_tR0000, gcnArchName) == 396, "R0000.gcnArchName");
#endif

/* ------------------------------------------------------------------------- */
/* Poignées opaques                                                           */
/* ------------------------------------------------------------------------- */
typedef int hipDevice_t;
typedef struct ihipCtx_t* hipCtx_t;
typedef struct ihipStream_t* hipStream_t;
typedef struct ihipEvent_t* hipEvent_t;
typedef struct ihipModule_t* hipModule_t;
typedef struct ihipModuleSymbol_t* hipFunction_t;
typedef struct ihipMemPoolHandle_t* hipMemPool_t;
typedef struct ihipLinkState_t* hipLinkState_t;
typedef struct ihipLibrary_t* hipLibrary_t;
typedef struct ihipKernel_t* hipKernel_t;
typedef struct hipArray* hipArray_t;
typedef const struct hipArray* hipArray_const_t;
typedef void* hipDeviceptr_t;
typedef unsigned long long hipTextureObject_t;
typedef unsigned long long hipSurfaceObject_t;

#define HIP_IPC_HANDLE_SIZE 64
typedef struct hipIpcMemHandle_st {
  char reserved[HIP_IPC_HANDLE_SIZE];
} hipIpcMemHandle_t;
typedef struct hipIpcEventHandle_st {
  char reserved[HIP_IPC_HANDLE_SIZE];
} hipIpcEventHandle_t;

/* ------------------------------------------------------------------------- */
/* Énumérations diverses                                                      */
/* ------------------------------------------------------------------------- */
typedef enum hipMemcpyKind {
  hipMemcpyHostToHost = 0,
  hipMemcpyHostToDevice = 1,
  hipMemcpyDeviceToHost = 2,
  hipMemcpyDeviceToDevice = 3,
  hipMemcpyDefault = 4,
  hipMemcpyDeviceToDeviceNoCU = 1024
} hipMemcpyKind;

typedef enum hipMemoryType {
  hipMemoryTypeUnregistered = 0,
  hipMemoryTypeHost = 1,
  hipMemoryTypeDevice = 2,
  hipMemoryTypeManaged = 3,
  hipMemoryTypeArray = 10,
  hipMemoryTypeUnified = 11
} hipMemoryType;

typedef struct hipPointerAttribute_t {
  enum hipMemoryType type;
  int device;
  void* devicePointer;
  void* hostPointer;
  int isManaged;
  unsigned allocationFlags;
} hipPointerAttribute_t;

typedef enum hipPointer_attribute {
  HIP_POINTER_ATTRIBUTE_CONTEXT = 1,
  HIP_POINTER_ATTRIBUTE_MEMORY_TYPE,
  HIP_POINTER_ATTRIBUTE_DEVICE_POINTER,
  HIP_POINTER_ATTRIBUTE_HOST_POINTER,
  HIP_POINTER_ATTRIBUTE_P2P_TOKENS,
  HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS,
  HIP_POINTER_ATTRIBUTE_BUFFER_ID,
  HIP_POINTER_ATTRIBUTE_IS_MANAGED,
  HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
  HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE,
  HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR,
  HIP_POINTER_ATTRIBUTE_RANGE_SIZE,
  HIP_POINTER_ATTRIBUTE_MAPPED,
  HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES,
  HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE,
  HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS,
  HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE
} hipPointer_attribute;

typedef enum hipLimit_t {
  hipLimitStackSize = 0x0,
  hipLimitPrintfFifoSize = 0x01,
  hipLimitMallocHeapSize = 0x02,
  hipExtLimitScratchMin = 0x1000,
  hipExtLimitScratchMax = 0x1001,
  hipExtLimitScratchCurrent = 0x1002,
  hipLimitRange
} hipLimit_t;

typedef enum hipFuncCache_t {
  hipFuncCachePreferNone = 0,
  hipFuncCachePreferShared = 1,
  hipFuncCachePreferL1 = 2,
  hipFuncCachePreferEqual = 3
} hipFuncCache_t;

typedef enum hipSharedMemConfig {
  hipSharedMemBankSizeDefault = 0,
  hipSharedMemBankSizeFourByte = 1,
  hipSharedMemBankSizeEightByte = 2
} hipSharedMemConfig;

typedef enum hipComputeMode {
  hipComputeModeDefault = 0,
  hipComputeModeExclusive = 1,
  hipComputeModeProhibited = 2,
  hipComputeModeExclusiveProcess = 3
} hipComputeMode;

typedef enum hipDeviceP2PAttr {
  hipDevP2PAttrPerformanceRank = 0,
  hipDevP2PAttrAccessSupported,
  hipDevP2PAttrNativeAtomicSupported,
  hipDevP2PAttrHipArrayAccessSupported
} hipDeviceP2PAttr;

typedef enum hipFuncAttribute {
  hipFuncAttributeMaxDynamicSharedMemorySize = 8,
  hipFuncAttributePreferredSharedMemoryCarveout = 9,
  hipFuncAttributeMax
} hipFuncAttribute;

typedef struct hipFuncAttributes {
  int binaryVersion;
  int cacheModeCA;
  size_t constSizeBytes;
  size_t localSizeBytes;
  int maxDynamicSharedSizeBytes;
  int maxThreadsPerBlock;
  int numRegs;
  int preferredShmemCarveout;
  int ptxVersion;
  size_t sharedSizeBytes;
} hipFuncAttributes;

typedef enum hipFunction_attribute {
  HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0,
  HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
  HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES,
  HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
  HIP_FUNC_ATTRIBUTE_NUM_REGS,
  HIP_FUNC_ATTRIBUTE_PTX_VERSION,
  HIP_FUNC_ATTRIBUTE_BINARY_VERSION,
  HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA,
  HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
  HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
  HIP_FUNC_ATTRIBUTE_MAX
} hipFunction_attribute;

typedef enum hipJitOption {
  hipJitOptionMaxRegisters = 0,
  hipJitOptionThreadsPerBlock,
  hipJitOptionWallTime,
  hipJitOptionInfoLogBuffer,
  hipJitOptionInfoLogBufferSizeBytes,
  hipJitOptionErrorLogBuffer,
  hipJitOptionErrorLogBufferSizeBytes,
  hipJitOptionOptimizationLevel,
  hipJitOptionTargetFromContext,
  hipJitOptionTarget,
  hipJitOptionFallbackStrategy,
  hipJitOptionGenerateDebugInfo,
  hipJitOptionLogVerbose,
  hipJitOptionGenerateLineInfo,
  hipJitOptionCacheMode,
  hipJitOptionSm3xOpt,
  hipJitOptionFastCompile,
  hipJitOptionNumOptions
} hipJitOption;

typedef enum hipStreamCaptureStatus {
  hipStreamCaptureStatusNone = 0,
  hipStreamCaptureStatusActive,
  hipStreamCaptureStatusInvalidated
} hipStreamCaptureStatus;

typedef enum hipMemoryAdvise {
  hipMemAdviseSetReadMostly = 1,
  hipMemAdviseUnsetReadMostly = 2,
  hipMemAdviseSetPreferredLocation = 3,
  hipMemAdviseUnsetPreferredLocation = 4,
  hipMemAdviseSetAccessedBy = 5,
  hipMemAdviseUnsetAccessedBy = 6,
  hipMemAdviseSetCoarseGrain = 100,
  hipMemAdviseUnsetCoarseGrain = 101
} hipMemoryAdvise;

typedef enum hipMemRangeAttribute {
  hipMemRangeAttributeReadMostly = 1,
  hipMemRangeAttributePreferredLocation = 2,
  hipMemRangeAttributeAccessedBy = 3,
  hipMemRangeAttributeLastPrefetchLocation = 4,
  hipMemRangeAttributeCoherencyMode = 100
} hipMemRangeAttribute;

/* ------------------------------------------------------------------------- */
/* Constantes (drapeaux)                                                      */
/* ------------------------------------------------------------------------- */
#define hipStreamDefault 0x00
#define hipStreamNonBlocking 0x01
#define hipStreamPerThread ((hipStream_t)2)
#define hipStreamLegacy ((hipStream_t)1)

#define hipEventDefault 0x0
#define hipEventBlockingSync 0x1
#define hipEventDisableTiming 0x2
#define hipEventInterprocess 0x4
#define hipEventDisableSystemFence 0x20000000
#define hipEventReleaseToDevice 0x40000000
#define hipEventReleaseToSystem 0x80000000

#define hipHostMallocDefault 0x0
#define hipHostMallocPortable 0x1
#define hipHostMallocMapped 0x2
#define hipHostMallocWriteCombined 0x4
#define hipHostMallocNumaUser 0x20000000
#define hipHostMallocCoherent 0x40000000
#define hipHostMallocNonCoherent 0x80000000
#define hipHostAllocDefault hipHostMallocDefault
#define hipHostAllocPortable hipHostMallocPortable
#define hipHostAllocMapped hipHostMallocMapped
#define hipHostAllocWriteCombined hipHostMallocWriteCombined

#define hipMemAttachGlobal 0x01
#define hipMemAttachHost 0x02
#define hipMemAttachSingle 0x04

#define hipDeviceMallocDefault 0x0
#define hipDeviceMallocFinegrained 0x1
#define hipMallocSignalMemory 0x2
#define hipDeviceMallocUncached 0x3
#define hipDeviceMallocContiguous 0x4

#define hipHostRegisterDefault 0x0
#define hipHostRegisterPortable 0x1
#define hipHostRegisterMapped 0x2
#define hipHostRegisterIoMemory 0x4
#define hipHostRegisterReadOnly 0x08
#define hipExtHostRegisterCoarseGrained 0x8

#define hipDeviceScheduleAuto 0x0
#define hipDeviceScheduleSpin 0x1
#define hipDeviceScheduleYield 0x2
#define hipDeviceScheduleBlockingSync 0x4
#define hipDeviceScheduleMask 0x7
#define hipDeviceMapHost 0x8
#define hipDeviceLmemResizeToMax 0x10

#define hipIpcMemLazyEnablePeerAccess 0x01

#define hipCooperativeLaunchMultiDeviceNoPreSync 0x01
#define hipCooperativeLaunchMultiDeviceNoPostSync 0x02

#define hipExtAnyOrderLaunch 0x01

#define hipCpuDeviceId ((int)-1)
#define hipInvalidDeviceId ((int)-2)

/* Arguments de lancement (hipModuleLaunchKernel « extra ») */
#define HIP_LAUNCH_PARAM_BUFFER_POINTER ((void*)0x01)
#define HIP_LAUNCH_PARAM_BUFFER_SIZE ((void*)0x02)
#define HIP_LAUNCH_PARAM_END ((void*)0x03)

/* ------------------------------------------------------------------------- */
/* Structures géométriques                                                    */
/* ------------------------------------------------------------------------- */
typedef struct dim3 {
  uint32_t x;
  uint32_t y;
  uint32_t z;
#ifdef __cplusplus
#if defined(__CUDA__) || defined(__HIP__)
  __attribute__((host, device))
#endif
  constexpr dim3(uint32_t _x = 1, uint32_t _y = 1, uint32_t _z = 1) : x(_x), y(_y), z(_z) {}
#endif
} dim3;

typedef struct hipExtent {
  size_t width;
  size_t height;
  size_t depth;
} hipExtent;

typedef struct hipPos {
  size_t x;
  size_t y;
  size_t z;
} hipPos;

typedef struct hipPitchedPtr {
  void* ptr;
  size_t pitch;
  size_t xsize;
  size_t ysize;
} hipPitchedPtr;

typedef void (*hipStreamCallback_t)(hipStream_t stream, hipError_t status, void* userData);
typedef void (*hipHostFn_t)(void* userData);

/* ------------------------------------------------------------------------- */
/* Canaux / tableaux (déclarés pour la compatibilité ; tableaux non émulés)   */
/* ------------------------------------------------------------------------- */
typedef enum hipChannelFormatKind {
  hipChannelFormatKindSigned = 0,
  hipChannelFormatKindUnsigned = 1,
  hipChannelFormatKindFloat = 2,
  hipChannelFormatKindNone = 3
} hipChannelFormatKind;

typedef struct hipChannelFormatDesc {
  int x;
  int y;
  int z;
  int w;
  enum hipChannelFormatKind f;
} hipChannelFormatDesc;

typedef struct hip_Memcpy2D {
  size_t srcXInBytes;
  size_t srcY;
  hipMemoryType srcMemoryType;
  const void* srcHost;
  hipDeviceptr_t srcDevice;
  hipArray_t srcArray;
  size_t srcPitch;
  size_t dstXInBytes;
  size_t dstY;
  hipMemoryType dstMemoryType;
  void* dstHost;
  hipDeviceptr_t dstDevice;
  hipArray_t dstArray;
  size_t dstPitch;
  size_t WidthInBytes;
  size_t Height;
} hip_Memcpy2D;

typedef struct hipMemcpy3DParms {
  hipArray_t srcArray;
  struct hipPos srcPos;
  struct hipPitchedPtr srcPtr;
  hipArray_t dstArray;
  struct hipPos dstPos;
  struct hipPitchedPtr dstPtr;
  struct hipExtent extent;
  enum hipMemcpyKind kind;
} hipMemcpy3DParms;

/* ------------------------------------------------------------------------- */
/* Lancements étendus                                                         */
/* ------------------------------------------------------------------------- */
typedef struct hipLaunchParams_t {
  void* func;
  dim3 gridDim;
  dim3 blockDim;
  void** args;
  size_t sharedMem;
  hipStream_t stream;
} hipLaunchParams;

typedef struct hipFunctionLaunchParams_t {
  hipFunction_t function;
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  hipStream_t hStream;
  void** kernelParams;
} hipFunctionLaunchParams;

typedef enum hipLaunchAttributeID {
  hipLaunchAttributeAccessPolicyWindow = 1,
  hipLaunchAttributeCooperative = 2,
  hipLaunchAttributePriority = 8
} hipLaunchAttributeID;

typedef struct hipLaunchAttribute_st {
  hipLaunchAttributeID id;
  char pad[8 - sizeof(hipLaunchAttributeID)];
  union {
    char pad64[64];
    int cooperative;
    int priority;
  } val;
} hipLaunchAttribute;

typedef struct hipLaunchConfig_st {
  dim3 gridDim;
  dim3 blockDim;
  size_t dynamicSmemBytes;
  hipStream_t stream;
  hipLaunchAttribute* attrs;
  unsigned int numAttrs;
} hipLaunchConfig_t;

typedef struct HIP_LAUNCH_CONFIG_st {
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  hipStream_t hStream;
  hipLaunchAttribute* attrs;
  unsigned int numAttrs;
} HIP_LAUNCH_CONFIG;

/* ------------------------------------------------------------------------- */
/* Capture de flux / graphes (non émulés : la capture est toujours inactive)  */
/* ------------------------------------------------------------------------- */
typedef struct ihipGraph* hipGraph_t;
typedef struct hipGraphNode* hipGraphNode_t;
typedef struct hipGraphExec* hipGraphExec_t;

typedef enum hipStreamCaptureMode {
  hipStreamCaptureModeGlobal = 0,
  hipStreamCaptureModeThreadLocal,
  hipStreamCaptureModeRelaxed
} hipStreamCaptureMode;

/* ------------------------------------------------------------------------- */
/* Pools mémoire (minimaux)                                                   */
/* ------------------------------------------------------------------------- */
typedef enum hipMemPoolAttr {
  hipMemPoolReuseFollowEventDependencies = 0x1,
  hipMemPoolReuseAllowOpportunistic = 0x2,
  hipMemPoolReuseAllowInternalDependencies = 0x3,
  hipMemPoolAttrReleaseThreshold = 0x4,
  hipMemPoolAttrReservedMemCurrent = 0x5,
  hipMemPoolAttrReservedMemHigh = 0x6,
  hipMemPoolAttrUsedMemCurrent = 0x7,
  hipMemPoolAttrUsedMemHigh = 0x8
} hipMemPoolAttr;

/* hipGetProcAddress */
typedef enum hipDriverProcAddressQueryResult {
  HIP_GET_PROC_ADDRESS_SUCCESS = 0,
  HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND = 1,
  HIP_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT = 2
} hipDriverProcAddressQueryResult;

#endif /* GPUEMU_HIP_TYPES_H */
