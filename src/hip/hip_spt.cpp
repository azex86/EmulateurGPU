// gpuemu — variantes « _spt » (flux par défaut par thread) de l'API HIP.
//
// Les binaires compilés avec -fgpu-default-stream=per-thread (ou
// HIP_API_PER_THREAD_DEFAULT_STREAM) appellent ces symboles. Toutes les opérations
// étant synchrones dans l'émulation, elles se comportent exactement comme les
// versions ordinaires (hipStreamPerThread est accepté partout).
#include "hip_internal.h"

#define SPT(ret_t, name, params, args) \
  GPUEMU_EXPORT ret_t name##_spt params { return name args; }

static inline hipStream_t spt(hipStream_t s) { return s ? s : hipStreamPerThread; }

SPT(hipError_t, hipMemcpy, (void* dst, const void* src, size_t n, hipMemcpyKind k), (dst, src, n, k))
SPT(hipError_t, hipMemcpyToSymbol, (const void* sym, const void* src, size_t n, size_t off, hipMemcpyKind k),
    (sym, src, n, off, k))
SPT(hipError_t, hipMemcpyFromSymbol, (void* dst, const void* sym, size_t n, size_t off, hipMemcpyKind k),
    (dst, sym, n, off, k))
SPT(hipError_t, hipMemcpy2D,
    (void* dst, size_t dp, const void* src, size_t sp, size_t w, size_t h, hipMemcpyKind k),
    (dst, dp, src, sp, w, h, k))
SPT(hipError_t, hipMemcpy3D, (const hipMemcpy3DParms* p), (p))
SPT(hipError_t, hipMemset, (void* dst, int v, size_t n), (dst, v, n))
SPT(hipError_t, hipMemset2D, (void* dst, size_t pitch, int v, size_t w, size_t h), (dst, pitch, v, w, h))
SPT(hipError_t, hipMemset3D, (hipPitchedPtr p, int v, hipExtent e), (p, v, e))
SPT(hipError_t, hipMemcpyAsync, (void* dst, const void* src, size_t n, hipMemcpyKind k, hipStream_t s),
    (dst, src, n, k, spt(s)))
SPT(hipError_t, hipMemcpyToSymbolAsync,
    (const void* sym, const void* src, size_t n, size_t off, hipMemcpyKind k, hipStream_t s),
    (sym, src, n, off, k, spt(s)))
SPT(hipError_t, hipMemcpyFromSymbolAsync,
    (void* dst, const void* sym, size_t n, size_t off, hipMemcpyKind k, hipStream_t s),
    (dst, sym, n, off, k, spt(s)))
SPT(hipError_t, hipMemcpy2DAsync,
    (void* dst, size_t dp, const void* src, size_t sp, size_t w, size_t h, hipMemcpyKind k, hipStream_t s),
    (dst, dp, src, sp, w, h, k, spt(s)))
SPT(hipError_t, hipMemcpy3DAsync, (const hipMemcpy3DParms* p, hipStream_t s), (p, spt(s)))
SPT(hipError_t, hipMemsetAsync, (void* dst, int v, size_t n, hipStream_t s), (dst, v, n, spt(s)))
SPT(hipError_t, hipMemset2DAsync, (void* dst, size_t pitch, int v, size_t w, size_t h, hipStream_t s),
    (dst, pitch, v, w, h, spt(s)))
SPT(hipError_t, hipMemset3DAsync, (hipPitchedPtr p, int v, hipExtent e, hipStream_t s), (p, v, e, spt(s)))
SPT(hipError_t, hipStreamQuery, (hipStream_t s), (spt(s)))
SPT(hipError_t, hipStreamSynchronize, (hipStream_t s), (spt(s)))
SPT(hipError_t, hipStreamGetPriority, (hipStream_t s, int* p), (spt(s), p))
SPT(hipError_t, hipStreamGetFlags, (hipStream_t s, unsigned int* f), (spt(s), f))
SPT(hipError_t, hipStreamWaitEvent, (hipStream_t s, hipEvent_t e, unsigned int f), (spt(s), e, f))
SPT(hipError_t, hipEventRecord, (hipEvent_t e, hipStream_t s), (e, spt(s)))
SPT(hipError_t, hipLaunchKernel,
    (const void* f, dim3 g, dim3 b, void** args, size_t smem, hipStream_t s), (f, g, b, args, smem, spt(s)))
SPT(hipError_t, hipLaunchCooperativeKernel,
    (const void* f, dim3 g, dim3 b, void** args, unsigned int smem, hipStream_t s), (f, g, b, args, smem, spt(s)))
SPT(hipError_t, hipStreamAddCallback, (hipStream_t s, hipStreamCallback_t cb, void* u, unsigned int f),
    (spt(s), cb, u, f))
SPT(hipError_t, hipLaunchHostFunc, (hipStream_t s, hipHostFn_t fn, void* u), (spt(s), fn, u))
SPT(hipError_t, hipStreamIsCapturing, (hipStream_t s, hipStreamCaptureStatus* st), (spt(s), st))
SPT(hipError_t, hipStreamGetCaptureInfo, (hipStream_t s, hipStreamCaptureStatus* st, unsigned long long* id),
    (spt(s), st, id))
SPT(hipError_t, hipStreamGetCaptureInfo_v2,
    (hipStream_t s, hipStreamCaptureStatus* st, unsigned long long* id, hipGraph_t* g, const hipGraphNode_t** d,
     size_t* n),
    (spt(s), st, id, g, d, n))
SPT(hipError_t, hipStreamBeginCapture, (hipStream_t s, hipStreamCaptureMode m), (spt(s), m))
SPT(hipError_t, hipStreamEndCapture, (hipStream_t s, hipGraph_t* g), (spt(s), g))
