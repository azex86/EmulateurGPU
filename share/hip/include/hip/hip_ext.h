// gpuemu — extensions AMD de HIP (<hip/hip_ext.h>)
#ifndef HIP_INCLUDE_HIP_HIP_EXT_H
#define HIP_INCLUDE_HIP_HIP_EXT_H

#include <hip/hip_runtime.h>

// hipExtLaunchKernelGGL : comme hipLaunchKernelGGL, avec événements de début/fin et drapeaux.
#if defined(__cplusplus)
template <typename... Args, typename F = void (*)(Args...)>
static inline void hipExtLaunchKernelGGL(F kernel, const dim3& numBlocks, const dim3& dimBlocks,
                                         size_t sharedMemBytes, hipStream_t stream, hipEvent_t startEvent,
                                         hipEvent_t stopEvent, uint32_t flags, Args... args) {
  void* params[sizeof...(Args) > 0 ? sizeof...(Args) : 1] = {(void*)&args...};
  (void)hipExtLaunchKernel(reinterpret_cast<const void*>(kernel), numBlocks, dimBlocks, params, sharedMemBytes,
                           stream, startEvent, stopEvent, (int)flags);
}
#endif

#endif
