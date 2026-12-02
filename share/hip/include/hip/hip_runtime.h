// gpuemu — en-tête principal HIP (<hip/hip_runtime.h>)
//
// Fournit l'API hôte (hip_runtime_api.h), les types vectoriels et, lorsqu'il est
// compilé par clang en mode HIP/CUDA (gpuemu-hipcc), les qualificatifs et
// fonctions côté device (threadIdx, __syncthreads, atomiques, shuffles, maths...).
//
// Note : dans le code device compilé par gpuemu-hipcc, warpSize vaut 32 (moteur
// PTX de gpuemu), voir hip/amd_detail/gpuemu_device.h.
#ifndef HIP_INCLUDE_HIP_HIP_RUNTIME_H
#define HIP_INCLUDE_HIP_HIP_RUNTIME_H

#include <hip/hip_common.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_vector_types.h>

#if defined(__GPUEMU_HIP_CLANG__) && defined(__cplusplus)
#include <hip/amd_detail/gpuemu_device.h>
#endif

// Lancement « à la HIP » : hipLaunchKernelGGL(noyau, grille, bloc, smem, flux, args...)
#if defined(__GPUEMU_HIP_CLANG__)
#define hipLaunchKernelGGLInternal(kernelName, numBlocks, numThreads, memPerBlock, streamId, ...) \
  do {                                                                                           \
    kernelName<<<(numBlocks), (numThreads), (memPerBlock), (streamId)>>>(__VA_ARGS__);           \
  } while (0)
#define hipLaunchKernelGGL(kernelName, ...) hipLaunchKernelGGLInternal((kernelName), __VA_ARGS__)
#endif
#define HIP_KERNEL_NAME(...) __VA_ARGS__
#define HIP_DYNAMIC_SHARED(type, var) extern __shared__ type var[];
#define HIP_DYNAMIC_SHARED_ATTRIBUTE

#endif
