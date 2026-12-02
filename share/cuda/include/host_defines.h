/* gpuemu — qualificatifs CUDA (host_defines.h) */
#ifndef __GPUEMU_HOST_DEFINES_H__
#define __GPUEMU_HOST_DEFINES_H__

#if defined(__CUDA__) && defined(__clang__)
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
/* clang ne gère __managed__ qu'en mode HIP : la variable est traitée comme
 * __device__ (accessible depuis le device et via cudaMemcpy*Symbol, pas par
 * référence directe depuis le code hôte). cudaMallocManaged fonctionne. */
#define __managed__ __attribute__((device))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#define __grid_constant__ __attribute__((grid_constant))
#else
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#define __global__
#define __shared__
#define __constant__
#define __managed__
#define __launch_bounds__(...)
#define __grid_constant__
#endif

#define __forceinline__ __inline__ __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __align__(n) __attribute__((aligned(n)))
#define __thread__ __thread
#define __import__
#define __export__
#define __cdecl
#define __annotate__(a) __attribute__((a))
#define __location__(a) __annotate__(a)
#define CUDARTAPI
#define __device_builtin__
#define __device_builtin_texture_type__
#define __device_builtin_surface_type__
#define __cudart_builtin__
#define __builtin_align__(a) __align__(a)
#ifndef __restrict__
#define __restrict__ __restrict
#endif

#endif
