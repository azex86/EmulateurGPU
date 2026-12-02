// gpuemu — macros communes HIP (plate-forme AMD émulée)
#ifndef HIP_COMMON_H
#define HIP_COMMON_H

// gpuemu émule la plate-forme AMD (ROCm) : le code HIP voit __HIP_PLATFORM_AMD__.
#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif
#if !defined(__HIP_PLATFORM_HCC__)
#define __HIP_PLATFORM_HCC__ 1
#endif
#define __GPUEMU_HIP__ 1

// Compilation HIP par clang (passe hôte « -x hip » ou passe device gpuemu « -x cuda »)
#if defined(__clang__) && (defined(__HIP__) || defined(__CUDA__))
#define __GPUEMU_HIP_CLANG__ 1
#ifndef __HIPCC__
#define __HIPCC__ 1
#endif
#endif

#if defined(__GPUEMU_HIP_CLANG__)
#ifndef __host__
#define __host__ __attribute__((host))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __constant__
#define __constant__ __attribute__((constant))
#endif
#ifndef __managed__
#if defined(__HIP_DEVICE_COMPILE__)
// Passe device (cible PTX) : une variable gérée est une variable globale du module.
#define __managed__ __attribute__((device))
#else
#define __managed__ __attribute__((managed))
#endif
#endif
#ifndef __launch_bounds__
#define __launch_bounds_impl0__(t) __attribute__((launch_bounds(t)))
#define __launch_bounds_impl1__(t, b) __attribute__((launch_bounds(t, b)))
#define __launch_bounds_sel__(_1, _2, NAME, ...) NAME
#define __launch_bounds__(...) __launch_bounds_sel__(__VA_ARGS__, __launch_bounds_impl1__, __launch_bounds_impl0__, )(__VA_ARGS__)
#endif
#else
// Compilateur hôte ordinaire (g++, clang++ sans -x hip) : qualificatifs neutres.
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#endif

#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
// __noinline__ : mot-clé reconnu par clang en mode CUDA/HIP ; on ne le redéfinit pas
// (une macro casserait libstdc++ qui utilise __attribute__((__noinline__))).

#define HIP_SYMBOL(X) (&(X))

#if defined(__cplusplus)
#define __dparm(x) = x
#else
#define __dparm(x)
#endif

#if defined(__cplusplus)
#define HIP_EXTERN_C_BEGIN extern "C" {
#define HIP_EXTERN_C_END }
#else
#define HIP_EXTERN_C_BEGIN
#define HIP_EXTERN_C_END
#endif

#ifndef DEPRECATED
#define DEPRECATED(msg) __attribute__((deprecated(msg)))
#endif
#define HIP_DEPRECATED_MSG "API obsolète (conservée pour compatibilité)."

#endif
