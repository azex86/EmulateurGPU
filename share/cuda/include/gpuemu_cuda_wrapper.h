/*
 * gpuemu — environnement de compilation CUDA pour clang sans SDK NVIDIA.
 *
 * Inclus automatiquement par gpuemu-cc (-include). Joue le rôle de
 * __clang_cuda_runtime_wrapper.h : il assemble les en-têtes autonomes de clang
 * (maths, intrinsèques, variables intégrées) et ajoute ce que fournissent
 * normalement les en-têtes du SDK CUDA (atomicAdd, printf device, assert...).
 * Les fonctions mathématiques libdevice (__nv_*) sont exécutées nativement par
 * le moteur gpuemu.
 */
#ifndef __GPUEMU_CUDA_WRAPPER_H__
#define __GPUEMU_CUDA_WRAPPER_H__

#if defined(__CUDA__) && defined(__clang__)

#include <__clang_cuda_math_forward_declares.h>

#define __CUDACC__
#define __CUDACC_VER_MAJOR__ 12
#define __CUDACC_VER_MINOR__ 8
#define __CUDACC_VER_BUILD__ 0
#define __CUDA_API_VER_MAJOR__ 12
#define __CUDA_API_VER_MINOR__ 8
#define __GPUEMU__ 1

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>

#include "cuda.h"
#include "host_defines.h"
#include "__clang_cuda_builtin_vars.h"
#include "cuda_runtime.h"

// Fonctions de la bibliothèque C appelables depuis le device (exécutées nativement)
extern "C" {
__device__ int vprintf(const char*, const char*);
__device__ void __assertfail(const char* message, const char* file, unsigned int line, const char* function,
                             size_t charSize);
__device__ void* malloc(size_t) __THROW;
__device__ void free(void*) __THROW;
__device__ void __assert_fail(const char* __assertion, const char* __file, unsigned int __line,
                              const char* __function) __THROW;
__device__ int printf(const char*, ...);
}

#include <__clang_cuda_libdevice_declares.h>
#include <__clang_cuda_device_functions.h>
#include <__clang_cuda_math.h>

#define __GE_DEV static __device__ __inline__ __attribute__((always_inline))

// --- Atomiques -------------------------------------------------------------
#define __GE_ATOMIC_FAMILY(SUFFIX)                                                                                        \
  __GE_DEV int atomicAdd##SUFFIX(int* p, int v) { return __iAtomicAdd##SUFFIX(p, v); }                                   \
  __GE_DEV unsigned int atomicAdd##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicAdd##SUFFIX(p, v); }        \
  __GE_DEV unsigned long long atomicAdd##SUFFIX(unsigned long long* p, unsigned long long v) {                            \
    return __ullAtomicAdd##SUFFIX(p, v);                                                                                  \
  }                                                                                                                       \
  __GE_DEV float atomicAdd##SUFFIX(float* p, float v) { return __fAtomicAdd##SUFFIX(p, v); }                             \
  __GE_DEV double atomicAdd##SUFFIX(double* p, double v) { return __dAtomicAdd##SUFFIX(p, v); }                          \
  __GE_DEV int atomicSub##SUFFIX(int* p, int v) { return __iAtomicAdd##SUFFIX(p, -v); }                                  \
  __GE_DEV unsigned int atomicSub##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicAdd##SUFFIX(p, 0u - v); }   \
  __GE_DEV int atomicExch##SUFFIX(int* p, int v) { return __iAtomicExch##SUFFIX(p, v); }                                 \
  __GE_DEV unsigned int atomicExch##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicExch##SUFFIX(p, v); }      \
  __GE_DEV unsigned long long atomicExch##SUFFIX(unsigned long long* p, unsigned long long v) {                           \
    return __ullAtomicExch##SUFFIX(p, v);                                                                                 \
  }                                                                                                                       \
  __GE_DEV float atomicExch##SUFFIX(float* p, float v) { return __fAtomicExch##SUFFIX(p, v); }                           \
  __GE_DEV int atomicMin##SUFFIX(int* p, int v) { return __iAtomicMin##SUFFIX(p, v); }                                   \
  __GE_DEV unsigned int atomicMin##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicMin##SUFFIX(p, v); }        \
  __GE_DEV long long atomicMin##SUFFIX(long long* p, long long v) { return __illAtomicMin##SUFFIX(p, v); }               \
  __GE_DEV unsigned long long atomicMin##SUFFIX(unsigned long long* p, unsigned long long v) {                            \
    return __ullAtomicMin##SUFFIX(p, v);                                                                                  \
  }                                                                                                                       \
  __GE_DEV int atomicMax##SUFFIX(int* p, int v) { return __iAtomicMax##SUFFIX(p, v); }                                   \
  __GE_DEV unsigned int atomicMax##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicMax##SUFFIX(p, v); }        \
  __GE_DEV long long atomicMax##SUFFIX(long long* p, long long v) { return __illAtomicMax##SUFFIX(p, v); }               \
  __GE_DEV unsigned long long atomicMax##SUFFIX(unsigned long long* p, unsigned long long v) {                            \
    return __ullAtomicMax##SUFFIX(p, v);                                                                                  \
  }                                                                                                                       \
  __GE_DEV unsigned int atomicInc##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicInc##SUFFIX(p, v); }        \
  __GE_DEV unsigned int atomicDec##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicDec##SUFFIX(p, v); }        \
  __GE_DEV int atomicCAS##SUFFIX(int* p, int c, int v) { return __iAtomicCAS##SUFFIX(p, c, v); }                         \
  __GE_DEV unsigned int atomicCAS##SUFFIX(unsigned int* p, unsigned int c, unsigned int v) {                              \
    return __uAtomicCAS##SUFFIX(p, c, v);                                                                                 \
  }                                                                                                                       \
  __GE_DEV unsigned long long atomicCAS##SUFFIX(unsigned long long* p, unsigned long long c, unsigned long long v) {       \
    return __ullAtomicCAS##SUFFIX(p, c, v);                                                                               \
  }                                                                                                                       \
  __GE_DEV int atomicAnd##SUFFIX(int* p, int v) { return __iAtomicAnd##SUFFIX(p, v); }                                   \
  __GE_DEV unsigned int atomicAnd##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicAnd##SUFFIX(p, v); }        \
  __GE_DEV unsigned long long atomicAnd##SUFFIX(unsigned long long* p, unsigned long long v) {                            \
    return __ullAtomicAnd##SUFFIX(p, v);                                                                                  \
  }                                                                                                                       \
  __GE_DEV int atomicOr##SUFFIX(int* p, int v) { return __iAtomicOr##SUFFIX(p, v); }                                     \
  __GE_DEV unsigned int atomicOr##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicOr##SUFFIX(p, v); }          \
  __GE_DEV unsigned long long atomicOr##SUFFIX(unsigned long long* p, unsigned long long v) {                             \
    return __ullAtomicOr##SUFFIX(p, v);                                                                                   \
  }                                                                                                                       \
  __GE_DEV int atomicXor##SUFFIX(int* p, int v) { return __iAtomicXor##SUFFIX(p, v); }                                   \
  __GE_DEV unsigned int atomicXor##SUFFIX(unsigned int* p, unsigned int v) { return __uAtomicXor##SUFFIX(p, v); }        \
  __GE_DEV unsigned long long atomicXor##SUFFIX(unsigned long long* p, unsigned long long v) {                            \
    return __ullAtomicXor##SUFFIX(p, v);                                                                                  \
  }

__GE_ATOMIC_FAMILY()
__GE_ATOMIC_FAMILY(_block)
__GE_ATOMIC_FAMILY(_system)
#undef __GE_ATOMIC_FAMILY

__GE_DEV unsigned short atomicCAS(unsigned short* p, unsigned short c, unsigned short v) {
  // CAS 16 bits émulé sur le mot de 32 bits englobant
  unsigned int* base = (unsigned int*)((size_t)p & ~(size_t)3);
  unsigned int shift = ((size_t)p & 2) ? 16 : 0;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    if (((assumed >> shift) & 0xffffu) != c) return (unsigned short)((assumed >> shift) & 0xffffu);
    unsigned int nv = (assumed & ~(0xffffu << shift)) | ((unsigned int)v << shift);
    old = __uAtomicCAS(base, assumed, nv);
  } while (old != assumed);
  return c;
}

// --- Divers ------------------------------------------------------------------
__GE_DEV unsigned long long __globaltimer() { return __nvvm_read_ptx_sreg_globaltimer(); }
__GE_DEV unsigned int __smid() { return (unsigned int)__nvvm_read_ptx_sreg_smid(); }
__GE_DEV unsigned int __laneid() { return (unsigned int)__nvvm_read_ptx_sreg_laneid(); }
__GE_DEV unsigned int __lanemask_lt() { return (unsigned int)__nvvm_read_ptx_sreg_lanemask_lt(); }

// min/max entiers et flottants (fournis par les en-têtes CUDA)
__GE_DEV unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
__GE_DEV unsigned int min(int a, unsigned int b) { return (unsigned)a < b ? (unsigned)a : b; }
__GE_DEV unsigned int min(unsigned int a, int b) { return a < (unsigned)b ? a : (unsigned)b; }
__GE_DEV long long min(long long a, long long b) { return a < b ? a : b; }
__GE_DEV unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
__GE_DEV long min(long a, long b) { return a < b ? a : b; }
__GE_DEV unsigned long min(unsigned long a, unsigned long b) { return a < b ? a : b; }
__GE_DEV float min(float a, float b) { return fminf(a, b); }
__GE_DEV double min(double a, double b) { return fmin(a, b); }
__GE_DEV double min(float a, double b) { return fmin((double)a, b); }
__GE_DEV double min(double a, float b) { return fmin(a, (double)b); }
__GE_DEV unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
__GE_DEV unsigned int max(int a, unsigned int b) { return (unsigned)a > b ? (unsigned)a : b; }
__GE_DEV unsigned int max(unsigned int a, int b) { return a > (unsigned)b ? a : (unsigned)b; }
__GE_DEV long long max(long long a, long long b) { return a > b ? a : b; }
__GE_DEV unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
__GE_DEV long max(long a, long b) { return a > b ? a : b; }
__GE_DEV unsigned long max(unsigned long a, unsigned long b) { return a > b ? a : b; }
__GE_DEV float max(float a, float b) { return fmaxf(a, b); }
__GE_DEV double max(double a, double b) { return fmax(a, b); }
__GE_DEV double max(float a, double b) { return fmax((double)a, b); }
__GE_DEV double max(double a, float b) { return fmax(a, (double)b); }

#undef __GE_DEV

// Conversions des variables intégrées vers dim3/uint3
__device__ inline __cuda_builtin_threadIdx_t::operator dim3() const { return dim3(x, y, z); }
__device__ inline __cuda_builtin_threadIdx_t::operator uint3() const { return {x, y, z}; }
__device__ inline __cuda_builtin_blockIdx_t::operator dim3() const { return dim3(x, y, z); }
__device__ inline __cuda_builtin_blockIdx_t::operator uint3() const { return {x, y, z}; }
__device__ inline __cuda_builtin_blockDim_t::operator dim3() const { return dim3(x, y, z); }
__device__ inline __cuda_builtin_blockDim_t::operator uint3() const { return {x, y, z}; }
__device__ inline __cuda_builtin_gridDim_t::operator dim3() const { return dim3(x, y, z); }
__device__ inline __cuda_builtin_gridDim_t::operator uint3() const { return {x, y, z}; }

// Prédicats et conversions d'espaces d'adressage (sm_20/sm_80 intrinsics du SDK)
__device__ __inline__ unsigned int __isGlobal(const void* p) { return __nvvm_isspacep_global(p); }
__device__ __inline__ unsigned int __isShared(const void* p) { return __nvvm_isspacep_shared(p); }
__device__ __inline__ unsigned int __isConstant(const void* p) { return __nvvm_isspacep_const(p); }
__device__ __inline__ unsigned int __isLocal(const void* p) { return __nvvm_isspacep_local(p); }
__device__ __inline__ size_t __cvta_generic_to_global(const void* p) { return (size_t)(void __attribute__((address_space(1)))*)p; }
__device__ __inline__ size_t __cvta_generic_to_shared(const void* p) { return (size_t)(void __attribute__((address_space(3)))*)p; }
__device__ __inline__ size_t __cvta_generic_to_constant(const void* p) { return (size_t)(void __attribute__((address_space(4)))*)p; }
__device__ __inline__ size_t __cvta_generic_to_local(const void* p) { return (size_t)(void __attribute__((address_space(5)))*)p; }
__device__ __inline__ void* __cvta_global_to_generic(size_t a) { return (void*)(void __attribute__((address_space(1)))*)a; }
__device__ __inline__ void* __cvta_shared_to_generic(size_t a) { return (void*)(void __attribute__((address_space(3)))*)a; }
__device__ __inline__ void* __cvta_constant_to_generic(size_t a) { return (void*)(void __attribute__((address_space(4)))*)a; }
__device__ __inline__ void* __cvta_local_to_generic(size_t a) { return (void*)(void __attribute__((address_space(5)))*)a; }

#include <__clang_cuda_cmath.h>
#include <__clang_cuda_intrinsics.h>
#include <__clang_cuda_complex_builtins.h>

#endif /* __CUDA__ && __clang__ */
#endif /* __GPUEMU_CUDA_WRAPPER_H__ */
