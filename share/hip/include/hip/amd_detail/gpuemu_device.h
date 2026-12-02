// gpuemu — fonctions côté device de HIP (compilation par gpuemu-hipcc)
//
// gpuemu-hipcc compile chaque source HIP en deux passes clang :
//   - passe device : « -x cuda » vers PTX (sm_80), avec __HIP_DEVICE_COMPILE__=1 ;
//   - passe hôte   : « -x hip --offload-host-only », PTX embarqué.
// Ce fichier fournit aux deux passes les mêmes déclarations ; les corps utilisant
// les intrinsèques NVVM ne sont compilés que dans la passe device.
//
// IMPORTANT — taille de warp : les noyaux s'exécutent sur le moteur PTX de gpuemu
// avec des warps de 32 threads. Dans le code device, warpSize vaut donc 32 (et
// __AMDGCN_WAVEFRONT_SIZE aussi), même si hipDeviceProp_t::warpSize annonce 64
// pour un GPU CDNA (MI100/MI200/MI300) émulé. Les masques de ballot/shuffle
// sont des entiers 64 bits (comme HIP) dont seuls les 32 bits de poids faible
// sont significatifs.
#ifndef GPUEMU_HIP_DEVICE_H
#define GPUEMU_HIP_DEVICE_H

#if !defined(__GPUEMU_HIP_CLANG__)
#error "gpuemu_device.h nécessite clang en mode HIP/CUDA (utilisez gpuemu-hipcc)"
#endif

#include <hip/hip_vector_types.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__)
#define __GPUEMU_DEVPASS 1
#endif

#define __GPUEMU_DEV static __device__ __forceinline__
#define __GPUEMU_HDI static __host__ __device__ __forceinline__

// ===========================================================================
// Taille de warp (voir l'en-tête)
// ===========================================================================
static constexpr int warpSize = 32;
#ifndef __AMDGCN_WAVEFRONT_SIZE
#define __AMDGCN_WAVEFRONT_SIZE 32
#endif

// ===========================================================================
// Variables intégrées : threadIdx, blockIdx, blockDim, gridDim
// ===========================================================================
#if defined(__GPUEMU_DEVPASS)
#define __GPUEMU_SREG(n) __nvvm_read_ptx_sreg_##n()
#else
#define __GPUEMU_SREG(n) 0u  // passe hôte : jamais exécuté
#endif

#define __GPUEMU_BUILTIN_FIELD(FIELD, SREG)                                     \
  __declspec(property(get = __get_##FIELD)) unsigned int FIELD;                 \
  static __device__ __forceinline__ unsigned int __get_##FIELD(void) {          \
    return (unsigned int)__GPUEMU_SREG(SREG);                                   \
  }
#define __GPUEMU_BUILTIN_TYPE(NAME, PX)                                                          \
  struct NAME {                                                                                  \
    __GPUEMU_BUILTIN_FIELD(x, PX##_x)                                                            \
    __GPUEMU_BUILTIN_FIELD(y, PX##_y)                                                            \
    __GPUEMU_BUILTIN_FIELD(z, PX##_z)                                                            \
    __device__ operator dim3() const { return dim3(__get_x(), __get_y(), __get_z()); }           \
    __device__ operator uint3() const { return uint3(__get_x(), __get_y(), __get_z()); }         \
                                                                                                 \
   private:                                                                                      \
    __device__ NAME() = delete;                                                                  \
    __device__ NAME(const NAME&) = delete;                                                       \
    __device__ void operator=(const NAME&) const = delete;                                       \
    __device__ NAME* operator&() const = delete;                                                 \
  };

__GPUEMU_BUILTIN_TYPE(__gpuemu_threadIdx_t, tid)
__GPUEMU_BUILTIN_TYPE(__gpuemu_blockIdx_t, ctaid)
__GPUEMU_BUILTIN_TYPE(__gpuemu_blockDim_t, ntid)
__GPUEMU_BUILTIN_TYPE(__gpuemu_gridDim_t, nctaid)

extern const __device__ __attribute__((weak)) __gpuemu_threadIdx_t threadIdx;
extern const __device__ __attribute__((weak)) __gpuemu_blockIdx_t blockIdx;
extern const __device__ __attribute__((weak)) __gpuemu_blockDim_t blockDim;
extern const __device__ __attribute__((weak)) __gpuemu_gridDim_t gridDim;

#undef __GPUEMU_BUILTIN_TYPE
#undef __GPUEMU_BUILTIN_FIELD

// Anciens noms HIP
#define hipThreadIdx_x (threadIdx.x)
#define hipThreadIdx_y (threadIdx.y)
#define hipThreadIdx_z (threadIdx.z)
#define hipBlockIdx_x (blockIdx.x)
#define hipBlockIdx_y (blockIdx.y)
#define hipBlockIdx_z (blockIdx.z)
#define hipBlockDim_x (blockDim.x)
#define hipBlockDim_y (blockDim.y)
#define hipBlockDim_z (blockDim.z)
#define hipGridDim_x (gridDim.x)
#define hipGridDim_y (gridDim.y)
#define hipGridDim_z (gridDim.z)

// ===========================================================================
// Bibliothèque mathématique device
// Réutilise les en-têtes mathématiques CUDA de clang : chaque fonction libm est
// redirigée vers son équivalent libdevice « __nv_* », que le moteur PTX de gpuemu
// exécute nativement (appel externe dans le PTX).
// ===========================================================================
#include <__clang_cuda_math_forward_declares.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Ces en-têtes de clang exigent __CUDA__ (absent de la passe hôte « -x hip ») et
// CUDA_VERSION >= 9.0 : on les définit temporairement, sans les exposer au code utilisateur.
#pragma push_macro("CUDA_VERSION")
#pragma push_macro("__CUDA__")
#undef CUDA_VERSION
#define CUDA_VERSION 12040
#ifndef __CUDA__
#define __CUDA__ 1
#endif
#include <__clang_cuda_libdevice_declares.h>

// Fonctions de classification attendues par __clang_cuda_cmath.h
__GPUEMU_DEV int __isinff(float a) { return __builtin_isinf(a); }
__GPUEMU_DEV int __isnanf(float a) { return __builtin_isnan(a); }
__GPUEMU_DEV int __finitef(float a) { return __builtin_isfinite(a); }
__GPUEMU_DEV int __isinf(double a) { return __builtin_isinf(a); }
__GPUEMU_DEV int __isnan(double a) { return __builtin_isnan(a); }
__GPUEMU_DEV int __isfinited(double a) { return __builtin_isfinite(a); }
__GPUEMU_DEV int __signbitf(float a) { return __builtin_signbit(a); }
__GPUEMU_DEV int __signbitd(double a) { return __builtin_signbit(a); }
// Conversions utilisées par __clang_cuda_math.h (lrintf, ...)
static __host__ __device__ __forceinline__ int __float2int_rn(float x) { return (int)__builtin_rintf(x); }
static __host__ __device__ __forceinline__ long long __float2ll_rn(float x) { return (long long)__builtin_rintf(x); }

#include <__clang_cuda_math.h>
#include <__clang_cuda_cmath.h>
#pragma pop_macro("__CUDA__")
#pragma pop_macro("CUDA_VERSION")

// min / max supplémentaires (HIP les fournit pour tous les types entiers et flottants)
__GPUEMU_DEV unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
__GPUEMU_DEV unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }
__GPUEMU_DEV long long min(long long a, long long b) { return a < b ? a : b; }
__GPUEMU_DEV long long max(long long a, long long b) { return a > b ? a : b; }
__GPUEMU_DEV unsigned long long min(unsigned long long a, unsigned long long b) { return a < b ? a : b; }
__GPUEMU_DEV unsigned long long max(unsigned long long a, unsigned long long b) { return a > b ? a : b; }
__GPUEMU_DEV long min(long a, long b) { return a < b ? a : b; }
__GPUEMU_DEV long max(long a, long b) { return a > b ? a : b; }
__GPUEMU_DEV unsigned long min(unsigned long a, unsigned long b) { return a < b ? a : b; }
__GPUEMU_DEV unsigned long max(unsigned long a, unsigned long b) { return a > b ? a : b; }
__GPUEMU_DEV float min(float a, float b) { return __builtin_fminf(a, b); }
__GPUEMU_DEV float max(float a, float b) { return __builtin_fmaxf(a, b); }
__GPUEMU_DEV double min(double a, double b) { return __builtin_fmin(a, b); }
__GPUEMU_DEV double max(double a, double b) { return __builtin_fmax(a, b); }
// Versions hôtes (HIP/CUDA les fournissent aussi au code hôte), pour les mêmes types
#define __GPUEMU_HOST_MINMAX(T)                                               \
  static __host__ inline T min(T a, T b) { return a < b ? a : b; }            \
  static __host__ inline T max(T a, T b) { return a > b ? a : b; }
__GPUEMU_HOST_MINMAX(int)
__GPUEMU_HOST_MINMAX(unsigned int)
__GPUEMU_HOST_MINMAX(long)
__GPUEMU_HOST_MINMAX(unsigned long)
__GPUEMU_HOST_MINMAX(long long)
__GPUEMU_HOST_MINMAX(unsigned long long)
#undef __GPUEMU_HOST_MINMAX
static __host__ inline float min(float a, float b) { return __builtin_fminf(a, b); }
static __host__ inline float max(float a, float b) { return __builtin_fmaxf(a, b); }
static __host__ inline double min(double a, double b) { return __builtin_fmin(a, b); }
static __host__ inline double max(double a, double b) { return __builtin_fmax(a, b); }

// ===========================================================================
// Intrinsèques entières et flottantes (CUDA/HIP)
// ===========================================================================
__GPUEMU_HDI int __popc(unsigned int x) { return __builtin_popcount(x); }
__GPUEMU_HDI int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
__GPUEMU_HDI int __clz(int x) { return x == 0 ? 32 : __builtin_clz((unsigned)x); }
__GPUEMU_HDI int __clzll(long long x) { return x == 0 ? 64 : __builtin_clzll((unsigned long long)x); }
__GPUEMU_HDI int __ffs(int x) { return __builtin_ffs(x); }
__GPUEMU_HDI int __ffs(unsigned int x) { return __builtin_ffs((int)x); }
__GPUEMU_HDI int __ffsll(long long x) { return __builtin_ffsll(x); }
__GPUEMU_HDI int __ffsll(unsigned long long x) { return __builtin_ffsll((long long)x); }
__GPUEMU_HDI unsigned int __brev(unsigned int x) { return __builtin_bitreverse32(x); }
__GPUEMU_HDI unsigned long long __brevll(unsigned long long x) { return __builtin_bitreverse64(x); }
__GPUEMU_HDI int __mul24(int a, int b) { return ((a << 8) >> 8) * ((b << 8) >> 8); }
__GPUEMU_HDI unsigned int __umul24(unsigned int a, unsigned int b) { return (a & 0xffffff) * (b & 0xffffff); }
__GPUEMU_HDI int __mulhi(int a, int b) { return (int)(((long long)a * b) >> 32); }
__GPUEMU_HDI unsigned int __umulhi(unsigned int a, unsigned int b) { return (unsigned)(((unsigned long long)a * b) >> 32); }
__GPUEMU_HDI long long __mul64hi(long long a, long long b) { return (long long)(((__int128)a * b) >> 64); }
__GPUEMU_HDI unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
  return (unsigned long long)(((unsigned __int128)a * b) >> 64);
}
__GPUEMU_HDI int __hadd(int a, int b) { return (int)(((long long)a + b) >> 1); }
__GPUEMU_HDI int __rhadd(int a, int b) { return (int)(((long long)a + b + 1) >> 1); }
__GPUEMU_HDI unsigned int __uhadd(unsigned int a, unsigned int b) { return (unsigned)(((unsigned long long)a + b) >> 1); }
__GPUEMU_HDI unsigned int __urhadd(unsigned int a, unsigned int b) {
  return (unsigned)(((unsigned long long)a + b + 1) >> 1);
}
__GPUEMU_HDI unsigned int __sad(int a, int b, unsigned int c) { return c + (unsigned)(a > b ? a - b : b - a); }
__GPUEMU_HDI unsigned int __usad(unsigned int a, unsigned int b, unsigned int c) { return c + (a > b ? a - b : b - a); }
__GPUEMU_HDI unsigned int __byte_perm(unsigned int x, unsigned int y, unsigned int s) {
  unsigned long long v = ((unsigned long long)y << 32) | x;
  unsigned r = 0;
  for (int i = 0; i < 4; i++) r |= (unsigned)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
  return r;
}
__GPUEMU_HDI unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int sh) {
  unsigned long long v = ((unsigned long long)hi << 32) | lo;
  return (unsigned)((v << (sh & 31)) >> 32);
}
__GPUEMU_HDI unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi, unsigned int sh) {
  unsigned long long v = ((unsigned long long)hi << 32) | lo;
  return (unsigned)((v << (sh > 32 ? 32 : sh)) >> 32);
}
__GPUEMU_HDI unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int sh) {
  unsigned long long v = ((unsigned long long)hi << 32) | lo;
  return (unsigned)(v >> (sh & 31));
}
__GPUEMU_HDI unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi, unsigned int sh) {
  unsigned long long v = ((unsigned long long)hi << 32) | lo;
  return (unsigned)(v >> (sh > 32 ? 32 : sh));
}
__GPUEMU_HDI unsigned int __fns32(unsigned long long mask, unsigned int base, int offset) {
  // Position du n-ième bit à 1 (n = |offset|) en partant de « base » (inclus), vers le
  // haut si offset > 0, vers le bas sinon ; 0xffffffff si absent (sémantique CUDA __fns).
  unsigned m = (unsigned)mask;
  if (base > 31) return 0xffffffffu;
  if (offset == 0) return ((m >> base) & 1) ? base : 0xffffffffu;
  int step = offset > 0 ? 1 : -1, n = offset > 0 ? offset : -offset;
  for (int i = (int)base; i >= 0 && i < 32; i += step)
    if (((m >> i) & 1) && --n == 0) return (unsigned)i;
  return 0xffffffffu;
}
__GPUEMU_HDI unsigned int __fns(unsigned int mask, unsigned int base, int offset) { return __fns32(mask, base, offset); }
__GPUEMU_HDI unsigned int __bitextract_u32(unsigned int src, unsigned int off, unsigned int width) {
  off &= 31;
  width &= 31;
  return width == 0 ? 0 : (src >> off) & ((1u << width) - 1);
}
__GPUEMU_HDI unsigned int __bitinsert_u32(unsigned int src0, unsigned int src1, unsigned int off, unsigned int width) {
  off &= 31;
  width &= 31;
  unsigned mask = width == 0 ? 0 : ((1u << width) - 1) << off;
  return (src0 & ~mask) | ((src1 << off) & mask);
}

// Réinterprétations
__GPUEMU_HDI float __int_as_float(int x) { return __builtin_bit_cast(float, x); }
__GPUEMU_HDI int __float_as_int(float x) { return __builtin_bit_cast(int, x); }
__GPUEMU_HDI float __uint_as_float(unsigned int x) { return __builtin_bit_cast(float, x); }
__GPUEMU_HDI unsigned int __float_as_uint(float x) { return __builtin_bit_cast(unsigned int, x); }
__GPUEMU_HDI double __longlong_as_double(long long x) { return __builtin_bit_cast(double, x); }
__GPUEMU_HDI long long __double_as_longlong(double x) { return __builtin_bit_cast(long long, x); }
__GPUEMU_HDI int __double2hiint(double x) { return (int)(__builtin_bit_cast(unsigned long long, x) >> 32); }
__GPUEMU_HDI int __double2loint(double x) { return (int)__builtin_bit_cast(unsigned long long, x); }
__GPUEMU_HDI double __hiloint2double(int hi, int lo) {
  return __builtin_bit_cast(double, ((unsigned long long)(unsigned)hi << 32) | (unsigned)lo);
}

// Conversions (arrondi au plus proche pair = mode par défaut)
__GPUEMU_HDI int __float2int_rz(float x) { return (int)x; }
__GPUEMU_HDI int __float2int_rd(float x) { return (int)__builtin_floorf(x); }
__GPUEMU_HDI int __float2int_ru(float x) { return (int)__builtin_ceilf(x); }
__GPUEMU_HDI unsigned int __float2uint_rn(float x) { return (unsigned)__builtin_rintf(x); }
__GPUEMU_HDI unsigned int __float2uint_rz(float x) { return (unsigned)x; }
__GPUEMU_HDI unsigned int __float2uint_rd(float x) { return (unsigned)__builtin_floorf(x); }
__GPUEMU_HDI unsigned int __float2uint_ru(float x) { return (unsigned)__builtin_ceilf(x); }
__GPUEMU_HDI long long __float2ll_rz(float x) { return (long long)x; }
__GPUEMU_HDI unsigned long long __float2ull_rn(float x) { return (unsigned long long)__builtin_rintf(x); }
__GPUEMU_HDI unsigned long long __float2ull_rz(float x) { return (unsigned long long)x; }
__GPUEMU_HDI int __double2int_rn(double x) { return (int)__builtin_rint(x); }
__GPUEMU_HDI int __double2int_rz(double x) { return (int)x; }
__GPUEMU_HDI int __double2int_rd(double x) { return (int)__builtin_floor(x); }
__GPUEMU_HDI int __double2int_ru(double x) { return (int)__builtin_ceil(x); }
__GPUEMU_HDI unsigned int __double2uint_rn(double x) { return (unsigned)__builtin_rint(x); }
__GPUEMU_HDI unsigned int __double2uint_rz(double x) { return (unsigned)x; }
__GPUEMU_HDI long long __double2ll_rn(double x) { return (long long)__builtin_rint(x); }
__GPUEMU_HDI long long __double2ll_rz(double x) { return (long long)x; }
__GPUEMU_HDI unsigned long long __double2ull_rn(double x) { return (unsigned long long)__builtin_rint(x); }
__GPUEMU_HDI unsigned long long __double2ull_rz(double x) { return (unsigned long long)x; }
__GPUEMU_HDI float __double2float_rn(double x) { return (float)x; }
__GPUEMU_HDI float __double2float_rz(double x) { return (float)x; }
__GPUEMU_HDI float __int2float_rn(int x) { return (float)x; }
__GPUEMU_HDI float __int2float_rz(int x) { return (float)x; }
__GPUEMU_HDI float __uint2float_rn(unsigned int x) { return (float)x; }
__GPUEMU_HDI float __ll2float_rn(long long x) { return (float)x; }
__GPUEMU_HDI float __ull2float_rn(unsigned long long x) { return (float)x; }
__GPUEMU_HDI double __int2double_rn(int x) { return (double)x; }
__GPUEMU_HDI double __uint2double_rn(unsigned int x) { return (double)x; }
__GPUEMU_HDI double __ll2double_rn(long long x) { return (double)x; }
__GPUEMU_HDI double __ull2double_rn(unsigned long long x) { return (double)x; }

// Arithmétique flottante à arrondi explicite (rn = mode par défaut)
#define __GPUEMU_RN_ALIAS(rm)                                                                     \
  __GPUEMU_DEV float __fadd_##rm(float a, float b) { return a + b; }                              \
  __GPUEMU_DEV float __fsub_##rm(float a, float b) { return a - b; }                              \
  __GPUEMU_DEV float __fmul_##rm(float a, float b) { return a * b; }                              \
  __GPUEMU_DEV float __fdiv_##rm(float a, float b) { return a / b; }                              \
  __GPUEMU_DEV float __frcp_##rm(float a) { return 1.0f / a; }                                    \
  __GPUEMU_DEV float __fsqrt_##rm(float a) { return __builtin_sqrtf(a); }                         \
  __GPUEMU_DEV float __fmaf_##rm(float a, float b, float c) { return __builtin_fmaf(a, b, c); }   \
  __GPUEMU_DEV double __dadd_##rm(double a, double b) { return a + b; }                           \
  __GPUEMU_DEV double __dsub_##rm(double a, double b) { return a - b; }                           \
  __GPUEMU_DEV double __dmul_##rm(double a, double b) { return a * b; }                           \
  __GPUEMU_DEV double __ddiv_##rm(double a, double b) { return a / b; }                           \
  __GPUEMU_DEV double __drcp_##rm(double a) { return 1.0 / a; }                                   \
  __GPUEMU_DEV double __dsqrt_##rm(double a) { return __builtin_sqrt(a); }                        \
  __GPUEMU_DEV double __fma_##rm(double a, double b, double c) { return __builtin_fma(a, b, c); }
__GPUEMU_RN_ALIAS(rn)
__GPUEMU_RN_ALIAS(rz)
__GPUEMU_RN_ALIAS(ru)
__GPUEMU_RN_ALIAS(rd)
#undef __GPUEMU_RN_ALIAS
__GPUEMU_DEV float __frsqrt_rn(float a) { return 1.0f / __builtin_sqrtf(a); }
__GPUEMU_DEV float __fdividef(float a, float b) { return a / b; }
__GPUEMU_DEV float __saturatef(float x) { return x > 0.0f ? (x < 1.0f ? x : 1.0f) : 0.0f; }
__GPUEMU_DEV float __expf(float x) { return ::expf(x); }
__GPUEMU_DEV float __exp10f(float x) { return ::exp10f(x); }
__GPUEMU_DEV float __logf(float x) { return ::logf(x); }
__GPUEMU_DEV float __log2f(float x) { return ::log2f(x); }
__GPUEMU_DEV float __log10f(float x) { return ::log10f(x); }
__GPUEMU_DEV float __sinf(float x) { return ::sinf(x); }
__GPUEMU_DEV float __cosf(float x) { return ::cosf(x); }
__GPUEMU_DEV float __tanf(float x) { return ::tanf(x); }
__GPUEMU_DEV float __powf(float x, float y) { return ::powf(x, y); }
__GPUEMU_DEV void __sincosf(float x, float* s, float* c) {
  *s = ::sinf(x);
  *c = ::cosf(x);
}

// ===========================================================================
// Synchronisation, barrières, horloges
// ===========================================================================
#if defined(__GPUEMU_DEVPASS)
// __syncthreads() est une fonction intégrée de clang pour la cible NVPTX.
__GPUEMU_DEV int __syncthreads_count(int p) { return __nvvm_bar0_popc(p); }
__GPUEMU_DEV int __syncthreads_and(int p) { return __nvvm_bar0_and(p); }
__GPUEMU_DEV int __syncthreads_or(int p) { return __nvvm_bar0_or(p); }
__GPUEMU_DEV void __threadfence(void) { __nvvm_membar_gl(); }
__GPUEMU_DEV void __threadfence_block(void) { __nvvm_membar_cta(); }
__GPUEMU_DEV void __threadfence_system(void) { __nvvm_membar_sys(); }
__GPUEMU_DEV long long clock64(void) { return (long long)__nvvm_read_ptx_sreg_clock64(); }
__GPUEMU_DEV /* clock_t= */ int clock(void) { return __nvvm_read_ptx_sreg_clock(); }
// wall_clock64 : compteur à fréquence constante (hipDeviceAttributeWallClockRate = 100 MHz)
__GPUEMU_DEV long long wall_clock64(void) { return (long long)(__nvvm_read_ptx_sreg_globaltimer() / 10); }
__GPUEMU_DEV unsigned int __smid(void) { return __nvvm_read_ptx_sreg_smid(); }
__GPUEMU_DEV unsigned int __lane_id(void) { return __nvvm_read_ptx_sreg_laneid(); }
__GPUEMU_DEV unsigned long long __lanemask_lt(void) { return __nvvm_read_ptx_sreg_lanemask_lt(); }
__GPUEMU_DEV unsigned long long __lanemask_gt(void) { return __nvvm_read_ptx_sreg_lanemask_gt(); }
__GPUEMU_DEV unsigned long long __lanemask_eq(void) { return __nvvm_read_ptx_sreg_lanemask_eq(); }
__GPUEMU_DEV void __trap(void) { __builtin_trap(); }
__GPUEMU_DEV void __nanosleep(unsigned int) {}
#else
__device__ void __syncthreads(void);
__GPUEMU_DEV int __syncthreads_count(int p) { return p; }
__GPUEMU_DEV int __syncthreads_and(int p) { return p; }
__GPUEMU_DEV int __syncthreads_or(int p) { return p; }
__GPUEMU_DEV void __threadfence(void) {}
__GPUEMU_DEV void __threadfence_block(void) {}
__GPUEMU_DEV void __threadfence_system(void) {}
__GPUEMU_DEV long long clock64(void) { return 0; }
__GPUEMU_DEV int clock(void) { return 0; }
__GPUEMU_DEV long long wall_clock64(void) { return 0; }
__GPUEMU_DEV unsigned int __smid(void) { return 0; }
__GPUEMU_DEV unsigned int __lane_id(void) { return 0; }
__GPUEMU_DEV unsigned long long __lanemask_lt(void) { return 0; }
__GPUEMU_DEV unsigned long long __lanemask_gt(void) { return 0; }
__GPUEMU_DEV unsigned long long __lanemask_eq(void) { return 0; }
__GPUEMU_DEV void __trap(void) {}
__GPUEMU_DEV void __nanosleep(unsigned int) {}
#endif
__GPUEMU_DEV unsigned int __get_warp_size(void) { return 32; }

// ===========================================================================
// Opérations de warp (warps de 32 lanes, voir l'en-tête)
// ===========================================================================
#if defined(__GPUEMU_DEVPASS)
__GPUEMU_DEV unsigned long long __activemask(void) { return (unsigned long long)__nvvm_activemask(); }
#define __GPUEMU_MASK() ((unsigned)__nvvm_activemask())
#define __GPUEMU_SHFL32(mode, ty, mask, v, l, c) __nvvm_shfl_sync_##mode##_##ty(mask, v, l, c)
#else
__GPUEMU_DEV unsigned long long __activemask(void) { return 0xffffffffull; }
#define __GPUEMU_MASK() 0xffffffffu
#define __GPUEMU_SHFL32(mode, ty, mask, v, l, c) ((void)(mask), (void)(l), (void)(c), (v))
#endif

__GPUEMU_DEV int __gpuemu_shfl_width(int w) { return w <= 0 || w > 32 ? 32 : w; }
// Paramètre « c » de shfl.sync : ((32 - width) << 8) | clamp
#define __GPUEMU_C_IDX(w) (((32 - __gpuemu_shfl_width(w)) << 8) | 0x1f)
#define __GPUEMU_C_UP(w) ((32 - __gpuemu_shfl_width(w)) << 8)
#define __GPUEMU_C_DOWN(w) (((32 - __gpuemu_shfl_width(w)) << 8) | 0x1f)

// Implémentation générique : types de 1, 2, 4 ou 8 octets (8 octets = deux shuffles 32 bits)
template <typename T>
__GPUEMU_DEV T __gpuemu_shfl_impl(unsigned mask, T var, int lane, int c, int mode) {
  static_assert(sizeof(T) <= 8, "type non pris en charge par les shuffles");
  if constexpr (sizeof(T) == 8) {
    unsigned long long v = __builtin_bit_cast(unsigned long long, var);
    int lo = (int)(unsigned)v, hi = (int)(unsigned)(v >> 32);
    switch (mode) {
      case 0: lo = __GPUEMU_SHFL32(idx, i32, mask, lo, lane, c); hi = __GPUEMU_SHFL32(idx, i32, mask, hi, lane, c); break;
      case 1: lo = __GPUEMU_SHFL32(up, i32, mask, lo, lane, c); hi = __GPUEMU_SHFL32(up, i32, mask, hi, lane, c); break;
      case 2: lo = __GPUEMU_SHFL32(down, i32, mask, lo, lane, c); hi = __GPUEMU_SHFL32(down, i32, mask, hi, lane, c); break;
      default: lo = __GPUEMU_SHFL32(bfly, i32, mask, lo, lane, c); hi = __GPUEMU_SHFL32(bfly, i32, mask, hi, lane, c); break;
    }
    return __builtin_bit_cast(T, ((unsigned long long)(unsigned)hi << 32) | (unsigned)lo);
  } else {
    int v;
    if constexpr (sizeof(T) == 4) v = __builtin_bit_cast(int, var);
    else v = (int)var;
    switch (mode) {
      case 0: v = __GPUEMU_SHFL32(idx, i32, mask, v, lane, c); break;
      case 1: v = __GPUEMU_SHFL32(up, i32, mask, v, lane, c); break;
      case 2: v = __GPUEMU_SHFL32(down, i32, mask, v, lane, c); break;
      default: v = __GPUEMU_SHFL32(bfly, i32, mask, v, lane, c); break;
    }
    if constexpr (sizeof(T) == 4) return __builtin_bit_cast(T, v);
    else return (T)v;
  }
}
#define __GPUEMU_SHFL_DEFINE(T)                                                                  \
  __GPUEMU_DEV T __shfl(T var, int src, int width = warpSize) {                                 \
    return __gpuemu_shfl_impl<T>(__GPUEMU_MASK(), var, src, __GPUEMU_C_IDX(width), 0);          \
  }                                                                                             \
  __GPUEMU_DEV T __shfl_up(T var, unsigned int delta, int width = warpSize) {                   \
    return __gpuemu_shfl_impl<T>(__GPUEMU_MASK(), var, (int)delta, __GPUEMU_C_UP(width), 1);    \
  }                                                                                             \
  __GPUEMU_DEV T __shfl_down(T var, unsigned int delta, int width = warpSize) {                 \
    return __gpuemu_shfl_impl<T>(__GPUEMU_MASK(), var, (int)delta, __GPUEMU_C_DOWN(width), 2);  \
  }                                                                                             \
  __GPUEMU_DEV T __shfl_xor(T var, int lane_mask, int width = warpSize) {                       \
    return __gpuemu_shfl_impl<T>(__GPUEMU_MASK(), var, lane_mask, __GPUEMU_C_DOWN(width), 3);   \
  }

__GPUEMU_SHFL_DEFINE(int)
__GPUEMU_SHFL_DEFINE(unsigned int)
__GPUEMU_SHFL_DEFINE(float)
__GPUEMU_SHFL_DEFINE(double)
__GPUEMU_SHFL_DEFINE(long)
__GPUEMU_SHFL_DEFINE(unsigned long)
__GPUEMU_SHFL_DEFINE(long long)
__GPUEMU_SHFL_DEFINE(unsigned long long)
#undef __GPUEMU_SHFL_DEFINE

// Variantes *_sync (masque 32 ou 64 bits accepté)
template <typename MaskT, typename T>
__GPUEMU_DEV T __shfl_sync(MaskT mask, T var, int src, int width = warpSize) {
  return __gpuemu_shfl_impl<T>((unsigned)mask, var, src, __GPUEMU_C_IDX(width), 0);
}
template <typename MaskT, typename T>
__GPUEMU_DEV T __shfl_up_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
  return __gpuemu_shfl_impl<T>((unsigned)mask, var, (int)delta, __GPUEMU_C_UP(width), 1);
}
template <typename MaskT, typename T>
__GPUEMU_DEV T __shfl_down_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
  return __gpuemu_shfl_impl<T>((unsigned)mask, var, (int)delta, __GPUEMU_C_DOWN(width), 2);
}
template <typename MaskT, typename T>
__GPUEMU_DEV T __shfl_xor_sync(MaskT mask, T var, int lane_mask, int width = warpSize) {
  return __gpuemu_shfl_impl<T>((unsigned)mask, var, lane_mask, __GPUEMU_C_DOWN(width), 3);
}

#if defined(__GPUEMU_DEVPASS)
__GPUEMU_DEV unsigned long long __ballot(int p) {
  return (unsigned long long)__nvvm_vote_ballot_sync(__GPUEMU_MASK(), p != 0);
}
__GPUEMU_DEV unsigned long long __ballot64(int p) { return __ballot(p); }
__GPUEMU_DEV int __any(int p) { return __nvvm_vote_any_sync(__GPUEMU_MASK(), p != 0); }
__GPUEMU_DEV int __all(int p) { return __nvvm_vote_all_sync(__GPUEMU_MASK(), p != 0); }
template <typename MaskT>
__GPUEMU_DEV unsigned long long __ballot_sync(MaskT mask, int p) {
  return (unsigned long long)__nvvm_vote_ballot_sync((unsigned)mask, p != 0);
}
template <typename MaskT>
__GPUEMU_DEV int __any_sync(MaskT mask, int p) { return __nvvm_vote_any_sync((unsigned)mask, p != 0); }
template <typename MaskT>
__GPUEMU_DEV int __all_sync(MaskT mask, int p) { return __nvvm_vote_all_sync((unsigned)mask, p != 0); }
template <typename MaskT>
__GPUEMU_DEV int __uni_sync(MaskT mask, int p) { return __nvvm_vote_uni_sync((unsigned)mask, p != 0); }
__GPUEMU_DEV void __syncwarp(void) { __nvvm_bar_warp_sync(__GPUEMU_MASK()); }
template <typename MaskT>
__GPUEMU_DEV void __syncwarp(MaskT mask) { __nvvm_bar_warp_sync((unsigned)mask & __GPUEMU_MASK()); }
template <typename MaskT>
__GPUEMU_DEV unsigned long long __match_any_sync(MaskT mask, unsigned int v) {
  return __nvvm_match_any_sync_i32((unsigned)mask, v);
}
template <typename MaskT>
__GPUEMU_DEV unsigned long long __match_any_sync(MaskT mask, int v) {
  return __nvvm_match_any_sync_i32((unsigned)mask, (unsigned)v);
}
template <typename MaskT>
__GPUEMU_DEV unsigned long long __match_any_sync(MaskT mask, unsigned long long v) {
  return __nvvm_match_any_sync_i64((unsigned)mask, v);
}
template <typename MaskT>
__GPUEMU_DEV unsigned long long __match_all_sync(MaskT mask, unsigned int v, int* pred) {
  return __nvvm_match_all_sync_i32p((unsigned)mask, v, pred);
}
template <typename MaskT>
__GPUEMU_DEV int __reduce_add_sync(MaskT mask, int v) { return __nvvm_redux_sync_add(v, (unsigned)mask); }
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_add_sync(MaskT mask, unsigned int v) {
  return (unsigned)__nvvm_redux_sync_add((int)v, (unsigned)mask);
}
template <typename MaskT>
__GPUEMU_DEV int __reduce_min_sync(MaskT mask, int v) { return __nvvm_redux_sync_min(v, (unsigned)mask); }
template <typename MaskT>
__GPUEMU_DEV int __reduce_max_sync(MaskT mask, int v) { return __nvvm_redux_sync_max(v, (unsigned)mask); }
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_min_sync(MaskT mask, unsigned int v) {
  return __nvvm_redux_sync_umin(v, (unsigned)mask);
}
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_max_sync(MaskT mask, unsigned int v) {
  return __nvvm_redux_sync_umax(v, (unsigned)mask);
}
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_and_sync(MaskT mask, unsigned int v) {
  return __nvvm_redux_sync_and(v, (unsigned)mask);
}
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_or_sync(MaskT mask, unsigned int v) {
  return __nvvm_redux_sync_or(v, (unsigned)mask);
}
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_xor_sync(MaskT mask, unsigned int v) {
  return __nvvm_redux_sync_xor(v, (unsigned)mask);
}
#else
__GPUEMU_DEV unsigned long long __ballot(int p) { return p != 0; }
__GPUEMU_DEV unsigned long long __ballot64(int p) { return p != 0; }
__GPUEMU_DEV int __any(int p) { return p != 0; }
__GPUEMU_DEV int __all(int p) { return p != 0; }
template <typename MaskT>
__GPUEMU_DEV unsigned long long __ballot_sync(MaskT, int p) { return p != 0; }
template <typename MaskT>
__GPUEMU_DEV int __any_sync(MaskT, int p) { return p != 0; }
template <typename MaskT>
__GPUEMU_DEV int __all_sync(MaskT, int p) { return p != 0; }
template <typename MaskT>
__GPUEMU_DEV int __uni_sync(MaskT, int) { return 1; }
__GPUEMU_DEV void __syncwarp(void) {}
template <typename MaskT>
__GPUEMU_DEV void __syncwarp(MaskT) {}
template <typename MaskT, typename T>
__GPUEMU_DEV unsigned long long __match_any_sync(MaskT, T) { return 1; }
template <typename MaskT>
__GPUEMU_DEV unsigned long long __match_all_sync(MaskT, unsigned int, int*) { return 1; }
template <typename MaskT, typename T>
__GPUEMU_DEV T __reduce_add_sync(MaskT, T v) { return v; }
template <typename MaskT, typename T>
__GPUEMU_DEV T __reduce_min_sync(MaskT, T v) { return v; }
template <typename MaskT, typename T>
__GPUEMU_DEV T __reduce_max_sync(MaskT, T v) { return v; }
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_and_sync(MaskT, unsigned int v) { return v; }
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_or_sync(MaskT, unsigned int v) { return v; }
template <typename MaskT>
__GPUEMU_DEV unsigned int __reduce_xor_sync(MaskT, unsigned int v) { return v; }
#endif

// ===========================================================================
// Atomiques (portée device ; les variantes _system / _block sont équivalentes)
// ===========================================================================
#if defined(__GPUEMU_DEVPASS)
#define __GPUEMU_ATOM(op, sfx, p, v) __nvvm_atom_##op##_gen_##sfx(p, v)
// CAS en PTX explicite (forme générique « atom.cas » sans qualificatif mémoire)
__GPUEMU_DEV unsigned int __gpuemu_cas32(unsigned int* p, unsigned int cmp, unsigned int val) {
  unsigned int old;
  asm volatile("atom.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(val) : "memory");
  return old;
}
__GPUEMU_DEV unsigned long long __gpuemu_cas64(unsigned long long* p, unsigned long long cmp,
                                               unsigned long long val) {
  unsigned long long old;
  asm volatile("atom.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "l"(p), "l"(cmp), "l"(val) : "memory");
  return old;
}
#else
#define __GPUEMU_ATOM(op, sfx, p, v) __gpuemu_host_atom_##op(p, v)
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_add(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_xchg(T* p, T v) { return __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_min(T* p, T v) { T o = *p; if (v < o) *p = v; return o; }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_max(T* p, T v) { T o = *p; if (v > o) *p = v; return o; }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_and(T* p, T v) { return __atomic_fetch_and(p, v, __ATOMIC_RELAXED); }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_or(T* p, T v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_xor(T* p, T v) { return __atomic_fetch_xor(p, v, __ATOMIC_RELAXED); }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_inc(T* p, T v) { T o = *p; *p = o >= v ? 0 : o + 1; return o; }
template <class T> __GPUEMU_DEV T __gpuemu_host_atom_dec(T* p, T v) { T o = *p; *p = (o == 0 || o > v) ? v : o - 1; return o; }
__GPUEMU_DEV unsigned int __gpuemu_cas32(unsigned int* p, unsigned int cmp, unsigned int val) {
  __atomic_compare_exchange_n(p, &cmp, val, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  return cmp;
}
__GPUEMU_DEV unsigned long long __gpuemu_cas64(unsigned long long* p, unsigned long long cmp, unsigned long long val) {
  __atomic_compare_exchange_n(p, &cmp, val, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  return cmp;
}
#endif

// atomicCAS
__GPUEMU_DEV int atomicCAS(int* p, int cmp, int val) { return (int)__gpuemu_cas32((unsigned*)p, (unsigned)cmp, (unsigned)val); }
__GPUEMU_DEV unsigned int atomicCAS(unsigned int* p, unsigned int cmp, unsigned int val) { return __gpuemu_cas32(p, cmp, val); }
__GPUEMU_DEV unsigned long long atomicCAS(unsigned long long* p, unsigned long long cmp, unsigned long long val) {
  return __gpuemu_cas64(p, cmp, val);
}
__GPUEMU_DEV long long atomicCAS(long long* p, long long cmp, long long val) {
  return (long long)__gpuemu_cas64((unsigned long long*)p, (unsigned long long)cmp, (unsigned long long)val);
}
__GPUEMU_DEV float atomicCAS(float* p, float cmp, float val) {
  return __uint_as_float(__gpuemu_cas32((unsigned*)p, __float_as_uint(cmp), __float_as_uint(val)));
}
__GPUEMU_DEV double atomicCAS(double* p, double cmp, double val) {
  return __longlong_as_double((long long)__gpuemu_cas64((unsigned long long*)p, (unsigned long long)__double_as_longlong(cmp),
                                                        (unsigned long long)__double_as_longlong(val)));
}

// atomicAdd / atomicSub
__GPUEMU_DEV int atomicAdd(int* p, int v) { return __GPUEMU_ATOM(add, i, p, v); }
__GPUEMU_DEV unsigned int atomicAdd(unsigned int* p, unsigned int v) { return (unsigned)__GPUEMU_ATOM(add, i, (int*)p, (int)v); }
__GPUEMU_DEV unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) {
  return (unsigned long long)__GPUEMU_ATOM(add, ll, (long long*)p, (long long)v);
}
__GPUEMU_DEV long long atomicAdd(long long* p, long long v) { return __GPUEMU_ATOM(add, ll, p, v); }
__GPUEMU_DEV float atomicAdd(float* p, float v) { return __GPUEMU_ATOM(add, f, p, v); }
__GPUEMU_DEV double atomicAdd(double* p, double v) { return __GPUEMU_ATOM(add, d, p, v); }
__GPUEMU_DEV int atomicSub(int* p, int v) { return __GPUEMU_ATOM(add, i, p, -v); }
__GPUEMU_DEV unsigned int atomicSub(unsigned int* p, unsigned int v) { return (unsigned)__GPUEMU_ATOM(add, i, (int*)p, -(int)v); }
__GPUEMU_DEV unsigned long long atomicSub(unsigned long long* p, unsigned long long v) {
  return (unsigned long long)__GPUEMU_ATOM(add, ll, (long long*)p, -(long long)v);
}
__GPUEMU_DEV float atomicSub(float* p, float v) { return __GPUEMU_ATOM(add, f, p, -v); }
__GPUEMU_DEV double atomicSub(double* p, double v) { return __GPUEMU_ATOM(add, d, p, -v); }

// atomicExch
__GPUEMU_DEV int atomicExch(int* p, int v) { return __GPUEMU_ATOM(xchg, i, p, v); }
__GPUEMU_DEV unsigned int atomicExch(unsigned int* p, unsigned int v) { return (unsigned)__GPUEMU_ATOM(xchg, i, (int*)p, (int)v); }
__GPUEMU_DEV unsigned long long atomicExch(unsigned long long* p, unsigned long long v) {
  return (unsigned long long)__GPUEMU_ATOM(xchg, ll, (long long*)p, (long long)v);
}
__GPUEMU_DEV float atomicExch(float* p, float v) { return __int_as_float(__GPUEMU_ATOM(xchg, i, (int*)p, __float_as_int(v))); }
__GPUEMU_DEV double atomicExch(double* p, double v) {
  return __longlong_as_double(__GPUEMU_ATOM(xchg, ll, (long long*)p, __double_as_longlong(v)));
}

// atomicMin / atomicMax
__GPUEMU_DEV int atomicMin(int* p, int v) { return __GPUEMU_ATOM(min, i, p, v); }
__GPUEMU_DEV unsigned int atomicMin(unsigned int* p, unsigned int v) { return __GPUEMU_ATOM(min, ui, p, v); }
__GPUEMU_DEV long long atomicMin(long long* p, long long v) { return __GPUEMU_ATOM(min, ll, p, v); }
__GPUEMU_DEV unsigned long long atomicMin(unsigned long long* p, unsigned long long v) { return __GPUEMU_ATOM(min, ull, p, v); }
__GPUEMU_DEV int atomicMax(int* p, int v) { return __GPUEMU_ATOM(max, i, p, v); }
__GPUEMU_DEV unsigned int atomicMax(unsigned int* p, unsigned int v) { return __GPUEMU_ATOM(max, ui, p, v); }
__GPUEMU_DEV long long atomicMax(long long* p, long long v) { return __GPUEMU_ATOM(max, ll, p, v); }
__GPUEMU_DEV unsigned long long atomicMax(unsigned long long* p, unsigned long long v) { return __GPUEMU_ATOM(max, ull, p, v); }
// Flottants : boucle CAS
__GPUEMU_DEV float atomicMin(float* p, float v) {
  unsigned int old = *(volatile unsigned int*)p, assumed;
  do {
    assumed = old;
    if (__uint_as_float(assumed) <= v) break;
    old = __gpuemu_cas32((unsigned*)p, assumed, __float_as_uint(v));
  } while (old != assumed);
  return __uint_as_float(old);
}
__GPUEMU_DEV float atomicMax(float* p, float v) {
  unsigned int old = *(volatile unsigned int*)p, assumed;
  do {
    assumed = old;
    if (__uint_as_float(assumed) >= v) break;
    old = __gpuemu_cas32((unsigned*)p, assumed, __float_as_uint(v));
  } while (old != assumed);
  return __uint_as_float(old);
}
__GPUEMU_DEV double atomicMin(double* p, double v) {
  unsigned long long old = *(volatile unsigned long long*)p, assumed;
  do {
    assumed = old;
    if (__longlong_as_double((long long)assumed) <= v) break;
    old = __gpuemu_cas64((unsigned long long*)p, assumed, (unsigned long long)__double_as_longlong(v));
  } while (old != assumed);
  return __longlong_as_double((long long)old);
}
__GPUEMU_DEV double atomicMax(double* p, double v) {
  unsigned long long old = *(volatile unsigned long long*)p, assumed;
  do {
    assumed = old;
    if (__longlong_as_double((long long)assumed) >= v) break;
    old = __gpuemu_cas64((unsigned long long*)p, assumed, (unsigned long long)__double_as_longlong(v));
  } while (old != assumed);
  return __longlong_as_double((long long)old);
}

// atomicInc / atomicDec
__GPUEMU_DEV unsigned int atomicInc(unsigned int* p, unsigned int v) { return __GPUEMU_ATOM(inc, ui, p, v); }
__GPUEMU_DEV unsigned int atomicDec(unsigned int* p, unsigned int v) { return __GPUEMU_ATOM(dec, ui, p, v); }

// atomicAnd / atomicOr / atomicXor
__GPUEMU_DEV int atomicAnd(int* p, int v) { return __GPUEMU_ATOM(and, i, p, v); }
__GPUEMU_DEV unsigned int atomicAnd(unsigned int* p, unsigned int v) { return (unsigned)__GPUEMU_ATOM(and, i, (int*)p, (int)v); }
__GPUEMU_DEV unsigned long long atomicAnd(unsigned long long* p, unsigned long long v) {
  return (unsigned long long)__GPUEMU_ATOM(and, ll, (long long*)p, (long long)v);
}
__GPUEMU_DEV int atomicOr(int* p, int v) { return __GPUEMU_ATOM(or, i, p, v); }
__GPUEMU_DEV unsigned int atomicOr(unsigned int* p, unsigned int v) { return (unsigned)__GPUEMU_ATOM(or, i, (int*)p, (int)v); }
__GPUEMU_DEV unsigned long long atomicOr(unsigned long long* p, unsigned long long v) {
  return (unsigned long long)__GPUEMU_ATOM(or, ll, (long long*)p, (long long)v);
}
__GPUEMU_DEV int atomicXor(int* p, int v) { return __GPUEMU_ATOM(xor, i, p, v); }
__GPUEMU_DEV unsigned int atomicXor(unsigned int* p, unsigned int v) { return (unsigned)__GPUEMU_ATOM(xor, i, (int*)p, (int)v); }
__GPUEMU_DEV unsigned long long atomicXor(unsigned long long* p, unsigned long long v) {
  return (unsigned long long)__GPUEMU_ATOM(xor, ll, (long long*)p, (long long)v);
}
#undef __GPUEMU_ATOM

// Variantes de portée et formes HIP supplémentaires
#define __GPUEMU_ATOMIC_ALIAS(name, suffix)                                         \
  template <typename T, typename U>                                                 \
  __GPUEMU_DEV T name##suffix(T* p, U v) { return name(p, (T)v); }
__GPUEMU_ATOMIC_ALIAS(atomicAdd, _system)
__GPUEMU_ATOMIC_ALIAS(atomicAdd, _block)
__GPUEMU_ATOMIC_ALIAS(atomicSub, _system)
__GPUEMU_ATOMIC_ALIAS(atomicSub, _block)
__GPUEMU_ATOMIC_ALIAS(atomicExch, _system)
__GPUEMU_ATOMIC_ALIAS(atomicExch, _block)
__GPUEMU_ATOMIC_ALIAS(atomicMin, _system)
__GPUEMU_ATOMIC_ALIAS(atomicMin, _block)
__GPUEMU_ATOMIC_ALIAS(atomicMax, _system)
__GPUEMU_ATOMIC_ALIAS(atomicMax, _block)
__GPUEMU_ATOMIC_ALIAS(atomicAnd, _system)
__GPUEMU_ATOMIC_ALIAS(atomicAnd, _block)
__GPUEMU_ATOMIC_ALIAS(atomicOr, _system)
__GPUEMU_ATOMIC_ALIAS(atomicOr, _block)
__GPUEMU_ATOMIC_ALIAS(atomicXor, _system)
__GPUEMU_ATOMIC_ALIAS(atomicXor, _block)
#undef __GPUEMU_ATOMIC_ALIAS
template <typename T>
__GPUEMU_DEV T atomicCAS_system(T* p, T c, T v) { return atomicCAS(p, c, v); }
template <typename T>
__GPUEMU_DEV T atomicCAS_block(T* p, T c, T v) { return atomicCAS(p, c, v); }
template <typename T>
__GPUEMU_DEV T unsafeAtomicAdd(T* p, T v) { return atomicAdd(p, v); }
template <typename T>
__GPUEMU_DEV T safeAtomicAdd(T* p, T v) { return atomicAdd(p, v); }
template <typename T>
__GPUEMU_DEV void atomicAddNoRet(T* p, T v) { (void)atomicAdd(p, v); }

// ===========================================================================
// Accès mémoire spécialisés
// ===========================================================================
template <typename T>
__GPUEMU_DEV T __ldg(const T* p) { return *p; }
template <typename T>
__GPUEMU_DEV T __ldcg(const T* p) { return *p; }
template <typename T>
__GPUEMU_DEV T __ldca(const T* p) { return *p; }
template <typename T>
__GPUEMU_DEV T __ldcs(const T* p) { return *p; }
template <typename T>
__GPUEMU_DEV T __builtin_nontemporal_load_gpuemu(const T* p) { return *p; }

// ===========================================================================
// printf, malloc, free, assert côté device
// (clang convertit printf en vprintf ; le moteur exécute ces appels nativement)
// ===========================================================================
// Déclarées dans les deux passes : la passe hôte analyse aussi les corps des noyaux.
extern "C" {
__device__ int vprintf(const char*, const char*);
__device__ int printf(const char*, ...);
__device__ void* malloc(size_t) __attribute__((nothrow)) __attribute__((malloc));
__device__ void free(void*) __attribute__((nothrow));
__device__ void __assertfail(const char* __message, const char* __file, unsigned __line, const char* __function,
                             size_t __charSize);
__device__ static inline void __assert_fail(const char* __message, const char* __file, unsigned __line,
                                            const char* __function) {
  __assertfail(__message, __file, __line, __function, sizeof(char));
}
}


// La passe device (« -x cuda ») analyse aussi les lancements <<< >>> du code hôte :
// clang exige alors la déclaration CUDA de la fonction de configuration (jamais appelée).
#if defined(__GPUEMU_DEVPASS)
extern "C" hipError_t __cudaPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem = 0,
                                                  hipStream_t stream = 0);
#endif

#undef __GPUEMU_DEV
#undef __GPUEMU_HDI

#endif  // GPUEMU_HIP_DEVICE_H
