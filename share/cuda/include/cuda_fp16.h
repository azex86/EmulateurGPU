/* gpuemu — demi-précision IEEE (cuda_fp16.h) pour clang.
 * __half / __half2 avec conversions, arithmétique (calculée en float) et
 * intrinsèques usuels. Les conversions utilisent _Float16 (arrondi au plus proche). */
#ifndef __GPUEMU_CUDA_FP16_H__
#define __GPUEMU_CUDA_FP16_H__

#include "host_defines.h"
#include "vector_types.h"

#define __GE_HD static __inline__ __host__ __device__ __attribute__((always_inline))

typedef struct __half_raw { unsigned short x; } __half_raw;
typedef struct __half2_raw { unsigned short x, y; } __half2_raw;

__GE_HD unsigned short __gpuemu_f2h(float f) {
  _Float16 h = (_Float16)f;
  unsigned short u;
  __builtin_memcpy(&u, &h, 2);
  return u;
}
__GE_HD float __gpuemu_h2f(unsigned short u) {
  _Float16 h;
  __builtin_memcpy(&h, &u, 2);
  return (float)h;
}

#if defined(__cplusplus)
struct __attribute__((aligned(2))) __half {
  unsigned short __x;
  __half() = default;
  __host__ __device__ constexpr __half(const __half_raw& r) : __x(r.x) {}
  __host__ __device__ __half& operator=(const __half_raw& r) { __x = r.x; return *this; }
  __host__ __device__ operator __half_raw() const { __half_raw r; r.x = __x; return r; }
#if !defined(__CUDA_NO_HALF_CONVERSIONS__)
  __host__ __device__ __half(float f) : __x(__gpuemu_f2h(f)) {}
  __host__ __device__ __half(double f) : __x(__gpuemu_f2h((float)f)) {}
  __host__ __device__ __half(int i) : __x(__gpuemu_f2h((float)i)) {}
  __host__ __device__ __half(unsigned int i) : __x(__gpuemu_f2h((float)i)) {}
  __host__ __device__ __half(long long i) : __x(__gpuemu_f2h((float)i)) {}
  __host__ __device__ __half(unsigned long long i) : __x(__gpuemu_f2h((float)i)) {}
  __host__ __device__ __half(short i) : __x(__gpuemu_f2h((float)i)) {}
  __host__ __device__ __half(unsigned short i) : __x(__gpuemu_f2h((float)i)) {}
  __host__ __device__ operator float() const { return __gpuemu_h2f(__x); }
  __host__ __device__ __half& operator=(float f) { __x = __gpuemu_f2h(f); return *this; }
  __host__ __device__ __half& operator=(double f) { __x = __gpuemu_f2h((float)f); return *this; }
#endif
};

struct __attribute__((aligned(4))) __half2 {
  __half x, y;
  __half2() = default;
  __host__ __device__ constexpr __half2(const __half& a, const __half& b) : x(a), y(b) {}
  __host__ __device__ __half2(const __half2_raw& r) { x.__x = r.x; y.__x = r.y; }
  __host__ __device__ __half2& operator=(const __half2_raw& r) { x.__x = r.x; y.__x = r.y; return *this; }
  __host__ __device__ operator __half2_raw() const { __half2_raw r; r.x = x.__x; r.y = y.__x; return r; }
};

typedef __half half;
typedef __half2 half2;
typedef __half __nv_half;
typedef __half2 __nv_half2;
typedef __half_raw __nv_half_raw;
typedef __half2_raw __nv_half2_raw;

__GE_HD __half __gpuemu_mkh(unsigned short u) { __half_raw r; r.x = u; return __half(r); }

// --- Conversions ---------------------------------------------------------
__GE_HD __half __float2half(float f) { return __gpuemu_mkh(__gpuemu_f2h(f)); }
__GE_HD __half __float2half_rn(float f) { return __float2half(f); }
__GE_HD __half __float2half_rz(float f) { return __float2half(f); }
__GE_HD __half __float2half_rd(float f) { return __float2half(f); }
__GE_HD __half __float2half_ru(float f) { return __float2half(f); }
__GE_HD __half __double2half(double d) { return __float2half((float)d); }
__GE_HD float __half2float(__half h) { return __gpuemu_h2f(h.__x); }
__GE_HD __half2 __float2half2_rn(float f) { return __half2(__float2half(f), __float2half(f)); }
__GE_HD __half2 __floats2half2_rn(float a, float b) { return __half2(__float2half(a), __float2half(b)); }
__GE_HD __half2 __float22half2_rn(float2 f) { return __half2(__float2half(f.x), __float2half(f.y)); }
__GE_HD float2 __half22float2(__half2 h) { float2 r; r.x = __half2float(h.x); r.y = __half2float(h.y); return r; }
__GE_HD float __low2float(__half2 h) { return __half2float(h.x); }
__GE_HD float __high2float(__half2 h) { return __half2float(h.y); }
__GE_HD __half __low2half(__half2 h) { return h.x; }
__GE_HD __half __high2half(__half2 h) { return h.y; }
__GE_HD __half2 __halves2half2(__half a, __half b) { return __half2(a, b); }
__GE_HD __half2 __half2half2(__half a) { return __half2(a, a); }
__GE_HD __half2 __lowhigh2highlow(__half2 h) { return __half2(h.y, h.x); }
__GE_HD __half2 __low2half2(__half2 h) { return __half2(h.x, h.x); }
__GE_HD __half2 __high2half2(__half2 h) { return __half2(h.y, h.y); }
__GE_HD short __half_as_short(__half h) { return (short)h.__x; }
__GE_HD unsigned short __half_as_ushort(__half h) { return h.__x; }
__GE_HD __half __short_as_half(short s) { return __gpuemu_mkh((unsigned short)s); }
__GE_HD __half __ushort_as_half(unsigned short s) { return __gpuemu_mkh(s); }
__GE_HD __half __int2half_rn(int i) { return __float2half((float)i); }
__GE_HD __half __uint2half_rn(unsigned i) { return __float2half((float)i); }
__GE_HD __half __short2half_rn(short i) { return __float2half((float)i); }
__GE_HD __half __ushort2half_rn(unsigned short i) { return __float2half((float)i); }
__GE_HD __half __ll2half_rn(long long i) { return __float2half((float)i); }
__GE_HD __half __ull2half_rn(unsigned long long i) { return __float2half((float)i); }
__GE_HD int __half2int_rz(__half h) { return (int)__half2float(h); }
__GE_HD int __half2int_rn(__half h) { return (int)__builtin_rintf(__half2float(h)); }
__GE_HD unsigned __half2uint_rz(__half h) { return (unsigned)__half2float(h); }
__GE_HD short __half2short_rz(__half h) { return (short)__half2float(h); }
__GE_HD unsigned short __half2ushort_rz(__half h) { return (unsigned short)__half2float(h); }
__GE_HD long long __half2ll_rz(__half h) { return (long long)__half2float(h); }
__GE_HD unsigned long long __half2ull_rz(__half h) { return (unsigned long long)__half2float(h); }

// --- Arithmétique ---------------------------------------------------------
#define __GE_H1(name, expr) __GE_HD __half name(__half a) { float x = __half2float(a); (void)x; return __float2half(expr); }
#define __GE_H2(name, expr) __GE_HD __half name(__half a, __half b) { float x = __half2float(a), y = __half2float(b); return __float2half(expr); }
#define __GE_HC(name, expr) __GE_HD bool name(__half a, __half b) { float x = __half2float(a), y = __half2float(b); return expr; }
__GE_H2(__hadd, x + y) __GE_H2(__hsub, x - y) __GE_H2(__hmul, x * y) __GE_H2(__hdiv, x / y)
__GE_H2(__hadd_rn, x + y) __GE_H2(__hsub_rn, x - y) __GE_H2(__hmul_rn, x * y)
__GE_H2(__hadd_sat, __builtin_fminf(__builtin_fmaxf(x + y, 0.f), 1.f)) __GE_H2(__hmul_sat, __builtin_fminf(__builtin_fmaxf(x * y, 0.f), 1.f))
__GE_H2(__hmax, __builtin_fmaxf(x, y)) __GE_H2(__hmin, __builtin_fminf(x, y))
__GE_H2(__hmax_nan, (x != x || y != y) ? __builtin_nanf("") : __builtin_fmaxf(x, y))
__GE_H2(__hmin_nan, (x != x || y != y) ? __builtin_nanf("") : __builtin_fminf(x, y))
__GE_H1(__hneg, -x) __GE_H1(__habs, __builtin_fabsf(x))
__GE_H1(hsqrt, __builtin_sqrtf(x)) __GE_H1(hrsqrt, 1.f / __builtin_sqrtf(x)) __GE_H1(hrcp, 1.f / x)
__GE_H1(htrunc, __builtin_truncf(x)) __GE_H1(hfloor, __builtin_floorf(x)) __GE_H1(hceil, __builtin_ceilf(x))
__GE_H1(hrint, __builtin_rintf(x))
__GE_HD __half __hfma(__half a, __half b, __half c) { return __float2half(__builtin_fmaf(__half2float(a), __half2float(b), __half2float(c))); }
__GE_HD __half __hfma_relu(__half a, __half b, __half c) {
  float r = __builtin_fmaf(__half2float(a), __half2float(b), __half2float(c));
  return __float2half(r > 0.f ? r : 0.f);
}
__GE_HC(__heq, x == y) __GE_HC(__hne, x != y) __GE_HC(__hlt, x < y) __GE_HC(__hle, x <= y) __GE_HC(__hgt, x > y)
__GE_HC(__hge, x >= y) __GE_HC(__hequ, !(x != y)) __GE_HC(__hneu, !(x == y)) __GE_HC(__hltu, !(x >= y))
__GE_HC(__hleu, !(x > y)) __GE_HC(__hgtu, !(x <= y)) __GE_HC(__hgeu, !(x < y))
__GE_HD bool __hisnan(__half a) { float x = __half2float(a); return x != x; }
__GE_HD int __hisinf(__half a) { float x = __half2float(a); return x == __builtin_inff() ? 1 : x == -__builtin_inff() ? -1 : 0; }

#define __GE_V2(name, op) __GE_HD __half2 name(__half2 a, __half2 b) { return __half2(op(a.x, b.x), op(a.y, b.y)); }
__GE_V2(__hadd2, __hadd) __GE_V2(__hsub2, __hsub) __GE_V2(__hmul2, __hmul) __GE_V2(__h2div, __hdiv)
__GE_V2(__hmax2, __hmax) __GE_V2(__hmin2, __hmin)
__GE_HD __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return __half2(__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)); }
__GE_HD __half2 __hneg2(__half2 a) { return __half2(__hneg(a.x), __hneg(a.y)); }
__GE_HD __half2 __habs2(__half2 a) { return __half2(__habs(a.x), __habs(a.y)); }
__GE_HD __half2 h2sqrt(__half2 a) { return __half2(hsqrt(a.x), hsqrt(a.y)); }
__GE_HD bool __hbeq2(__half2 a, __half2 b) { return __heq(a.x, b.x) && __heq(a.y, b.y); }

#undef __GE_H1
#undef __GE_H2
#undef __GE_HC
#undef __GE_V2

// Fonctions mathématiques (évaluées en float)
#define __GE_HM(name, expr) __GE_HD __half name(__half a) { float x = __half2float(a); return __float2half(expr); }
__GE_HM(hexp, __builtin_expf(x)) __GE_HM(hexp2, __builtin_exp2f(x)) __GE_HM(hexp10, __builtin_powf(10.f, x))
__GE_HM(hlog, __builtin_logf(x)) __GE_HM(hlog2, __builtin_log2f(x)) __GE_HM(hlog10, __builtin_log10f(x))
__GE_HM(hsin, __builtin_sinf(x)) __GE_HM(hcos, __builtin_cosf(x)) __GE_HM(htanh, __builtin_tanhf(x))
#undef __GE_HM
#if defined(__CUDA__) && defined(__clang__)
// Atomiques
static __device__ __inline__ __half atomicAdd(__half* p, __half v) {
  unsigned int* base = (unsigned int*)((size_t)p & ~(size_t)3);
  unsigned int shift = ((size_t)p & 2) ? 16 : 0;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    unsigned short cur = (unsigned short)((assumed >> shift) & 0xffffu);
    unsigned short nv = __gpuemu_f2h(__gpuemu_h2f(cur) + __half2float(v));
    old = atomicCAS(base, assumed, (assumed & ~(0xffffu << shift)) | ((unsigned int)nv << shift));
  } while (old != assumed);
  return __ushort_as_half((unsigned short)((old >> shift) & 0xffffu));
}
static __device__ __inline__ __half2 atomicAdd(__half2* p, __half2 v) {
  unsigned int* q = (unsigned int*)p;
  unsigned int old = *q, assumed;
  do {
    assumed = old;
    __half2_raw r; r.x = (unsigned short)assumed; r.y = (unsigned short)(assumed >> 16);
    __half2 cur(r);
    __half2 s = __hadd2(cur, v);
    old = atomicCAS(q, assumed, (unsigned int)s.x.__x | ((unsigned int)s.y.__x << 16));
  } while (old != assumed);
  __half2_raw r; r.x = (unsigned short)old; r.y = (unsigned short)(old >> 16);
  return __half2(r);
}
// Échanges de warp
#define __GE_SHFL(fn, T2)                                                                    \
  static __device__ __inline__ __half fn(unsigned mask, __half v, T2 a, int w = 32) {        \
    return __ushort_as_half((unsigned short)fn(mask, (int)v.__x, a, w));                    \
  }                                                                                          \
  static __device__ __inline__ __half2 fn(unsigned mask, __half2 v, T2 a, int w = 32) {      \
    unsigned int x = (unsigned int)v.x.__x | ((unsigned int)v.y.__x << 16);                \
    unsigned int r = (unsigned int)fn(mask, (int)x, a, w);                                  \
    __half2_raw raw; raw.x = (unsigned short)r; raw.y = (unsigned short)(r >> 16);           \
    return __half2(raw);                                                                     \
  }
__GE_SHFL(__shfl_sync, int)
__GE_SHFL(__shfl_xor_sync, int)
__GE_SHFL(__shfl_up_sync, unsigned int)
__GE_SHFL(__shfl_down_sync, unsigned int)
#undef __GE_SHFL
static __device__ __inline__ __half __ldg(const __half* p) { return *p; }
static __device__ __inline__ __half2 __ldg(const __half2* p) { return *p; }
#endif

#if !defined(__CUDA_NO_HALF_OPERATORS__)
__GE_HD __half operator+(const __half& a, const __half& b) { return __hadd(a, b); }
__GE_HD __half operator-(const __half& a, const __half& b) { return __hsub(a, b); }
__GE_HD __half operator*(const __half& a, const __half& b) { return __hmul(a, b); }
__GE_HD __half operator/(const __half& a, const __half& b) { return __hdiv(a, b); }
__GE_HD __half operator-(const __half& a) { return __hneg(a); }
__GE_HD __half& operator+=(__half& a, const __half& b) { a = __hadd(a, b); return a; }
__GE_HD __half& operator-=(__half& a, const __half& b) { a = __hsub(a, b); return a; }
__GE_HD __half& operator*=(__half& a, const __half& b) { a = __hmul(a, b); return a; }
__GE_HD __half& operator/=(__half& a, const __half& b) { a = __hdiv(a, b); return a; }
__GE_HD bool operator==(const __half& a, const __half& b) { return __heq(a, b); }
__GE_HD bool operator!=(const __half& a, const __half& b) { return __hneu(a, b); }
__GE_HD bool operator<(const __half& a, const __half& b) { return __hlt(a, b); }
__GE_HD bool operator<=(const __half& a, const __half& b) { return __hle(a, b); }
__GE_HD bool operator>(const __half& a, const __half& b) { return __hgt(a, b); }
__GE_HD bool operator>=(const __half& a, const __half& b) { return __hge(a, b); }
#endif
#if !defined(__CUDA_NO_HALF2_OPERATORS__)
__GE_HD __half2 operator+(const __half2& a, const __half2& b) { return __hadd2(a, b); }
__GE_HD __half2 operator-(const __half2& a, const __half2& b) { return __hsub2(a, b); }
__GE_HD __half2 operator*(const __half2& a, const __half2& b) { return __hmul2(a, b); }
__GE_HD __half2 operator/(const __half2& a, const __half2& b) { return __h2div(a, b); }
#endif

#define CUDART_INF_FP16 __ushort_as_half((unsigned short)0x7C00U)
#define CUDART_NAN_FP16 __ushort_as_half((unsigned short)0x7FFFU)
#define CUDART_MIN_DENORM_FP16 __ushort_as_half((unsigned short)0x0001U)
#define CUDART_MAX_NORMAL_FP16 __ushort_as_half((unsigned short)0x7BFFU)
#define CUDART_NEG_ZERO_FP16 __ushort_as_half((unsigned short)0x8000U)
#define CUDART_ZERO_FP16 __ushort_as_half((unsigned short)0x0000U)
#define CUDART_ONE_FP16 __ushort_as_half((unsigned short)0x3C00U)

#endif /* __cplusplus */
#undef __GE_HD
#endif
