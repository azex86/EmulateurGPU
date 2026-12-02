/* gpuemu — bfloat16 (cuda_bf16.h) pour clang : __nv_bfloat16 / __nv_bfloat162. */
#ifndef __GPUEMU_CUDA_BF16_H__
#define __GPUEMU_CUDA_BF16_H__

#include "cuda_fp16.h"

#define __GE_HD static __inline__ __host__ __device__ __attribute__((always_inline))

typedef struct __nv_bfloat16_raw { unsigned short x; } __nv_bfloat16_raw;
typedef struct __nv_bfloat162_raw { unsigned short x, y; } __nv_bfloat162_raw;

__GE_HD unsigned short __gpuemu_f2bf(float f) {
  unsigned int u;
  __builtin_memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);  // NaN
  u += 0x7fffu + ((u >> 16) & 1u);  // arrondi au plus proche, pair
  return (unsigned short)(u >> 16);
}
__GE_HD float __gpuemu_bf2f(unsigned short b) {
  unsigned int u = (unsigned int)b << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}

#if defined(__cplusplus)
struct __attribute__((aligned(2))) __nv_bfloat16 {
  unsigned short __x;
  __nv_bfloat16() = default;
  __host__ __device__ constexpr __nv_bfloat16(const __nv_bfloat16_raw& r) : __x(r.x) {}
  __host__ __device__ __nv_bfloat16& operator=(const __nv_bfloat16_raw& r) { __x = r.x; return *this; }
  __host__ __device__ operator __nv_bfloat16_raw() const { __nv_bfloat16_raw r; r.x = __x; return r; }
#if !defined(__CUDA_NO_BFLOAT16_CONVERSIONS__)
  __host__ __device__ __nv_bfloat16(float f) : __x(__gpuemu_f2bf(f)) {}
  __host__ __device__ __nv_bfloat16(double f) : __x(__gpuemu_f2bf((float)f)) {}
  __host__ __device__ __nv_bfloat16(int i) : __x(__gpuemu_f2bf((float)i)) {}
  __host__ __device__ operator float() const { return __gpuemu_bf2f(__x); }
  __host__ __device__ __nv_bfloat16& operator=(float f) { __x = __gpuemu_f2bf(f); return *this; }
#endif
};
struct __attribute__((aligned(4))) __nv_bfloat162 {
  __nv_bfloat16 x, y;
  __nv_bfloat162() = default;
  __host__ __device__ constexpr __nv_bfloat162(const __nv_bfloat16& a, const __nv_bfloat16& b) : x(a), y(b) {}
};
typedef __nv_bfloat16 nv_bfloat16;
typedef __nv_bfloat162 nv_bfloat162;

__GE_HD __nv_bfloat16 __gpuemu_mkbf(unsigned short u) { __nv_bfloat16_raw r; r.x = u; return __nv_bfloat16(r); }
__GE_HD __nv_bfloat16 __float2bfloat16(float f) { return __gpuemu_mkbf(__gpuemu_f2bf(f)); }
__GE_HD __nv_bfloat16 __float2bfloat16_rn(float f) { return __float2bfloat16(f); }
__GE_HD __nv_bfloat16 __float2bfloat16_rz(float f) { unsigned int u; __builtin_memcpy(&u, &f, 4); return __gpuemu_mkbf((unsigned short)(u >> 16)); }
__GE_HD __nv_bfloat16 __double2bfloat16(double d) { return __float2bfloat16((float)d); }
__GE_HD float __bfloat162float(__nv_bfloat16 b) { return __gpuemu_bf2f(b.__x); }
__GE_HD __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return __nv_bfloat162(__float2bfloat16(a), __float2bfloat16(b)); }
__GE_HD __nv_bfloat162 __float22bfloat162_rn(float2 f) { return __floats2bfloat162_rn(f.x, f.y); }
__GE_HD float2 __bfloat1622float2(__nv_bfloat162 h) { float2 r; r.x = __bfloat162float(h.x); r.y = __bfloat162float(h.y); return r; }
__GE_HD float __low2float(__nv_bfloat162 h) { return __bfloat162float(h.x); }
__GE_HD float __high2float(__nv_bfloat162 h) { return __bfloat162float(h.y); }
__GE_HD unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { return b.__x; }
__GE_HD short __bfloat16_as_short(__nv_bfloat16 b) { return (short)b.__x; }
__GE_HD __nv_bfloat16 __ushort_as_bfloat16(unsigned short u) { return __gpuemu_mkbf(u); }
__GE_HD __nv_bfloat16 __short_as_bfloat16(short s) { return __gpuemu_mkbf((unsigned short)s); }
__GE_HD __nv_bfloat16 __int2bfloat16_rn(int i) { return __float2bfloat16((float)i); }
__GE_HD int __bfloat162int_rz(__nv_bfloat16 b) { return (int)__bfloat162float(b); }
__GE_HD __half __bfloat162half(__nv_bfloat16 b) { return __float2half(__bfloat162float(b)); }

#define __GE_B2(name, expr) __GE_HD __nv_bfloat16 name(__nv_bfloat16 a, __nv_bfloat16 b) { float x = __bfloat162float(a), y = __bfloat162float(b); return __float2bfloat16(expr); }
#define __GE_BC(name, expr) __GE_HD bool name(__nv_bfloat16 a, __nv_bfloat16 b) { float x = __bfloat162float(a), y = __bfloat162float(b); return expr; }
__GE_B2(__hadd, x + y) __GE_B2(__hsub, x - y) __GE_B2(__hadd_rn, x + y) __GE_B2(__hsub_rn, x - y) __GE_B2(__hmul_rn, x * y) __GE_B2(__hmul, x * y) __GE_B2(__hdiv, x / y)
__GE_B2(__hmax, __builtin_fmaxf(x, y)) __GE_B2(__hmin, __builtin_fminf(x, y))
__GE_BC(__heq, x == y) __GE_BC(__hne, x != y) __GE_BC(__hlt, x < y) __GE_BC(__hle, x <= y) __GE_BC(__hgt, x > y) __GE_BC(__hge, x >= y)
__GE_HD __nv_bfloat16 __hneg(__nv_bfloat16 a) { return __gpuemu_mkbf((unsigned short)(a.__x ^ 0x8000u)); }
__GE_HD __nv_bfloat16 __habs(__nv_bfloat16 a) { return __gpuemu_mkbf((unsigned short)(a.__x & 0x7fffu)); }
__GE_HD __nv_bfloat16 __hfma(__nv_bfloat16 a, __nv_bfloat16 b, __nv_bfloat16 c) {
  return __float2bfloat16(__builtin_fmaf(__bfloat162float(a), __bfloat162float(b), __bfloat162float(c)));
}
__GE_HD bool __hisnan(__nv_bfloat16 a) { return (a.__x & 0x7fffu) > 0x7f80u; }
__GE_HD __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) { return __nv_bfloat162(__hadd(a.x, b.x), __hadd(a.y, b.y)); }
__GE_HD __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) { return __nv_bfloat162(__hmul(a.x, b.x), __hmul(a.y, b.y)); }
#undef __GE_B2
#undef __GE_BC

// Fonctions mathématiques bfloat16 (évaluées en float), attendues notamment par libcu++
#define __GE_BM(name, expr) __GE_HD __nv_bfloat16 name(__nv_bfloat16 a) { float x = __bfloat162float(a); return __float2bfloat16(expr); }
__GE_BM(htrunc, __builtin_truncf(x)) __GE_BM(hceil, __builtin_ceilf(x)) __GE_BM(hfloor, __builtin_floorf(x))
__GE_BM(hrint, __builtin_rintf(x)) __GE_BM(hsqrt, __builtin_sqrtf(x)) __GE_BM(hrsqrt, 1.f / __builtin_sqrtf(x))
__GE_BM(hrcp, 1.f / x) __GE_BM(hexp, __builtin_expf(x)) __GE_BM(hexp2, __builtin_exp2f(x))
__GE_BM(hexp10, __builtin_powf(10.f, x)) __GE_BM(hlog, __builtin_logf(x)) __GE_BM(hlog2, __builtin_log2f(x))
__GE_BM(hlog10, __builtin_log10f(x)) __GE_BM(hsin, __builtin_sinf(x)) __GE_BM(hcos, __builtin_cosf(x))
__GE_BM(htanh, __builtin_tanhf(x))
#undef __GE_BM
__GE_HD bool __hisinf(__nv_bfloat16 a) { return (a.__x & 0x7fffu) == 0x7f80u; }

#if defined(__CUDA__) && defined(__clang__)
static __device__ __inline__ __nv_bfloat16 atomicAdd(__nv_bfloat16* p, __nv_bfloat16 v) {
  unsigned int* base = (unsigned int*)((size_t)p & ~(size_t)3);
  unsigned int shift = ((size_t)p & 2) ? 16 : 0;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    unsigned short cur = (unsigned short)((assumed >> shift) & 0xffffu);
    unsigned short nv = __gpuemu_f2bf(__gpuemu_bf2f(cur) + __bfloat162float(v));
    old = atomicCAS(base, assumed, (assumed & ~(0xffffu << shift)) | ((unsigned int)nv << shift));
  } while (old != assumed);
  return __ushort_as_bfloat16((unsigned short)((old >> shift) & 0xffffu));
}
static __device__ __inline__ __nv_bfloat16 __ldg(const __nv_bfloat16* p) { return *p; }
#endif

#if !defined(__CUDA_NO_BFLOAT16_OPERATORS__)
__GE_HD __nv_bfloat16 operator+(const __nv_bfloat16& a, const __nv_bfloat16& b) { return __hadd(a, b); }
__GE_HD __nv_bfloat16 operator-(const __nv_bfloat16& a, const __nv_bfloat16& b) { return __hsub(a, b); }
__GE_HD __nv_bfloat16 operator*(const __nv_bfloat16& a, const __nv_bfloat16& b) { return __hmul(a, b); }
__GE_HD __nv_bfloat16 operator/(const __nv_bfloat16& a, const __nv_bfloat16& b) { return __hdiv(a, b); }
__GE_HD __nv_bfloat16 operator-(const __nv_bfloat16& a) { return __hneg(a); }
__GE_HD bool operator==(const __nv_bfloat16& a, const __nv_bfloat16& b) { return __heq(a, b); }
__GE_HD bool operator<(const __nv_bfloat16& a, const __nv_bfloat16& b) { return __hlt(a, b); }
__GE_HD bool operator>(const __nv_bfloat16& a, const __nv_bfloat16& b) { return __hgt(a, b); }
#endif

#define CUDART_INF_BF16 __ushort_as_bfloat16((unsigned short)0x7F80U)
#define CUDART_NAN_BF16 __ushort_as_bfloat16((unsigned short)0x7FFFU)
#endif /* __cplusplus */
#undef __GE_HD
#endif
