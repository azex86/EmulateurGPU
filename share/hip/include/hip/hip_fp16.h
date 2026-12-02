// gpuemu — demi-précision HIP minimale (<hip/hip_fp16.h>)
//
// __half (stockage IEEE binary16 via _Float16) et __half2, conversions et
// opérations de base. Les calculs passent par float (conversion cvt.f32.f16 dans
// le PTX), ce qui donne les mêmes résultats arrondis que le matériel.
#ifndef HIP_INCLUDE_HIP_HIP_FP16_H
#define HIP_INCLUDE_HIP_HIP_FP16_H

#include <hip/hip_common.h>

#if defined(__cplusplus)

#define __GPUEMU_H __host__ __device__ inline

struct __half_raw {
  unsigned short x;
};

struct __half {
  _Float16 data;
  __half() = default;
  __GPUEMU_H __half(float f) : data((_Float16)f) {}
  __GPUEMU_H __half(double f) : data((_Float16)f) {}
  __GPUEMU_H __half(int v) : data((_Float16)(float)v) {}
  __GPUEMU_H __half(__half_raw r) : data(__builtin_bit_cast(_Float16, r.x)) {}
  __GPUEMU_H operator float() const { return (float)data; }
  __GPUEMU_H operator __half_raw() const { return __half_raw{__builtin_bit_cast(unsigned short, data)}; }
  __GPUEMU_H __half& operator+=(__half o) { data = (_Float16)((float)data + (float)o.data); return *this; }
  __GPUEMU_H __half& operator-=(__half o) { data = (_Float16)((float)data - (float)o.data); return *this; }
  __GPUEMU_H __half& operator*=(__half o) { data = (_Float16)((float)data * (float)o.data); return *this; }
  __GPUEMU_H __half& operator/=(__half o) { data = (_Float16)((float)data / (float)o.data); return *this; }
};

struct __half2 {
  __half x, y;
  __half2() = default;
  __GPUEMU_H __half2(__half a, __half b) : x(a), y(b) {}
};

typedef __half half;
typedef __half2 half2;

__GPUEMU_H __half __float2half(float f) { return __half(f); }
__GPUEMU_H __half __float2half_rn(float f) { return __half(f); }
__GPUEMU_H __half __double2half(double d) { return __half(d); }
__GPUEMU_H float __half2float(__half h) { return (float)h; }
__GPUEMU_H __half __int2half_rn(int v) { return __half((float)v); }
__GPUEMU_H int __half2int_rn(__half h) { return (int)__builtin_rintf((float)h); }
__GPUEMU_H int __half2int_rz(__half h) { return (int)(float)h; }
__GPUEMU_H unsigned short __half_as_ushort(__half h) { return __builtin_bit_cast(unsigned short, h.data); }
__GPUEMU_H short __half_as_short(__half h) { return __builtin_bit_cast(short, h.data); }
__GPUEMU_H __half __ushort_as_half(unsigned short v) { return __half(__half_raw{v}); }
__GPUEMU_H __half __short_as_half(short v) { return __half(__half_raw{(unsigned short)v}); }

__GPUEMU_H __half __hadd(__half a, __half b) { return __half((float)a + (float)b); }
__GPUEMU_H __half __hsub(__half a, __half b) { return __half((float)a - (float)b); }
__GPUEMU_H __half __hmul(__half a, __half b) { return __half((float)a * (float)b); }
__GPUEMU_H __half __hdiv(__half a, __half b) { return __half((float)a / (float)b); }
__GPUEMU_H __half __hneg(__half a) { return __half(-(float)a); }
__GPUEMU_H __half __habs(__half a) { return __half(__builtin_fabsf((float)a)); }
__GPUEMU_H __half __hfma(__half a, __half b, __half c) { return __half(__builtin_fmaf((float)a, (float)b, (float)c)); }
__GPUEMU_H __half __hmax(__half a, __half b) { return __half(__builtin_fmaxf((float)a, (float)b)); }
__GPUEMU_H __half __hmin(__half a, __half b) { return __half(__builtin_fminf((float)a, (float)b)); }
__GPUEMU_H bool __heq(__half a, __half b) { return (float)a == (float)b; }
__GPUEMU_H bool __hne(__half a, __half b) { return (float)a != (float)b; }
__GPUEMU_H bool __hlt(__half a, __half b) { return (float)a < (float)b; }
__GPUEMU_H bool __hle(__half a, __half b) { return (float)a <= (float)b; }
__GPUEMU_H bool __hgt(__half a, __half b) { return (float)a > (float)b; }
__GPUEMU_H bool __hge(__half a, __half b) { return (float)a >= (float)b; }
__GPUEMU_H bool __hisnan(__half a) { return __builtin_isnan((float)a); }
__GPUEMU_H bool __hisinf(__half a) { return __builtin_isinf((float)a); }
__GPUEMU_H __half hsqrt(__half a) { return __half(__builtin_sqrtf((float)a)); }
__GPUEMU_H __half hrsqrt(__half a) { return __half(1.0f / __builtin_sqrtf((float)a)); }

__GPUEMU_H __half operator+(__half a, __half b) { return __hadd(a, b); }
__GPUEMU_H __half operator-(__half a, __half b) { return __hsub(a, b); }
__GPUEMU_H __half operator*(__half a, __half b) { return __hmul(a, b); }
__GPUEMU_H __half operator/(__half a, __half b) { return __hdiv(a, b); }
__GPUEMU_H __half operator-(__half a) { return __hneg(a); }
__GPUEMU_H bool operator==(__half a, __half b) { return __heq(a, b); }
__GPUEMU_H bool operator!=(__half a, __half b) { return __hne(a, b); }
__GPUEMU_H bool operator<(__half a, __half b) { return __hlt(a, b); }
__GPUEMU_H bool operator<=(__half a, __half b) { return __hle(a, b); }
__GPUEMU_H bool operator>(__half a, __half b) { return __hgt(a, b); }
__GPUEMU_H bool operator>=(__half a, __half b) { return __hge(a, b); }

__GPUEMU_H __half2 make_half2(__half a, __half b) { return __half2(a, b); }
__GPUEMU_H __half2 __halves2half2(__half a, __half b) { return __half2(a, b); }
__GPUEMU_H __half2 __half2half2(__half a) { return __half2(a, a); }
__GPUEMU_H __half2 __float2half2_rn(float f) { return __half2(__half(f), __half(f)); }
__GPUEMU_H __half2 __floats2half2_rn(float a, float b) { return __half2(__half(a), __half(b)); }
__GPUEMU_H __half __low2half(__half2 h) { return h.x; }
__GPUEMU_H __half __high2half(__half2 h) { return h.y; }
__GPUEMU_H float __low2float(__half2 h) { return (float)h.x; }
__GPUEMU_H float __high2float(__half2 h) { return (float)h.y; }
__GPUEMU_H __half2 __hadd2(__half2 a, __half2 b) { return __half2(a.x + b.x, a.y + b.y); }
__GPUEMU_H __half2 __hsub2(__half2 a, __half2 b) { return __half2(a.x - b.x, a.y - b.y); }
__GPUEMU_H __half2 __hmul2(__half2 a, __half2 b) { return __half2(a.x * b.x, a.y * b.y); }
__GPUEMU_H __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return __half2(__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)); }
__GPUEMU_H __half2 operator+(__half2 a, __half2 b) { return __hadd2(a, b); }
__GPUEMU_H __half2 operator-(__half2 a, __half2 b) { return __hsub2(a, b); }
__GPUEMU_H __half2 operator*(__half2 a, __half2 b) { return __hmul2(a, b); }

#if defined(__GPUEMU_HIP_CLANG__)
// Shuffles de demi-flottants (via 16 bits -> 32 bits)
__device__ inline __half __shfl(__half v, int src, int width = 32) {
  return __ushort_as_half((unsigned short)__shfl((int)__half_as_ushort(v), src, width));
}
__device__ inline __half __shfl_down(__half v, unsigned int d, int width = 32) {
  return __ushort_as_half((unsigned short)__shfl_down((int)__half_as_ushort(v), d, width));
}
__device__ inline __half __shfl_xor(__half v, int m, int width = 32) {
  return __ushort_as_half((unsigned short)__shfl_xor((int)__half_as_ushort(v), m, width));
}
#endif

#undef __GPUEMU_H

#endif  // __cplusplus
#endif
