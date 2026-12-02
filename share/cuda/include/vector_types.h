/* gpuemu — types vectoriels CUDA (vector_types.h + vector_functions.h) */
#ifndef __GPUEMU_VECTOR_TYPES_H__
#define __GPUEMU_VECTOR_TYPES_H__

#include "host_defines.h"

#define __GE_VEC1(T, N) typedef struct N##1 { T x; } N##1;
#define __GE_VEC2(T, N, A) typedef struct __attribute__((aligned(A))) N##2 { T x, y; } N##2;
#define __GE_VEC3(T, N) typedef struct N##3 { T x, y, z; } N##3;
#define __GE_VEC4(T, N, A) typedef struct __attribute__((aligned(A))) N##4 { T x, y, z, w; } N##4;

__GE_VEC1(signed char, char) __GE_VEC2(signed char, char, 2) __GE_VEC3(signed char, char) __GE_VEC4(signed char, char, 4)
__GE_VEC1(unsigned char, uchar) __GE_VEC2(unsigned char, uchar, 2) __GE_VEC3(unsigned char, uchar) __GE_VEC4(unsigned char, uchar, 4)
__GE_VEC1(short, short) __GE_VEC2(short, short, 4) __GE_VEC3(short, short) __GE_VEC4(short, short, 8)
__GE_VEC1(unsigned short, ushort) __GE_VEC2(unsigned short, ushort, 4) __GE_VEC3(unsigned short, ushort) __GE_VEC4(unsigned short, ushort, 8)
__GE_VEC1(int, int) __GE_VEC2(int, int, 8) __GE_VEC3(int, int) __GE_VEC4(int, int, 16)
__GE_VEC1(unsigned int, uint) __GE_VEC2(unsigned int, uint, 8) __GE_VEC3(unsigned int, uint) __GE_VEC4(unsigned int, uint, 16)
__GE_VEC1(long, long) __GE_VEC2(long, long, 16) __GE_VEC3(long, long) __GE_VEC4(long, long, 16)
__GE_VEC1(unsigned long, ulong) __GE_VEC2(unsigned long, ulong, 16) __GE_VEC3(unsigned long, ulong) __GE_VEC4(unsigned long, ulong, 16)
__GE_VEC1(long long, longlong) __GE_VEC2(long long, longlong, 16) __GE_VEC3(long long, longlong) __GE_VEC4(long long, longlong, 16)
__GE_VEC1(unsigned long long, ulonglong) __GE_VEC2(unsigned long long, ulonglong, 16) __GE_VEC3(unsigned long long, ulonglong) __GE_VEC4(unsigned long long, ulonglong, 16)
__GE_VEC1(float, float) __GE_VEC2(float, float, 8) __GE_VEC3(float, float) __GE_VEC4(float, float, 16)
__GE_VEC1(double, double) __GE_VEC2(double, double, 16) __GE_VEC3(double, double) __GE_VEC4(double, double, 16)

#undef __GE_VEC1
#undef __GE_VEC2
#undef __GE_VEC3
#undef __GE_VEC4

typedef struct dim3 {
  unsigned int x, y, z;
#if defined(__cplusplus)
  __host__ __device__ constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
  __host__ __device__ constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
  __host__ __device__ constexpr operator uint3(void) const { return uint3{x, y, z}; }
#endif
} dim3;

#if defined(__cplusplus)
#define __GE_MK1(T, N) static inline __host__ __device__ N##1 make_##N##1(T x) { N##1 r; r.x = x; return r; }
#define __GE_MK2(T, N) static inline __host__ __device__ N##2 make_##N##2(T x, T y) { N##2 r; r.x = x; r.y = y; return r; }
#define __GE_MK3(T, N) static inline __host__ __device__ N##3 make_##N##3(T x, T y, T z) { N##3 r; r.x = x; r.y = y; r.z = z; return r; }
#define __GE_MK4(T, N) static inline __host__ __device__ N##4 make_##N##4(T x, T y, T z, T w) { N##4 r; r.x = x; r.y = y; r.z = z; r.w = w; return r; }
#define __GE_MK(T, N) __GE_MK1(T, N) __GE_MK2(T, N) __GE_MK3(T, N) __GE_MK4(T, N)
__GE_MK(signed char, char) __GE_MK(unsigned char, uchar) __GE_MK(short, short) __GE_MK(unsigned short, ushort)
__GE_MK(int, int) __GE_MK(unsigned int, uint) __GE_MK(long, long) __GE_MK(unsigned long, ulong)
__GE_MK(long long, longlong) __GE_MK(unsigned long long, ulonglong) __GE_MK(float, float) __GE_MK(double, double)
#undef __GE_MK
#undef __GE_MK1
#undef __GE_MK2
#undef __GE_MK3
#undef __GE_MK4
#endif

#endif
