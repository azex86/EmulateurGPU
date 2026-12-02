// gpuemu — types vectoriels HIP (char1..double4, dim3 vient de gpuemu_hip_types.h)
//
// Comme dans ROCm, les types vectoriels ont des constructeurs (float4(1,2,3,4))
// et des opérateurs arithmétiques composante par composante ; ils restent
// trivialement copiables (utilisables en mémoire __shared__).
#ifndef HIP_INCLUDE_HIP_HIP_VECTOR_TYPES_H
#define HIP_INCLUDE_HIP_HIP_VECTOR_TYPES_H

#include <hip/hip_common.h>

#if defined(__cplusplus)

#define __GPUEMU_HD __host__ __device__ inline

#define __GPUEMU_VEC1(name, T, al)                                                    \
  struct __attribute__((aligned(al))) name {                                          \
    T x;                                                                              \
    name() = default;                                                                 \
    __GPUEMU_HD constexpr name(T _x) : x(_x) {}                                       \
  };
#define __GPUEMU_VEC2(name, T, al)                                                    \
  struct __attribute__((aligned(al))) name {                                          \
    T x, y;                                                                           \
    name() = default;                                                                 \
    __GPUEMU_HD constexpr explicit name(T _v) : x(_v), y(_v) {}                       \
    __GPUEMU_HD constexpr name(T _x, T _y) : x(_x), y(_y) {}                          \
  };
#define __GPUEMU_VEC3(name, T, al)                                                    \
  struct name {                                                                       \
    T x, y, z;                                                                        \
    name() = default;                                                                 \
    __GPUEMU_HD constexpr explicit name(T _v) : x(_v), y(_v), z(_v) {}                \
    __GPUEMU_HD constexpr name(T _x, T _y, T _z) : x(_x), y(_y), z(_z) {}             \
  };
#define __GPUEMU_VEC4(name, T, al)                                                    \
  struct __attribute__((aligned(al))) name {                                          \
    T x, y, z, w;                                                                     \
    name() = default;                                                                 \
    __GPUEMU_HD constexpr explicit name(T _v) : x(_v), y(_v), z(_v), w(_v) {}         \
    __GPUEMU_HD constexpr name(T _x, T _y, T _z, T _w) : x(_x), y(_y), z(_z), w(_w) {} \
  };

// Opérateurs composante par composante
#define __GPUEMU_VEC_OPS2(name, T)                                                                         \
  __GPUEMU_HD name operator+(name a, name b) { return name(a.x + b.x, a.y + b.y); }                        \
  __GPUEMU_HD name operator-(name a, name b) { return name(a.x - b.x, a.y - b.y); }                        \
  __GPUEMU_HD name operator*(name a, name b) { return name(a.x * b.x, a.y * b.y); }                        \
  __GPUEMU_HD name operator/(name a, name b) { return name(a.x / b.x, a.y / b.y); }                        \
  __GPUEMU_HD name operator*(name a, T s) { return name(a.x * s, a.y * s); }                               \
  __GPUEMU_HD name operator*(T s, name a) { return name(a.x * s, a.y * s); }                               \
  __GPUEMU_HD name operator/(name a, T s) { return name(a.x / s, a.y / s); }                               \
  __GPUEMU_HD name& operator+=(name& a, name b) { a.x += b.x; a.y += b.y; return a; }                      \
  __GPUEMU_HD name& operator-=(name& a, name b) { a.x -= b.x; a.y -= b.y; return a; }                      \
  __GPUEMU_HD name& operator*=(name& a, name b) { a.x *= b.x; a.y *= b.y; return a; }                      \
  __GPUEMU_HD name& operator*=(name& a, T s) { a.x *= s; a.y *= s; return a; }                             \
  __GPUEMU_HD bool operator==(name a, name b) { return a.x == b.x && a.y == b.y; }                         \
  __GPUEMU_HD bool operator!=(name a, name b) { return !(a == b); }
#define __GPUEMU_VEC_OPS3(name, T)                                                                         \
  __GPUEMU_HD name operator+(name a, name b) { return name(a.x + b.x, a.y + b.y, a.z + b.z); }             \
  __GPUEMU_HD name operator-(name a, name b) { return name(a.x - b.x, a.y - b.y, a.z - b.z); }             \
  __GPUEMU_HD name operator*(name a, name b) { return name(a.x * b.x, a.y * b.y, a.z * b.z); }             \
  __GPUEMU_HD name operator/(name a, name b) { return name(a.x / b.x, a.y / b.y, a.z / b.z); }             \
  __GPUEMU_HD name operator*(name a, T s) { return name(a.x * s, a.y * s, a.z * s); }                      \
  __GPUEMU_HD name operator*(T s, name a) { return name(a.x * s, a.y * s, a.z * s); }                      \
  __GPUEMU_HD name operator/(name a, T s) { return name(a.x / s, a.y / s, a.z / s); }                      \
  __GPUEMU_HD name& operator+=(name& a, name b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }          \
  __GPUEMU_HD name& operator-=(name& a, name b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }          \
  __GPUEMU_HD name& operator*=(name& a, name b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; return a; }          \
  __GPUEMU_HD name& operator*=(name& a, T s) { a.x *= s; a.y *= s; a.z *= s; return a; }                   \
  __GPUEMU_HD bool operator==(name a, name b) { return a.x == b.x && a.y == b.y && a.z == b.z; }           \
  __GPUEMU_HD bool operator!=(name a, name b) { return !(a == b); }
#define __GPUEMU_VEC_OPS4(name, T)                                                                         \
  __GPUEMU_HD name operator+(name a, name b) { return name(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }  \
  __GPUEMU_HD name operator-(name a, name b) { return name(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }  \
  __GPUEMU_HD name operator*(name a, name b) { return name(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }  \
  __GPUEMU_HD name operator/(name a, name b) { return name(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }  \
  __GPUEMU_HD name operator*(name a, T s) { return name(a.x * s, a.y * s, a.z * s, a.w * s); }             \
  __GPUEMU_HD name operator*(T s, name a) { return name(a.x * s, a.y * s, a.z * s, a.w * s); }             \
  __GPUEMU_HD name operator/(name a, T s) { return name(a.x / s, a.y / s, a.z / s, a.w / s); }             \
  __GPUEMU_HD name& operator+=(name& a, name b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; return a; } \
  __GPUEMU_HD name& operator-=(name& a, name b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w; return a; } \
  __GPUEMU_HD name& operator*=(name& a, name b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; a.w *= b.w; return a; } \
  __GPUEMU_HD name& operator*=(name& a, T s) { a.x *= s; a.y *= s; a.z *= s; a.w *= s; return a; }        \
  __GPUEMU_HD bool operator==(name a, name b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; } \
  __GPUEMU_HD bool operator!=(name a, name b) { return !(a == b); }

#define __GPUEMU_VEC_ALL(base, T, a1, a2, a4)                                                     \
  __GPUEMU_VEC1(base##1, T, a1)                                                                   \
  __GPUEMU_VEC2(base##2, T, a2)                                                                   \
  __GPUEMU_VEC3(base##3, T, a1)                                                                   \
  __GPUEMU_VEC4(base##4, T, a4)                                                                   \
  __GPUEMU_VEC_OPS2(base##2, T)                                                                   \
  __GPUEMU_VEC_OPS3(base##3, T)                                                                   \
  __GPUEMU_VEC_OPS4(base##4, T)                                                                   \
  __GPUEMU_HD base##1 make_##base##1(T x) { return base##1(x); }                                  \
  __GPUEMU_HD base##2 make_##base##2(T x, T y) { return base##2(x, y); }                          \
  __GPUEMU_HD base##3 make_##base##3(T x, T y, T z) { return base##3(x, y, z); }                  \
  __GPUEMU_HD base##4 make_##base##4(T x, T y, T z, T w) { return base##4(x, y, z, w); }

__GPUEMU_VEC_ALL(char, signed char, 1, 2, 4)
__GPUEMU_VEC_ALL(uchar, unsigned char, 1, 2, 4)
__GPUEMU_VEC_ALL(short, short, 2, 4, 8)
__GPUEMU_VEC_ALL(ushort, unsigned short, 2, 4, 8)
__GPUEMU_VEC_ALL(int, int, 4, 8, 16)
__GPUEMU_VEC_ALL(uint, unsigned int, 4, 8, 16)
__GPUEMU_VEC_ALL(long, long, 8, 16, 16)
__GPUEMU_VEC_ALL(ulong, unsigned long, 8, 16, 16)
__GPUEMU_VEC_ALL(longlong, long long, 8, 16, 16)
__GPUEMU_VEC_ALL(ulonglong, unsigned long long, 8, 16, 16)
__GPUEMU_VEC_ALL(float, float, 4, 8, 16)
__GPUEMU_VEC_ALL(double, double, 8, 16, 16)

#undef __GPUEMU_VEC1
#undef __GPUEMU_VEC2
#undef __GPUEMU_VEC3
#undef __GPUEMU_VEC4
#undef __GPUEMU_VEC_OPS2
#undef __GPUEMU_VEC_OPS3
#undef __GPUEMU_VEC_OPS4
#undef __GPUEMU_VEC_ALL

#endif  // __cplusplus

#endif
