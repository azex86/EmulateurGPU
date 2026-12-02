/*
 * gpuemu — fonctions intégrées OpenCL C pour la cible nvptx64 (moteur PTX gpuemu)
 *
 * Cet en-tête est inclus automatiquement (-include) par libOpenCL.so.1 de
 * gpuemu lors de clBuildProgram/clCompileProgram, avec -cl-no-stdinc : il
 * remplace opencl-c.h de clang. Il s'appuie sur opencl-c-base.h (types
 * vectoriels, macros, énumérations) puis définit les fonctions intégrées en
 * « static inline overloadable » :
 *   - fonctions work-item (via les registres spéciaux PTX et la variable de
 *     module __gpuemu_ndr renseignée par l'hôte à chaque lancement),
 *   - synchronisation, mathématiques, entiers, communes, géométriques,
 *     relationnelles, conversions, chargements/rangements vectoriels,
 *     atomiques 1.x et 2.0, copies asynchrones, sous-groupes, fonctions
 *     collectives de work-group.
 * Les fonctions libm (sinf, exp, pow...) sont des appels PTX externes,
 * exécutés nativement par le moteur.
 *
 * Macros fournies par la ligne de commande (libOpenCL) :
 *   __GPUEMU__, __GPUEMU_VENDOR_{NVIDIA,AMD,INTEL}__, __GPUEMU_NO_FP64,
 *   __GPUEMU_SG_SIZE (taille des sous-groupes = warp du moteur),
 *   __GPUEMU_OBJECT (compilation d'un objet pour clLinkProgram).
 */
#ifndef __GPUEMU_OPENCL_H__
#define __GPUEMU_OPENCL_H__
#pragma clang system_header

/* OpenCL C 2.0 : toutes les fonctionnalités « optionnelles » de 3.0 sont dans le cœur du langage */
#if defined(__OPENCL_C_VERSION__) && __OPENCL_C_VERSION__ == 200
#ifndef __opencl_c_atomic_order_acq_rel
#define __opencl_c_atomic_order_acq_rel 1
#endif
#ifndef __opencl_c_atomic_order_seq_cst
#define __opencl_c_atomic_order_seq_cst 1
#endif
#ifndef __opencl_c_atomic_scope_device
#define __opencl_c_atomic_scope_device 1
#endif
#ifndef __opencl_c_atomic_scope_all_devices
#define __opencl_c_atomic_scope_all_devices 1
#endif
#ifndef __opencl_c_program_scope_global_variables
#define __opencl_c_program_scope_global_variables 1
#endif
#ifndef __opencl_c_work_group_collective_functions
#define __opencl_c_work_group_collective_functions 1
#endif
#ifndef __opencl_c_generic_address_space
#define __opencl_c_generic_address_space 1
#endif
#endif

#include <opencl-c-base.h>

/* OpenCL C 1.0/1.1 : « static » n'est autorisé qu'avec cette extension de clang */
#if __OPENCL_C_VERSION__ < 120
#pragma OPENCL EXTENSION cl_clang_storage_class_specifiers : enable
#endif

#if defined(cl_khr_fp16)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

#ifndef __GPUEMU_SG_SIZE
#define __GPUEMU_SG_SIZE 32
#endif

/* ------------------------------------------------------------------------- */
/* Attributs et listes de types                                               */
/* ------------------------------------------------------------------------- */
#define __GE_F static inline __attribute__((overloadable, always_inline))
#define __GE_C static inline __attribute__((overloadable, always_inline, const))
#define __GE_P static inline __attribute__((always_inline))

/* Espaces d'adressage des pointeurs en paramètre */
#if defined(__opencl_c_generic_address_space)
#define __GE_GENERIC 1
#define __GE_PRIV __generic
#define __GE_AS_RW(M, ...) M(__generic, __VA_ARGS__)
#define __GE_AS_EXTRA(M, ...)
#else
#define __GE_PRIV __private
#define __GE_AS_RW(M, ...) M(__private, __VA_ARGS__) M(__global, __VA_ARGS__) M(__local, __VA_ARGS__)
#define __GE_AS_EXTRA(M, ...) M(__global, __VA_ARGS__) M(__local, __VA_ARGS__)
#endif
/* Lecture seule : + __constant */
#define __GE_AS_RO(M, ...) __GE_AS_RW(M, __VA_ARGS__) M(__constant, __VA_ARGS__)

/* Tailles vectorielles : M(N, ...) avec N = vide, 2, 3, 4, 8, 16 */
#define __GE_N(M, ...) M(, __VA_ARGS__) M(2, __VA_ARGS__) M(3, __VA_ARGS__) M(4, __VA_ARGS__) M(8, __VA_ARGS__) M(16, __VA_ARGS__)
#define __GE_NV(M, ...) M(2, __VA_ARGS__) M(3, __VA_ARGS__) M(4, __VA_ARGS__) M(8, __VA_ARGS__) M(16, __VA_ARGS__)

/* Familles flottantes : M(F, I, U, B) : type, entier signé/non signé de même taille, bits */
#ifdef cl_khr_fp16
#define __GE_FAM_HALF(M, ...) M(half, short, ushort, 16, __VA_ARGS__)
#else
#define __GE_FAM_HALF(M, ...)
#endif
#define __GE_FAM_FLT(M, ...) M(float, int, uint, 32, __VA_ARGS__) M(double, long, ulong, 64, __VA_ARGS__) __GE_FAM_HALF(M, __VA_ARGS__)

/* Familles entières : M(S, U, B) : type, homologue non signé, bits */
#define __GE_FAM_INT(M, ...)                                                                            \
  M(char, uchar, 8, __VA_ARGS__) M(uchar, uchar, 8, __VA_ARGS__) M(short, ushort, 16, __VA_ARGS__)     \
  M(ushort, ushort, 16, __VA_ARGS__) M(int, uint, 32, __VA_ARGS__) M(uint, uint, 32, __VA_ARGS__)       \
  M(long, ulong, 64, __VA_ARGS__) M(ulong, ulong, 64, __VA_ARGS__)

/* Développement élément par élément d'une fonction scalaire vers les vecteurs */
#define __GE_VEC1(R, T, F)                                                                                 \
  __GE_C R##2 F(T##2 x) { return (R##2)(F(x.s0), F(x.s1)); }                                             \
  __GE_C R##3 F(T##3 x) { return (R##3)(F(x.s0), F(x.s1), F(x.s2)); }                                    \
  __GE_C R##4 F(T##4 x) { return (R##4)(F(x.s0), F(x.s1), F(x.s2), F(x.s3)); }                           \
  __GE_C R##8 F(T##8 x) { return (R##8)(F(x.lo), F(x.hi)); }                                             \
  __GE_C R##16 F(T##16 x) { return (R##16)(F(x.lo), F(x.hi)); }
#define __GE_VEC2(R, T, T2, F)                                                                             \
  __GE_C R##2 F(T##2 x, T2##2 y) { return (R##2)(F(x.s0, y.s0), F(x.s1, y.s1)); }                        \
  __GE_C R##3 F(T##3 x, T2##3 y) { return (R##3)(F(x.s0, y.s0), F(x.s1, y.s1), F(x.s2, y.s2)); }         \
  __GE_C R##4 F(T##4 x, T2##4 y) {                                                                       \
    return (R##4)(F(x.s0, y.s0), F(x.s1, y.s1), F(x.s2, y.s2), F(x.s3, y.s3));                           \
  }                                                                                                       \
  __GE_C R##8 F(T##8 x, T2##8 y) { return (R##8)(F(x.lo, y.lo), F(x.hi, y.hi)); }                        \
  __GE_C R##16 F(T##16 x, T2##16 y) { return (R##16)(F(x.lo, y.lo), F(x.hi, y.hi)); }
#define __GE_VEC3(R, T, F)                                                                                 \
  __GE_C R##2 F(T##2 x, T##2 y, T##2 z) { return (R##2)(F(x.s0, y.s0, z.s0), F(x.s1, y.s1, z.s1)); }    \
  __GE_C R##3 F(T##3 x, T##3 y, T##3 z) {                                                                \
    return (R##3)(F(x.s0, y.s0, z.s0), F(x.s1, y.s1, z.s1), F(x.s2, y.s2, z.s2));                        \
  }                                                                                                       \
  __GE_C R##4 F(T##4 x, T##4 y, T##4 z) {                                                                \
    return (R##4)(F(x.s0, y.s0, z.s0), F(x.s1, y.s1, z.s1), F(x.s2, y.s2, z.s2), F(x.s3, y.s3, z.s3));   \
  }                                                                                                       \
  __GE_C R##8 F(T##8 x, T##8 y, T##8 z) { return (R##8)(F(x.lo, y.lo, z.lo), F(x.hi, y.hi, z.hi)); }    \
  __GE_C R##16 F(T##16 x, T##16 y, T##16 z) { return (R##16)(F(x.lo, y.lo, z.lo), F(x.hi, y.hi, z.hi)); }

/* ========================================================================= */
/* Fonctions work-item                                                        */
/* ========================================================================= */
/* Paramètres du NDRange : écrits par l'hôte avant chaque lancement.          */
typedef struct {
  ulong goff[3];    /* décalage global */
  ulong gsize[3];   /* taille globale */
  uint grpoff[3];   /* décalage de groupe (lancements partiels non uniformes) */
  uint ngroups[3];  /* nombre total de groupes */
  uint lenq[3];     /* taille de groupe « mise en file » */
  uint dim;         /* dimensions */
} __gpuemu_ndr_t;

#ifdef __GPUEMU_OBJECT
extern __constant volatile __gpuemu_ndr_t __gpuemu_ndr;
#else
__constant volatile __gpuemu_ndr_t __gpuemu_ndr = {{0, 0, 0}, {1, 1, 1}, {0, 0, 0}, {1, 1, 1}, {1, 1, 1}, 1};
/* Mémoire partagée dynamique (zone de travail des fonctions collectives) */
__asm__(".extern .shared .align 16 .b8 __gpuemu_dynsmem[];");
#endif

__GE_P uint __ge_tid(uint d) {
  return d == 0 ? __nvvm_read_ptx_sreg_tid_x() : d == 1 ? __nvvm_read_ptx_sreg_tid_y() : d == 2 ? __nvvm_read_ptx_sreg_tid_z() : 0;
}
__GE_P uint __ge_ntid(uint d) {
  return d == 0 ? __nvvm_read_ptx_sreg_ntid_x() : d == 1 ? __nvvm_read_ptx_sreg_ntid_y() : d == 2 ? __nvvm_read_ptx_sreg_ntid_z() : 1;
}
__GE_P uint __ge_ctaid(uint d) {
  return d == 0 ? __nvvm_read_ptx_sreg_ctaid_x() : d == 1 ? __nvvm_read_ptx_sreg_ctaid_y() : d == 2 ? __nvvm_read_ptx_sreg_ctaid_z() : 0;
}

__GE_F uint get_work_dim(void) { return __gpuemu_ndr.dim; }
__GE_F size_t get_global_size(uint d) { return d < 3 ? (size_t)__gpuemu_ndr.gsize[d] : 1; }
__GE_F size_t get_global_offset(uint d) { return d < 3 ? (size_t)__gpuemu_ndr.goff[d] : 0; }
__GE_F size_t get_local_size(uint d) { return __ge_ntid(d); }
__GE_F size_t get_enqueued_local_size(uint d) { return d < 3 ? (size_t)__gpuemu_ndr.lenq[d] : 1; }
__GE_F size_t get_local_id(uint d) { return __ge_tid(d); }
__GE_F size_t get_num_groups(uint d) { return d < 3 ? (size_t)__gpuemu_ndr.ngroups[d] : 1; }
__GE_F size_t get_group_id(uint d) { return d < 3 ? (size_t)__ge_ctaid(d) + __gpuemu_ndr.grpoff[d] : 0; }
__GE_F size_t get_global_id(uint d) {
  if (d >= 3) return 0;
  return ((size_t)__ge_ctaid(d) + __gpuemu_ndr.grpoff[d]) * (size_t)__gpuemu_ndr.lenq[d] + __ge_tid(d) +
         (size_t)__gpuemu_ndr.goff[d];
}
__GE_F size_t get_local_linear_id(void) {
  return ((size_t)__nvvm_read_ptx_sreg_tid_z() * __nvvm_read_ptx_sreg_ntid_y() + __nvvm_read_ptx_sreg_tid_y()) *
             __nvvm_read_ptx_sreg_ntid_x() +
         __nvvm_read_ptx_sreg_tid_x();
}
__GE_F size_t get_global_linear_id(void) {
  return ((get_global_id(2) - get_global_offset(2)) * get_global_size(1) + (get_global_id(1) - get_global_offset(1))) *
             get_global_size(0) +
         (get_global_id(0) - get_global_offset(0));
}
__GE_P uint __ge_local_count(void) {
  return __nvvm_read_ptx_sreg_ntid_x() * __nvvm_read_ptx_sreg_ntid_y() * __nvvm_read_ptx_sreg_ntid_z();
}

/* ========================================================================= */
/* Synchronisation                                                            */
/* ========================================================================= */
__GE_F void barrier(cl_mem_fence_flags f) { __nvvm_barrier_sync(0); }
__GE_F void work_group_barrier(cl_mem_fence_flags f) { __nvvm_barrier_sync(0); }
__GE_F void mem_fence(cl_mem_fence_flags f) {
  if (f & CLK_GLOBAL_MEM_FENCE) __nvvm_membar_gl();
  else __nvvm_membar_cta();
}
__GE_F void read_mem_fence(cl_mem_fence_flags f) { mem_fence(f); }
__GE_F void write_mem_fence(cl_mem_fence_flags f) { mem_fence(f); }
#if __OPENCL_C_VERSION__ >= 200
__GE_F void work_group_barrier(cl_mem_fence_flags f, memory_scope s) { __nvvm_barrier_sync(0); }
__GE_F void atomic_work_item_fence(cl_mem_fence_flags f, memory_order o, memory_scope s) {
  if (o == memory_order_relaxed) return;
  if (s == memory_scope_work_group) __nvvm_membar_cta();
  else if (s == memory_scope_device) __nvvm_membar_gl();
  else __nvvm_membar_sys();
}
#endif

/* ========================================================================= */
/* Mathématiques                                                              */
/* ========================================================================= */
/* Fonctions natives du moteur (libm) : appels PTX externes */
#define __GE_NAT_UN(name)                                                            \
  float __ge_n_##name##f(float) __asm__(#name "f") __attribute__((const));           \
  double __ge_n_##name(double) __asm__(#name) __attribute__((const));
#define __GE_NAT_BIN(name)                                                           \
  float __ge_n_##name##f(float, float) __asm__(#name "f") __attribute__((const));    \
  double __ge_n_##name(double, double) __asm__(#name) __attribute__((const));

#ifdef cl_khr_fp16
#define __GE_HALF_UN(name)                                                 \
  __GE_C half name(half x) { return (half)name((float)x); }                \
  __GE_VEC1(half, half, name)
#define __GE_HALF_BIN(name)                                                         \
  __GE_C half name(half x, half y) { return (half)name((float)x, (float)y); }       \
  __GE_VEC2(half, half, half, name)
#else
#define __GE_HALF_UN(name)
#define __GE_HALF_BIN(name)
#endif

#define __GE_MATH_UN(name)                                         \
  __GE_NAT_UN(name)                                                \
  __GE_C float name(float x) { return __ge_n_##name##f(x); }       \
  __GE_C double name(double x) { return __ge_n_##name(x); }        \
  __GE_VEC1(float, float, name)                                    \
  __GE_VEC1(double, double, name)                                  \
  __GE_HALF_UN(name)
#define __GE_MATH_BIN(name)                                                  \
  __GE_NAT_BIN(name)                                                         \
  __GE_C float name(float x, float y) { return __ge_n_##name##f(x, y); }     \
  __GE_C double name(double x, double y) { return __ge_n_##name(x, y); }     \
  __GE_VEC2(float, float, float, name)                                       \
  __GE_VEC2(double, double, double, name)                                    \
  __GE_HALF_BIN(name)

__GE_MATH_UN(acos) __GE_MATH_UN(acosh) __GE_MATH_UN(acospi) __GE_MATH_UN(asin) __GE_MATH_UN(asinh)
__GE_MATH_UN(asinpi) __GE_MATH_UN(atan) __GE_MATH_UN(atanh) __GE_MATH_UN(atanpi) __GE_MATH_UN(cbrt)
__GE_MATH_UN(cos) __GE_MATH_UN(cosh) __GE_MATH_UN(cospi) __GE_MATH_UN(erfc) __GE_MATH_UN(erf)
__GE_MATH_UN(exp) __GE_MATH_UN(exp2) __GE_MATH_UN(exp10) __GE_MATH_UN(expm1) __GE_MATH_UN(lgamma)
__GE_MATH_UN(log) __GE_MATH_UN(log2) __GE_MATH_UN(log10) __GE_MATH_UN(log1p) __GE_MATH_UN(logb)
__GE_MATH_UN(rsqrt) __GE_MATH_UN(sin) __GE_MATH_UN(sinh) __GE_MATH_UN(sinpi) __GE_MATH_UN(tan)
__GE_MATH_UN(tanh) __GE_MATH_UN(tanpi) __GE_MATH_UN(tgamma)

__GE_MATH_BIN(atan2) __GE_MATH_BIN(atan2pi) __GE_MATH_BIN(fdim) __GE_MATH_BIN(fmod) __GE_MATH_BIN(hypot)
__GE_MATH_BIN(nextafter) __GE_MATH_BIN(pow) __GE_MATH_BIN(powr) __GE_MATH_BIN(remainder)

/* Fonctions traduites en instructions PTX (builtins élément par élément de clang) */
#define __GE_EW1(F, I, U, B, name, bi) __GE_N(__GE_EW1_N, F, name, bi)
#define __GE_EW1_N(N, F, name, bi) __GE_C F##N name(F##N x) { return bi(x); }
#define __GE_EW2(F, I, U, B, name, bi) __GE_N(__GE_EW2_N, F, name, bi)
#define __GE_EW2_N(N, F, name, bi) __GE_C F##N name(F##N x, F##N y) { return bi(x, y); }
#define __GE_EW3(F, I, U, B, name, bi) __GE_N(__GE_EW3_N, F, name, bi)
#define __GE_EW3_N(N, F, name, bi) __GE_C F##N name(F##N x, F##N y, F##N z) { return bi(x, y, z); }

__GE_FAM_FLT(__GE_EW1, ceil, __builtin_elementwise_ceil)
__GE_FAM_FLT(__GE_EW1, floor, __builtin_elementwise_floor)
__GE_FAM_FLT(__GE_EW1, trunc, __builtin_elementwise_trunc)
__GE_FAM_FLT(__GE_EW1, rint, __builtin_elementwise_rint)
__GE_FAM_FLT(__GE_EW1, round, __builtin_elementwise_round)
__GE_FAM_FLT(__GE_EW1, fabs, __builtin_elementwise_abs)
__GE_FAM_FLT(__GE_EW1, sqrt, __builtin_elementwise_sqrt)
__GE_FAM_FLT(__GE_EW2, copysign, __builtin_elementwise_copysign)
__GE_FAM_FLT(__GE_EW2, fmax, __builtin_elementwise_max)
__GE_FAM_FLT(__GE_EW2, fmin, __builtin_elementwise_min)
__GE_FAM_FLT(__GE_EW3, fma, __builtin_elementwise_fma)
__GE_FAM_FLT(__GE_EW3, mad, __builtin_elementwise_fma)

/* Variantes (vecteur, scalaire) */
#define __GE_MIXV(N, F, name) __GE_C F##N name(F##N x, F y) { return name(x, (F##N)y); }
#define __GE_MIX(F, I, U, B, name) __GE_NV(__GE_MIXV, F, name)
__GE_FAM_FLT(__GE_MIX, fmax)
__GE_FAM_FLT(__GE_MIX, fmin)

/* Divers flottants (corps génériques : scalaires et vecteurs) */
#define __GE_FMISC_N(N, F, I, U, B)                                                                       \
  __GE_C F##N maxmag(F##N x, F##N y) {                                                                    \
    F##N ax = fabs(x), ay = fabs(y);                                                                      \
    return ax > ay ? x : (ay > ax ? y : fmax(x, y));                                                      \
  }                                                                                                       \
  __GE_C F##N minmag(F##N x, F##N y) {                                                                    \
    F##N ax = fabs(x), ay = fabs(y);                                                                      \
    return ax < ay ? x : (ay < ax ? y : fmin(x, y));                                                      \
  }                                                                                                       \
  __GE_C F##N half_cos(F##N x) { return cos(x); }                                                         \
  __GE_C F##N half_divide(F##N x, F##N y) { return x / y; }                                               \
  __GE_C F##N half_exp(F##N x) { return exp(x); }                                                         \
  __GE_C F##N half_exp2(F##N x) { return exp2(x); }                                                       \
  __GE_C F##N half_exp10(F##N x) { return exp10(x); }                                                     \
  __GE_C F##N half_log(F##N x) { return log(x); }                                                         \
  __GE_C F##N half_log2(F##N x) { return log2(x); }                                                       \
  __GE_C F##N half_log10(F##N x) { return log10(x); }                                                     \
  __GE_C F##N half_powr(F##N x, F##N y) { return powr(x, y); }                                            \
  __GE_C F##N half_recip(F##N x) { return (F##N)1 / x; }                                                  \
  __GE_C F##N half_rsqrt(F##N x) { return rsqrt(x); }                                                     \
  __GE_C F##N half_sin(F##N x) { return sin(x); }                                                         \
  __GE_C F##N half_sqrt(F##N x) { return sqrt(x); }                                                       \
  __GE_C F##N half_tan(F##N x) { return tan(x); }                                                         \
  __GE_C F##N native_cos(F##N x) { return cos(x); }                                                       \
  __GE_C F##N native_divide(F##N x, F##N y) { return x / y; }                                             \
  __GE_C F##N native_exp(F##N x) { return exp(x); }                                                       \
  __GE_C F##N native_exp2(F##N x) { return exp2(x); }                                                     \
  __GE_C F##N native_exp10(F##N x) { return exp10(x); }                                                   \
  __GE_C F##N native_log(F##N x) { return log(x); }                                                       \
  __GE_C F##N native_log2(F##N x) { return log2(x); }                                                     \
  __GE_C F##N native_log10(F##N x) { return log10(x); }                                                   \
  __GE_C F##N native_powr(F##N x, F##N y) { return powr(x, y); }                                          \
  __GE_C F##N native_recip(F##N x) { return (F##N)1 / x; }                                                \
  __GE_C F##N native_rsqrt(F##N x) { return rsqrt(x); }                                                   \
  __GE_C F##N native_sin(F##N x) { return sin(x); }                                                       \
  __GE_C F##N native_sqrt(F##N x) { return sqrt(x); }                                                     \
  __GE_C F##N native_tan(F##N x) { return tan(x); }                                                       \
  __GE_C F##N nan(U##N c) { return __builtin_astype((U##N)(c | (U##N)__GE_QNAN_##B), F##N); }
#define __GE_QNAN_16 ((ushort)0x7e00)
#define __GE_QNAN_32 0x7fc00000u
#define __GE_QNAN_64 0x7ff8000000000000UL
#define __GE_FMISC(F, I, U, B, ...) __GE_N(__GE_FMISC_N, F, I, U, B)
__GE_FAM_FLT(__GE_FMISC, 0)

/* ilogb, ldexp, pown, rootn : entiers de même nombre d'éléments (int) */
int __ge_n_ilogbf(float) __asm__("ilogbf") __attribute__((const));
int __ge_n_ilogb(double) __asm__("ilogb") __attribute__((const));
float __ge_n_ldexpf(float, int) __asm__("ldexpf") __attribute__((const));
double __ge_n_ldexp(double, int) __asm__("ldexp") __attribute__((const));
float __ge_n_pownf(float, int) __asm__("pownf") __attribute__((const));
double __ge_n_pown(double, int) __asm__("pown") __attribute__((const));
float __ge_n_rootnf(float, int) __asm__("rootnf") __attribute__((const));
double __ge_n_rootn(double, int) __asm__("rootn") __attribute__((const));
__GE_C int ilogb(float x) { return __ge_n_ilogbf(x); }
__GE_C int ilogb(double x) { return __ge_n_ilogb(x); }
__GE_C float ldexp(float x, int k) { return __ge_n_ldexpf(x, k); }
__GE_C double ldexp(double x, int k) { return __ge_n_ldexp(x, k); }
__GE_C float pown(float x, int k) { return __ge_n_pownf(x, k); }
__GE_C double pown(double x, int k) { return __ge_n_pown(x, k); }
__GE_C float rootn(float x, int k) { return __ge_n_rootnf(x, k); }
__GE_C double rootn(double x, int k) { return __ge_n_rootn(x, k); }
__GE_VEC1(int, float, ilogb) __GE_VEC1(int, double, ilogb)
__GE_VEC2(float, float, int, ldexp) __GE_VEC2(double, double, int, ldexp)
__GE_VEC2(float, float, int, pown) __GE_VEC2(double, double, int, pown)
__GE_VEC2(float, float, int, rootn) __GE_VEC2(double, double, int, rootn)
#define __GE_LDEXP_SV(N, F) __GE_C F##N ldexp(F##N x, int k) { return ldexp(x, (int##N)k); }
__GE_NV(__GE_LDEXP_SV, float) __GE_NV(__GE_LDEXP_SV, double)
#ifdef cl_khr_fp16
__GE_C int ilogb(half x) { return ilogb((float)x); }
__GE_C half ldexp(half x, int k) { return (half)ldexp((float)x, k); }
__GE_C half pown(half x, int k) { return (half)pown((float)x, k); }
__GE_C half rootn(half x, int k) { return (half)rootn((float)x, k); }
__GE_VEC1(int, half, ilogb)
__GE_VEC2(half, half, int, ldexp) __GE_VEC2(half, half, int, pown) __GE_VEC2(half, half, int, rootn)
__GE_NV(__GE_LDEXP_SV, half)
#endif

/* Fonctions à pointeur de sortie : implémentées pour les pointeurs privés
 * (ou génériques), puis enveloppées pour __global / __local. */
float __ge_n_frexpf(float, int*) __asm__("frexpf");
double __ge_n_frexp(double, int*) __asm__("frexp");
float __ge_n_modff(float, float*) __asm__("modff");
double __ge_n_modf(double, double*) __asm__("modf");
float __ge_n_remquof(float, float, int*) __asm__("remquof");
double __ge_n_remquo(double, double, int*) __asm__("remquo");

__GE_F float frexp(float x, __GE_PRIV int* e) { int t; float r = __ge_n_frexpf(x, &t); *e = t; return r; }
__GE_F double frexp(double x, __GE_PRIV int* e) { int t; double r = __ge_n_frexp(x, &t); *e = t; return r; }
__GE_F float modf(float x, __GE_PRIV float* ip) { float t; float r = __ge_n_modff(x, &t); *ip = t; return r; }
__GE_F double modf(double x, __GE_PRIV double* ip) { double t; double r = __ge_n_modf(x, &t); *ip = t; return r; }
__GE_F float remquo(float x, float y, __GE_PRIV int* q) { int t; float r = __ge_n_remquof(x, y, &t); *q = t; return r; }
__GE_F double remquo(double x, double y, __GE_PRIV int* q) { int t; double r = __ge_n_remquo(x, y, &t); *q = t; return r; }
__GE_F float sincos(float x, __GE_PRIV float* c) { *c = cos(x); return sin(x); }
__GE_F double sincos(double x, __GE_PRIV double* c) { *c = cos(x); return sin(x); }
__GE_F float fract(float x, __GE_PRIV float* ip) {
  float f = floor(x);
  *ip = f;
  float r = fmin(x - f, 0x1.fffffep-1f);
  if (__builtin_isinf(x)) r = copysign(0.0f, x);
  if (__builtin_isnan(x)) r = x;
  return r;
}
__GE_F double fract(double x, __GE_PRIV double* ip) {
  double f = floor(x);
  *ip = f;
  double r = fmin(x - f, 0x1.fffffffffffffp-1);
  if (__builtin_isinf(x)) r = copysign(0.0, x);
  if (__builtin_isnan(x)) r = x;
  return r;
}
__GE_F float lgamma_r(float x, __GE_PRIV int* s) {
  float r = lgamma(x);
  int sg = 1;
  if (x <= 0.0f) {
    float fl = floor(x);
    sg = (fl == x) ? 0 : (((long)fl & 1) ? -1 : 1);
  }
  if (__builtin_isnan(x)) sg = 0;
  *s = sg;
  return r;
}
__GE_F double lgamma_r(double x, __GE_PRIV int* s) {
  double r = lgamma(x);
  int sg = 1;
  if (x <= 0.0) {
    double fl = floor(x);
    sg = (fl == x) ? 0 : (((long)fl & 1) ? -1 : 1);
  }
  if (__builtin_isnan(x)) sg = 0;
  *s = sg;
  return r;
}
#ifdef cl_khr_fp16
__GE_F half frexp(half x, __GE_PRIV int* e) { return (half)frexp((float)x, e); }
__GE_F half modf(half x, __GE_PRIV half* ip) { float t; half r = (half)modf((float)x, &t); *ip = (half)t; return r; }
__GE_F half remquo(half x, half y, __GE_PRIV int* q) { return (half)remquo((float)x, (float)y, q); }
__GE_F half sincos(half x, __GE_PRIV half* c) { float t; half r = (half)sincos((float)x, &t); *c = (half)t; return r; }
__GE_F half fract(half x, __GE_PRIV half* ip) {
  float t;
  float r = fract((float)x, &t);
  *ip = (half)t;
  return (half)fmin(r, 0x1.ffcp-1f);
}
__GE_F half lgamma_r(half x, __GE_PRIV int* s) { return (half)lgamma_r((float)x, s); }
#endif

/* Versions vectorielles (pointeurs privés/génériques) */
#define __GE_PVEC(F, P, name)                                                                                   \
  __GE_F F##2 name(F##2 x, __GE_PRIV P##2* o) { P a, b; F##2 r = (F##2)(name(x.s0, &a), name(x.s1, &b)); *o = (P##2)(a, b); return r; } \
  __GE_F F##3 name(F##3 x, __GE_PRIV P##3* o) {                                                                 \
    P a, b, c;                                                                                                  \
    F##3 r = (F##3)(name(x.s0, &a), name(x.s1, &b), name(x.s2, &c));                                            \
    *o = (P##3)(a, b, c);                                                                                       \
    return r;                                                                                                   \
  }                                                                                                             \
  __GE_F F##4 name(F##4 x, __GE_PRIV P##4* o) {                                                                 \
    P a, b, c, d;                                                                                               \
    F##4 r = (F##4)(name(x.s0, &a), name(x.s1, &b), name(x.s2, &c), name(x.s3, &d));                           \
    *o = (P##4)(a, b, c, d);                                                                                    \
    return r;                                                                                                   \
  }                                                                                                             \
  __GE_F F##8 name(F##8 x, __GE_PRIV P##8* o) { P##4 a, b; F##8 r = (F##8)(name(x.lo, &a), name(x.hi, &b)); *o = (P##8)(a, b); return r; } \
  __GE_F F##16 name(F##16 x, __GE_PRIV P##16* o) { P##8 a, b; F##16 r = (F##16)(name(x.lo, &a), name(x.hi, &b)); *o = (P##16)(a, b); return r; }
#define __GE_PVEC2(F, P, name)                                                                                  \
  __GE_F F##2 name(F##2 x, F##2 y, __GE_PRIV P##2* o) { P a, b; F##2 r = (F##2)(name(x.s0, y.s0, &a), name(x.s1, y.s1, &b)); *o = (P##2)(a, b); return r; } \
  __GE_F F##3 name(F##3 x, F##3 y, __GE_PRIV P##3* o) {                                                         \
    P a, b, c;                                                                                                  \
    F##3 r = (F##3)(name(x.s0, y.s0, &a), name(x.s1, y.s1, &b), name(x.s2, y.s2, &c));                          \
    *o = (P##3)(a, b, c);                                                                                       \
    return r;                                                                                                   \
  }                                                                                                             \
  __GE_F F##4 name(F##4 x, F##4 y, __GE_PRIV P##4* o) {                                                         \
    P a, b, c, d;                                                                                               \
    F##4 r = (F##4)(name(x.s0, y.s0, &a), name(x.s1, y.s1, &b), name(x.s2, y.s2, &c), name(x.s3, y.s3, &d));    \
    *o = (P##4)(a, b, c, d);                                                                                    \
    return r;                                                                                                   \
  }                                                                                                             \
  __GE_F F##8 name(F##8 x, F##8 y, __GE_PRIV P##8* o) { P##4 a, b; F##8 r = (F##8)(name(x.lo, y.lo, &a), name(x.hi, y.hi, &b)); *o = (P##8)(a, b); return r; } \
  __GE_F F##16 name(F##16 x, F##16 y, __GE_PRIV P##16* o) { P##8 a, b; F##16 r = (F##16)(name(x.lo, y.lo, &a), name(x.hi, y.hi, &b)); *o = (P##16)(a, b); return r; }
#define __GE_PFUNCS(F)                                                                                          \
  __GE_PVEC(F, int, frexp) __GE_PVEC(F, F, modf) __GE_PVEC(F, F, sincos) __GE_PVEC(F, F, fract)                 \
  __GE_PVEC(F, int, lgamma_r) __GE_PVEC2(F, int, remquo)
__GE_PFUNCS(float)
__GE_PFUNCS(double)
#ifdef cl_khr_fp16
__GE_PFUNCS(half)
#endif

/* Enveloppes __global / __local (espaces nommés uniquement) */
#define __GE_PWRAP_N(N, AS, F, P, name)                                                       \
  __GE_F F##N name(F##N x, AS P##N* o) { P##N t; F##N r = name(x, &t); *o = t; return r; }
#define __GE_PWRAP2_N(N, AS, F, P, name)                                                              \
  __GE_F F##N name(F##N x, F##N y, AS P##N* o) { P##N t; F##N r = name(x, y, &t); *o = t; return r; }
#define __GE_PWRAP_AS(AS, F)                                                                                    \
  __GE_N(__GE_PWRAP_N, AS, F, int, frexp) __GE_N(__GE_PWRAP_N, AS, F, F, modf)                                   \
  __GE_N(__GE_PWRAP_N, AS, F, F, sincos) __GE_N(__GE_PWRAP_N, AS, F, F, fract)                                   \
  __GE_N(__GE_PWRAP_N, AS, F, int, lgamma_r) __GE_N(__GE_PWRAP2_N, AS, F, int, remquo)
__GE_AS_EXTRA(__GE_PWRAP_AS, float)
__GE_AS_EXTRA(__GE_PWRAP_AS, double)
#ifdef cl_khr_fp16
__GE_AS_EXTRA(__GE_PWRAP_AS, half)
#endif

/* ========================================================================= */
/* Fonctions communes                                                         */
/* ========================================================================= */
#define __GE_COMMON_N(N, F, I, U, B)                                                                        \
  __GE_C F##N clamp(F##N x, F##N lo, F##N hi) { return fmin(fmax(x, lo), hi); }                             \
  __GE_C F##N degrees(F##N r) { return r * (F##N)57.295779513082320876798154814105; }                       \
  __GE_C F##N radians(F##N d) { return d * (F##N)0.017453292519943295769236907684886; }                     \
  __GE_C F##N max(F##N x, F##N y) { return fmax(x, y); }                                                     \
  __GE_C F##N min(F##N x, F##N y) { return fmin(x, y); }                                                     \
  __GE_C F##N mix(F##N x, F##N y, F##N a) { return x + (y - x) * a; }                                       \
  __GE_C F##N step(F##N e, F##N x) { return x < e ? (F##N)0 : (F##N)1; }                                    \
  __GE_C F##N smoothstep(F##N e0, F##N e1, F##N x) {                                                         \
    F##N t = clamp((x - e0) / (e1 - e0), (F##N)0, (F##N)1);                                                  \
    return t * t * ((F##N)3 - (F##N)2 * t);                                                                  \
  }                                                                                                          \
  __GE_C F##N sign(F##N x) {                                                                                 \
    return x > (F##N)0 ? (F##N)1 : (x < (F##N)0 ? (F##N)-1 : (x != x ? (F##N)0 : x));                       \
  }
#define __GE_COMMON(F, I, U, B, ...) __GE_N(__GE_COMMON_N, F, I, U, B)
__GE_FAM_FLT(__GE_COMMON, 0)
#define __GE_COMMONV_N(N, F)                                                                                \
  __GE_C F##N clamp(F##N x, F lo, F hi) { return clamp(x, (F##N)lo, (F##N)hi); }                            \
  __GE_C F##N max(F##N x, F y) { return fmax(x, (F##N)y); }                                                 \
  __GE_C F##N min(F##N x, F y) { return fmin(x, (F##N)y); }                                                 \
  __GE_C F##N mix(F##N x, F##N y, F a) { return mix(x, y, (F##N)a); }                                       \
  __GE_C F##N step(F e, F##N x) { return step((F##N)e, x); }                                                \
  __GE_C F##N smoothstep(F e0, F e1, F##N x) { return smoothstep((F##N)e0, (F##N)e1, x); }
#define __GE_COMMONV(F, I, U, B, ...) __GE_NV(__GE_COMMONV_N, F)
__GE_FAM_FLT(__GE_COMMONV, 0)

/* ========================================================================= */
/* Fonctions relationnelles                                                   */
/* ========================================================================= */
#define __GE_REL_N(N, F, I, U, B, FMIN)                                                                     \
  __GE_C I##N isequal(F##N x, F##N y) { return x == y; }                                                    \
  __GE_C I##N isnotequal(F##N x, F##N y) { return x != y; }                                                 \
  __GE_C I##N isgreater(F##N x, F##N y) { return x > y; }                                                   \
  __GE_C I##N isgreaterequal(F##N x, F##N y) { return x >= y; }                                             \
  __GE_C I##N isless(F##N x, F##N y) { return x < y; }                                                      \
  __GE_C I##N islessequal(F##N x, F##N y) { return x <= y; }                                                \
  __GE_C I##N islessgreater(F##N x, F##N y) { return (x < y) || (x > y); }                                  \
  __GE_C I##N isfinite(F##N x) { return fabs(x) < (F##N)INFINITY; }                                        \
  __GE_C I##N isinf(F##N x) { return fabs(x) == (F##N)INFINITY; }                                          \
  __GE_C I##N isnan(F##N x) { return x != x; }                                                              \
  __GE_C I##N isnormal(F##N x) { return (fabs(x) >= (F##N)FMIN) && (fabs(x) < (F##N)INFINITY); }          \
  __GE_C I##N isordered(F##N x, F##N y) { return (x == x) && (y == y); }                                    \
  __GE_C I##N isunordered(F##N x, F##N y) { return (x != x) || (y != y); }                                  \
  __GE_C I##N signbit(F##N x) { return __builtin_astype(x, I##N) < (I##N)0; }                               \
  __GE_C F##N bitselect(F##N a, F##N b, F##N c) {                                                           \
    return __builtin_astype((I##N)((__builtin_astype(a, I##N) & ~__builtin_astype(c, I##N)) |               \
                                   (__builtin_astype(b, I##N) & __builtin_astype(c, I##N))),                \
                            F##N);                                                                          \
  }
__GE_N(__GE_REL_N, float, int, uint, 32, FLT_MIN)
__GE_N(__GE_REL_N, double, long, ulong, 64, DBL_MIN)
#ifdef cl_khr_fp16
__GE_N(__GE_REL_N, half, short, ushort, 16, HALF_MIN)
#endif

/* any / all (types entiers signés) */
#define __GE_ANYALL_N(N, S)                                                         \
  __GE_C int any(S##N x) { return __builtin_reduce_or(x < (S##N)0) != 0; }          \
  __GE_C int all(S##N x) { return __builtin_reduce_and(x < (S##N)0) != 0; }
#define __GE_ANYALL(S)                                                              \
  __GE_C int any(S x) { return x < 0; }                                             \
  __GE_C int all(S x) { return x < 0; }                                             \
  __GE_NV(__GE_ANYALL_N, S)
__GE_ANYALL(char) __GE_ANYALL(short) __GE_ANYALL(int) __GE_ANYALL(long)

/* select : MSB de c pour les vecteurs, c != 0 pour les scalaires */
#define __GE_SELECT_V(N, T, I, U)                                                                   \
  __GE_C T##N select(T##N a, T##N b, I##N c) { return c < (I##N)0 ? b : a; }                       \
  __GE_C T##N select(T##N a, T##N b, U##N c) { return __builtin_astype(c, I##N) < (I##N)0 ? b : a; }
#define __GE_SELECT(T, I, U)                                                                        \
  __GE_C T select(T a, T b, I c) { return c ? b : a; }                                              \
  __GE_C T select(T a, T b, U c) { return c ? b : a; }                                              \
  __GE_NV(__GE_SELECT_V, T, I, U)
__GE_SELECT(char, char, uchar) __GE_SELECT(uchar, char, uchar) __GE_SELECT(short, short, ushort)
__GE_SELECT(ushort, short, ushort) __GE_SELECT(int, int, uint) __GE_SELECT(uint, int, uint)
__GE_SELECT(long, long, ulong) __GE_SELECT(ulong, long, ulong) __GE_SELECT(float, int, uint)
__GE_SELECT(double, long, ulong)
#ifdef cl_khr_fp16
__GE_SELECT(half, short, ushort)
#endif

/* ========================================================================= */
/* Fonctions géométriques                                                     */
/* ========================================================================= */
#define __GE_GEO(F)                                                                                       \
  __GE_C F dot(F a, F b) { return a * b; }                                                                \
  __GE_C F dot(F##2 a, F##2 b) { return a.x * b.x + a.y * b.y; }                                          \
  __GE_C F dot(F##3 a, F##3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }                              \
  __GE_C F dot(F##4 a, F##4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }                  \
  __GE_C F##3 cross(F##3 a, F##3 b) {                                                                     \
    return (F##3)(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);                   \
  }                                                                                                       \
  __GE_C F##4 cross(F##4 a, F##4 b) {                                                                     \
    return (F##4)(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x, (F)0);             \
  }
#define __GE_GEO_N(N, F)                                                                                  \
  __GE_C F length(F##N p) {                                                                               \
    F l = sqrt(dot(p, p));                                                                                \
    if (l == (F)INFINITY || (l < (F)0x1p-60 && l > (F)0)) { /* débordement : mise à l'échelle */          \
      F##N a = fabs(p);                                                                                   \
      F m = a.s0;                                                                                         \
      __GE_MAXEL_##N(m, a)                                                                                \
      if (m == (F)0 || m == (F)INFINITY) return m;                                                        \
      F##N q = p / m;                                                                                     \
      l = m * sqrt(dot(q, q));                                                                            \
    }                                                                                                     \
    return l;                                                                                             \
  }                                                                                                       \
  __GE_C F distance(F##N a, F##N b) { return length(a - b); }                                            \
  __GE_C F##N normalize(F##N p) {                                                                         \
    F l = length(p);                                                                                      \
    if (l == (F)0) return p;                                                                              \
    if (l == (F)INFINITY) {                                                                               \
      F##N q = copysign(isinf(p) ? (F##N)1 : (F##N)0, p);                                                 \
      return q / sqrt(dot(q, q));                                                                         \
    }                                                                                                     \
    return p / l;                                                                                         \
  }                                                                                                       \
  __GE_C F fast_length(F##N p) { return length(p); }                                                     \
  __GE_C F fast_distance(F##N a, F##N b) { return length(a - b); }                                       \
  __GE_C F##N fast_normalize(F##N p) { return normalize(p); }
#define __GE_MAXEL_(m, a)
#define __GE_MAXEL_2(m, a) m = fmax(m, a.s1);
#define __GE_MAXEL_3(m, a) m = fmax(fmax(m, a.s1), a.s2);
#define __GE_MAXEL_4(m, a) m = fmax(fmax(m, a.s1), fmax(a.s2, a.s3));
#define __GE_GEO_ALL(F)                                                                                   \
  __GE_GEO(F)                                                                                             \
  __GE_C F length(F p) { return fabs(p); }                                                                \
  __GE_C F distance(F a, F b) { return fabs(a - b); }                                                     \
  __GE_C F normalize(F p) { return p == (F)0 ? p : (p != p ? p : copysign((F)1, p)); }                    \
  __GE_C F fast_length(F p) { return fabs(p); }                                                           \
  __GE_C F fast_distance(F a, F b) { return fabs(a - b); }                                                \
  __GE_C F fast_normalize(F p) { return normalize(p); }                                                   \
  __GE_GEO_N(2, F) __GE_GEO_N(3, F) __GE_GEO_N(4, F)
__GE_GEO_ALL(float)
__GE_GEO_ALL(double)
#ifdef cl_khr_fp16
__GE_GEO_ALL(half)
#endif

/* ========================================================================= */
/* Fonctions entières                                                         */
/* ========================================================================= */
#define __GE_INT_N(N, S, U, B)                                                                                \
  __GE_C U##N abs_diff(S##N x, S##N y) {                                                                      \
    U##N ux = __builtin_astype(x, U##N), uy = __builtin_astype(y, U##N);                                      \
    return x > y ? (U##N)(ux - uy) : (U##N)(uy - ux);                                                         \
  }                                                                                                           \
  __GE_C S##N add_sat(S##N x, S##N y) { return __builtin_elementwise_add_sat(x, y); }                         \
  __GE_C S##N sub_sat(S##N x, S##N y) { return __builtin_elementwise_sub_sat(x, y); }                         \
  __GE_C S##N hadd(S##N x, S##N y) { return (S##N)((x >> (S##N)1) + (y >> (S##N)1) + (x & y & (S##N)1)); }    \
  __GE_C S##N rhadd(S##N x, S##N y) { return (S##N)((x >> (S##N)1) + (y >> (S##N)1) + ((x | y) & (S##N)1)); } \
  __GE_C S##N max(S##N x, S##N y) { return __builtin_elementwise_max(x, y); }                                 \
  __GE_C S##N min(S##N x, S##N y) { return __builtin_elementwise_min(x, y); }                                 \
  __GE_C S##N clamp(S##N x, S##N lo, S##N hi) { return min(max(x, lo), hi); }                                \
  __GE_C S##N popcount(S##N x) { return __builtin_elementwise_popcount(x); }                                  \
  __GE_C S##N mad_hi(S##N a, S##N b, S##N c) { return mul_hi(a, b) + c; }                                    \
  __GE_C S##N rotate(S##N v, S##N i) {                                                                        \
    U##N u = __builtin_astype(v, U##N);                                                                       \
    U##N s = __builtin_astype(i, U##N) & (U##N)(B - 1);                                                       \
    return __builtin_astype((U##N)((u << s) | (u >> (((U##N)B - s) & (U##N)(B - 1)))), S##N);                \
  }
#define __GE_INTV_N(N, S)                                                                         \
  __GE_C S##N max(S##N x, S y) { return max(x, (S##N)y); }                                        \
  __GE_C S##N min(S##N x, S y) { return min(x, (S##N)y); }                                        \
  __GE_C S##N clamp(S##N x, S lo, S hi) { return clamp(x, (S##N)lo, (S##N)hi); }

/* Fonctions scalaires de base (développées ensuite vers les vecteurs) */
__GE_C char mul_hi(char a, char b) { return (char)(((int)a * (int)b) >> 8); }
__GE_C uchar mul_hi(uchar a, uchar b) { return (uchar)(((uint)a * (uint)b) >> 8); }
__GE_C short mul_hi(short a, short b) { return (short)(((int)a * (int)b) >> 16); }
__GE_C ushort mul_hi(ushort a, ushort b) { return (ushort)(((uint)a * (uint)b) >> 16); }
__GE_C int mul_hi(int a, int b) { return __nvvm_mulhi_i(a, b); }
__GE_C uint mul_hi(uint a, uint b) { return __nvvm_mulhi_ui(a, b); }
__GE_C long mul_hi(long a, long b) { return __nvvm_mulhi_ll(a, b); }
__GE_C ulong mul_hi(ulong a, ulong b) { return __nvvm_mulhi_ull(a, b); }
#define __GE_CLZ(S, U, B, X)                                                              \
  __GE_C S clz(S x) { return (S)__builtin_clzg((U)x, (int)B); }                          \
  __GE_C S ctz(S x) { return (S)__builtin_ctzg((U)x, (int)B); }
__GE_FAM_INT(__GE_CLZ, 0)
__GE_C char mad_sat(char a, char b, char c) { int v = (int)a * b + c; return (char)(v < -128 ? -128 : v > 127 ? 127 : v); }
__GE_C uchar mad_sat(uchar a, uchar b, uchar c) { uint v = (uint)a * b + c; return (uchar)(v > 255 ? 255 : v); }
__GE_C short mad_sat(short a, short b, short c) { int v = (int)a * b + c; return (short)(v < -32768 ? -32768 : v > 32767 ? 32767 : v); }
__GE_C ushort mad_sat(ushort a, ushort b, ushort c) { uint v = (uint)a * b + c; return (ushort)(v > 65535 ? 65535 : v); }
__GE_C int mad_sat(int a, int b, int c) { long v = (long)a * b + c; return (int)(v < INT_MIN ? INT_MIN : v > INT_MAX ? INT_MAX : v); }
__GE_C uint mad_sat(uint a, uint b, uint c) { ulong v = (ulong)a * b + c; return (uint)(v > UINT_MAX ? UINT_MAX : v); }
__GE_C long mad_sat(long a, long b, long c) {
  /* produit sur 128 bits (hi:lo) + c avec retenue, puis saturation */
  ulong lo = (ulong)a * (ulong)b;
  long hi = __nvvm_mulhi_ll(a, b);
  ulong lo2 = lo + (ulong)c;
  hi += (long)(lo2 < lo) + (c < 0 ? -1 : 0);
  if (hi != ((long)lo2 >> 63)) return hi < 0 ? LONG_MIN : LONG_MAX;
  return (long)lo2;
}
__GE_C ulong mad_sat(ulong a, ulong b, ulong c) {
  ulong lo = a * b;
  ulong hi = __nvvm_mulhi_ull(a, b);
  ulong lo2 = lo + c;
  if (hi != 0 || lo2 < lo) return ULONG_MAX;
  return lo2;
}
__GE_C int mul24(int a, int b) { return a * b; }
__GE_C uint mul24(uint a, uint b) { return a * b; }
__GE_C int mad24(int a, int b, int c) { return a * b + c; }
__GE_C uint mad24(uint a, uint b, uint c) { return a * b + c; }
__GE_VEC2(int, int, int, mul24) __GE_VEC2(uint, uint, uint, mul24)
__GE_VEC3(int, int, mad24) __GE_VEC3(uint, uint, mad24)
#define __GE_INTEXP(S, U, B, X)                                                           \
  __GE_VEC2(S, S, S, mul_hi) __GE_VEC1(S, S, clz) __GE_VEC1(S, S, ctz) __GE_VEC3(S, S, mad_sat)
__GE_FAM_INT(__GE_INTEXP, 0)
#define __GE_INTALL(S, U, B, X) __GE_N(__GE_INT_N, S, U, B) __GE_NV(__GE_INTV_N, S)
__GE_FAM_INT(__GE_INTALL, 0)

/* abs : résultat non signé */
#define __GE_ABS_N(N, S, U)                                                                                  \
  __GE_C U##N abs(S##N x) { return __builtin_astype(__builtin_elementwise_abs(x), U##N); }                   \
  __GE_C U##N abs(U##N x) { return x; }
__GE_N(__GE_ABS_N, char, uchar) __GE_N(__GE_ABS_N, short, ushort) __GE_N(__GE_ABS_N, int, uint)
__GE_N(__GE_ABS_N, long, ulong)

/* upsample */
#define __GE_UPS(H, L, W, B)                                                                       \
  __GE_C W upsample(H hi, L lo) { return ((W)hi << B) | (W)lo; }                                   \
  __GE_VEC2(W, H, L, upsample)
__GE_UPS(char, uchar, short, 8) __GE_UPS(uchar, uchar, ushort, 8) __GE_UPS(short, ushort, int, 16)
__GE_UPS(ushort, ushort, uint, 16) __GE_UPS(int, uint, long, 32) __GE_UPS(uint, uint, ulong, 32)

/* bitselect (entiers) */
#define __GE_BITSEL_N(N, S) __GE_C S##N bitselect(S##N a, S##N b, S##N c) { return (a & ~c) | (b & c); }
#define __GE_BITSEL(S, U, B, X) __GE_N(__GE_BITSEL_N, S)
__GE_FAM_INT(__GE_BITSEL, 0)

/* ========================================================================= */
/* Conversions                                                                */
/* ========================================================================= */
/* Conversion par défaut (arrondi vers zéro pour flottant -> entier, au plus
 * proche sinon) : __builtin_convertvector / transtypage C. */
#define __GE_CONV_DEF(D)                                                                                     \
  __GE_C D convert_##D(char x) { return (D)x; }                                                              \
  __GE_C D convert_##D(uchar x) { return (D)x; }                                                             \
  __GE_C D convert_##D(short x) { return (D)x; }                                                             \
  __GE_C D convert_##D(ushort x) { return (D)x; }                                                            \
  __GE_C D convert_##D(int x) { return (D)x; }                                                               \
  __GE_C D convert_##D(uint x) { return (D)x; }                                                              \
  __GE_C D convert_##D(long x) { return (D)x; }                                                              \
  __GE_C D convert_##D(ulong x) { return (D)x; }                                                             \
  __GE_C D convert_##D(float x) { return (D)x; }                                                             \
  __GE_C D convert_##D(double x) { return (D)x; }                                                            \
  __GE_CONV_DEF_HALF(D)
#ifdef cl_khr_fp16
#define __GE_CONV_DEF_HALF(D) __GE_C D convert_##D(half x) { return (D)x; }
#else
#define __GE_CONV_DEF_HALF(D)
#endif
#define __GE_CONV_DEFV_ONE(N, D, S) __GE_C D##N convert_##D##N(S##N x) { return __builtin_convertvector(x, D##N); }
#define __GE_CONV_DEFV(N, D)                                                                                 \
  __GE_CONV_DEFV_ONE(N, D, char) __GE_CONV_DEFV_ONE(N, D, uchar) __GE_CONV_DEFV_ONE(N, D, short)             \
  __GE_CONV_DEFV_ONE(N, D, ushort) __GE_CONV_DEFV_ONE(N, D, int) __GE_CONV_DEFV_ONE(N, D, uint)              \
  __GE_CONV_DEFV_ONE(N, D, long) __GE_CONV_DEFV_ONE(N, D, ulong) __GE_CONV_DEFV_ONE(N, D, float)             \
  __GE_CONV_DEFV_ONE(N, D, double) __GE_CONV_DEFV_HALF(N, D)
#ifdef cl_khr_fp16
#define __GE_CONV_DEFV_HALF(N, D) __GE_CONV_DEFV_ONE(N, D, half)
#else
#define __GE_CONV_DEFV_HALF(N, D)
#endif
#define __GE_CONV_DEF_ALL(D) __GE_CONV_DEF(D) __GE_NV(__GE_CONV_DEFV, D)
__GE_CONV_DEF_ALL(char) __GE_CONV_DEF_ALL(uchar) __GE_CONV_DEF_ALL(short) __GE_CONV_DEF_ALL(ushort)
__GE_CONV_DEF_ALL(int) __GE_CONV_DEF_ALL(uint) __GE_CONV_DEF_ALL(long) __GE_CONV_DEF_ALL(ulong)
__GE_CONV_DEF_ALL(float) __GE_CONV_DEF_ALL(double)
#ifdef cl_khr_fp16
__GE_CONV_DEF_ALL(half)
#endif

/* Arrondis explicites : modes 0 = rte, 1 = rtz, 2 = rtp, 3 = rtn */
__GE_P float __ge_rnd_f(float x, int m) { return m == 0 ? rint(x) : m == 1 ? trunc(x) : m == 2 ? ceil(x) : floor(x); }
__GE_P double __ge_rnd_d(double x, int m) { return m == 0 ? rint(x) : m == 1 ? trunc(x) : m == 2 ? ceil(x) : floor(x); }
/* Ajuste un résultat arrondi au plus proche (r) vers le mode m, connaissant
 * le signe de l'erreur cmp = signe(r - exact) (-1, 0, 1). */
__GE_P float __ge_adj_f(float r, int cmp, int m) {
  if (cmp == 0 || m == 0) return r;
  if (m == 1) return (cmp > 0) == (r > 0.0f) ? nextafter(r, 0.0f) : r;
  if (m == 2) return cmp < 0 ? nextafter(r, INFINITY) : r;
  return cmp > 0 ? nextafter(r, -INFINITY) : r;
}
__GE_P double __ge_adj_d(double r, int cmp, int m) {
  if (cmp == 0 || m == 0) return r;
  if (m == 1) return (cmp > 0) == (r > 0.0) ? nextafter(r, 0.0) : r;
  if (m == 2) return cmp < 0 ? nextafter(r, (double)INFINITY) : r;
  return cmp > 0 ? nextafter(r, -(double)INFINITY) : r;
}
/* entier 64 bits -> float/double avec mode d'arrondi */
__GE_P float __ge_l2f(long x, int m) {
  float r = (float)x;
  int c = (r >= 0x1p63f) ? 1 : ((long)r > x) - ((long)r < x);
  return __ge_adj_f(r, c, m);
}
__GE_P float __ge_ul2f(ulong x, int m) {
  float r = (float)x;
  int c = (r >= 0x1p64f) ? 1 : ((ulong)r > x) - ((ulong)r < x);
  return __ge_adj_f(r, c, m);
}
__GE_P double __ge_l2d(long x, int m) {
  double r = (double)x;
  int c = (r >= 0x1p63) ? 1 : ((long)r > x) - ((long)r < x);
  return __ge_adj_d(r, c, m);
}
__GE_P double __ge_ul2d(ulong x, int m) {
  double r = (double)x;
  int c = (r >= 0x1p64) ? 1 : ((ulong)r > x) - ((ulong)r < x);
  return __ge_adj_d(r, c, m);
}
__GE_P float __ge_d2f(double x, int m) {
  float r = (float)x;
  if (r != r) return r;
  int c = ((double)r > x) - ((double)r < x);
  return __ge_adj_f(r, c, m);
}
/* flottant -> entier saturé (NaN -> 0) */
#define __GE_F2I_SAT(D, LO, HI, HIP1, FT)                                                        \
  __GE_P D __ge_sat_##D##_##FT(FT r) {                                                            \
    if (r != r) return (D)0;                                                                      \
    if (r < (FT)(LO)) return (D)(LO);                                                             \
    if (r >= (FT)(HIP1)) return (D)(HI);                                                          \
    return (D)r;                                                                                  \
  }
#define __GE_F2I_SAT2(D, LO, HI, HIP1) __GE_F2I_SAT(D, LO, HI, HIP1, float) __GE_F2I_SAT(D, LO, HI, HIP1, double)
__GE_F2I_SAT2(char, -128, 127, 128.0) __GE_F2I_SAT2(uchar, 0, 255, 256.0)
__GE_F2I_SAT2(short, -32768, 32767, 32768.0) __GE_F2I_SAT2(ushort, 0, 65535, 65536.0)
__GE_F2I_SAT2(int, INT_MIN, INT_MAX, 0x1p31) __GE_F2I_SAT2(uint, 0, UINT_MAX, 0x1p32)
__GE_F2I_SAT2(long, LONG_MIN, LONG_MAX, 0x1p63) __GE_F2I_SAT2(ulong, 0, ULONG_MAX, 0x1p64)
/* entier -> entier saturé */
#define __GE_I2I_SAT(D, LO, HI)                                                                               \
  __GE_P D __ge_isat_##D##_l(long v) {                                                                        \
    if (v < (long)(LO)) return (D)(LO);                                                                       \
    if (v >= 0 && (ulong)v > (ulong)(HI)) return (D)(HI);                                                     \
    return (D)v;                                                                                              \
  }                                                                                                           \
  __GE_P D __ge_isat_##D##_ul(ulong v) { return v > (ulong)(HI) ? (D)(HI) : (D)v; }
__GE_I2I_SAT(char, -128, 127) __GE_I2I_SAT(uchar, 0, 255) __GE_I2I_SAT(short, -32768, 32767)
__GE_I2I_SAT(ushort, 0, 65535) __GE_I2I_SAT(int, INT_MIN, INT_MAX) __GE_I2I_SAT(uint, 0, UINT_MAX)
__GE_I2I_SAT(long, LONG_MIN, LONG_MAX) __GE_I2I_SAT(ulong, 0, ULONG_MAX)

/* Conversions scalaires avec suffixes : CV(D, SUF, S, EXPR) où EXPR utilise x */
#define __GE_CV(D, SUF, S, EXPR) __GE_C D convert_##D##SUF(S x) { return EXPR; }
/* Destination entière D, modes m (0..3) */
#define __GE_CVI_FROM_INT(D, SUF, m, sat)                                                                     \
  __GE_CV(D, SUF, char, sat ? __ge_isat_##D##_l(x) : (D)x)                                                    \
  __GE_CV(D, SUF, short, sat ? __ge_isat_##D##_l(x) : (D)x)                                                   \
  __GE_CV(D, SUF, int, sat ? __ge_isat_##D##_l(x) : (D)x)                                                     \
  __GE_CV(D, SUF, long, sat ? __ge_isat_##D##_l(x) : (D)x)                                                    \
  __GE_CV(D, SUF, uchar, sat ? __ge_isat_##D##_ul(x) : (D)x)                                                  \
  __GE_CV(D, SUF, ushort, sat ? __ge_isat_##D##_ul(x) : (D)x)                                                 \
  __GE_CV(D, SUF, uint, sat ? __ge_isat_##D##_ul(x) : (D)x)                                                   \
  __GE_CV(D, SUF, ulong, sat ? __ge_isat_##D##_ul(x) : (D)x)                                                  \
  __GE_CV(D, SUF, float, sat ? __ge_sat_##D##_float(__ge_rnd_f(x, m)) : (D)__ge_rnd_f(x, m))                   \
  __GE_CV(D, SUF, double, sat ? __ge_sat_##D##_double(__ge_rnd_d(x, m)) : (D)__ge_rnd_d(x, m))                 \
  __GE_CVI_FROM_HALF(D, SUF, m, sat)
#ifdef cl_khr_fp16
#define __GE_CVI_FROM_HALF(D, SUF, m, sat) \
  __GE_CV(D, SUF, half, sat ? __ge_sat_##D##_float(__ge_rnd_f((float)x, m)) : (D)__ge_rnd_f((float)x, m))
#else
#define __GE_CVI_FROM_HALF(D, SUF, m, sat)
#endif
/* Destination float */
#define __GE_CVF(SUF, m)                                                                                      \
  __GE_CV(float, SUF, char, (float)x) __GE_CV(float, SUF, uchar, (float)x)                                    \
  __GE_CV(float, SUF, short, (float)x) __GE_CV(float, SUF, ushort, (float)x)                                  \
  __GE_CV(float, SUF, int, __ge_l2f((long)x, m)) __GE_CV(float, SUF, uint, __ge_l2f((long)x, m))              \
  __GE_CV(float, SUF, long, __ge_l2f(x, m)) __GE_CV(float, SUF, ulong, __ge_ul2f(x, m))                       \
  __GE_CV(float, SUF, float, x) __GE_CV(float, SUF, double, __ge_d2f(x, m)) __GE_CVF_HALF(SUF, m)
#define __GE_CVD(SUF, m)                                                                                      \
  __GE_CV(double, SUF, char, (double)x) __GE_CV(double, SUF, uchar, (double)x)                                \
  __GE_CV(double, SUF, short, (double)x) __GE_CV(double, SUF, ushort, (double)x)                              \
  __GE_CV(double, SUF, int, (double)x) __GE_CV(double, SUF, uint, (double)x)                                  \
  __GE_CV(double, SUF, long, __ge_l2d(x, m)) __GE_CV(double, SUF, ulong, __ge_ul2d(x, m))                     \
  __GE_CV(double, SUF, float, (double)x) __GE_CV(double, SUF, double, x) __GE_CVD_HALF(SUF, m)
#ifdef cl_khr_fp16
#define __GE_CVF_HALF(SUF, m) __GE_CV(float, SUF, half, (float)x)
#define __GE_CVD_HALF(SUF, m) __GE_CV(double, SUF, half, (double)x)
#else
#define __GE_CVF_HALF(SUF, m)
#define __GE_CVD_HALF(SUF, m)
#endif

/* Développement vectoriel d'une conversion à suffixe */
#define __GE_CVV_N(D, SUF, S)                                                                                         \
  __GE_C D##2 convert_##D##2##SUF(S##2 x) { return (D##2)(convert_##D##SUF(x.s0), convert_##D##SUF(x.s1)); }          \
  __GE_C D##3 convert_##D##3##SUF(S##3 x) {                                                                           \
    return (D##3)(convert_##D##SUF(x.s0), convert_##D##SUF(x.s1), convert_##D##SUF(x.s2));                            \
  }                                                                                                                   \
  __GE_C D##4 convert_##D##4##SUF(S##4 x) {                                                                           \
    return (D##4)(convert_##D##SUF(x.s0), convert_##D##SUF(x.s1), convert_##D##SUF(x.s2), convert_##D##SUF(x.s3));    \
  }                                                                                                                   \
  __GE_C D##8 convert_##D##8##SUF(S##8 x) { return (D##8)(convert_##D##4##SUF(x.lo), convert_##D##4##SUF(x.hi)); }    \
  __GE_C D##16 convert_##D##16##SUF(S##16 x) { return (D##16)(convert_##D##8##SUF(x.lo), convert_##D##8##SUF(x.hi)); }
#define __GE_CVV(D, SUF)                                                                                      \
  __GE_CVV_N(D, SUF, char) __GE_CVV_N(D, SUF, uchar) __GE_CVV_N(D, SUF, short) __GE_CVV_N(D, SUF, ushort)    \
  __GE_CVV_N(D, SUF, int) __GE_CVV_N(D, SUF, uint) __GE_CVV_N(D, SUF, long) __GE_CVV_N(D, SUF, ulong)        \
  __GE_CVV_N(D, SUF, float) __GE_CVV_N(D, SUF, double) __GE_CVV_HALF(D, SUF)
#ifdef cl_khr_fp16
#define __GE_CVV_HALF(D, SUF) __GE_CVV_N(D, SUF, half)
#else
#define __GE_CVV_HALF(D, SUF)
#endif

#define __GE_CVI_ALL(D)                                                                                  \
  __GE_CVI_FROM_INT(D, _rte, 0, 0) __GE_CVI_FROM_INT(D, _rtz, 1, 0) __GE_CVI_FROM_INT(D, _rtp, 2, 0)     \
  __GE_CVI_FROM_INT(D, _rtn, 3, 0) __GE_CVI_FROM_INT(D, _sat, 1, 1) __GE_CVI_FROM_INT(D, _sat_rte, 0, 1)  \
  __GE_CVI_FROM_INT(D, _sat_rtz, 1, 1) __GE_CVI_FROM_INT(D, _sat_rtp, 2, 1)                              \
  __GE_CVI_FROM_INT(D, _sat_rtn, 3, 1)                                                                   \
  __GE_CVV(D, _rte) __GE_CVV(D, _rtz) __GE_CVV(D, _rtp) __GE_CVV(D, _rtn) __GE_CVV(D, _sat)              \
  __GE_CVV(D, _sat_rte) __GE_CVV(D, _sat_rtz) __GE_CVV(D, _sat_rtp) __GE_CVV(D, _sat_rtn)
__GE_CVI_ALL(char) __GE_CVI_ALL(uchar) __GE_CVI_ALL(short) __GE_CVI_ALL(ushort)
__GE_CVI_ALL(int) __GE_CVI_ALL(uint) __GE_CVI_ALL(long) __GE_CVI_ALL(ulong)
__GE_CVF(_rte, 0) __GE_CVF(_rtz, 1) __GE_CVF(_rtp, 2) __GE_CVF(_rtn, 3)
__GE_CVD(_rte, 0) __GE_CVD(_rtz, 1) __GE_CVD(_rtp, 2) __GE_CVD(_rtn, 3)
__GE_CVV(float, _rte) __GE_CVV(float, _rtz) __GE_CVV(float, _rtp) __GE_CVV(float, _rtn)
__GE_CVV(double, _rte) __GE_CVV(double, _rtz) __GE_CVV(double, _rtp) __GE_CVV(double, _rtn)
#ifdef cl_khr_fp16
#define __GE_CVH(SUF, m)                                                                                      \
  __GE_CV(half, SUF, char, (half)convert_float##SUF(x)) __GE_CV(half, SUF, uchar, (half)convert_float##SUF(x)) \
  __GE_CV(half, SUF, short, (half)convert_float##SUF(x)) __GE_CV(half, SUF, ushort, (half)convert_float##SUF(x)) \
  __GE_CV(half, SUF, int, (half)convert_float##SUF(x)) __GE_CV(half, SUF, uint, (half)convert_float##SUF(x))   \
  __GE_CV(half, SUF, long, (half)convert_float##SUF(x)) __GE_CV(half, SUF, ulong, (half)convert_float##SUF(x)) \
  __GE_CV(half, SUF, float, (half)x) __GE_CV(half, SUF, double, (half)x) __GE_CV(half, SUF, half, x)
__GE_CVH(_rte, 0) __GE_CVH(_rtz, 1) __GE_CVH(_rtp, 2) __GE_CVH(_rtn, 3)
__GE_CVV(half, _rte) __GE_CVV(half, _rtz) __GE_CVV(half, _rtp) __GE_CVV(half, _rtn)
#endif

/* ========================================================================= */
/* Chargements / rangements vectoriels                                        */
/* ========================================================================= */
#define __GE_VLOAD_AS(AS, T)                                                                                 \
  __GE_F T##2 vload2(size_t o, const AS T* p) { p += o * 2; return (T##2)(p[0], p[1]); }                    \
  __GE_F T##3 vload3(size_t o, const AS T* p) { p += o * 3; return (T##3)(p[0], p[1], p[2]); }              \
  __GE_F T##4 vload4(size_t o, const AS T* p) { p += o * 4; return (T##4)(p[0], p[1], p[2], p[3]); }        \
  __GE_F T##8 vload8(size_t o, const AS T* p) { p += o * 8; return (T##8)(vload4(0, p), vload4(1, p)); }    \
  __GE_F T##16 vload16(size_t o, const AS T* p) { p += o * 16; return (T##16)(vload8(0, p), vload8(1, p)); }
#define __GE_VSTORE_AS(AS, T)                                                                                \
  __GE_F void vstore2(T##2 v, size_t o, AS T* p) { p += o * 2; p[0] = v.s0; p[1] = v.s1; }                  \
  __GE_F void vstore3(T##3 v, size_t o, AS T* p) { p += o * 3; p[0] = v.s0; p[1] = v.s1; p[2] = v.s2; }     \
  __GE_F void vstore4(T##4 v, size_t o, AS T* p) { p += o * 4; p[0] = v.s0; p[1] = v.s1; p[2] = v.s2; p[3] = v.s3; } \
  __GE_F void vstore8(T##8 v, size_t o, AS T* p) { p += o * 8; vstore4(v.lo, 0, p); vstore4(v.hi, 1, p); }  \
  __GE_F void vstore16(T##16 v, size_t o, AS T* p) { p += o * 16; vstore8(v.lo, 0, p); vstore8(v.hi, 1, p); }
#define __GE_VLS(T) __GE_AS_RO(__GE_VLOAD_AS, T) __GE_AS_RW(__GE_VSTORE_AS, T)
__GE_VLS(char) __GE_VLS(uchar) __GE_VLS(short) __GE_VLS(ushort) __GE_VLS(int) __GE_VLS(uint)
__GE_VLS(long) __GE_VLS(ulong) __GE_VLS(float) __GE_VLS(double)
#ifdef cl_khr_fp16
__GE_VLS(half)
#endif

/* Demi-précision (stockage) : conversions logicielles exactes */
__GE_P float __ge_h2f(ushort h) {
  uint s = (uint)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
  if (e == 0) {
    float f = (float)m * 0x1p-24f;
    return s ? -f : f;
  }
  if (e == 31) return as_float(s | 0x7f800000u | (m << 13));
  return as_float(s | ((e + 112u) << 23) | (m << 13));
}
/* double -> half, mode 0 = rte, 1 = rtz, 2 = rtp, 3 = rtn */
__GE_P ushort __ge_d2h(double x, int mode) {
  ulong b = as_ulong(x);
  ushort sign = (ushort)((b >> 48) & 0x8000u);
  ulong mag = b & 0x7fffffffffffffffUL;
  if (mag > 0x7ff0000000000000UL) return (ushort)(sign | 0x7e00u);
  if (mag == 0x7ff0000000000000UL) return (ushort)(sign | 0x7c00u); /* infini : exact */
  ushort bits;
  if (mag >= 0x40f0000000000000UL) { /* >= 65536 : débordement */
    bits = 0x7c00u;
  } else {
    int e = (int)(mag >> 52) - 1023;
    ulong m = (mag & 0xfffffffffffffUL) | (e > -1023 ? 0x10000000000000UL : 0);
    if (e == -1023) e = -1022;
    int shift = e >= -14 ? 42 : 28 - e;
    ulong q = shift >= 64 ? 0 : m >> shift;
    ulong rem = shift >= 64 ? m : m & ((1UL << shift) - 1);
    ulong halfw = shift >= 65 ? 0 : (1UL << (shift - 1));
    bits = (ushort)(e >= -14 ? ((ulong)(e + 14) << 10) + q : q);
    int up = 0;
    if (mode == 0) up = rem > halfw || (rem == halfw && rem != 0 && (q & 1));
    else if (mode == 2) up = !sign && rem != 0;
    else if (mode == 3) up = sign && rem != 0;
    bits = (ushort)(bits + up);
  }
  if (bits >= 0x7c00u) {
    int to_max = mode == 1 || (mode == 2 && sign) || (mode == 3 && !sign);
    bits = to_max ? 0x7bffu : 0x7c00u;
  }
  return (ushort)(sign | bits);
}

#define __GE_VHALF_LOAD_AS(AS, X)                                                                              \
  __GE_F float vload_half(size_t o, const AS half* p) { return __ge_h2f(((const AS ushort*)p)[o]); }         \
  __GE_F float2 vload_half2(size_t o, const AS half* p) { return (float2)(vload_half(2 * o, p), vload_half(2 * o + 1, p)); } \
  __GE_F float3 vload_half3(size_t o, const AS half* p) {                                                     \
    return (float3)(vload_half(3 * o, p), vload_half(3 * o + 1, p), vload_half(3 * o + 2, p));               \
  }                                                                                                           \
  __GE_F float4 vload_half4(size_t o, const AS half* p) { return (float4)(vload_half2(2 * o, p), vload_half2(2 * o + 1, p)); } \
  __GE_F float8 vload_half8(size_t o, const AS half* p) { return (float8)(vload_half4(2 * o, p), vload_half4(2 * o + 1, p)); } \
  __GE_F float16 vload_half16(size_t o, const AS half* p) { return (float16)(vload_half8(2 * o, p), vload_half8(2 * o + 1, p)); } \
  __GE_F float2 vloada_half2(size_t o, const AS half* p) { return vload_half2(o, p); }                        \
  __GE_F float3 vloada_half3(size_t o, const AS half* p) {                                                    \
    return (float3)(vload_half(4 * o, p), vload_half(4 * o + 1, p), vload_half(4 * o + 2, p));               \
  }                                                                                                           \
  __GE_F float4 vloada_half4(size_t o, const AS half* p) { return vload_half4(o, p); }                        \
  __GE_F float8 vloada_half8(size_t o, const AS half* p) { return vload_half8(o, p); }                        \
  __GE_F float16 vloada_half16(size_t o, const AS half* p) { return vload_half16(o, p); }
__GE_AS_RO(__GE_VHALF_LOAD_AS, 0)

#define __GE_VHALF_STORE_SUF(AS, SUF, MODE)                                                                       \
  __GE_F void vstore_half##SUF(float v, size_t o, AS half* p) { ((AS ushort*)p)[o] = __ge_d2h((double)v, MODE); } \
  __GE_F void vstore_half##SUF(double v, size_t o, AS half* p) { ((AS ushort*)p)[o] = __ge_d2h(v, MODE); }        \
  __GE_VHALF_STORE_VEC(AS, SUF, float) __GE_VHALF_STORE_VEC(AS, SUF, double)
#define __GE_VHALF_STORE_VEC(AS, SUF, F)                                                                          \
  __GE_F void vstore_half2##SUF(F##2 v, size_t o, AS half* p) { vstore_half##SUF(v.s0, 2 * o, p); vstore_half##SUF(v.s1, 2 * o + 1, p); } \
  __GE_F void vstore_half3##SUF(F##3 v, size_t o, AS half* p) {                                                   \
    vstore_half##SUF(v.s0, 3 * o, p); vstore_half##SUF(v.s1, 3 * o + 1, p); vstore_half##SUF(v.s2, 3 * o + 2, p); \
  }                                                                                                               \
  __GE_F void vstore_half4##SUF(F##4 v, size_t o, AS half* p) { vstore_half2##SUF(v.lo, 2 * o, p); vstore_half2##SUF(v.hi, 2 * o + 1, p); } \
  __GE_F void vstore_half8##SUF(F##8 v, size_t o, AS half* p) { vstore_half4##SUF(v.lo, 2 * o, p); vstore_half4##SUF(v.hi, 2 * o + 1, p); } \
  __GE_F void vstore_half16##SUF(F##16 v, size_t o, AS half* p) { vstore_half8##SUF(v.lo, 2 * o, p); vstore_half8##SUF(v.hi, 2 * o + 1, p); } \
  __GE_F void vstorea_half2##SUF(F##2 v, size_t o, AS half* p) { vstore_half2##SUF(v, o, p); }                   \
  __GE_F void vstorea_half3##SUF(F##3 v, size_t o, AS half* p) {                                                 \
    vstore_half##SUF(v.s0, 4 * o, p); vstore_half##SUF(v.s1, 4 * o + 1, p); vstore_half##SUF(v.s2, 4 * o + 2, p); \
  }                                                                                                               \
  __GE_F void vstorea_half4##SUF(F##4 v, size_t o, AS half* p) { vstore_half4##SUF(v, o, p); }                   \
  __GE_F void vstorea_half8##SUF(F##8 v, size_t o, AS half* p) { vstore_half8##SUF(v, o, p); }                   \
  __GE_F void vstorea_half16##SUF(F##16 v, size_t o, AS half* p) { vstore_half16##SUF(v, o, p); }
#define __GE_VHALF_STORE_AS(AS, X)                                                               \
  __GE_VHALF_STORE_SUF(AS, , 0) __GE_VHALF_STORE_SUF(AS, _rte, 0) __GE_VHALF_STORE_SUF(AS, _rtz, 1) \
  __GE_VHALF_STORE_SUF(AS, _rtp, 2) __GE_VHALF_STORE_SUF(AS, _rtn, 3)
__GE_AS_RW(__GE_VHALF_STORE_AS, 0)

/* ========================================================================= */
/* Mélanges (shuffle, shuffle2)                                               */
/* ========================================================================= */
#define __GE_SHUF_M(M, T, U, n)                                                                                     \
  __GE_F T##M shuffle(T##n x, U##M mask) {                                                                         \
    T##M r;                                                                                                        \
    for (int i = 0; i < M; i++) r[i] = x[mask[i] & (n - 1)];                                                       \
    return r;                                                                                                      \
  }                                                                                                                \
  __GE_F T##M shuffle2(T##n x, T##n y, U##M mask) {                                                                \
    T##M r;                                                                                                        \
    for (int i = 0; i < M; i++) {                                                                                  \
      uint k = (uint)(mask[i] & (2 * n - 1));                                                                      \
      r[i] = k < n ? x[k] : y[k - n];                                                                              \
    }                                                                                                              \
    return r;                                                                                                      \
  }
#define __GE_SHUF_N(T, U, n) __GE_SHUF_M(2, T, U, n) __GE_SHUF_M(4, T, U, n) __GE_SHUF_M(8, T, U, n) __GE_SHUF_M(16, T, U, n)
#define __GE_SHUF(T, U) __GE_SHUF_N(T, U, 2) __GE_SHUF_N(T, U, 4) __GE_SHUF_N(T, U, 8) __GE_SHUF_N(T, U, 16)
__GE_SHUF(char, uchar) __GE_SHUF(uchar, uchar) __GE_SHUF(short, ushort) __GE_SHUF(ushort, ushort)
__GE_SHUF(int, uint) __GE_SHUF(uint, uint) __GE_SHUF(long, ulong) __GE_SHUF(ulong, ulong)
__GE_SHUF(float, uint) __GE_SHUF(double, ulong)
#ifdef cl_khr_fp16
__GE_SHUF(half, ushort)
#endif

/* ========================================================================= */
/* Atomiques OpenCL 1.x (relaxed)                                             */
/* ========================================================================= */
#define __GE_ATOM1(AS, T, P)                                                                                 \
  __GE_F T P##_add(volatile AS T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }             \
  __GE_F T P##_sub(volatile AS T* p, T v) { return __atomic_fetch_sub(p, v, __ATOMIC_RELAXED); }             \
  __GE_F T P##_xchg(volatile AS T* p, T v) { return __atomic_exchange_n(p, v, __ATOMIC_RELAXED); }           \
  __GE_F T P##_inc(volatile AS T* p) { return __atomic_fetch_add(p, (T)1, __ATOMIC_RELAXED); }               \
  __GE_F T P##_dec(volatile AS T* p) { return __atomic_fetch_sub(p, (T)1, __ATOMIC_RELAXED); }               \
  __GE_F T P##_cmpxchg(volatile AS T* p, T cmp, T v) {                                                       \
    __atomic_compare_exchange_n(p, &cmp, v, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);                          \
    return cmp;                                                                                              \
  }                                                                                                          \
  __GE_F T P##_min(volatile AS T* p, T v) { return __atomic_fetch_min(p, v, __ATOMIC_RELAXED); }             \
  __GE_F T P##_max(volatile AS T* p, T v) { return __atomic_fetch_max(p, v, __ATOMIC_RELAXED); }             \
  __GE_F T P##_and(volatile AS T* p, T v) { return __atomic_fetch_and(p, v, __ATOMIC_RELAXED); }             \
  __GE_F T P##_or(volatile AS T* p, T v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }               \
  __GE_F T P##_xor(volatile AS T* p, T v) { return __atomic_fetch_xor(p, v, __ATOMIC_RELAXED); }
#define __GE_ATOM1_AS(AS, X)                                                                                 \
  __GE_ATOM1(AS, int, atomic) __GE_ATOM1(AS, uint, atomic) __GE_ATOM1(AS, int, atom)                         \
  __GE_ATOM1(AS, uint, atom) __GE_ATOM1(AS, long, atom) __GE_ATOM1(AS, ulong, atom)                          \
  __GE_F float atomic_xchg(volatile AS float* p, float v) {                                                  \
    return as_float(__atomic_exchange_n((volatile AS uint*)p, as_uint(v), __ATOMIC_RELAXED));                \
  }                                                                                                          \
  __GE_F float atom_xchg(volatile AS float* p, float v) { return atomic_xchg(p, v); }
#if defined(__GE_GENERIC)
__GE_ATOM1_AS(__global, 0)
__GE_ATOM1_AS(__local, 0)
__GE_ATOM1_AS(__generic, 0)
#else
__GE_ATOM1_AS(__global, 0)
__GE_ATOM1_AS(__local, 0)
#endif

/* ========================================================================= */
/* Atomiques OpenCL 2.0 (C11)                                                 */
/* ========================================================================= */
#if __OPENCL_C_VERSION__ >= 200
#define __GE_SEQ __ATOMIC_SEQ_CST
#define __GE_DEV __OPENCL_MEMORY_SCOPE_DEVICE
#define __GE_A20_BASE(AS, A, C)                                                                                    \
  __GE_F void atomic_init(volatile AS A* o, C v) { __opencl_atomic_init(o, v); }                                   \
  __GE_F void atomic_store(volatile AS A* o, C v) { __opencl_atomic_store(o, v, __GE_SEQ, __GE_DEV); }             \
  __GE_F void atomic_store_explicit(volatile AS A* o, C v, memory_order m) { __opencl_atomic_store(o, v, m, __GE_DEV); } \
  __GE_F void atomic_store_explicit(volatile AS A* o, C v, memory_order m, memory_scope s) { __opencl_atomic_store(o, v, m, s); } \
  __GE_F C atomic_load(volatile AS A* o) { return __opencl_atomic_load(o, __GE_SEQ, __GE_DEV); }                   \
  __GE_F C atomic_load_explicit(volatile AS A* o, memory_order m) { return __opencl_atomic_load(o, m, __GE_DEV); }  \
  __GE_F C atomic_load_explicit(volatile AS A* o, memory_order m, memory_scope s) { return __opencl_atomic_load(o, m, s); } \
  __GE_F C atomic_exchange(volatile AS A* o, C v) { return __opencl_atomic_exchange(o, v, __GE_SEQ, __GE_DEV); }   \
  __GE_F C atomic_exchange_explicit(volatile AS A* o, C v, memory_order m) { return __opencl_atomic_exchange(o, v, m, __GE_DEV); } \
  __GE_F C atomic_exchange_explicit(volatile AS A* o, C v, memory_order m, memory_scope s) { return __opencl_atomic_exchange(o, v, m, s); }
#define __GE_A20_CAS(AS, A, C, EAS)                                                                                \
  __GE_F bool atomic_compare_exchange_strong(volatile AS A* o, EAS C* e, C d) {                                    \
    return __opencl_atomic_compare_exchange_strong(o, e, d, __GE_SEQ, __GE_SEQ, __GE_DEV);                         \
  }                                                                                                                \
  __GE_F bool atomic_compare_exchange_strong_explicit(volatile AS A* o, EAS C* e, C d, memory_order s, memory_order f) { \
    return __opencl_atomic_compare_exchange_strong(o, e, d, s, f, __GE_DEV);                                       \
  }                                                                                                                \
  __GE_F bool atomic_compare_exchange_strong_explicit(volatile AS A* o, EAS C* e, C d, memory_order s, memory_order f, memory_scope sc) { \
    return __opencl_atomic_compare_exchange_strong(o, e, d, s, f, sc);                                             \
  }                                                                                                                \
  __GE_F bool atomic_compare_exchange_weak(volatile AS A* o, EAS C* e, C d) {                                      \
    return __opencl_atomic_compare_exchange_weak(o, e, d, __GE_SEQ, __GE_SEQ, __GE_DEV);                           \
  }                                                                                                                \
  __GE_F bool atomic_compare_exchange_weak_explicit(volatile AS A* o, EAS C* e, C d, memory_order s, memory_order f) { \
    return __opencl_atomic_compare_exchange_weak(o, e, d, s, f, __GE_DEV);                                         \
  }                                                                                                                \
  __GE_F bool atomic_compare_exchange_weak_explicit(volatile AS A* o, EAS C* e, C d, memory_order s, memory_order f, memory_scope sc) { \
    return __opencl_atomic_compare_exchange_weak(o, e, d, s, f, sc);                                               \
  }
#define __GE_A20_OP(AS, A, C, OP)                                                                                  \
  __GE_F C atomic_fetch_##OP(volatile AS A* o, C v) { return __opencl_atomic_fetch_##OP(o, v, __GE_SEQ, __GE_DEV); } \
  __GE_F C atomic_fetch_##OP##_explicit(volatile AS A* o, C v, memory_order m) { return __opencl_atomic_fetch_##OP(o, v, m, __GE_DEV); } \
  __GE_F C atomic_fetch_##OP##_explicit(volatile AS A* o, C v, memory_order m, memory_scope s) { return __opencl_atomic_fetch_##OP(o, v, m, s); }
#define __GE_A20_INT(AS, A, C)                                                                                     \
  __GE_A20_BASE(AS, A, C) __GE_A20_OP(AS, A, C, add) __GE_A20_OP(AS, A, C, sub) __GE_A20_OP(AS, A, C, or)         \
  __GE_A20_OP(AS, A, C, xor) __GE_A20_OP(AS, A, C, and) __GE_A20_OP(AS, A, C, min) __GE_A20_OP(AS, A, C, max)
#define __GE_A20_FLT(AS, A, C)                                                                                     \
  __GE_A20_BASE(AS, A, C) __GE_A20_OP(AS, A, C, add) __GE_A20_OP(AS, A, C, sub) __GE_A20_OP(AS, A, C, min)         \
  __GE_A20_OP(AS, A, C, max)
#define __GE_A20_FLAG(AS)                                                                                          \
  __GE_F bool atomic_flag_test_and_set(volatile AS atomic_flag* o) {                                               \
    return (bool)__opencl_atomic_exchange((volatile AS atomic_int*)o, 1, __GE_SEQ, __GE_DEV);                       \
  }                                                                                                                \
  __GE_F bool atomic_flag_test_and_set_explicit(volatile AS atomic_flag* o, memory_order m) {                      \
    return (bool)__opencl_atomic_exchange((volatile AS atomic_int*)o, 1, m, __GE_DEV);                              \
  }                                                                                                                \
  __GE_F bool atomic_flag_test_and_set_explicit(volatile AS atomic_flag* o, memory_order m, memory_scope s) {      \
    return (bool)__opencl_atomic_exchange((volatile AS atomic_int*)o, 1, m, s);                                     \
  }                                                                                                                \
  __GE_F void atomic_flag_clear(volatile AS atomic_flag* o) {                                                      \
    __opencl_atomic_store((volatile AS atomic_int*)o, 0, __GE_SEQ, __GE_DEV);                                       \
  }                                                                                                                \
  __GE_F void atomic_flag_clear_explicit(volatile AS atomic_flag* o, memory_order m) {                             \
    __opencl_atomic_store((volatile AS atomic_int*)o, 0, m, __GE_DEV);                                              \
  }                                                                                                                \
  __GE_F void atomic_flag_clear_explicit(volatile AS atomic_flag* o, memory_order m, memory_scope s) {             \
    __opencl_atomic_store((volatile AS atomic_int*)o, 0, m, s);                                                     \
  }
#define __GE_A20_AS(AS, EAS)                                                                                       \
  __GE_A20_INT(AS, atomic_int, int) __GE_A20_INT(AS, atomic_uint, uint) __GE_A20_INT(AS, atomic_long, long)       \
  __GE_A20_INT(AS, atomic_ulong, ulong) __GE_A20_FLT(AS, atomic_float, float) __GE_A20_FLT(AS, atomic_double, double) \
  __GE_A20_CAS(AS, atomic_int, int, EAS) __GE_A20_CAS(AS, atomic_uint, uint, EAS)                                  \
  __GE_A20_CAS(AS, atomic_long, long, EAS) __GE_A20_CAS(AS, atomic_ulong, ulong, EAS)                              \
  __GE_A20_CAS(AS, atomic_float, float, EAS) __GE_A20_CAS(AS, atomic_double, double, EAS) __GE_A20_FLAG(AS)
#if defined(__GE_GENERIC)
__GE_A20_AS(__generic, __generic)
#else
__GE_A20_AS(__global, __private)
__GE_A20_AS(__local, __private)
#endif
#endif /* OpenCL C 2.0 */

/* ========================================================================= */
/* Copies asynchrones work-group                                              */
/* ========================================================================= */
#define __GE_ASYNC(T)                                                                                             \
  __GE_F event_t async_work_group_copy(__local T* d, const __global T* s, size_t n, event_t e) {                  \
    for (size_t i = get_local_linear_id(); i < n; i += __ge_local_count()) d[i] = s[i];                         \
    return e;                                                                                                     \
  }                                                                                                               \
  __GE_F event_t async_work_group_copy(__global T* d, const __local T* s, size_t n, event_t e) {                  \
    for (size_t i = get_local_linear_id(); i < n; i += __ge_local_count()) d[i] = s[i];                         \
    return e;                                                                                                     \
  }                                                                                                               \
  __GE_F event_t async_work_group_strided_copy(__local T* d, const __global T* s, size_t n, size_t st, event_t e) { \
    for (size_t i = get_local_linear_id(); i < n; i += __ge_local_count()) d[i] = s[i * st];                    \
    return e;                                                                                                     \
  }                                                                                                               \
  __GE_F event_t async_work_group_strided_copy(__global T* d, const __local T* s, size_t n, size_t st, event_t e) { \
    for (size_t i = get_local_linear_id(); i < n; i += __ge_local_count()) d[i * st] = s[i];                    \
    return e;                                                                                                     \
  }                                                                                                               \
  __GE_F void prefetch(const __global T* p, size_t n) {}
#define __GE_ASYNC_N(N, S) __GE_ASYNC(S##N)
#define __GE_ASYNC_ALL(S) __GE_N(__GE_ASYNC_N, S)
__GE_ASYNC_ALL(char) __GE_ASYNC_ALL(uchar) __GE_ASYNC_ALL(short) __GE_ASYNC_ALL(ushort) __GE_ASYNC_ALL(int)
__GE_ASYNC_ALL(uint) __GE_ASYNC_ALL(long) __GE_ASYNC_ALL(ulong) __GE_ASYNC_ALL(float) __GE_ASYNC_ALL(double)
#ifdef cl_khr_fp16
__GE_ASYNC_ALL(half)
#endif
__GE_F void wait_group_events(int n, __GE_PRIV event_t* l) { __nvvm_barrier_sync(0); }

/* ========================================================================= */
/* Sous-groupes (= warps de 32 du moteur)                                     */
/* ========================================================================= */
__GE_F uint get_sub_group_local_id(void) { return (uint)get_local_linear_id() & (__GPUEMU_SG_SIZE - 1); }
__GE_F uint get_sub_group_id(void) { return (uint)get_local_linear_id() / __GPUEMU_SG_SIZE; }
__GE_F uint get_num_sub_groups(void) { return (__ge_local_count() + __GPUEMU_SG_SIZE - 1) / __GPUEMU_SG_SIZE; }
__GE_F uint get_enqueued_num_sub_groups(void) {
  uint n = __gpuemu_ndr.lenq[0] * __gpuemu_ndr.lenq[1] * __gpuemu_ndr.lenq[2];
  return (n + __GPUEMU_SG_SIZE - 1) / __GPUEMU_SG_SIZE;
}
__GE_F uint get_max_sub_group_size(void) {
  uint n = __gpuemu_ndr.lenq[0] * __gpuemu_ndr.lenq[1] * __gpuemu_ndr.lenq[2];
  return n < __GPUEMU_SG_SIZE ? n : __GPUEMU_SG_SIZE;
}
__GE_F uint get_sub_group_size(void) {
  uint n = __ge_local_count(), first = get_sub_group_id() * __GPUEMU_SG_SIZE;
  return n - first < __GPUEMU_SG_SIZE ? n - first : __GPUEMU_SG_SIZE;
}
__GE_P uint __ge_sg_mask(void) {
  uint s = get_sub_group_size();
  return s >= 32 ? 0xffffffffu : ((1u << s) - 1u);
}
__GE_F void sub_group_barrier(cl_mem_fence_flags f) { __nvvm_bar_warp_sync(__ge_sg_mask()); }
#if __OPENCL_C_VERSION__ >= 200
__GE_F void sub_group_barrier(cl_mem_fence_flags f, memory_scope s) { __nvvm_bar_warp_sync(__ge_sg_mask()); }
#endif
__GE_F int sub_group_all(int p) { return __nvvm_vote_all_sync(__ge_sg_mask(), p != 0); }
__GE_F int sub_group_any(int p) { return __nvvm_vote_any_sync(__ge_sg_mask(), p != 0); }
__GE_F int sub_group_elect(void) { return get_sub_group_local_id() == (uint)__builtin_ctz(__nvvm_activemask()); }
__GE_F int sub_group_non_uniform_all(int p) { return __nvvm_vote_all_sync(__nvvm_activemask(), p != 0); }
__GE_F int sub_group_non_uniform_any(int p) { return __nvvm_vote_any_sync(__nvvm_activemask(), p != 0); }

/* Primitives de mélange sur 32 bits */
__GE_P uint __ge_shfl_idx(uint m, uint v, uint l) { return (uint)__nvvm_shfl_sync_idx_i32(m, (int)v, (int)l, 0x1f); }
__GE_P uint __ge_shfl_up(uint m, uint v, uint d) { return (uint)__nvvm_shfl_sync_up_i32(m, (int)v, (int)d, 0); }
__GE_P uint __ge_shfl_down(uint m, uint v, uint d) { return (uint)__nvvm_shfl_sync_down_i32(m, (int)v, (int)d, 0x1f); }
__GE_P uint __ge_shfl_xor(uint m, uint v, uint d) { return (uint)__nvvm_shfl_sync_bfly_i32(m, (int)v, (int)d, 0x1f); }

/* Mélange d'un type quelconque : TO/FROM convertissent vers/depuis 32 ou 2x32 bits */
#define __GE_SHFL_T32(T, TO, FROM)                                                                             \
  __GE_P T __ge_sh_idx_##T(uint m, T v, uint l) { return FROM(__ge_shfl_idx(m, TO(v), l)); }                 \
  __GE_P T __ge_sh_up_##T(uint m, T v, uint d) { return FROM(__ge_shfl_up(m, TO(v), d)); }                   \
  __GE_P T __ge_sh_down_##T(uint m, T v, uint d) { return FROM(__ge_shfl_down(m, TO(v), d)); }               \
  __GE_P T __ge_sh_xor_##T(uint m, T v, uint d) { return FROM(__ge_shfl_xor(m, TO(v), d)); }
#define __GE_SHFL_T64(T)                                                                                       \
  __GE_P T __ge_sh_idx_##T(uint m, T v, uint l) {                                                             \
    uint2 u = as_uint2(v);                                                                                    \
    return as_##T((uint2)(__ge_shfl_idx(m, u.x, l), __ge_shfl_idx(m, u.y, l)));                               \
  }                                                                                                           \
  __GE_P T __ge_sh_up_##T(uint m, T v, uint d) {                                                              \
    uint2 u = as_uint2(v);                                                                                    \
    return as_##T((uint2)(__ge_shfl_up(m, u.x, d), __ge_shfl_up(m, u.y, d)));                                 \
  }                                                                                                           \
  __GE_P T __ge_sh_down_##T(uint m, T v, uint d) {                                                            \
    uint2 u = as_uint2(v);                                                                                    \
    return as_##T((uint2)(__ge_shfl_down(m, u.x, d), __ge_shfl_down(m, u.y, d)));                             \
  }                                                                                                           \
  __GE_P T __ge_sh_xor_##T(uint m, T v, uint d) {                                                             \
    uint2 u = as_uint2(v);                                                                                    \
    return as_##T((uint2)(__ge_shfl_xor(m, u.x, d), __ge_shfl_xor(m, u.y, d)));                               \
  }
#define __GE_TO_I(v) ((uint)(v))
#define __GE_TO_F(v) as_uint(v)
#define __GE_FROM_char(u) ((char)(u))
#define __GE_FROM_uchar(u) ((uchar)(u))
#define __GE_FROM_short(u) ((short)(u))
#define __GE_FROM_ushort(u) ((ushort)(u))
#define __GE_FROM_int(u) ((int)(u))
#define __GE_FROM_uint(u) ((uint)(u))
#define __GE_FROM_float(u) as_float(u)
__GE_SHFL_T32(char, __GE_TO_I, __GE_FROM_char)
__GE_SHFL_T32(uchar, __GE_TO_I, __GE_FROM_uchar)
__GE_SHFL_T32(short, __GE_TO_I, __GE_FROM_short)
__GE_SHFL_T32(ushort, __GE_TO_I, __GE_FROM_ushort)
__GE_SHFL_T32(int, __GE_TO_I, __GE_FROM_int)
__GE_SHFL_T32(uint, __GE_TO_I, __GE_FROM_uint)
__GE_SHFL_T32(float, __GE_TO_F, __GE_FROM_float)
__GE_SHFL_T64(long)
__GE_SHFL_T64(ulong)
__GE_SHFL_T64(double)
#ifdef cl_khr_fp16
#define __GE_TO_H(v) ((uint)as_ushort(v))
#define __GE_FROM_half(u) as_half((ushort)(u))
__GE_SHFL_T32(half, __GE_TO_H, __GE_FROM_half)
#endif

/* Réductions / balayages : opérations par type */
#define __GE_OP_add(a, b) ((a) + (b))
#define __GE_OP_min(a, b) min(a, b)
#define __GE_OP_max(a, b) max(a, b)
#define __GE_OP_and(a, b) ((a) & (b))
#define __GE_OP_or(a, b) ((a) | (b))
#define __GE_OP_xor(a, b) ((a) ^ (b))
#define __GE_OP_mul(a, b) ((a) * (b))

#define __GE_SG_OP(T, OP, ID)                                                                                    \
  __GE_F T sub_group_reduce_##OP(T x) {                                                                          \
    uint m = __ge_sg_mask(), n = get_sub_group_size(), l = get_sub_group_local_id();                             \
    for (uint o = 16; o > 0; o >>= 1) {                                                                           \
      T y = __ge_sh_down_##T(m, x, o);                                                                            \
      if (l + o < n) x = __GE_OP_##OP(x, y);                                                                      \
    }                                                                                                             \
    return __ge_sh_idx_##T(m, x, 0);                                                                              \
  }                                                                                                               \
  __GE_F T sub_group_scan_inclusive_##OP(T x) {                                                                  \
    uint m = __ge_sg_mask(), l = get_sub_group_local_id();                                                       \
    for (uint o = 1; o < 32; o <<= 1) {                                                                           \
      T y = __ge_sh_up_##T(m, x, o);                                                                              \
      if (l >= o) x = __GE_OP_##OP(x, y);                                                                         \
    }                                                                                                             \
    return x;                                                                                                     \
  }                                                                                                               \
  __GE_F T sub_group_scan_exclusive_##OP(T x) {                                                                  \
    uint m = __ge_sg_mask(), l = get_sub_group_local_id();                                                       \
    T inc = sub_group_scan_inclusive_##OP(x);                                                                     \
    T y = __ge_sh_up_##T(m, inc, 1);                                                                              \
    return l == 0 ? (T)(ID) : y;                                                                                  \
  }                                                                                                               \
  __GE_F T sub_group_non_uniform_reduce_##OP(T x) { return sub_group_reduce_##OP(x); }                           \
  __GE_F T sub_group_non_uniform_scan_inclusive_##OP(T x) { return sub_group_scan_inclusive_##OP(x); }           \
  __GE_F T sub_group_non_uniform_scan_exclusive_##OP(T x) { return sub_group_scan_exclusive_##OP(x); }

#define __GE_SG_TYPE(T, MINV, MAXV)                                                                               \
  __GE_F T sub_group_broadcast(T x, uint id) { return __ge_sh_idx_##T(__ge_sg_mask(), x, id); }                  \
  __GE_F T sub_group_non_uniform_broadcast(T x, uint id) { return __ge_sh_idx_##T(__nvvm_activemask(), x, id); } \
  __GE_F T sub_group_broadcast_first(T x) {                                                                      \
    uint am = __nvvm_activemask();                                                                                \
    return __ge_sh_idx_##T(am, x, (uint)__builtin_ctz(am));                                                       \
  }                                                                                                               \
  __GE_F T sub_group_shuffle(T x, uint id) { return __ge_sh_idx_##T(__ge_sg_mask(), x, id); }                    \
  __GE_F T sub_group_shuffle_xor(T x, uint mask) { return __ge_sh_xor_##T(__ge_sg_mask(), x, mask); }            \
  __GE_F T sub_group_shuffle_up(T x, uint d) { return __ge_sh_up_##T(__ge_sg_mask(), x, d); }                    \
  __GE_F T sub_group_shuffle_down(T x, uint d) { return __ge_sh_down_##T(__ge_sg_mask(), x, d); }                \
  __GE_F T intel_sub_group_shuffle(T x, uint id) { return __ge_sh_idx_##T(__ge_sg_mask(), x, id); }              \
  __GE_F T intel_sub_group_shuffle_xor(T x, uint mask) { return __ge_sh_xor_##T(__ge_sg_mask(), x, mask); }      \
  __GE_F T intel_sub_group_shuffle_down(T cur, T next, uint d) {                                                 \
    uint m = __ge_sg_mask(), n = get_sub_group_size(), l = get_sub_group_local_id(), j = l + d;                  \
    T a = __ge_sh_idx_##T(m, cur, j < n ? j : 0), b = __ge_sh_idx_##T(m, next, j >= n ? j - n : 0);              \
    return j < n ? a : b;                                                                                         \
  }                                                                                                               \
  __GE_F T intel_sub_group_shuffle_up(T prev, T cur, uint d) {                                                   \
    uint m = __ge_sg_mask(), n = get_sub_group_size(), l = get_sub_group_local_id();                             \
    T a = __ge_sh_idx_##T(m, cur, l >= d ? l - d : 0), b = __ge_sh_idx_##T(m, prev, l < d ? n + l - d : 0);      \
    return l >= d ? a : b;                                                                                        \
  }                                                                                                               \
  __GE_SG_OP(T, add, 0) __GE_SG_OP(T, min, MAXV) __GE_SG_OP(T, max, MINV)
__GE_SG_TYPE(char, CHAR_MIN, CHAR_MAX)
__GE_SG_TYPE(uchar, 0, UCHAR_MAX)
__GE_SG_TYPE(short, SHRT_MIN, SHRT_MAX)
__GE_SG_TYPE(ushort, 0, USHRT_MAX)
__GE_SG_TYPE(int, INT_MIN, INT_MAX)
__GE_SG_TYPE(uint, 0, UINT_MAX)
__GE_SG_TYPE(long, LONG_MIN, LONG_MAX)
__GE_SG_TYPE(ulong, 0, ULONG_MAX)
__GE_SG_TYPE(float, -INFINITY, INFINITY)
__GE_SG_TYPE(double, -(double)INFINITY, (double)INFINITY)
#ifdef cl_khr_fp16
__GE_SG_TYPE(half, -(half)INFINITY, (half)INFINITY)
#endif
#define __GE_SG_BIT(T)                                                                                           \
  __GE_SG_OP(T, and, ~(T)0) __GE_SG_OP(T, or, 0) __GE_SG_OP(T, xor, 0) __GE_SG_OP(T, mul, 1)
__GE_SG_BIT(char) __GE_SG_BIT(uchar) __GE_SG_BIT(short) __GE_SG_BIT(ushort) __GE_SG_BIT(int) __GE_SG_BIT(uint)
__GE_SG_BIT(long) __GE_SG_BIT(ulong)
__GE_SG_OP(float, mul, 1) __GE_SG_OP(double, mul, 1)
/* Diffusion de vecteurs (cl_khr_subgroup_extended_types) */
#define __GE_SG_BCV_N(N, T)                                                                         \
  __GE_F T##N sub_group_broadcast(T##N x, uint id) {                                                \
    T##N r;                                                                                         \
    for (int i = 0; i < N; i++) r[i] = sub_group_broadcast(x[i], id);                               \
    return r;                                                                                       \
  }
#define __GE_SG_BCV(T) __GE_SG_BCV_N(2, T) __GE_SG_BCV_N(3, T) __GE_SG_BCV_N(4, T) __GE_SG_BCV_N(8, T) __GE_SG_BCV_N(16, T)
__GE_SG_BCV(char) __GE_SG_BCV(uchar) __GE_SG_BCV(short) __GE_SG_BCV(ushort) __GE_SG_BCV(int) __GE_SG_BCV(uint)
__GE_SG_BCV(long) __GE_SG_BCV(ulong) __GE_SG_BCV(float) __GE_SG_BCV(double)

/* Ballot (cl_khr_subgroup_ballot) */
__GE_F uint4 sub_group_ballot(int p) { return (uint4)(__nvvm_vote_ballot_sync(__nvvm_activemask(), p != 0), 0, 0, 0); }
__GE_F int sub_group_inverse_ballot(uint4 v) { return (v.x >> get_sub_group_local_id()) & 1; }
__GE_F int sub_group_ballot_bit_extract(uint4 v, uint i) { return i < 32 ? (v.x >> i) & 1 : 0; }
__GE_F uint sub_group_ballot_bit_count(uint4 v) { return (uint)__builtin_popcount(v.x); }
__GE_F uint sub_group_ballot_inclusive_scan(uint4 v) {
  uint l = get_sub_group_local_id();
  return (uint)__builtin_popcount(v.x & (l >= 31 ? 0xffffffffu : ((2u << l) - 1u)));
}
__GE_F uint sub_group_ballot_exclusive_scan(uint4 v) {
  uint l = get_sub_group_local_id();
  return (uint)__builtin_popcount(v.x & ((1u << l) - 1u));
}
__GE_F uint sub_group_ballot_find_lsb(uint4 v) { return (uint)__builtin_ctz(v.x); }
__GE_F uint sub_group_ballot_find_msb(uint4 v) { return 31u - (uint)__builtin_clz(v.x); }
__GE_F uint4 get_sub_group_eq_mask(void) { return (uint4)(1u << get_sub_group_local_id(), 0, 0, 0); }
__GE_F uint4 get_sub_group_ge_mask(void) { return (uint4)(0xffffffffu << get_sub_group_local_id(), 0, 0, 0); }
__GE_F uint4 get_sub_group_gt_mask(void) {
  uint l = get_sub_group_local_id();
  return (uint4)(l >= 31 ? 0u : 0xffffffffu << (l + 1), 0, 0, 0);
}
__GE_F uint4 get_sub_group_le_mask(void) {
  uint l = get_sub_group_local_id();
  return (uint4)(l >= 31 ? 0xffffffffu : (2u << l) - 1u, 0, 0, 0);
}
__GE_F uint4 get_sub_group_lt_mask(void) { return (uint4)((1u << get_sub_group_local_id()) - 1u, 0, 0, 0); }
#define __GE_SG_ALLEQ(T)                                                                   \
  __GE_F int sub_group_non_uniform_all_equal(T x) {                                        \
    uint am = __nvvm_activemask();                                                          \
    T f = __ge_sh_idx_##T(am, x, (uint)__builtin_ctz(am));                                  \
    return __nvvm_vote_all_sync(am, x == f);                                                \
  }
__GE_SG_ALLEQ(char) __GE_SG_ALLEQ(uchar) __GE_SG_ALLEQ(short) __GE_SG_ALLEQ(ushort) __GE_SG_ALLEQ(int)
__GE_SG_ALLEQ(uint) __GE_SG_ALLEQ(long) __GE_SG_ALLEQ(ulong) __GE_SG_ALLEQ(float) __GE_SG_ALLEQ(double)

/* Lectures / écritures par blocs Intel (cl_intel_subgroups) */
#define __GE_BLOCK(T, SUF)                                                                                         \
  __GE_F T intel_sub_group_block_read##SUF(const __global T* p) { return p[get_sub_group_local_id()]; }           \
  __GE_F T##2 intel_sub_group_block_read##SUF##2(const __global T* p) {                                          \
    uint l = get_sub_group_local_id(), n = get_max_sub_group_size();                                              \
    return (T##2)(p[l], p[l + n]);                                                                                \
  }                                                                                                               \
  __GE_F T##4 intel_sub_group_block_read##SUF##4(const __global T* p) {                                          \
    uint l = get_sub_group_local_id(), n = get_max_sub_group_size();                                              \
    return (T##4)(p[l], p[l + n], p[l + 2 * n], p[l + 3 * n]);                                                    \
  }                                                                                                               \
  __GE_F T##8 intel_sub_group_block_read##SUF##8(const __global T* p) {                                          \
    uint n = get_max_sub_group_size();                                                                            \
    return (T##8)(intel_sub_group_block_read##SUF##4(p), intel_sub_group_block_read##SUF##4(p + 4 * n));          \
  }                                                                                                               \
  __GE_F void intel_sub_group_block_write##SUF(__global T* p, T v) { p[get_sub_group_local_id()] = v; }           \
  __GE_F void intel_sub_group_block_write##SUF##2(__global T* p, T##2 v) {                                       \
    uint l = get_sub_group_local_id(), n = get_max_sub_group_size();                                              \
    p[l] = v.s0; p[l + n] = v.s1;                                                                                 \
  }                                                                                                               \
  __GE_F void intel_sub_group_block_write##SUF##4(__global T* p, T##4 v) {                                       \
    uint l = get_sub_group_local_id(), n = get_max_sub_group_size();                                              \
    p[l] = v.s0; p[l + n] = v.s1; p[l + 2 * n] = v.s2; p[l + 3 * n] = v.s3;                                       \
  }                                                                                                               \
  __GE_F void intel_sub_group_block_write##SUF##8(__global T* p, T##8 v) {                                       \
    uint n = get_max_sub_group_size();                                                                            \
    intel_sub_group_block_write##SUF##4(p, v.lo);                                                                 \
    intel_sub_group_block_write##SUF##4(p + 4 * n, v.hi);                                                         \
  }
__GE_BLOCK(uint, ) __GE_BLOCK(uint, _ui) __GE_BLOCK(ushort, _us) __GE_BLOCK(uchar, _uc) __GE_BLOCK(ulong, _ul)

/* ========================================================================= */
/* Fonctions collectives de work-group (OpenCL 2.0)                           */
/* ========================================================================= */
/* Zone de travail : début de la mémoire partagée dynamique (réservée par
 * l'hôte quand le module y fait référence). 33 emplacements de 8 octets. */
__GE_P __local ulong* __ge_wg_scratch(void) {
  ulong a;
  __asm__ volatile("mov.u64 %0, __gpuemu_dynsmem;" : "=l"(a));
  return (__local ulong*)a;
}
#define __GE_WG_OP(T, OP, ID)                                                                                    \
  __GE_F T work_group_reduce_##OP(T x) {                                                                         \
    __local T* s = (__local T*)__ge_wg_scratch();                                                                \
    T r = sub_group_reduce_##OP(x);                                                                               \
    uint sg = get_sub_group_id(), nsg = get_num_sub_groups();                                                    \
    __nvvm_barrier_sync(0);                                                                                       \
    if (get_sub_group_local_id() == 0) s[sg] = r;                                                                 \
    __nvvm_barrier_sync(0);                                                                                       \
    if (sg == 0) {                                                                                                \
      T v = get_sub_group_local_id() < nsg ? s[get_sub_group_local_id()] : (T)(ID);                               \
      v = sub_group_reduce_##OP(v);                                                                               \
      if (get_sub_group_local_id() == 0) s[32] = v;                                                               \
    }                                                                                                             \
    __nvvm_barrier_sync(0);                                                                                       \
    T res = s[32];                                                                                                \
    __nvvm_barrier_sync(0);                                                                                       \
    return res;                                                                                                   \
  }                                                                                                               \
  __GE_F T work_group_scan_inclusive_##OP(T x) {                                                                 \
    __local T* s = (__local T*)__ge_wg_scratch();                                                                \
    T inc = sub_group_scan_inclusive_##OP(x);                                                                     \
    uint sg = get_sub_group_id(), nsg = get_num_sub_groups(), l = get_sub_group_local_id();                      \
    __nvvm_barrier_sync(0);                                                                                       \
    if (l == get_sub_group_size() - 1) s[sg] = inc;                                                               \
    __nvvm_barrier_sync(0);                                                                                       \
    if (sg == 0) {                                                                                                \
      T v = l < nsg ? s[l] : (T)(ID);                                                                             \
      v = sub_group_scan_exclusive_##OP(v);                                                                       \
      if (l < nsg) s[l] = v;                                                                                      \
    }                                                                                                             \
    __nvvm_barrier_sync(0);                                                                                       \
    T res = sg == 0 ? inc : __GE_OP_##OP(s[sg], inc);                                                             \
    __nvvm_barrier_sync(0);                                                                                       \
    return res;                                                                                                   \
  }                                                                                                               \
  __GE_F T work_group_scan_exclusive_##OP(T x) {                                                                 \
    __local T* s = (__local T*)__ge_wg_scratch();                                                                \
    T exc = sub_group_scan_exclusive_##OP(x);                                                                     \
    T inc = __GE_OP_##OP(exc, x);                                                                                 \
    uint sg = get_sub_group_id(), nsg = get_num_sub_groups(), l = get_sub_group_local_id();                      \
    __nvvm_barrier_sync(0);                                                                                       \
    if (l == get_sub_group_size() - 1) s[sg] = inc;                                                               \
    __nvvm_barrier_sync(0);                                                                                       \
    if (sg == 0) {                                                                                                \
      T v = l < nsg ? s[l] : (T)(ID);                                                                             \
      v = sub_group_scan_exclusive_##OP(v);                                                                       \
      if (l < nsg) s[l] = v;                                                                                      \
    }                                                                                                             \
    __nvvm_barrier_sync(0);                                                                                       \
    T res = sg == 0 ? exc : __GE_OP_##OP(s[sg], exc);                                                             \
    __nvvm_barrier_sync(0);                                                                                       \
    return res;                                                                                                   \
  }
#define __GE_WG_TYPE(T, MINV, MAXV)                                                                               \
  __GE_F T work_group_broadcast(T x, size_t lid) {                                                               \
    __local T* s = (__local T*)__ge_wg_scratch();                                                                \
    __nvvm_barrier_sync(0);                                                                                       \
    if (get_local_linear_id() == lid) s[0] = x;                                                                   \
    __nvvm_barrier_sync(0);                                                                                       \
    T r = s[0];                                                                                                   \
    __nvvm_barrier_sync(0);                                                                                       \
    return r;                                                                                                     \
  }                                                                                                               \
  __GE_F T work_group_broadcast(T x, size_t lx, size_t ly) {                                                     \
    return work_group_broadcast(x, ly * get_local_size(0) + lx);                                                  \
  }                                                                                                               \
  __GE_F T work_group_broadcast(T x, size_t lx, size_t ly, size_t lz) {                                          \
    return work_group_broadcast(x, (lz * get_local_size(1) + ly) * get_local_size(0) + lx);                       \
  }                                                                                                               \
  __GE_WG_OP(T, add, 0) __GE_WG_OP(T, min, MAXV) __GE_WG_OP(T, max, MINV)
__GE_WG_TYPE(int, INT_MIN, INT_MAX)
__GE_WG_TYPE(uint, 0, UINT_MAX)
__GE_WG_TYPE(long, LONG_MIN, LONG_MAX)
__GE_WG_TYPE(ulong, 0, ULONG_MAX)
__GE_WG_TYPE(float, -INFINITY, INFINITY)
__GE_WG_TYPE(double, -(double)INFINITY, (double)INFINITY)
#ifdef cl_khr_fp16
__GE_WG_TYPE(half, -(half)INFINITY, (half)INFINITY)
#endif
__GE_F int work_group_all(int p) { return work_group_reduce_min(p != 0 ? 1 : 0); }
__GE_F int work_group_any(int p) { return work_group_reduce_max(p != 0 ? 1 : 0); }

/* ========================================================================= */
/* OpenCL C 2.0 : conversions d'espace d'adressage                            */
/* ========================================================================= */
#if defined(__GE_GENERIC) && !defined(__OPENCL_CPP_VERSION__)
/* to_global / to_local / to_private : macros (les fonctions internes que clang
 * appellerait ne seraient pas émises depuis l'en-tête précompilé). */
__GE_P __global void* __ge_to_global(__generic void* p) {
  return __nvvm_isspacep_global(p) ? (__global void*)p : (__global void*)0;
}
__GE_P __local void* __ge_to_local(__generic void* p) {
  return __nvvm_isspacep_shared(p) ? (__local void*)p : (__local void*)0;
}
__GE_P __private void* __ge_to_private(__generic void* p) {
  return __nvvm_isspacep_local(p) ? (__private void*)p : (__private void*)0;
}
#define to_global(p) ((__global __typeof_unqual__(*(p))*)__ge_to_global((__generic void*)(p)))
#define to_local(p) ((__local __typeof_unqual__(*(p))*)__ge_to_local((__generic void*)(p)))
#define to_private(p) ((__private __typeof_unqual__(*(p))*)__ge_to_private((__generic void*)(p)))
__GE_F cl_mem_fence_flags get_fence(const __generic void* p) {
  return __nvvm_isspacep_shared(p) ? CLK_LOCAL_MEM_FENCE : CLK_GLOBAL_MEM_FENCE;
}
#endif

/* ========================================================================= */
/* Masquage des capacités absentes de l'appareil                              */
/* ========================================================================= */
#ifdef __GPUEMU_NO_FP64
#undef cl_khr_fp64
#undef __opencl_c_fp64
#endif
#ifndef __GPUEMU_VENDOR_NVIDIA__
#undef __NVPTX__
#undef __PTX__
#endif

#endif /* __GPUEMU_OPENCL_H__ */
