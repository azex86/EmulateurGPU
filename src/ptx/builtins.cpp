// gpuemu — fonctions natives appelables depuis le PTX
//
// Un « call » PTX vers une fonction externe sans corps est exécuté nativement si
// son nom figure ici : fonctions mathématiques libm (float/double), noms libdevice
// (__nv_*), printf (vprintf), malloc/free, assertions.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpuemu/common.h"
#include "half.h"
#include "ir.h"

namespace gpuemu::ptx {

namespace {

template <class T> inline T ld(const uint8_t* p) { T v; memcpy(&v, p, sizeof(T)); return v; }
template <class T> inline void st(uint8_t* p, T v) { if (p) memcpy(p, &v, sizeof(T)); }

// --- Fonctions mathématiques supplémentaires (non C99) ---
inline float rsqrtf_(float x) { return 1.0f / std::sqrt(x); }
inline double rsqrt_(double x) { return 1.0 / std::sqrt(x); }
inline float rcbrtf_(float x) { return 1.0f / std::cbrt(x); }
inline double rcbrt_(double x) { return 1.0 / std::cbrt(x); }
constexpr double kPi = 3.14159265358979323846;
inline double sinpi_(double x) { return std::sin(kPi * x); }
inline double cospi_(double x) { return std::cos(kPi * x); }
inline double tanpi_(double x) { return std::tan(kPi * x); }
inline double exp10_(double x) { return std::pow(10.0, x); }
inline double normcdf_(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
double erfinv_(double y) {
  if (y <= -1) return -INFINITY;
  if (y >= 1) return INFINITY;
  // Approximation initiale (Giles) + 2 itérations de Newton
  double w = -std::log((1.0 - y) * (1.0 + y)), x;
  if (w < 6.25) {
    w -= 3.125;
    x = -3.6444120640178196996e-21; x = -1.685059138182016589e-19 + x * w; x = 1.2858480715256400167e-18 + x * w;
    x = 1.115787767802518096e-17 + x * w; x = -1.333171662854620906e-16 + x * w; x = 2.0972767875968561637e-17 + x * w;
    x = 6.6376381343583238325e-15 + x * w; x = -4.0545662729752068639e-14 + x * w; x = -8.1519341976054721522e-14 + x * w;
    x = 2.6335093153082322977e-12 + x * w; x = -1.2975133253453532498e-11 + x * w; x = -5.4154120542946279317e-11 + x * w;
    x = 1.051212273321532285e-09 + x * w; x = -4.1126339803469836976e-09 + x * w; x = -2.9070369957882005086e-08 + x * w;
    x = 4.2347877827932403518e-07 + x * w; x = -1.3654692000834678645e-06 + x * w; x = -1.3882523362786468719e-05 + x * w;
    x = 0.0001867342080340571352 + x * w; x = -0.00074070253416626697512 + x * w; x = -0.0060336708714301490533 + x * w;
    x = 0.24015818242558961693 + x * w; x = 1.6536545626831027356 + x * w;
  } else if (w < 16.0) {
    w = std::sqrt(w) - 3.25;
    x = 2.2137376921775787049e-09; x = 9.0756561938885390979e-08 + x * w; x = -2.7517406297064545428e-07 + x * w;
    x = 1.8239629214389227755e-08 + x * w; x = 1.5027403968909827627e-06 + x * w; x = -4.013867526981545969e-06 + x * w;
    x = 2.9234449089955446044e-06 + x * w; x = 1.2475304481671778723e-05 + x * w; x = -4.7318229009055733981e-05 + x * w;
    x = 6.8284851459573175448e-05 + x * w; x = 2.4031110387097893999e-05 + x * w; x = -0.0003550375203628474796 + x * w;
    x = 0.00095328937973738049703 + x * w; x = -0.0016882755560235047313 + x * w; x = 0.0024914420961078508066 + x * w;
    x = -0.0037512085075692412107 + x * w; x = 0.005370914553590063617 + x * w; x = 1.0052589676941592334 + x * w;
    x = 3.0838856104922207635 + x * w;
  } else {
    w = std::sqrt(w) - 5.0;
    x = -2.7109920616438573243e-11; x = -2.5556418169965252055e-10 + x * w; x = 1.5076572693500548083e-09 + x * w;
    x = -3.7894654401267369937e-09 + x * w; x = 7.6157012080783393804e-09 + x * w; x = -1.4960026627149240478e-08 + x * w;
    x = 2.9147953450901080826e-08 + x * w; x = -6.7711997758452339498e-08 + x * w; x = 2.2900482228026654717e-07 + x * w;
    x = -9.9298272942317002539e-07 + x * w; x = 4.5260625972231537039e-06 + x * w; x = -1.9681778105531670567e-05 + x * w;
    x = 7.5995277030017761139e-05 + x * w; x = -0.00021503011930044477347 + x * w; x = -0.00013871931833623122026 + x * w;
    x = 1.0103004648645343977 + x * w; x = 4.8499064014085844221 + x * w;
  }
  x *= y;
  for (int k = 0; k < 2; k++) {
    double err = std::erf(x) - y;
    x -= err / (2.0 / std::sqrt(kPi) * std::exp(-x * x));
  }
  return x;
}
inline double erfcinv_(double y) { return erfinv_(1.0 - y); }
inline double normcdfinv_(double p) { return -std::sqrt(2.0) * erfcinv_(2.0 * p); }
inline double erfcx_(double x) { return std::exp(x * x) * std::erfc(x); }

using Fn = NativeFn;
struct Entry {
  const char* name;
  Fn fn;
};

#define F1(nm, expr) static void nf_##nm(uint8_t* const* a, uint8_t* r, NativeCtx&) { float x = ld<float>(a[0]); (void)x; st<float>(r, (float)(expr)); }
#define D1(nm, expr) static void nd_##nm(uint8_t* const* a, uint8_t* r, NativeCtx&) { double x = ld<double>(a[0]); (void)x; st<double>(r, (double)(expr)); }
#define F2(nm, expr) static void nf_##nm(uint8_t* const* a, uint8_t* r, NativeCtx&) { float x = ld<float>(a[0]), y = ld<float>(a[1]); st<float>(r, (float)(expr)); }
#define D2(nm, expr) static void nd_##nm(uint8_t* const* a, uint8_t* r, NativeCtx&) { double x = ld<double>(a[0]), y = ld<double>(a[1]); st<double>(r, (double)(expr)); }
#define F3(nm, expr) static void nf_##nm(uint8_t* const* a, uint8_t* r, NativeCtx&) { float x = ld<float>(a[0]), y = ld<float>(a[1]), z = ld<float>(a[2]); st<float>(r, (float)(expr)); }
#define D3(nm, expr) static void nd_##nm(uint8_t* const* a, uint8_t* r, NativeCtx&) { double x = ld<double>(a[0]), y = ld<double>(a[1]), z = ld<double>(a[2]); st<double>(r, (double)(expr)); }
#define FD1(nm, fexpr, dexpr) F1(nm, fexpr) D1(nm, dexpr)
#define FD2(nm, fexpr, dexpr) F2(nm, fexpr) D2(nm, dexpr)

FD1(sin, std::sin(x), std::sin(x)) FD1(cos, std::cos(x), std::cos(x)) FD1(tan, std::tan(x), std::tan(x))
FD1(asin, std::asin(x), std::asin(x)) FD1(acos, std::acos(x), std::acos(x)) FD1(atan, std::atan(x), std::atan(x))
FD1(sinh, std::sinh(x), std::sinh(x)) FD1(cosh, std::cosh(x), std::cosh(x)) FD1(tanh, std::tanh(x), std::tanh(x))
FD1(asinh, std::asinh(x), std::asinh(x)) FD1(acosh, std::acosh(x), std::acosh(x)) FD1(atanh, std::atanh(x), std::atanh(x))
FD1(exp, std::exp(x), std::exp(x)) FD1(exp2, std::exp2(x), std::exp2(x)) FD1(exp10, exp10_(x), exp10_(x))
FD1(expm1, std::expm1(x), std::expm1(x)) FD1(log, std::log(x), std::log(x)) FD1(log2, std::log2(x), std::log2(x))
FD1(log10, std::log10(x), std::log10(x)) FD1(log1p, std::log1p(x), std::log1p(x)) FD1(logb, std::logb(x), std::logb(x))
FD1(sqrt, std::sqrt(x), std::sqrt(x)) FD1(cbrt, std::cbrt(x), std::cbrt(x)) FD1(rsqrt, rsqrtf_(x), rsqrt_(x))
FD1(rcbrt, rcbrtf_(x), rcbrt_(x)) FD1(fabs, std::fabs(x), std::fabs(x)) FD1(floor, std::floor(x), std::floor(x))
FD1(ceil, std::ceil(x), std::ceil(x)) FD1(trunc, std::trunc(x), std::trunc(x)) FD1(round, std::round(x), std::round(x))
FD1(rint, std::nearbyint(x), std::nearbyint(x)) FD1(nearbyint, std::nearbyint(x), std::nearbyint(x))
FD1(erf, std::erf(x), std::erf(x)) FD1(erfc, std::erfc(x), std::erfc(x)) FD1(erfinv, erfinv_(x), erfinv_(x))
FD1(erfcinv, erfcinv_(x), erfcinv_(x)) FD1(erfcx, erfcx_(x), erfcx_(x)) FD1(normcdf, normcdf_(x), normcdf_(x))
FD1(normcdfinv, normcdfinv_(x), normcdfinv_(x))
FD1(tgamma, std::tgamma(x), std::tgamma(x)) FD1(lgamma, std::lgamma(x), std::lgamma(x))
FD1(sinpi, sinpi_(x), sinpi_(x)) FD1(cospi, cospi_(x), cospi_(x)) FD1(tanpi, tanpi_(x), tanpi_(x))
FD1(asinpi, std::asin(x) / kPi, std::asin(x) / kPi) FD1(acospi, std::acos(x) / kPi, std::acos(x) / kPi)
FD1(atanpi, std::atan(x) / kPi, std::atan(x) / kPi)
FD1(saturate, std::fmin(std::fmax(x, 0.0f), 1.0f), std::fmin(std::fmax(x, 0.0), 1.0))
FD1(rcp, 1.0f / x, 1.0 / x)
FD1(j0, ::j0(x), ::j0(x)) FD1(j1, ::j1(x), ::j1(x)) FD1(y0, ::y0(x), ::y0(x)) FD1(y1, ::y1(x), ::y1(x))
FD2(atan2, std::atan2(x, y), std::atan2(x, y)) FD2(pow, std::pow(x, y), std::pow(x, y)) FD2(powr, std::pow(x, y), std::pow(x, y))
FD2(hypot, std::hypot(x, y), std::hypot(x, y)) FD2(fmod, std::fmod(x, y), std::fmod(x, y))
FD2(remainder, std::remainder(x, y), std::remainder(x, y)) FD2(fmin, std::fmin(x, y), std::fmin(x, y))
FD2(fmax, std::fmax(x, y), std::fmax(x, y)) FD2(fdim, std::fdim(x, y), std::fdim(x, y))
FD2(copysign, std::copysign(x, y), std::copysign(x, y)) FD2(nextafter, std::nextafter(x, y), std::nextafter(x, y))
FD2(atan2pi, std::atan2(x, y) / kPi, std::atan2(x, y) / kPi) FD2(fdivide, x / y, x / y)
FD2(div_rn, x / y, x / y) FD2(add_rn, x + y, x + y) FD2(mul_rn, x * y, x * y)
F3(fma, std::fma(x, y, z)) D3(fma, std::fma(x, y, z))
F3(norm3d, std::sqrt(x * x + y * y + z * z)) D3(norm3d, std::sqrt(x * x + y * y + z * z))
F3(rnorm3d, 1.0f / std::sqrt(x * x + y * y + z * z)) D3(rnorm3d, 1.0 / std::sqrt(x * x + y * y + z * z))

// Fonctions à arguments entiers ou pointeurs
static void nf_ldexp(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, std::ldexp(ld<float>(a[0]), ld<int>(a[1]))); }
static void nd_ldexp(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<double>(r, std::ldexp(ld<double>(a[0]), ld<int>(a[1]))); }
static void nf_scalbn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, std::scalbn(ld<float>(a[0]), ld<int>(a[1]))); }
static void nd_scalbn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<double>(r, std::scalbn(ld<double>(a[0]), ld<int>(a[1]))); }
static void nf_pown(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, std::pow(ld<float>(a[0]), (float)ld<int>(a[1]))); }
static void nd_pown(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<double>(r, std::pow(ld<double>(a[0]), (double)ld<int>(a[1]))); }
static void nf_powi(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, std::pow(ld<float>(a[0]), (float)ld<int>(a[1]))); }
static void nd_powi(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<double>(r, std::pow(ld<double>(a[0]), (double)ld<int>(a[1]))); }
static double rootn_(double x, int n) {
  if (n == 0) return NAN;
  if (x < 0 && (n & 1)) return -std::pow(-x, 1.0 / n);
  return std::pow(x, 1.0 / n);
}
static void nf_rootn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, (float)rootn_(ld<float>(a[0]), ld<int>(a[1]))); }
static void nd_rootn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<double>(r, rootn_(ld<double>(a[0]), ld<int>(a[1]))); }
static void nf_ilogb(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::ilogb(ld<float>(a[0]))); }
static void nd_ilogb(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::ilogb(ld<double>(a[0]))); }
static void nf_frexp(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  int e;
  st<float>(r, std::frexp(ld<float>(a[0]), &e));
  if (int* p = ld<int*>(a[1])) *p = e;
}
static void nd_frexp(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  int e;
  st<double>(r, std::frexp(ld<double>(a[0]), &e));
  if (int* p = ld<int*>(a[1])) *p = e;
}
static void nf_modf(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  float ip;
  st<float>(r, std::modf(ld<float>(a[0]), &ip));
  if (float* p = ld<float*>(a[1])) *p = ip;
}
static void nd_modf(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  double ip;
  st<double>(r, std::modf(ld<double>(a[0]), &ip));
  if (double* p = ld<double*>(a[1])) *p = ip;
}
static void nf_sincos(uint8_t* const* a, uint8_t*, NativeCtx&) {
  float x = ld<float>(a[0]);
  if (float* s = ld<float*>(a[1])) *s = std::sin(x);
  if (float* c = ld<float*>(a[2])) *c = std::cos(x);
}
static void nd_sincos(uint8_t* const* a, uint8_t*, NativeCtx&) {
  double x = ld<double>(a[0]);
  if (double* s = ld<double*>(a[1])) *s = std::sin(x);
  if (double* c = ld<double*>(a[2])) *c = std::cos(x);
}
static void nf_sincospi(uint8_t* const* a, uint8_t*, NativeCtx&) {
  float x = ld<float>(a[0]);
  if (float* s = ld<float*>(a[1])) *s = (float)sinpi_(x);
  if (float* c = ld<float*>(a[2])) *c = (float)cospi_(x);
}
static void nd_sincospi(uint8_t* const* a, uint8_t*, NativeCtx&) {
  double x = ld<double>(a[0]);
  if (double* s = ld<double*>(a[1])) *s = sinpi_(x);
  if (double* c = ld<double*>(a[2])) *c = cospi_(x);
}
static void nf_remquo(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  int q;
  st<float>(r, std::remquo(ld<float>(a[0]), ld<float>(a[1]), &q));
  if (int* p = ld<int*>(a[2])) *p = q;
}
static void nd_remquo(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  int q;
  st<double>(r, std::remquo(ld<double>(a[0]), ld<double>(a[1]), &q));
  if (int* p = ld<int*>(a[2])) *p = q;
}
// Classification (renvoient int)
static void nf_isnan(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::isnan(ld<float>(a[0])) ? 1 : 0); }
static void nd_isnan(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::isnan(ld<double>(a[0])) ? 1 : 0); }
static void nf_isinf(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::isinf(ld<float>(a[0])) ? 1 : 0); }
static void nd_isinf(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::isinf(ld<double>(a[0])) ? 1 : 0); }
static void nf_isfinite(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::isfinite(ld<float>(a[0])) ? 1 : 0); }
static void nd_isfinite(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::isfinite(ld<double>(a[0])) ? 1 : 0); }
static void nf_signbit(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::signbit(ld<float>(a[0])) ? 1 : 0); }
static void nd_signbit(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::signbit(ld<double>(a[0])) ? 1 : 0); }

// Entiers (noms libdevice)
static void ni_abs(uint8_t* const* a, uint8_t* r, NativeCtx&) { int x = ld<int>(a[0]); st<int>(r, x < 0 ? (int)(0u - (unsigned)x) : x); }
static void ni_llabs(uint8_t* const* a, uint8_t* r, NativeCtx&) { long long x = ld<long long>(a[0]); st<long long>(r, x < 0 ? (long long)(0ull - (unsigned long long)x) : x); }
static void ni_min(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::min(ld<int>(a[0]), ld<int>(a[1]))); }
static void ni_max(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, std::max(ld<int>(a[0]), ld<int>(a[1]))); }
static void ni_umin(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, std::min(ld<unsigned>(a[0]), ld<unsigned>(a[1]))); }
static void ni_umax(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, std::max(ld<unsigned>(a[0]), ld<unsigned>(a[1]))); }
static void ni_llmin(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<long long>(r, std::min(ld<long long>(a[0]), ld<long long>(a[1]))); }
static void ni_llmax(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<long long>(r, std::max(ld<long long>(a[0]), ld<long long>(a[1]))); }
static void ni_ullmin(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned long long>(r, std::min(ld<unsigned long long>(a[0]), ld<unsigned long long>(a[1]))); }
static void ni_ullmax(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned long long>(r, std::max(ld<unsigned long long>(a[0]), ld<unsigned long long>(a[1]))); }
static void ni_popc(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, __builtin_popcount(ld<unsigned>(a[0]))); }
static void ni_popcll(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, __builtin_popcountll(ld<unsigned long long>(a[0]))); }
static void ni_clz(uint8_t* const* a, uint8_t* r, NativeCtx&) { unsigned x = ld<unsigned>(a[0]); st<int>(r, x ? __builtin_clz(x) : 32); }
static void ni_clzll(uint8_t* const* a, uint8_t* r, NativeCtx&) { unsigned long long x = ld<unsigned long long>(a[0]); st<int>(r, x ? __builtin_clzll(x) : 64); }
static void ni_ffs(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, __builtin_ffs(ld<int>(a[0]))); }
static void ni_ffsll(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, __builtin_ffsll(ld<long long>(a[0]))); }
static void ni_brev(uint8_t* const* a, uint8_t* r, NativeCtx&) { unsigned x = ld<unsigned>(a[0]), y = 0; for (int k = 0; k < 32; k++) y |= ((x >> k) & 1u) << (31 - k); st<unsigned>(r, y); }
static void ni_brevll(uint8_t* const* a, uint8_t* r, NativeCtx&) { unsigned long long x = ld<unsigned long long>(a[0]), y = 0; for (int k = 0; k < 64; k++) y |= ((x >> k) & 1ull) << (63 - k); st<unsigned long long>(r, y); }
static void ni_mulhi(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)(((long long)ld<int>(a[0]) * ld<int>(a[1])) >> 32)); }
static void ni_umulhi(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, (unsigned)(((unsigned long long)ld<unsigned>(a[0]) * ld<unsigned>(a[1])) >> 32)); }
static void ni_mul64hi(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<long long>(r, (long long)(((__int128)ld<long long>(a[0]) * ld<long long>(a[1])) >> 64)); }
static void ni_umul64hi(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned long long>(r, (unsigned long long)(((unsigned __int128)ld<unsigned long long>(a[0]) * ld<unsigned long long>(a[1])) >> 64)); }
static void ni_mul24(uint8_t* const* a, uint8_t* r, NativeCtx&) { int x = (ld<int>(a[0]) << 8) >> 8, y = (ld<int>(a[1]) << 8) >> 8; st<int>(r, x * y); }
static void ni_umul24(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, (ld<unsigned>(a[0]) & 0xffffffu) * (ld<unsigned>(a[1]) & 0xffffffu)); }
static void ni_hadd(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)(((long long)ld<int>(a[0]) + ld<int>(a[1])) >> 1)); }
static void ni_rhadd(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)(((long long)ld<int>(a[0]) + ld<int>(a[1]) + 1) >> 1)); }
static void ni_uhadd(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, (unsigned)(((unsigned long long)ld<unsigned>(a[0]) + ld<unsigned>(a[1])) >> 1)); }
static void ni_urhadd(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, (unsigned)(((unsigned long long)ld<unsigned>(a[0]) + ld<unsigned>(a[1]) + 1) >> 1)); }
static void ni_sad(uint8_t* const* a, uint8_t* r, NativeCtx&) { int x = ld<int>(a[0]), y = ld<int>(a[1]); st<unsigned>(r, (unsigned)(x > y ? (long long)x - y : (long long)y - x) + ld<unsigned>(a[2])); }
static void ni_usad(uint8_t* const* a, uint8_t* r, NativeCtx&) { unsigned x = ld<unsigned>(a[0]), y = ld<unsigned>(a[1]); st<unsigned>(r, (x > y ? x - y : y - x) + ld<unsigned>(a[2])); }
static void ni_byte_perm(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  uint64_t v = ((uint64_t)ld<unsigned>(a[1]) << 32) | ld<unsigned>(a[0]);
  unsigned s = ld<unsigned>(a[2]), out = 0;
  for (int k = 0; k < 4; k++) out |= (unsigned)((v >> (((s >> (4 * k)) & 7u) * 8)) & 0xffu) << (8 * k);
  st<unsigned>(r, out);
}
// Conversions
static void nc_float2int_rn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)std::nearbyint(ld<float>(a[0]))); }
static void nc_float2int_rz(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)std::trunc(ld<float>(a[0]))); }
static void nc_float2int_rd(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)std::floor(ld<float>(a[0]))); }
static void nc_float2int_ru(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)std::ceil(ld<float>(a[0]))); }
static void nc_float2uint_rn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, (unsigned)std::nearbyint(ld<float>(a[0]))); }
static void nc_float2uint_rz(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<unsigned>(r, (unsigned)std::trunc(ld<float>(a[0]))); }
static void nc_int2float_rn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, (float)ld<int>(a[0])); }
static void nc_uint2float_rn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, (float)ld<unsigned>(a[0])); }
static void nc_double2float_rn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, (float)ld<double>(a[0])); }
static void nc_float_as_int(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, ld<int>(a[0])); }
static void nc_double_as_longlong(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<long long>(r, ld<long long>(a[0])); }
static void nc_double2hiint(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)(ld<unsigned long long>(a[0]) >> 32)); }
static void nc_double2loint(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<int>(r, (int)(ld<unsigned long long>(a[0]) & 0xffffffffu)); }
static void nc_hiloint2double(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  unsigned long long v = ((unsigned long long)ld<unsigned>(a[0]) << 32) | ld<unsigned>(a[1]);
  st<unsigned long long>(r, v);
}
static void nc_float2half_rn(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<uint16_t>(r, float_to_half(ld<float>(a[0]))); }
static void nc_half2float(uint8_t* const* a, uint8_t* r, NativeCtx&) { st<float>(r, half_to_float(ld<uint16_t>(a[0]))); }

// --- printf (convention CUDA : vprintf(format, tampon d'arguments)) ---
std::mutex g_print_mu;

static void n_vprintf(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  const char* fmt = ld<const char*>(a[0]);
  const uint8_t* args = ld<const uint8_t*>(a[1]);
  std::string out;
  int nargs = 0;
  size_t off = 0;
  auto take = [&](size_t sz) -> const uint8_t* {
    off = (off + sz - 1) / sz * sz;
    const uint8_t* p = args ? args + off : nullptr;
    off += sz;
    nargs++;
    return p;
  };
  if (!fmt) { st<int>(r, -1); return; }
  for (const char* p = fmt; *p;) {
    if (*p != '%') { out += *p++; continue; }
    if (p[1] == '%') { out += '%'; p += 2; continue; }
    const char* start = p++;
    std::string spec = "%";
    while (*p && strchr("-+ #0", *p)) spec += *p++;
    auto num_or_star = [&]() {
      if (*p == '*') {
        const uint8_t* q = take(4);
        spec += std::to_string(q ? ld<int>(q) : 0);
        p++;
      } else {
        while (*p >= '0' && *p <= '9') spec += *p++;
      }
    };
    num_or_star();
    if (*p == '.') { spec += *p++; num_or_star(); }
    int lng = 0;  // 0 = int, 1 = l, 2 = ll, -1 = h, -2 = hh
    while (*p && strchr("hlLqjzt", *p)) {
      if (*p == 'l') lng = lng >= 1 ? 2 : 1;
      else if (*p == 'h') lng = lng <= -1 ? -2 : -1;
      else if (*p == 'L' || *p == 'q' || *p == 'j' || *p == 'z' || *p == 't') lng = 2;
      p++;
    }
    char conv = *p ? *p++ : 0;
    char buf[512];
    switch (conv) {
      case 'd': case 'i': {
        long long v;
        if (lng >= 1) { const uint8_t* q = take(8); v = q ? ld<long long>(q) : 0; }
        else { const uint8_t* q = take(4); v = q ? ld<int>(q) : 0; if (lng == -1) v = (short)v; if (lng == -2) v = (signed char)v; }
        snprintf(buf, sizeof buf, (spec + "lld").c_str(), v);
        out += buf;
        break;
      }
      case 'u': case 'x': case 'X': case 'o': {
        unsigned long long v;
        if (lng >= 1) { const uint8_t* q = take(8); v = q ? ld<unsigned long long>(q) : 0; }
        else { const uint8_t* q = take(4); v = q ? ld<unsigned>(q) : 0; if (lng == -1) v = (unsigned short)v; if (lng == -2) v = (unsigned char)v; }
        snprintf(buf, sizeof buf, (spec + "ll" + conv).c_str(), v);
        out += buf;
        break;
      }
      case 'c': {
        const uint8_t* q = take(4);
        snprintf(buf, sizeof buf, (spec + "c").c_str(), q ? ld<int>(q) : 0);
        out += buf;
        break;
      }
      case 'f': case 'F': case 'e': case 'E': case 'g': case 'G': case 'a': case 'A': {
        const uint8_t* q = take(8);
        snprintf(buf, sizeof buf, (spec + conv).c_str(), q ? ld<double>(q) : 0.0);
        out += buf;
        break;
      }
      case 's': {
        const uint8_t* q = take(8);
        const char* s = q ? ld<const char*>(q) : nullptr;
        if (!s) s = "(null)";
        std::vector<char> big(strlen(s) + 256);
        snprintf(big.data(), big.size(), (spec + "s").c_str(), s);
        out += big.data();
        break;
      }
      case 'p': {
        const uint8_t* q = take(8);
        snprintf(buf, sizeof buf, (spec + "p").c_str(), q ? ld<void*>(q) : nullptr);
        out += buf;
        break;
      }
      default:
        out.append(start, p);
    }
  }
  {
    std::lock_guard<std::mutex> lk(g_print_mu);
    fwrite(out.data(), 1, out.size(), stdout);
    fflush(stdout);
  }
  st<int>(r, nargs);
}

static void n_malloc(uint8_t* const* a, uint8_t* r, NativeCtx&) {
  size_t n = ld<size_t>(a[0]);
  void* p = aligned_alloc(16, (n + 15) / 16 * 16 + 16);
  mem_register(p, n, MemKind::Heap);
  st<void*>(r, p);
}
static void n_free(uint8_t* const* a, uint8_t*, NativeCtx&) {
  void* p = ld<void*>(a[0]);
  mem_unregister(p);
  free(p);
}

static void n_assertfail(uint8_t* const* a, uint8_t*, NativeCtx& c) {
  const char* msg = ld<const char*>(a[0]);
  const char* file = ld<const char*>(a[1]);
  unsigned line = ld<unsigned>(a[2]);
  const char* func = ld<const char*>(a[3]);
  {
    std::lock_guard<std::mutex> lk(g_print_mu);
    fflush(stdout);
    fprintf(stderr, "%s:%u: %s: block: [%u,%u,%u], thread: [%u,%u,%u] Assertion `%s` failed.\n", file ? file : "?", line,
            func ? func : "?", c.ctaid[0], c.ctaid[1], c.ctaid[2], c.tid[0], c.tid[1], c.tid[2], msg ? msg : "?");
  }
  c.assert_failed = true;
  if (c.trap_msg) *c.trap_msg = std::string("assertion échouée : ") + (msg ? msg : "?");
}

struct Table {
  std::vector<Fn> fns;
  std::unordered_map<std::string, int> idx;
  void add(const std::string& n, Fn f) {
    if (idx.count(n)) return;
    idx[n] = (int)fns.size();
    fns.push_back(f);
  }
};

Table& table() {
  static Table* t = [] {
    auto* tb = new Table();
    // float : nom + « f » ; double : nom
#define REG_FD(nm) tb->add(#nm "f", nf_##nm); tb->add(#nm, nd_##nm);
    REG_FD(sin) REG_FD(cos) REG_FD(tan) REG_FD(asin) REG_FD(acos) REG_FD(atan) REG_FD(sinh) REG_FD(cosh) REG_FD(tanh)
    REG_FD(asinh) REG_FD(acosh) REG_FD(atanh) REG_FD(exp) REG_FD(exp2) REG_FD(exp10) REG_FD(expm1) REG_FD(log) REG_FD(log2)
    REG_FD(log10) REG_FD(log1p) REG_FD(logb) REG_FD(sqrt) REG_FD(cbrt) REG_FD(rsqrt) REG_FD(rcbrt) REG_FD(fabs) REG_FD(floor)
    REG_FD(ceil) REG_FD(trunc) REG_FD(round) REG_FD(rint) REG_FD(nearbyint) REG_FD(erf) REG_FD(erfc) REG_FD(erfinv)
    REG_FD(erfcinv) REG_FD(erfcx) REG_FD(normcdf) REG_FD(normcdfinv) REG_FD(tgamma) REG_FD(lgamma) REG_FD(sinpi) REG_FD(cospi)
    REG_FD(tanpi) REG_FD(asinpi) REG_FD(acospi) REG_FD(atanpi) REG_FD(saturate) REG_FD(rcp) REG_FD(j0) REG_FD(j1) REG_FD(y0)
    REG_FD(y1) REG_FD(atan2) REG_FD(pow) REG_FD(powr) REG_FD(hypot) REG_FD(fmod) REG_FD(remainder) REG_FD(fmin) REG_FD(fmax)
    REG_FD(fdim) REG_FD(copysign) REG_FD(nextafter) REG_FD(atan2pi) REG_FD(fdivide) REG_FD(fma) REG_FD(norm3d)
    REG_FD(rnorm3d) REG_FD(ldexp) REG_FD(scalbn) REG_FD(pown) REG_FD(powi) REG_FD(rootn) REG_FD(ilogb) REG_FD(frexp)
    REG_FD(modf) REG_FD(sincos) REG_FD(sincospi) REG_FD(remquo) REG_FD(isnan) REG_FD(isinf) REG_FD(isfinite) REG_FD(signbit)
#undef REG_FD
    // Variantes libdevice à arrondi explicite (approximées par l'arrondi par défaut)
    for (const char* rm : {"rn", "rz", "ru", "rd"}) {
      std::string s = rm;
      tb->add("fadd_" + s, nf_add_rn); tb->add("dadd_" + s, nd_add_rn);
      tb->add("fmul_" + s, nf_mul_rn); tb->add("dmul_" + s, nd_mul_rn);
      tb->add("fdiv_" + s, nf_div_rn); tb->add("ddiv_" + s, nd_div_rn);
      tb->add("fmaf_" + s, nf_fma); tb->add("fma_" + s, nd_fma);
      tb->add("frcp_" + s, nf_rcp); tb->add("drcp_" + s, nd_rcp);
      tb->add("fsqrt_" + s, nf_sqrt); tb->add("dsqrt_" + s, nd_sqrt);
    }
    tb->add("finitef", nf_isfinite);
    tb->add("isinfd", nd_isinf);
    tb->add("isnand", nd_isnan);
    tb->add("isfinited", nd_isfinite);
    tb->add("signbitd", nd_signbit);
    tb->add("powif", nf_powi);
    tb->add("fdividef", nf_fdivide);
    tb->add("abs", ni_abs); tb->add("llabs", ni_llabs);
    tb->add("min", ni_min); tb->add("max", ni_max); tb->add("umin", ni_umin); tb->add("umax", ni_umax);
    tb->add("llmin", ni_llmin); tb->add("llmax", ni_llmax); tb->add("ullmin", ni_ullmin); tb->add("ullmax", ni_ullmax);
    tb->add("popc", ni_popc); tb->add("popcll", ni_popcll); tb->add("clz", ni_clz); tb->add("clzll", ni_clzll);
    tb->add("ffs", ni_ffs); tb->add("ffsll", ni_ffsll); tb->add("brev", ni_brev); tb->add("brevll", ni_brevll);
    tb->add("mulhi", ni_mulhi); tb->add("umulhi", ni_umulhi); tb->add("mul64hi", ni_mul64hi); tb->add("umul64hi", ni_umul64hi);
    tb->add("mul24", ni_mul24); tb->add("umul24", ni_umul24); tb->add("hadd", ni_hadd); tb->add("rhadd", ni_rhadd);
    tb->add("uhadd", ni_uhadd); tb->add("urhadd", ni_urhadd); tb->add("sad", ni_sad); tb->add("usad", ni_usad);
    tb->add("byte_perm", ni_byte_perm);
    tb->add("float2int_rn", nc_float2int_rn); tb->add("float2int_rz", nc_float2int_rz);
    tb->add("float2int_rd", nc_float2int_rd); tb->add("float2int_ru", nc_float2int_ru);
    tb->add("float2uint_rn", nc_float2uint_rn); tb->add("float2uint_rz", nc_float2uint_rz);
    tb->add("int2float_rn", nc_int2float_rn); tb->add("uint2float_rn", nc_uint2float_rn);
    tb->add("double2float_rn", nc_double2float_rn); tb->add("float_as_int", nc_float_as_int);
    tb->add("int_as_float", nc_float_as_int); tb->add("float_as_uint", nc_float_as_int); tb->add("uint_as_float", nc_float_as_int);
    tb->add("double_as_longlong", nc_double_as_longlong); tb->add("longlong_as_double", nc_double_as_longlong);
    tb->add("double2hiint", nc_double2hiint); tb->add("double2loint", nc_double2loint);
    tb->add("hiloint2double", nc_hiloint2double); tb->add("float2half_rn", nc_float2half_rn);
    tb->add("half2float", nc_half2float);
    // Bibliothèque C / CUDA
    tb->add("vprintf", n_vprintf);
    tb->add("malloc", n_malloc);
    tb->add("free", n_free);
    tb->add("__assertfail", n_assertfail);
    tb->add("__assert_fail", n_assertfail);
    return tb;
  }();
  return *t;
}

}  // namespace

int native_lookup(const std::string& name) {
  Table& t = table();
  auto it = t.idx.find(name);
  if (it != t.idx.end()) return it->second;
  for (const char* pfx : {"__nv_fast_", "__nv_", "__ocml_", "_Z"}) {
    size_t n = strlen(pfx);
    if (name.compare(0, n, pfx) != 0) continue;
    std::string rest = name.substr(n);
    if (std::string(pfx) == "_Z") {
      // Nom C++ mangé simple : _Z<len><nom><types> (ex. _Z3sinf, _Z4sqrtd)
      size_t k = 0;
      while (k < rest.size() && isdigit((unsigned char)rest[k])) k++;
      if (k == 0) continue;
      size_t len = (size_t)atoi(rest.substr(0, k).c_str());
      std::string base = rest.substr(k, len);
      std::string args = rest.substr(k + len);
      bool all_f = !args.empty() && args.find_first_not_of('f') == std::string::npos;
      bool all_d = !args.empty() && args.find_first_not_of('d') == std::string::npos;
      if (all_f) { it = t.idx.find(base + "f"); if (it != t.idx.end()) return it->second; }
      if (all_d) { it = t.idx.find(base); if (it != t.idx.end()) return it->second; }
      continue;
    }
    // __ocml_sin_f32 / __ocml_sin_f64
    if (std::string(pfx) == "__ocml_") {
      if (rest.size() > 4 && rest.compare(rest.size() - 4, 4, "_f32") == 0) {
        it = t.idx.find(rest.substr(0, rest.size() - 4) + "f");
        if (it != t.idx.end()) return it->second;
      }
      if (rest.size() > 4 && rest.compare(rest.size() - 4, 4, "_f64") == 0) {
        it = t.idx.find(rest.substr(0, rest.size() - 4));
        if (it != t.idx.end()) return it->second;
      }
      continue;
    }
    it = t.idx.find(rest);
    if (it != t.idx.end()) return it->second;
  }
  return -1;
}

NativeFn native_fn(int id) {
  Table& t = table();
  if (id < 0 || id >= (int)t.fns.size()) return nullptr;
  return t.fns[(size_t)id];
}

}  // namespace gpuemu::ptx
