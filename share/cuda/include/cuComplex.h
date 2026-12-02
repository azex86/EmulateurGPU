/* gpuemu — nombres complexes CUDA (cuComplex.h) */
#ifndef __GPUEMU_CUCOMPLEX_H__
#define __GPUEMU_CUCOMPLEX_H__
#include <math.h>
#include "vector_types.h"
typedef float2 cuFloatComplex;
typedef double2 cuDoubleComplex;
typedef cuFloatComplex cuComplex;
#define __GE_CHD static __inline__ __host__ __device__
__GE_CHD float cuCrealf(cuFloatComplex x) { return x.x; }
__GE_CHD float cuCimagf(cuFloatComplex x) { return x.y; }
__GE_CHD cuFloatComplex make_cuFloatComplex(float r, float i) { cuFloatComplex c; c.x = r; c.y = i; return c; }
__GE_CHD cuFloatComplex cuConjf(cuFloatComplex x) { return make_cuFloatComplex(x.x, -x.y); }
__GE_CHD cuFloatComplex cuCaddf(cuFloatComplex a, cuFloatComplex b) { return make_cuFloatComplex(a.x + b.x, a.y + b.y); }
__GE_CHD cuFloatComplex cuCsubf(cuFloatComplex a, cuFloatComplex b) { return make_cuFloatComplex(a.x - b.x, a.y - b.y); }
__GE_CHD cuFloatComplex cuCmulf(cuFloatComplex a, cuFloatComplex b) { return make_cuFloatComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
__GE_CHD cuFloatComplex cuCdivf(cuFloatComplex a, cuFloatComplex b) { float d = b.x * b.x + b.y * b.y; return make_cuFloatComplex((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d); }
__GE_CHD float cuCabsf(cuFloatComplex x) { return sqrtf(x.x * x.x + x.y * x.y); }
__GE_CHD double cuCreal(cuDoubleComplex x) { return x.x; }
__GE_CHD double cuCimag(cuDoubleComplex x) { return x.y; }
__GE_CHD cuDoubleComplex make_cuDoubleComplex(double r, double i) { cuDoubleComplex c; c.x = r; c.y = i; return c; }
__GE_CHD cuDoubleComplex cuConj(cuDoubleComplex x) { return make_cuDoubleComplex(x.x, -x.y); }
__GE_CHD cuDoubleComplex cuCadd(cuDoubleComplex a, cuDoubleComplex b) { return make_cuDoubleComplex(a.x + b.x, a.y + b.y); }
__GE_CHD cuDoubleComplex cuCsub(cuDoubleComplex a, cuDoubleComplex b) { return make_cuDoubleComplex(a.x - b.x, a.y - b.y); }
__GE_CHD cuDoubleComplex cuCmul(cuDoubleComplex a, cuDoubleComplex b) { return make_cuDoubleComplex(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
__GE_CHD cuDoubleComplex cuCdiv(cuDoubleComplex a, cuDoubleComplex b) { double d = b.x * b.x + b.y * b.y; return make_cuDoubleComplex((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d); }
__GE_CHD double cuCabs(cuDoubleComplex x) { return sqrt(x.x * x.x + x.y * x.y); }
__GE_CHD cuComplex make_cuComplex(float x, float y) { return make_cuFloatComplex(x, y); }
__GE_CHD cuDoubleComplex cuComplexFloatToDouble(cuFloatComplex c) { return make_cuDoubleComplex((double)c.x, (double)c.y); }
__GE_CHD cuFloatComplex cuComplexDoubleToFloat(cuDoubleComplex c) { return make_cuFloatComplex((float)c.x, (float)c.y); }
#undef __GE_CHD
#endif
