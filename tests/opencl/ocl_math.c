/* gpuemu — test OpenCL : fonctions mathématiques, conversions, entiers,
 * demi-précision, géométrie et relations (comparées à la libm de l'hôte) */
#include "ocl_test.h"

#define NF 34
static const char* kSrc =
    "__kernel void m1(__global const float* x, __global float* o) {\n"
    "  size_t i = get_global_id(0);\n"
    "  float v = x[i];\n"
    "  __global float* r = o + i * 34;\n"
    "  int e; float ip; float cs;\n"
    "  r[0] = sin(v); r[1] = cos(v); r[2] = tan(v); r[3] = asin(v); r[4] = acos(v); r[5] = atan(v);\n"
    "  r[6] = sinh(v); r[7] = cosh(v); r[8] = tanh(v); r[9] = asinh(v); r[10] = acosh(1.0f + v); r[11] = atanh(v);\n"
    "  r[12] = exp(v); r[13] = exp2(v); r[14] = exp10(v); r[15] = expm1(v); r[16] = log(v); r[17] = log2(v);\n"
    "  r[18] = log10(v); r[19] = log1p(v); r[20] = cbrt(v); r[21] = sqrt(v); r[22] = rsqrt(v); r[23] = erf(v);\n"
    "  r[24] = tgamma(v); r[25] = pow(v, 2.5f); r[26] = atan2(v, 0.3f); r[27] = hypot(v, 2.0f);\n"
    "  r[28] = frexp(v * 100.0f, &e) + e; r[29] = modf(v * 7.0f, &ip) + ip * 10.0f; r[30] = sincos(v, &cs) + cs * 10.0f;\n"
    "  r[31] = fract(v * 3.0f, &ip); r[32] = sinpi(v); r[33] = pown(v, 3) + rootn(v, 3);\n"
    "}\n"
    "__kernel void m4(__global const float4* x, __global float4* o) {\n"
    "  size_t i = get_global_id(0);\n"
    "  float4 v = x[i];\n"
    "  o[4 * i] = sin(v); o[4 * i + 1] = exp(v); o[4 * i + 2] = fmax(v, 0.5f); o[4 * i + 3] = mix(v, v * 2.0f, 0.25f);\n"
    "}\n"
    "__kernel void conv(__global const float* f, __global int* o, __global half* h, __global float* hb) {\n"
    "  size_t i = get_global_id(0);\n"
    "  float v = f[i];\n"
    "  __global int* r = o + i * 8;\n"
    "  r[0] = convert_int_sat(v); r[1] = convert_int_sat_rte(v); r[2] = convert_int_sat_rtp(v); r[3] = convert_int_sat_rtn(v);\n"
    "  r[4] = convert_uchar_sat(v); r[5] = convert_char_sat_rte(v); r[6] = convert_short_sat(v); r[7] = (int)convert_uint_sat(v);\n"
    "  vstore_half_rte(v, 2 * i, h); vstore_half_rtz(v, 2 * i + 1, h);\n"
    "  hb[2 * i] = vload_half(2 * i, h); hb[2 * i + 1] = vload_half(2 * i + 1, h);\n"
    "}\n"
    "__kernel void ints(__global const int* a, __global const int* b, __global int* o, __global long* ol) {\n"
    "  size_t i = get_global_id(0);\n"
    "  int x = a[i], y = b[i];\n"
    "  __global int* r = o + i * 14;\n"
    "  r[0] = mul_hi(x, y); r[1] = mad_sat(x, y, 7); r[2] = rotate(x, y); r[3] = clz(x); r[4] = popcount(x);\n"
    "  r[5] = add_sat(x, y); r[6] = sub_sat(x, y); r[7] = hadd(x, y); r[8] = rhadd(x, y); r[9] = (int)abs_diff(x, y);\n"
    "  r[10] = (int)abs(x); r[11] = max(x, y) ^ min(x, y); r[12] = clamp(x, -100, 100); r[13] = ctz(x);\n"
    "  ol[i] = upsample(x, (uint)y);\n"
    "}\n"
    "__kernel void vec(__global float* o, __global int* oi) {\n"
    "  float4 a = (float4)(1.0f, -2.0f, 3.0f, 0.5f), b = (float4)(0.0f, 4.0f, -1.0f, 2.0f);\n"
    "  float3 c = cross(a.xyz, b.xyz);\n"
    "  o[0] = dot(a, b); o[1] = length(a); o[2] = distance(a, b); o[3] = normalize(a).y;\n"
    "  o[4] = c.x; o[5] = c.y; o[6] = c.z; o[7] = length((float2)(3e30f, 4e30f));\n"
    "  float4 s = shuffle(a, (uint4)(3, 2, 1, 0)); o[8] = s.x; o[9] = s.w;\n"
    "  float4 s2 = shuffle2(a, b, (uint4)(4, 1, 6, 3)); o[10] = s2.x + 10.0f * s2.z;\n"
    "  float4 sel = select(a, b, (int4)(-1, 0, -1, 0)); o[11] = sel.x + sel.y + sel.z + sel.w;\n"
    "  o[12] = smoothstep(0.0f, 2.0f, 1.0f); o[13] = clamp(5.0f, 0.0f, 2.0f); o[14] = sign(-3.0f); o[15] = degrees(M_PI_F);\n"
    "  float4 n = (float4)(NAN, INFINITY, -0.0f, 1.0f);\n"
    "  int4 in = isnan(n), ii = isinf(n), sb = signbit(n);\n"
    "  oi[0] = in.x; oi[1] = in.y; oi[2] = ii.y; oi[3] = sb.z; oi[4] = sb.w; oi[5] = isnan(NAN); oi[6] = any(in); oi[7] = all(in);\n"
    "  oi[8] = (int)convert_float_rtz(16777217); oi[9] = (int)convert_float_rtp(16777217); oi[10] = convert_int(vload4(1, (__global float*)o + 0).x);\n"
    "  char4 cc = convert_char4_sat((int4)(-1000, 1000, 5, -5)); oi[11] = cc.x; oi[12] = cc.y; oi[13] = cc.z + cc.w;\n"
    "  oi[14] = as_int(nan(0u)) == 0x7fc00000; oi[15] = isequal(1.0f, 1.0f) + isless(2.0f, 1.0f) * 10;\n"
    "}\n";

static int g_dev_fail;
static void check_close(const char* what, int idx, double got, double ref, double rtol) {
  if (isnan(ref) && isnan(got)) return;
  if (isinf(ref) && got == ref) return;
  double tol = rtol * fabs(ref) + 1e-6;
  if (!(fabs(got - ref) <= tol)) {
    if (g_dev_fail++ < 8) EXPECT(0, "%s[%d] = %.9g, attendu %.9g", what, idx, got, ref);
    else g_failures++;
  }
}

static double sat(double v, double lo, double hi) { return isnan(v) ? 0 : v < lo ? lo : v > hi ? hi : v; }

static void run(ocl_env* e) {
  cl_int err;
  g_dev_fail = 0;
  cl_program p = ocl_build(e, kSrc, NULL);

  /* --- Fonctions mathématiques ------------------------------------------ */
  enum { NX = 64 };
  float x[NX];
  for (int i = 0; i < NX; i++) x[i] = 0.05f + 0.9f * (float)i / NX;
  cl_mem dx = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof x, x, &err);
  cl_mem dout = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * NX * NF, NULL, &err);
  cl_kernel k = clCreateKernel(p, "m1", &err);
  CHECK_ERR(err, "clCreateKernel m1");
  CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &dx));
  CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &dout));
  size_t G = NX;
  CHECK(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &G, NULL, 0, NULL, NULL));
  float* o = (float*)malloc(sizeof(float) * NX * NF);
  CHECK(clEnqueueReadBuffer(e->q, dout, CL_TRUE, 0, sizeof(float) * NX * NF, o, 0, NULL, NULL));
  for (int i = 0; i < NX; i++) {
    double v = x[i];
    float* r = o + i * NF;
    int ex;
    double ipd;
    double ref[NF] = {sin(v), cos(v), tan(v), asin(v), acos(v), atan(v), sinh(v), cosh(v), tanh(v), asinh(v),
                      acosh(1.0 + v), atanh(v), exp(v), exp2(v), pow(10.0, v), expm1(v), log(v), log2(v),
                      log10(v), log1p(v), cbrt(v), sqrt(v), 1.0 / sqrt(v), erf(v), tgamma(v), pow(v, 2.5),
                      atan2(v, 0.3), hypot(v, 2.0), 0, 0, sin(v) + cos(v) * 10.0, 0, sin(M_PI * v),
                      v * v * v + cbrt(v)};
    double fr = frexp((double)(x[i] * 100.0f), &ex);
    ref[28] = fr + ex;
    double mf = modf((double)(x[i] * 7.0f), &ipd);
    ref[29] = mf + ipd * 10.0;
    double t3 = (double)(x[i] * 3.0f);
    ref[31] = t3 - floor(t3);
    for (int f = 0; f < NF; f++) check_close("math", i * 100 + f, r[f], ref[f], 2e-6);
  }
  free(o);
  clReleaseKernel(k);

  /* --- Versions vectorielles -------------------------------------------- */
  cl_kernel k4 = clCreateKernel(p, "m4", &err);
  CHECK_ERR(err, "clCreateKernel m4");
  cl_mem d4 = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * NX * 4, NULL, &err);
  CHECK(clSetKernelArg(k4, 0, sizeof(cl_mem), &dx));
  CHECK(clSetKernelArg(k4, 1, sizeof(cl_mem), &d4));
  G = NX / 4;
  CHECK(clEnqueueNDRangeKernel(e->q, k4, 1, NULL, &G, NULL, 0, NULL, NULL));
  float o4[NX * 4];
  CHECK(clEnqueueReadBuffer(e->q, d4, CL_TRUE, 0, sizeof o4, o4, 0, NULL, NULL));
  for (int i = 0; i < NX / 4; i++)
    for (int c = 0; c < 4; c++) {
      double v = x[4 * i + c];
      check_close("sin4", i, o4[16 * i + c], sin(v), 2e-6);
      check_close("exp4", i, o4[16 * i + 4 + c], exp(v), 2e-6);
      check_close("fmax4", i, o4[16 * i + 8 + c], v > 0.5 ? v : 0.5, 0);
      check_close("mix4", i, o4[16 * i + 12 + c], v + v * 0.25, 1e-6);
    }
  clReleaseKernel(k4);
  clReleaseMemObject(d4);

  /* --- Conversions et demi-précision ------------------------------------ */
  enum { NC = 16 };
  float cv[NC] = {0.5f, 1.5f, 2.5f, -0.5f, -1.5f, 3.7f, -3.7f, 1e10f, -1e10f, NAN, INFINITY, -INFINITY,
                  300.0f, -200.0f, 65519.0f, 1.0f / 3.0f};
  cl_mem dcv = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof cv, cv, &err);
  cl_mem dco = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(cl_int) * NC * 8, NULL, &err);
  cl_mem dh = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(cl_half) * NC * 2, NULL, &err);
  cl_mem dhb = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * NC * 2, NULL, &err);
  cl_kernel kc = clCreateKernel(p, "conv", &err);
  CHECK_ERR(err, "clCreateKernel conv");
  CHECK(clSetKernelArg(kc, 0, sizeof(cl_mem), &dcv));
  CHECK(clSetKernelArg(kc, 1, sizeof(cl_mem), &dco));
  CHECK(clSetKernelArg(kc, 2, sizeof(cl_mem), &dh));
  CHECK(clSetKernelArg(kc, 3, sizeof(cl_mem), &dhb));
  G = NC;
  CHECK(clEnqueueNDRangeKernel(e->q, kc, 1, NULL, &G, NULL, 0, NULL, NULL));
  cl_int co[NC * 8];
  float hb[NC * 2];
  CHECK(clEnqueueReadBuffer(e->q, dco, CL_TRUE, 0, sizeof co, co, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dhb, CL_TRUE, 0, sizeof hb, hb, 0, NULL, NULL));
  for (int i = 0; i < NC; i++) {
    double v = cv[i];
    const double I32 = 2147483647.0;
    double ref[8] = {sat(trunc(v), -I32 - 1, I32), sat(nearbyint(v), -I32 - 1, I32), sat(ceil(v), -I32 - 1, I32),
                     sat(floor(v), -I32 - 1, I32), sat(trunc(v), 0, 255), sat(nearbyint(v), -128, 127),
                     sat(trunc(v), -32768, 32767), 0};
    double u = sat(trunc(v), 0, 4294967295.0);
    ref[7] = (double)(cl_int)(cl_uint)u;
    for (int c = 0; c < 8; c++)
      if (co[i * 8 + c] != (cl_int)ref[c]) EXPECT(0, "conversion %d de %g : %d, attendu %d", c, v, co[i * 8 + c], (int)ref[c]);
    /* demi-précision : rte = arrondi au plus proche, rtz = vers zéro */
    float hrte = hb[2 * i], hrtz = hb[2 * i + 1];
    if (isnan(v)) {
      EXPECT(isnan(hrte) && isnan(hrtz), "half(NaN)");
    } else {
      _Float16 h = (_Float16)cv[i];
      EXPECT(hrte == (float)h, "vstore_half_rte(%g) = %g, attendu %g", v, hrte, (float)h);
      double want_rtz_ovf = v > 0 ? 65504.0 : -65504.0;
      EXPECT(isinf(v) ? hrtz == v : fabs(v) >= 65520.0 ? hrtz == want_rtz_ovf : (fabs(hrtz) <= fabs(v) && fabs(hrtz - hrte) <= fabs(v) * 1e-3),
             "vstore_half_rtz(%g) = %g", v, hrtz);
    }
  }
  clReleaseKernel(kc);

  /* --- Entiers ------------------------------------------------------------ */
  enum { NI = 8 };
  cl_int a[NI] = {0x7fffffff, -5, 123456789, -2147483647 - 1, 0x00f0, 7, -100, 1 << 20};
  cl_int b[NI] = {2, 3, -987654, 1, 4, 31, 100, 3};
  cl_mem da = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof a, a, &err);
  cl_mem db = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof b, b, &err);
  cl_mem dio = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(cl_int) * NI * 14, NULL, &err);
  cl_mem dlo = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(cl_long) * NI, NULL, &err);
  cl_kernel ki = clCreateKernel(p, "ints", &err);
  CHECK_ERR(err, "clCreateKernel ints");
  CHECK(clSetKernelArg(ki, 0, sizeof(cl_mem), &da));
  CHECK(clSetKernelArg(ki, 1, sizeof(cl_mem), &db));
  CHECK(clSetKernelArg(ki, 2, sizeof(cl_mem), &dio));
  CHECK(clSetKernelArg(ki, 3, sizeof(cl_mem), &dlo));
  G = NI;
  CHECK(clEnqueueNDRangeKernel(e->q, ki, 1, NULL, &G, NULL, 0, NULL, NULL));
  cl_int io[NI * 14];
  cl_long lo[NI];
  CHECK(clEnqueueReadBuffer(e->q, dio, CL_TRUE, 0, sizeof io, io, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dlo, CL_TRUE, 0, sizeof lo, lo, 0, NULL, NULL));
  for (int i = 0; i < NI; i++) {
    long long x = a[i], y = b[i];
    long long ms = x * y + 7;
    unsigned ux = (unsigned)x;
    unsigned s = (unsigned)y & 31;
    long long ref[14] = {(x * y) >> 32,
                         ms > 2147483647LL ? 2147483647LL : ms < -2147483648LL ? -2147483648LL : ms,
                         (cl_int)(s ? (ux << s) | (ux >> (32 - s)) : ux),
                         ux ? __builtin_clz(ux) : 32,
                         __builtin_popcount(ux),
                         x + y > 2147483647LL ? 2147483647LL : x + y < -2147483648LL ? -2147483648LL : x + y,
                         x - y > 2147483647LL ? 2147483647LL : x - y < -2147483648LL ? -2147483648LL : x - y,
                         (x + y) >> 1,
                         (x + y + 1) >> 1,
                         (cl_int)(unsigned)(x > y ? x - y : y - x),
                         (cl_int)(unsigned)(x < 0 ? -x : x),
                         (cl_int)((x > y ? x : y) ^ (x < y ? x : y)),
                         x < -100 ? -100 : x > 100 ? 100 : x,
                         ux ? __builtin_ctz(ux) : 32};
    for (int c = 0; c < 14; c++)
      if (io[i * 14 + c] != (cl_int)ref[c])
        EXPECT(0, "entier %d (a=%d b=%d) : %d, attendu %d", c, a[i], b[i], io[i * 14 + c], (cl_int)ref[c]);
    long long up = (long long)(((unsigned long long)(unsigned)a[i] << 32) | (unsigned)b[i]);
    EXPECT(lo[i] == up, "upsample(%d, %u) = %lld", a[i], (unsigned)b[i], (long long)lo[i]);
  }
  clReleaseKernel(ki);

  /* --- Vecteurs, géométrie, relations ------------------------------------ */
  cl_mem dvo = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(float) * 16, NULL, &err);
  cl_mem dvi = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(cl_int) * 16, NULL, &err);
  cl_kernel kv = clCreateKernel(p, "vec", &err);
  CHECK_ERR(err, "clCreateKernel vec");
  CHECK(clSetKernelArg(kv, 0, sizeof(cl_mem), &dvo));
  CHECK(clSetKernelArg(kv, 1, sizeof(cl_mem), &dvi));
  G = 1;
  CHECK(clEnqueueNDRangeKernel(e->q, kv, 1, NULL, &G, NULL, 0, NULL, NULL));
  float vo[16];
  cl_int vi[16];
  CHECK(clEnqueueReadBuffer(e->q, dvo, CL_TRUE, 0, sizeof vo, vo, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dvi, CL_TRUE, 0, sizeof vi, vi, 0, NULL, NULL));
  double la = sqrt(1 + 4 + 9 + 0.25);
  double vref[16] = {1 * 0 + (-2) * 4 + 3 * (-1) + 0.5 * 2, la, sqrt(1 + 36 + 16 + 2.25), -2 / la,
                     (-2) * (-1) - 3 * 4, 3 * 0 - 1 * (-1), 1 * 4 - (-2) * 0, 5e30, 0.5, 1,
                     0.0 + 10.0 * (-1), 0 + (-2) + (-1) + 0.5, 0.5, 2, -1, 180};
  for (int i = 0; i < 16; i++) check_close("vec", i, vo[i], vref[i], 1e-6);
  cl_int iref[16] = {-1, 0, -1, -1, 0, 1, 1, 0, 16777216, 16777218, -10, -128, 127, 0, 1, 1};
  for (int i = 0; i < 16; i++) EXPECT(vi[i] == iref[i], "relation/conversion %d : %d, attendu %d", i, vi[i], iref[i]);
  clReleaseKernel(kv);

  clReleaseMemObject(dx); clReleaseMemObject(dout); clReleaseMemObject(dcv); clReleaseMemObject(dco);
  clReleaseMemObject(dh); clReleaseMemObject(dhb); clReleaseMemObject(da); clReleaseMemObject(db);
  clReleaseMemObject(dio); clReleaseMemObject(dlo); clReleaseMemObject(dvo); clReleaseMemObject(dvi);
  clReleaseProgram(p);
}

int main(void) { return ocl_run_all("math", run, 0); }
