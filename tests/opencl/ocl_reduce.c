/* gpuemu — test OpenCL : réductions (mémoire __local + barrier, tableau __local
 * statique, fonctions collectives work_group_* et sub_group_* d'OpenCL 2.0) */
#include "ocl_test.h"

static const char* kSrc =
    "__kernel void reduce_arg(__global const uint* in, __global uint* partial, __local uint* scratch, uint n) {\n"
    "  uint lid = get_local_id(0), gid = get_global_id(0), ls = get_local_size(0);\n"
    "  scratch[lid] = gid < n ? in[gid] : 0;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  for (uint s = ls / 2; s > 0; s >>= 1) {\n"
    "    if (lid < s) scratch[lid] += scratch[lid + s];\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  if (lid == 0) partial[get_group_id(0)] = scratch[0];\n"
    "}\n"
    "__kernel __attribute__((reqd_work_group_size(128, 1, 1)))\n"
    "void reduce_static(__global const float* in, __global float* partial, __local float* extra) {\n"
    "  __local float tile[128];\n"
    "  uint lid = get_local_id(0);\n"
    "  tile[lid] = in[get_global_id(0)];\n"
    "  extra[lid] = 1.0f;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  for (uint s = 64; s > 0; s >>= 1) {\n"
    "    if (lid < s) { tile[lid] += tile[lid + s]; extra[lid] += extra[lid + s]; }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  if (lid == 0) partial[get_group_id(0)] = tile[0] + 1000.0f * (extra[0] - 128.0f);\n"
    "}\n";

static const char* kSrc20 =
    "__kernel void wg(__global const int* in, __global int* out, __global int* scan, __global int* sg) {\n"
    "  int x = in[get_global_id(0)];\n"
    "  int r = work_group_reduce_add(x);\n"
    "  int mx = work_group_reduce_max(x);\n"
    "  int b = work_group_broadcast(x, 5);\n"
    "  scan[get_global_id(0)] = work_group_scan_inclusive_add(x) - work_group_scan_exclusive_add(x) - x;\n"
    "  sg[get_global_id(0)] = sub_group_reduce_add(1) * 1000 + (int)get_sub_group_local_id();\n"
    "  if (get_local_id(0) == 0) { out[3 * get_group_id(0)] = r; out[3 * get_group_id(0) + 1] = mx;\n"
    "                              out[3 * get_group_id(0) + 2] = b; }\n"
    "}\n";

static void run(ocl_env* e) {
  cl_int err;
  const cl_uint n = 100000;
  cl_uint* in = (cl_uint*)malloc(n * sizeof(cl_uint));
  unsigned long long expect = 0;
  for (cl_uint i = 0; i < n; i++) {
    in[i] = (i * 2654435761u) % 1000;
    expect += in[i];
  }
  cl_program p = ocl_build(e, kSrc, NULL);
  cl_kernel k = clCreateKernel(p, "reduce_arg", &err);
  CHECK_ERR(err, "clCreateKernel");
  size_t L = 256, G = (n + L - 1) / L * L, ng = G / L;
  cl_mem din = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * sizeof(cl_uint), in, &err);
  cl_mem dpart = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, ng * sizeof(cl_uint), NULL, &err);
  CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &din));
  CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &dpart));
  CHECK(clSetKernelArg(k, 2, L * sizeof(cl_uint), NULL));
  EXPECT(clSetKernelArg(k, 2, 0, NULL) == CL_INVALID_ARG_SIZE, "argument __local de taille 0 accepté");
  EXPECT(clSetKernelArg(k, 2, 4, &n) == CL_INVALID_ARG_VALUE, "argument __local non nul accepté");
  CHECK(clSetKernelArg(k, 2, L * sizeof(cl_uint), NULL));
  CHECK(clSetKernelArg(k, 3, sizeof(cl_uint), &n));
  cl_ulong lm = 0;
  CHECK(clGetKernelWorkGroupInfo(k, e->dev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof lm, &lm, NULL));
  EXPECT(lm >= L * sizeof(cl_uint), "CL_KERNEL_LOCAL_MEM_SIZE = %llu", (unsigned long long)lm);
  CHECK(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &G, &L, 0, NULL, NULL));
  cl_uint* part = (cl_uint*)malloc(ng * sizeof(cl_uint));
  CHECK(clEnqueueReadBuffer(e->q, dpart, CL_TRUE, 0, ng * sizeof(cl_uint), part, 0, NULL, NULL));
  unsigned long long got = 0;
  for (size_t i = 0; i < ng; i++) got += part[i];
  EXPECT(got == expect, "réduction (__local en argument) : %llu, attendu %llu", got, expect);

  /* Tableau __local statique + argument __local, taille de groupe imposée */
  cl_kernel k2 = clCreateKernel(p, "reduce_static", &err);
  CHECK_ERR(err, "clCreateKernel reduce_static");
  size_t cw[3];
  CHECK(clGetKernelWorkGroupInfo(k2, e->dev, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof cw, cw, NULL));
  EXPECT(cw[0] == 128 && cw[1] == 1 && cw[2] == 1, "reqd_work_group_size = %zu,%zu,%zu", cw[0], cw[1], cw[2]);
  const size_t n2 = 128 * 64;
  float* fin = (float*)malloc(n2 * sizeof(float));
  double fexp = 0;
  for (size_t i = 0; i < n2; i++) {
    fin[i] = (float)(i % 17) * 0.25f;
    fexp += fin[i];
  }
  cl_mem dfin = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n2 * sizeof(float), fin, &err);
  cl_mem dfp = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, 64 * sizeof(float), NULL, &err);
  CHECK(clSetKernelArg(k2, 0, sizeof(cl_mem), &dfin));
  CHECK(clSetKernelArg(k2, 1, sizeof(cl_mem), &dfp));
  CHECK(clSetKernelArg(k2, 2, 128 * sizeof(float), NULL));
  size_t G2 = n2, L2 = 64;
  EXPECT(clEnqueueNDRangeKernel(e->q, k2, 1, NULL, &G2, &L2, 0, NULL, NULL) == CL_INVALID_WORK_GROUP_SIZE,
         "taille locale contraire à reqd_work_group_size acceptée");
  CHECK(clEnqueueNDRangeKernel(e->q, k2, 1, NULL, &G2, NULL, 0, NULL, NULL));
  float fp[64];
  CHECK(clEnqueueReadBuffer(e->q, dfp, CL_TRUE, 0, sizeof fp, fp, 0, NULL, NULL));
  double fgot = 0;
  for (int i = 0; i < 64; i++) fgot += fp[i];
  EXPECT(fabs(fgot - fexp) < 1e-3, "réduction (__local statique) : %f, attendu %f", fgot, fexp);

  /* OpenCL 2.0 : fonctions collectives */
  cl_bool coll = CL_FALSE;
  char ver[64] = {0};
  clGetDeviceInfo(e->dev, CL_DEVICE_OPENCL_C_VERSION, sizeof ver, ver, NULL);
  clGetDeviceInfo(e->dev, CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT, sizeof coll, &coll, NULL);
  if (coll || strstr(ver, "2.0")) {
    cl_program p3 = ocl_build(e, kSrc20, "-cl-std=CL2.0");
    cl_kernel k3 = clCreateKernel(p3, "wg", &err);
    CHECK_ERR(err, "clCreateKernel wg");
    const size_t N3 = 4 * 200, L3 = 200;  /* 200 = 6 sous-groupes complets + 1 partiel */
    cl_int* iin = (cl_int*)malloc(N3 * sizeof(cl_int));
    for (size_t i = 0; i < N3; i++) iin[i] = (cl_int)((i * 37) % 101) - 20;
    cl_mem d1 = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, N3 * sizeof(cl_int), iin, &err);
    cl_mem d2 = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, 12 * sizeof(cl_int), NULL, &err);
    cl_mem d3 = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, N3 * sizeof(cl_int), NULL, &err);
    cl_mem d4 = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, N3 * sizeof(cl_int), NULL, &err);
    CHECK(clSetKernelArg(k3, 0, sizeof(cl_mem), &d1));
    CHECK(clSetKernelArg(k3, 1, sizeof(cl_mem), &d2));
    CHECK(clSetKernelArg(k3, 2, sizeof(cl_mem), &d3));
    CHECK(clSetKernelArg(k3, 3, sizeof(cl_mem), &d4));
    size_t lws = L3;
    if (lws > 256) lws = 256;
    CHECK(clEnqueueNDRangeKernel(e->q, k3, 1, NULL, &N3, &lws, 0, NULL, NULL));
    cl_int out[12], *scan = (cl_int*)malloc(N3 * sizeof(cl_int)), *sg = (cl_int*)malloc(N3 * sizeof(cl_int));
    CHECK(clEnqueueReadBuffer(e->q, d2, CL_TRUE, 0, sizeof out, out, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, d3, CL_TRUE, 0, N3 * sizeof(cl_int), scan, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, d4, CL_TRUE, 0, N3 * sizeof(cl_int), sg, 0, NULL, NULL));
    for (int g = 0; g < 4; g++) {
      int s = 0, mx = -1000000;
      for (size_t i = 0; i < L3; i++) {
        int v = iin[g * L3 + i];
        s += v;
        if (v > mx) mx = v;
      }
      EXPECT(out[3 * g] == s, "work_group_reduce_add[%d] = %d, attendu %d", g, out[3 * g], s);
      EXPECT(out[3 * g + 1] == mx, "work_group_reduce_max[%d] = %d, attendu %d", g, out[3 * g + 1], mx);
      EXPECT(out[3 * g + 2] == iin[g * L3 + 5], "work_group_broadcast[%d] = %d", g, out[3 * g + 2]);
    }
    int bad = 0;
    for (size_t i = 0; i < N3 && bad < 3; i++) {
      if (scan[i] != 0) {
        EXPECT(0, "balayage[%zu] = %d (inclusif - exclusif - x != 0)", i, scan[i]);
        bad++;
      }
      size_t lid = i % L3, sgi = lid / 32;
      int sgsz = (int)((L3 - sgi * 32) < 32 ? L3 - sgi * 32 : 32);
      int want = sgsz * 1000 + (int)(lid % 32);
      if (sg[i] != want && bad < 3) {
        EXPECT(0, "sous-groupe[%zu] = %d, attendu %d", i, sg[i], want);
        bad++;
      }
    }
    clReleaseMemObject(d1);
    clReleaseMemObject(d2);
    clReleaseMemObject(d3);
    clReleaseMemObject(d4);
    clReleaseKernel(k3);
    clReleaseProgram(p3);
    free(iin);
    free(scan);
    free(sg);
  }

  clReleaseMemObject(dfin);
  clReleaseMemObject(dfp);
  clReleaseMemObject(din);
  clReleaseMemObject(dpart);
  clReleaseKernel(k);
  clReleaseKernel(k2);
  clReleaseProgram(p);
  free(in);
  free(part);
  free(fin);
}

int main(void) { return ocl_run_all("reduce", run, 0); }
