/* gpuemu — test OpenCL : multiplication de matrices par tuiles (__local 2D) */
#include "ocl_test.h"

#define TS 16
static const char* kSrc =
    "#define TS 16\n"
    "__kernel void matmul(int M, int N, int K, __global const float* A, __global const float* B, __global float* C) {\n"
    "  __local float As[TS][TS];\n"
    "  __local float Bs[TS][TS];\n"
    "  int lr = get_local_id(1), lc = get_local_id(0);\n"
    "  int row = get_global_id(1), col = get_global_id(0);\n"
    "  float acc = 0.0f;\n"
    "  for (int t = 0; t < K / TS; t++) {\n"
    "    As[lr][lc] = A[row * K + t * TS + lc];\n"
    "    Bs[lr][lc] = B[(t * TS + lr) * N + col];\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < TS; k++) acc = mad(As[lr][k], Bs[k][lc], acc);\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  C[row * N + col] = acc;\n"
    "}\n"
    "__kernel void matmul_vec(__global const float4* A, __global const float4* Bt, __global float* C, int K4, int N) {\n"
    "  int r = get_global_id(1), c = get_global_id(0);\n"
    "  float4 s = (float4)(0.0f);\n"
    "  for (int k = 0; k < K4; k++) s += A[r * K4 + k] * Bt[c * K4 + k];\n"
    "  C[r * N + c] = dot(s, (float4)(1.0f));\n"
    "}\n";

static void run(ocl_env* e) {
  cl_int err;
  const int M = 192, N = 160, K = 128;
  float *A = (float*)malloc(sizeof(float) * M * K), *B = (float*)malloc(sizeof(float) * K * N);
  float *Bt = (float*)malloc(sizeof(float) * K * N), *C = (float*)malloc(sizeof(float) * M * N);
  float* R = (float*)malloc(sizeof(float) * M * N);
  for (int i = 0; i < M * K; i++) A[i] = (float)((i * 13) % 7) - 3.0f;
  for (int i = 0; i < K * N; i++) B[i] = (float)((i * 5) % 11) * 0.5f;
  for (int k = 0; k < K; k++)
    for (int j = 0; j < N; j++) Bt[j * K + k] = B[k * N + j];
  for (int i = 0; i < M; i++)
    for (int j = 0; j < N; j++) {
      float s = 0;
      for (int k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
      R[i * N + j] = s;
    }
  cl_program p = ocl_build(e, kSrc, NULL);
  cl_kernel k = clCreateKernel(p, "matmul", &err);
  CHECK_ERR(err, "clCreateKernel");
  cl_mem dA = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * M * K, A, &err);
  cl_mem dB = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * K * N, B, &err);
  cl_mem dBt = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * K * N, Bt, &err);
  cl_mem dC = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, sizeof(float) * M * N, NULL, &err);
  CHECK(clSetKernelArg(k, 0, sizeof(int), &M));
  CHECK(clSetKernelArg(k, 1, sizeof(int), &N));
  CHECK(clSetKernelArg(k, 2, sizeof(int), &K));
  CHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &dA));
  CHECK(clSetKernelArg(k, 4, sizeof(cl_mem), &dB));
  CHECK(clSetKernelArg(k, 5, sizeof(cl_mem), &dC));
  size_t G[2] = {(size_t)N, (size_t)M}, L[2] = {TS, TS};
  cl_event ev;
  CHECK(clEnqueueNDRangeKernel(e->q, k, 2, NULL, G, L, 0, NULL, &ev));
  CHECK(clEnqueueReadBuffer(e->q, dC, CL_TRUE, 0, sizeof(float) * M * N, C, 1, &ev, NULL));
  int bad = 0;
  for (int i = 0; i < M * N && bad < 3; i++)
    if (fabsf(C[i] - R[i]) > 1e-3f * (1 + fabsf(R[i]))) {
      EXPECT(0, "C[%d] = %g, attendu %g", i, C[i], R[i]);
      bad++;
    }
  cl_ulong t0, t1;
  if (clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL) == CL_SUCCESS &&
      clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, &t1, NULL) == CL_SUCCESS && getenv("OCL_VERBOSE"))
    printf("  matmul %dx%dx%d : %.2f ms\n", M, N, K, (t1 - t0) / 1e6);
  clReleaseEvent(ev);

  /* Variante vectorielle float4 (taille locale automatique 2D) */
  cl_kernel kv = clCreateKernel(p, "matmul_vec", &err);
  CHECK_ERR(err, "clCreateKernel matmul_vec");
  int K4 = K / 4;
  CHECK(clSetKernelArg(kv, 0, sizeof(cl_mem), &dA));
  CHECK(clSetKernelArg(kv, 1, sizeof(cl_mem), &dBt));
  CHECK(clSetKernelArg(kv, 2, sizeof(cl_mem), &dC));
  CHECK(clSetKernelArg(kv, 3, sizeof(int), &K4));
  CHECK(clSetKernelArg(kv, 4, sizeof(int), &N));
  memset(C, 0, sizeof(float) * M * N);
  CHECK(clEnqueueWriteBuffer(e->q, dC, CL_TRUE, 0, sizeof(float) * M * N, C, 0, NULL, NULL));
  CHECK(clEnqueueNDRangeKernel(e->q, kv, 2, NULL, G, NULL, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dC, CL_TRUE, 0, sizeof(float) * M * N, C, 0, NULL, NULL));
  bad = 0;
  for (int i = 0; i < M * N && bad < 3; i++)
    if (fabsf(C[i] - R[i]) > 1e-3f * (1 + fabsf(R[i]))) {
      EXPECT(0, "vec : C[%d] = %g, attendu %g", i, C[i], R[i]);
      bad++;
    }
  clReleaseKernel(kv);
  clReleaseMemObject(dA);
  clReleaseMemObject(dB);
  clReleaseMemObject(dBt);
  clReleaseMemObject(dC);
  clReleaseKernel(k);
  clReleaseProgram(p);
  free(A); free(B); free(Bt); free(C); free(R);
}

int main(void) { return ocl_run_all("matmul", run, CL_QUEUE_PROFILING_ENABLE); }
