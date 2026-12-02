/* gpuemu — test OpenCL : printf dans un noyau (abaissé en vprintf, natif du moteur) */
#include "ocl_test.h"

static const char* kSrc =
    "__kernel void hello(__global const float* v, int n) {\n"
    "  size_t i = get_global_id(0);\n"
    "  if (i < 4)\n"
    "    printf(\"[printf] item %d/%d groupe %u : v=%.3f d=%g c=%c s=%s hex=%#x long=%ld\\n\",\n"
    "           (int)i, n, (uint)get_group_id(0), v[i], (double)v[i] * 2.0, 'A' + (int)i, \"ok\", 255 + (int)i,\n"
    "           (long)i * 10000000000L);\n"
    "}\n";

static void run(ocl_env* e) {
  cl_int err;
  float v[8] = {1.5f, 2.25f, -3.125f, 4.0f, 0, 0, 0, 0};
  int n = 8;
  cl_program p = ocl_build(e, kSrc, NULL);
  cl_kernel k = clCreateKernel(p, "hello", &err);
  CHECK_ERR(err, "clCreateKernel");
  cl_mem dv = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof v, v, &err);
  CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &dv));
  CHECK(clSetKernelArg(k, 1, sizeof(int), &n));
  size_t G = 8, L = 2;
  fflush(stdout);
  CHECK(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &G, &L, 0, NULL, NULL));
  CHECK(clFinish(e->q));
  fflush(stdout);
  clReleaseMemObject(dv);
  clReleaseKernel(k);
  clReleaseProgram(p);
}

int main(void) { return ocl_run_all("printf", run, 0); }
