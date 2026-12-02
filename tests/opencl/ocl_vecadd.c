/* gpuemu — test OpenCL : addition de vecteurs (+ profilage, map, sous-tampons,
 * décalage global, taille locale automatique et groupes non uniformes) */
#include "ocl_test.h"

static const char* kSrc =
    "__kernel void vecadd(__global const float* a, __global const float* b, __global float* c, uint n) {\n"
    "  size_t i = get_global_id(0);\n"
    "  if (i < n) c[i] = a[i] + b[i];\n"
    "}\n"
    "__kernel void ids(__global uint* out) {\n"
    "  size_t i = get_global_id(0) - get_global_offset(0);\n"
    "  out[4 * i + 0] = (uint)get_global_id(0);\n"
    "  out[4 * i + 1] = (uint)get_local_size(0);\n"
    "  out[4 * i + 2] = (uint)get_group_id(0);\n"
    "  out[4 * i + 3] = (uint)(get_num_groups(0) * 1000 + get_work_dim() * 100 + get_local_id(0));\n"
    "}\n";

static void run(ocl_env* e) {
  const cl_uint n = 1u << 20;
  cl_int err;
  float* a = (float*)malloc(n * sizeof(float));
  float* b = (float*)malloc(n * sizeof(float));
  float* c = (float*)malloc(n * sizeof(float));
  for (cl_uint i = 0; i < n; i++) {
    a[i] = (float)i * 0.5f;
    b[i] = (float)(n - i);
  }
  cl_program p = ocl_build(e, kSrc, NULL);
  cl_kernel k = clCreateKernel(p, "vecadd", &err);
  CHECK_ERR(err, "clCreateKernel");
  cl_mem da = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * sizeof(float), a, &err);
  CHECK_ERR(err, "clCreateBuffer a");
  cl_mem db = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, n * sizeof(float), b, &err);
  CHECK_ERR(err, "clCreateBuffer b");
  cl_mem dc = clCreateBuffer(e->ctx, CL_MEM_WRITE_ONLY, n * sizeof(float), NULL, &err);
  CHECK_ERR(err, "clCreateBuffer c");
  CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &da));
  CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &db));
  CHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &dc));
  CHECK(clSetKernelArg(k, 3, sizeof(cl_uint), &n));
  EXPECT(clSetKernelArg(k, 3, 2, &n) == CL_INVALID_ARG_SIZE, "taille d'argument invalide acceptée");
  EXPECT(clSetKernelArg(k, 4, sizeof(cl_uint), &n) == CL_INVALID_ARG_INDEX, "index d'argument invalide accepté");

  size_t gws = n, lws = 256;
  cl_event ev;
  CHECK(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &gws, &lws, 0, NULL, &ev));
  CHECK(clWaitForEvents(1, &ev));
  cl_ulong t0 = 0, t1 = 0;
  CHECK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, NULL));
  CHECK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, NULL));
  EXPECT(t1 >= t0 && t0 > 0, "horodatages de profilage incohérents");
  cl_int st;
  clGetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL);
  EXPECT(st == CL_COMPLETE, "statut de l'événement = %d", st);
  clReleaseEvent(ev);
  CHECK(clEnqueueReadBuffer(e->q, dc, CL_TRUE, 0, n * sizeof(float), c, 0, NULL, NULL));
  int bad = 0;
  for (cl_uint i = 0; i < n && bad < 5; i++)
    if (c[i] != a[i] + b[i]) {
      EXPECT(0, "c[%u] = %g, attendu %g", i, c[i], a[i] + b[i]);
      bad++;
    }
  if (getenv("OCL_VERBOSE")) printf("  noyau : %.3f ms\n", (t1 - t0) / 1e6);

  /* Taille locale automatique + taille globale non multiple de 256 */
  gws = 1000003;
  cl_uint n2 = (cl_uint)gws;
  CHECK(clSetKernelArg(k, 3, sizeof(cl_uint), &n2));
  CHECK(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &gws, NULL, 0, NULL, NULL));
  float* m = (float*)clEnqueueMapBuffer(e->q, dc, CL_TRUE, CL_MAP_READ, 0, n2 * sizeof(float), 0, NULL, NULL, &err);
  CHECK_ERR(err, "clEnqueueMapBuffer");
  EXPECT(m[1000002] == a[1000002] + b[1000002], "taille locale automatique : %g", m[1000002]);
  CHECK(clEnqueueUnmapMemObject(e->q, dc, m, 0, NULL, NULL));

  /* Sous-tampon */
  cl_buffer_region reg = {4096 * sizeof(float), 1024 * sizeof(float)};
  cl_mem sub = clCreateSubBuffer(dc, 0, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
  CHECK_ERR(err, "clCreateSubBuffer");
  float tmp[4];
  CHECK(clEnqueueReadBuffer(e->q, sub, CL_TRUE, 0, sizeof tmp, tmp, 0, NULL, NULL));
  EXPECT(tmp[0] == a[4096] + b[4096], "sous-tampon : %g", tmp[0]);
  cl_buffer_region bad_reg = {4, 16};
  cl_mem sub2 = clCreateSubBuffer(dc, 0, CL_BUFFER_CREATE_TYPE_REGION, &bad_reg, &err);
  EXPECT(sub2 == NULL && err == CL_MISALIGNED_SUB_BUFFER_OFFSET, "sous-tampon mal aligné accepté (%d)", err);
  clReleaseMemObject(sub);

  /* Identifiants, décalage global et groupes non uniformes */
  cl_kernel ki = clCreateKernel(p, "ids", &err);
  CHECK_ERR(err, "clCreateKernel ids");
  size_t G = 100, off = 7, L = 32;
  cl_mem dout = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, G * 4 * sizeof(cl_uint), NULL, &err);
  CHECK(clSetKernelArg(ki, 0, sizeof(cl_mem), &dout));
  G = 96;
  CHECK(clEnqueueNDRangeKernel(e->q, ki, 1, &off, &G, &L, 0, NULL, NULL));
  cl_uint out[400];
  CHECK(clEnqueueReadBuffer(e->q, dout, CL_TRUE, 0, 96 * 4 * sizeof(cl_uint), out, 0, NULL, NULL));
  for (int i = 0; i < 96; i++) {
    if (out[4 * i] != (cl_uint)(i + 7) || out[4 * i + 1] != 32 || out[4 * i + 2] != (cl_uint)(i / 32) ||
        out[4 * i + 3] != (cl_uint)(3 * 1000 + 100 + i % 32)) {
      EXPECT(0, "ids[%d] = %u %u %u %u", i, out[4 * i], out[4 * i + 1], out[4 * i + 2], out[4 * i + 3]);
      break;
    }
  }
  /* 100 éléments par groupes de 32 : accepté seulement si l'appareil gère
   * les groupes non uniformes ET le programme est en OpenCL C 2.0+ */
  G = 100;
  err = clEnqueueNDRangeKernel(e->q, ki, 1, NULL, &G, &L, 0, NULL, NULL);
  EXPECT(err == CL_INVALID_WORK_GROUP_SIZE, "OpenCL C 1.2 : groupe non uniforme accepté (%d)", err);
  cl_bool nu = CL_FALSE;
  clGetDeviceInfo(e->dev, CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, sizeof nu, &nu, NULL);
  if (nu) {
    cl_program p2 = ocl_build(e, kSrc, "-cl-std=CL2.0");
    cl_kernel k2 = clCreateKernel(p2, "ids", &err);
    CHECK(clSetKernelArg(k2, 0, sizeof(cl_mem), &dout));
    CHECK(clEnqueueNDRangeKernel(e->q, k2, 1, NULL, &G, &L, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, dout, CL_TRUE, 0, 100 * 4 * sizeof(cl_uint), out, 0, NULL, NULL));
    for (int i = 0; i < 100; i++) {
      cl_uint ls = i < 96 ? 32 : 4;
      if (out[4 * i] != (cl_uint)i || out[4 * i + 1] != ls || out[4 * i + 2] != (cl_uint)(i / 32) ||
          out[4 * i + 3] != (cl_uint)(4 * 1000 + 100 + i % 32)) {
        EXPECT(0, "non uniforme : ids[%d] = %u %u %u %u", i, out[4 * i], out[4 * i + 1], out[4 * i + 2],
               out[4 * i + 3]);
        break;
      }
    }
    clReleaseKernel(k2);
    clReleaseProgram(p2);
  }
  clReleaseMemObject(dout);
  clReleaseKernel(ki);

  clReleaseMemObject(da);
  clReleaseMemObject(db);
  clReleaseMemObject(dc);
  clReleaseKernel(k);
  clReleaseProgram(p);
  free(a);
  free(b);
  free(c);
}

int main(void) { return ocl_run_all("vecadd", run, CL_QUEUE_PROFILING_ENABLE); }
