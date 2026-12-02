/* gpuemu — test OpenCL : atomiques 1.x (globales, locales, 64 bits, cmpxchg)
 * et atomiques C11 d'OpenCL 2.0 */
#include "ocl_test.h"

static const char* kSrc =
    "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable\n"
    "__kernel void histo(__global const uchar* data, uint n, __global uint* hist, __global uint* counter,\n"
    "                    __global int* mm, __global ulong* big, __global float* fsum) {\n"
    "  __local uint lh[64];\n"
    "  uint lid = get_local_id(0);\n"
    "  if (lid < 64) lh[lid] = 0;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  uint gid = get_global_id(0);\n"
    "  if (gid < n) {\n"
    "    atomic_inc(&lh[data[gid] & 63]);\n"
    "    atomic_inc(counter);\n"
    "    atomic_max(&mm[0], (int)data[gid]);\n"
    "    atomic_min(&mm[1], (int)data[gid]);\n"
    "    atom_add(big, (ulong)data[gid] << 32);\n"
    "    /* addition flottante par compare-and-swap */\n"
    "    __global volatile uint* fp = (__global volatile uint*)fsum;\n"
    "    uint old = *fp, assumed;\n"
    "    do { assumed = old; old = atomic_cmpxchg(fp, assumed, as_uint(as_float(assumed) + 1.0f)); } while (old != assumed);\n"
    "  }\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lid < 64) atomic_add(&hist[lid], lh[lid]);\n"
    "}\n";

static const char* kSrc20 =
    "__kernel void c11(__global atomic_int* cnt, __global atomic_long* acc, __global int* slots, __global atomic_float* f) {\n"
    "  int ticket = atomic_fetch_add_explicit(cnt, 1, memory_order_relaxed, memory_scope_device);\n"
    "  slots[ticket] = (int)get_global_id(0);\n"
    "  atomic_fetch_add(acc, (long)get_global_id(0));\n"
    "  atomic_fetch_add_explicit(f, 0.5f, memory_order_relaxed);\n"
    "  int expected = 0;\n"
    "  atomic_compare_exchange_strong((__global atomic_int*)&slots[4096], &expected, 1);\n"
    "}\n";

static void run(ocl_env* e) {
  cl_int err;
  const cl_uint n = 50000;
  cl_uchar* data = (cl_uchar*)malloc(n);
  cl_uint ref[64] = {0};
  int mx = 0, mn = 255;
  unsigned long long bigsum = 0;
  for (cl_uint i = 0; i < n; i++) {
    data[i] = (cl_uchar)((i * 7919u) % 251);
    ref[data[i] & 63]++;
    if (data[i] > mx) mx = data[i];
    if (data[i] < mn) mn = data[i];
    bigsum += (unsigned long long)data[i] << 32;
  }
  cl_program p = ocl_build(e, kSrc, NULL);
  cl_kernel k = clCreateKernel(p, "histo", &err);
  CHECK_ERR(err, "clCreateKernel");
  cl_mem dd = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n, data, &err);
  cl_mem dh = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, 64 * sizeof(cl_uint), NULL, &err);
  cl_mem dc = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(cl_uint), NULL, &err);
  cl_mem dm = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, 2 * sizeof(cl_int), NULL, &err);
  cl_mem db = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(cl_ulong), NULL, &err);
  cl_mem df = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(cl_float), NULL, &err);
  cl_uint zero = 0;
  CHECK(clEnqueueFillBuffer(e->q, dh, &zero, sizeof zero, 0, 64 * sizeof(cl_uint), 0, NULL, NULL));
  CHECK(clEnqueueFillBuffer(e->q, dc, &zero, sizeof zero, 0, sizeof(cl_uint), 0, NULL, NULL));
  cl_int mm0[2] = {-1, 1000};
  CHECK(clEnqueueWriteBuffer(e->q, dm, CL_FALSE, 0, sizeof mm0, mm0, 0, NULL, NULL));
  cl_ulong z64 = 0;
  CHECK(clEnqueueFillBuffer(e->q, db, &z64, sizeof z64, 0, sizeof z64, 0, NULL, NULL));
  CHECK(clEnqueueFillBuffer(e->q, df, &zero, sizeof zero, 0, sizeof zero, 0, NULL, NULL));
  CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &dd));
  CHECK(clSetKernelArg(k, 1, sizeof(cl_uint), &n));
  CHECK(clSetKernelArg(k, 2, sizeof(cl_mem), &dh));
  CHECK(clSetKernelArg(k, 3, sizeof(cl_mem), &dc));
  CHECK(clSetKernelArg(k, 4, sizeof(cl_mem), &dm));
  CHECK(clSetKernelArg(k, 5, sizeof(cl_mem), &db));
  CHECK(clSetKernelArg(k, 6, sizeof(cl_mem), &df));
  size_t L = 128, G = (n + L - 1) / L * L;
  CHECK(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &G, &L, 0, NULL, NULL));
  cl_uint hist[64], cnt;
  cl_int mm[2];
  cl_ulong big;
  float fs;
  CHECK(clEnqueueReadBuffer(e->q, dh, CL_FALSE, 0, sizeof hist, hist, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dc, CL_FALSE, 0, sizeof cnt, &cnt, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dm, CL_FALSE, 0, sizeof mm, mm, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, db, CL_FALSE, 0, sizeof big, &big, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, df, CL_FALSE, 0, sizeof fs, &fs, 0, NULL, NULL));
  CHECK(clFinish(e->q));
  EXPECT(cnt == n, "compteur atomic_inc = %u, attendu %u", cnt, n);
  EXPECT(!memcmp(hist, ref, sizeof ref), "histogramme incorrect (hist[0]=%u, attendu %u)", hist[0], ref[0]);
  EXPECT(mm[0] == mx && mm[1] == mn, "atomic_max/min = %d/%d, attendu %d/%d", mm[0], mm[1], mx, mn);
  EXPECT(big == bigsum, "atom_add 64 bits = %llu, attendu %llu", (unsigned long long)big, bigsum);
  EXPECT(fs == (float)n, "addition flottante (cmpxchg) = %g, attendu %u", fs, n);

  /* Atomiques OpenCL 2.0 */
  char ver[64] = {0};
  clGetDeviceInfo(e->dev, CL_DEVICE_OPENCL_C_VERSION, sizeof ver, ver, NULL);
  cl_bool generic = CL_FALSE;
  clGetDeviceInfo(e->dev, CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT, sizeof generic, &generic, NULL);
  if (generic || strstr(ver, "2.0")) {
    cl_program p2 = ocl_build(e, kSrc20, strstr(ver, "2.0") ? "-cl-std=CL2.0" : "-cl-std=CL3.0");
    cl_kernel k2 = clCreateKernel(p2, "c11", &err);
    CHECK_ERR(err, "clCreateKernel c11");
    const size_t N = 4096;
    cl_mem a = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(cl_int), NULL, &err);
    cl_mem b = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(cl_long), NULL, &err);
    cl_mem s = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, (N + 1) * sizeof(cl_int), NULL, &err);
    cl_mem f = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof(cl_float), NULL, &err);
    CHECK(clEnqueueFillBuffer(e->q, a, &zero, 4, 0, 4, 0, NULL, NULL));
    CHECK(clEnqueueFillBuffer(e->q, b, &z64, 8, 0, 8, 0, NULL, NULL));
    CHECK(clEnqueueFillBuffer(e->q, s, &zero, 4, 0, (N + 1) * 4, 0, NULL, NULL));
    CHECK(clEnqueueFillBuffer(e->q, f, &zero, 4, 0, 4, 0, NULL, NULL));
    CHECK(clSetKernelArg(k2, 0, sizeof(cl_mem), &a));
    CHECK(clSetKernelArg(k2, 1, sizeof(cl_mem), &b));
    CHECK(clSetKernelArg(k2, 2, sizeof(cl_mem), &s));
    CHECK(clSetKernelArg(k2, 3, sizeof(cl_mem), &f));
    CHECK(clEnqueueNDRangeKernel(e->q, k2, 1, NULL, &N, NULL, 0, NULL, NULL));
    cl_int ca;
    cl_long cb;
    cl_float cf;
    cl_int* slots = (cl_int*)malloc((N + 1) * sizeof(cl_int));
    CHECK(clEnqueueReadBuffer(e->q, a, CL_TRUE, 0, 4, &ca, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, b, CL_TRUE, 0, 8, &cb, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, f, CL_TRUE, 0, 4, &cf, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, s, CL_TRUE, 0, (N + 1) * 4, slots, 0, NULL, NULL));
    EXPECT(ca == (cl_int)N, "atomic_fetch_add = %d", ca);
    EXPECT(cb == (cl_long)(N * (N - 1) / 2), "atomic_fetch_add (long) = %lld", (long long)cb);
    EXPECT(cf == 0.5f * N, "atomic_fetch_add (float) = %g", cf);
    EXPECT(slots[N] == 1, "atomic_compare_exchange_strong : %d", slots[N]);
    /* Chaque identifiant apparaît exactement une fois dans les tickets */
    char* seen = (char*)calloc(N, 1);
    int dup = 0;
    for (size_t i = 0; i < N; i++) {
      if (slots[i] < 0 || (size_t)slots[i] >= N || seen[slots[i]]) dup++;
      else seen[slots[i]] = 1;
    }
    EXPECT(dup == 0, "tickets atomiques : %d doublons", dup);
    free(seen);
    free(slots);
    clReleaseMemObject(a);
    clReleaseMemObject(b);
    clReleaseMemObject(s);
    clReleaseMemObject(f);
    clReleaseKernel(k2);
    clReleaseProgram(p2);
  }

  clReleaseMemObject(dd);
  clReleaseMemObject(dh);
  clReleaseMemObject(dc);
  clReleaseMemObject(dm);
  clReleaseMemObject(db);
  clReleaseMemObject(df);
  clReleaseKernel(k);
  clReleaseProgram(p);
  free(data);
}

int main(void) { return ocl_run_all("atomics", run, 0); }
