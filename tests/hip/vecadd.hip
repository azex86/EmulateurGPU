// gpuemu — test HIP : addition de vecteurs (lancement <<<>>> et hipLaunchKernelGGL)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#define HIP_CHECK(x)                                                                        \
  do {                                                                                      \
    hipError_t e_ = (x);                                                                    \
    if (e_ != hipSuccess) {                                                                 \
      fprintf(stderr, "%s:%d %s : %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));    \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

__global__ void vecadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

template <typename T>
__global__ void saxpy(T alpha, const T* x, T* y, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) y[i] = alpha * x[i] + y[i];
}

int main() {
  const int n = 100000;
  std::vector<float> a(n), b(n), c(n);
  for (int i = 0; i < n; i++) {
    a[i] = (float)i;
    b[i] = 2.0f * i;
  }
  float *da, *db, *dc;
  HIP_CHECK(hipMalloc(&da, n * sizeof(float)));
  HIP_CHECK(hipMalloc(&db, n * sizeof(float)));
  HIP_CHECK(hipMalloc(&dc, n * sizeof(float)));
  HIP_CHECK(hipMemcpy(da, a.data(), n * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(db, b.data(), n * sizeof(float), hipMemcpyHostToDevice));

  hipEvent_t t0, t1;
  HIP_CHECK(hipEventCreate(&t0));
  HIP_CHECK(hipEventCreate(&t1));
  HIP_CHECK(hipEventRecord(t0));
  vecadd<<<(n + 255) / 256, 256>>>(da, db, dc, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipEventRecord(t1));
  HIP_CHECK(hipEventSynchronize(t1));
  float ms = 0;
  HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
  HIP_CHECK(hipMemcpy(c.data(), dc, n * sizeof(float), hipMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; i++)
    if (c[i] != 3.0f * i) bad++;
  printf("vecadd : %d erreur(s) sur %d éléments, %.3f ms\n", bad, n, ms);

  // hipLaunchKernelGGL + modèle
  hipLaunchKernelGGL(HIP_KERNEL_NAME(saxpy<float>), dim3(64), dim3(128), 0, 0, 0.5f, da, dc, n);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(c.data(), dc, n * sizeof(float), hipMemcpyDeviceToHost));
  for (int i = 0; i < n; i++)
    if (std::fabs(c[i] - 3.5f * i) > 1e-3f * (1 + i)) bad++;

  // hipLaunchKernel explicite
  void* args[] = {&da, &db, &dc, (void*)&n};
  HIP_CHECK(hipLaunchKernel((const void*)vecadd, dim3((n + 127) / 128), dim3(128), args, 0, 0));
  HIP_CHECK(hipMemcpy(c.data(), dc, n * sizeof(float), hipMemcpyDeviceToHost));
  for (int i = 0; i < n; i++)
    if (c[i] != 3.0f * i) bad++;

  // Attributs de fonction et occupation
  hipFuncAttributes fa;
  HIP_CHECK(hipFuncGetAttributes(&fa, (const void*)vecadd));
  int grid = 0, block = 0;
  HIP_CHECK(hipOccupancyMaxPotentialBlockSize(&grid, &block, vecadd, 0, 0));
  printf("attributs : maxThreadsPerBlock=%d numRegs=%d smem=%zu ; occupation : grille %d x bloc %d\n",
         fa.maxThreadsPerBlock, fa.numRegs, fa.sharedSizeBytes, grid, block);

  // Configuration invalide
  vecadd<<<1, 2048>>>(da, db, dc, n);
  if (hipGetLastError() != hipErrorInvalidConfiguration) bad++;

  HIP_CHECK(hipFree(da));
  HIP_CHECK(hipFree(db));
  HIP_CHECK(hipFree(dc));
  printf(bad ? "vecadd : ÉCHEC (%d)\n" : "vecadd : OK\n", bad);
  return bad ? 1 : 0;
}
