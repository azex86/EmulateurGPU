// gpuemu — test multi-unités de compilation (partie 1 : noyaux + lanceur hôte)
#include <hip/hip_runtime.h>

template <typename T>
__global__ void fill(T* p, T v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

__global__ void square(int* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = p[i] * p[i];
}

hipError_t launch_square(int* p, int n, hipStream_t s) {
  hipLaunchKernelGGL(square, dim3((n + 63) / 64), dim3(64), 0, s, p, n);
  return hipGetLastError();
}

hipError_t launch_fill_int(int* p, int v, int n) {
  fill<int><<<(n + 63) / 64, 64>>>(p, v, n);
  return hipGetLastError();
}
