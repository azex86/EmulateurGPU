// gpuemu — noyaux chargés dynamiquement par module_test (hipModuleLoad)
// Compilation : gpuemu-hipcc --gpuemu-ptx module_kernels.hip -o module_kernels.ptx
#include <hip/hip_runtime.h>

__device__ float module_scale = 3.0f;

extern "C" __global__ void scale_add(float* out, const float* in, float bias, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * module_scale + bias;
}

extern "C" __global__ void fill_index(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i * 2;
}
