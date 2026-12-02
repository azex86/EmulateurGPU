// Extension PyTorch avec un noyau CUDA écrit à la main
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

__global__ void scaled_relu_kernel(const float* __restrict__ x, float* __restrict__ y, float alpha, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i];
    y[i] = v > 0.f ? alpha * v : 0.f;
  }
}

template <typename T>
__global__ void row_sum_kernel(const T* x, float* out, int rows, int cols) {
  __shared__ float s[256];
  int r = blockIdx.x;
  float acc = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += (float)x[(int64_t)r * cols + c];
  s[threadIdx.x] = acc;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[r] = s[0];
}

torch::Tensor scaled_relu(torch::Tensor x, double alpha) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat32, "x doit être un tenseur CUDA float32");
  const c10::cuda::CUDAGuard guard(x.device());
  auto xc = x.contiguous();
  auto y = torch::empty_like(xc);
  int64_t n = xc.numel();
  auto stream = at::cuda::getCurrentCUDAStream();
  scaled_relu_kernel<<<(n + 255) / 256, 256, 0, stream>>>(xc.data_ptr<float>(), y.data_ptr<float>(), (float)alpha, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

torch::Tensor row_sum(torch::Tensor x) {
  auto xc = x.contiguous();
  auto out = torch::empty({xc.size(0)}, xc.options().dtype(torch::kFloat32));
  row_sum_kernel<float><<<xc.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(xc.data_ptr<float>(), out.data_ptr<float>(),
                                                                                  (int)xc.size(0), (int)xc.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scaled_relu", &scaled_relu, "ReLU mise à l'échelle (noyau CUDA)");
  m.def("row_sum", &row_sum, "somme par ligne (noyau CUDA, mémoire partagée)");
}
