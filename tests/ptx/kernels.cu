// Noyaux de test du moteur PTX (compilés en PTX par clang, sans SDK CUDA)
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#include "__clang_cuda_builtin_vars.h"
extern "C" __device__ int vprintf(const char*, void*);
extern "C" __device__ int printf(const char*, ...);
extern "C" __device__ float sinf(float);
extern "C" __device__ float expf(float);
__device__ inline float atomicAdd(float* p, float v) { return __nvvm_atom_add_gen_f(p, v); }
__device__ inline unsigned atomicAdd(unsigned* p, unsigned v) { return __nvvm_atom_add_gen_i((int*)p, (int)v); }
__device__ inline unsigned atomicCAS(unsigned* p, unsigned c, unsigned v) { return __nvvm_atom_cas_gen_i((int*)p, (int)c, (int)v); }

extern "C" __global__ void vecadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

// Réduction en mémoire partagée + __syncthreads
extern "C" __global__ void reduce_sum(const float* in, float* out, int n) {
  __shared__ float s[256];
  unsigned t = threadIdx.x;
  unsigned i = blockIdx.x * blockDim.x * 2 + t;
  float v = 0;
  if (i < n) v = in[i];
  if (i + blockDim.x < n) v += in[i + blockDim.x];
  s[t] = v;
  __syncthreads();
  for (unsigned st = blockDim.x / 2; st > 0; st >>= 1) {
    if (t < st) s[t] += s[t + st];
    __syncthreads();
  }
  if (t == 0) atomicAdd(out, s[0]);
}

// Réduction par shuffles de warp
__device__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __nvvm_shfl_sync_down_f32(0xffffffff, v, o, 0x1f);
  return v;
}
extern "C" __global__ void reduce_shfl(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = i < n ? in[i] : 0.f;
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) atomicAdd(out, v);
}

// Divergence + ballot + popc
extern "C" __global__ void ballot_test(unsigned* out) {
  unsigned lane = threadIdx.x & 31;
  unsigned b = __nvvm_vote_ballot_sync(0xffffffff, (lane % 3) == 0);
  int x;
  if (lane & 1) x = lane * 10; else x = -(int)lane;
  out[threadIdx.x] = (threadIdx.x < 32) ? b : (unsigned)x;
}

// printf + maths natives + double
extern "C" __global__ void hello(float f) {
  if (threadIdx.x < 2) printf("bloc %d thread %d : sin(%.2f)=%.4f exp=%.4f d=%f\n", blockIdx.x, threadIdx.x, f, sinf(f), expf(f), (double)f * 2.0);
}

// Matmul naïf avec tuiles en mémoire partagée
#define TS 16
extern "C" __global__ void matmul(const float* A, const float* B, float* C, int N) {
  __shared__ float As[TS][TS], Bs[TS][TS];
  int row = blockIdx.y * TS + threadIdx.y, col = blockIdx.x * TS + threadIdx.x;
  float acc = 0;
  for (int t = 0; t < N / TS; t++) {
    As[threadIdx.y][threadIdx.x] = A[row * N + t * TS + threadIdx.x];
    Bs[threadIdx.y][threadIdx.x] = B[(t * TS + threadIdx.y) * N + col];
    __syncthreads();
    for (int k = 0; k < TS; k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    __syncthreads();
  }
  C[row * N + col] = acc;
}

// Récursion + appel de fonction non inlinée
__device__ __attribute__((noinline)) int fib(int n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
extern "C" __global__ void fibk(int* out) { out[threadIdx.x] = fib(threadIdx.x % 16); }

// Atomiques entières + CAS
extern "C" __global__ void histo(const int* in, unsigned* h, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(&h[in[i] & 15], 1u);
  if (i == 0) { unsigned old = atomicCAS(&h[16], 0u, 42u); (void)old; }
}
