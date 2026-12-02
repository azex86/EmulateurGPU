// Test de GPUEMU_RACECHECK (accès concurrents en mémoire partagée).
// Usage : racecheck <cas>   cas = ok | raw | war
//   ok  : réduction correcte (barrières) + partie warp-synchrone : aucun rapport attendu
//   raw : lecture d'une valeur écrite par un autre warp sans __syncthreads()
//   war : écrasement d'une valeur encore lue par un autre warp sans __syncthreads()
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

__global__ void reduce_ok(const float* in, float* out) {
  __shared__ float s[256];
  unsigned t = threadIdx.x;
  s[t] = in[blockIdx.x * 256 + t];
  __syncthreads();
  for (unsigned k = 128; k >= 32; k >>= 1) {
    if (t < k) s[t] += s[t + k];
    __syncthreads();
  }
  if (t < 32) {  // dernier warp : synchronisation de warp
    float v = s[t];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (t == 0) out[blockIdx.x] = v;
  }
}

__global__ void shift_raw(const float* in, float* out) {
  __shared__ float s[256];
  unsigned t = threadIdx.x;
  s[t] = in[t];
  // BOGUE : __syncthreads() manquant
  out[t] = s[(t + 32) % 256];
}

__global__ void reuse_war(const float* in, float* out) {
  __shared__ float s[256];
  unsigned t = threadIdx.x;
  s[t] = in[t];
  __syncthreads();
  float v = s[255 - t];
  // BOGUE : __syncthreads() manquant avant de réécrire s[]
  s[t] = v * 2.f;
  __syncthreads();
  out[t] = s[t];
}

int main(int argc, char** argv) {
  const char* c = argc > 1 ? argv[1] : "ok";
  float *in, *out;
  cudaMalloc(&in, 1024 * sizeof(float));
  cudaMalloc(&out, 1024 * sizeof(float));
  float h[1024];
  for (int i = 0; i < 1024; i++) h[i] = 1.f;
  cudaMemcpy(in, h, sizeof h, cudaMemcpyHostToDevice);
  if (!strcmp(c, "ok")) {
    reduce_ok<<<4, 256>>>(in, out);
    cudaMemcpy(h, out, 4 * sizeof(float), cudaMemcpyDeviceToHost);
    printf("somme bloc 0 = %g\n", h[0]);
    if (h[0] != 256.f) return 1;
  } else if (!strcmp(c, "raw")) {
    shift_raw<<<1, 256>>>(in, out);
  } else if (!strcmp(c, "war")) {
    reuse_war<<<1, 256>>>(in, out);
  } else {
    return 2;
  }
  cudaError_t e = cudaDeviceSynchronize();
  printf("%s : %s\n", c, cudaGetErrorString(e));
  return e == cudaSuccess ? 0 : 1;
}
