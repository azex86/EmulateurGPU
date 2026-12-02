// Réductions : mémoire partagée + __syncthreads, shuffles de warp, atomiques
#include "check.h"
#include <cmath>
#include <vector>
template <int BS>
__global__ void reduce_smem(const float* in, float* out, int n) {
  __shared__ float s[BS];
  unsigned t = threadIdx.x, i = blockIdx.x * BS * 2 + t;
  float v = (i < n ? in[i] : 0.f) + (i + BS < n ? in[i + BS] : 0.f);
  s[t] = v;
  __syncthreads();
  for (unsigned st = BS / 2; st > 32; st >>= 1) {
    if (t < st) s[t] += s[t + st];
    __syncthreads();
  }
  if (t < 32) {  // déroulement « warp-synchrone » historique (volatile)
    volatile float* vs = s;
    vs[t] += vs[t + 32]; vs[t] += vs[t + 16]; vs[t] += vs[t + 8];
    vs[t] += vs[t + 4]; vs[t] += vs[t + 2]; vs[t] += vs[t + 1];
  }
  if (t == 0) atomicAdd(out, s[0]);
}
__inline__ __device__ double warp_sum(double v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__global__ void reduce_shfl(const float* in, double* out, int n) {
  double v = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) v += in[i];
  v = warp_sum(v);
  __shared__ double ws[32];
  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < (blockDim.x >> 5) ? ws[threadIdx.x] : 0;
    v = warp_sum(v);
    if (threadIdx.x == 0) atomicAdd(out, v);
  }
}
__global__ void minmax_count(const int* in, int n, int* mn, int* mx, unsigned* cnt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicMin(mn, in[i]);
  atomicMax(mx, in[i]);
  unsigned b = __ballot_sync(__activemask(), in[i] % 7 == 0);
  if ((threadIdx.x & 31) == __ffs(__activemask()) - 1) atomicAdd(cnt, __popc(b));
}
int main() {
  const int n = 3000017;
  std::vector<float> h(n);
  std::vector<int> hi(n);
  double ref = 0;
  int rmn = 1 << 30, rmx = -(1 << 30);
  unsigned rc = 0;
  for (int i = 0; i < n; i++) {
    h[i] = (float)((i * 7919) % 1000) / 100.0f;
    ref += h[i];
    hi[i] = (int)((i * 2654435761u) % 2000001) - 1000000;
    rmn = std::min(rmn, hi[i]); rmx = std::max(rmx, hi[i]); rc += hi[i] % 7 == 0;
  }
  float *d, *o; double* od; int *di, *dmn, *dmx; unsigned* dc;
  CK(cudaMalloc(&d, n * 4)); CK(cudaMalloc(&o, 4)); CK(cudaMalloc(&od, 8));
  CK(cudaMalloc(&di, n * 4)); CK(cudaMalloc(&dmn, 4)); CK(cudaMalloc(&dmx, 4)); CK(cudaMalloc(&dc, 4));
  CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(di, hi.data(), n * 4, cudaMemcpyHostToDevice));
  CK(cudaMemset(o, 0, 4)); CK(cudaMemset(od, 0, 8)); CK(cudaMemset(dc, 0, 4));
  int big = 1 << 30, small = -(1 << 30);
  CK(cudaMemcpy(dmn, &big, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dmx, &small, 4, cudaMemcpyHostToDevice));
  reduce_smem<256><<<(n + 511) / 512, 256>>>(d, o, n);
  reduce_shfl<<<120, 512>>>(d, od, n);
  minmax_count<<<(n + 255) / 256, 256>>>(di, n, dmn, dmx, dc);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  float r1; double r2; int mn, mx; unsigned c;
  CK(cudaMemcpy(&r1, o, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&r2, od, 8, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&mn, dmn, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&mx, dmx, 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&c, dc, 4, cudaMemcpyDeviceToHost));
  printf("somme réf %.3f | smem %.3f | shfl %.6f | min %d/%d max %d/%d | multiples de 7 %u/%u\n", ref, r1, r2, mn, rmn, mx, rmx, c, rc);
  EXPECT(std::fabs(r1 - ref) / ref < 1e-5);
  EXPECT(std::fabs(r2 - ref) / ref < 1e-9);
  EXPECT(mn == rmn && mx == rmx && c == rc);
  printf("PASS\n");
}
