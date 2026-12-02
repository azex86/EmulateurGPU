// Produit matriciel en tuiles (mémoire partagée), comparé au CPU
#include "check.h"
#include <chrono>
#include <cmath>
#include <vector>
#define TILE 16
__global__ void matmul(const float* A, const float* B, float* C, int N) {
  __shared__ float As[TILE][TILE + 1], Bs[TILE][TILE + 1];
  int r = blockIdx.y * TILE + threadIdx.y, c = blockIdx.x * TILE + threadIdx.x;
  float acc = 0.f;
  for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
    int ac = t * TILE + threadIdx.x, br = t * TILE + threadIdx.y;
    As[threadIdx.y][threadIdx.x] = (r < N && ac < N) ? A[r * N + ac] : 0.f;
    Bs[threadIdx.y][threadIdx.x] = (br < N && c < N) ? B[br * N + c] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; k++) acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
    __syncthreads();
  }
  if (r < N && c < N) C[r * N + c] = acc;
}
int main(int argc, char** argv) {
  int N = argc > 1 ? atoi(argv[1]) : 300;
  std::vector<float> A(N * N), B(N * N), C(N * N), R(N * N, 0.f);
  for (int i = 0; i < N * N; i++) { A[i] = (float)((i * 37) % 17) - 8; B[i] = (float)((i * 11) % 13) / 4; }
  for (int i = 0; i < N; i++)
    for (int k = 0; k < N; k++)
      for (int j = 0; j < N; j++) R[i * N + j] += A[i * N + k] * B[k * N + j];
  float *dA, *dB, *dC;
  CK(cudaMalloc(&dA, N * N * 4)); CK(cudaMalloc(&dB, N * N * 4)); CK(cudaMalloc(&dC, N * N * 4));
  CK(cudaMemcpy(dA, A.data(), N * N * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB, B.data(), N * N * 4, cudaMemcpyHostToDevice));
  dim3 blk(TILE, TILE), grd((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
  auto t0 = std::chrono::steady_clock::now();
  matmul<<<grd, blk>>>(dA, dB, dC, N);
  CK(cudaDeviceSynchronize());
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  CK(cudaMemcpy(C.data(), dC, N * N * 4, cudaMemcpyDeviceToHost));
  double maxerr = 0;
  for (int i = 0; i < N * N; i++) maxerr = std::fmax(maxerr, std::fabs(C[i] - R[i]));
  printf("matmul %dx%d : %.3f s (%.2f GFLOPS émulés), erreur max %g\n", N, N, s, 2.0 * N * N * N / s / 1e9, maxerr);
  EXPECT(maxerr < 1e-2);
  printf("PASS\n");
}
