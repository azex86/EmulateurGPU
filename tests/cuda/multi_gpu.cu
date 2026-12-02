// Plusieurs GPU émulés : un noyau par appareil
#include "check.h"
__global__ void fill(int* p, int v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v + i;
}
int main() {
  int n = 0;
  CK(cudaGetDeviceCount(&n));
  EXPECT(n >= 2);
  const int N = 10000;
  for (int d = 0; d < n; d++) {
    CK(cudaSetDevice(d));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, d));
    int* buf;
    CK(cudaMalloc(&buf, N * 4));
    fill<<<(N + 255) / 256, 256>>>(buf, d * 1000000, N);
    CK(cudaGetLastError());
    int h[N];
    CK(cudaMemcpy(h, buf, sizeof h, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; i++) EXPECT(h[i] == d * 1000000 + i);
    int can = 0;
    if (d > 0) CK(cudaDeviceCanAccessPeer(&can, d, 0));
    printf("GPU %d (%s, bus %d) : OK%s\n", d, p.name, p.pciBusID, can ? " (accès pair-à-pair vers GPU 0)" : "");
    CK(cudaFree(buf));
  }
  printf("PASS\n");
}
