// gpuemu — test multi-unités de compilation (partie 2 : programme principal) et
// erreurs d'exécution (accès illégal, assert device).
#include <hip/hip_runtime.h>

#include <cassert>
#include <cstdio>

hipError_t launch_square(int* p, int n, hipStream_t s);
hipError_t launch_fill_int(int* p, int v, int n);

template <typename T>
__global__ void fill(T* p, T v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

__global__ void bad_access(int* p) { p[threadIdx.x] = 1; }
__global__ void check_positive(const int* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) assert(p[i] > 0);
}

int main() {
  const int n = 500;
  int* d;
  int fails = 0;
  hipStream_t s;
  if (hipMalloc(&d, n * sizeof(int)) != hipSuccess || hipStreamCreate(&s) != hipSuccess) return 1;
  fails += launch_fill_int(d, 7, n) != hipSuccess;
  fails += launch_square(d, n, s) != hipSuccess;
  fails += hipStreamSynchronize(s) != hipSuccess;
  int h[n];
  hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost);
  for (int i = 0; i < n; i++) fails += h[i] != 49;
  // même modèle instancié dans les deux unités (double enregistrement de la poignée)
  fill<int><<<(n + 63) / 64, 64>>>(d, 3, n);
  fails += hipGetLastError() != hipSuccess;
  hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost);
  for (int i = 0; i < n; i++) fails += h[i] != 3;
  printf("multi-unités : %s\n", fails ? "ÉCHEC" : "OK");

  // Accès illégal : pointeur nul
  bad_access<<<1, 32>>>(nullptr);
  hipError_t e1 = hipGetLastError();
  hipError_t e1s = hipDeviceSynchronize();  // l'erreur « asynchrone » est aussi visible à la synchronisation
  hipError_t e1t = hipDeviceSynchronize();  // ... une seule fois
  printf("accès illégal -> %s (sync : %s puis %s)\n", hipGetErrorName(e1), hipGetErrorName(e1s), hipGetErrorName(e1t));
  (void)hipGetLastError();
  // Assertion device
  hipMemset(d, 0, n * sizeof(int));
  check_positive<<<1, 64>>>(d, n);
  hipError_t e2 = hipGetLastError();
  printf("assert device -> %s\n", hipGetErrorName(e2));
  int ok = !fails && e1 == hipErrorIllegalAddress && e1s == hipErrorIllegalAddress && e1t == hipSuccess &&
           e2 == hipErrorAssert;
  printf(ok ? "multitu : OK\n" : "multitu : ÉCHEC\n");
  return ok ? 0 : 1;
}
