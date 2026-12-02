// Comportement en cas d'erreur (codes identiques à un vrai GPU)
#include "check.h"
#include <cassert>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
__global__ void bad_access(int* p) { p[threadIdx.x * 1000000] = 1; }
__global__ void bad_assert(int x) { assert(x == 1); }
__global__ void ok() {}
static int child(int which) {
  if (which == 0) {
    bad_access<<<1, 32>>>((int*)0x10);
    cudaError_t e = cudaDeviceSynchronize();
    printf("accès illégal -> %s\n", cudaGetErrorName(e));
    if (e != cudaErrorIllegalAddress) return 1;
    // L'erreur est « collante » : le contexte est inutilisable ensuite
    if (cudaMalloc((void**)&e, 16) != cudaErrorIllegalAddress) return 2;
  } else {
    bad_assert<<<1, 1>>>(0);
    cudaError_t e = cudaDeviceSynchronize();
    printf("assert device -> %s\n", cudaGetErrorName(e));
    if (e != cudaErrorAssert) return 1;
  }
  return 0;
}
int main() {
  // Configurations invalides
  ok<<<1, 2048>>>();
  cudaError_t e = cudaGetLastError();
  printf("bloc de 2048 threads -> %s\n", cudaGetErrorName(e));
  EXPECT(e == cudaErrorInvalidConfiguration);
  ok<<<0, 1>>>();
  EXPECT(cudaGetLastError() == cudaErrorInvalidConfiguration);
  // Mémoire : au-delà de la VRAM du modèle émulé
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  void* big;
  e = cudaMalloc(&big, p.totalGlobalMem + (1ull << 30));
  printf("cudaMalloc(%zu Go) sur %s -> %s\n", (p.totalGlobalMem >> 30) + 1, p.name, cudaGetErrorName(e));
  EXPECT(e == cudaErrorMemoryAllocation);
  EXPECT(cudaGetLastError() == cudaErrorMemoryAllocation);
  EXPECT(cudaGetLastError() == cudaSuccess);
  // Appareil invalide
  EXPECT(cudaSetDevice(99) == cudaErrorInvalidDevice);
  cudaGetLastError();
  // Erreurs fatales dans des processus fils (elles corrompent le contexte)
  for (int w = 0; w < 2; w++) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) _exit(child(w));
    int st;
    waitpid(pid, &st, 0);
    EXPECT(WIFEXITED(st) && WEXITSTATUS(st) == 0);
  }
  printf("PASS\n");
}
