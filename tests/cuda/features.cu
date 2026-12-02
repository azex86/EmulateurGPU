// Fonctionnalités variées du runtime et du langage CUDA
#include "check.h"
#include <cstring>
__constant__ float c_coef[8];
__device__ int d_counter;
__device__ float d_table[16];
__managed__ int m_value;

__global__ void use_symbols(float* out) {
  int i = threadIdx.x;
  out[i] = c_coef[i % 8] * 2.0f + d_table[i % 16];
  atomicAdd(&d_counter, 1);
  if (i == 0) m_value += 42;
}

// Mémoire partagée dynamique (extern __shared__) + inversion
__global__ void reverse_dyn(int* a, int n) {
  extern __shared__ int s[];
  int t = threadIdx.x;
  if (t < n) s[t] = a[t];
  __syncthreads();
  if (t < n) a[t] = s[n - 1 - t];
}

// printf device, malloc device, divergence, fonctions mathématiques
__global__ void misc(double* out) {
  int t = threadIdx.x;
  int* scratch = (int*)malloc(4 * sizeof(int));
  for (int k = 0; k < 4; k++) scratch[k] = t * k;
  double v = 0;
  if (t % 3 == 0) v = sin((double)t) + cbrt(27.0);
  else if (t % 3 == 1) v = log1p((double)t) * erf(0.5);
  else v = pow(2.0, (double)scratch[2] / 32.0);
  free(scratch);
  out[t] = v;
  if (t == 5) printf("[device] thread %d : v=%.6f, warp %d, lane %d\n", t, v, t / warpSize, t % warpSize);
}

struct Pair { int a; double b; char c; };
__global__ void struct_param(Pair p, int* out) { out[0] = p.a + (int)p.b + p.c; }

__global__ void grid3d(int* out, int nx, int ny) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y, z = blockIdx.z;
  if (x < nx && y < ny) out[(z * ny + y) * nx + x] = x + 100 * y + 10000 * z;
}

int main() {
  // Symboles
  float coef[8], table[16];
  for (int i = 0; i < 8; i++) coef[i] = i;
  for (int i = 0; i < 16; i++) table[i] = 0.5f * i;
  CK(cudaMemcpyToSymbol(c_coef, coef, sizeof coef));
  CK(cudaMemcpyToSymbol(d_table, table, sizeof table));
  int zero = 0;
  CK(cudaMemcpyToSymbol(d_counter, &zero, sizeof zero));
  int one = 1;
  CK(cudaMemcpyToSymbol(m_value, &one, sizeof one));
  float* out;
  CK(cudaMallocManaged(&out, 64 * sizeof(float)));
  use_symbols<<<1, 64>>>(out);
  CK(cudaDeviceSynchronize());
  int cnt = 0;
  CK(cudaMemcpyFromSymbol(&cnt, d_counter, sizeof cnt));
  EXPECT(cnt == 64);
  for (int i = 0; i < 64; i++) EXPECT(out[i] == (i % 8) * 2.0f + 0.5f * (i % 16));
  int mv = 0;
  CK(cudaMemcpyFromSymbol(&mv, m_value, sizeof mv));
  EXPECT(mv == 43);
  void* sym = nullptr;
  size_t ssz = 0;
  CK(cudaGetSymbolAddress(&sym, d_table));
  CK(cudaGetSymbolSize(&ssz, d_table));
  EXPECT(sym != nullptr && ssz == sizeof table);
  printf("symboles __constant__/__device__/__managed__ : OK\n");

  // Mémoire partagée dynamique
  int n = 200, h[200];
  for (int i = 0; i < n; i++) h[i] = i;
  int* da;
  CK(cudaMalloc(&da, n * 4));
  CK(cudaMemcpy(da, h, n * 4, cudaMemcpyHostToDevice));
  reverse_dyn<<<1, 256, n * sizeof(int)>>>(da, n);
  CK(cudaGetLastError());
  CK(cudaMemcpy(h, da, n * 4, cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) EXPECT(h[i] == n - 1 - i);
  printf("mémoire partagée dynamique : OK\n");

  // Plus de 48 Kio de mémoire partagée dynamique : refusé sans cudaFuncSetAttribute
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  size_t big = 64 * 1024;
  reverse_dyn<<<1, 32, big>>>(da, 32);
  cudaError_t e = cudaGetLastError();
  if (p.sharedMemPerBlockOptin >= big) {
    EXPECT(e == cudaErrorInvalidValue || e == cudaErrorInvalidConfiguration);
    CK(cudaFuncSetAttribute(reverse_dyn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)big));
    reverse_dyn<<<1, 32, big>>>(da, 32);
    CK(cudaGetLastError());
    printf("opt-in mémoire partagée > 48 Kio : OK\n");
  }

  // Divers
  double* dv;
  CK(cudaMalloc(&dv, 32 * 8));
  misc<<<1, 32>>>(dv);
  CK(cudaDeviceSynchronize());
  double hv[32];
  CK(cudaMemcpy(hv, dv, sizeof hv, cudaMemcpyDeviceToHost));
  EXPECT(fabs(hv[0] - 3.0) < 1e-12 && fabs(hv[1] - log1p(1.0) * erf(0.5)) < 1e-12 && fabs(hv[2] - pow(2.0, 4.0 / 32)) < 1e-12);
  printf("maths double, malloc device, printf : OK\n");

  // Structure passée par valeur
  int* dr;
  CK(cudaMalloc(&dr, 4));
  struct_param<<<1, 1>>>(Pair{40, 1.9, 1}, dr);
  int r;
  CK(cudaMemcpy(&r, dr, 4, cudaMemcpyDeviceToHost));
  EXPECT(r == 42);

  // Grille 3D
  int nx = 37, ny = 19, nz = 3;
  int* dg;
  CK(cudaMalloc(&dg, nx * ny * nz * 4));
  grid3d<<<dim3((nx + 7) / 8, (ny + 7) / 8, nz), dim3(8, 8)>>>(dg, nx, ny);
  int* hg = new int[nx * ny * nz];
  CK(cudaMemcpy(hg, dg, nx * ny * nz * 4, cudaMemcpyDeviceToHost));
  for (int z = 0; z < nz; z++)
    for (int y = 0; y < ny; y++)
      for (int x = 0; x < nx; x++) EXPECT(hg[(z * ny + y) * nx + x] == x + 100 * y + 10000 * z);
  printf("structure par valeur, grille 3D : OK\n");

  // Flux, événements, attributs de fonction, occupation
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  CK(cudaMemsetAsync(dg, 0, 16, s));
  grid3d<<<1, 1, 0, s>>>(dg, 1, 1);
  CK(cudaStreamSynchronize(s));
  CK(cudaStreamDestroy(s));
  cudaFuncAttributes fa;
  CK(cudaFuncGetAttributes(&fa, reverse_dyn));
  int minGrid = 0, bs = 0, nb = 0;
  CK(cudaOccupancyMaxPotentialBlockSize(&minGrid, &bs, grid3d, 0, 0));
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, grid3d, 256, 0));
  printf("attributs : maxThreadsPerBlock=%d numRegs=%d ; occupation : bloc optimal %d, grille min %d, %d blocs/SM\n",
         fa.maxThreadsPerBlock, fa.numRegs, bs, minGrid, nb);
  EXPECT(bs > 0 && minGrid > 0 && nb > 0);
  cudaPointerAttributes pa;
  CK(cudaPointerGetAttributes(&pa, dg));
  EXPECT(pa.type == cudaMemoryTypeDevice);
  CK(cudaPointerGetAttributes(&pa, out));
  EXPECT(pa.type == cudaMemoryTypeManaged);
  printf("PASS\n");
}
