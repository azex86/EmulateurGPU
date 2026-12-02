// Test des diagnostics du moteur (GPUEMU_MEMCHECK, lignes source).
// Usage : memcheck <cas>   cas = ok | oob | uaf | misaligned | shared | hostptr | null | trap
// « ok » ne doit produire aucun rapport (pas de faux positif) ; les autres cas
// contiennent un bogue volontaire et doivent échouer avec un message localisé.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

__device__ int g_counter;
__constant__ float c_scale[4] = {1.f, 2.f, 3.f, 4.f};

__device__ float helper(const float* p, int i) { return p[i] * c_scale[i & 3]; }

// Accès variés et corrects : partagée (statique, dynamique, générique), locale,
// variables de module, malloc device, atomiques, printf
__global__ void all_good(float* out, const float* in, int n) {
  __shared__ float tile[64];
  extern __shared__ float dyn[];
  float local[8];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  tile[threadIdx.x] = i < n ? in[i] : 0.f;
  dyn[threadIdx.x] = 1.f;
  float* gp = &tile[threadIdx.x];  // pointeur générique vers la mémoire partagée
  for (int k = 0; k < 8; k++) local[k] = *gp + k;
  __syncthreads();
  int* heap = (int*)malloc(16 * sizeof(int));
  heap[threadIdx.x & 15] = i;
  if (i < n) out[i] = helper(local, threadIdx.x & 7) + dyn[(threadIdx.x + 1) % blockDim.x] + heap[threadIdx.x & 15] * 0;
  free(heap);
  atomicAdd(&g_counter, 1);
  if (i == 0) printf("all_good : bloc 0 OK\n");
}

__global__ void off_by_one(float* a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i <= n) a[i] = 2.f * i;  // BOGUE : i == n écrit après la fin
}

__global__ void read_kernel(const float* a, float* out) { out[threadIdx.x] = a[threadIdx.x] + 1.f; }

__global__ void misaligned(const char* base, float* out) {
  const float* p = (const float*)(base + 2);  // BOGUE : adresse non multiple de 4
  out[threadIdx.x] = p[threadIdx.x];
}

__global__ void shared_oob(float* out, int k) {
  __shared__ float s[32];
  s[threadIdx.x] = threadIdx.x;
  __syncthreads();
  out[threadIdx.x] = s[threadIdx.x + k];  // BOGUE : dépasse s[] si k > 0
}

__global__ void do_trap(int* p) {
  if (threadIdx.x == 5) __trap();
  p[threadIdx.x] = 1;
}

static int check(cudaError_t e, const char* what) {
  printf("%s : %s\n", what, cudaGetErrorString(e));
  return e == cudaSuccess ? 0 : 1;
}

int main(int argc, char** argv) {
  const char* c = argc > 1 ? argv[1] : "ok";
  const int n = 100;
  float *a, *out;
  cudaMalloc(&a, n * sizeof(float));
  cudaMalloc(&out, 128 * sizeof(float));
  cudaMemset(a, 0, n * sizeof(float));
  cudaError_t e = cudaSuccess;
  if (!strcmp(c, "ok")) {
    all_good<<<2, 64, 64 * sizeof(float)>>>(out, a, n);
    e = cudaDeviceSynchronize();
    int cnt = 0;
    cudaMemcpyFromSymbol(&cnt, g_counter, sizeof cnt);
    printf("compteur = %d\n", cnt);
    if (e == cudaSuccess && cnt != 128) e = cudaErrorUnknown;
  } else if (!strcmp(c, "oob")) {
    off_by_one<<<1, 128>>>(a, n);
    e = cudaDeviceSynchronize();
  } else if (!strcmp(c, "uaf")) {
    float* tmp;
    cudaMalloc(&tmp, 256 * sizeof(float));
    cudaFree(tmp);
    read_kernel<<<1, 32>>>(tmp, out);  // BOGUE : tmp est libéré
    e = cudaDeviceSynchronize();
  } else if (!strcmp(c, "misaligned")) {
    misaligned<<<1, 32>>>((const char*)a, out);
    e = cudaDeviceSynchronize();
  } else if (!strcmp(c, "shared")) {
    shared_oob<<<1, 32>>>(out, 4);
    e = cudaDeviceSynchronize();
  } else if (!strcmp(c, "hostptr")) {
    static float host[32];
    read_kernel<<<1, 32>>>(host, out);  // BOGUE : pointeur hôte non enregistré
    e = cudaDeviceSynchronize();
  } else if (!strcmp(c, "null")) {
    read_kernel<<<1, 32>>>(nullptr, out);  // BOGUE : pointeur nul
    e = cudaDeviceSynchronize();
  } else if (!strcmp(c, "trap")) {
    do_trap<<<1, 32>>>((int*)out);
    e = cudaDeviceSynchronize();
  } else {
    fprintf(stderr, "cas inconnu : %s\n", c);
    return 2;
  }
  return check(e, c);
}
