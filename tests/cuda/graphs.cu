// Graphes CUDA : capture de flux (avec fork/join entre flux), construction explicite,
// rejeu multiple, invalidation d'une capture par une synchronisation.
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

#define CK(x)                                                                   \
  do {                                                                          \
    cudaError_t e_ = (x);                                                       \
    if (e_ != cudaSuccess) {                                                    \
      printf("ÉCHEC %s:%d %s : %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
      return 1;                                                                 \
    }                                                                           \
  } while (0)
#define EXPECT(c, ...)                 \
  do {                                 \
    if (!(c)) {                        \
      printf("ÉCHEC : " __VA_ARGS__); \
      printf("\n");                    \
      return 1;                        \
    }                                  \
  } while (0)

__global__ void add(float* a, float v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += v;
}
__global__ void mul(float* a, float v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] *= v;
}
__global__ void sum2(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

static int host_calls = 0;
static void CUDART_CB on_host(void* p) { host_calls += *(int*)p; }

int main() {
  const int n = 1000;
  float *a, *b, *c, *h;
  CK(cudaMalloc(&a, n * sizeof(float)));
  CK(cudaMalloc(&b, n * sizeof(float)));
  CK(cudaMalloc(&c, n * sizeof(float)));
  CK(cudaMallocHost(&h, n * sizeof(float)));
  cudaStream_t s1, s2;
  CK(cudaStreamCreate(&s1));
  CK(cudaStreamCreate(&s2));

  // --- 1. Capture simple : memset, noyaux, fonction hôte, copie vers l'hôte -------
  int one = 1;
  cudaGraph_t g;
  CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal));
  cudaStreamCaptureStatus st;
  CK(cudaStreamIsCapturing(s1, &st));
  EXPECT(st == cudaStreamCaptureStatusActive, "flux non capturé");
  CK(cudaMemsetAsync(a, 0, n * sizeof(float), s1));
  add<<<(n + 255) / 256, 256, 0, s1>>>(a, 3.f, n);
  mul<<<(n + 255) / 256, 256, 0, s1>>>(a, 2.f, n);
  CK(cudaLaunchHostFunc(s1, on_host, &one));
  CK(cudaMemcpyAsync(h, a, n * sizeof(float), cudaMemcpyDeviceToHost, s1));
  CK(cudaStreamEndCapture(s1, &g));
  CK(cudaStreamIsCapturing(s1, &st));
  EXPECT(st == cudaStreamCaptureStatusNone, "capture non terminée");
  EXPECT(host_calls == 0, "fonction hôte exécutée pendant la capture");
  size_t nn = 0;
  CK(cudaGraphGetNodes(g, nullptr, &nn));
  EXPECT(nn == 5, "%zu nœuds au lieu de 5", nn);
  cudaGraphExec_t ge;
  CK(cudaGraphInstantiate(&ge, g, 0));
  memset(h, 0, n * sizeof(float));
  for (int r = 0; r < 3; r++) CK(cudaGraphLaunch(ge, s1));
  CK(cudaStreamSynchronize(s1));
  EXPECT(h[0] == 6.f && h[n - 1] == 6.f, "capture simple : h[0]=%g", h[0]);
  EXPECT(host_calls == 3, "fonction hôte appelée %d fois", host_calls);
  printf("capture simple : %zu nœuds, rejoué 3 fois : OK\n", nn);

  // --- 2. Fork/join entre deux flux via des événements -----------------------------
  cudaEvent_t fork, join;
  CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
  CK(cudaMemset(a, 0, n * sizeof(float)));
  CK(cudaMemset(b, 0, n * sizeof(float)));
  cudaGraph_t g2;
  CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal));
  add<<<4, 256, 0, s1>>>(a, 1.f, n);
  CK(cudaEventRecord(fork, s1));
  CK(cudaStreamWaitEvent(s2, fork, 0));  // s2 rejoint la capture
  CK(cudaStreamIsCapturing(s2, &st));
  EXPECT(st == cudaStreamCaptureStatusActive, "s2 n'a pas rejoint la capture");
  add<<<4, 256, 0, s2>>>(b, 10.f, n);
  CK(cudaEventRecord(join, s2));
  CK(cudaStreamWaitEvent(s1, join, 0));
  sum2<<<4, 256, 0, s1>>>(a, b, c, n);
  CK(cudaStreamEndCapture(s1, &g2));
  cudaGraphExec_t ge2;
  CK(cudaGraphInstantiate(&ge2, g2, 0));
  CK(cudaGraphLaunch(ge2, s1));
  CK(cudaGraphLaunch(ge2, s1));
  CK(cudaMemcpy(h, c, n * sizeof(float), cudaMemcpyDeviceToHost));
  EXPECT(h[0] == 22.f && h[n - 1] == 22.f, "fork/join : h[0]=%g (attendu 22)", h[0]);
  printf("fork/join entre flux : OK\n");

  // --- 3. Construction explicite : dépendances ajoutées après coup, graphe enfant ---
  cudaGraph_t g3, child;
  CK(cudaGraphCreate(&g3, 0));
  CK(cudaGraphCreate(&child, 0));
  cudaGraphNode_t nset, nadd, nmul, nchild, nhost;
  cudaMemsetParams mp = {};
  mp.dst = a;
  mp.value = 0;
  mp.elementSize = 4;
  mp.width = n;
  mp.height = 1;
  CK(cudaGraphAddMemsetNode(&nset, g3, nullptr, 0, &mp));
  float v3 = 5.f, v2 = 3.f;
  int nv = n;
  void* add_args[] = {&a, &v3, &nv};
  void* mul_args[] = {&a, &v2, &nv};
  cudaKernelNodeParams kp = {};
  kp.func = (void*)mul;
  kp.gridDim = dim3(4);
  kp.blockDim = dim3(256);
  kp.kernelParams = mul_args;
  CK(cudaGraphAddKernelNode(&nmul, g3, nullptr, 0, &kp));  // ajouté avant add, mais doit s'exécuter après
  kp.func = (void*)add;
  kp.kernelParams = add_args;
  CK(cudaGraphAddKernelNode(&nadd, g3, &nset, 1, &kp));
  CK(cudaGraphAddDependencies(g3, &nadd, &nmul, 1));
  v3 = 1000.f;  // les paramètres sont copiés à la création du nœud
  cudaGraphNode_t cadd;
  float one_f = 1.f;
  void* cargs[] = {&a, &one_f, &nv};
  kp.kernelParams = cargs;
  CK(cudaGraphAddKernelNode(&cadd, child, nullptr, 0, &kp));
  CK(cudaGraphAddChildGraphNode(&nchild, g3, &nmul, 1, child));
  cudaHostNodeParams hp = {on_host, &one};
  CK(cudaGraphAddHostNode(&nhost, g3, &nchild, 1, &hp));
  cudaGraphExec_t ge3;
  CK(cudaGraphInstantiate(&ge3, g3, 0));
  CK(cudaGraphDestroy(g3));  // l'exécutable reste valide
  CK(cudaGraphDestroy(child));
  host_calls = 0;
  CK(cudaGraphLaunch(ge3, 0));
  CK(cudaMemcpy(h, a, n * sizeof(float), cudaMemcpyDeviceToHost));
  EXPECT(h[0] == 16.f && host_calls == 1, "graphe explicite : h[0]=%g (attendu (0+5)*3+1=16), hôte=%d", h[0], host_calls);
  printf("graphe explicite (dépendances, graphe enfant, nœud hôte) : OK\n");

  // --- 4. Synchronisation pendant la capture : capture invalidée -------------------
  CK(cudaStreamBeginCapture(s1, cudaStreamCaptureModeGlobal));
  add<<<1, 32, 0, s1>>>(a, 1.f, 32);
  EXPECT(cudaStreamSynchronize(s1) != cudaSuccess, "synchronisation acceptée pendant la capture");
  cudaGraph_t bad = nullptr;
  EXPECT(cudaStreamEndCapture(s1, &bad) == cudaErrorStreamCaptureInvalidated && !bad, "capture non invalidée");
  cudaGetLastError();
  printf("synchronisation pendant la capture refusée : OK\n");

  CK(cudaGraphExecDestroy(ge));
  CK(cudaGraphExecDestroy(ge2));
  CK(cudaGraphExecDestroy(ge3));
  CK(cudaGraphDestroy(g));
  CK(cudaGraphDestroy(g2));
  printf("PASS\n");
  return 0;
}
