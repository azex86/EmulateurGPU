// gpuemu — test HIP : réduction en mémoire partagée, shuffles de warp, ballot,
// atomiques (entiers, flottants, CAS, min/max), __syncthreads_count.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

#define HIP_CHECK(x)                                                                     \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess) {                                                              \
      fprintf(stderr, "%s:%d %s : %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

// Réduction classique en mémoire partagée (taille de bloc = 256)
__global__ void reduce_shared(const int* in, long long* out, int n) {
  __shared__ int s[256];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  s[tid] = i < n ? in[i] : 0;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) s[tid] += s[tid + stride];
    __syncthreads();
  }
  if (tid == 0) atomicAdd((unsigned long long*)out, (unsigned long long)s[0]);
}

// Réduction par shuffles (warpSize = 32 dans gpuemu) + mémoire partagée dynamique
__global__ void reduce_shfl(const float* in, float* out, int n) {
  extern __shared__ float warp_sums[];
  float v = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) v += in[i];
  for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_down(v, off);
  int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize;
  if (lane == 0) warp_sums[wid] = v;
  __syncthreads();
  if (wid == 0) {
    v = lane < (int)(blockDim.x / warpSize) ? warp_sums[lane] : 0.0f;
    for (int off = warpSize / 2; off > 0; off >>= 1) v += __shfl_xor(v, off);
    if (lane == 0) atomicAdd(out, v);
  }
}

struct Stats {
  int count_even;
  unsigned int max_v;
  int min_v;
  unsigned int ballot_bits;
  int sync_count;
  unsigned long long cas_sum;
  double dsum;
};

__global__ void misc_atomics(const int* in, int n, Stats* st) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int v = i < n ? in[i] : 0;
  bool even = (i < n) && (v % 2 == 0);
  unsigned long long b = __ballot(even);
  if (threadIdx.x % warpSize == 0) atomicAdd(&st->ballot_bits, (unsigned)__popcll(b));
  int c = __syncthreads_count(even);
  if (threadIdx.x == 0) atomicAdd(&st->sync_count, c);
  if (i < n) {
    if (even) atomicAdd(&st->count_even, 1);
    atomicMax(&st->max_v, (unsigned)v);
    atomicMin(&st->min_v, v);
    atomicAdd(&st->dsum, 0.5);
    // addition via boucle CAS 64 bits
    unsigned long long old = st->cas_sum, assumed;
    do {
      assumed = old;
      old = atomicCAS(&st->cas_sum, assumed, assumed + (unsigned long long)v);
    } while (old != assumed);
  }
}

int main() {
  const int n = 1 << 16;
  std::vector<int> h(n);
  std::vector<float> hf(n);
  long long expect = 0;
  double fexpect = 0;
  for (int i = 0; i < n; i++) {
    h[i] = (i * 7) % 1000;
    hf[i] = (float)(i % 10) * 0.5f;
    expect += h[i];
    fexpect += hf[i];
  }
  int* d_in;
  float* d_f;
  long long* d_sum;
  float* d_fsum;
  Stats* d_st;
  HIP_CHECK(hipMalloc(&d_in, n * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_f, n * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_sum, sizeof(long long)));
  HIP_CHECK(hipMalloc(&d_fsum, sizeof(float)));
  HIP_CHECK(hipMalloc(&d_st, sizeof(Stats)));
  HIP_CHECK(hipMemcpy(d_in, h.data(), n * sizeof(int), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_f, hf.data(), n * sizeof(float), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_sum, 0, sizeof(long long)));
  HIP_CHECK(hipMemset(d_fsum, 0, sizeof(float)));
  Stats init{0, 0, 1 << 30, 0, 0, 0, 0.0};
  HIP_CHECK(hipMemcpy(d_st, &init, sizeof init, hipMemcpyHostToDevice));

  int fails = 0;
  reduce_shared<<<n / 256, 256>>>(d_in, d_sum, n);
  HIP_CHECK(hipGetLastError());
  long long got = 0;
  HIP_CHECK(hipMemcpy(&got, d_sum, sizeof got, hipMemcpyDeviceToHost));
  printf("réduction partagée : %lld (attendu %lld)\n", got, expect);
  fails += got != expect;

  reduce_shfl<<<64, 256, (256 / 32) * sizeof(float)>>>(d_f, d_fsum, n);
  HIP_CHECK(hipGetLastError());
  float fgot = 0;
  HIP_CHECK(hipMemcpy(&fgot, d_fsum, sizeof fgot, hipMemcpyDeviceToHost));
  printf("réduction shuffles : %.1f (attendu %.1f)\n", fgot, fexpect);
  fails += fgot != (float)fexpect;

  misc_atomics<<<(n + 255) / 256, 256>>>(d_in, n, d_st);
  HIP_CHECK(hipGetLastError());
  Stats st;
  HIP_CHECK(hipMemcpy(&st, d_st, sizeof st, hipMemcpyDeviceToHost));
  int even = 0, mn = 1 << 30;
  unsigned mx = 0;
  for (int v : h) {
    even += v % 2 == 0;
    mx = v > (int)mx ? v : mx;
    mn = v < mn ? v : mn;
  }
  printf("atomiques : pairs=%d/%d ballot=%u sync_count=%d max=%u/%u min=%d/%d cas=%llu/%lld dsum=%.1f\n", st.count_even,
         even, st.ballot_bits, st.sync_count, st.max_v, mx, st.min_v, mn, st.cas_sum, expect, st.dsum);
  fails += st.count_even != even || (int)st.ballot_bits != even || st.sync_count != even || st.max_v != mx ||
           st.min_v != mn || st.cas_sum != (unsigned long long)expect || st.dsum != n * 0.5;

  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_f));
  HIP_CHECK(hipFree(d_sum));
  HIP_CHECK(hipFree(d_fsum));
  HIP_CHECK(hipFree(d_st));
  printf(fails ? "reduce_atomics : ÉCHEC\n" : "reduce_atomics : OK\n");
  return fails ? 1 : 0;
}
