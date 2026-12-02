// gpuemu — test HIP : demi-précision (hip_fp16.h), shuffles 64 bits, intrinsèques
// de warp (ballot, any/all, activemask, lane id), warpSize device = 32.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdio>

struct Out {
  float h_sum;
  double shfl_d;
  long long shfl_ll;
  unsigned long long ballot;
  int any_v, all_v;
  int warp_size;
  unsigned lane_last;
  unsigned long long active;
};

__global__ void kern(const __half* a, const __half* b, int n, Out* o) {
  int t = threadIdx.x;
  __half s = __float2half(0.0f);
  if (t < n) s = __hfma(a[t], b[t], __float2half(1.0f));
  // somme par shuffles des 32 valeurs (converties en float)
  float v = __half2float(s);
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  double d = (double)t * 1.5;
  double dn = __shfl(d, 31);
  long long ll = (long long)t << 40;
  long long lln = __shfl_down(ll, 1);
  unsigned long long b2 = __ballot(t % 3 == 0);
  int an = __any(t == 5), al = __all(t >= 0);
  unsigned long long am = __activemask();  // hors de toute divergence : 32 lanes actives
  if (t == 0) {
    o->h_sum = v;
    o->shfl_d = dn;
    o->shfl_ll = lln;
    o->ballot = b2;
    o->any_v = an;
    o->all_v = al;
    o->warp_size = warpSize;
    o->active = am;
  }
  if (t == 31) o->lane_last = __lane_id();
}

int main() {
  const int n = 32;
  __half ha[n], hb[n];
  float expect = 0;
  for (int i = 0; i < n; i++) {
    ha[i] = __float2half(0.5f * i);
    hb[i] = __float2half(2.0f);
    expect += 0.5f * i * 2.0f + 1.0f;
  }
  __half *da, *db;
  Out* dout;
  hipMalloc(&da, sizeof ha);
  hipMalloc(&db, sizeof hb);
  hipMalloc(&dout, sizeof(Out));
  hipMemcpy(da, ha, sizeof ha, hipMemcpyHostToDevice);
  hipMemcpy(db, hb, sizeof hb, hipMemcpyHostToDevice);
  kern<<<1, 32>>>(da, db, n, dout);
  hipError_t e = hipGetLastError();
  Out o;
  hipMemcpy(&o, dout, sizeof o, hipMemcpyDeviceToHost);
  printf("fp16 somme=%.1f (attendu %.1f) shfl_d=%.1f shfl_ll=%lld ballot=%llx any=%d all=%d warpSize=%d lane31=%u actif=%llx (%s)\n",
         o.h_sum, expect, o.shfl_d, o.shfl_ll, o.ballot, o.any_v, o.all_v, o.warp_size, o.lane_last, o.active,
         hipGetErrorName(e));
  bool ok = e == hipSuccess && o.h_sum == expect && o.shfl_d == 46.5 && o.shfl_ll == (1ll << 40) &&
            o.ballot == 0x49249249ull && o.any_v && o.all_v && o.warp_size == 32 && o.lane_last == 31 &&
            o.active == 0xffffffffull;
  printf(ok ? "fp16_warp : OK\n" : "fp16_warp : ÉCHEC\n");
  return ok ? 0 : 1;
}
