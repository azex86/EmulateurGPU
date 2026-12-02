// gpuemu — test HIP : printf device, fonctions mathématiques (float/double, std::),
// mémoire __constant__ / __device__ (hipMemcpyToSymbol/FromSymbol), __managed__,
// types vectoriels, intrinsèques.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>

#define HIP_CHECK(x)                                                                     \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess) {                                                              \
      fprintf(stderr, "%s:%d %s : %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

__constant__ float coeffs[4];
__device__ int counter;
__device__ double results[16];
__managed__ int managed_value = 41;

__global__ void hello(int tag) {
  if (threadIdx.x < 2)
    printf("bonjour depuis le bloc %d, thread %d (tag=%d, pi=%.3f)\n", (int)blockIdx.x, (int)threadIdx.x, tag,
           3.14159);
}

__global__ void maths(float x, double y) {
  results[0] = sinf(x);
  results[1] = expf(x);
  results[2] = powf(x, 2.5f);
  results[3] = sqrtf(x);
  results[4] = std::sin(y);
  results[5] = log(y);
  results[6] = std::pow(y, 3.0);
  results[7] = fmaf(x, 2.0f, 1.0f);
  results[8] = coeffs[0] + coeffs[1] * x + coeffs[2] * x * x + coeffs[3] * x * x * x;
  results[9] = __popc(0xF0F0u) + __clz(1) + __ffs(8);
  results[10] = atan2(y, 2.0) + tanhf(x) + erff(x) + rsqrtf(4.0f);
  float4 v = make_float4(1, 2, 3, 4) * 2.0f + float4(1.0f);
  results[11] = v.x + v.y + v.z + v.w;
  results[12] = fminf(x, -1.0f) + fmaxf(x, 10.0f) + floorf(2.7f) + ceil(2.2) + fabs(-3.0);
  results[13] = __int_as_float(0x3f800000) + __saturatef(5.0f) + (float)min(3, 7) + (float)max(3u, 7u);
  atomicAdd(&counter, 1);
  managed_value += 1;
}

int main() {
  hello<<<2, 32>>>(7);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  fflush(stdout);

  float c[4] = {1.0f, 0.5f, 0.25f, 0.125f};
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(coeffs), c, sizeof c));
  int zero = 0;
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(counter), &zero, sizeof zero, 0, hipMemcpyHostToDevice));
  size_t sz = 0;
  HIP_CHECK(hipGetSymbolSize(&sz, HIP_SYMBOL(results)));
  void* addr = nullptr;
  HIP_CHECK(hipGetSymbolAddress(&addr, HIP_SYMBOL(results)));
  printf("symbole results : %zu octets à %p ; managed_value = %d\n", sz, addr, managed_value);

  float x = 1.5f;
  double y = 2.0;
  maths<<<1, 1>>>(x, y);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());
  double r[16];
  HIP_CHECK(hipMemcpyFromSymbol(r, HIP_SYMBOL(results), sizeof r));
  int cnt = 0;
  HIP_CHECK(hipMemcpyFromSymbol(&cnt, HIP_SYMBOL(counter), sizeof cnt));

  double expect[14] = {sinf(x), expf(x), powf(x, 2.5f), sqrtf(x), std::sin(y), std::log(y), std::pow(y, 3.0),
                       fmaf(x, 2.0f, 1.0f),
                       c[0] + c[1] * x + c[2] * x * x + c[3] * x * x * x,
                       8 + 31 + 4,
                       std::atan2(y, 2.0) + std::tanh(x) + std::erf(x) + 0.5,
                       (2 + 1) + (4 + 1) + (6 + 1) + (8 + 1),
                       -1.0 + 10.0 + 2.0 + 3.0 + 3.0,
                       1.0 + 1.0 + 3.0 + 7.0};
  int fails = 0;
  for (int i = 0; i < 14; i++) {
    double tol = 1e-5 * (1 + std::fabs(expect[i]));
    bool ok = std::fabs(r[i] - expect[i]) <= tol;
    if (!ok) {
      printf("  résultat %d : %.9g, attendu %.9g\n", i, r[i], expect[i]);
      fails++;
    }
  }
  printf("maths : %d écart(s) ; compteur=%d ; managed_value=%d (attendu 42)\n", fails, cnt, managed_value);
  fails += cnt != 1 || managed_value != 42;
  printf(fails ? "printf_math : ÉCHEC\n" : "printf_math : OK\n");
  return fails ? 1 : 0;
}
