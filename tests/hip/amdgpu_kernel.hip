// gpuemu — programme HIP « natif AMD » (sans les en-têtes gpuemu) utilisé par
// amdgpu_reject.sh : compilé pour gfx942, son lancement doit renvoyer
// hipErrorNoBinaryForGpu (209) avec gpuemu.
#include <stddef.h>
#include <stdio.h>
struct dim3 {
  unsigned x, y, z;
  __attribute__((host, device)) constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
typedef struct ihipStream_t* hipStream_t;
typedef int hipError_t;
extern "C" hipError_t __hipPushCallConfiguration(dim3 g, dim3 b, size_t s = 0, hipStream_t st = 0);
extern "C" hipError_t __hipPopCallConfiguration(dim3* g, dim3* b, size_t* s, hipStream_t* st);
extern "C" hipError_t hipLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t s, hipStream_t st);
extern "C" hipError_t hipGetLastError(void);
extern "C" const char* hipGetErrorName(hipError_t);
__attribute__((global)) void k(int* a) { a[__builtin_amdgcn_workitem_id_x()] = 1; }
int main() {
  k<<<1, 64>>>(nullptr);
  hipError_t e = hipGetLastError();
  printf("lancement d'un noyau AMDGPU natif : %s\n", hipGetErrorName(e));
  return e == 209 ? 0 : 1;
}
