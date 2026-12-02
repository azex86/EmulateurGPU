// API driver : chargement d'un module PTX écrit à la main + cuLaunchKernel
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#define CKD(x)                                                   \
  do {                                                           \
    CUresult r_ = (x);                                           \
    if (r_ != CUDA_SUCCESS) {                                    \
      const char* s;                                             \
      cuGetErrorName(r_, &s);                                    \
      fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, s); \
      exit(1);                                                   \
    }                                                            \
  } while (0)
static const char* kPtx = R"(
.version 7.0
.target sm_70
.address_size 64
.visible .entry saxpy(.param .u64 x, .param .u64 y, .param .f32 a, .param .u32 n)
{
  .reg .pred %p;
  .reg .f32 %f<4>;
  .reg .b32 %r<5>;
  .reg .b64 %rd<6>;
  ld.param.u64 %rd1, [x];
  ld.param.u64 %rd2, [y];
  ld.param.f32 %f1, [a];
  ld.param.u32 %r1, [n];
  mov.u32 %r2, %ctaid.x;
  mov.u32 %r3, %ntid.x;
  mov.u32 %r4, %tid.x;
  mad.lo.s32 %r2, %r2, %r3, %r4;
  setp.ge.u32 %p, %r2, %r1;
  @%p bra DONE;
  mul.wide.u32 %rd3, %r2, 4;
  add.s64 %rd4, %rd1, %rd3;
  add.s64 %rd5, %rd2, %rd3;
  ld.global.f32 %f2, [%rd4];
  ld.global.f32 %f3, [%rd5];
  fma.rn.f32 %f3, %f1, %f2, %f3;
  st.global.f32 [%rd5], %f3;
DONE:
  ret;
}
)";
int main() {
  CKD(cuInit(0));
  int n = 0, ver = 0;
  CKD(cuDeviceGetCount(&n));
  CKD(cuDriverGetVersion(&ver));
  CUdevice dev;
  CKD(cuDeviceGet(&dev, 0));
  char name[128];
  CKD(cuDeviceGetName(name, sizeof name, dev));
  int maj, mn;
  CKD(cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
  CKD(cuDeviceGetAttribute(&mn, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
  printf("pilote %d, %d appareil(s), appareil 0 : %s (sm_%d%d)\n", ver, n, name, maj, mn);
  CUcontext ctx;
  CKD(cuCtxCreate(&ctx, 0, dev));
  CUmodule mod;
  char log[1024] = "";
  CUjit_option opts[] = {CU_JIT_INFO_LOG_BUFFER, CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES};
  void* vals[] = {log, (void*)(uintptr_t)sizeof log};
  CKD(cuModuleLoadDataEx(&mod, kPtx, 2, opts, vals));
  printf("journal JIT : %s\n", log);
  CUfunction f;
  CKD(cuModuleGetFunction(&f, mod, "saxpy"));
  const unsigned N = 100000;
  float* hx = new float[N];
  float* hy = new float[N];
  for (unsigned i = 0; i < N; i++) { hx[i] = i; hy[i] = 1; }
  CUdeviceptr dx, dy;
  CKD(cuMemAlloc(&dx, N * 4));
  CKD(cuMemAlloc(&dy, N * 4));
  CKD(cuMemcpyHtoD(dx, hx, N * 4));
  CKD(cuMemcpyHtoD(dy, hy, N * 4));
  float a = 3;
  unsigned nn = N;
  void* args[] = {&dx, &dy, &a, &nn};
  CKD(cuLaunchKernel(f, (N + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
  CKD(cuCtxSynchronize());
  CKD(cuMemcpyDtoH(hy, dy, N * 4));
  for (unsigned i = 0; i < N; i++)
    if (hy[i] != 3.0f * i + 1) { printf("ÉCHEC en %u\n", i); return 1; }
  size_t fr, tot;
  CKD(cuMemGetInfo(&fr, &tot));
  printf("mémoire : %zu Mio libres / %zu Mio\n", fr >> 20, tot >> 20);
  CKD(cuMemFree(dx));
  CKD(cuMemFree(dy));
  CKD(cuModuleUnload(mod));
  CKD(cuCtxDestroy(ctx));
  printf("PASS\n");
}
