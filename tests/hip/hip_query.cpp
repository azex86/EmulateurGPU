// gpuemu — test des requêtes HIP (sans noyau) : appareils, propriétés, mémoire,
// pointeurs, flux, événements, erreurs.
//
// Se compile avec un compilateur C++ ordinaire et les en-têtes de substitution :
//   g++ -std=c++17 -I<stage>/share/gpuemu/hip/include hip_query.cpp
//       -L<stage>/lib/gpuemu/amd -lamdhip64 -o hip_query
// ou avec gpuemu-hipcc. Exécution : GPUEMU_GPUS=mi300x:2,rx7900xtx ./hip_query
#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>

static int g_fail = 0;
#define CHECK(expr)                                                                          \
  do {                                                                                       \
    hipError_t _e = (expr);                                                                  \
    if (_e != hipSuccess) {                                                                  \
      printf("ÉCHEC %s:%d %s -> %s (%s)\n", __FILE__, __LINE__, #expr, hipGetErrorName(_e), \
             hipGetErrorString(_e));                                                         \
      g_fail++;                                                                              \
    }                                                                                        \
  } while (0)
#define EXPECT(cond)                                              \
  do {                                                            \
    if (!(cond)) {                                                \
      printf("ÉCHEC %s:%d : %s\n", __FILE__, __LINE__, #cond);    \
      g_fail++;                                                   \
    }                                                             \
  } while (0)

int main() {
  int rt = 0, drv = 0;
  CHECK(hipRuntimeGetVersion(&rt));
  CHECK(hipDriverGetVersion(&drv));
  printf("HIP runtime %d (%d.%d.%d), pilote %d — en-têtes HIP_VERSION=%d\n", rt, rt / 10000000, rt / 100000 % 100,
         rt % 100000, drv, HIP_VERSION);

  int n = 0;
  hipError_t e = hipGetDeviceCount(&n);
  if (e == hipErrorNoDevice) {
    printf("aucun GPU AMD émulé (définissez GPUEMU_GPUS)\n");
    return 2;
  }
  CHECK(e);
  printf("%d appareil(s) HIP\n", n);

  for (int d = 0; d < n; d++) {
    hipDeviceProp_t p;
    CHECK(hipGetDeviceProperties(&p, d));
    char bus[32] = {0};
    CHECK(hipDeviceGetPCIBusId(bus, sizeof bus, d));
    hipUUID u;
    CHECK(hipDeviceGetUuid(&u, d));
    printf("[%d] %s | %s | CU=%d | wavefront=%d | VRAM=%.1f Gio | horloge=%d MHz | mém %d MHz x %d bits | L2=%d Kio | PCI %s | UUID '%.16s'\n",
           d, p.name, p.gcnArchName, p.multiProcessorCount, p.warpSize, p.totalGlobalMem / 1073741824.0,
           p.clockRate / 1000, p.memoryClockRate / 1000, p.memoryBusWidth, p.l2CacheSize / 1024, bus, u.bytes);
    int v = 0;
    CHECK(hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, d));
    EXPECT(v == p.multiProcessorCount);
    CHECK(hipDeviceGetAttribute(&v, hipDeviceAttributeWarpSize, d));
    EXPECT(v == p.warpSize);
    CHECK(hipDeviceGetAttribute(&v, hipDeviceAttributeComputeCapabilityMajor, d));
    EXPECT(v == p.major);
    int major = 0, minor = 0;
    CHECK(hipDeviceComputeCapability(&major, &minor, d));
    EXPECT(major == p.major && minor == p.minor);
    int byBus = -1;
    CHECK(hipDeviceGetByPCIBusId(&byBus, bus));
    EXPECT(byBus == d);
    char name[256];
    CHECK(hipDeviceGetName(name, sizeof name, d));
    EXPECT(strcmp(name, p.name) == 0);
  }

  // Appareil courant
  CHECK(hipSetDevice(0));
  EXPECT(hipSetDevice(n) == hipErrorInvalidDevice);
  EXPECT(hipGetLastError() == hipErrorInvalidDevice);
  EXPECT(hipGetLastError() == hipSuccess);
  int cur = -1;
  CHECK(hipGetDevice(&cur));
  EXPECT(cur == 0);

  // Mémoire : comptabilité VRAM
  size_t fr0 = 0, tot = 0;
  CHECK(hipMemGetInfo(&fr0, &tot));
  void* big = nullptr;
  size_t sz = 8ull << 30;  // 8 Gio : réservation paresseuse (mmap NORESERVE)
  CHECK(hipMalloc(&big, sz));
  size_t fr1 = 0;
  CHECK(hipMemGetInfo(&fr1, &tot));
  printf("hipMemGetInfo : total %.1f Gio, libre %.2f -> %.2f Gio après hipMalloc(8 Gio)\n", tot / 1073741824.0,
         fr0 / 1073741824.0, fr1 / 1073741824.0);
  EXPECT(fr0 - fr1 == sz);
  void* tooBig = nullptr;
  EXPECT(hipMalloc(&tooBig, tot) == hipErrorOutOfMemory);
  (void)hipGetLastError();

  // Attributs de pointeurs
  hipPointerAttribute_t a;
  CHECK(hipPointerGetAttributes(&a, (char*)big + 100));
  EXPECT(a.type == hipMemoryTypeDevice && a.device == 0 && a.hostPointer == nullptr);
  void* h = nullptr;
  CHECK(hipHostMalloc(&h, 1 << 20, hipHostMallocDefault));
  CHECK(hipPointerGetAttributes(&a, h));
  EXPECT(a.type == hipMemoryTypeHost && a.hostPointer == h);
  void* m = nullptr;
  CHECK(hipMallocManaged(&m, 4096));
  CHECK(hipPointerGetAttributes(&a, m));
  EXPECT(a.type == hipMemoryTypeManaged && a.isManaged == 1);
  int local = 0;
  CHECK(hipPointerGetAttributes(&a, &local));
  EXPECT(a.type == hipMemoryTypeUnregistered && a.device == hipInvalidDeviceId);

  // Copies, memset
  int* d_buf = nullptr;
  CHECK(hipMalloc(&d_buf, 1024 * sizeof(int)));
  int hbuf[1024];
  for (int i = 0; i < 1024; i++) hbuf[i] = i;
  CHECK(hipMemcpy(d_buf, hbuf, sizeof hbuf, hipMemcpyHostToDevice));
  CHECK(hipMemsetD32(d_buf + 512, 7, 512));
  int back[1024];
  CHECK(hipMemcpy(back, d_buf, sizeof back, hipMemcpyDeviceToHost));
  EXPECT(back[10] == 10 && back[511] == 511 && back[512] == 7 && back[1023] == 7);
  EXPECT(hipMemcpy(d_buf, hbuf, sizeof hbuf * 2, hipMemcpyHostToDevice) == hipErrorInvalidValue);  // débordement
  (void)hipGetLastError();
  void* pitched = nullptr;
  size_t pitch = 0;
  CHECK(hipMallocPitch(&pitched, &pitch, 100, 10));
  EXPECT(pitch == 256);
  CHECK(hipMemcpy2D(pitched, pitch, hbuf, 100, 100, 10, hipMemcpyHostToDevice));
  CHECK(hipMemset2D(pitched, pitch, 0, 100, 10));

  // Flux et événements (temps réels)
  hipStream_t s;
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
  hipEvent_t t0, t1;
  CHECK(hipEventCreate(&t0));
  CHECK(hipEventCreate(&t1));
  CHECK(hipEventRecord(t0, s));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(hipMemcpyAsync(back, d_buf, sizeof back, hipMemcpyDeviceToHost, s));
  CHECK(hipEventRecord(t1, s));
  CHECK(hipStreamSynchronize(s));
  CHECK(hipEventSynchronize(t1));
  float ms = 0;
  CHECK(hipEventElapsedTime(&ms, t0, t1));
  printf("hipEventElapsedTime : %.2f ms (attendu ~20 ms)\n", ms);
  EXPECT(ms >= 19.0f && ms < 1000.0f);
  hipStreamCaptureStatus cs;
  CHECK(hipStreamIsCapturing(s, &cs));
  EXPECT(cs == hipStreamCaptureStatusNone);
  int least = 0, greatest = 0;
  CHECK(hipDeviceGetStreamPriorityRange(&least, &greatest));
  CHECK(hipStreamDestroy(s));
  EXPECT(hipStreamQuery(s) == hipErrorInvalidHandle);
  (void)hipGetLastError();
  CHECK(hipEventDestroy(t0));
  CHECK(hipEventDestroy(t1));

  // Pair à pair
  if (n > 1) {
    int can = 0;
    CHECK(hipDeviceCanAccessPeer(&can, 0, 1));
    EXPECT(can == 1);
    CHECK(hipDeviceEnablePeerAccess(1, 0));
    EXPECT(hipDeviceEnablePeerAccess(1, 0) == hipErrorPeerAccessAlreadyEnabled);
    (void)hipGetLastError();
    uint32_t lt = 0, hops = 0;
    CHECK(hipExtGetLinkTypeAndHopCount(0, 1, &lt, &hops));
    printf("lien 0<->1 : type %u (%s), %u saut(s)\n", lt, lt == 4 ? "XGMI" : "PCIe", hops);
  }

  // Erreurs
  EXPECT(strcmp(hipGetErrorName(hipErrorNoBinaryForGpu), "hipErrorNoBinaryForGpu") == 0);
  EXPECT(strcmp(hipGetErrorString(hipErrorOutOfMemory), "out of memory") == 0);

  CHECK(hipFree(d_buf));
  CHECK(hipFree(pitched));
  CHECK(hipFree(m));
  CHECK(hipHostFree(h));
  CHECK(hipFree(big));
  size_t fr2 = 0;
  CHECK(hipMemGetInfo(&fr2, &tot));
  EXPECT(fr2 == fr0);

  printf(g_fail ? "hip_query : %d échec(s)\n" : "hip_query : OK\n", g_fail);
  return g_fail ? 1 : 0;
}
