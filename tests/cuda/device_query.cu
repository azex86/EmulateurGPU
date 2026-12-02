// Équivalent de l'exemple « deviceQuery » des CUDA Samples
#include "check.h"
#include <cstring>
int main() {
  int n = 0, drv = 0, rt = 0;
  CK(cudaGetDeviceCount(&n));
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  printf("CUDA Driver Version / Runtime Version : %d.%d / %d.%d\n", drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);
  printf("Detected %d CUDA Capable device(s)\n", n);
  for (int d = 0; d < n; d++) {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, d));
    char bus[32];
    CK(cudaDeviceGetPCIBusId(bus, sizeof bus, d));
    size_t fr, tot;
    CK(cudaSetDevice(d));
    CK(cudaMemGetInfo(&fr, &tot));
    printf("\nDevice %d: \"%s\"\n", d, p.name);
    printf("  CUDA Capability Major/Minor version number:    %d.%d\n", p.major, p.minor);
    printf("  Total amount of global memory:                 %.0f MBytes (%zu bytes), free %.0f MBytes\n", p.totalGlobalMem / 1048576.0, p.totalGlobalMem, fr / 1048576.0);
    printf("  (%3d) Multiprocessors                           \n", p.multiProcessorCount);
    printf("  GPU Max Clock rate:                            %.0f MHz\n", p.clockRate * 1e-3);
    printf("  Memory Clock rate / Bus Width:                 %.0f Mhz / %d-bit\n", p.memoryClockRate * 1e-3, p.memoryBusWidth);
    printf("  L2 Cache Size:                                 %d bytes\n", p.l2CacheSize);
    printf("  Total shared memory per block / optin / SM:    %zu / %zu / %zu bytes\n", p.sharedMemPerBlock, p.sharedMemPerBlockOptin, p.sharedMemPerMultiprocessor);
    printf("  Warp size:                                     %d\n", p.warpSize);
    printf("  Max threads per multiprocessor / block:        %d / %d\n", p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock);
    printf("  Max dimension size of a thread block (x,y,z):  (%d, %d, %d)\n", p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
    printf("  Max dimension size of a grid size    (x,y,z):  (%d, %d, %d)\n", p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);
    printf("  Device PCI Domain ID / Bus ID / location ID:   %d / %d / %d  (%s)\n", p.pciDomainID, p.pciBusID, p.pciDeviceID, bus);
    printf("  UUID:                                          GPU-");
    for (int i = 0; i < 16; i++) printf("%02x%s", (unsigned char)p.uuid.bytes[i], (i == 3 || i == 5 || i == 7 || i == 9) ? "-" : "");
    printf("\n  Unified addressing / managed memory:           %s / %s\n", p.unifiedAddressing ? "Yes" : "No", p.managedMemory ? "Yes" : "No");
    EXPECT(p.warpSize == 32 && p.multiProcessorCount > 0 && p.totalGlobalMem > 0 && strlen(p.name) > 0);
  }
  if (const char* exp = getenv("EXPECT_NAME")) {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    EXPECT(strcmp(p.name, exp) == 0);
  }
  if (const char* e = getenv("EXPECT_COUNT")) EXPECT(n == atoi(e));
  printf("\nResult = PASS\n");
}
