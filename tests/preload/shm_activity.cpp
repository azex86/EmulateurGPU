// gpuemu — test : simule de l'activité sur un GPU émulé via l'état partagé
// (/dev/shm), pour vérifier les attributs dynamiques du faux sysfs
// (mem_info_vram_used, gpu_busy_percent, hwmon power1_average...).
// Usage : shm_activity <index_gpu> <octets_alloués> <secondes>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>

#include "gpuemu/shared_state.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s <gpu> <bytes> <seconds>\n", argv[0]);
    return 2;
  }
  int dev = atoi(argv[1]);
  long long bytes = atoll(argv[2]);
  double secs = atof(argv[3]);
  gpuemu::shm::add_mem(dev, bytes);
  uint64_t end = gpuemu::shm::now_ns() + (uint64_t)(secs * 1e9);
  while (gpuemu::shm::now_ns() < end) {
    uint64_t t0 = gpuemu::shm::now_ns();
    usleep(2000);  // « noyau » de 2 ms en continu -> activité ~100 %
    gpuemu::shm::report_kernel(dev, t0, gpuemu::shm::now_ns());
  }
  gpuemu::shm::add_mem(dev, -bytes);
  return 0;
}
