// gpuemu — tests NVML : processus « charge de travail » factice.
//
// Simule une application CUDA émulée en s'inscrivant dans le segment partagé
// (/dev/shm/gpuemu-<uid>.state) exactement comme le feraient libcuda/libcudart :
// mémoire allouée sur un appareil et noyaux exécutés (taux d'occupation choisi).
//
// Usage : fake_workload <index_global> <Mio> <secondes> [occupation_%]
//   Affiche « READY <pid> » une fois la mémoire déclarée, puis occupe le GPU
//   émulé pendant la durée demandée avant de se terminer.
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>

#include "gpuemu/shared_state.h"

using namespace gpuemu;

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: %s <index_global> <Mio> <secondes> [occupation_%%]\n", argv[0]);
    return 2;
  }
  int dev = atoi(argv[1]);
  long long mib = atoll(argv[2]);
  double secs = atof(argv[3]);
  int busy = argc > 4 ? atoi(argv[4]) : 100;
  if (busy < 0) busy = 0;
  if (busy > 100) busy = 100;

  shm::add_mem(dev, mib << 20);
  printf("READY %d\n", (int)getpid());
  fflush(stdout);

  // Tranches de 100 ms : `busy` % de la tranche est déclaré comme temps noyau.
  uint64_t end = shm::now_ns() + (uint64_t)(secs * 1e9);
  while (shm::now_ns() < end) {
    uint64_t t0 = shm::now_ns();
    uint64_t span = 100000000ull * (uint64_t)busy / 100ull;
    if (span) {
      timespec ts{0, (long)span};
      nanosleep(&ts, nullptr);
      shm::report_kernel(dev, t0, shm::now_ns());
    }
    uint64_t rest = 100000000ull - span;
    if (rest) {
      timespec ts{0, (long)rest};
      nanosleep(&ts, nullptr);
    }
  }
  shm::add_mem(dev, -(mib << 20));
  return 0;
}
