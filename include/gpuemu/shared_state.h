// gpuemu — état partagé entre processus (/dev/shm)
//
// Permet aux outils de supervision (nvidia-smi, rocm-smi, NVML...) de voir les
// processus qui utilisent les GPU émulés, la mémoire allouée et l'activité.
// Segment : /dev/shm/gpuemu-<uid>.state, mappé en mémoire, mis à jour par
// opérations atomiques (pas de verrou). Les entrées de processus morts sont
// ignorées / recyclées automatiquement.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace gpuemu::shm {

constexpr int kMaxDevices = 64;
constexpr int kMaxProcs = 256;

struct ProcInfo {
  int pid = 0;
  int device = 0;              // index global de l'appareil
  uint64_t mem_used = 0;       // octets
  std::string name;            // nom du processus
  bool compute = true;
};

struct DeviceActivity {
  uint64_t mem_used = 0;       // somme des processus vivants
  int utilization_pct = 0;     // activité « noyaux » récente (fenêtre ~1 s)
  uint64_t kernels_launched = 0;
};

// --- Côté producteur (bibliothèques d'exécution) ---
// Ajoute delta (positif ou négatif) à la mémoire utilisée par CE processus sur `device`.
void add_mem(int device, int64_t delta);
// Signale qu'un noyau s'est exécuté pendant [start_ns, end_ns] (horloge CLOCK_MONOTONIC).
void report_kernel(int device, uint64_t start_ns, uint64_t end_ns);

// --- Côté consommateur (outils) ---
std::vector<ProcInfo> list_processes();
DeviceActivity device_activity(int device);

uint64_t now_ns();  // CLOCK_MONOTONIC en ns

}  // namespace gpuemu::shm
