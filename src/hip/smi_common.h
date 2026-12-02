// gpuemu — données communes aux outils de supervision AMD émulés (rocm-smi, amd-smi)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gpuemu/devices.h"
#include "gpuemu/profile.h"

namespace gpuemu::smi {

// Vue « supervision » d'un GPU AMD émulé (identité + mesures dynamiques plausibles)
struct AmdGpu {
  const EmuDevice* emu = nullptr;
  const GpuProfile* prof = nullptr;
  int index = 0;                // index AMD (ordre rocm-smi / amd-smi)
  int node_id = 0;              // nœud KFD
  int gpu_id = 0;               // « GUID » KFD (identifiant 16 bits)
  std::string unique_id;        // « 0x » + 16 chiffres hexadécimaux
  std::string gfx;              // « gfx942 »
  bool cdna = false;            // Instinct (pas de capteur « edge », puissance « socket »)
  std::string sku;              // extrait de la VBIOS (« M3000100 »)

  // Mesures (instantané)
  int util = 0;                 // % d'activité (noyaux récents)
  uint64_t vram_used = 0;       // octets (somme des processus vivants)
  uint64_t vram_total = 0;
  double temp_edge = 0, temp_junction = 0, temp_mem = 0;
  double power = 0, power_cap = 0;
  int sclk = 0, mclk = 0, fclk = 0, socclk = 0;  // MHz
  double fan_pct = 0;
  int fan_rpm = 0;
  int mem_activity = 0;
};

// Tous les GPU AMD émulés (sans filtrage HIP_VISIBLE_DEVICES : comme le vrai rocm-smi,
// qui lit sysfs), avec leurs mesures courantes.
std::vector<AmdGpu> amd_gpus();

// Processus utilisant les GPU AMD émulés : (pid, nom, index AMD, octets)
struct AmdProc {
  int pid = 0;
  std::string name;
  std::vector<int> gpus;
  uint64_t vram = 0;
};
std::vector<AmdProc> amd_processes();

// Outils de mise en forme
size_t utf8_len(const std::string& s);
std::string center(const std::string& s, size_t width, char fill);  // comme str.center de Python
std::string ljust(const std::string& s, size_t width);
std::string json_escape(const std::string& s);

}  // namespace gpuemu::smi
