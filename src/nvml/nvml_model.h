// gpuemu — modèle interne des GPU NVIDIA émulés, côté NVML.
//
// Chaque appareil NVIDIA de la configuration active (gpuemu::emu_devices_of)
// est représenté par une structure nvmlDevice_st dont l'adresse sert de
// poignée nvmlDevice_t. Les propriétés statiques (marque, architecture,
// limites de puissance, seuils thermiques...) sont dérivées une fois du profil ;
// les grandeurs dynamiques (température, puissance, horloges, ventilateur,
// mémoire utilisée, processus) sont recalculées à chaque appel à partir du
// segment partagé (gpuemu::shm) : elles varient avec l'activité réelle des
// programmes émulés, avec un léger « bruit » déterministe dans le temps pour
// que plusieurs processus lisant au même instant obtiennent les mêmes valeurs.
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "gpuemu/devices.h"
#include "gpuemu/shared_state.h"
#include "nvml_types.h"

struct nvmlDevice_st {
  uint32_t magic = 0;
  unsigned nvml_index = 0;                 // index NVML (parmi les GPU NVIDIA)
  const gpuemu::EmuDevice* emu = nullptr;  // identité partagée par toutes les couches
  const gpuemu::GpuProfile* prof = nullptr;

  // --- Propriétés statiques dérivées du profil -----------------------------
  nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
  nvmlDeviceArchitecture_t arch = NVML_DEVICE_ARCH_UNKNOWN;
  bool geforce = false;      // gamme grand public (GeForce / Titan)
  bool datacenter = false;   // Tesla / Data Center
  bool hbm = false;          // mémoire HBM (pas de P8 au repos, horloge mémoire fixe)
  bool ecc = false;
  bool mig_capable = false;  // A100 / H100 / H200 / B200 (MIG désactivé)
  bool has_fans = false;
  bool margin_temp = false;  // « T.Limit » (Ada et plus récent, hors centres de données)
  bool gsp = false;          // micrologiciel GSP (Turing et plus récent)
  unsigned num_fans = 0;

  unsigned max_gr = 0, base_gr = 0, max_mem = 0, max_video = 0;
  unsigned idle_gr = 210, idle_mem = 405, idle_video = 555;
  unsigned default_app_gr = 0, default_app_mem = 0;  // 0 = non pris en charge

  unsigned tdp_mw = 0, pl_min_mw = 0, pl_max_mw = 0;
  unsigned t_shutdown = 92, t_slowdown = 89, t_gpu_max = 87, t_mem_max = 0;  // 0 = N/A
  unsigned t_acoustic_min = 0, t_acoustic_cur = 0, t_acoustic_max = 0;      // 0 = N/A

  uint64_t reserved_bytes = 0;  // mémoire réservée par le pilote (nvmlMemory_v2_t::reserved)
  unsigned board_id = 0;
  unsigned irq = 0;
  uint64_t seed = 0;            // graine du bruit déterministe
  std::string inforom_image;    // "G002.0000.00.03"
  std::string serial;           // vide = non pris en charge (GeForce)

  // --- Réglages modifiables (dans ce processus uniquement, root requis) ----
  mutable std::atomic<int> persistence{0};
  mutable std::atomic<int> compute_mode{NVML_COMPUTEMODE_DEFAULT};
  mutable std::atomic<unsigned> power_limit_mw{0};
  mutable std::atomic<unsigned> app_gr{0}, app_mem{0};
  mutable std::atomic<unsigned> locked_gr_max{0};

  nvmlDevice_st() = default;
  nvmlDevice_st(const nvmlDevice_st&) = delete;
  nvmlDevice_st& operator=(const nvmlDevice_st&) = delete;
};

namespace gpuemu::nvml {

constexpr uint32_t kDeviceMagic = 0x4e564d4c;  // "NVML"

// Processus utilisant un appareil (fusionnés par PID).
struct Proc {
  unsigned pid = 0;
  uint64_t mem = 0;
  std::string shm_name;
};

// Instantané des grandeurs dynamiques d'un appareil.
struct Dyn {
  int util = 0;           // % (fenêtre ~1 s)
  int mem_util = 0;       // % (contrôleur mémoire)
  std::vector<Proc> procs;
  uint64_t proc_mem = 0;  // somme des processus vivants
  uint64_t kernels = 0;

  uint64_t total = 0, reserved = 0;
  uint64_t used = 0, free = 0;        // sémantique v2 (hors réservé)
  uint64_t used_v1 = 0, free_v1 = 0;  // sémantique v1 (réservé inclus dans used)

  nvmlPstates_t pstate = NVML_PSTATE_8;
  unsigned gr = 0, mem = 0, video = 0;
  unsigned temp = 0, mem_temp = 0;
  unsigned power_mw = 0, power_avg_mw = 0;
  unsigned fan = 0;  // %
  unsigned long long reasons = 0;
  unsigned pcie_gen = 0;
  unsigned pcie_tx_kbs = 0, pcie_rx_kbs = 0;
};

// Table des appareils (construite une fois ; les adresses restent stables).
std::vector<nvmlDevice_st*>& device_table();
bool valid_handle(nvmlDevice_t h);

Dyn sample(const nvmlDevice_st& d);
std::vector<Proc> processes_of(const nvmlDevice_st& d);

// Puissance au repos (mW) — utilisée pour le compteur d'énergie.
unsigned idle_power_mw(const nvmlDevice_st& d);
unsigned power_limit(const nvmlDevice_st& d);  // limite courante (mW)

// Nom d'un processus (argv[0] comme le vrai pilote) ; vide si introuvable.
std::string process_name(unsigned pid);

uint64_t now_us_epoch();  // horodatage NVML (µs depuis l'époque Unix)

// Vrai entre un nvmlInit réussi et le nvmlShutdown correspondant (nvml_api.cpp).
bool initialized();

}  // namespace gpuemu::nvml
