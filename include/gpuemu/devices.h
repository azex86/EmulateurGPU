// gpuemu — liste des GPU émulés actifs pour ce processus
//
// La configuration provient (par ordre de priorité) :
//   1. de la variable d'environnement GPUEMU_GPUS, ex. "rtx4090", "a100-80gb:4",
//      "rtx4090,mi300x,arc-a770"  (":N" = N exemplaires)
//      (alias : GPUEMU_GPU=<id> + GPUEMU_COUNT=<n>)
//   2. du fichier ~/.config/gpuemu/config (ligne "gpus=...")
// Si rien n'est configuré, aucun GPU n'est émulé.
//
// Chaque appareil reçoit une identité stable et partagée par TOUTES les couches
// (CUDA, NVML, OpenCL, HIP, sysfs) : index, UUID, numéro de série, adresse PCI.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "gpuemu/profile.h"

namespace gpuemu {

struct EmuDevice {
  int index = 0;                 // index global (ordre de GPUEMU_GPUS)
  int vendor_index = 0;          // index parmi les appareils du même fabricant
  const GpuProfile* profile = nullptr;
  Vendor vendor() const { return profile->vendor; }

  uint8_t uuid[16] = {};
  std::string uuid_str;          // "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" (style NVIDIA)
  std::string uuid_plain;        // "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
  std::string serial;            // numéro de série (13 chiffres)

  int pci_domain = 0;
  int pci_bus = 0;
  int pci_dev = 0;
  int pci_func = 0;
  std::string pci_bus_id;        // "0000:c1:00.0"      (format sysfs / lspci)
  std::string pci_bus_id_nvml;   // "00000000:C1:00.0"  (format NVML / nvidia-smi)
  std::string pci_bus_id_cuda;   // "0000:C1:00.0"      (format cudaDeviceGetPCIBusId)

  int minor = 0;                 // /dev/nvidiaN (NVIDIA) ; index de carte DRM (AMD/Intel)
  int drm_card = 0;              // /dev/dri/cardN
  int drm_render = 128;          // /dev/dri/renderDN
  int kfd_node = 0;              // nœud de topologie KFD (AMD), CPU = 0
  uint64_t vram_bytes = 0;       // copie de profile->vram_bytes
};

struct EmuConfig {
  std::string gpus_spec;         // spécification brute
  std::vector<std::string> errors;
  int worker_threads = 0;        // GPUEMU_THREADS (0 = nombre de cœurs)
  // GPUEMU_HOST_GPUS=hide (défaut) : les nœuds de rendu DRM (/dev/dri/renderD*) et les
  // fiches PCI des vrais GPU sont masqués, les GPU émulés sont numérotés à partir de
  // renderD128 ; les nœuds d'affichage (cardN) restent visibles (KMS, compositeur).
  // GPUEMU_HOST_GPUS=show : les vrais GPU restent visibles à côté des GPU émulés.
  bool hide_host_gpus = true;
  std::string nvidia_driver_version = "580.95.05";
  int cuda_driver_version = 13000;      // cuDriverGetVersion()
  std::string rocm_version = "7.1.0";
  int hip_version_major = 7, hip_version_minor = 1, hip_version_patch = 52801;
  std::string amdgpu_driver_version = "6.16.6";
  std::string intel_driver_version = "25.35.35096.9";
  std::string intel_level_zero_version = "1.6.35096";
};

// Configuration et appareils actifs (calculés une fois, thread-safe).
const EmuConfig& emu_config();
const std::vector<EmuDevice>& emu_devices();
std::vector<const EmuDevice*> emu_devices_of(Vendor v);
bool emu_enabled();

// Parse une spécification "id[:n][,id[:n]...]" ; renvoie false et remplit err si un id est inconnu.
bool parse_gpu_spec(const std::string& spec, std::vector<const GpuProfile*>& out, std::string* err);

}  // namespace gpuemu
