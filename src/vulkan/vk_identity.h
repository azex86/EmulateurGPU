// gpuemu — identité Vulkan d'un GPU émulé
//
// Calcule, à partir du profil gpuemu et des informations RÉELLES du pilote sous-jacent
// (lavapipe), tout ce que la couche Vulkan maquille : nom, identifiants PCI, type,
// version / nom / identifiant du pilote, UUID, bus PCI, nœuds DRM, taille de la VRAM.
//
// Les pilotes imités sont ceux qu'un vrai Linux utiliserait :
//   NVIDIA → pilote propriétaire NVIDIA (driverID NVIDIA_PROPRIETARY, version 10/8/8/6 bits)
//   AMD    → RADV (Mesa), le pilote Vulkan AMD de fait sous Linux (AMDVLK est abandonné)
//   Intel  → ANV (Mesa), seul pilote Vulkan Intel sous Linux
#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

#include "gpuemu/devices.h"

namespace gpuemu::vk {

// Ce que l'on sait du vrai pilote (lavapipe) : sert à dériver des valeurs cohérentes
// (version de Mesa pour RADV/ANV, UUID de cache dérivé du vrai, etc.).
struct RealDriverInfo {
  uint32_t driver_version = 0;                  // version Mesa (VK_MAKE_VERSION)
  std::string driver_info;                      // ex. "Mesa 26.0.8-1ubuntu0.3 (LLVM 21.1.8)"
  uint8_t pipeline_cache_uuid[VK_UUID_SIZE] = {};
};

struct Identity {
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  uint32_t driver_version = 0;
  std::string device_name;
  uint8_t pipeline_cache_uuid[VK_UUID_SIZE] = {};
  uint8_t device_uuid[VK_UUID_SIZE] = {};
  uint8_t driver_uuid[VK_UUID_SIZE] = {};
  VkDriverId driver_id = VK_DRIVER_ID_NVIDIA_PROPRIETARY;
  std::string driver_name;
  std::string driver_info;
  VkConformanceVersion conformance = {1, 4, 0, 0};
  uint64_t vram_bytes = 0;
  // VK_EXT_pci_bus_info
  uint32_t pci_domain = 0, pci_bus = 0, pci_device = 0, pci_function = 0;
  // VK_EXT_physical_device_drm (cohérent avec /dev/dri/cardN et renderDN de la simulation sysfs)
  int64_t drm_primary_minor = 0, drm_render_minor = 128;
};

Identity make_identity(const EmuDevice& d, const EmuConfig& cfg, const RealDriverInfo& real);

// "580.95.05" → (580 << 22) | (95 << 14) | (5 << 6) : encodage du pilote NVIDIA
// (10 bits majeur, 8 bits mineur, 8 bits secondaire, 6 bits tertiaire).
uint32_t encode_nvidia_driver_version(const std::string& v);

// Nom de famille affiché par RADV entre parenthèses ("NAVI31", "GFX1201", "GFX940"...).
std::string radv_family_name(const GpuProfile& p);
// Nom de code affiché par ANV entre parenthèses ("DG2", "BMG"...).
std::string anv_codename(const GpuProfile& p);

}  // namespace gpuemu::vk
