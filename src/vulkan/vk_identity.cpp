// gpuemu — identité Vulkan d'un GPU émulé (voir vk_identity.h)
#include "vk_identity.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gpuemu/common.h"

namespace gpuemu::vk {

namespace {

uint64_t fnv1a(const std::string& s, uint64_t h = 1469598103934665603ull) {
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

// UUID stable dérivé d'une chaîne (même entrée → même UUID, dans tous les processus).
void hash_uuid(const std::string& s, uint8_t out[VK_UUID_SIZE]) {
  uint64_t h1 = mix(fnv1a(s));
  uint64_t h2 = mix(h1 ^ fnv1a(s, 0x84222325cbf29ce4ull));
  memcpy(out, &h1, 8);
  memcpy(out + 8, &h2, 8);
}

std::string hex(const uint8_t* p, size_t n) {
  std::string r;
  char b[3];
  for (size_t i = 0; i < n; i++) {
    snprintf(b, sizeof b, "%02x", p[i]);
    r += b;
  }
  return r;
}

// "Mesa 26.0.8-1ubuntu0.3 (LLVM 21.1.8)" → "Mesa 26.0.8-1ubuntu0.3" (chaîne driverInfo de RADV/ANV)
std::string mesa_driver_info(const RealDriverInfo& real) {
  std::string s = real.driver_info;
  if (s.rfind("Mesa ", 0) == 0) {
    size_t p = s.find(" (");
    if (p != std::string::npos) s.resize(p);
    return s;
  }
  return format("Mesa %u.%u.%u", VK_VERSION_MAJOR(real.driver_version), VK_VERSION_MINOR(real.driver_version),
                VK_VERSION_PATCH(real.driver_version));
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
  for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
  return s;
}

}  // namespace

uint32_t encode_nvidia_driver_version(const std::string& v) {
  unsigned a = 0, b = 0, c = 0, d = 0;
  int n = sscanf(v.c_str(), "%u.%u.%u.%u", &a, &b, &c, &d);
  if (n < 1) return 0;
  return ((a & 0x3ffu) << 22) | ((b & 0xffu) << 14) | ((c & 0xffu) << 6) | (d & 0x3fu);
}

std::string radv_family_name(const GpuProfile& p) {
  // Noms de famille de Mesa (ac_get_family_name) pour les cibles gfx connues.
  static const struct {
    const char* gfx;
    const char* family;
  } table[] = {
      {"gfx900", "VEGA10"},   {"gfx902", "RAVEN"},     {"gfx904", "VEGA12"},     {"gfx906", "VEGA20"},
      {"gfx908", "MI100"},    {"gfx90a", "MI200"},     {"gfx940", "GFX940"},     {"gfx941", "GFX940"},
      {"gfx942", "GFX940"},   {"gfx1010", "NAVI10"},   {"gfx1011", "NAVI12"},    {"gfx1012", "NAVI14"},
      {"gfx1030", "NAVI21"},  {"gfx1031", "NAVI22"},   {"gfx1032", "NAVI23"},    {"gfx1033", "VANGOGH"},
      {"gfx1034", "NAVI24"},  {"gfx1035", "REMBRANDT"}, {"gfx1036", "RAPHAEL_MENDOCINO"},
      {"gfx1100", "NAVI31"},  {"gfx1101", "NAVI32"},   {"gfx1102", "NAVI33"},    {"gfx1103", "PHOENIX"},
      {"gfx1150", "GFX1150"}, {"gfx1151", "GFX1151"},  {"gfx1200", "GFX1200"},   {"gfx1201", "GFX1201"},
  };
  std::string t = str_lower(p.gfx_target);
  for (auto& e : table)
    if (t == e.gfx) return e.family;
  std::string u;
  if (!t.empty()) {  // cible inconnue de la table : "gfx1152" → "GFX1152"
    for (char ch : t) u += (char)toupper((unsigned char)ch);
    return u;
  }
  for (char ch : p.chip)
    if (ch != ' ' && ch != '-') u += (char)toupper((unsigned char)ch);
  return u.empty() ? "UNKNOWN" : u;
}

std::string anv_codename(const GpuProfile& p) {
  // Noms de code de Mesa (include/pci_ids/iris_pci_ids.h)
  if (p.name.find("Flex") != std::string::npos) return "ATS-M";
  std::string c = str_lower(p.chip);
  if (c.rfind("acm", 0) == 0) return "DG2";
  if (c.rfind("bmg", 0) == 0) return "BMG";
  if (c.find("ponte") != std::string::npos || c.rfind("pvc", 0) == 0) return "PVC";
  if (c.rfind("dg1", 0) == 0) return "DG1";
  if (c.rfind("mtl", 0) == 0 || c.find("meteor") != std::string::npos) return "MTL";
  if (c.rfind("lnl", 0) == 0 || c.find("lunar") != std::string::npos) return "LNL";
  std::string u;
  for (char ch : p.chip) u += (char)toupper((unsigned char)ch);
  return u.empty() ? "XE" : u;
}

Identity make_identity(const EmuDevice& d, const EmuConfig& cfg, const RealDriverInfo& real) {
  const GpuProfile& p = *d.profile;
  Identity id;
  id.vendor_id = p.pci_vendor ? p.pci_vendor : vendor_pci_id(p.vendor);
  id.device_id = p.pci_device;
  id.device_type = p.integrated ? VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU : VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
  id.vram_bytes = d.vram_bytes ? d.vram_bytes : p.vram_bytes;
  memcpy(id.device_uuid, d.uuid, VK_UUID_SIZE);  // = UUID CUDA/NVML/HIP/OpenCL du même appareil
  id.pci_domain = (uint32_t)d.pci_domain;
  id.pci_bus = (uint32_t)d.pci_bus;
  id.pci_device = (uint32_t)d.pci_dev;
  id.pci_function = (uint32_t)d.pci_func;
  id.drm_primary_minor = d.drm_card;
  id.drm_render_minor = d.drm_render;

  std::string real_cache = hex(real.pipeline_cache_uuid, VK_UUID_SIZE);
  std::string drv_ver_str;
  switch (p.vendor) {
    case Vendor::NVIDIA: {
      // Pilote propriétaire NVIDIA : nom marketing tel quel, version encodée 10/8/8/6 bits.
      drv_ver_str = cfg.nvidia_driver_version;
      id.device_name = p.name;
      id.driver_version = encode_nvidia_driver_version(drv_ver_str);
      id.driver_id = VK_DRIVER_ID_NVIDIA_PROPRIETARY;
      id.driver_name = "NVIDIA";
      id.driver_info = drv_ver_str;
      id.conformance = {1, 4, 0, 0};
      hash_uuid("NVIDIA|driver|" + drv_ver_str, id.driver_uuid);
      break;
    }
    case Vendor::AMD: {
      // RADV : "AMD Radeon RX 7900 XTX (RADV NAVI31)", version = version de Mesa.
      std::string info = mesa_driver_info(real);
      drv_ver_str = info;
      id.device_name = p.name + " (RADV " + radv_family_name(p) + ")";
      id.driver_version = real.driver_version;
      id.driver_id = VK_DRIVER_ID_MESA_RADV;
      id.driver_name = "radv";
      id.driver_info = info;
      id.conformance = {1, 4, 0, 0};
      static const char kRadvDriverUuid[VK_UUID_SIZE] = {'A', 'M', 'D', '-', 'M', 'E', 'S', 'A', '-', 'D', 'R', 'V'};
      memcpy(id.driver_uuid, kRadvDriverUuid, VK_UUID_SIZE);  // constante réelle de RADV
      break;
    }
    case Vendor::INTEL: {
      // ANV : "Intel(R) Arc(tm) A770 Graphics (DG2)", version = version de Mesa.
      std::string info = mesa_driver_info(real);
      drv_ver_str = info;
      id.device_name = replace_all(p.name, "(TM)", "(tm)") + " (" + anv_codename(p) + ")";
      id.driver_version = real.driver_version;
      id.driver_id = VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA;
      id.driver_name = "Intel open-source Mesa driver";
      id.driver_info = info;
      id.conformance = {1, 4, 0, 0};
      hash_uuid("anv|driver|" + info, id.driver_uuid);
      break;
    }
  }
  // UUID de cache de pipelines : propre au modèle + pilote annoncés, et dérivé du vrai UUID
  // de lavapipe (il change donc quand lavapipe change, comme un vrai pilote mis à jour).
  hash_uuid(std::string(vendor_key(p.vendor)) + "|cache|" + p.id + "|" + drv_ver_str + "|" + real_cache,
            id.pipeline_cache_uuid);
  return id;
}

}  // namespace gpuemu::vk
