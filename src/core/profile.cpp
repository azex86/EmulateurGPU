#include "gpuemu/profile.h"

#include <dirent.h>

#include <algorithm>
#include <cmath>
#include <mutex>

#include "gpuemu/common.h"
#include "gpuemu/json.h"

namespace gpuemu {

extern const char* builtin_profiles_json();  // généré par CMake (gpus.json embarqué)

const char* vendor_key(Vendor v) {
  switch (v) {
    case Vendor::NVIDIA: return "nvidia";
    case Vendor::AMD: return "amd";
    case Vendor::INTEL: return "intel";
  }
  return "?";
}

const char* vendor_full_name(Vendor v) {
  switch (v) {
    case Vendor::NVIDIA: return "NVIDIA Corporation";
    case Vendor::AMD: return "Advanced Micro Devices, Inc. [AMD/ATI]";
    case Vendor::INTEL: return "Intel Corporation";
  }
  return "?";
}

uint16_t vendor_pci_id(Vendor v) {
  switch (v) {
    case Vendor::NVIDIA: return 0x10de;
    case Vendor::AMD: return 0x1002;
    case Vendor::INTEL: return 0x8086;
  }
  return 0;
}

std::string GpuProfile::cc_string() const { return std::to_string(cc_major) + "." + std::to_string(cc_minor); }
std::string GpuProfile::sm_arch() const { return "sm_" + std::to_string(cc_major) + std::to_string(cc_minor); }

// ---------------------------------------------------------------------------
// Valeurs par défaut par architecture
// ---------------------------------------------------------------------------
namespace {
struct NvArch {
  int cc;
  int thr_per_sm, blk_per_sm;
  uint32_t smem_per_sm, smem_optin, reserved;
  int cores;
  uint32_t l1_kib;
  double fp64;
};
// Sources : CUDA C Programming Guide, « Compute Capabilities » (tableau des limites).
const NvArch kNvArch[] = {
    {50, 2048, 32, 65536, 49152, 0, 128, 24, 1.0 / 32},
    {52, 2048, 32, 98304, 49152, 0, 128, 24, 1.0 / 32},
    {53, 2048, 32, 65536, 49152, 0, 128, 24, 1.0 / 32},
    {60, 2048, 32, 65536, 49152, 0, 64, 24, 1.0 / 2},
    {61, 2048, 32, 98304, 49152, 0, 128, 48, 1.0 / 32},
    {62, 2048, 32, 65536, 49152, 0, 128, 48, 1.0 / 32},
    {70, 2048, 32, 98304, 98304, 0, 64, 128, 1.0 / 2},
    {72, 2048, 32, 98304, 98304, 0, 64, 128, 1.0 / 32},
    {75, 1024, 16, 65536, 65536, 0, 64, 96, 1.0 / 32},
    {80, 2048, 32, 167936, 166912, 1024, 64, 192, 1.0 / 2},
    {86, 1536, 16, 102400, 101376, 1024, 128, 128, 1.0 / 64},
    {87, 2048, 16, 167936, 166912, 1024, 128, 192, 1.0 / 64},
    {89, 1536, 24, 102400, 101376, 1024, 128, 128, 1.0 / 64},
    {90, 2048, 32, 233472, 232448, 1024, 128, 256, 1.0 / 2},
    {100, 2048, 32, 233472, 232448, 1024, 128, 256, 1.0 / 2},
    {103, 2048, 32, 233472, 232448, 1024, 128, 256, 1.0 / 2},
    {120, 1536, 32, 102400, 101376, 1024, 128, 128, 1.0 / 64},
};

const NvArch& nv_arch(int cc) {
  const NvArch* best = &kNvArch[0];
  for (auto& a : kNvArch)
    if (a.cc <= cc) best = &a;
  return *best;
}
}  // namespace

void apply_arch_defaults(GpuProfile& p) {
  if (p.pci_vendor == 0) p.pci_vendor = vendor_pci_id(p.vendor);
  if (p.pci_subsys_vendor == 0) p.pci_subsys_vendor = p.pci_vendor;

  switch (p.vendor) {
    case Vendor::NVIDIA: {
      const NvArch& a = nv_arch(p.cc_int());
      p.warp_size = 32;
      if (!p.max_threads_per_cu) p.max_threads_per_cu = a.thr_per_sm;
      if (!p.max_blocks_per_cu) p.max_blocks_per_cu = a.blk_per_sm;
      if (!p.shared_mem_per_cu) p.shared_mem_per_cu = a.smem_per_sm;
      if (!p.shared_mem_per_block_optin) p.shared_mem_per_block_optin = a.smem_optin;
      if (!p.shared_mem_per_block) p.shared_mem_per_block = 49152;
      if (!p.reserved_shared_mem_per_block) p.reserved_shared_mem_per_block = a.reserved;
      if (!p.cores_per_cu) p.cores_per_cu = a.cores;
      if (!p.l1_cache_bytes) p.l1_cache_bytes = (uint64_t)a.l1_kib << 10;
      if (p.fp64_ratio <= 0) p.fp64_ratio = a.fp64;
      if (!p.regs_per_block) p.regs_per_block = 65536;
      if (!p.regs_per_cu) p.regs_per_cu = 65536;
      if (!p.const_mem) p.const_mem = 65536;
      if (p.max_grid_dim[0] == 0) { p.max_grid_dim[0] = 2147483647; p.max_grid_dim[1] = 65535; p.max_grid_dim[2] = 65535; }
      if (p.brand.empty()) p.brand = "GeForce";
      break;
    }
    case Vendor::AMD: {
      bool gcn = p.gfx_target.rfind("gfx9", 0) == 0 || p.gfx_target.rfind("gfx8", 0) == 0;
      if (!p.warp_size) p.warp_size = gcn ? 64 : 32;
      if (!p.max_threads_per_cu) p.max_threads_per_cu = 2048;
      if (!p.max_blocks_per_cu) p.max_blocks_per_cu = 32;
      if (!p.shared_mem_per_cu) p.shared_mem_per_cu = gcn ? 65536 : 131072;
      if (!p.shared_mem_per_block) p.shared_mem_per_block = 65536;
      if (!p.shared_mem_per_block_optin) p.shared_mem_per_block_optin = 65536;
      if (!p.cores_per_cu) p.cores_per_cu = 64;
      if (!p.l1_cache_bytes) p.l1_cache_bytes = gcn ? 16384 : 32768;
      if (p.fp64_ratio <= 0) p.fp64_ratio = gcn ? 0.5 : 1.0 / 32;
      if (!p.regs_per_block) p.regs_per_block = 65536;
      if (!p.regs_per_cu) p.regs_per_cu = gcn ? 131072 : 65536;
      if (!p.const_mem) p.const_mem = 2147483647u;
      if (p.max_grid_dim[0] == 0) { p.max_grid_dim[0] = 2147483647; p.max_grid_dim[1] = 65536; p.max_grid_dim[2] = 65536; }
      if (p.brand.empty()) p.brand = "Radeon";
      break;
    }
    case Vendor::INTEL: {
      bool hpg1 = p.intel_gen == "Xe-HPG";
      if (!p.warp_size) p.warp_size = hpg1 ? 32 : 16;
      if (!p.max_threads_per_cu) p.max_threads_per_cu = 2048;
      if (!p.max_blocks_per_cu) p.max_blocks_per_cu = 64;
      if (!p.shared_mem_per_cu) p.shared_mem_per_cu = 131072;
      if (!p.shared_mem_per_block) p.shared_mem_per_block = 65536;
      if (!p.shared_mem_per_block_optin) p.shared_mem_per_block_optin = 65536;
      if (!p.cores_per_cu) p.cores_per_cu = 128;
      if (!p.l1_cache_bytes) p.l1_cache_bytes = 196608;
      if (p.fp64_ratio <= 0) p.fp64_ratio = (p.intel_gen == "Xe-HPC") ? 1.0 : 0.0;
      if (!p.regs_per_block) p.regs_per_block = 65536;
      if (!p.regs_per_cu) p.regs_per_cu = 65536;
      if (!p.const_mem) p.const_mem = 65536;
      if (p.max_grid_dim[0] == 0) { p.max_grid_dim[0] = 2147483647; p.max_grid_dim[1] = 2147483647; p.max_grid_dim[2] = 2147483647; }
      if (p.brand.empty()) p.brand = "Arc";
      break;
    }
  }
  if (!p.boost_clock_mhz) p.boost_clock_mhz = p.base_clock_mhz ? p.base_clock_mhz : 1500;
  if (!p.base_clock_mhz) p.base_clock_mhz = p.boost_clock_mhz;
  if (p.fp32_tflops <= 0)
    p.fp32_tflops = (double)p.compute_units * p.cores_per_cu * 2.0 * p.boost_clock_mhz / 1e6;
  if (p.memory_bandwidth_gbs <= 0 && p.memory_bus_width && p.memory_clock_mhz)
    p.memory_bandwidth_gbs = p.memory_bus_width / 8.0 * p.memory_clock_mhz * 2 / 1000.0;
  if (p.vbios_version.empty()) p.vbios_version = "00.00.00.00.00";
  if (p.max_threads_per_block == 0) p.max_threads_per_block = 1024;
}

// ---------------------------------------------------------------------------
// Application d'un objet JSON sur un profil (seuls les champs présents changent)
// ---------------------------------------------------------------------------
namespace {
bool apply_json(GpuProfile& p, const json::Value& o, std::string& err) {
  auto S = [&](const char* k, std::string& dst) { if (auto v = o.get(k)) dst = v->as_string(); };
  auto I = [&](const char* k, auto& dst) { if (auto v = o.get(k)) dst = (std::remove_reference_t<decltype(dst)>)v->as_int(); };
  auto D = [&](const char* k, double& dst) { if (auto v = o.get(k)) dst = v->as_number(); };
  auto B = [&](const char* k, bool& dst) { if (auto v = o.get(k)) dst = v->as_bool(); };

  S("id", p.id);
  if (auto v = o.get("aliases"); v && v->is_array()) {
    p.aliases.clear();
    for (auto& a : v->arr) p.aliases.push_back(a.as_string());
  }
  S("name", p.name);
  if (auto v = o.get("vendor")) {
    std::string s = str_lower(v->as_string());
    if (s == "nvidia") p.vendor = Vendor::NVIDIA;
    else if (s == "amd" || s == "ati") p.vendor = Vendor::AMD;
    else if (s == "intel") p.vendor = Vendor::INTEL;
    else { err = "fabricant inconnu : " + s; return false; }
  }
  S("brand", p.brand);
  S("architecture", p.architecture);
  S("chip", p.chip);
  I("release_year", p.release_year);
  if (auto v = o.get("compute_capability")) {
    std::string cc = v->as_string();
    size_t dot = cc.find('.');
    if (dot == std::string::npos) { err = "compute_capability invalide : " + cc; return false; }
    p.cc_major = atoi(cc.substr(0, dot).c_str());
    p.cc_minor = atoi(cc.substr(dot + 1).c_str());
  }
  S("gfx_target", p.gfx_target);
  S("intel_gen", p.intel_gen);
  S("intel_ip_version", p.intel_ip_version);
  I("pci_vendor", p.pci_vendor);
  I("pci_device", p.pci_device);
  I("pci_subsys_vendor", p.pci_subsys_vendor);
  I("pci_subsys_device", p.pci_subsys_device);
  I("pci_revision", p.pci_revision);
  I("pci_class", p.pci_class);
  I("pcie_gen", p.pcie_gen);
  I("pcie_width", p.pcie_width);
  if (auto v = o.get("vram_mib")) p.vram_bytes = (uint64_t)v->as_int() << 20;
  if (auto v = o.get("vram_gib")) p.vram_bytes = (uint64_t)(v->as_number() * 1073741824.0);
  if (auto v = o.get("vram_bytes")) p.vram_bytes = (uint64_t)v->as_int();
  S("memory_type", p.memory_type);
  I("memory_bus_width", p.memory_bus_width);
  I("memory_clock_mhz", p.memory_clock_mhz);
  D("memory_bandwidth_gbs", p.memory_bandwidth_gbs);
  if (auto v = o.get("l2_cache_kib")) p.l2_cache_bytes = (uint64_t)v->as_int() << 10;
  if (auto v = o.get("l1_cache_kib")) p.l1_cache_bytes = (uint64_t)v->as_int() << 10;
  if (auto v = o.get("bar1_mib")) p.bar1_bytes = (uint64_t)v->as_int() << 20;
  I("compute_units", p.compute_units);
  I("cores_per_cu", p.cores_per_cu);
  I("warp_size", p.warp_size);
  I("max_threads_per_block", p.max_threads_per_block);
  I("max_threads_per_cu", p.max_threads_per_cu);
  I("max_blocks_per_cu", p.max_blocks_per_cu);
  I("regs_per_block", p.regs_per_block);
  I("regs_per_cu", p.regs_per_cu);
  I("shared_mem_per_block", p.shared_mem_per_block);
  I("shared_mem_per_block_optin", p.shared_mem_per_block_optin);
  I("shared_mem_per_cu", p.shared_mem_per_cu);
  I("const_mem", p.const_mem);
  I("async_engines", p.async_engines);
  I("base_clock_mhz", p.base_clock_mhz);
  I("boost_clock_mhz", p.boost_clock_mhz);
  D("fp32_tflops", p.fp32_tflops);
  D("fp64_ratio", p.fp64_ratio);
  I("tdp_w", p.tdp_watts);
  B("ecc", p.ecc);
  B("integrated", p.integrated);
  S("form_factor", p.form_factor);
  S("vbios_version", p.vbios_version);
  I("num_fans", p.num_fans);
  return true;
}
}  // namespace

bool ProfileDB::load_json_text(const std::string& text, const std::string& origin) {
  json::Value root;
  std::string err;
  if (!json::parse(text, root, &err)) {
    errors_.push_back(origin + " : JSON invalide : " + err);
    return false;
  }
  const json::Value* list = root.is_array() ? &root : root.get("gpus");
  if (!list || !list->is_array()) {
    errors_.push_back(origin + " : tableau \"gpus\" attendu");
    return false;
  }
  bool ok = true;
  for (auto& item : list->arr) {
    if (!item.is_object()) continue;
    GpuProfile p;
    if (auto b = item.get("base")) {
      const GpuProfile* base = find(b->as_string());
      if (!base) {
        errors_.push_back(origin + " : profil de base inconnu « " + b->as_string() + " »");
        ok = false;
        continue;
      }
      p = *base;
      p.aliases.clear();
    }
    std::string e;
    if (!apply_json(p, item, e)) {
      errors_.push_back(origin + " : " + e);
      ok = false;
      continue;
    }
    if (p.id.empty()) {
      errors_.push_back(origin + " : profil sans \"id\"");
      ok = false;
      continue;
    }
    if (p.name.empty()) p.name = p.id;
    finalize(p);
    // Un profil utilisateur portant le même id remplace le profil existant.
    auto it = std::find_if(profiles_.begin(), profiles_.end(), [&](const GpuProfile& q) { return q.id == p.id; });
    if (it != profiles_.end()) *it = std::move(p);
    else profiles_.push_back(std::move(p));
  }
  return ok;
}

void ProfileDB::finalize(GpuProfile& p) { apply_arch_defaults(p); }

const GpuProfile* ProfileDB::find(const std::string& key) const {
  if (key.empty()) return nullptr;
  for (auto& p : profiles_)
    if (p.id == key) return &p;
  std::string k = normalize_id(key);
  for (auto& p : profiles_) {
    if (normalize_id(p.id) == k || normalize_id(p.name) == k) return &p;
    for (auto& a : p.aliases)
      if (normalize_id(a) == k) return &p;
  }
  return nullptr;
}

const ProfileDB& ProfileDB::instance() {
  static ProfileDB* db = [] {
    auto* d = new ProfileDB();
    d->load_json_text(builtin_profiles_json(), "<intégré>");
    std::vector<std::string> files;
    std::string cfg = config_dir();
    files.push_back(cfg + "/gpus.json");
    if (DIR* dir = opendir((cfg + "/gpus.d").c_str())) {
      std::vector<std::string> names;
      while (dirent* e = readdir(dir)) {
        std::string n = e->d_name;
        if (n.size() > 5 && n.substr(n.size() - 5) == ".json") names.push_back(cfg + "/gpus.d/" + n);
      }
      closedir(dir);
      std::sort(names.begin(), names.end());
      files.insert(files.end(), names.begin(), names.end());
    }
    std::string envf = env_str("GPUEMU_PROFILES");
    if (!envf.empty()) files.push_back(envf);
    for (auto& f : files) {
      std::string txt;
      if (read_file(f, txt)) d->load_json_text(txt, f);
      else if (f == envf) d->errors_.push_back(f + " : fichier illisible");
    }
    return d;
  }();
  return *db;
}

}  // namespace gpuemu
