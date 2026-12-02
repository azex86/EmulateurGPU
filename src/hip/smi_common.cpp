// gpuemu — données communes aux outils de supervision AMD émulés (rocm-smi, amd-smi)
#include "smi_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

#include "gpuemu/common.h"
#include "gpuemu/shared_state.h"

namespace gpuemu::smi {

namespace {

// Petite variation pseudo-aléatoire, stable sur quelques secondes (aspect « vivant »)
double jitter(int dev, int salt, double amplitude) {
  uint64_t t = shm::now_ns() / 3000000000ull;
  uint64_t x = t * 0x9e3779b97f4a7c15ull ^ (uint64_t)(dev * 131 + salt) * 0xbf58476d1ce4e5b9ull;
  x ^= x >> 31;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 29;
  return ((double)(x % 2001) / 1000.0 - 1.0) * amplitude;
}

std::string sku_from_vbios(const std::string& v) {
  // « 113-M3000100-102 » -> « M3000100 »
  size_t a = v.find('-');
  if (a == std::string::npos) return "N/A";
  size_t b = v.find('-', a + 1);
  return v.substr(a + 1, b == std::string::npos ? std::string::npos : b - a - 1);
}

}  // namespace

std::vector<AmdGpu> amd_gpus() {
  std::vector<AmdGpu> out;
  std::map<int, uint64_t> mem;
  for (auto& p : shm::list_processes()) mem[p.device] += p.mem_used;
  for (const EmuDevice* d : emu_devices_of(Vendor::AMD)) {
    AmdGpu g;
    g.emu = d;
    g.prof = d->profile;
    g.index = d->vendor_index;
    g.node_id = d->kfd_node;
    uint32_t h = ((uint32_t)d->uuid[2] << 8 | d->uuid[3]) ^ ((uint32_t)d->uuid[12] << 8 | d->uuid[13]);
    g.gpu_id = 1000 + (int)(h % 64000);
    char hex[19];
    snprintf(hex, sizeof hex, "0x");
    for (int i = 0; i < 8; i++) snprintf(hex + 2 + 2 * i, 3, "%02x", d->uuid[i]);
    g.unique_id = hex;
    g.gfx = g.prof->gfx_target;
    g.cdna = g.gfx.rfind("gfx9", 0) == 0;
    g.sku = sku_from_vbios(g.prof->vbios_version);

    const GpuProfile& p = *g.prof;
    shm::DeviceActivity act = shm::device_activity(d->index);
    g.util = std::clamp(act.utilization_pct, 0, 100);
    g.vram_used = mem.count(d->index) ? mem[d->index] : 0;
    g.vram_total = d->vram_bytes;
    double u = g.util / 100.0;
    int i = d->index;
    // Températures : repos ~33-38 °C, montée avec l'activité
    g.temp_edge = std::round((33.0 + 40.0 * u + jitter(i, 1, 1.0)) * 1.0);
    g.temp_junction = std::round(g.temp_edge + 3.0 + 12.0 * u + jitter(i, 2, 1.0));
    g.temp_mem = std::round(g.temp_edge + 9.0 + 10.0 * u + jitter(i, 3, 1.0));
    // Puissance : repos (Instinct ~18 % du TDP, Radeon ~5 %), charge ~92 % du TDP
    double tdp = p.tdp_watts > 0 ? p.tdp_watts : 300;
    double idle = tdp * (g.cdna ? 0.18 : 0.05);
    g.power = std::round(idle + (tdp * 0.92 - idle) * u + jitter(i, 4, g.cdna ? 3.0 : 1.0));
    g.power_cap = tdp;
    // Horloges
    g.sclk = g.util > 0 ? (int)(p.boost_clock_mhz * (0.85 + 0.15 * u)) : (g.cdna ? 132 : 28);
    g.mclk = g.cdna ? (p.memory_clock_mhz > 0 ? 900 : 0) : (g.util > 0 ? p.memory_clock_mhz : 96);
    if (g.cdna && g.util > 0) g.mclk = p.memory_clock_mhz;
    g.fclk = g.cdna ? 1200 : (g.util > 0 ? 1940 : 400);
    g.socclk = g.cdna ? (g.util > 0 ? 1143 : 28) : (g.util > 0 ? 1200 : 309);
    // Ventilateurs (Instinct : refroidissement passif)
    if (p.num_fans > 0) {
      g.fan_pct = std::round(20.0 + 50.0 * u);
      g.fan_rpm = (int)(700 + 2300 * u);
    }
    g.mem_activity = std::min(100, (int)(g.util * 0.6));
    out.push_back(g);
  }
  return out;
}

std::vector<AmdProc> amd_processes() {
  std::map<int, int> global_to_amd;
  for (const EmuDevice* d : emu_devices_of(Vendor::AMD)) global_to_amd[d->index] = d->vendor_index;
  std::map<int, AmdProc> procs;
  for (auto& p : shm::list_processes()) {
    auto it = global_to_amd.find(p.device);
    if (it == global_to_amd.end()) continue;
    AmdProc& ap = procs[p.pid];
    ap.pid = p.pid;
    // Nom court du processus : /proc/<pid>/comm (le chemin mémorisé peut être tronqué)
    std::string comm;
    if (read_file("/proc/" + std::to_string(p.pid) + "/comm", comm) && !str_trim(comm).empty()) {
      ap.name = str_trim(comm);
    } else {
      std::string n = p.name;
      size_t slash = n.rfind('/');
      ap.name = slash == std::string::npos ? n : n.substr(slash + 1);
    }
    if (std::find(ap.gpus.begin(), ap.gpus.end(), it->second) == ap.gpus.end()) ap.gpus.push_back(it->second);
    ap.vram += p.mem_used;
  }
  std::vector<AmdProc> out;
  for (auto& [pid, p] : procs) out.push_back(p);
  return out;
}

size_t utf8_len(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s)
    if ((c & 0xc0) != 0x80) n++;
  return n;
}

std::string center(const std::string& s, size_t width, char fill) {
  size_t len = utf8_len(s);
  if (len >= width) return s;
  size_t marg = width - len;
  size_t left = marg / 2 + (marg & width & 1);  // algorithme de str.center (CPython)
  return std::string(left, fill) + s + std::string(marg - left, fill);
}

std::string ljust(const std::string& s, size_t width) {
  size_t len = utf8_len(s);
  return len >= width ? s : s + std::string(width - len, ' ');
}

std::string json_escape(const std::string& s) {
  std::string r;
  for (char c : s) {
    if (c == '"' || c == '\\') {
      r += '\\';
      r += c;
    } else if ((unsigned char)c < 0x20) {
      char b[8];
      snprintf(b, sizeof b, "\\u%04x", c);
      r += b;
    } else {
      r += c;
    }
  }
  return r;
}

}  // namespace gpuemu::smi
