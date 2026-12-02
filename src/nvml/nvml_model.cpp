// gpuemu — modèle interne NVML : propriétés statiques et grandeurs dynamiques.
#include "nvml_model.h"

#include <fcntl.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>

#include "gpuemu/common.h"

namespace gpuemu::nvml {

namespace {

uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

uint64_t hash_str(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

// Bruit lissé dans [-1, 1], identique pour tous les processus à un instant donné
// (horloge CLOCK_MONOTONIC commune au système).
double noise(uint64_t seed, int channel, double period_s) {
  double t = (double)shm::now_ns() / 1e9 / period_s;
  double k = std::floor(t);
  double f = t - k;
  f = f * f * (3.0 - 2.0 * f);
  auto h = [&](int64_t kk) {
    uint64_t v = mix64(seed ^ ((uint64_t)channel * 0x100000001b3ull) ^ (uint64_t)kk * 0x9e3779b97f4a7c15ull);
    return (double)(v & 0xffffff) / (double)0xffffff * 2.0 - 1.0;
  };
  return h((int64_t)k) * (1.0 - f) + h((int64_t)k + 1) * f;
}

unsigned round_step(double v, unsigned step) {
  if (v < 0) v = 0;
  return (unsigned)std::lround(v / step) * step;
}

bool contains(const std::string& hay, const char* needle) { return str_lower(hay).find(needle) != std::string::npos; }

nvmlBrandType_t brand_of(const GpuProfile& p) {
  std::string b = str_lower(p.brand);
  if (b == "geforce") return NVML_BRAND_GEFORCE;
  if (b == "titan") return NVML_BRAND_TITAN;
  if (b == "tesla") return NVML_BRAND_TESLA;
  if (b == "quadro") return NVML_BRAND_QUADRO;
  if (b == "quadro rtx") return NVML_BRAND_QUADRO_RTX;
  if (b == "nvidia rtx" || b == "rtx") return NVML_BRAND_NVIDIA_RTX;
  if (b == "nvs") return NVML_BRAND_NVS;
  if (b == "data center" || b == "datacenter" || b == "nvidia") return NVML_BRAND_NVIDIA;
  if (b.empty()) return NVML_BRAND_UNKNOWN;
  return NVML_BRAND_NVIDIA;
}

nvmlDeviceArchitecture_t arch_of(const GpuProfile& p) {
  const std::string& a = p.architecture;
  if (contains(a, "kepler")) return NVML_DEVICE_ARCH_KEPLER;
  if (contains(a, "maxwell")) return NVML_DEVICE_ARCH_MAXWELL;
  if (contains(a, "pascal")) return NVML_DEVICE_ARCH_PASCAL;
  if (contains(a, "volta")) return NVML_DEVICE_ARCH_VOLTA;
  if (contains(a, "turing")) return NVML_DEVICE_ARCH_TURING;
  if (contains(a, "ampere")) return NVML_DEVICE_ARCH_AMPERE;
  if (contains(a, "ada")) return NVML_DEVICE_ARCH_ADA;
  if (contains(a, "hopper")) return NVML_DEVICE_ARCH_HOPPER;
  if (contains(a, "blackwell")) return NVML_DEVICE_ARCH_BLACKWELL;
  if (contains(a, "rubin")) return NVML_DEVICE_ARCH_RUBIN;
  // À défaut : déduite de la compute capability
  int cc = p.cc_int();
  if (cc >= 100) return NVML_DEVICE_ARCH_BLACKWELL;
  if (cc >= 90) return NVML_DEVICE_ARCH_HOPPER;
  if (cc == 89) return NVML_DEVICE_ARCH_ADA;
  if (cc >= 80) return NVML_DEVICE_ARCH_AMPERE;
  if (cc == 75) return NVML_DEVICE_ARCH_TURING;
  if (cc >= 70) return NVML_DEVICE_ARCH_VOLTA;
  if (cc >= 60) return NVML_DEVICE_ARCH_PASCAL;
  if (cc >= 50) return NVML_DEVICE_ARCH_MAXWELL;
  if (cc >= 30) return NVML_DEVICE_ARCH_KEPLER;
  return NVML_DEVICE_ARCH_UNKNOWN;
}

void init_static(nvmlDevice_st& d, const EmuDevice* e, unsigned idx) {
  const GpuProfile& p = *e->profile;
  d.magic = kDeviceMagic;
  d.nvml_index = idx;
  d.emu = e;
  d.prof = &p;
  d.seed = mix64(hash_str(e->uuid_str));

  d.brand = brand_of(p);
  d.arch = arch_of(p);
  d.geforce = d.brand == NVML_BRAND_GEFORCE || d.brand == NVML_BRAND_TITAN;
  d.datacenter = d.brand == NVML_BRAND_TESLA || d.brand == NVML_BRAND_NVIDIA;
  d.hbm = str_lower(p.memory_type).rfind("hbm", 0) == 0;
  d.ecc = p.ecc;
  int cc = p.cc_int();
  d.mig_capable = cc == 80 || cc == 90 || cc == 100;
  d.num_fans = p.num_fans > 0 ? (unsigned)p.num_fans : 0;
  d.has_fans = d.num_fans > 0;
  d.margin_temp = !d.datacenter && cc >= 89;
  d.gsp = cc >= 75;

  // Horloges (MHz) : la limite haute est l'horloge « boost » du profil, la même
  // que celle rapportée par la couche CUDA (clockRate).
  d.max_gr = p.boost_clock_mhz > 0 ? (unsigned)p.boost_clock_mhz : 1500;
  d.base_gr = p.base_clock_mhz > 0 ? (unsigned)p.base_clock_mhz : d.max_gr * 3 / 4;
  d.max_mem = p.memory_clock_mhz > 0 ? (unsigned)p.memory_clock_mhz : 5001;
  d.max_video = round_step(d.max_gr * 0.86, 15);
  d.idle_gr = d.arch <= NVML_DEVICE_ARCH_PASCAL ? 139 : 210;
  d.idle_mem = d.hbm ? d.max_mem : 405;
  d.idle_video = d.hbm ? 795 : 555;
  if (d.datacenter) {
    d.default_app_gr = d.hbm ? d.max_gr : d.base_gr;
    d.default_app_mem = d.max_mem;
  }

  // Puissance (mW)
  unsigned tdp = p.tdp_watts > 0 ? (unsigned)p.tdp_watts : 250;
  d.tdp_mw = tdp * 1000;
  if (d.geforce) {
    d.pl_min_mw = (unsigned)std::lround(tdp / 3.0) * 1000;
    d.pl_max_mw = (unsigned)std::lround(tdp * 4.0 / 3.0) * 1000;
  } else if (d.datacenter) {
    d.pl_min_mw = (unsigned)std::lround(tdp <= 150 ? tdp * 0.6 : tdp / 4.0) * 1000;
    d.pl_max_mw = d.tdp_mw;
  } else {
    d.pl_min_mw = (unsigned)std::lround(tdp / 3.0) * 1000;
    d.pl_max_mw = d.tdp_mw;
  }

  // Seuils thermiques (°C)
  if (d.datacenter) {
    if (d.hbm) {
      d.t_shutdown = 92, d.t_slowdown = 89, d.t_gpu_max = 85, d.t_mem_max = 95;
    } else {
      d.t_shutdown = 96, d.t_slowdown = 93, d.t_gpu_max = 87;
    }
  } else {
    d.t_shutdown = 92, d.t_slowdown = 89, d.t_gpu_max = 87;
    if (d.has_fans) d.t_acoustic_min = 65, d.t_acoustic_cur = 84, d.t_acoustic_max = 91;
  }

  // Mémoire réservée par le pilote : ~256 Mio + 4 Mio par Gio de VRAM
  uint64_t gib = p.vram_bytes >> 30;
  d.reserved_bytes = p.vram_bytes ? ((256ull + 4ull * gib) << 20) : 0;
  if (d.reserved_bytes > p.vram_bytes / 4) d.reserved_bytes = p.vram_bytes / 4;

  d.board_id = ((unsigned)e->pci_domain << 16) | ((unsigned)e->pci_bus << 8) | ((unsigned)e->pci_dev << 3);
  d.irq = 150 + (unsigned)e->index * 3;
  if (d.geforce) {
    d.inforom_image = "G002.0000.00.03";
  } else {
    uint64_t h = mix64(p.pci_device);
    d.inforom_image = format("G%03u.%04u.00.%02u", 500 + (unsigned)(h % 100), (unsigned)((h >> 8) % 300) + 200,
                             (unsigned)((h >> 20) % 4) + 1);
  }
  // Numéro de série : non exposé par les cartes grand public (comme le vrai pilote)
  if (!d.geforce) d.serial = e->serial;

  d.persistence.store(d.datacenter ? 1 : 0);
  d.power_limit_mw.store(d.tdp_mw);
}

std::vector<nvmlDevice_st*>* build_table() {
  auto* v = new std::vector<nvmlDevice_st*>();
  unsigned i = 0;
  for (const EmuDevice* e : emu_devices_of(Vendor::NVIDIA)) {
    auto* d = new nvmlDevice_st();
    init_static(*d, e, i++);
    v->push_back(d);
  }
  return v;
}

}  // namespace

std::vector<nvmlDevice_st*>& device_table() {
  static std::vector<nvmlDevice_st*>* t = build_table();
  return *t;
}

bool valid_handle(nvmlDevice_t h) {
  if (!h) return false;
  for (auto* d : device_table())
    if (d == h) return d->magic == kDeviceMagic;
  return false;
}

uint64_t now_us_epoch() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000;
}

std::string process_name(unsigned pid) {
  // Le vrai pilote rapporte argv[0] (/proc/<pid>/cmdline).
  std::string path = "/proc/" + std::to_string(pid) + "/cmdline";
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    char buf[4096];
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    if (n > 0) {
      buf[n] = 0;
      if (buf[0]) return std::string(buf);
    }
  }
  std::string comm;
  if (read_file("/proc/" + std::to_string(pid) + "/comm", comm)) {
    comm = str_trim(comm);
    if (!comm.empty()) return comm;
  }
  return "";
}

std::vector<Proc> processes_of(const nvmlDevice_st& d) {
  std::map<unsigned, Proc> by_pid;
  for (const auto& pi : shm::list_processes()) {
    if (pi.device != d.emu->index || pi.pid <= 0) continue;
    Proc& p = by_pid[(unsigned)pi.pid];
    p.pid = (unsigned)pi.pid;
    p.mem += pi.mem_used;
    if (p.shm_name.empty()) p.shm_name = pi.name;
  }
  std::vector<Proc> r;
  r.reserve(by_pid.size());
  for (auto& [pid, p] : by_pid) r.push_back(std::move(p));
  return r;
}

unsigned idle_power_mw(const nvmlDevice_st& d) {
  double tdp = d.tdp_mw / 1000.0;
  double w = d.hbm ? 20.0 + tdp * 0.08 : 8.0 + tdp * 0.03;
  return (unsigned)(w * 1000.0);
}

unsigned power_limit(const nvmlDevice_st& d) {
  unsigned l = d.power_limit_mw.load();
  return l ? l : d.tdp_mw;
}

Dyn sample(const nvmlDevice_st& d) {
  Dyn s;
  const GpuProfile& p = *d.prof;
  shm::DeviceActivity act = shm::device_activity(d.emu->index);
  s.util = std::clamp(act.utilization_pct, 0, 100);
  s.kernels = act.kernels_launched;
  s.procs = processes_of(d);
  for (auto& pr : s.procs) s.proc_mem += pr.mem;
  const bool ctx = !s.procs.empty();
  const bool busy = s.util > 0;

  // --- Mémoire --------------------------------------------------------------
  s.total = p.vram_bytes;
  s.reserved = d.reserved_bytes;
  uint64_t avail = s.total > s.reserved ? s.total - s.reserved : 0;
  s.used = std::min<uint64_t>(s.proc_mem + (1ull << 20), avail);  // + 1 Mio pour le pilote
  s.free = avail - s.used;
  s.used_v1 = s.used + s.reserved;
  s.free_v1 = s.total > s.used_v1 ? s.total - s.used_v1 : 0;

  // --- Utilisation mémoire (contrôleur) ---------------------------------------
  if (busy) s.mem_util = std::clamp((int)std::lround(s.util * 0.42 + 3.0 * noise(d.seed, 1, 2.0)), 1, 100);

  // --- État de performance -------------------------------------------------
  if (d.hbm) s.pstate = NVML_PSTATE_0;
  else if (busy || ctx) s.pstate = d.geforce ? NVML_PSTATE_2 : NVML_PSTATE_0;
  else s.pstate = NVML_PSTATE_8;

  // --- Température (°C) ----------------------------------------------------
  double t = (d.has_fans ? 33.0 : 31.0) + (double)(d.seed % 4);
  if (ctx) t += 2.0;
  t += s.util * (d.has_fans ? 0.36 : 0.30);
  t += 0.8 * noise(d.seed, 2, 6.0);
  s.temp = (unsigned)std::lround(std::max(20.0, t));
  if (d.hbm) s.mem_temp = s.temp + 4 + (unsigned)(s.util / 20);

  // --- Puissance (mW) -------------------------------------------------------
  double tdp = d.tdp_mw / 1000.0;
  double idle = idle_power_mw(d) / 1000.0;
  double w = idle;
  if (ctx || busy) w = idle + tdp * 0.06;
  if (busy) w += (tdp * 0.93 - w) * (s.util / 100.0);
  double lim = power_limit(d) / 1000.0;
  w *= 1.0 + 0.015 * noise(d.seed, 3, 1.0);
  if (w > lim) w = lim * (0.985 + 0.01 * (noise(d.seed, 4, 1.0) + 1.0) / 2.0);
  s.power_mw = (unsigned)(w * 1000.0);
  double wavg = w * (1.0 + 0.006 * noise(d.seed, 5, 3.0));
  if (wavg > lim) wavg = lim;
  s.power_avg_mw = (unsigned)(wavg * 1000.0);

  // --- Horloges (MHz, pas de 15 MHz) ---------------------------------------
  unsigned mem_active = d.max_mem;
  if (d.geforce && d.max_mem > 5000) mem_active = d.max_mem - 250;  // plafond mémoire en P2
  if (busy) {
    double f = std::min(1.0, 0.6 + s.util / 250.0);
    double gr = d.base_gr + (double)(d.max_gr - d.base_gr) * f;
    if (d.max_gr < d.base_gr) gr = d.max_gr;
    if (s.temp > d.t_gpu_max - 10) gr -= 15;  // léger repli thermique
    gr += 15.0 * std::round(noise(d.seed, 6, 1.0));
    s.gr = std::min(d.max_gr, round_step(gr, 15));
    s.mem = mem_active;
    s.video = std::min(d.max_video, round_step(s.gr * 0.86, 15));
  } else if (ctx) {
    s.gr = round_step(d.base_gr * 0.55, 15);
    s.mem = mem_active;
    s.video = std::max(d.idle_video, round_step(s.gr * 0.9, 15));
  } else {
    s.gr = d.idle_gr;
    s.mem = d.idle_mem;
    s.video = d.idle_video;
  }
  if (unsigned lk = d.locked_gr_max.load(); lk && s.gr > lk) s.gr = lk;

  // --- Ventilateur (%) -----------------------------------------------------
  if (d.has_fans) s.fan = (unsigned)std::clamp((int)std::lround(30.0 + (s.temp - 45.0) * 1.6), 30, 100);

  // --- Raisons de limitation des horloges -----------------------------------
  if (!busy) s.reasons = nvmlClocksEventReasonGpuIdle;
  else if (s.power_mw >= power_limit(d) * 98 / 100) s.reasons = nvmlClocksEventReasonSwPowerCap;
  else s.reasons = nvmlClocksEventReasonNone;

  // --- PCIe -----------------------------------------------------------------
  unsigned gen = p.pcie_gen > 0 ? (unsigned)p.pcie_gen : 4;
  s.pcie_gen = (s.pstate == NVML_PSTATE_8) ? 1 : gen;
  if (busy) {
    s.pcie_tx_kbs = (unsigned)std::max(0.0, s.util * 1400.0 * (1.0 + 0.3 * noise(d.seed, 7, 1.0)));
    s.pcie_rx_kbs = (unsigned)std::max(0.0, s.util * 2100.0 * (1.0 + 0.3 * noise(d.seed, 8, 1.0)));
  }
  return s;
}

}  // namespace gpuemu::nvml
