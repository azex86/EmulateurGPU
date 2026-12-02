// gpuemu — faux arbre sysfs : génération du contenu
//
// Reproduit le plus fidèlement possible ce qu'exposent les vrais pilotes :
//   - PCI    : /sys/bus/pci/devices/<bdf> -> /sys/devices/pci0000:00/<bdf>/...
//              (vendor, device, class, config binaire avec capabilities, resource...)
//   - NVIDIA : /proc/driver/nvidia/{version,params,gpus/<bdf>/information},
//              /dev/nvidia{0..N,ctl,-uvm,-uvm-tools,-modeset}, /sys/module/nvidia*
//   - AMD    : attributs amdgpu (mem_info_*, pp_dpm_*, gpu_busy_percent...), hwmon,
//              topologie KFD (/sys/class/kfd/kfd/topology, remplace la vraie), /dev/kfd
//   - Intel  : pilote i915 (Xe-HPG) ou xe (Xe2, Xe-HPC), fréquences, hwmon
//   - DRM    : /sys/class/drm/{cardN,renderDN}, /sys/dev/char/226:N, /dev/dri/...
//
// Le contenu doit être DÉTERMINISTE (pas d'heure, de pid...) : son hachage
// nomme le dossier de l'arbre sur disque.
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <set>

#include "fakefs.h"
#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "rawio.h"

namespace gpuemu::fakefs {

namespace {

// À incrémenter à chaque changement de la façon dont l'arbre est écrit sur disque
// (le hachage du contenu seul ne le détecterait pas).
constexpr const char* kFormatTag = "gpuemu-fakefs-v2";
constexpr const char* kPciRoot = "/sys/devices/pci0000:00";

// ---------------------------------------------------------------------------
// Constructeur d'arbre : crée automatiquement les dossiers parents.
// ---------------------------------------------------------------------------
class Builder {
 public:
  Node& dir(const std::string& p, bool replace = false) {
    Node& n = add(p, NodeType::Dir);
    n.mode = 0755;
    n.replace = n.replace || replace;
    return n;
  }
  Node& file(const std::string& p, std::string content, uint16_t mode = 0444) {
    Node& n = add(p, NodeType::File);
    n.data = std::move(content);
    n.mode = mode;
    return n;
  }
  Node& link(const std::string& p, std::string target) {
    Node& n = add(p, NodeType::Symlink);
    n.data = std::move(target);
    n.mode = 0777;
    return n;
  }
  Node& chardev(const std::string& p, uint32_t maj, uint32_t min, uint16_t mode = 0666) {
    Node& n = add(p, NodeType::CharDev);
    n.dev_major = maj;
    n.dev_minor = min;
    n.mode = mode;
    return n;
  }
  Node& dynamic(const std::string& p, std::string fallback, Dynamic d, int dev, uint16_t mode = 0444) {
    Node& n = file(p, std::move(fallback), mode);
    n.dyn = d;
    n.dyn_device = (int16_t)dev;
    return n;
  }
  // Entrée réelle masquée (rien sur disque) ; sans effet si le chemin est déjà émulé.
  void hidden(const std::string& p) {
    if (!has(p)) add(p, NodeType::Hidden);
  }
  bool has(const std::string& p) const { return m_.count(p) != 0; }

  void finish(Tree& t) {
    t.nodes.clear();
    t.nodes.reserve(m_.size());
    for (auto& kv : m_) t.nodes.push_back(std::move(kv.second));
    // Empreinte FNV-1a 64 bits de tout le contenu.
    uint64_t h = 1469598103934665603ull;
    auto mixb = [&](const void* p, size_t n) {
      auto* b = (const unsigned char*)p;
      for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ull;
      }
    };
    auto mixs = [&](const std::string& s) {
      mixb(s.data(), s.size());
      mixb("\0", 1);
    };
    mixs(kFormatTag);
    for (auto& n : t.nodes) {
      mixs(n.path);
      uint32_t meta[6] = {(uint32_t)n.type, n.mode, n.dev_major, n.dev_minor,
                          (uint32_t)n.replace | ((uint32_t)n.dyn << 8), (uint32_t)(int32_t)n.dyn_device};
      mixb(meta, sizeof meta);
      mixs(n.data);
    }
    t.hash = format("%016llx", (unsigned long long)h);
  }

 private:
  std::map<std::string, Node> m_;  // trié : un parent précède ses enfants

  Node& add(const std::string& p, NodeType type) {
    // Dossiers parents implicites
    for (size_t i = 1; i < p.size(); i++) {
      if (p[i] != '/') continue;
      std::string d = p.substr(0, i);
      auto it = m_.find(d);
      if (it == m_.end()) {
        Node n;
        n.path = d;
        n.type = NodeType::Dir;
        n.mode = 0755;
        m_.emplace(d, std::move(n));
      }
    }
    auto it = m_.find(p);
    if (it != m_.end()) {
      // Un dossier implicite peut être redéclaré explicitement ; tout autre doublon écrase.
      if (!(it->second.type == NodeType::Dir && type == NodeType::Dir)) {
        it->second = Node();
        it->second.path = p;
        it->second.type = type;
      }
      return it->second;
    }
    Node n;
    n.path = p;
    n.type = type;
    return m_.emplace(p, std::move(n)).first->second;
  }
};

// ---------------------------------------------------------------------------
// Informations sur la vraie machine (lues par appels système bruts)
// ---------------------------------------------------------------------------
struct Host {
  std::set<int> hwmon_used;
  int iommu_next = -1;  // -1 : pas d'IOMMU exposé
  std::string numa_node = "-1";
  std::string local_cpulist = "0\n";
  std::string local_cpus = "1\n";
  uint64_t mem_total = 0;
  long nproc = 1;
  std::string gcc_version = "gcc version 15.2.0 (GCC) ";
  std::set<std::string> real_modules;     // modules présents dans /sys/module
  std::set<std::string> real_pci_drivers; // dossiers présents dans /sys/bus/pci/drivers
  bool real_dev_kfd = false;
  std::string kfd_devnum = "234:0";
  // Nœud KFD 0 (CPU) réel
  bool kfd_cpu = false;
  std::string kfd_cpu_props, kfd_cpu_name = "\n", kfd_sysprops, kfd_generation = "1\n";
  std::vector<std::string> kfd_cpu_banks;
  int cpu_mhz = 3000;
};

std::string read_or(const std::string& path, const std::string& def) {
  std::string s;
  if (rawio::read_file(path.c_str(), s) && !s.empty()) return s;
  return def;
}

std::string prop_value(const std::string& props, const std::string& key) {
  size_t pos = 0;
  while (pos < props.size()) {
    size_t e = props.find('\n', pos);
    if (e == std::string::npos) e = props.size();
    std::string line = props.substr(pos, e - pos);
    pos = e + 1;
    if (line.compare(0, key.size() + 1, key + " ") == 0) return line.substr(key.size() + 1);
  }
  return "";
}

std::string set_prop(const std::string& props, const std::string& key, const std::string& value) {
  std::string out;
  size_t pos = 0;
  bool found = false;
  while (pos < props.size()) {
    size_t e = props.find('\n', pos);
    if (e == std::string::npos) e = props.size();
    std::string line = props.substr(pos, e - pos);
    pos = e + 1;
    if (line.compare(0, key.size() + 1, key + " ") == 0) {
      line = key + " " + value;
      found = true;
    }
    out += line + "\n";
  }
  if (!found) out += key + " " + value + "\n";
  return out;
}

Host probe_host() {
  Host h;
  for (auto& n : rawio::list_dir("/sys/class/hwmon")) {
    int k;
    if (sscanf(n.c_str(), "hwmon%d", &k) == 1) h.hwmon_used.insert(k);
  }
  int maxg = -1;
  bool any = false;
  for (auto& n : rawio::list_dir("/sys/kernel/iommu_groups")) {
    any = true;
    maxg = std::max(maxg, atoi(n.c_str()));
  }
  if (any) h.iommu_next = maxg + 1;

  // Affinité NUMA / CPU : celle d'un vrai périphérique PCI (même racine).
  for (auto& n : rawio::list_dir("/sys/bus/pci/devices")) {
    std::string base = "/sys/bus/pci/devices/" + n + "/";
    std::string cl;
    if (!rawio::read_file((base + "local_cpulist").c_str(), cl) || cl.empty()) continue;
    h.local_cpulist = cl;
    h.local_cpus = read_or(base + "local_cpus", h.local_cpus);
    h.numa_node = read_or(base + "numa_node", "-1\n");
    while (!h.numa_node.empty() && (h.numa_node.back() == '\n' || h.numa_node.back() == ' ')) h.numa_node.pop_back();
    break;
  }

  std::string mi;
  if (rawio::read_file("/proc/meminfo", mi)) {
    unsigned long long kb = 0;
    size_t p = mi.find("MemTotal:");
    if (p != std::string::npos && sscanf(mi.c_str() + p, "MemTotal: %llu", &kb) == 1) h.mem_total = kb * 1024ull;
  }
  h.nproc = std::max(1L, sysconf(_SC_NPROCESSORS_CONF));

  // "Linux version ... (x86_64-linux-gnu-gcc (Ubuntu 15.2.0-16ubuntu1) 15.2.0, GNU ld ...)"
  std::string pv;
  if (rawio::read_file("/proc/version", pv)) {
    size_t a = pv.find("gcc (");
    if (a != std::string::npos) {
      size_t b = pv.find(") ", a);
      if (b != std::string::npos) {
        std::string distro = pv.substr(a + 4, b - (a + 4) + 1);  // "(Ubuntu 15.2.0-16ubuntu1)"
        size_t c = pv.find_first_of(",)", b + 2);
        std::string ver = pv.substr(b + 2, c == std::string::npos ? std::string::npos : c - (b + 2));
        if (!ver.empty() && ver.size() < 32) h.gcc_version = "gcc version " + ver + " " + distro + " ";
      }
    }
  }

  for (const char* m : {"nvidia", "nvidia_uvm", "nvidia_modeset", "nvidia_drm", "amdgpu", "i915", "xe"})
    if (rawio::exists((std::string("/sys/module/") + m).c_str())) h.real_modules.insert(m);
  for (auto& n : rawio::list_dir("/sys/bus/pci/drivers")) h.real_pci_drivers.insert(n);

  h.real_dev_kfd = rawio::exists("/dev/kfd");
  std::string kd;
  if (rawio::read_file("/sys/devices/virtual/kfd/kfd/dev", kd) && kd.find(':') != std::string::npos) {
    while (!kd.empty() && kd.back() == '\n') kd.pop_back();
    h.kfd_devnum = kd;
  }

  const std::string topo = "/sys/devices/virtual/kfd/kfd/topology";
  std::string props;
  if (rawio::read_file((topo + "/nodes/0/properties").c_str(), props) && prop_value(props, "simd_count") == "0" &&
      !prop_value(props, "cpu_cores_count").empty()) {
    h.kfd_cpu = true;
    h.kfd_cpu_props = props;
    h.kfd_cpu_name = read_or(topo + "/nodes/0/name", "\n");
    std::vector<std::string> banks = rawio::list_dir((topo + "/nodes/0/mem_banks").c_str());
    std::sort(banks.begin(), banks.end(), [](const std::string& a, const std::string& b) { return atoi(a.c_str()) < atoi(b.c_str()); });
    for (auto& b : banks) {
      std::string bp;
      if (rawio::read_file((topo + "/nodes/0/mem_banks/" + b + "/properties").c_str(), bp)) h.kfd_cpu_banks.push_back(bp);
    }
    h.kfd_sysprops = read_or(topo + "/system_properties", "");
    h.kfd_generation = read_or(topo + "/generation_id", "1\n");
    std::string mhz = prop_value(props, "max_engine_clk_ccompute");
    if (!mhz.empty()) h.cpu_mhz = atoi(mhz.c_str());
  }
  return h;
}

// ---------------------------------------------------------------------------
// Aides
// ---------------------------------------------------------------------------
uint64_t pow2ceil(uint64_t v) {
  uint64_t p = 1;
  while (p < v) p <<= 1;
  return p;
}
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }
int log2u(uint64_t v) {
  int n = 0;
  while (v > 1) {
    v >>= 1;
    n++;
  }
  return n;
}

const char* pcie_speed(int gen) {
  switch (gen) {
    case 1: return "2.5 GT/s PCIe";
    case 2: return "5.0 GT/s PCIe";
    case 3: return "8.0 GT/s PCIe";
    case 4: return "16.0 GT/s PCIe";
    case 5: return "32.0 GT/s PCIe";
    default: return "64.0 GT/s PCIe";
  }
}
const char* pcie_speed_short(int gen) {
  switch (gen) {
    case 1: return "2.5GT/s";
    case 2: return "5.0GT/s";
    case 3: return "8.0GT/s";
    case 4: return "16.0GT/s";
    case 5: return "32.0GT/s";
    default: return "64.0GT/s";
  }
}
// Débit utile approximatif d'un lien PCIe, en Mo/s.
int pcie_mbps(int gen, int width) {
  static const int per_lane[] = {0, 250, 500, 985, 1969, 3938, 7877};
  return per_lane[std::clamp(gen, 1, 6)] * std::max(1, width);
}

std::string lower(std::string s) {
  for (auto& c : s) c = (char)tolower((unsigned char)c);
  return s;
}

std::string intel_driver(const GpuProfile& p) {
  const std::string& a = p.architecture;
  if (a.rfind("Xe2", 0) == 0 || a.rfind("Xe3", 0) == 0 || a == "Xe-HPC") return "xe";
  return "i915";
}

std::string driver_of(const GpuProfile& p) {
  switch (p.vendor) {
    case Vendor::NVIDIA: return "nvidia";
    case Vendor::AMD: return "amdgpu";
    case Vendor::INTEL: return intel_driver(p);
  }
  return "";
}

// ---------------------------------------------------------------------------
// BAR et espace de configuration PCI
// ---------------------------------------------------------------------------
struct Bar {
  int index = 0;
  uint64_t addr = 0, size = 0;
  bool io = false, mem64 = false, prefetch = false;
};

struct Bars {
  std::vector<Bar> bars;
  uint64_t rom_addr = 0, rom_size = 0;
  int rebar_index = -1;      // BAR redimensionnable (ReBAR)
  uint64_t rebar_min = 256ull << 20;  // plus petite taille annoncée
  uint64_t rebar_max = 0;             // plus grande taille annoncée (VRAM arrondie)
};

struct AddrAlloc {
  uint64_t mem32 = 0xa0000000ull;      // fenêtres 32 bits non préchargeables
  uint64_t mem64 = 0x18000000000ull;   // fenêtres 64 bits préchargeables (1,5 Tio)
  uint32_t io = 0xb000;
  uint64_t m32(uint64_t size) {
    mem32 = align_up(mem32, size);
    uint64_t r = mem32;
    mem32 += size;
    return r;
  }
  uint64_t m64(uint64_t size) {
    mem64 = align_up(mem64, size);
    uint64_t r = mem64;
    mem64 += size;
    return r;
  }
  uint32_t iop() {
    uint32_t r = io;
    io += 0x1000;
    return r;
  }
};

bool is_instinct_like(const GpuProfile& p) { return (p.pci_class >> 8) != 0x0300; }

Bars make_bars(const GpuProfile& p, AddrAlloc& a) {
  Bars b;
  b.rebar_max = pow2ceil(std::max<uint64_t>(p.vram_bytes, 256ull << 20));
  switch (p.vendor) {
    case Vendor::NVIDIA: {
      uint64_t bar1 = pow2ceil(std::max<uint64_t>(p.bar1_bytes, 256ull << 20));
      b.bars.push_back({0, a.m32(16ull << 20), 16ull << 20, false, false, false});
      b.bars.push_back({1, a.m64(bar1), bar1, false, true, true});
      b.bars.push_back({3, a.m64(32ull << 20), 32ull << 20, false, true, true});
      b.bars.push_back({5, a.iop(), 128, true, false, false});
      b.rom_size = 512ull << 10;
      b.rom_addr = a.m32(b.rom_size);
      b.rebar_index = 1;
      b.rebar_min = 64ull << 20;
      break;
    }
    case Vendor::AMD: {
      uint64_t vr = pow2ceil(std::max<uint64_t>(p.vram_bytes, 256ull << 20));
      b.bars.push_back({0, a.m64(vr), vr, false, true, true});
      b.bars.push_back({2, a.m64(2ull << 20), 2ull << 20, false, true, true});
      if (!is_instinct_like(p)) b.bars.push_back({4, a.iop(), 256, true, false, false});
      b.bars.push_back({5, a.m32(1ull << 20), 1ull << 20, false, false, false});
      b.rom_size = 128ull << 10;
      b.rom_addr = a.m32(b.rom_size);
      b.rebar_index = 0;
      break;
    }
    case Vendor::INTEL: {
      uint64_t vr = pow2ceil(std::max<uint64_t>(p.vram_bytes, 256ull << 20));
      b.bars.push_back({0, a.m32(16ull << 20), 16ull << 20, false, true, false});
      b.bars.push_back({2, a.m64(vr), vr, false, true, true});
      b.rom_size = 2ull << 20;
      b.rom_addr = a.m32(b.rom_size);
      b.rebar_index = 2;
      break;
    }
  }
  return b;
}

struct Cfg {
  uint8_t b[4096] = {};
  void w8(int o, uint32_t v) { b[o] = (uint8_t)v; }
  void w16(int o, uint32_t v) {
    b[o] = (uint8_t)v;
    b[o + 1] = (uint8_t)(v >> 8);
  }
  void w32(int o, uint32_t v) {
    w16(o, v & 0xffff);
    w16(o + 2, v >> 16);
  }
  void ext_header(int o, uint16_t id, int ver, int next) { w32(o, id | ((uint32_t)ver << 16) | ((uint32_t)next << 20)); }
};

std::string build_config(const EmuDevice& d, const Bars& bars, int irq) {
  const GpuProfile& p = *d.profile;
  Cfg c;
  const bool nv = p.vendor == Vendor::NVIDIA, amd = p.vendor == Vendor::AMD;
  bool has_io = false;
  for (auto& br : bars.bars) has_io |= br.io;
  const int gen = std::clamp(p.pcie_gen, 1, 6), width = std::clamp(p.pcie_width, 1, 32);

  // --- En-tête type 0 -------------------------------------------------------
  c.w16(0x00, p.pci_vendor);
  c.w16(0x02, p.pci_device);
  c.w16(0x04, 0x0406 | (has_io ? 1 : 0));  // Mem+ BusMaster+ DisINTx+ (+ I/O)
  c.w16(0x06, 0x0010);                     // Cap+ ; DEVSEL=fast
  c.w8(0x08, p.pci_revision);
  c.w8(0x09, p.pci_class & 0xff);
  c.w8(0x0a, (p.pci_class >> 8) & 0xff);
  c.w8(0x0b, (p.pci_class >> 16) & 0xff);
  c.w8(0x0c, 0x10);  // Cache Line Size : 64 octets
  c.w8(0x0d, 0x00);  // Latency
  c.w8(0x0e, 0x00);  // en-tête type 0, mono-fonction
  for (auto& br : bars.bars) {
    int o = 0x10 + 4 * br.index;
    if (br.io) {
      c.w32(o, (uint32_t)(br.addr & ~3ull) | 1);
    } else {
      uint32_t lo = (uint32_t)(br.addr & 0xfffffff0ull) | (br.mem64 ? 0x4 : 0) | (br.prefetch ? 0x8 : 0);
      c.w32(o, lo);
      if (br.mem64) c.w32(o + 4, (uint32_t)(br.addr >> 32));
    }
  }
  c.w16(0x2c, p.pci_subsys_vendor);
  c.w16(0x2e, p.pci_subsys_device);
  c.w32(0x30, (uint32_t)bars.rom_addr & 0xfffff800u);  // ROM désactivée (bit 0 = 0)
  c.w8(0x34, 0x60);
  c.w8(0x3c, irq & 0xff);
  c.w8(0x3d, 0x01);  // INTA

  // --- Power Management @0x60 ----------------------------------------------
  c.w8(0x60, 0x01);
  c.w8(0x61, 0x68);
  c.w16(0x62, 0x0003);  // version 3
  c.w16(0x64, 0x0008);  // D0, NoSoftRst+

  // --- MSI @0x68 -------------------------------------------------------------
  c.w8(0x68, 0x05);
  c.w8(0x69, 0x78);
  c.w16(0x6a, 0x0081);  // Enable+, 64 bits
  c.w32(0x6c, 0xfee00000u | ((uint32_t)(d.index & 0xff) << 12));
  c.w32(0x70, 0);
  c.w16(0x74, 0x0020 + d.index);

  // --- PCI Express v2 @0x78 ----------------------------------------------------
  const int e = 0x78;
  c.w8(e, 0x10);
  c.w8(e + 1, 0x00);
  c.w16(e + 2, 0x0002 | ((nv ? 1 : 0) << 4));  // v2, (Legacy) Endpoint
  uint32_t devcap = 0x1 | (1u << 5) | (7u << 6) | (6u << 9) | (1u << 15) | (75u << 18);
  if (!amd) devcap |= 1u << 28;  // FLReset+
  c.w32(e + 0x04, devcap);
  c.w16(e + 0x08, 0x2930);  // RlxdOrd+ ExtTag+ NoSnoop+ MaxPayload 256 MaxReadReq 512
  c.w16(e + 0x0a, 0x0000);
  uint32_t lnkcap = (uint32_t)gen | ((uint32_t)width << 4) | (3u << 10) | (4u << 12) | (2u << 15) | (1u << 22);
  if (nv) lnkcap |= 1u << 18;  // ClockPM+
  c.w32(e + 0x0c, lnkcap);
  c.w16(e + 0x10, 0x0040);  // CommClk+
  c.w16(e + 0x12, (uint32_t)gen | ((uint32_t)width << 4) | (1u << 12));  // SlotClk+
  uint32_t devcap2 = 0x3 | (1u << 4) | (1u << 11);  // Range AB, TimeoutDis+, LTR+
  if (amd) devcap2 |= (1u << 6) | (1u << 7) | (1u << 8);  // AtomicOpsCap routage/32/64 bits (ROCm)
  if (gen >= 4) devcap2 |= 1u << 16;  // 10BitTagComp+
  c.w32(e + 0x24, devcap2);
  c.w16(e + 0x28, 0x0400 | (amd ? 0x40 : 0));  // LTR+ (+ AtomicOpsCtl ReqEn+)
  c.w32(e + 0x2c, ((1u << gen) - 1) << 1);     // vitesses supportées
  c.w16(e + 0x30, (uint32_t)gen);
  c.w16(e + 0x32, gen >= 3 ? 0x001e : 0x0000);  // EqualizationComplete+ Phase1-3+

  // --- Capabilities étendues ------------------------------------------------------
  // AER @0x100 -> Resizable BAR @0x150 -> LTR @0x160
  c.ext_header(0x100, 0x0001, 2, 0x150);
  c.w32(0x10c, 0x00462030);  // sévérité par défaut
  c.w32(0x114, 0x00002000);  // AdvNonFatalErr masqué
  c.ext_header(0x150, 0x0015, 1, 0x160);
  if (bars.rebar_index >= 0) {
    const Bar* rb = nullptr;
    for (auto& br : bars.bars)
      if (br.index == bars.rebar_index) rb = &br;
    // Tailles codées 2^(n+20) octets : bit n+4 du registre de capacités.
    int cur = rb ? std::max(0, log2u(rb->size) - 20) : 8;
    int lo = std::min(cur, std::max(0, log2u(bars.rebar_min) - 20));
    int hi = std::max(cur, log2u(std::max<uint64_t>(bars.rebar_max, 1ull << 20)) - 20);
    uint32_t sizes = 0;
    for (int s = lo; s <= hi && s < 28; s++) sizes |= 1u << (s + 4);
    c.w32(0x154, sizes);
    c.w32(0x158, (uint32_t)bars.rebar_index | (1u << 5) | ((uint32_t)cur << 8));
  }
  c.ext_header(0x160, 0x0018, 1, 0);
  c.w16(0x164, 0x1003);
  c.w16(0x166, 0x1003);
  return std::string((const char*)c.b, sizeof c.b);
}

std::string build_resource(const Bars& bars) {
  std::string out;
  for (int i = 0; i < 13; i++) {
    uint64_t start = 0, end = 0, flags = 0;
    if (i < 6) {
      for (auto& br : bars.bars) {
        if (br.index != i) continue;
        start = br.addr;
        end = br.addr + br.size - 1;
        if (br.io) flags = 0x40101;
        else if (br.mem64) flags = br.prefetch ? 0x14220c : 0x140204;
        else flags = br.prefetch ? 0x42208 : 0x40200;
      }
    } else if (i == 6 && bars.rom_size) {
      start = bars.rom_addr;
      end = bars.rom_addr + bars.rom_size - 1;
      flags = 0x46200;
    }
    out += format("0x%016llx 0x%016llx 0x%016llx\n", (unsigned long long)start, (unsigned long long)end,
                  (unsigned long long)flags);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Contexte par appareil
// ---------------------------------------------------------------------------
struct Dev {
  const EmuDevice* d = nullptr;
  const GpuProfile* p = nullptr;
  std::string bdf;      // 0000:04:00.0
  std::string dpath;    // /sys/devices/pci0000:00/0000:04:00.0
  std::string driver;   // nvidia | amdgpu | i915 | xe
  int irq = 0;
  int iommu_group = -1;
  int hwmon = -1;
  Bars bars;
};

int boost_mhz(const GpuProfile& p) { return p.boost_clock_mhz > 0 ? p.boost_clock_mhz : 1500; }
int base_mhz(const GpuProfile& p) { return p.base_clock_mhz > 0 ? p.base_clock_mhz : boost_mhz(p) * 2 / 3; }
int mem_mhz(const GpuProfile& p) { return p.memory_clock_mhz > 0 ? p.memory_clock_mhz : 1000; }

// ---------------------------------------------------------------------------
// PCI (commun à tous les fabricants)
// ---------------------------------------------------------------------------
void gen_pci(Builder& b, const Dev& v, const Host& h) {
  const GpuProfile& p = *v.p;
  const std::string& D = v.dpath;
  const std::string modalias = format("pci:v%08Xd%08Xsv%08Xsd%08Xbc%02Xsc%02Xi%02X", p.pci_vendor, p.pci_device,
                                      p.pci_subsys_vendor, p.pci_subsys_device, (p.pci_class >> 16) & 0xff,
                                      (p.pci_class >> 8) & 0xff, p.pci_class & 0xff);
  const int gen = std::clamp(p.pcie_gen, 1, 6), width = std::clamp(p.pcie_width, 1, 32);

  b.dir(D);
  b.file(D + "/vendor", format("0x%04x\n", p.pci_vendor));
  b.file(D + "/device", format("0x%04x\n", p.pci_device));
  b.file(D + "/subsystem_vendor", format("0x%04x\n", p.pci_subsys_vendor));
  b.file(D + "/subsystem_device", format("0x%04x\n", p.pci_subsys_device));
  b.file(D + "/class", format("0x%06x\n", p.pci_class));
  b.file(D + "/revision", format("0x%02x\n", p.pci_revision));
  b.file(D + "/config", build_config(*v.d, v.bars, v.irq), 0644);
  b.file(D + "/resource", build_resource(v.bars));
  for (auto& br : v.bars.bars) {
    b.file(D + format("/resource%d", br.index), "", 0600);
    if (br.prefetch) b.file(D + format("/resource%d_wc", br.index), "", 0600);
  }
  if (v.bars.rom_size) b.file(D + "/rom", "", 0600);
  b.file(D + "/irq", format("%d\n", v.irq));
  b.file(D + "/numa_node", h.numa_node + "\n", 0644);
  b.file(D + "/local_cpulist", h.local_cpulist);
  b.file(D + "/local_cpus", h.local_cpus);
  b.file(D + "/modalias", modalias + "\n");
  b.file(D + "/uevent",
         format("DRIVER=%s\nPCI_CLASS=%X\nPCI_ID=%04X:%04X\nPCI_SUBSYS_ID=%04X:%04X\nPCI_SLOT_NAME=%s\nMODALIAS=%s\n",
                v.driver.c_str(), p.pci_class, p.pci_vendor, p.pci_device, p.pci_subsys_vendor, p.pci_subsys_device,
                v.bdf.c_str(), modalias.c_str()),
         0644);
  b.file(D + "/current_link_speed", std::string(pcie_speed(gen)) + "\n");
  b.file(D + "/current_link_width", format("%d\n", width));
  b.file(D + "/max_link_speed", std::string(pcie_speed(gen)) + "\n");
  b.file(D + "/max_link_width", format("%d\n", width));
  if ((p.pci_class >> 8) == 0x0300) b.file(D + "/boot_vga", "0\n");
  b.file(D + "/enable", "1\n", 0644);
  b.file(D + "/d3cold_allowed", "1\n", 0644);
  b.file(D + "/power_state", "D0\n");
  b.file(D + "/broken_parity_status", "0\n", 0644);
  b.file(D + "/msi_bus", "1\n", 0644);
  b.file(D + "/ari_enabled", "0\n");
  b.file(D + "/driver_override", "(null)\n", 0644);
  b.file(D + "/reset_method", p.vendor == Vendor::AMD ? "bus\n" : "flr bus\n", 0644);
  const int dma_bits = p.vendor == Vendor::AMD ? 44 : (p.vendor == Vendor::NVIDIA ? 47 : 46);
  b.file(D + "/dma_mask_bits", format("%d\n", dma_bits));
  b.file(D + "/consistent_dma_mask_bits", format("%d\n", dma_bits));
  b.file(D + "/remove", "", 0200);
  b.file(D + "/rescan", "", 0200);
  b.file(D + "/reset", "", 0200);
  b.dir(D + "/power");
  b.file(D + "/power/control", "on\n", 0644);
  b.file(D + "/power/runtime_status", "active\n");
  b.file(D + "/power/runtime_enabled", "forbidden\n");
  b.dir(D + "/msi_irqs");
  b.file(D + format("/msi_irqs/%d", v.irq), "msi\n");

  b.link(D + "/driver", "../../../bus/pci/drivers/" + v.driver);
  b.link(D + "/subsystem", "../../../bus/pci");
  b.link("/sys/bus/pci/devices/" + v.bdf, std::string("../../../devices/pci0000:00/") + v.bdf);

  // Dossier du pilote PCI (fusionné avec le vrai s'il existe).
  const std::string drv = "/sys/bus/pci/drivers/" + v.driver;
  b.dir(drv);
  b.link(drv + "/" + v.bdf, "../../../../devices/pci0000:00/" + v.bdf);
  if (!h.real_pci_drivers.count(v.driver)) {
    for (const char* f : {"bind", "unbind", "new_id", "remove_id", "uevent"}) b.file(drv + "/" + f, "", 0200);
    b.link(drv + "/module", "../../../../module/" + v.driver);
  }

  // Groupe IOMMU (libpci le résout avec realpath()).
  if (v.iommu_group >= 0) {
    const std::string g = format("/sys/kernel/iommu_groups/%d", v.iommu_group);
    b.link(D + "/iommu_group", format("../../../kernel/iommu_groups/%d", v.iommu_group));
    b.link(g + "/devices/" + v.bdf, "../../../../devices/pci0000:00/" + v.bdf);
    b.file(g + "/type", "DMA-FQ\n", 0644);
    b.file(g + "/reserved_regions", "0x00000000fee00000 0x00000000feefffff msi\n");
  }
}

// ---------------------------------------------------------------------------
// DRM : cardN / renderDN
// ---------------------------------------------------------------------------
void gen_drm(Builder& b, const Dev& v) {
  const EmuDevice& d = *v.d;
  struct Minor {
    std::string name;
    int minor;
  };
  const Minor minors[] = {{format("card%d", d.drm_card), d.drm_card}, {format("renderD%d", d.drm_render), d.drm_render}};
  for (auto& m : minors) {
    const std::string cd = v.dpath + "/drm/" + m.name;
    b.dir(cd);
    b.file(cd + "/dev", format("226:%d\n", m.minor));
    b.file(cd + "/uevent", format("MAJOR=226\nMINOR=%d\nDEVNAME=dri/%s\nDEVTYPE=drm_minor\n", m.minor, m.name.c_str()),
           0644);
    b.link(cd + "/device", "../../../" + v.bdf);
    b.link(cd + "/subsystem", "../../../../../class/drm");
    const std::string target = "../../devices/pci0000:00/" + v.bdf + "/drm/" + m.name;
    b.link("/sys/class/drm/" + m.name, target);
    b.link(format("/sys/dev/char/226:%d", m.minor), target);
    b.chardev("/dev/dri/" + m.name, 226, (uint32_t)m.minor, 0666);
  }
  b.link("/dev/dri/by-path/pci-" + v.bdf + "-card", format("../card%d", d.drm_card));
  b.link("/dev/dri/by-path/pci-" + v.bdf + "-render", format("../renderD%d", d.drm_render));
}

// hwmon : dossier + lien de classe ; renvoie le chemin du dossier.
std::string gen_hwmon_base(Builder& b, const Dev& v, const char* name) {
  const std::string hn = format("hwmon%d", v.hwmon);
  const std::string hd = v.dpath + "/hwmon/" + hn;
  b.dir(hd);
  b.file(hd + "/name", std::string(name) + "\n");
  b.file(hd + "/uevent", "", 0644);
  b.link(hd + "/device", "../../../" + v.bdf);
  b.link(hd + "/subsystem", "../../../../../class/hwmon");
  b.link("/sys/class/hwmon/" + hn, "../../devices/pci0000:00/" + v.bdf + "/hwmon/" + hn);
  return hd;
}

// ---------------------------------------------------------------------------
// NVIDIA
// ---------------------------------------------------------------------------
void gen_nvidia_device(Builder& b, const Dev& v) {
  const EmuDevice& d = *v.d;
  const GpuProfile& p = *v.p;
  const std::string& drv_ver = emu_config().nvidia_driver_version;
  const std::string g = "/proc/driver/nvidia/gpus/" + v.bdf;
  const bool gsp = p.cc_int() >= 75;
  b.file(g + "/information",
         format("Model: \t\t %s\n"
                "IRQ:   \t\t %d\n"
                "GPU UUID: \t %s\n"
                "Video BIOS: \t %s\n"
                "Bus Type: \t PCIe\n"
                "DMA Size: \t 47 bits\n"
                "DMA Mask: \t 0x7fffffffffff\n"
                "Bus Location: \t %s\n"
                "Device Minor: \t %d\n"
                "GPU Firmware: \t %s\n"
                "GPU Excluded:\t No\n",
                p.name.c_str(), v.irq, d.uuid_str.c_str(), lower(p.vbios_version).c_str(), v.bdf.c_str(), d.minor,
                gsp ? drv_ver.c_str() : "N/A"));
  b.file(g + "/registry", "Binary: \"\"\n");
  b.file(g + "/power",
         "Runtime D3 status:          Disabled by default\n"
         "Video Memory:               Active\n"
         "\n"
         "GPU Hardware Support:\n"
         " Video Memory Self Refresh: Not Supported\n"
         " Video Memory Off:          Supported\n");
  b.chardev(format("/dev/nvidia%d", d.minor), 195, (uint32_t)d.minor, 0666);
}

void gen_nvidia_global(Builder& b, const Host& h) {
  const std::string& drv_ver = emu_config().nvidia_driver_version;
  b.file("/proc/driver/nvidia/version",
         format("NVRM version: NVIDIA UNIX x86_64 Kernel Module  %s  Release Build  (dvs-builder@U22-I3-AE18-23-3)  "
                "Tue Sep 23 09:55:41 UTC 2025\nGCC version:  %s\n",
                drv_ver.c_str(), h.gcc_version.c_str()));
  b.file("/proc/driver/nvidia/registry", "Binary: \"\"\n");
  b.file("/proc/driver/nvidia/params",
         "ResmanDebugLevel: 4294967295\n"
         "RmLogonRC: 1\n"
         "ModifyDeviceFiles: 1\n"
         "DeviceFileUID: 0\n"
         "DeviceFileGID: 0\n"
         "DeviceFileMode: 438\n"
         "InitializeSystemMemoryAllocations: 1\n"
         "UsePageAttributeTable: 4294967295\n"
         "EnableMSI: 1\n"
         "EnablePCIeGen3: 0\n"
         "MemoryPoolSize: 0\n"
         "KMallocHeapMaxSize: 0\n"
         "VMallocHeapMaxSize: 0\n"
         "IgnoreMMIOCheck: 0\n"
         "EnableStreamMemOPs: 0\n"
         "EnableUserNUMAManagement: 1\n"
         "NvLinkDisable: 0\n"
         "RmProfilingAdminOnly: 1\n"
         "PreserveVideoMemoryAllocations: 0\n"
         "EnableS0ixPowerManagement: 0\n"
         "DynamicPowerManagement: 3\n"
         "DynamicPowerManagementVideoMemoryThreshold: 200\n"
         "RegisterPCIDriver: 1\n"
         "EnablePCIERelaxedOrderingMode: 0\n"
         "EnableResizableBar: 0\n"
         "EnableGpuFirmware: 18\n"
         "EnableGpuFirmwareLogs: 2\n"
         "EnableDbgBreakpoint: 0\n"
         "OpenRmEnableUnsupportedGpus: 1\n"
         "DmaRemapPeerMmio: 1\n"
         "ImexChannelCount: 2048\n"
         "CreateImexChannel0: 0\n"
         "RegistryDwords: \"\"\n"
         "RegistryDwordsPerDevice: \"\"\n"
         "RmMsg: \"\"\n"
         "GpuBlacklist: \"\"\n"
         "TemporaryFilePath: \"\"\n"
         "ExcludedGpus: \"\"\n");
  b.dir("/proc/driver/nvidia/warnings");
  b.chardev("/dev/nvidiactl", 195, 255, 0666);
  b.chardev("/dev/nvidia-modeset", 195, 254, 0666);
  b.chardev("/dev/nvidia-uvm", 509, 0, 0666);
  b.chardev("/dev/nvidia-uvm-tools", 509, 1, 0666);
}

// ---------------------------------------------------------------------------
// AMD (amdgpu)
// ---------------------------------------------------------------------------
std::string amd_unique_id(const EmuDevice& d) {
  uint64_t u = 0;
  for (int i = 0; i < 8; i++) u = (u << 8) | d.uuid[i];
  return format("%016llx", (unsigned long long)u);
}

void gen_amd_device(Builder& b, const Dev& v, const Host& h) {
  const EmuDevice& d = *v.d;
  const GpuProfile& p = *v.p;
  const std::string& D = v.dpath;
  const int gen = std::clamp(p.pcie_gen, 1, 6), width = std::clamp(p.pcie_width, 1, 32);
  const uint64_t vram = p.vram_bytes;
  uint64_t vis = 0;
  for (auto& br : v.bars.bars)
    if (br.index == 0) vis = std::min<uint64_t>(br.size, vram);
  const uint64_t gtt = h.mem_total ? h.mem_total / 2 : (16ull << 30);

  b.file(D + "/mem_info_vram_total", format("%llu\n", (unsigned long long)vram));
  b.dynamic(D + "/mem_info_vram_used", "0\n", Dynamic::VramUsed, d.index);
  b.file(D + "/mem_info_vis_vram_total", format("%llu\n", (unsigned long long)vis));
  b.dynamic(D + "/mem_info_vis_vram_used", "0\n", Dynamic::VramUsed, d.index);
  b.file(D + "/mem_info_gtt_total", format("%llu\n", (unsigned long long)gtt));
  b.file(D + "/mem_info_gtt_used", "0\n");
  b.file(D + "/mem_info_preempt_used", "0\n");
  b.file(D + "/mem_info_vram_vendor", p.memory_type.rfind("HBM", 0) == 0 ? "hynix\n" : "samsung\n");
  b.dynamic(D + "/gpu_busy_percent", "0\n", Dynamic::BusyPercent, d.index);
  b.dynamic(D + "/mem_busy_percent", "0\n", Dynamic::MemBusyPercent, d.index);
  b.file(D + "/unique_id", amd_unique_id(d) + "\n");
  b.file(D + "/vbios_version", p.vbios_version + "\n");
  b.file(D + "/power_dpm_force_performance_level", "auto\n", 0644);
  b.file(D + "/power_dpm_state", "performance\n", 0644);
  const int sclk_min = 500, sclk_mid = base_mhz(p), sclk_max = boost_mhz(p);
  b.file(D + "/pp_dpm_sclk", format("0: %dMhz *\n1: %dMhz \n2: %dMhz \n", sclk_min, sclk_mid, sclk_max), 0644);
  b.file(D + "/pp_dpm_mclk", format("0: 96Mhz \n1: %dMhz *\n", mem_mhz(p)), 0644);
  b.file(D + "/pp_dpm_fclk", "0: 800Mhz \n1: 1800Mhz *\n", 0644);
  b.file(D + "/pp_dpm_socclk", "0: 500Mhz \n1: 1200Mhz *\n", 0644);
  b.file(D + "/pp_dpm_pcie",
         format("0: 2.5GT/s, x1 619Mhz \n1: %s, x%d 619Mhz *\n", pcie_speed_short(gen), width), 0644);
  b.file(D + "/pp_power_profile_mode", "PROFILE_INDEX(NAME)\n 0 BOOTUP_DEFAULT*\n 1 3D_FULL_SCREEN\n 4 VR\n 5 COMPUTE\n", 0644);
  b.file(D + "/thermal_throttling_logging", format("%s: thermal throttling logging enabled, with interval 60 seconds\n",
                                                   v.bdf.c_str()), 0644);
  if (is_instinct_like(p) || p.brand == "Instinct" || p.brand == "Radeon Pro") {
    b.file(D + "/product_name", p.name + "\n");
    b.file(D + "/product_number", format("102-%04X-00\n", p.pci_device));
    b.file(D + "/serial_number", d.serial + "\n");
  }

  // hwmon
  const std::string hd = gen_hwmon_base(b, v, "amdgpu");
  const long tdp_uw = (long)(p.tdp_watts > 0 ? p.tdp_watts : 200) * 1000000L;
  b.dynamic(hd + "/temp1_input", "34000\n", Dynamic::HwmonTemp, d.index);
  b.file(hd + "/temp1_label", "edge\n");
  b.file(hd + "/temp1_crit", "100000\n");
  b.file(hd + "/temp1_crit_hyst", "-273150\n");
  b.file(hd + "/temp2_input", "41000\n");
  b.file(hd + "/temp2_label", "junction\n");
  b.file(hd + "/temp2_crit", "110000\n");
  b.file(hd + "/temp3_input", "40000\n");
  b.file(hd + "/temp3_label", "mem\n");
  b.file(hd + "/temp3_crit", "105000\n");
  b.dynamic(hd + "/power1_average", "20000000\n", Dynamic::HwmonPower, d.index);
  b.dynamic(hd + "/power1_input", "20000000\n", Dynamic::HwmonPower, d.index);
  b.file(hd + "/power1_cap", format("%ld\n", tdp_uw), 0644);
  b.file(hd + "/power1_cap_default", format("%ld\n", tdp_uw));
  b.file(hd + "/power1_cap_max", format("%ld\n", tdp_uw));
  b.file(hd + "/power1_cap_min", "0\n");
  b.file(hd + "/power1_label", "PPT\n");
  b.file(hd + "/in0_input", "750\n");
  b.file(hd + "/in0_label", "vddgfx\n");
  b.file(hd + "/freq1_input", format("%llu\n", (unsigned long long)sclk_min * 1000000ull));
  b.file(hd + "/freq1_label", "sclk\n");
  b.file(hd + "/freq2_input", format("%llu\n", (unsigned long long)mem_mhz(p) * 1000000ull));
  b.file(hd + "/freq2_label", "mclk\n");
  const bool passive = is_instinct_like(p) || p.form_factor == "OAM" || p.num_fans <= 0;
  if (!passive) {
    b.file(hd + "/fan1_input", "0\n");
    b.file(hd + "/fan1_min", "0\n");
    b.file(hd + "/fan1_max", "3300\n");
    b.file(hd + "/fan1_target", "0\n", 0644);
    b.file(hd + "/fan1_enable", "0\n", 0644);
    b.file(hd + "/pwm1", "0\n", 0644);
    b.file(hd + "/pwm1_enable", "2\n", 0644);
    b.file(hd + "/pwm1_min", "0\n");
    b.file(hd + "/pwm1_max", "255\n");
  }
}

// Caractéristiques KFD dérivées de la cible ISA.
struct KfdShape {
  int major = 0, minor = 0, step = 0;
  bool rdna = false;
};
KfdShape kfd_shape(const std::string& gfx) {
  KfdShape s;
  if (gfx.size() < 6 || gfx.compare(0, 3, "gfx") != 0) {
    s.major = 9;
    return s;
  }
  std::string num = gfx.substr(3);
  auto hexv = [](char c) { return isdigit((unsigned char)c) ? c - '0' : (tolower((unsigned char)c) - 'a' + 10); };
  s.step = hexv(num.back());
  s.minor = hexv(num[num.size() - 2]);
  s.major = atoi(num.substr(0, num.size() - 2).c_str());
  s.rdna = s.major >= 10;
  return s;
}

std::string kfd_gpu_name(const GpuProfile& p) {
  if (p.gfx_target == "gfx908") return "arcturus";
  if (p.gfx_target == "gfx90a") return "aldebaran";
  return "ip discovery";
}

uint32_t kfd_gpu_id(const EmuDevice& d) {
  uint32_t v = ((uint32_t)d.uuid[2] << 8 | d.uuid[3]) ^ ((uint32_t)d.uuid[10] << 8 | d.uuid[11]);
  return 1024 + (v % 60000);
}

void gen_kfd(Builder& b, const Host& h, const std::vector<const Dev*>& amd) {
  const std::string K = "/sys/devices/virtual/kfd/kfd";
  const std::string T = K + "/topology";
  b.dir(K, /*replace=*/true);
  b.file(K + "/dev", h.kfd_devnum + "\n");
  unsigned kmaj = 234, kmin = 0;
  sscanf(h.kfd_devnum.c_str(), "%u:%u", &kmaj, &kmin);
  b.file(K + "/uevent", format("MAJOR=%u\nMINOR=%u\nDEVNAME=kfd\n", kmaj, kmin), 0644);
  b.link(K + "/subsystem", "../../../../class/kfd");
  b.link("/sys/class/kfd/kfd", "../../devices/virtual/kfd/kfd");
  b.link(format("/sys/dev/char/%u:%u", kmaj, kmin), "../../devices/virtual/kfd/kfd");
  if (!h.real_dev_kfd) b.chardev("/dev/kfd", kmaj, kmin, 0666);

  b.file(T + "/generation_id", h.kfd_generation);
  b.file(T + "/system_properties",
         h.kfd_sysprops.empty() ? std::string("platform_oem 0\nplatform_id 0\nplatform_rev 0\n") : h.kfd_sysprops);

  // --- Nœud 0 : CPU (copie du vrai nœud si disponible) -------------------
  const std::string n0 = T + "/nodes/0";
  std::string props0;
  if (h.kfd_cpu) {
    props0 = h.kfd_cpu_props;
  } else {
    props0 = format(
        "cpu_cores_count %ld\nsimd_count 0\nmem_banks_count 1\ncaches_count 0\nio_links_count 0\np2p_links_count 0\n"
        "cpu_core_id_base 0\nsimd_id_base 0\nmax_waves_per_simd 0\nlds_size_in_kb 0\ngds_size_in_kb 0\nnum_gws 0\n"
        "wave_front_size 0\narray_count 0\nsimd_arrays_per_engine 0\ncu_per_simd_array 0\nsimd_per_cu 0\n"
        "max_slots_scratch_cu 0\ngfx_target_version 0\nvendor_id 0\ndevice_id 0\nlocation_id 0\ndomain 0\n"
        "drm_render_minor 0\nhive_id 0\nnum_sdma_engines 0\nnum_sdma_xgmi_engines 0\nnum_sdma_queues_per_engine 0\n"
        "num_cp_queues 0\ncwsr_size 0\nctl_stack_size 0\nmax_engine_clk_ccompute %d\n",
        h.nproc, h.cpu_mhz);
  }
  props0 = set_prop(props0, "io_links_count", std::to_string(amd.size()));
  props0 = set_prop(props0, "p2p_links_count", "0");
  b.file(n0 + "/properties", props0);
  b.file(n0 + "/name", h.kfd_cpu_name);
  b.file(n0 + "/gpu_id", "0\n");
  b.dir(n0 + "/caches");
  b.dir(n0 + "/p2p_links");
  b.dir(n0 + "/perf");
  if (!h.kfd_cpu_banks.empty()) {
    for (size_t i = 0; i < h.kfd_cpu_banks.size(); i++)
      b.file(n0 + format("/mem_banks/%zu/properties", i), h.kfd_cpu_banks[i]);
    props0 = set_prop(props0, "mem_banks_count", std::to_string(h.kfd_cpu_banks.size()));
    b.file(n0 + "/properties", props0);
  } else {
    b.file(n0 + "/mem_banks/0/properties",
           format("heap_type 0\nsize_in_bytes %llu\nflags 0\nwidth 64\nmem_clk_max 4800\n",
                  (unsigned long long)h.mem_total));
  }
  b.dir(n0 + "/io_links");

  // --- Nœuds GPU -------------------------------------------------------------
  for (size_t i = 0; i < amd.size(); i++) {
    const Dev& v = *amd[i];
    const EmuDevice& d = *v.d;
    const GpuProfile& p = *v.p;
    const int node = d.kfd_node > 0 ? d.kfd_node : (int)i + 1;
    const std::string nd = T + format("/nodes/%d", node);
    const KfdShape s = kfd_shape(p.gfx_target);
    const int cu = std::max(1, p.compute_units);
    const int simd_per_cu = s.rdna ? 2 : 4;
    const int wave = s.rdna ? 32 : 64;
    int max_waves = s.rdna ? 16 : (s.major == 9 && (s.minor == 4 || p.gfx_target == "gfx90a") ? 8 : 10);
    int sa_per_se = s.rdna ? 2 : 1;
    // CU par « shader array » : premier diviseur plausible du nombre de CU.
    static const int kRdnaSa[] = {10, 8, 6, 5, 4, 2};
    static const int kCdnaSa[] = {10, 8, 7, 4, 2, 1};  // même taille que kRdnaSa
    int cu_per_sa = 1;
    for (int c : s.rdna ? kRdnaSa : kCdnaSa) {
      if (c > 0 && cu % c == 0) {
        cu_per_sa = c;
        break;
      }
    }
    const int arrays = cu / cu_per_sa;
    const int gtv = s.major * 10000 + s.minor * 100 + s.step;
    const bool cdna3 = p.gfx_target.rfind("gfx94", 0) == 0 || p.gfx_target.rfind("gfx95", 0) == 0;
    const int xcc = cdna3 ? 8 : 1;
    const int fw = s.rdna ? (s.major >= 11 ? 2280 : 120) : 177;
    uint64_t uid = 0;
    for (int k = 8; k < 16; k++) uid = (uid << 8) | d.uuid[k];

    std::string props;
    props += format("cpu_cores_count 0\nsimd_count %d\nmem_banks_count 1\ncaches_count 0\nio_links_count 1\n",
                    cu * simd_per_cu);
    props += "p2p_links_count 0\ncpu_core_id_base 0\n";
    props += format("simd_id_base %u\n", 2147487744u + (uint32_t)(i * 0x1000));
    props += format("max_waves_per_simd %d\nlds_size_in_kb 64\ngds_size_in_kb 0\nnum_gws %d\nwave_front_size %d\n",
                    max_waves, s.rdna ? 0 : 64, wave);
    props += format("array_count %d\nsimd_arrays_per_engine %d\ncu_per_simd_array %d\nsimd_per_cu %d\n", arrays,
                    sa_per_se, cu_per_sa, simd_per_cu);
    props += format("max_slots_scratch_cu 32\ngfx_target_version %d\nvendor_id %d\ndevice_id %d\n", gtv, p.pci_vendor,
                    p.pci_device);
    props += format("location_id %d\ndomain %d\ndrm_render_minor %d\nhive_id 0\n",
                    (d.pci_bus << 8) | (d.pci_dev << 3) | d.pci_func, d.pci_domain, d.drm_render);
    props += format("num_sdma_engines 2\nnum_sdma_xgmi_engines %d\nnum_sdma_queues_per_engine 8\nnum_cp_queues 24\n",
                    cdna3 ? 14 : (s.rdna ? 0 : 6));
    props += format("cwsr_size %d\nctl_stack_size %d\n", s.rdna ? 700416 : 4710400, s.rdna ? 4096 : 28672);
    props += format("max_engine_clk_fcompute %d\nlocal_mem_size 0\nfw_version %d\n", boost_mhz(p), fw);
    props += format("capability %u\ncapability2 0\ndebug_prop %d\nsdma_fw_version %d\n",
                    0x28441080u | (p.ecc ? (1u << 16) : 0), s.rdna ? 1495 : 1323, s.rdna ? 20 : 9);
    props += format("unique_id %llu\nnum_xcc %d\nmax_engine_clk_ccompute %d\n", (unsigned long long)uid, xcc,
                    h.cpu_mhz);
    b.file(nd + "/properties", props);
    b.file(nd + "/name", kfd_gpu_name(p) + "\n");
    b.file(nd + "/gpu_id", format("%u\n", kfd_gpu_id(d)));
    b.file(nd + "/mem_banks/0/properties",
           format("heap_type 1\nsize_in_bytes %llu\nflags 0\nwidth %d\nmem_clk_max %d\n",
                  (unsigned long long)p.vram_bytes, p.memory_bus_width > 0 ? p.memory_bus_width : 256, mem_mhz(p)));
    const int bw = pcie_mbps(p.pcie_gen, p.pcie_width);
    b.file(nd + "/io_links/0/properties",
           format("type 2\nversion_major 0\nversion_minor 0\nnode_from %d\nnode_to 0\nweight 20\nmin_latency 0\n"
                  "max_latency 0\nmin_bandwidth 312\nmax_bandwidth %d\nrecommended_transfer_size 0\n"
                  "recommended_sdma_engine_id_mask 1\nflags 1\n",
                  node, bw));
    b.file(n0 + format("/io_links/%zu/properties", i),
           format("type 2\nversion_major 0\nversion_minor 0\nnode_from 0\nnode_to %d\nweight 20\nmin_latency 0\n"
                  "max_latency 0\nmin_bandwidth 312\nmax_bandwidth %d\nrecommended_transfer_size 0\n"
                  "recommended_sdma_engine_id_mask 1\nflags 3\n",
                  node, bw));
    b.dir(nd + "/caches");
    b.dir(nd + "/p2p_links");
    b.dir(nd + "/perf");
  }
}

// ---------------------------------------------------------------------------
// Intel (i915 / xe)
// ---------------------------------------------------------------------------
void gen_intel_device(Builder& b, const Dev& v) {
  const GpuProfile& p = *v.p;
  const int fmin = 300, fbase = base_mhz(p), fmax = boost_mhz(p);
  if (v.driver == "i915") {
    const std::string cd = v.dpath + format("/drm/card%d", v.d->drm_card);
    b.file(cd + "/gt_act_freq_mhz", "0\n");
    b.file(cd + "/gt_cur_freq_mhz", format("%d\n", fmin));
    b.file(cd + "/gt_boost_freq_mhz", format("%d\n", fmax), 0644);
    b.file(cd + "/gt_max_freq_mhz", format("%d\n", fmax), 0644);
    b.file(cd + "/gt_min_freq_mhz", format("%d\n", fmin), 0644);
    b.file(cd + "/gt_RP0_freq_mhz", format("%d\n", fmax));
    b.file(cd + "/gt_RP1_freq_mhz", format("%d\n", fbase));
    b.file(cd + "/gt_RPn_freq_mhz", format("%d\n", fmin));
  } else {
    const std::string fd = v.dpath + "/tile0/gt0/freq0";
    b.file(fd + "/act_freq", "0\n");
    b.file(fd + "/cur_freq", format("%d\n", fmin));
    b.file(fd + "/max_freq", format("%d\n", fmax), 0644);
    b.file(fd + "/min_freq", format("%d\n", fmin), 0644);
    b.file(fd + "/rp0_freq", format("%d\n", fmax));
    b.file(fd + "/rpe_freq", format("%d\n", fbase));
    b.file(fd + "/rpn_freq", format("%d\n", fmin));
    b.file(v.dpath + "/tile0/gt0/gtidle/name", "gt0-rc\n");
    b.file(v.dpath + "/tile0/gt0/gtidle/idle_status", "gt-c0\n");
    b.file(v.dpath + "/tile0/physical_vram_size_bytes", format("0x%llx\n", (unsigned long long)p.vram_bytes));
  }
  const std::string hd = gen_hwmon_base(b, v, v.driver.c_str());
  const long tdp_uw = (long)(p.tdp_watts > 0 ? p.tdp_watts : 150) * 1000000L;
  b.file(hd + "/power1_max", format("%ld\n", tdp_uw), 0644);
  b.file(hd + "/power1_rated_max", format("%ld\n", tdp_uw));
  b.file(hd + "/power1_max_interval", "1000\n", 0644);
  b.file(hd + "/energy1_input", "0\n");
  b.file(hd + "/in0_input", "700\n");
}

// ---------------------------------------------------------------------------
// Modules noyau (/sys/module/<m>, /proc/modules)
// ---------------------------------------------------------------------------
struct ModSpec {
  const char* name;
  const char* line;  // ligne /proc/modules
  int refcnt;
  std::vector<std::string> holders;
};

void gen_modules(Builder& b, const Host& h, bool nv, bool amd, std::set<std::string> intel_drivers) {
  std::vector<ModSpec> mods;
  if (nv) {
    mods.push_back({"nvidia_uvm", "nvidia_uvm 2076672 0 - Live 0x0000000000000000 (OE)", 0, {}});
    mods.push_back({"nvidia_drm", "nvidia_drm 135168 0 - Live 0x0000000000000000 (OE)", 0, {}});
    mods.push_back({"nvidia_modeset", "nvidia_modeset 1638400 1 nvidia_drm, Live 0x0000000000000000 (OE)", 1,
                    {"nvidia_drm"}});
    mods.push_back({"nvidia", "nvidia 104071168 2 nvidia_uvm,nvidia_modeset, Live 0x0000000000000000 (OE)", 2,
                    {"nvidia_modeset", "nvidia_uvm"}});
  }
  if (amd) mods.push_back({"amdgpu", "amdgpu 19828736 0 - Live 0x0000000000000000", 0, {}});
  if (intel_drivers.count("i915")) mods.push_back({"i915", "i915 4558848 0 - Live 0x0000000000000000", 0, {}});
  if (intel_drivers.count("xe")) mods.push_back({"xe", "xe 3092480 0 - Live 0x0000000000000000", 0, {}});

  std::string extra;
  for (auto& m : mods) {
    if (h.real_modules.count(m.name)) continue;  // module réellement chargé : on n'y touche pas
    const std::string md = std::string("/sys/module/") + m.name;
    b.file(md + "/initstate", "live\n");
    b.file(md + "/refcnt", format("%d\n", m.refcnt));
    unsigned long size = 0;
    sscanf(m.line + strlen(m.name), " %lu", &size);
    b.file(md + "/coresize", format("%lu\n", size));
    b.dir(md + "/holders");
    for (auto& hd : m.holders) b.link(md + "/holders/" + hd, "../../" + hd);
    b.dir(md + "/parameters");
    if (std::string(m.name).rfind("nvidia", 0) == 0) {
      b.file(md + "/taint", "OE\n");
      if (std::string(m.name) == "nvidia" || std::string(m.name) == "nvidia_uvm" ||
          std::string(m.name) == "nvidia_modeset")
        b.file(md + "/version", emu_config().nvidia_driver_version + "\n");
      if (std::string(m.name) == "nvidia_drm") {
        b.file(md + "/parameters/modeset", "Y\n");
        b.file(md + "/parameters/fbdev", "Y\n");
      }
    } else {
      b.file(md + "/taint", "\n");
    }
    extra += std::string(m.line) + "\n";
  }
  if (!extra.empty()) b.dynamic("/proc/modules", extra, Dynamic::ProcModules, -1);
}

}  // namespace

// ===========================================================================
// API
// ===========================================================================
const char* driver_name_for(int device_index) {
  const auto& devs = emu_devices();
  if (device_index < 0 || device_index >= (int)devs.size()) return "";
  const GpuProfile& p = *devs[(size_t)device_index].profile;
  switch (p.vendor) {
    case Vendor::NVIDIA: return "nvidia";
    case Vendor::AMD: return "amdgpu";
    case Vendor::INTEL: return intel_driver(p) == "xe" ? "xe" : "i915";
  }
  return "";
}

// ---------------------------------------------------------------------------
// Vrais GPU masqués (GPUEMU_HOST_GPUS=hide, par défaut)
// ---------------------------------------------------------------------------
// Les nœuds de rendu DRM (calcul, VA-API, EGL...) et les fiches PCI des vrais GPU
// disparaissent : le processus ne voit que les GPU émulés, comme sur une machine qui
// ne posséderait qu'eux (CUDA, NVML, OpenCL et Vulkan les masquent déjà). Les nœuds
// d'affichage (cardN) restent visibles : le compositeur et les outils KMS (capture
// d'écran) en ont besoin, et ils ne donnent accès à aucun moyen de calcul.
// Appelé après la génération des GPU émulés : un chemin déjà émulé (ex. renderD128
// repris par un GPU émulé) n'est pas masqué.
void gen_hide_host(Builder& b) {
  for (auto& n : rawio::list_dir("/dev/dri")) {
    int k;
    if (sscanf(n.c_str(), "renderD%d", &k) == 1) b.hidden("/dev/dri/" + n);
  }
  for (auto& n : rawio::list_dir("/dev/dri/by-path"))
    if (n.size() > 7 && n.compare(n.size() - 7, 7, "-render") == 0) b.hidden("/dev/dri/by-path/" + n);
  for (auto& n : rawio::list_dir("/sys/class/drm")) {
    int k;
    if (sscanf(n.c_str(), "renderD%d", &k) != 1) continue;
    b.hidden("/sys/class/drm/" + n);
    b.hidden(format("/sys/dev/char/226:%d", k));
  }
  // Fiches PCI des contrôleurs d'affichage (classe 0x03xxxx) et liens de leur pilote
  for (auto& n : rawio::list_dir("/sys/bus/pci/devices")) {
    const std::string dev = "/sys/bus/pci/devices/" + n;
    std::string cls;
    if (b.has(dev) || !rawio::read_file((dev + "/class").c_str(), cls) || cls.compare(0, 4, "0x03") != 0) continue;
    b.hidden(dev);
    char drv[256];
    long l = syscall(SYS_readlinkat, AT_FDCWD, (dev + "/driver").c_str(), drv, sizeof drv - 1);
    if (l > 0) {
      drv[l] = 0;
      const char* name = strrchr(drv, '/');
      name = name ? name + 1 : drv;
      if (*name) b.hidden(std::string("/sys/bus/pci/drivers/") + name + "/" + n);
    }
  }
  // NVIDIA propriétaire : /dev/nvidiaN et /proc/driver/nvidia/gpus/<bdf> réels
  for (auto& n : rawio::list_dir("/dev")) {
    if (n.size() > 6 && n.compare(0, 6, "nvidia") == 0 && n.find_first_not_of("0123456789", 6) == std::string::npos)
      b.hidden("/dev/" + n);
  }
  for (auto& n : rawio::list_dir("/proc/driver/nvidia/gpus")) b.hidden("/proc/driver/nvidia/gpus/" + n);
}

bool build_tree(Tree& out, std::string* err) {
  const auto& devs = emu_devices();
  if (devs.empty()) {
    if (err) *err = "aucun GPU émulé (GPUEMU_GPUS vide)";
    return false;
  }
  const Host h = probe_host();
  Builder b;
  AddrAlloc alloc;

  std::vector<Dev> ctx(devs.size());
  int next_hwmon = 0;
  bool any_nv = false, any_amd = false;
  std::set<std::string> intel_drivers;
  for (size_t i = 0; i < devs.size(); i++) {
    Dev& v = ctx[i];
    v.d = &devs[i];
    v.p = devs[i].profile;
    v.bdf = devs[i].pci_bus_id;
    v.dpath = std::string(kPciRoot) + "/" + v.bdf;
    v.driver = driver_of(*v.p);
    v.irq = 200 + (int)i;
    v.iommu_group = h.iommu_next >= 0 ? h.iommu_next + (int)i : -1;
    if (v.p->vendor != Vendor::NVIDIA) {
      while (h.hwmon_used.count(next_hwmon)) next_hwmon++;
      v.hwmon = next_hwmon++;
    }
    v.bars = make_bars(*v.p, alloc);
    any_nv |= v.p->vendor == Vendor::NVIDIA;
    any_amd |= v.p->vendor == Vendor::AMD;
    if (v.p->vendor == Vendor::INTEL) intel_drivers.insert(v.driver);
  }

  std::vector<const Dev*> amd;
  for (auto& v : ctx) {
    gen_pci(b, v, h);
    gen_drm(b, v);
    switch (v.p->vendor) {
      case Vendor::NVIDIA: gen_nvidia_device(b, v); break;
      case Vendor::AMD:
        gen_amd_device(b, v, h);
        amd.push_back(&v);
        break;
      case Vendor::INTEL: gen_intel_device(b, v); break;
    }
  }
  if (any_nv) gen_nvidia_global(b, h);
  if (any_amd) {
    // Nœuds KFD dans l'ordre de kfd_node
    std::sort(amd.begin(), amd.end(), [](const Dev* a, const Dev* c) { return a->d->kfd_node < c->d->kfd_node; });
    gen_kfd(b, h, amd);
  }
  gen_modules(b, h, any_nv, any_amd, intel_drivers);
  if (emu_config().hide_host_gpus) gen_hide_host(b);

  b.finish(out);

  // Garde-fou : tout nœud non-répertoire doit être couvert par le filtre rapide
  // du preload, sinon il serait invisible.
  for (auto& n : out.nodes)
    if (n.type != NodeType::Dir && !path_maybe_concerned(n.path.c_str())) {
      if (err) *err = "chemin émulé hors des préfixes surveillés : " + n.path;
      GE_ERROR("fakefs", "chemin émulé hors des préfixes surveillés : %s", n.path.c_str());
      return false;
    }
  return true;
}

}  // namespace gpuemu::fakefs
