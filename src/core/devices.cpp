#include "gpuemu/devices.h"

#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <set>

#include "gpuemu/common.h"

namespace gpuemu {

namespace {

// Liste un répertoire via des appels système bruts : ce code s'exécute aussi
// à l'intérieur de la bibliothèque LD_PRELOAD qui intercepte opendir/readdir.
std::vector<std::string> raw_list_dir(const char* path) {
  std::vector<std::string> out;
  int fd = (int)syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) return out;
  alignas(8) char buf[8192];
  while (true) {
    long n = syscall(SYS_getdents64, fd, buf, sizeof buf);
    if (n <= 0) break;
    for (long off = 0; off < n;) {
      struct linux_dirent64 {
        uint64_t d_ino;
        int64_t d_off;
        unsigned short d_reclen;
        unsigned char d_type;
        char d_name[];
      };
      auto* d = (linux_dirent64*)(buf + off);
      if (strcmp(d->d_name, ".") && strcmp(d->d_name, "..")) out.emplace_back(d->d_name);
      off += d->d_reclen;
    }
  }
  syscall(SYS_close, fd);
  return out;
}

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

std::string read_config_value(const std::string& key) {
  std::string txt;
  if (!read_file(config_dir() + "/config", txt)) return "";
  size_t pos = 0;
  while (pos < txt.size()) {
    size_t e = txt.find('\n', pos);
    if (e == std::string::npos) e = txt.size();
    std::string line = str_trim(txt.substr(pos, e - pos));
    pos = e + 1;
    if (line.empty() || line[0] == '#') continue;
    size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    if (str_trim(line.substr(0, eq)) == key) return str_trim(line.substr(eq + 1));
  }
  return "";
}

struct State {
  EmuConfig cfg;
  std::vector<EmuDevice> devices;
};

State* build_state() {
  auto* st = new State();
  EmuConfig& c = st->cfg;

  if (env_long("GPUEMU_DISABLE", 0) != 0) return st;

  std::string spec = env_str("GPUEMU_GPUS");
  if (spec.empty()) {
    std::string one = env_str("GPUEMU_GPU");
    if (!one.empty()) {
      long n = env_long("GPUEMU_COUNT", 1);
      spec = one + (n > 1 ? ":" + std::to_string(n) : "");
    }
  }
  if (spec.empty() && env_long("GPUEMU_IGNORE_CONFIG", 0) == 0) spec = read_config_value("gpus");
  c.gpus_spec = spec;
  c.worker_threads = (int)env_long("GPUEMU_THREADS", 0);
  if (c.worker_threads == 0) {
    std::string t = read_config_value("threads");
    if (!t.empty()) c.worker_threads = atoi(t.c_str());
  }
  {
    std::string hg = env_str("GPUEMU_HOST_GPUS");
    if (hg.empty() && env_long("GPUEMU_IGNORE_CONFIG", 0) == 0) hg = read_config_value("host_gpus");
    if (hg == "show") c.hide_host_gpus = false;
    else if (!hg.empty() && hg != "hide") GE_WARN("config", "GPUEMU_HOST_GPUS=%s inconnu (hide|show) : hide", hg.c_str());
  }
  c.nvidia_driver_version = env_str("GPUEMU_NVIDIA_DRIVER", c.nvidia_driver_version);
  c.cuda_driver_version = (int)env_long("GPUEMU_CUDA_DRIVER_VERSION", c.cuda_driver_version);

  std::vector<const GpuProfile*> profs;
  std::string err;
  if (!spec.empty() && !parse_gpu_spec(spec, profs, &err)) {
    c.errors.push_back(err);
    GE_ERROR("config", "%s", err.c_str());
  }
  if (profs.empty()) return st;

  // Bus PCI déjà occupés par du vrai matériel : on les évite.
  std::set<int> used_bus;
  for (auto& n : raw_list_dir("/sys/bus/pci/devices")) {
    unsigned dom = 0, bus = 0, dev = 0, fn = 0;
    if (sscanf(n.c_str(), "%x:%x:%x.%x", &dom, &bus, &dev, &fn) == 4 && dom == 0) used_bus.insert((int)bus);
  }
  std::set<int> used_card, used_render;
  for (auto& n : raw_list_dir("/sys/class/drm")) {
    int k;
    if (sscanf(n.c_str(), "card%d", &k) == 1 && n.find('-') == std::string::npos) used_card.insert(k);
    // Nœuds de rendu réels masqués : les GPU émulés prennent leur place (renderD128...).
    if (sscanf(n.c_str(), "renderD%d", &k) == 1 && !c.hide_host_gpus) used_render.insert(k);
  }

  int next_bus = 1, next_card = 0, next_render = 128;
  int vidx[3] = {0, 0, 0};
  for (size_t i = 0; i < profs.size(); i++) {
    EmuDevice d;
    d.index = (int)i;
    d.profile = profs[i];
    d.vendor_index = vidx[(int)d.profile->vendor]++;
    d.vram_bytes = d.profile->vram_bytes;

    uint64_t h1 = mix(fnv1a("gpuemu|" + d.profile->id + "|" + std::to_string(i)));
    uint64_t h2 = mix(h1 ^ 0x5bd1e995ull);
    memcpy(d.uuid, &h1, 8);
    memcpy(d.uuid + 8, &h2, 8);
    d.uuid[6] = (uint8_t)((d.uuid[6] & 0x0f) | 0x40);  // UUID v4
    d.uuid[8] = (uint8_t)((d.uuid[8] & 0x3f) | 0x80);
    char u[64];
    snprintf(u, sizeof u, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", d.uuid[0], d.uuid[1],
             d.uuid[2], d.uuid[3], d.uuid[4], d.uuid[5], d.uuid[6], d.uuid[7], d.uuid[8], d.uuid[9], d.uuid[10],
             d.uuid[11], d.uuid[12], d.uuid[13], d.uuid[14], d.uuid[15]);
    d.uuid_plain = u;
    d.uuid_str = "GPU-" + d.uuid_plain;
    d.serial = format("%013llu", (unsigned long long)(h2 % 10000000000000ull));

    while (used_bus.count(next_bus)) next_bus++;
    d.pci_domain = 0;
    d.pci_bus = next_bus++;
    d.pci_dev = 0;
    d.pci_func = 0;
    d.pci_bus_id = format("%04x:%02x:%02x.%x", d.pci_domain, d.pci_bus, d.pci_dev, d.pci_func);
    d.pci_bus_id_nvml = format("%08X:%02X:%02X.%X", d.pci_domain, d.pci_bus, d.pci_dev, d.pci_func);
    d.pci_bus_id_cuda = format("%04X:%02X:%02X.%X", d.pci_domain, d.pci_bus, d.pci_dev, d.pci_func);

    while (used_card.count(next_card)) next_card++;
    d.drm_card = next_card++;
    while (used_render.count(next_render)) next_render++;
    d.drm_render = next_render++;
    d.minor = d.vendor_index;
    d.kfd_node = d.profile->vendor == Vendor::AMD ? 1 + d.vendor_index : 0;
    st->devices.push_back(std::move(d));
  }
  return st;
}

State& state() {
  static State* s = build_state();
  return *s;
}

}  // namespace

bool parse_gpu_spec(const std::string& spec, std::vector<const GpuProfile*>& out, std::string* err) {
  const ProfileDB& db = ProfileDB::instance();
  size_t pos = 0;
  while (pos <= spec.size()) {
    size_t e = spec.find(',', pos);
    if (e == std::string::npos) e = spec.size();
    std::string item = str_trim(spec.substr(pos, e - pos));
    pos = e + 1;
    if (item.empty()) {
      if (e >= spec.size()) break;
      continue;
    }
    int count = 1;
    size_t colon = item.rfind(':');
    if (colon == std::string::npos) colon = item.rfind('*');
    if (colon != std::string::npos) {
      count = atoi(item.substr(colon + 1).c_str());
      item = str_trim(item.substr(0, colon));
      if (count < 1 || count > 64) {
        if (err) *err = "nombre d'exemplaires invalide pour « " + item + " »";
        return false;
      }
    }
    const GpuProfile* p = db.find(item);
    if (!p) {
      if (err) *err = "modèle de GPU inconnu : « " + item + " » (voir « gpuemu list »)";
      return false;
    }
    for (int i = 0; i < count; i++) out.push_back(p);
    if (e >= spec.size()) break;
  }
  if (out.size() > 64) {
    if (err) *err = "64 GPU émulés au maximum";
    return false;
  }
  return true;
}

const EmuConfig& emu_config() { return state().cfg; }
const std::vector<EmuDevice>& emu_devices() { return state().devices; }
bool emu_enabled() { return !state().devices.empty(); }

std::vector<const EmuDevice*> emu_devices_of(Vendor v) {
  std::vector<const EmuDevice*> r;
  for (auto& d : state().devices)
    if (d.vendor() == v) r.push_back(&d);
  return r;
}

}  // namespace gpuemu
