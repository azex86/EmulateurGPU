// gpuemu — rocm-smi émulé
//
// Reproduit la sortie de l'outil « ROCm System Management Interface » (ROCm 6/7)
// pour les GPU AMD émulés : tableau concis par défaut et principales options
// (--showproductname, --showmeminfo, --showuse, --showtemp, --showpower, --showbus,
// --showuniqueid, --showdriverversion, -i, --showpids, -c, ...), avec sortie
// --json ou --csv. Les valeurs dynamiques (activité, mémoire, températures,
// puissance) proviennent de l'état partagé gpuemu (/dev/shm).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gpuemu/common.h"
#include "smi_common.h"

using namespace gpuemu;
using namespace gpuemu::smi;

namespace {

constexpr size_t kAppWidth = 90;
const char* kHeader = " ROCm System Management Interface ";
const char* kFooter = " End of ROCm SMI Log ";

struct Field {
  std::string key, value, sep = " ";  // texte : « GPU[i]\t\t: key:<sep>value »
};
struct Section {
  std::string title;
  std::map<int, std::vector<Field>> per_gpu;  // index AMD -> champs
  std::vector<Field> system;                  // champs « système » (pilote...)
  std::vector<std::string> raw;               // lignes brutes (ex. tableau des processus)
};

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char b[512];
  va_list ap;
  va_start(ap, f);
  vsnprintf(b, sizeof b, f, ap);
  va_end(ap);
  return b;
}

std::string hex4(unsigned v) { return fmt("0x%04x", v); }

// --- Sections -------------------------------------------------------------------
Section sec_id(const std::vector<AmdGpu>& gs) {
  Section s{"ID"};
  for (auto& g : gs) {
    auto& f = s.per_gpu[g.index];
    f.push_back({"Device Name", g.prof->name, " \t\t"});
    f.push_back({"Device ID", hex4(g.prof->pci_device), " \t\t"});
    f.push_back({"Device Rev", fmt("0x%02x", g.prof->pci_revision), " \t\t"});
    f.push_back({"Subsystem ID", hex4(g.prof->pci_subsys_device), " \t"});
    f.push_back({"GUID", std::to_string(g.gpu_id), " \t\t"});
  }
  return s;
}

Section sec_product(const std::vector<AmdGpu>& gs) {
  Section s{"Product Info"};
  for (auto& g : gs) {
    auto& f = s.per_gpu[g.index];
    f.push_back({"Card Series", g.prof->name, " \t\t"});
    f.push_back({"Card Model", hex4(g.prof->pci_device), " \t\t"});
    f.push_back({"Card Vendor", "Advanced Micro Devices, Inc. [AMD/ATI]", " \t\t"});
    f.push_back({"Card SKU", g.sku, " \t\t"});
    f.push_back({"Subsystem ID", hex4(g.prof->pci_subsys_device), " \t"});
    f.push_back({"Device Rev", fmt("0x%02x", g.prof->pci_revision), " \t\t"});
    f.push_back({"Node ID", std::to_string(g.node_id), " \t\t"});
    f.push_back({"GUID", std::to_string(g.gpu_id), " \t\t"});
    f.push_back({"GFX Version", g.gfx, " \t\t"});
  }
  return s;
}

Section sec_meminfo(const std::vector<AmdGpu>& gs, const std::vector<std::string>& types) {
  Section s{"Memory Usage (Bytes)"};
  for (auto& g : gs) {
    auto& f = s.per_gpu[g.index];
    for (auto& t : types) {
      if (t == "vram") {
        f.push_back({"VRAM Total Memory (B)", std::to_string(g.vram_total)});
        f.push_back({"VRAM Total Used Memory (B)", std::to_string(g.vram_used)});
      } else if (t == "vis_vram") {
        uint64_t bar = g.prof->bar1_bytes > g.vram_total ? g.vram_total : g.vram_total;  // grand BAR
        f.push_back({"VIS_VRAM Total Memory (B)", std::to_string(bar)});
        f.push_back({"VIS_VRAM Total Used Memory (B)", std::to_string(g.vram_used)});
      } else if (t == "gtt") {
        f.push_back({"GTT Total Memory (B)", std::to_string(64ull << 30)});
        f.push_back({"GTT Total Used Memory (B)", std::to_string(11788288ull + g.index * 4096ull)});
      }
    }
  }
  return s;
}

Section sec_use(const std::vector<AmdGpu>& gs) {
  Section s{"% time GPU is busy"};
  for (auto& g : gs) s.per_gpu[g.index].push_back({"GPU use (%)", std::to_string(g.util)});
  return s;
}

Section sec_memuse(const std::vector<AmdGpu>& gs) {
  Section s{"Current Memory Use"};
  for (auto& g : gs) {
    auto& f = s.per_gpu[g.index];
    int pct = g.vram_total ? (int)std::lround(100.0 * (double)g.vram_used / (double)g.vram_total) : 0;
    f.push_back({"GPU Memory Allocated (VRAM%)", std::to_string(pct)});
    f.push_back({"GPU Memory Read/Write Activity (%)", std::to_string(g.mem_activity)});
  }
  return s;
}

Section sec_temp(const std::vector<AmdGpu>& gs) {
  Section s{"Temperature"};
  for (auto& g : gs) {
    auto& f = s.per_gpu[g.index];
    f.push_back({"Temperature (Sensor edge) (C)", g.cdna ? "N/A" : fmt("%.1f", g.temp_edge)});
    f.push_back({"Temperature (Sensor junction) (C)", fmt("%.1f", g.temp_junction)});
    f.push_back({"Temperature (Sensor memory) (C)", fmt("%.1f", g.temp_mem)});
  }
  return s;
}

Section sec_power(const std::vector<AmdGpu>& gs) {
  Section s{"Power Consumption"};
  for (auto& g : gs)
    s.per_gpu[g.index].push_back({g.cdna ? "Current Socket Graphics Package Power (W)" : "Average Graphics Package Power (W)",
                                  fmt("%.1f", g.power)});
  return s;
}

Section sec_maxpower(const std::vector<AmdGpu>& gs) {
  Section s{"Power Cap"};
  for (auto& g : gs) s.per_gpu[g.index].push_back({"Max Graphics Package Power (W)", fmt("%.1f", g.power_cap)});
  return s;
}

Section sec_bus(const std::vector<AmdGpu>& gs) {
  Section s{"PCI Bus ID"};
  for (auto& g : gs) s.per_gpu[g.index].push_back({"PCI Bus", g.emu->pci_bus_id});
  return s;
}

Section sec_uniqueid(const std::vector<AmdGpu>& gs) {
  Section s{"Unique ID"};
  for (auto& g : gs) s.per_gpu[g.index].push_back({"Unique ID", g.unique_id});
  return s;
}

Section sec_serial(const std::vector<AmdGpu>& gs) {
  Section s{"Serial Number"};
  for (auto& g : gs) s.per_gpu[g.index].push_back({"Serial Number", g.emu->serial});
  return s;
}

Section sec_vbios(const std::vector<AmdGpu>& gs) {
  Section s{"VBIOS"};
  for (auto& g : gs) s.per_gpu[g.index].push_back({"VBIOS version", g.prof->vbios_version});
  return s;
}

Section sec_fan(const std::vector<AmdGpu>& gs) {
  Section s{"Fan RPM"};
  for (auto& g : gs) {
    auto& f = s.per_gpu[g.index];
    if (g.prof->num_fans == 0) {
      f.push_back({"Fan Level", "Not supported"});
    } else {
      int lvl = (int)std::lround(g.fan_pct * 255.0 / 100.0);
      f.push_back({"Fan Level", fmt("%d (%d%%)", lvl, (int)g.fan_pct)});
      f.push_back({"Fan RPM", std::to_string(g.fan_rpm)});
    }
  }
  return s;
}

Section sec_clocks(const std::vector<AmdGpu>& gs) {
  Section s{"Current clock frequencies"};
  for (auto& g : gs) {
    auto& f = s.per_gpu[g.index];
    f.push_back({"fclk clock level", fmt("0: (%dMhz)", g.fclk)});
    f.push_back({"mclk clock level", fmt("%d: (%dMhz)", g.util > 0 ? (g.cdna ? 3 : 2) : 0, g.mclk)});
    f.push_back({"sclk clock level", fmt("%d: (%dMhz)", g.util > 0 ? 2 : 1, g.sclk)});
    f.push_back({"socclk clock level", fmt("0: (%dMhz)", g.socclk)});
  }
  return s;
}

Section sec_driver() {
  Section s{"Version of System Component"};
  s.system.push_back({"Driver version", emu_config().amdgpu_driver_version});
  return s;
}

Section sec_pids() {
  Section s{"KFD Processes"};
  auto ps = amd_processes();
  if (ps.empty()) {
    s.raw.push_back("No KFD PIDs currently running");
    return s;
  }
  s.raw.push_back("KFD process information:");
  s.raw.push_back("PID\tPROCESS NAME\tGPU(s)\tVRAM USED\tSDMA USED\tCU OCCUPANCY");
  for (auto& p : ps)
    s.raw.push_back(fmt("%d\t%-12s\t%-6zu\t%-9llu\t%-9d\t%d", p.pid, p.name.substr(0, 15).c_str(), p.gpus.size(),
                        (unsigned long long)p.vram, 0, 0));
  return s;
}

// --- Rendus ---------------------------------------------------------------------
void print_sections(const std::vector<Section>& secs, size_t width) {
  for (auto& s : secs) {
    printf("%s\n", center(" " + s.title + " ", width, '=').c_str());
    for (auto& [gpu, fields] : s.per_gpu)
      for (auto& f : fields) printf("GPU[%d]\t\t: %s:%s%s\n", gpu, f.key.c_str(), f.sep.c_str(), f.value.c_str());
    for (auto& f : s.system) printf("%s: %s\n", f.key.c_str(), f.value.c_str());
    for (auto& l : s.raw) printf("%s\n", l.c_str());
    printf("%s\n", std::string(width, '=').c_str());
  }
}

void print_json(const std::vector<Section>& secs, const std::vector<AmdGpu>& gs) {
  std::map<int, std::vector<std::pair<std::string, std::string>>> cards;
  std::vector<std::pair<std::string, std::string>> sys;
  for (auto& s : secs) {
    for (auto& [gpu, fields] : s.per_gpu)
      for (auto& f : fields) cards[gpu].push_back({f.key, f.value});
    for (auto& f : s.system) sys.push_back({f.key, f.value});
  }
  std::string out = "{";
  bool first = true;
  for (auto& [gpu, kv] : cards) {
    out += (first ? "" : ", ") + fmt("\"card%d\": {", gpu);
    first = false;
    for (size_t i = 0; i < kv.size(); i++)
      out += (i ? ", " : "") + ("\"" + json_escape(kv[i].first) + "\": \"" + json_escape(kv[i].second) + "\"");
    out += "}";
  }
  if (!sys.empty()) {
    out += first ? "" : ", ";
    out += "\"system\": {";
    for (size_t i = 0; i < sys.size(); i++)
      out += (i ? ", " : "") + ("\"" + json_escape(sys[i].first) + "\": \"" + json_escape(sys[i].second) + "\"");
    out += "}";
  }
  out += "}";
  printf("%s\n", out.c_str());
}

void print_csv(const std::vector<Section>& secs) {
  std::map<int, std::vector<std::pair<std::string, std::string>>> cards;
  std::vector<std::pair<std::string, std::string>> sys;
  for (auto& s : secs) {
    for (auto& [gpu, fields] : s.per_gpu)
      for (auto& f : fields) cards[gpu].push_back({f.key, f.value});
    for (auto& f : s.system) sys.push_back({f.key, f.value});
  }
  auto q = [](const std::string& v) { return v.find(',') != std::string::npos ? "\"" + v + "\"" : v; };
  if (!cards.empty()) {
    std::string h = "device";
    for (auto& kv : cards.begin()->second) h += "," + q(kv.first);
    printf("%s\n", h.c_str());
    for (auto& [gpu, kv] : cards) {
      std::string l = fmt("card%d", gpu);
      for (auto& x : kv) l += "," + q(x.second);
      printf("%s\n", l.c_str());
    }
  }
  if (!sys.empty()) {
    std::string h = "name", l = "system";
    for (auto& kv : sys) {
      h += "," + q(kv.first);
      l += "," + q(kv.second);
    }
    printf("%s\n%s\n", h.c_str(), l.c_str());
  }
}

// Tableau concis (sortie par défaut)
struct Concise {
  std::vector<std::string> header, sub;
  std::vector<std::vector<std::string>> rows;
  std::vector<size_t> widths;
};
Concise build_concise(const std::vector<AmdGpu>& gs) {
  Concise c;
  // Comme rocm-smi : le capteur affiché est choisi d'après le premier GPU
  // (Instinct : pas de capteur « edge » -> « Junction », puissance « Socket »).
  bool all_cdna = !gs.empty() && gs[0].cdna;
  c.header = {"Device", "Node", "IDs", "Temp", "Power", "Partitions", "SCLK", "MCLK", "Fan", "Perf", "PwrCap", "VRAM%", "GPU%"};
  c.sub = {"", "", "(DID,     GUID)", all_cdna ? "(Junction)" : "(Edge)", all_cdna ? "(Socket)" : "(Avg)",
           "(Mem, Compute, ID)", "", "", "", "", "", "", ""};
  for (auto& g : gs) {
    int vram_pct = g.vram_total ? (int)std::lround(100.0 * (double)g.vram_used / (double)g.vram_total) : 0;
    c.rows.push_back({std::to_string(g.index), std::to_string(g.node_id),
                      fmt("0x%04x, %7d", g.prof->pci_device, g.gpu_id),
                      fmt("%.1f°C", (all_cdna || g.cdna) ? g.temp_junction : g.temp_edge),
                      fmt("%.1fW", g.power), g.cdna && g.gfx == "gfx942" ? "NPS1, SPX, 0" : "N/A, N/A, 0",
                      fmt("%dMhz", g.sclk), fmt("%dMhz", g.mclk),
                      g.prof->num_fans == 0 ? "0%" : fmt("%.1f%%", g.fan_pct), "auto", fmt("%.1fW", g.power_cap),
                      fmt("%d%%", vram_pct), fmt("%d%%", g.util)});
  }
  c.widths.assign(c.header.size(), 0);
  for (size_t i = 0; i < c.header.size(); i++) {
    c.widths[i] = std::max(utf8_len(c.header[i]), utf8_len(c.sub[i])) + 2;
    for (auto& r : c.rows) c.widths[i] = std::max(c.widths[i], utf8_len(r[i]) + 2);
  }
  return c;
}
size_t concise_width(const Concise& c) {
  size_t w = 0;
  for (size_t x : c.widths) w += x;
  return w;
}
void print_concise(const Concise& c, size_t width) {
  printf("%s\n", center(" Concise Info ", width, '=').c_str());
  auto line = [&](const std::vector<std::string>& v) {
    std::string l;
    for (size_t i = 0; i < v.size(); i++) l += ljust(v[i], c.widths[i]);
    while (!l.empty() && l.back() == ' ') l.pop_back();
    printf("%s\n", l.c_str());
  };
  line(c.header);
  line(c.sub);
  printf("%s\n", std::string(width, '=').c_str());
  for (auto& r : c.rows) line(r);
  printf("%s\n", std::string(width, '=').c_str());
}

void usage() {
  printf(
      "usage: rocm-smi [-h] [-V] [-d DEVICE [DEVICE ...]] [-i] [-v] [-u] [-b] [-c] [-f] [-P] [-M] [-t] [-a]\n"
      "                [--showproductname] [--showmeminfo TYPE [TYPE ...]] [--showuse] [--showmemuse]\n"
      "                [--showtemp] [--showpower] [--showmaxpower] [--showbus] [--showuniqueid] [--showserial]\n"
      "                [--showvbios] [--showfan] [--showclocks] [--showdriverversion] [--showpids] [--json] [--csv]\n\n"
      "AMD ROCm System Management Interface (émulation gpuemu)\n");
}

}  // namespace

int main(int argc, char** argv) {
  bool json = false, csv = false, any = false;
  std::vector<std::string> show;
  std::vector<std::string> memtypes;
  std::set<int> select;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto add = [&](const char* s) {
      show.push_back(s);
      any = true;
    };
    if (a == "-h" || a == "--help") {
      usage();
      return 0;
    } else if (a == "--json") {
      json = true;
    } else if (a == "--csv") {
      csv = true;
    } else if (a == "-d" || a == "--device") {
      while (i + 1 < argc && argv[i + 1][0] != '-') select.insert(atoi(argv[++i]));
    } else if (a == "-i" || a == "--showid") {
      add("id");
    } else if (a == "--showproductname") {
      add("product");
    } else if (a == "--showmeminfo") {
      while (i + 1 < argc && argv[i + 1][0] != '-') {
        std::string t = str_lower(argv[++i]);
        if (t == "all") memtypes.insert(memtypes.end(), {"vram", "vis_vram", "gtt"});
        else memtypes.push_back(t);
      }
      if (memtypes.empty()) memtypes.push_back("vram");
      add("meminfo");
    } else if (a == "-u" || a == "--showuse") {
      add("use");
    } else if (a == "--showmemuse") {
      add("memuse");
    } else if (a == "-t" || a == "--showtemp") {
      add("temp");
    } else if (a == "-P" || a == "--showpower") {
      add("power");
    } else if (a == "-M" || a == "--showmaxpower") {
      add("maxpower");
    } else if (a == "-b" || a == "--showbus" || a == "--showbw") {
      add("bus");
    } else if (a == "--showuniqueid") {
      add("uniqueid");
    } else if (a == "--showserial") {
      add("serial");
    } else if (a == "-v" || a == "--showvbios") {
      add("vbios");
    } else if (a == "-f" || a == "--showfan") {
      add("fan");
    } else if (a == "-c" || a == "--showclocks") {
      add("clocks");
    } else if (a == "--showdriverversion") {
      add("driver");
    } else if (a == "--showpids") {
      add("pids");
    } else if (a == "-a" || a == "--showallinfo") {
      for (const char* s : {"id", "vbios", "temp", "power", "clocks", "fan", "use", "memuse", "maxpower", "product",
                            "bus", "uniqueid", "serial", "driver", "pids"})
        add(s);
      memtypes = {"vram", "vis_vram", "gtt"};
      add("meminfo");
    } else if (a == "-V" || a == "--version" || a == "--showversion") {
      printf("ROCM-SMI version: 4.0.0+gpuemu\nROCM-SMI-LIB version: %s\n", emu_config().rocm_version.c_str());
      return 0;
    } else {
      fprintf(stderr, "rocm-smi: option non reconnue : %s\n", a.c_str());
      usage();
      return 2;
    }
  }

  std::vector<AmdGpu> gs = amd_gpus();
  if (!select.empty()) {
    std::vector<AmdGpu> f;
    for (auto& g : gs)
      if (select.count(g.index)) f.push_back(g);
    gs = f;
  }
  if (emu_devices_of(Vendor::AMD).empty()) {
    if (json) {
      printf("{}\n");
      return 0;
    }
    printf("\n\n%s\n", center(kHeader, kAppWidth, '=').c_str());
    printf("WARNING: No AMD GPUs specified\n");
    printf("%s\n", center(kFooter, kAppWidth, '=').c_str());
    return 0;
  }

  std::vector<Section> secs;
  for (auto& s : show) {
    if (s == "id") secs.push_back(sec_id(gs));
    else if (s == "product") secs.push_back(sec_product(gs));
    else if (s == "meminfo") secs.push_back(sec_meminfo(gs, memtypes));
    else if (s == "use") secs.push_back(sec_use(gs));
    else if (s == "memuse") secs.push_back(sec_memuse(gs));
    else if (s == "temp") secs.push_back(sec_temp(gs));
    else if (s == "power") secs.push_back(sec_power(gs));
    else if (s == "maxpower") secs.push_back(sec_maxpower(gs));
    else if (s == "bus") secs.push_back(sec_bus(gs));
    else if (s == "uniqueid") secs.push_back(sec_uniqueid(gs));
    else if (s == "serial") secs.push_back(sec_serial(gs));
    else if (s == "vbios") secs.push_back(sec_vbios(gs));
    else if (s == "fan") secs.push_back(sec_fan(gs));
    else if (s == "clocks") secs.push_back(sec_clocks(gs));
    else if (s == "driver") secs.push_back(sec_driver());
    else if (s == "pids") secs.push_back(sec_pids());
  }

  if (json || csv) {
    if (!any) {
      // Équivalent JSON du tableau concis
      secs = {sec_id(gs), sec_temp(gs), sec_power(gs), sec_use(gs), sec_memuse(gs), sec_maxpower(gs), sec_clocks(gs)};
    }
    if (json) print_json(secs, gs);
    else print_csv(secs);
    return 0;
  }

  if (!any) {
    Concise c = build_concise(gs);
    size_t w = std::max(concise_width(c), kAppWidth);
    printf("\n\n%s\n", center(kHeader, w, '=').c_str());
    print_concise(c, w);
    printf("%s\n", center(kFooter, w, '=').c_str());
    return 0;
  }
  printf("\n\n%s\n", center(kHeader, kAppWidth, '=').c_str());
  print_sections(secs, kAppWidth);
  printf("%s\n", center(kFooter, kAppWidth, '=').c_str());
  return 0;
}
