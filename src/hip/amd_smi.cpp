// gpuemu — amd-smi émulé (version simple)
//
// Commandes prises en charge : list, static, metric, process, version (et --json).
// Filtres : -g/--gpu N [N...] ; sections de « static » (-a -b -V -l -d -B -r -p)
// et de « metric » (-u -p -c -t -f -m).
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "gpuemu/common.h"
#include "smi_common.h"

using namespace gpuemu;
using namespace gpuemu::smi;

namespace {

// Arbre clé/valeur simple (2 niveaux d'imbrication au plus)
struct Node {
  std::string key, value;
  std::vector<Node> kids;
};
Node kv(const std::string& k, const std::string& v) { return Node{k, v, {}}; }
Node grp(const std::string& k, std::vector<Node> kids) { return Node{k, "", std::move(kids)}; }

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char b[512];
  va_list ap;
  va_start(ap, f);
  vsnprintf(b, sizeof b, f, ap);
  va_end(ap);
  return b;
}

void print_text(const Node& n, int depth) {
  std::string ind(depth * 4, ' ');
  if (n.kids.empty()) {
    printf("%s%s: %s\n", ind.c_str(), n.key.c_str(), n.value.c_str());
    return;
  }
  printf("%s%s:\n", ind.c_str(), n.key.c_str());
  for (auto& k : n.kids) print_text(k, depth + 1);
}

std::string to_json(const Node& n) {
  if (n.kids.empty()) return "\"" + json_escape(str_lower(n.key)) + "\": \"" + json_escape(n.value) + "\"";
  std::string s = "\"" + json_escape(str_lower(n.key)) + "\": {";
  for (size_t i = 0; i < n.kids.size(); i++) s += (i ? ", " : "") + to_json(n.kids[i]);
  return s + "}";
}

void output(const std::vector<std::pair<int, std::vector<Node>>>& gpus, bool json) {
  if (json) {
    std::string s = "[";
    for (size_t g = 0; g < gpus.size(); g++) {
      s += (g ? ", " : "") + fmt("{\"gpu\": %d", gpus[g].first);
      for (auto& n : gpus[g].second) s += ", " + to_json(n);
      s += "}";
    }
    printf("%s]\n", s.c_str());
    return;
  }
  for (auto& [idx, nodes] : gpus) {
    printf("GPU: %d\n", idx);
    for (auto& n : nodes) print_text(n, 1);
    printf("\n");
  }
}

std::string mb(uint64_t b) { return std::to_string(b >> 20) + " MB"; }

std::vector<Node> static_info(const AmdGpu& g, const std::set<std::string>& want) {
  const GpuProfile& p = *g.prof;
  auto on = [&](const char* s) { return want.empty() || want.count(s); };
  std::vector<Node> out;
  if (on("asic"))
    out.push_back(grp("ASIC", {kv("MARKET_NAME", p.name), kv("VENDOR_ID", "0x1002"),
                               kv("VENDOR_NAME", "Advanced Micro Devices Inc. [AMD/ATI]"),
                               kv("SUBVENDOR_ID", fmt("0x%04x", p.pci_subsys_vendor)),
                               kv("DEVICE_ID", fmt("0x%04x", p.pci_device)),
                               kv("SUBSYSTEM_ID", fmt("0x%04x", p.pci_subsys_device)),
                               kv("REV_ID", fmt("0x%02x", p.pci_revision)), kv("ASIC_SERIAL", g.unique_id),
                               kv("OAM_ID", p.form_factor == "OAM" ? std::to_string(g.index) : "N/A"),
                               kv("NUM_COMPUTE_UNITS", std::to_string(p.compute_units)),
                               kv("TARGET_GRAPHICS_VERSION", g.gfx)}));
  if (on("bus"))
    out.push_back(grp("BUS", {kv("BDF", g.emu->pci_bus_id), kv("MAX_PCIE_WIDTH", std::to_string(p.pcie_width)),
                              kv("MAX_PCIE_SPEED", fmt("%d GT/s", p.pcie_gen >= 5 ? 32 : (p.pcie_gen == 4 ? 16 : 8))),
                              kv("PCIE_INTERFACE_VERSION", fmt("Gen %d", p.pcie_gen)),
                              kv("SLOT_TYPE", p.form_factor == "OAM" ? "OAM" : "PCIE")}));
  if (on("vbios"))
    out.push_back(grp("VBIOS", {kv("NAME", "AMD " + p.chip), kv("BUILD_DATE", fmt("%d/06/15 10:00", p.release_year)),
                                kv("PART_NUMBER", p.vbios_version), kv("VERSION", "022.040.003.041.000001")}));
  if (on("limit")) {
    bool edge = !g.cdna;
    out.push_back(grp("LIMIT", {kv("MAX_POWER", fmt("%d W", p.tdp_watts)), kv("MIN_POWER", "0 W"),
                                kv("SOCKET_POWER", fmt("%d W", p.tdp_watts)),
                                kv("SLOWDOWN_EDGE_TEMPERATURE", edge ? "100 °C" : "N/A"),
                                kv("SLOWDOWN_HOTSPOT_TEMPERATURE", "100 °C"), kv("SLOWDOWN_VRAM_TEMPERATURE", "105 °C"),
                                kv("SHUTDOWN_EDGE_TEMPERATURE", edge ? "105 °C" : "N/A"),
                                kv("SHUTDOWN_HOTSPOT_TEMPERATURE", "110 °C"), kv("SHUTDOWN_VRAM_TEMPERATURE", "115 °C")}));
  }
  if (on("driver"))
    out.push_back(grp("DRIVER", {kv("NAME", "amdgpu"), kv("VERSION", emu_config().amdgpu_driver_version)}));
  if (on("board"))
    out.push_back(grp("BOARD", {kv("MODEL_NUMBER", p.vbios_version), kv("PRODUCT_SERIAL", g.emu->serial),
                                kv("FRU_ID", "N/A"), kv("PRODUCT_NAME", p.name),
                                kv("MANUFACTURER_NAME", "Advanced Micro Devices, Inc. [AMD/ATI]")}));
  if (on("vram")) {
    std::string type = p.memory_type.rfind("HBM", 0) == 0 ? "HBM" : (p.memory_type.empty() ? "N/A" : p.memory_type);
    out.push_back(grp("VRAM", {kv("TYPE", type), kv("VENDOR", g.cdna ? "SAMSUNG" : "N/A"), kv("SIZE", mb(g.vram_total)),
                               kv("BIT_WIDTH", std::to_string(p.memory_bus_width))}));
  }
  if (on("partition"))
    out.push_back(grp("PARTITION", {kv("COMPUTE_PARTITION", g.gfx == "gfx942" ? "SPX" : "N/A"),
                                    kv("MEMORY_PARTITION", g.gfx == "gfx942" ? "NPS1" : "N/A"), kv("PARTITION_ID", "0")}));
  return out;
}

std::vector<Node> metric_info(const AmdGpu& g, const std::set<std::string>& want) {
  const GpuProfile& p = *g.prof;
  auto on = [&](const char* s) { return want.empty() || want.count(s); };
  std::vector<Node> out;
  if (on("usage"))
    out.push_back(grp("USAGE", {kv("GFX_ACTIVITY", fmt("%d %%", g.util)), kv("UMC_ACTIVITY", fmt("%d %%", g.mem_activity)),
                                kv("MM_ACTIVITY", "N/A")}));
  if (on("power"))
    out.push_back(grp("POWER", {kv("SOCKET_POWER", fmt("%d W", (int)g.power)), kv("GFX_VOLTAGE", "N/A"),
                                kv("SOC_VOLTAGE", "N/A"), kv("MEM_VOLTAGE", "N/A"), kv("POWER_MANAGEMENT", "ENABLED"),
                                kv("THROTTLE_STATUS", "UNTHROTTLED")}));
  if (on("clock"))
    out.push_back(grp("CLOCK", {grp("GFX_0", {kv("CLK", fmt("%d MHz", g.sclk)), kv("MIN_CLK", fmt("%d MHz", g.cdna ? 500 : 500)),
                                              kv("MAX_CLK", fmt("%d MHz", p.boost_clock_mhz)),
                                              kv("CLK_LOCKED", "DISABLED"), kv("DEEP_SLEEP", g.util ? "DISABLED" : "ENABLED")}),
                                grp("MEM_0", {kv("CLK", fmt("%d MHz", g.mclk)), kv("MIN_CLK", fmt("%d MHz", g.cdna ? 900 : 96)),
                                              kv("MAX_CLK", fmt("%d MHz", p.memory_clock_mhz)), kv("CLK_LOCKED", "N/A"),
                                              kv("DEEP_SLEEP", "DISABLED")})}));
  if (on("temperature"))
    out.push_back(grp("TEMPERATURE", {kv("EDGE", g.cdna ? "N/A" : fmt("%d °C", (int)g.temp_edge)),
                                      kv("HOTSPOT", fmt("%d °C", (int)g.temp_junction)),
                                      kv("MEM", fmt("%d °C", (int)g.temp_mem))}));
  if (on("fan")) {
    if (p.num_fans == 0)
      out.push_back(grp("FAN", {kv("SPEED", "N/A"), kv("MAX", "N/A"), kv("RPM", "N/A"), kv("USAGE", "N/A")}));
    else
      out.push_back(grp("FAN", {kv("SPEED", std::to_string((int)(g.fan_pct * 2.55))), kv("MAX", "255"),
                                kv("RPM", std::to_string(g.fan_rpm)), kv("USAGE", fmt("%d %%", (int)g.fan_pct))}));
  }
  if (on("mem_usage"))
    out.push_back(grp("MEM_USAGE", {kv("TOTAL_VRAM", mb(g.vram_total)), kv("USED_VRAM", mb(g.vram_used)),
                                    kv("FREE_VRAM", mb(g.vram_total - std::min(g.vram_used, g.vram_total))),
                                    kv("TOTAL_VISIBLE_VRAM", mb(g.vram_total)), kv("USED_VISIBLE_VRAM", mb(g.vram_used)),
                                    kv("FREE_VISIBLE_VRAM", mb(g.vram_total - std::min(g.vram_used, g.vram_total)))}));
  return out;
}

void usage() {
  printf(
      "usage: amd-smi [-h] {version,list,static,metric,process} ...\n\n"
      "AMD System Management Interface (émulation gpuemu)\n\n"
      "  version   Version de l'outil, de la bibliothèque, de ROCm et du pilote\n"
      "  list      Liste des GPU (BDF, UUID, KFD_ID, NODE_ID)\n"
      "  static    Informations statiques (-a ASIC, -b BUS, -V VBIOS, -l LIMIT, -d DRIVER, -B BOARD, -r VRAM, -p PARTITION)\n"
      "  metric    Mesures (-u USAGE, -p POWER, -c CLOCK, -t TEMPERATURE, -f FAN, -m MEM_USAGE)\n"
      "  process   Processus utilisant les GPU\n"
      "Options communes : -g/--gpu N [N...], --json\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 0;
  }
  std::string cmd = argv[1];
  if (cmd == "-h" || cmd == "--help") {
    usage();
    return 0;
  }
  bool json = false;
  std::set<int> sel;
  std::set<std::string> want;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--json") json = true;
    else if (a == "-g" || a == "--gpu") {
      while (i + 1 < argc && argv[i + 1][0] != '-') {
        std::string v = argv[++i];
        if (v == "all") break;
        sel.insert(atoi(v.c_str()));
      }
    } else if (cmd == "static") {
      if (a == "-a" || a == "--asic") want.insert("asic");
      else if (a == "-b" || a == "--bus") want.insert("bus");
      else if (a == "-V" || a == "--vbios") want.insert("vbios");
      else if (a == "-l" || a == "--limit") want.insert("limit");
      else if (a == "-d" || a == "--driver") want.insert("driver");
      else if (a == "-B" || a == "--board") want.insert("board");
      else if (a == "-r" || a == "--vram") want.insert("vram");
      else if (a == "-p" || a == "--partition") want.insert("partition");
    } else if (cmd == "metric") {
      if (a == "-u" || a == "--usage") want.insert("usage");
      else if (a == "-p" || a == "--power") want.insert("power");
      else if (a == "-c" || a == "--clock") want.insert("clock");
      else if (a == "-t" || a == "--temperature") want.insert("temperature");
      else if (a == "-f" || a == "--fan") want.insert("fan");
      else if (a == "-m" || a == "--mem-usage") want.insert("mem_usage");
    }
  }

  if (cmd == "version") {
    const EmuConfig& c = emu_config();
    if (json)
      printf("[{\"tool\": \"AMDSMI Tool\", \"version\": \"26.1.0+gpuemu\", \"amdsmi_library_version\": \"26.1.0\", "
             "\"rocm_version\": \"%s\", \"amdgpu_version\": \"%s\"}]\n",
             c.rocm_version.c_str(), c.amdgpu_driver_version.c_str());
    else
      printf("AMDSMI Tool: 26.1.0+gpuemu | AMDSMI Library version: 26.1.0 | ROCm version: %s | amdgpu version: %s | "
             "amd_hsmp version: N/A\n",
             c.rocm_version.c_str(), c.amdgpu_driver_version.c_str());
    return 0;
  }

  std::vector<AmdGpu> gs = amd_gpus();
  std::vector<AmdGpu> sg;
  for (auto& g : gs)
    if (sel.empty() || sel.count(g.index)) sg.push_back(g);
  if (gs.empty()) {
    fprintf(stderr, "AMDSMI_STATUS_NOT_INIT - Device not initialized (aucun GPU AMD émulé : GPUEMU_GPUS)\n");
    return 1;
  }

  std::vector<std::pair<int, std::vector<Node>>> res;
  if (cmd == "list") {
    for (auto& g : sg)
      res.push_back({g.index, {kv("BDF", g.emu->pci_bus_id), kv("UUID", g.emu->uuid_plain),
                               kv("KFD_ID", std::to_string(g.gpu_id)), kv("NODE_ID", std::to_string(g.node_id)),
                               kv("PARTITION_ID", "0")}});
  } else if (cmd == "static") {
    for (auto& g : sg) res.push_back({g.index, static_info(g, want)});
  } else if (cmd == "metric") {
    for (auto& g : sg) res.push_back({g.index, metric_info(g, want)});
  } else if (cmd == "process") {
    auto ps = amd_processes();
    for (auto& g : sg) {
      std::vector<Node> nodes;
      for (auto& p : ps) {
        bool uses = false;
        for (int x : p.gpus) uses |= x == g.index;
        if (!uses) continue;
        nodes.push_back(grp("PROCESS_INFO", {kv("NAME", p.name), kv("PID", std::to_string(p.pid)),
                                             grp("MEMORY_USAGE", {kv("GTT_MEM", "0 B"), kv("CPU_MEM", "0 B"),
                                                                  kv("VRAM_MEM", std::to_string(p.vram) + " B")}),
                                             kv("MEM_USAGE", std::to_string(p.vram) + " B")}));
      }
      if (nodes.empty()) nodes.push_back(kv("PROCESS_INFO", "No running processes detected"));
      res.push_back({g.index, nodes});
    }
  } else {
    fprintf(stderr, "amd-smi: commande inconnue : %s\n", cmd.c_str());
    usage();
    return 2;
  }
  output(res, json);
  return 0;
}
