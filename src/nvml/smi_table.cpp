// gpuemu — nvidia-smi émulé : tableau par défaut et liste (-L).
//
// Disposition identique à nvidia-smi R570+ : 91 colonnes, blocs GPU de
// 41 | 24 | 22 caractères, section « Processes » avec colonne PID élargie.
#include <algorithm>

#include "smi.h"

namespace smi {

namespace {

const int W1 = 41, W2 = 24, W3 = 22, WT = 89;

std::string rep(char c, int n) { return std::string((size_t)std::max(0, n), c); }

std::string sep_line(char edge, char fill, char mid) {
  return std::string(1, edge) + rep(fill, W1) + mid + rep(fill, W2) + mid + rep(fill, W3) + edge;
}

std::string pad_right(const std::string& s, int w) {
  if ((int)s.size() >= w) return s.substr(0, (size_t)w);
  return s + rep(' ', w - (int)s.size());
}

void row3(const std::string& a, const std::string& b, const std::string& c) {
  printf("|%s|%s|%s|\n", pad_right(a, W1).c_str(), pad_right(b, W2).c_str(), pad_right(c, W3).c_str());
}

// Nom tronqué à la façon de nvidia-smi (« NVIDIA GeForce RTX 3060 ... »)
std::string table_name(const std::string& n) {
  if (n.size() <= 30) return n;
  return n.substr(0, 24) + "...";
}

std::string ecc_cell(const GpuSnap& g) {
  if (!g.ecc_cur.ok()) return "N/A";
  if (g.ecc_cur.v != NVML_FEATURE_ENABLED) return "Off";
  return g.ecc_vol_unc.ok() ? fmt("%llu", g.ecc_vol_unc.v) : "N/A";
}

}  // namespace

void print_table(const SysInfo& sys, const std::vector<GpuSnap>& gpus) {
  printf("%s       \n", now_ctime().c_str());
  printf("+%s+\n", rep('-', WT).c_str());
  printf("| NVIDIA-SMI %-22s Driver Version: %-14s CUDA Version: %-9s|\n", sys.driver.c_str(), sys.driver.c_str(),
         sys.cuda.c_str());
  printf("%s\n", sep_line('+', '-', '+').c_str());
  row3(" GPU  Name                 Persistence-M", " Bus-Id          Disp.A", " Volatile Uncorr. ECC");
  row3(" Fan  Temp   Perf          Pwr:Usage/Cap", "           Memory-Usage", " GPU-Util  Compute M.");
  row3("", "", "               MIG M.");
  printf("%s\n", sep_line('|', '=', '+').c_str());

  for (const GpuSnap& g : gpus) {
    // Ligne 1 : index, nom, persistance | bus PCI, affichage | ECC
    std::string pm = g.persistence.ok() ? (g.persistence.v == NVML_FEATURE_ENABLED ? "On" : "Off") : "N/A";
    std::string da = g.display_active.ok() ? (g.display_active.v == NVML_FEATURE_ENABLED ? "On" : "Off") : "N/A";
    row3(fmt("%4u  %-30s %-3s ", g.index, table_name(g.name).c_str(), pm.c_str()),
         fmt("%19s %3s ", g.bus_id.c_str(), da.c_str()), fmt("%21s ", ecc_cell(g).c_str()));

    // Ligne 2 : ventilateur, température, P-state, puissance | mémoire | utilisation, mode de calcul
    std::string fan = g.fan.ok() ? fmt("%3u%%", g.fan.v) : " N/A";
    std::string temp = g.temp.ok() ? fmt("%3uC", g.temp.v) : " N/A";
    std::string ps = g.pstate.ok() && g.pstate.v != NVML_PSTATE_UNKNOWN ? fmt("P%d", (int)g.pstate.v) : "N/A";
    std::string pw = g.power.ok() ? fmt("%uW", (g.power.v + 500) / 1000) : "N/A";
    std::string cap = g.power_limit.ok() ? fmt("%uW", (g.power_limit.v + 500) / 1000) : "N/A";
    std::string memc = g.mem.ok() ? fmt("%8lluMiB / %6lluMiB ", g.mem.v.used >> 20, g.mem.v.total >> 20)
                                  : fmt("%23s ", "N/A");
    std::string ut = g.util.ok() ? fmt("%7u%%", g.util.v.gpu) : fmt("%8s", "N/A");
    std::string cm = g.compute_mode.ok() ? compute_mode_name(g.compute_mode.v, true) : "N/A";
    row3(fmt("%s  %s    %-3s%15s / %5s ", fan.c_str(), temp.c_str(), ps.c_str(), pw.c_str(), cap.c_str()), memc,
         fmt("%s%13s ", ut.c_str(), cm.c_str()));

    // Ligne 3 : mode MIG
    std::string mig = g.mig_cur.ok() ? (g.mig_cur.v == NVML_DEVICE_MIG_ENABLE ? "Enabled" : "Disabled") : "N/A";
    row3("", "", fmt("%21s ", mig.c_str()));
    printf("%s\n", sep_line('+', '-', '+').c_str());
  }

  // Section des processus
  printf("%s\n", rep(' ', WT).c_str());
  printf("+%s+\n", rep('-', WT).c_str());
  printf("|%s|\n", pad_right(" Processes:", WT).c_str());
  printf("|%s|\n", pad_right("  GPU   GI   CI              PID   Type   Process name                        GPU Memory ", WT).c_str());
  printf("|%s|\n", pad_right("        ID   ID                                                               Usage      ", WT).c_str());
  printf("|%s|\n", rep('=', WT).c_str());
  bool any = false;
  for (const GpuSnap& g : gpus) {
    for (const ProcRow& p : g.procs) {
      any = true;
      std::string name = trunc_left(p.name, 36);
      std::string memv = fmt("%lluMiB", p.mem >> 20);
      printf("|%5u   %-3s  %-3s%16u %6s   %-37s%9s |\n", p.gpu, "N/A", "N/A", p.pid, p.type.c_str(), name.c_str(),
             memv.c_str());
    }
  }
  if (!any) printf("|%s|\n", pad_right("  No running processes found", WT).c_str());
  printf("+%s+\n", rep('-', WT).c_str());
}

void print_list(const std::vector<GpuSnap>& gpus) {
  for (const GpuSnap& g : gpus) printf("GPU %u: %s (UUID: %s)\n", g.index, g.name.c_str(), g.uuid.c_str());
}

}  // namespace smi
