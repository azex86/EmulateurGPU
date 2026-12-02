// gpuemu — nvidia-smi émulé : déclarations communes.
//
// nvidia-smi est lié directement à NOTRE libnvidia-ml.so.1 : toutes les valeurs
// affichées proviennent de l'API NVML (aucun accès direct au cœur gpuemu), ce
// qui garantit leur cohérence avec ce que voient les autres outils (pynvml...).
#pragma once
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "nvml_types.h"

namespace smi {

// Valeur NVML optionnelle : code de retour + valeur.
template <class T>
struct Val {
  nvmlReturn_t r = NVML_ERROR_NOT_SUPPORTED;
  T v{};
  bool ok() const { return r == NVML_SUCCESS; }
};

struct ProcRow {
  unsigned gpu = 0;  // index NVML
  unsigned pid = 0;
  unsigned long long mem = 0;
  std::string name;
  std::string type = "C";
};

// Instantané complet d'un GPU (lu une fois par affichage pour la cohérence).
struct GpuSnap {
  nvmlDevice_t h = nullptr;
  unsigned index = 0;
  std::string name, uuid, bus_id, vbios, inforom_img;
  Val<std::string> serial, inforom_oem, inforom_ecc, inforom_pwr, gsp_version;
  nvmlPciInfo_t pci{};
  Val<nvmlPciInfoExt_t> pciext;
  Val<nvmlBrandType_t> brand;
  Val<unsigned> arch;
  Val<nvmlEnableState_t> persistence, display_mode, display_active, accounting;
  Val<unsigned> accounting_buf;
  Val<unsigned> minor, board_id, multi_gpu, module_id;
  Val<int> cc_major, cc_minor;
  Val<unsigned> pcie_gen_cur, pcie_gen_max, pcie_gen_gpumax, pcie_width_cur, pcie_width_max;
  Val<unsigned> pcie_tx, pcie_rx, pcie_replay;
  Val<unsigned> fan;
  Val<unsigned> num_fans;
  Val<unsigned> temp;
  Val<int> margin;
  Val<unsigned> t_shutdown, t_slowdown, t_gpu_max, t_mem_max, t_target;
  Val<unsigned> mem_temp;  // via champ NVML_FI_DEV_MEMORY_TEMP
  Val<nvmlPstates_t> pstate;
  Val<unsigned> power, power_avg, power_limit, power_default, power_min, power_max, power_enforced;
  Val<nvmlEnableState_t> power_mgmt;
  Val<nvmlMemory_v2_t> mem;
  Val<nvmlBAR1Memory_t> bar1;
  Val<nvmlUtilization_t> util;
  Val<unsigned> enc_util, dec_util, jpg_util, ofa_util;
  Val<unsigned> enc_sessions, enc_fps, enc_latency;
  Val<nvmlFBCStats_t> fbc;
  Val<nvmlComputeMode_t> compute_mode;
  Val<unsigned> mig_cur, mig_pend;
  Val<nvmlEnableState_t> ecc_cur, ecc_pend;
  Val<unsigned long long> ecc_vol_cor, ecc_vol_unc, ecc_agg_cor, ecc_agg_unc;
  Val<unsigned> retired_sbe, retired_dbe;
  Val<nvmlEnableState_t> retired_pending;
  Val<unsigned> remap_cor, remap_unc, remap_pending, remap_failure;
  Val<nvmlRowRemapperHistogramValues_t> remap_hist;
  Val<unsigned> clk_gr, clk_sm, clk_mem, clk_video;
  Val<unsigned> max_gr, max_sm, max_mem, max_video;
  Val<unsigned> app_gr, app_mem, def_app_gr, def_app_mem, boost_gr;
  Val<unsigned long long> reasons, reasons_supported;
  Val<nvmlGpuVirtualizationMode_t> virt_mode;
  Val<unsigned> gsp_mode;
  Val<unsigned long long> energy;
  std::vector<ProcRow> procs;
};

struct SysInfo {
  std::string driver;        // "580.95.05"
  std::string cuda;          // "13.0"
  std::string nvml_version;  // "13.580.95.05"
  unsigned count = 0;
};

struct Options {
  std::vector<std::string> ids;  // -i / --id (index, UUID, bus PCI, numéro de série)
  bool list = false;             // -L
  bool query = false;            // -q
  bool xml = false;              // -x
  std::set<std::string> display;  // -d MEMORY,UTILIZATION...
  std::string query_gpu, query_apps;
  bool has_format = false, csv = false, noheader = false, nounits = false;
  int loop_ms = 0;  // -l / -lms
  std::string filename;
};

// --- smi_util.cpp ---
SysInfo sys_info();
GpuSnap snapshot(nvmlDevice_t h);
// Résout la liste -i ; renvoie false (et un message) si un identifiant est inconnu.
bool select_devices(const std::vector<std::string>& ids, std::vector<nvmlDevice_t>& out);
std::vector<nvmlDevice_t> all_devices();
std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string now_ctime();      // "Tue Dec  2 08:30:12 2025"
std::string now_csv_stamp();  // "2025/12/02 08:30:12.345"
std::string arch_name(unsigned arch);
std::string brand_name(nvmlBrandType_t b);
std::string compute_mode_name(nvmlComputeMode_t m, bool table);
std::string enabled(nvmlEnableState_t s);  // "Enabled" / "Disabled"
std::string mib(unsigned long long bytes);  // "24564 MiB"
std::string watts(unsigned mw);             // "19.53 W"
std::string trunc_left(const std::string& s, size_t w);  // "...fin" si trop long
std::vector<std::string> split(const std::string& s, char sep);
std::string lower(std::string s);
std::string trim(const std::string& s);

// --- smi_table.cpp ---
void print_table(const SysInfo& sys, const std::vector<GpuSnap>& gpus);
void print_list(const std::vector<GpuSnap>& gpus);

// --- smi_query.cpp ---
// Renvoie le code de sortie (0 si OK).
int query_gpu(const SysInfo& sys, const std::vector<GpuSnap>& gpus, const Options& o, bool header);
int query_apps(const std::vector<GpuSnap>& gpus, const Options& o, bool header);
void help_query_gpu();
void help_query_apps();

// --- smi_details.cpp ---
int print_details(const SysInfo& sys, const std::vector<GpuSnap>& gpus, const Options& o);
int print_xml(const SysInfo& sys, const std::vector<GpuSnap>& gpus);
void print_topo(const std::vector<nvmlDevice_t>& devs);

}  // namespace smi
