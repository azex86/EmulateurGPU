// gpuemu — nvidia-smi émulé : rapport détaillé (-q, -q -d ...), XML (-q -x) et topo -m.
#include <algorithm>
#include <map>

#include "smi.h"

namespace smi {

namespace {

// Ligne « clé : valeur » : la clé (indentation comprise) occupe 42 colonnes.
void kv(int indent, const std::string& key, const std::string& value) {
  std::string k = std::string((size_t)indent * 4, ' ') + key;
  if (k.size() < 42) k += std::string(42 - k.size(), ' ');
  printf("%s: %s\n", k.c_str(), value.c_str());
}
void section(int indent, const std::string& name) { printf("%s%s\n", std::string((size_t)indent * 4, ' ').c_str(), name.c_str()); }

template <class T>
std::string sv(const Val<T>& v) {
  return v.ok() ? std::to_string(v.v) : "N/A";
}
std::string sv_mhz(const Val<unsigned>& v) { return v.ok() ? fmt("%u MHz", v.v) : "N/A"; }
std::string sv_w(const Val<unsigned>& v) { return v.ok() ? watts(v.v) : "N/A"; }
std::string sv_c(const Val<unsigned>& v) { return v.ok() ? fmt("%u C", v.v) : "N/A"; }
std::string sv_en(const Val<nvmlEnableState_t>& v) { return v.ok() ? enabled(v.v) : "N/A"; }
std::string active(const GpuSnap& g, unsigned long long bit) {
  if (!g.reasons.ok()) return "N/A";
  return (g.reasons.v & bit) ? "Active" : "Not Active";
}

}  // namespace

int print_details(const SysInfo& sys, const std::vector<GpuSnap>& gpus, const Options& o) {
  static const std::set<std::string> valid = {"MEMORY",           "UTILIZATION",  "ECC",         "TEMPERATURE",
                                              "POWER",            "CLOCK",        "COMPUTE",     "PIDS",
                                              "PERFORMANCE",      "SUPPORTED_CLOCKS", "PAGE_RETIREMENT", "ACCOUNTING",
                                              "ENCODER_STATS",    "SUPPORTED_GPU_TARGET_TEMP", "VOLTAGE", "FBC_STATS",
                                              "ROW_REMAPPER",     "RESET_STATUS", "GSP_FIRMWARE_VERSION", "FAN",
                                              "PCIE"};
  for (auto& d : o.display)
    if (!valid.count(d)) {
      printf("Invalid display type: \"%s\".\n", d.c_str());
      return 2;
    }
  const bool all = o.display.empty();

  printf("\n==============NVSMI LOG==============\n\n");
  kv(0, "Timestamp", now_ctime());
  kv(0, "Driver Version", sys.driver);
  kv(0, "CUDA Version", sys.cuda);
  printf("\n");
  kv(0, "Attached GPUs", std::to_string(sys.count));

  for (const GpuSnap& g : gpus) {
    printf("GPU %s\n", g.bus_id.c_str());
    if (all) {
      kv(1, "Product Name", g.name);
      kv(1, "Product Brand", g.brand.ok() ? brand_name(g.brand.v) : "N/A");
      kv(1, "Product Architecture", g.arch.ok() ? arch_name(g.arch.v) : "N/A");
      kv(1, "Display Mode", sv_en(g.display_mode));
      kv(1, "Display Active", sv_en(g.display_active));
      kv(1, "Persistence Mode", sv_en(g.persistence));
      kv(1, "Addressing Mode", "None");
      section(1, "MIG Mode");
      kv(2, "Current", g.mig_cur.ok() ? (g.mig_cur.v ? "Enabled" : "Disabled") : "N/A");
      kv(2, "Pending", g.mig_pend.ok() ? (g.mig_pend.v ? "Enabled" : "Disabled") : "N/A");
    }
    if (all || o.display.count("ACCOUNTING")) {
      kv(1, "Accounting Mode", sv_en(g.accounting));
      kv(1, "Accounting Mode Buffer Size", sv(g.accounting_buf));
    }
    if (all) {
      section(1, "Driver Model");
      kv(2, "Current", "N/A");
      kv(2, "Pending", "N/A");
      kv(1, "Serial Number", g.serial.ok() ? g.serial.v : "N/A");
      kv(1, "GPU UUID", g.uuid);
      kv(1, "Minor Number", sv(g.minor));
      kv(1, "VBIOS Version", g.vbios);
      kv(1, "MultiGPU Board", g.multi_gpu.ok() ? (g.multi_gpu.v ? "Yes" : "No") : "N/A");
      kv(1, "Board ID", g.board_id.ok() ? fmt("0x%x", g.board_id.v) : "N/A");
      kv(1, "Board Part Number", "N/A");
      kv(1, "GPU Part Number", "N/A");
      kv(1, "FRU Part Number", "N/A");
      kv(1, "Module ID", sv(g.module_id));
      section(1, "Inforom Version");
      kv(2, "Image Version", g.inforom_img.empty() ? "N/A" : g.inforom_img);
      kv(2, "OEM Object", g.inforom_oem.ok() ? g.inforom_oem.v : "N/A");
      kv(2, "ECC Object", g.inforom_ecc.ok() ? g.inforom_ecc.v : "N/A");
      kv(2, "Power Management Object", g.inforom_pwr.ok() ? g.inforom_pwr.v : "N/A");
      section(1, "Inforom BBX Object Flush");
      kv(2, "Latest Timestamp", "N/A");
      kv(2, "Latest Duration", "N/A");
      section(1, "GPU Operation Mode");
      kv(2, "Current", "N/A");
      kv(2, "Pending", "N/A");
      kv(1, "GPU C2C Mode", "N/A");
      section(1, "GPU Virtualization Mode");
      kv(2, "Virtualization Mode", "None");
      kv(2, "Host VGPU Mode", "N/A");
      kv(2, "vGPU Heterogeneous Mode", "N/A");
    }
    if (all || o.display.count("RESET_STATUS")) {
      section(1, "GPU Reset Status");
      kv(2, "Reset Status", "No");
      kv(2, "Drain and Reset Recommended", "No");
    }
    if (all) kv(1, "GPU Recovery Action", "None");
    if (all || o.display.count("GSP_FIRMWARE_VERSION"))
      kv(1, "GSP Firmware Version", g.gsp_version.ok() ? g.gsp_version.v : "N/A");
    if (all) {
      section(1, "IBMNPU");
      kv(2, "Relaxed Ordering Mode", "N/A");
    }
    if (all || o.display.count("PCIE")) {
      section(1, "PCI");
      kv(2, "Bus", fmt("0x%02X", g.pci.bus));
      kv(2, "Device", fmt("0x%02X", g.pci.device));
      kv(2, "Domain", fmt("0x%04X", g.pci.domain));
      kv(2, "Base Classcode", g.pciext.ok() ? fmt("0x%X", g.pciext.v.baseClass) : "N/A");
      kv(2, "Sub Classcode", g.pciext.ok() ? fmt("0x%X", g.pciext.v.subClass) : "N/A");
      kv(2, "Device Id", fmt("0x%08X", g.pci.pciDeviceId));
      kv(2, "Bus Id", g.bus_id);
      kv(2, "Sub System Id", fmt("0x%08X", g.pci.pciSubSystemId));
      section(2, "GPU Link Info");
      section(3, "PCIe Generation");
      kv(4, "Max", sv(g.pcie_gen_max));
      kv(4, "Current", sv(g.pcie_gen_cur));
      kv(4, "Device Current", sv(g.pcie_gen_cur));
      kv(4, "Device Max", sv(g.pcie_gen_gpumax));
      kv(4, "Host Max", sv(g.pcie_gen_max));
      section(3, "Link Width");
      kv(4, "Max", g.pcie_width_max.ok() ? fmt("%ux", g.pcie_width_max.v) : "N/A");
      kv(4, "Current", g.pcie_width_cur.ok() ? fmt("%ux", g.pcie_width_cur.v) : "N/A");
      section(2, "Bridge Chip");
      kv(3, "Type", "N/A");
      kv(3, "Firmware", "N/A");
      kv(2, "Replays Since Reset", sv(g.pcie_replay));
      kv(2, "Replay Number Rollovers", "0");
      kv(2, "Tx Throughput", g.pcie_tx.ok() ? fmt("%u KB/s", g.pcie_tx.v) : "N/A");
      kv(2, "Rx Throughput", g.pcie_rx.ok() ? fmt("%u KB/s", g.pcie_rx.v) : "N/A");
      kv(2, "Atomic Caps Outbound", "N/A");
      kv(2, "Atomic Caps Inbound", "N/A");
    }
    if (all || o.display.count("FAN")) kv(1, "Fan Speed", g.fan.ok() ? fmt("%u %%", g.fan.v) : "N/A");
    if (all || o.display.count("PERFORMANCE")) {
      kv(1, "Performance State", g.pstate.ok() ? fmt("P%d", (int)g.pstate.v) : "N/A");
      section(1, "Clocks Event Reasons");
      kv(2, "Idle", active(g, nvmlClocksEventReasonGpuIdle));
      kv(2, "Applications Clocks Setting", active(g, nvmlClocksEventReasonApplicationsClocksSetting));
      kv(2, "SW Power Cap", active(g, nvmlClocksEventReasonSwPowerCap));
      kv(2, "HW Slowdown", active(g, nvmlClocksThrottleReasonHwSlowdown));
      kv(3, "HW Thermal Slowdown", active(g, nvmlClocksThrottleReasonHwThermalSlowdown));
      kv(3, "HW Power Brake Slowdown", active(g, nvmlClocksThrottleReasonHwPowerBrakeSlowdown));
      kv(2, "Sync Boost", active(g, nvmlClocksEventReasonSyncBoost));
      kv(2, "SW Thermal Slowdown", active(g, nvmlClocksEventReasonSwThermalSlowdown));
      kv(2, "Display Clock Setting", active(g, nvmlClocksEventReasonDisplayClockSetting));
      section(1, "Clocks Event Reasons Counters");
      kv(2, "SW Power Capping", "0 us");
      kv(2, "Sync Boost", "0 us");
      kv(2, "SW Thermal Slowdown", "0 us");
      kv(2, "HW Thermal Slowdown", "0 us");
      kv(2, "HW Power Braking", "0 us");
    }
    if (all) kv(1, "Sparse Operation Mode", "N/A");
    if (all || o.display.count("MEMORY")) {
      section(1, "FB Memory Usage");
      if (g.mem.ok()) {
        kv(2, "Total", mib(g.mem.v.total));
        kv(2, "Reserved", mib(g.mem.v.reserved));
        kv(2, "Used", mib(g.mem.v.used));
        kv(2, "Free", mib(g.mem.v.free));
      }
      section(1, "BAR1 Memory Usage");
      if (g.bar1.ok()) {
        kv(2, "Total", mib(g.bar1.v.bar1Total));
        kv(2, "Used", mib(g.bar1.v.bar1Used));
        kv(2, "Free", mib(g.bar1.v.bar1Free));
      }
      section(1, "Conf Compute Protected Memory Usage");
      kv(2, "Total", "0 MiB");
      kv(2, "Used", "0 MiB");
      kv(2, "Free", "0 MiB");
    }
    if (all || o.display.count("COMPUTE"))
      kv(1, "Compute Mode", g.compute_mode.ok() ? compute_mode_name(g.compute_mode.v, false) : "N/A");
    if (all || o.display.count("UTILIZATION")) {
      section(1, "Utilization");
      kv(2, "GPU", g.util.ok() ? fmt("%u %%", g.util.v.gpu) : "N/A");
      kv(2, "Memory", g.util.ok() ? fmt("%u %%", g.util.v.memory) : "N/A");
      kv(2, "Encoder", g.enc_util.ok() ? fmt("%u %%", g.enc_util.v) : "N/A");
      kv(2, "Decoder", g.dec_util.ok() ? fmt("%u %%", g.dec_util.v) : "N/A");
      kv(2, "JPEG", g.jpg_util.ok() ? fmt("%u %%", g.jpg_util.v) : "N/A");
      kv(2, "OFA", g.ofa_util.ok() ? fmt("%u %%", g.ofa_util.v) : "N/A");
    }
    if (all || o.display.count("ENCODER_STATS")) {
      section(1, "Encoder Stats");
      kv(2, "Active Sessions", sv(g.enc_sessions));
      kv(2, "Average FPS", sv(g.enc_fps));
      kv(2, "Average Latency", sv(g.enc_latency));
    }
    if (all || o.display.count("FBC_STATS")) {
      section(1, "FBC Stats");
      kv(2, "Active Sessions", g.fbc.ok() ? std::to_string(g.fbc.v.sessionsCount) : "N/A");
      kv(2, "Average FPS", g.fbc.ok() ? std::to_string(g.fbc.v.averageFPS) : "N/A");
      kv(2, "Average Latency", g.fbc.ok() ? std::to_string(g.fbc.v.averageLatency) : "N/A");
    }
    if (all) {
      section(1, "DRAM Encryption Mode");
      kv(2, "Current", "N/A");
      kv(2, "Pending", "N/A");
    }
    if (all || o.display.count("ECC")) {
      section(1, "ECC Mode");
      kv(2, "Current", sv_en(g.ecc_cur));
      kv(2, "Pending", sv_en(g.ecc_pend));
      section(1, "ECC Errors");
      section(2, "Volatile");
      kv(3, "SRAM Correctable", sv(g.ecc_vol_cor));
      kv(3, "SRAM Uncorrectable Parity", g.ecc_cur.ok() ? "0" : "N/A");
      kv(3, "SRAM Uncorrectable SEC-DED", g.ecc_cur.ok() ? "0" : "N/A");
      kv(3, "DRAM Correctable", sv(g.ecc_vol_cor));
      kv(3, "DRAM Uncorrectable", sv(g.ecc_vol_unc));
      section(2, "Aggregate");
      kv(3, "SRAM Correctable", sv(g.ecc_agg_cor));
      kv(3, "SRAM Uncorrectable Parity", g.ecc_cur.ok() ? "0" : "N/A");
      kv(3, "SRAM Uncorrectable SEC-DED", g.ecc_cur.ok() ? "0" : "N/A");
      kv(3, "DRAM Correctable", sv(g.ecc_agg_cor));
      kv(3, "DRAM Uncorrectable", sv(g.ecc_agg_unc));
      kv(3, "SRAM Threshold Exceeded", g.ecc_cur.ok() ? "No" : "N/A");
    }
    if (all || o.display.count("PAGE_RETIREMENT")) {
      section(1, "Retired Pages");
      kv(2, "Single Bit ECC", sv(g.retired_sbe));
      kv(2, "Double Bit ECC", sv(g.retired_dbe));
      kv(2, "Pending Page Blacklist",
         g.retired_pending.ok() ? (g.retired_pending.v == NVML_FEATURE_ENABLED ? "Yes" : "No") : "N/A");
    }
    if (all || o.display.count("ROW_REMAPPER") || o.display.count("PAGE_RETIREMENT")) {
      if (!g.remap_cor.ok()) {
        kv(1, "Remapped Rows", "N/A");
      } else {
        section(1, "Remapped Rows");
        kv(2, "Correctable Error", std::to_string(g.remap_cor.v));
        kv(2, "Uncorrectable Error", std::to_string(g.remap_unc.v));
        kv(2, "Pending", g.remap_pending.v ? "Yes" : "No");
        kv(2, "Remapping Failure Occurred", g.remap_failure.v ? "Yes" : "No");
        if (g.remap_hist.ok()) {
          section(2, "Bank Remap Availability Histogram");
          kv(3, "Max", fmt("%u bank(s)", g.remap_hist.v.max));
          kv(3, "High", fmt("%u bank(s)", g.remap_hist.v.high));
          kv(3, "Partial", fmt("%u bank(s)", g.remap_hist.v.partial));
          kv(3, "Low", fmt("%u bank(s)", g.remap_hist.v.low));
          kv(3, "None", fmt("%u bank(s)", g.remap_hist.v.none));
        }
      }
    }
    if (all || o.display.count("TEMPERATURE")) {
      section(1, "Temperature");
      kv(2, "GPU Current Temp", sv_c(g.temp));
      if (g.margin.ok()) {
        // Format « T.Limit » (Ada et plus récent) : seuils relatifs à la température max de fonctionnement
        kv(2, "GPU T.Limit Temp", fmt("%d C", g.margin.v));
        int gmax = g.t_gpu_max.ok() ? (int)g.t_gpu_max.v : 0;
        kv(2, "GPU Shutdown T.Limit Temp", g.t_shutdown.ok() ? fmt("%d C", gmax - (int)g.t_shutdown.v) : "N/A");
        kv(2, "GPU Slowdown T.Limit Temp", g.t_slowdown.ok() ? fmt("%d C", gmax - (int)g.t_slowdown.v) : "N/A");
        kv(2, "GPU Max Operating T.Limit Temp", g.t_gpu_max.ok() ? "0 C" : "N/A");
        kv(2, "GPU Target Temperature", sv_c(g.t_target));
        kv(2, "Memory Current Temp", sv_c(g.mem_temp));
        kv(2, "Memory Max Operating T.Limit Temp", "N/A");
      } else {
        kv(2, "GPU T.Limit Temp", "N/A");
        kv(2, "GPU Shutdown Temp", sv_c(g.t_shutdown));
        kv(2, "GPU Slowdown Temp", sv_c(g.t_slowdown));
        kv(2, "GPU Max Operating Temp", sv_c(g.t_gpu_max));
        kv(2, "GPU Target Temperature", sv_c(g.t_target));
        kv(2, "Memory Current Temp", sv_c(g.mem_temp));
        kv(2, "Memory Max Operating Temp", sv_c(g.t_mem_max));
      }
    }
    if (all || o.display.count("SUPPORTED_GPU_TARGET_TEMP")) {
      if (!all) {
        section(1, "Supported GPU Target Temp");
        kv(2, "GPU Target Temp Min", g.t_target.ok() ? "65 C" : "N/A");
        kv(2, "GPU Target Temp Max", g.t_target.ok() ? "91 C" : "N/A");
      }
    }
    if (all || o.display.count("POWER")) {
      section(1, "GPU Power Readings");
      kv(2, "Average Power Draw", sv_w(g.power_avg));
      kv(2, "Instantaneous Power Draw", sv_w(g.power));
      kv(2, "Current Power Limit", sv_w(g.power_limit));
      kv(2, "Requested Power Limit", sv_w(g.power_limit));
      kv(2, "Default Power Limit", sv_w(g.power_default));
      kv(2, "Min Power Limit", sv_w(g.power_min));
      kv(2, "Max Power Limit", sv_w(g.power_max));
      section(1, "GPU Memory Power Readings ");
      kv(2, "Average Power Draw", "N/A");
      kv(2, "Instantaneous Power Draw", "N/A");
      section(1, "Module Power Readings");
      kv(2, "Average Power Draw", "N/A");
      kv(2, "Instantaneous Power Draw", "N/A");
      kv(2, "Current Power Limit", "N/A");
      kv(2, "Requested Power Limit", "N/A");
      kv(2, "Default Power Limit", "N/A");
      kv(2, "Min Power Limit", "N/A");
      kv(2, "Max Power Limit", "N/A");
      kv(1, "Power Smoothing", "N/A");
      section(1, "Workload Power Profiles");
      kv(2, "Requested Profiles", "N/A");
      kv(2, "Enforced Profiles", "N/A");
    }
    if (all || o.display.count("CLOCK")) {
      section(1, "Clocks");
      kv(2, "Graphics", sv_mhz(g.clk_gr));
      kv(2, "SM", sv_mhz(g.clk_sm));
      kv(2, "Memory", sv_mhz(g.clk_mem));
      kv(2, "Video", sv_mhz(g.clk_video));
      section(1, "Applications Clocks");
      kv(2, "Graphics", sv_mhz(g.app_gr));
      kv(2, "Memory", sv_mhz(g.app_mem));
      section(1, "Default Applications Clocks");
      kv(2, "Graphics", sv_mhz(g.def_app_gr));
      kv(2, "Memory", sv_mhz(g.def_app_mem));
      section(1, "Deferred Clocks");
      kv(2, "Memory", "N/A");
      section(1, "Max Clocks");
      kv(2, "Graphics", sv_mhz(g.max_gr));
      kv(2, "SM", sv_mhz(g.max_sm));
      kv(2, "Memory", sv_mhz(g.max_mem));
      kv(2, "Video", sv_mhz(g.max_video));
      section(1, "Max Customer Boost Clocks");
      kv(2, "Graphics", sv_mhz(g.boost_gr));
      section(1, "Clock Policy");
      kv(2, "Auto Boost", "N/A");
      kv(2, "Auto Boost Default", "N/A");
    }
    if (o.display.count("SUPPORTED_CLOCKS")) {
      section(1, "Supported Clocks");
      unsigned nm = 32;
      std::vector<unsigned> mems(nm);
      if (nvmlDeviceGetSupportedMemoryClocks(g.h, &nm, mems.data()) == NVML_SUCCESS) {
        for (unsigned i = 0; i < nm; i++) {
          kv(2, "Memory", fmt("%u MHz", mems[i]));
          unsigned ng = 512;
          std::vector<unsigned> grs(ng);
          if (nvmlDeviceGetSupportedGraphicsClocks(g.h, mems[i], &ng, grs.data()) == NVML_SUCCESS)
            for (unsigned j = 0; j < ng; j++) kv(3, "Graphics", fmt("%u MHz", grs[j]));
        }
      } else {
        printf("        N/A\n");
      }
    }
    if (all || o.display.count("VOLTAGE")) {
      section(1, "Voltage");
      kv(2, "Graphics", "N/A");
    }
    if (all) {
      section(1, "Fabric");
      kv(2, "State", "N/A");
      kv(2, "Status", "N/A");
      kv(2, "CliqueId", "N/A");
      kv(2, "ClusterUUID", "N/A");
      section(2, "Health");
      kv(3, "Bandwidth", "N/A");
      kv(3, "Route Recovery in progress", "N/A");
      kv(3, "Route Unhealthy", "N/A");
      kv(3, "Access Timeout Recovery", "N/A");
    }
    if (all || o.display.count("PIDS")) {
      if (g.procs.empty()) {
        kv(1, "Processes", "None");
      } else {
        section(1, "Processes");
        for (const ProcRow& p : g.procs) {
          kv(2, "GPU instance ID", "N/A");
          kv(2, "Compute instance ID", "N/A");
          kv(2, "Process ID", std::to_string(p.pid));
          kv(3, "Type", p.type);
          kv(3, "Name", p.name);
          kv(3, "Used GPU Memory", mib(p.mem));
        }
      }
    }
    if (all) {
      section(1, "Capabilities");
      kv(2, "EGM", "disabled");
    }
    printf("\n");
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Sortie XML (-q -x) : sous-ensemble du schéma nvsmi_device_v12.dtd
// ---------------------------------------------------------------------------
namespace {
std::string xml_escape(const std::string& s) {
  std::string r;
  for (char c : s) {
    switch (c) {
      case '&': r += "&amp;"; break;
      case '<': r += "&lt;"; break;
      case '>': r += "&gt;"; break;
      case '"': r += "&quot;"; break;
      default: r += c;
    }
  }
  return r;
}
void xt(int indent, const char* tag, const std::string& v) {
  printf("%s<%s>%s</%s>\n", std::string((size_t)indent, '\t').c_str(), tag, xml_escape(v).c_str(), tag);
}
void xo(int indent, const char* tag) { printf("%s<%s>\n", std::string((size_t)indent, '\t').c_str(), tag); }
void xc(int indent, const char* tag) { printf("%s</%s>\n", std::string((size_t)indent, '\t').c_str(), tag); }
}  // namespace

int print_xml(const SysInfo& sys, const std::vector<GpuSnap>& gpus) {
  printf("<?xml version=\"1.0\" ?>\n<!DOCTYPE nvidia_smi_log SYSTEM \"nvsmi_device_v12.dtd\">\n<nvidia_smi_log>\n");
  xt(1, "timestamp", now_ctime());
  xt(1, "driver_version", sys.driver);
  xt(1, "cuda_version", sys.cuda);
  xt(1, "attached_gpus", std::to_string(sys.count));
  for (const GpuSnap& g : gpus) {
    printf("\t<gpu id=\"%s\">\n", g.bus_id.c_str());
    xt(2, "product_name", g.name);
    xt(2, "product_brand", g.brand.ok() ? brand_name(g.brand.v) : "N/A");
    xt(2, "product_architecture", g.arch.ok() ? arch_name(g.arch.v) : "N/A");
    xt(2, "display_mode", sv_en(g.display_mode));
    xt(2, "display_active", sv_en(g.display_active));
    xt(2, "persistence_mode", sv_en(g.persistence));
    xo(2, "mig_mode");
    xt(3, "current_mig", g.mig_cur.ok() ? (g.mig_cur.v ? "Enabled" : "Disabled") : "N/A");
    xt(3, "pending_mig", g.mig_pend.ok() ? (g.mig_pend.v ? "Enabled" : "Disabled") : "N/A");
    xc(2, "mig_mode");
    xt(2, "accounting_mode", sv_en(g.accounting));
    xt(2, "serial", g.serial.ok() ? g.serial.v : "N/A");
    xt(2, "uuid", g.uuid);
    xt(2, "minor_number", sv(g.minor));
    xt(2, "vbios_version", g.vbios);
    xo(2, "pci");
    xt(3, "pci_bus", fmt("%02X", g.pci.bus));
    xt(3, "pci_device", fmt("%02X", g.pci.device));
    xt(3, "pci_domain", fmt("%04X", g.pci.domain));
    xt(3, "pci_device_id", fmt("%08X", g.pci.pciDeviceId));
    xt(3, "pci_bus_id", g.bus_id);
    xt(3, "pci_sub_system_id", fmt("%08X", g.pci.pciSubSystemId));
    xo(3, "pci_gpu_link_info");
    xo(4, "pcie_gen");
    xt(5, "max_link_gen", sv(g.pcie_gen_max));
    xt(5, "current_link_gen", sv(g.pcie_gen_cur));
    xt(5, "device_current_link_gen", sv(g.pcie_gen_cur));
    xt(5, "max_device_link_gen", sv(g.pcie_gen_gpumax));
    xt(5, "max_host_link_gen", sv(g.pcie_gen_max));
    xc(4, "pcie_gen");
    xo(4, "link_widths");
    xt(5, "max_link_width", g.pcie_width_max.ok() ? fmt("%ux", g.pcie_width_max.v) : "N/A");
    xt(5, "current_link_width", g.pcie_width_cur.ok() ? fmt("%ux", g.pcie_width_cur.v) : "N/A");
    xc(4, "link_widths");
    xc(3, "pci_gpu_link_info");
    xt(3, "tx_util", g.pcie_tx.ok() ? fmt("%u KB/s", g.pcie_tx.v) : "N/A");
    xt(3, "rx_util", g.pcie_rx.ok() ? fmt("%u KB/s", g.pcie_rx.v) : "N/A");
    xc(2, "pci");
    xt(2, "fan_speed", g.fan.ok() ? fmt("%u %%", g.fan.v) : "N/A");
    xt(2, "performance_state", g.pstate.ok() ? fmt("P%d", (int)g.pstate.v) : "N/A");
    xo(2, "fb_memory_usage");
    if (g.mem.ok()) {
      xt(3, "total", mib(g.mem.v.total));
      xt(3, "reserved", mib(g.mem.v.reserved));
      xt(3, "used", mib(g.mem.v.used));
      xt(3, "free", mib(g.mem.v.free));
    }
    xc(2, "fb_memory_usage");
    xo(2, "bar1_memory_usage");
    if (g.bar1.ok()) {
      xt(3, "total", mib(g.bar1.v.bar1Total));
      xt(3, "used", mib(g.bar1.v.bar1Used));
      xt(3, "free", mib(g.bar1.v.bar1Free));
    }
    xc(2, "bar1_memory_usage");
    xt(2, "compute_mode", g.compute_mode.ok() ? compute_mode_name(g.compute_mode.v, false) : "N/A");
    xo(2, "utilization");
    xt(3, "gpu_util", g.util.ok() ? fmt("%u %%", g.util.v.gpu) : "N/A");
    xt(3, "memory_util", g.util.ok() ? fmt("%u %%", g.util.v.memory) : "N/A");
    xt(3, "encoder_util", g.enc_util.ok() ? fmt("%u %%", g.enc_util.v) : "N/A");
    xt(3, "decoder_util", g.dec_util.ok() ? fmt("%u %%", g.dec_util.v) : "N/A");
    xc(2, "utilization");
    xo(2, "ecc_mode");
    xt(3, "current_ecc", sv_en(g.ecc_cur));
    xt(3, "pending_ecc", sv_en(g.ecc_pend));
    xc(2, "ecc_mode");
    xo(2, "temperature");
    xt(3, "gpu_temp", sv_c(g.temp));
    xt(3, "gpu_temp_max_threshold", sv_c(g.t_shutdown));
    xt(3, "gpu_temp_slow_threshold", sv_c(g.t_slowdown));
    xt(3, "gpu_temp_max_gpu_threshold", sv_c(g.t_gpu_max));
    xt(3, "gpu_target_temperature", sv_c(g.t_target));
    xt(3, "memory_temp", sv_c(g.mem_temp));
    xt(3, "gpu_temp_max_mem_threshold", sv_c(g.t_mem_max));
    xc(2, "temperature");
    xo(2, "gpu_power_readings");
    xt(3, "power_state", g.pstate.ok() ? fmt("P%d", (int)g.pstate.v) : "N/A");
    xt(3, "average_power_draw", sv_w(g.power_avg));
    xt(3, "instant_power_draw", sv_w(g.power));
    xt(3, "current_power_limit", sv_w(g.power_limit));
    xt(3, "requested_power_limit", sv_w(g.power_limit));
    xt(3, "default_power_limit", sv_w(g.power_default));
    xt(3, "min_power_limit", sv_w(g.power_min));
    xt(3, "max_power_limit", sv_w(g.power_max));
    xc(2, "gpu_power_readings");
    xo(2, "clocks");
    xt(3, "graphics_clock", sv_mhz(g.clk_gr));
    xt(3, "sm_clock", sv_mhz(g.clk_sm));
    xt(3, "mem_clock", sv_mhz(g.clk_mem));
    xt(3, "video_clock", sv_mhz(g.clk_video));
    xc(2, "clocks");
    xo(2, "max_clocks");
    xt(3, "graphics_clock", sv_mhz(g.max_gr));
    xt(3, "sm_clock", sv_mhz(g.max_sm));
    xt(3, "mem_clock", sv_mhz(g.max_mem));
    xt(3, "video_clock", sv_mhz(g.max_video));
    xc(2, "max_clocks");
    xo(2, "processes");
    for (const ProcRow& p : g.procs) {
      xo(3, "process_info");
      xt(4, "gpu_instance_id", "N/A");
      xt(4, "compute_instance_id", "N/A");
      xt(4, "pid", std::to_string(p.pid));
      xt(4, "type", p.type);
      xt(4, "process_name", p.name);
      xt(4, "used_memory", mib(p.mem));
      xc(3, "process_info");
    }
    xc(2, "processes");
    xc(1, "gpu");
  }
  printf("</nvidia_smi_log>\n");
  return 0;
}

// ---------------------------------------------------------------------------
// nvidia-smi topo -m
// ---------------------------------------------------------------------------
void print_topo(const std::vector<nvmlDevice_t>& devs) {
  // Affinité CPU (liste compacte « 0-15 »)
  auto cpu_list = [](nvmlDevice_t h) {
    unsigned long set[16] = {};
    if (nvmlDeviceGetCpuAffinity(h, 16, set) != NVML_SUCCESS) return std::string("N/A");
    std::string r;
    int start = -1;
    const int bits = 8 * (int)sizeof(unsigned long);
    for (int c = 0; c <= 16 * bits; c++) {
      bool on = c < 16 * bits && (set[c / bits] >> (c % bits)) & 1ul;
      if (on && start < 0) start = c;
      if (!on && start >= 0) {
        r += (r.empty() ? "" : ",") + (start == c - 1 ? std::to_string(start) : fmt("%d-%d", start, c - 1));
        start = -1;
      }
    }
    return r.empty() ? std::string("N/A") : r;
  };
  printf("\t");
  for (size_t i = 0; i < devs.size(); i++) printf("GPU%zu\t", i);
  printf("CPU Affinity\tNUMA Affinity\tGPU NUMA ID\n");
  for (size_t i = 0; i < devs.size(); i++) {
    printf("GPU%zu\t", i);
    for (size_t j = 0; j < devs.size(); j++) {
      if (i == j) {
        printf(" X \t");
        continue;
      }
      nvmlGpuTopologyLevel_t lvl;
      const char* s = "SYS";
      if (nvmlDeviceGetTopologyCommonAncestor(devs[i], devs[j], &lvl) == NVML_SUCCESS) {
        switch (lvl) {
          case NVML_TOPOLOGY_INTERNAL:
          case NVML_TOPOLOGY_SINGLE: s = "PIX"; break;
          case NVML_TOPOLOGY_MULTIPLE: s = "PXB"; break;
          case NVML_TOPOLOGY_HOSTBRIDGE: s = "PHB"; break;
          case NVML_TOPOLOGY_NODE: s = "NODE"; break;
          default: s = "SYS"; break;
        }
      }
      printf("%s\t", s);
    }
    printf("%s\t0\t\tN/A\n", cpu_list(devs[i]).c_str());
  }
  printf("\nLegend:\n\n"
         "  X    = Self\n"
         "  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)\n"
         "  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node\n"
         "  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)\n"
         "  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)\n"
         "  PIX  = Connection traversing at most a single PCIe bridge\n"
         "  NV#  = Connection traversing a bonded set of # NVLinks\n");
}

}  // namespace smi
