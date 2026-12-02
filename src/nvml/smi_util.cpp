// gpuemu — nvidia-smi émulé : lecture NVML et utilitaires de formatage.
#include <sys/time.h>
#include <time.h>

#include <algorithm>
#include <cstdarg>
#include <cstring>

#include "smi.h"

namespace smi {

std::string fmt(const char* f, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, f);
  vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

std::string lower(std::string s) {
  for (auto& c : s) c = (char)tolower((unsigned char)c);
  return s;
}

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> r;
  size_t pos = 0;
  while (true) {
    size_t e = s.find(sep, pos);
    std::string item = trim(s.substr(pos, e == std::string::npos ? std::string::npos : e - pos));
    if (!item.empty()) r.push_back(item);
    if (e == std::string::npos) break;
    pos = e + 1;
  }
  return r;
}

std::string now_ctime() {
  time_t t = time(nullptr);
  struct tm tmv;
  localtime_r(&t, &tmv);
  char buf[64];
  strftime(buf, sizeof buf, "%a %b %e %H:%M:%S %Y", &tmv);
  return buf;
}

std::string now_csv_stamp() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  struct tm tmv;
  localtime_r(&tv.tv_sec, &tmv);
  char buf[64];
  strftime(buf, sizeof buf, "%Y/%m/%d %H:%M:%S", &tmv);
  return fmt("%s.%03d", buf, (int)(tv.tv_usec / 1000));
}

std::string arch_name(unsigned arch) {
  switch (arch) {
    case NVML_DEVICE_ARCH_KEPLER: return "Kepler";
    case NVML_DEVICE_ARCH_MAXWELL: return "Maxwell";
    case NVML_DEVICE_ARCH_PASCAL: return "Pascal";
    case NVML_DEVICE_ARCH_VOLTA: return "Volta";
    case NVML_DEVICE_ARCH_TURING: return "Turing";
    case NVML_DEVICE_ARCH_AMPERE: return "Ampere";
    case NVML_DEVICE_ARCH_ADA: return "Ada Lovelace";
    case NVML_DEVICE_ARCH_HOPPER: return "Hopper";
    case NVML_DEVICE_ARCH_BLACKWELL: return "Blackwell";
    case NVML_DEVICE_ARCH_T23X: return "Orin";
    case NVML_DEVICE_ARCH_RUBIN: return "Rubin";
    default: return "N/A";
  }
}

std::string brand_name(nvmlBrandType_t b) {
  switch (b) {
    case NVML_BRAND_QUADRO: return "Quadro";
    case NVML_BRAND_TESLA: return "Tesla";
    case NVML_BRAND_NVS: return "NVS";
    case NVML_BRAND_GRID: return "Grid";
    case NVML_BRAND_GEFORCE: return "GeForce";
    case NVML_BRAND_TITAN: return "Titan";
    case NVML_BRAND_NVIDIA_VAPPS: return "NVIDIA Virtual Applications";
    case NVML_BRAND_NVIDIA_VPC: return "NVIDIA Virtual PC";
    case NVML_BRAND_NVIDIA_VCS: return "NVIDIA Virtual Compute Server";
    case NVML_BRAND_NVIDIA_VWS: return "NVIDIA RTX Virtual Workstation";
    case NVML_BRAND_NVIDIA_CLOUD_GAMING: return "NVIDIA Cloud Gaming";
    case NVML_BRAND_QUADRO_RTX: return "Quadro RTX";
    case NVML_BRAND_NVIDIA_RTX: return "NVIDIA RTX";
    case NVML_BRAND_NVIDIA: return "NVIDIA";
    case NVML_BRAND_GEFORCE_RTX: return "GeForce RTX";
    case NVML_BRAND_TITAN_RTX: return "Titan RTX";
    default: return "Unknown";
  }
}

std::string compute_mode_name(nvmlComputeMode_t m, bool table) {
  switch (m) {
    case NVML_COMPUTEMODE_DEFAULT: return "Default";
    case NVML_COMPUTEMODE_EXCLUSIVE_THREAD: return table ? "E. Thread" : "Exclusive_Thread";
    case NVML_COMPUTEMODE_PROHIBITED: return "Prohibited";
    case NVML_COMPUTEMODE_EXCLUSIVE_PROCESS: return table ? "E. Process" : "Exclusive_Process";
    default: return "Unknown";
  }
}

std::string enabled(nvmlEnableState_t s) { return s == NVML_FEATURE_ENABLED ? "Enabled" : "Disabled"; }

std::string mib(unsigned long long bytes) { return fmt("%llu MiB", bytes >> 20); }

std::string watts(unsigned mw) { return fmt("%.2f W", mw / 1000.0); }

std::string trunc_left(const std::string& s, size_t w) {
  if (s.size() <= w) return s;
  if (w <= 3) return s.substr(s.size() - w);
  return "..." + s.substr(s.size() - (w - 3));
}

std::vector<nvmlDevice_t> all_devices() {
  std::vector<nvmlDevice_t> r;
  unsigned n = 0;
  if (nvmlDeviceGetCount_v2(&n) != NVML_SUCCESS) return r;
  for (unsigned i = 0; i < n; i++) {
    nvmlDevice_t h;
    if (nvmlDeviceGetHandleByIndex_v2(i, &h) == NVML_SUCCESS) r.push_back(h);
  }
  return r;
}

// Accepte un index, un UUID ("GPU-..."), une adresse PCI ou un numéro de série.
static bool resolve_one(const std::string& id, nvmlDevice_t& h) {
  bool digits = !id.empty() && std::all_of(id.begin(), id.end(), [](char c) { return c >= '0' && c <= '9'; });
  if (digits && id.size() < 6) return nvmlDeviceGetHandleByIndex_v2((unsigned)std::stoul(id), &h) == NVML_SUCCESS;
  if (nvmlDeviceGetHandleByUUID(id.c_str(), &h) == NVML_SUCCESS) return true;
  if (id.find(':') != std::string::npos && nvmlDeviceGetHandleByPciBusId_v2(id.c_str(), &h) == NVML_SUCCESS) return true;
  if (nvmlDeviceGetHandleBySerial(id.c_str(), &h) == NVML_SUCCESS) return true;
  return false;
}

bool select_devices(const std::vector<std::string>& ids, std::vector<nvmlDevice_t>& out) {
  out.clear();
  if (ids.empty()) {
    out = all_devices();
    return true;
  }
  for (auto& id : ids) {
    nvmlDevice_t h;
    if (!resolve_one(id, h)) return false;
    if (std::find(out.begin(), out.end(), h) == out.end()) out.push_back(h);
  }
  // nvidia-smi affiche toujours les GPU dans l'ordre de leurs index
  std::sort(out.begin(), out.end(), [](nvmlDevice_t a, nvmlDevice_t b) {
    unsigned ia = 0, ib = 0;
    nvmlDeviceGetIndex(a, &ia);
    nvmlDeviceGetIndex(b, &ib);
    return ia < ib;
  });
  return true;
}

SysInfo sys_info() {
  SysInfo s;
  char buf[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = {};
  if (nvmlSystemGetDriverVersion(buf, sizeof buf) == NVML_SUCCESS) s.driver = buf;
  if (nvmlSystemGetNVMLVersion(buf, sizeof buf) == NVML_SUCCESS) s.nvml_version = buf;
  int cuda = 0;
  if (nvmlSystemGetCudaDriverVersion_v2(&cuda) == NVML_SUCCESS)
    s.cuda = fmt("%d.%d", cuda / 1000, (cuda % 1000) / 10);
  else
    s.cuda = "N/A";
  nvmlDeviceGetCount_v2(&s.count);
  return s;
}

static Val<std::string> str_val(nvmlReturn_t r, const char* buf) {
  Val<std::string> v;
  v.r = r;
  if (r == NVML_SUCCESS) v.v = buf;
  return v;
}

GpuSnap snapshot(nvmlDevice_t h) {
  GpuSnap s;
  s.h = h;
  char buf[256];
  nvmlDeviceGetIndex(h, &s.index);
  if (nvmlDeviceGetName(h, buf, sizeof buf) == NVML_SUCCESS) s.name = buf;
  if (nvmlDeviceGetUUID(h, buf, sizeof buf) == NVML_SUCCESS) s.uuid = buf;
  if (nvmlDeviceGetVbiosVersion(h, buf, sizeof buf) == NVML_SUCCESS) s.vbios = buf;
  if (nvmlDeviceGetInforomImageVersion(h, buf, sizeof buf) == NVML_SUCCESS) s.inforom_img = buf;
  s.serial = str_val(nvmlDeviceGetSerial(h, buf, sizeof buf), buf);
  s.inforom_oem = str_val(nvmlDeviceGetInforomVersion(h, NVML_INFOROM_OEM, buf, sizeof buf), buf);
  s.inforom_ecc = str_val(nvmlDeviceGetInforomVersion(h, NVML_INFOROM_ECC, buf, sizeof buf), buf);
  s.inforom_pwr = str_val(nvmlDeviceGetInforomVersion(h, NVML_INFOROM_POWER, buf, sizeof buf), buf);
  char gsp[NVML_GSP_FIRMWARE_VERSION_BUF_SIZE] = {};
  s.gsp_version = str_val(nvmlDeviceGetGspFirmwareVersion(h, gsp), gsp);
  nvmlDeviceGetPciInfo_v3(h, &s.pci);
  s.bus_id = s.pci.busId;
  s.pciext.v.version = nvmlPciInfoExt_v1;
  s.pciext.r = nvmlDeviceGetPciInfoExt(h, &s.pciext.v);
  s.brand.r = nvmlDeviceGetBrand(h, &s.brand.v);
  s.arch.r = nvmlDeviceGetArchitecture(h, &s.arch.v);
  s.persistence.r = nvmlDeviceGetPersistenceMode(h, &s.persistence.v);
  s.display_mode.r = nvmlDeviceGetDisplayMode(h, &s.display_mode.v);
  s.display_active.r = nvmlDeviceGetDisplayActive(h, &s.display_active.v);
  s.accounting.r = nvmlDeviceGetAccountingMode(h, &s.accounting.v);
  s.accounting_buf.r = nvmlDeviceGetAccountingBufferSize(h, &s.accounting_buf.v);
  s.minor.r = nvmlDeviceGetMinorNumber(h, &s.minor.v);
  s.board_id.r = nvmlDeviceGetBoardId(h, &s.board_id.v);
  s.multi_gpu.r = nvmlDeviceGetMultiGpuBoard(h, &s.multi_gpu.v);
  s.module_id.r = nvmlDeviceGetModuleId(h, &s.module_id.v);
  s.cc_major.r = nvmlDeviceGetCudaComputeCapability(h, &s.cc_major.v, &s.cc_minor.v);
  s.cc_minor.r = s.cc_major.r;
  s.pcie_gen_cur.r = nvmlDeviceGetCurrPcieLinkGeneration(h, &s.pcie_gen_cur.v);
  s.pcie_gen_max.r = nvmlDeviceGetMaxPcieLinkGeneration(h, &s.pcie_gen_max.v);
  s.pcie_gen_gpumax.r = nvmlDeviceGetGpuMaxPcieLinkGeneration(h, &s.pcie_gen_gpumax.v);
  s.pcie_width_cur.r = nvmlDeviceGetCurrPcieLinkWidth(h, &s.pcie_width_cur.v);
  s.pcie_width_max.r = nvmlDeviceGetMaxPcieLinkWidth(h, &s.pcie_width_max.v);
  s.pcie_tx.r = nvmlDeviceGetPcieThroughput(h, NVML_PCIE_UTIL_TX_BYTES, &s.pcie_tx.v);
  s.pcie_rx.r = nvmlDeviceGetPcieThroughput(h, NVML_PCIE_UTIL_RX_BYTES, &s.pcie_rx.v);
  s.pcie_replay.r = nvmlDeviceGetPcieReplayCounter(h, &s.pcie_replay.v);
  s.num_fans.r = nvmlDeviceGetNumFans(h, &s.num_fans.v);
  s.fan.r = nvmlDeviceGetFanSpeed(h, &s.fan.v);
  s.temp.r = nvmlDeviceGetTemperature(h, NVML_TEMPERATURE_GPU, &s.temp.v);
  {
    nvmlMarginTemperature_t m{};
    m.version = nvmlMarginTemperature_v1;
    s.margin.r = nvmlDeviceGetMarginTemperature(h, &m);
    s.margin.v = m.marginTemperature;
  }
  s.t_shutdown.r = nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_SHUTDOWN, &s.t_shutdown.v);
  s.t_slowdown.r = nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN, &s.t_slowdown.v);
  s.t_gpu_max.r = nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_GPU_MAX, &s.t_gpu_max.v);
  s.t_mem_max.r = nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_MEM_MAX, &s.t_mem_max.v);
  s.t_target.r = nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_CURR, &s.t_target.v);
  {
    nvmlFieldValue_t fv[3]{};
    fv[0].fieldId = NVML_FI_DEV_MEMORY_TEMP;
    fv[1].fieldId = NVML_FI_DEV_POWER_AVERAGE;
    fv[2].fieldId = NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION;
    if (nvmlDeviceGetFieldValues(h, 3, fv) == NVML_SUCCESS) {
      s.mem_temp.r = fv[0].nvmlReturn;
      s.mem_temp.v = fv[0].value.uiVal;
      s.power_avg.r = fv[1].nvmlReturn;
      s.power_avg.v = fv[1].value.uiVal;
      s.energy.r = fv[2].nvmlReturn;
      s.energy.v = fv[2].value.ullVal;
    }
  }
  s.pstate.r = nvmlDeviceGetPerformanceState(h, &s.pstate.v);
  s.power.r = nvmlDeviceGetPowerUsage(h, &s.power.v);
  s.power_mgmt.r = nvmlDeviceGetPowerManagementMode(h, &s.power_mgmt.v);
  s.power_limit.r = nvmlDeviceGetPowerManagementLimit(h, &s.power_limit.v);
  s.power_default.r = nvmlDeviceGetPowerManagementDefaultLimit(h, &s.power_default.v);
  s.power_min.r = nvmlDeviceGetPowerManagementLimitConstraints(h, &s.power_min.v, &s.power_max.v);
  s.power_max.r = s.power_min.r;
  s.power_enforced.r = nvmlDeviceGetEnforcedPowerLimit(h, &s.power_enforced.v);
  s.mem.v.version = nvmlMemory_v2;
  s.mem.r = nvmlDeviceGetMemoryInfo_v2(h, &s.mem.v);
  s.bar1.r = nvmlDeviceGetBAR1MemoryInfo(h, &s.bar1.v);
  s.util.r = nvmlDeviceGetUtilizationRates(h, &s.util.v);
  unsigned period;
  s.enc_util.r = nvmlDeviceGetEncoderUtilization(h, &s.enc_util.v, &period);
  s.dec_util.r = nvmlDeviceGetDecoderUtilization(h, &s.dec_util.v, &period);
  s.jpg_util.r = nvmlDeviceGetJpgUtilization(h, &s.jpg_util.v, &period);
  s.ofa_util.r = nvmlDeviceGetOfaUtilization(h, &s.ofa_util.v, &period);
  s.enc_sessions.r = nvmlDeviceGetEncoderStats(h, &s.enc_sessions.v, &s.enc_fps.v, &s.enc_latency.v);
  s.enc_fps.r = s.enc_latency.r = s.enc_sessions.r;
  s.fbc.r = nvmlDeviceGetFBCStats(h, &s.fbc.v);
  s.compute_mode.r = nvmlDeviceGetComputeMode(h, &s.compute_mode.v);
  s.mig_cur.r = nvmlDeviceGetMigMode(h, &s.mig_cur.v, &s.mig_pend.v);
  s.mig_pend.r = s.mig_cur.r;
  s.ecc_cur.r = nvmlDeviceGetEccMode(h, &s.ecc_cur.v, &s.ecc_pend.v);
  s.ecc_pend.r = s.ecc_cur.r;
  s.ecc_vol_cor.r =
      nvmlDeviceGetTotalEccErrors(h, NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_VOLATILE_ECC, &s.ecc_vol_cor.v);
  s.ecc_vol_unc.r =
      nvmlDeviceGetTotalEccErrors(h, NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_VOLATILE_ECC, &s.ecc_vol_unc.v);
  s.ecc_agg_cor.r =
      nvmlDeviceGetTotalEccErrors(h, NVML_MEMORY_ERROR_TYPE_CORRECTED, NVML_AGGREGATE_ECC, &s.ecc_agg_cor.v);
  s.ecc_agg_unc.r =
      nvmlDeviceGetTotalEccErrors(h, NVML_MEMORY_ERROR_TYPE_UNCORRECTED, NVML_AGGREGATE_ECC, &s.ecc_agg_unc.v);
  s.retired_sbe.r = nvmlDeviceGetRetiredPages(h, NVML_PAGE_RETIREMENT_CAUSE_MULTIPLE_SINGLE_BIT_ECC_ERRORS,
                                              &s.retired_sbe.v, nullptr);
  s.retired_dbe.r = nvmlDeviceGetRetiredPages(h, NVML_PAGE_RETIREMENT_CAUSE_DOUBLE_BIT_ECC_ERROR, &s.retired_dbe.v,
                                              nullptr);
  s.retired_pending.r = nvmlDeviceGetRetiredPagesPendingStatus(h, &s.retired_pending.v);
  s.remap_cor.r = nvmlDeviceGetRemappedRows(h, &s.remap_cor.v, &s.remap_unc.v, &s.remap_pending.v, &s.remap_failure.v);
  s.remap_unc.r = s.remap_pending.r = s.remap_failure.r = s.remap_cor.r;
  s.remap_hist.r = nvmlDeviceGetRowRemapperHistogram(h, &s.remap_hist.v);
  s.clk_gr.r = nvmlDeviceGetClockInfo(h, NVML_CLOCK_GRAPHICS, &s.clk_gr.v);
  s.clk_sm.r = nvmlDeviceGetClockInfo(h, NVML_CLOCK_SM, &s.clk_sm.v);
  s.clk_mem.r = nvmlDeviceGetClockInfo(h, NVML_CLOCK_MEM, &s.clk_mem.v);
  s.clk_video.r = nvmlDeviceGetClockInfo(h, NVML_CLOCK_VIDEO, &s.clk_video.v);
  s.max_gr.r = nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_GRAPHICS, &s.max_gr.v);
  s.max_sm.r = nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_SM, &s.max_sm.v);
  s.max_mem.r = nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_MEM, &s.max_mem.v);
  s.max_video.r = nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_VIDEO, &s.max_video.v);
  s.app_gr.r = nvmlDeviceGetApplicationsClock(h, NVML_CLOCK_GRAPHICS, &s.app_gr.v);
  s.app_mem.r = nvmlDeviceGetApplicationsClock(h, NVML_CLOCK_MEM, &s.app_mem.v);
  s.def_app_gr.r = nvmlDeviceGetDefaultApplicationsClock(h, NVML_CLOCK_GRAPHICS, &s.def_app_gr.v);
  s.def_app_mem.r = nvmlDeviceGetDefaultApplicationsClock(h, NVML_CLOCK_MEM, &s.def_app_mem.v);
  s.boost_gr.r = nvmlDeviceGetMaxCustomerBoostClock(h, NVML_CLOCK_GRAPHICS, &s.boost_gr.v);
  s.reasons.r = nvmlDeviceGetCurrentClocksEventReasons(h, &s.reasons.v);
  s.reasons_supported.r = nvmlDeviceGetSupportedClocksEventReasons(h, &s.reasons_supported.v);
  s.virt_mode.r = nvmlDeviceGetVirtualizationMode(h, &s.virt_mode.v);
  unsigned gsp_default = 0;
  s.gsp_mode.r = nvmlDeviceGetGspFirmwareMode(h, &s.gsp_mode.v, &gsp_default);

  // Processus de calcul
  unsigned n = 0;
  std::vector<nvmlProcessInfo_t> infos;
  nvmlReturn_t r = nvmlDeviceGetComputeRunningProcesses_v3(h, &n, nullptr);
  if (r == NVML_ERROR_INSUFFICIENT_SIZE) {
    n += 8;
    infos.resize(n);
    r = nvmlDeviceGetComputeRunningProcesses_v3(h, &n, infos.data());
    infos.resize(r == NVML_SUCCESS ? n : 0);
  }
  for (auto& pi : infos) {
    ProcRow p;
    p.gpu = s.index;
    p.pid = pi.pid;
    p.mem = pi.usedGpuMemory;
    if (nvmlSystemGetProcessName(pi.pid, buf, sizeof buf) == NVML_SUCCESS) p.name = buf;
    else p.name = "N/A";
    s.procs.push_back(p);
  }
  return s;
}

}  // namespace smi
