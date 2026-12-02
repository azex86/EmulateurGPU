// gpuemu — nvidia-smi émulé : --query-gpu / --query-compute-apps (format CSV).
#include <functional>
#include <optional>

#include "smi.h"

namespace smi {

namespace {

using Opt = std::optional<std::string>;
using Getter = std::function<Opt(const GpuSnap&, const SysInfo&)>;

struct FieldDef {
  std::vector<const char*> names;  // le premier est le nom canonique (en-tête CSV)
  const char* unit;                // "" si aucune unité
  const char* help;
  Getter get;
};

Opt na() { return std::nullopt; }
template <class T>
Opt num(const Val<T>& v) {
  if (!v.ok()) return na();
  return std::to_string(v.v);
}
Opt mhz(const Val<unsigned>& v) { return num(v); }
Opt pw(const Val<unsigned>& v) {
  if (!v.ok()) return na();
  return fmt("%.2f", v.v / 1000.0);
}
Opt en(const Val<nvmlEnableState_t>& v) {
  if (!v.ok()) return na();
  return enabled(v.v);
}
Opt reason(const GpuSnap& g, unsigned long long bit) {
  if (!g.reasons.ok()) return na();
  return std::string((g.reasons.v & bit) ? "Active" : "Not Active");
}

const std::vector<FieldDef>& gpu_fields() {
  static const std::vector<FieldDef> f = {
      {{"timestamp"}, "", "The timestamp of when the query was made in format \"YYYY/MM/DD HH:MM:SS.msec\".",
       [](auto&, auto&) -> Opt { return now_csv_stamp(); }},
      {{"driver_version"}, "", "The version of the installed NVIDIA display driver. This is an alphanumeric string.",
       [](auto&, auto& s) -> Opt { return s.driver; }},
      {{"vgpu_driver_capability.heterogenous_multivGPU"}, "",
       "If set, the vGPU software package supports running heterogeneous vGPU types on a GPU.",
       [](auto&, auto&) -> Opt { return na(); }},
      {{"count"}, "", "The number of NVIDIA GPUs in the system.",
       [](auto&, auto& s) -> Opt { return std::to_string(s.count); }},
      {{"name", "gpu_name"}, "", "The official product name of the GPU. This is an alphanumeric string.",
       [](auto& g, auto&) -> Opt { return g.name; }},
      {{"serial", "gpu_serial"}, "",
       "This number matches the serial number physically printed on each board. It is a globally unique immutable "
       "alphanumeric value.",
       [](auto& g, auto&) -> Opt { return g.serial.ok() ? Opt(g.serial.v) : na(); }},
      {{"uuid", "gpu_uuid"}, "",
       "This value is the globally unique immutable alphanumeric identifier of the GPU. It does not correspond to any "
       "physical label on the board.",
       [](auto& g, auto&) -> Opt { return g.uuid; }},
      {{"pci.bus_id", "gpu_bus_id"}, "", "PCI bus id as \"domain:bus:device.function\", in hex.",
       [](auto& g, auto&) -> Opt { return g.bus_id; }},
      {{"pci.domain"}, "", "PCI domain number, in hex.",
       [](auto& g, auto&) -> Opt { return fmt("0x%04X", g.pci.domain); }},
      {{"pci.bus"}, "", "PCI bus number, in hex.", [](auto& g, auto&) -> Opt { return fmt("0x%02X", g.pci.bus); }},
      {{"pci.device"}, "", "PCI device number, in hex.",
       [](auto& g, auto&) -> Opt { return fmt("0x%02X", g.pci.device); }},
      {{"pci.device_id"}, "", "PCI vendor device id, in hex",
       [](auto& g, auto&) -> Opt { return fmt("0x%08X", g.pci.pciDeviceId); }},
      {{"pci.sub_device_id"}, "", "PCI Sub System id, in hex",
       [](auto& g, auto&) -> Opt { return fmt("0x%08X", g.pci.pciSubSystemId); }},
      {{"pci.baseClass"}, "", "PCI Base Classcode, in hex",
       [](auto& g, auto&) -> Opt { return g.pciext.ok() ? Opt(fmt("0x%X", g.pciext.v.baseClass)) : na(); }},
      {{"pci.subClass"}, "", "PCI Sub Classcode, in hex",
       [](auto& g, auto&) -> Opt { return g.pciext.ok() ? Opt(fmt("0x%X", g.pciext.v.subClass)) : na(); }},
      {{"pcie.link.gen.current", "pcie.link.gen.gpucurrent"}, "",
       "The current PCI-E link generation. These may be reduced when the GPU is not in use.",
       [](auto& g, auto&) { return num(g.pcie_gen_cur); }},
      {{"pcie.link.gen.max"}, "",
       "The maximum PCI-E link generation possible with this GPU and system configuration.",
       [](auto& g, auto&) { return num(g.pcie_gen_max); }},
      {{"pcie.link.gen.gpumax"}, "", "The maximum PCI-E link generation supported by this GPU.",
       [](auto& g, auto&) { return num(g.pcie_gen_gpumax); }},
      {{"pcie.link.gen.hostmax"}, "", "The maximum PCI-E link generation supported by the root port.",
       [](auto& g, auto&) { return num(g.pcie_gen_max); }},
      {{"pcie.link.width.current"}, "", "The current PCI-E link width. These may be reduced when the GPU is not in use.",
       [](auto& g, auto&) { return num(g.pcie_width_cur); }},
      {{"pcie.link.width.max"}, "",
       "The maximum PCI-E link width possible with this GPU and system configuration.",
       [](auto& g, auto&) { return num(g.pcie_width_max); }},
      {{"index"}, "", "Zero based index of the GPU. Can change at each boot.",
       [](auto& g, auto&) -> Opt { return std::to_string(g.index); }},
      {{"display_mode"}, "", "A flag that indicates whether a physical display is initialized on the GPU.",
       [](auto& g, auto&) { return en(g.display_mode); }},
      {{"display_active"}, "", "A flag that indicates whether a display is initialized on the GPU's.",
       [](auto& g, auto&) { return en(g.display_active); }},
      {{"persistence_mode"}, "", "A flag that indicates whether persistence mode is enabled for the GPU.",
       [](auto& g, auto&) { return en(g.persistence); }},
      {{"addressing_mode"}, "", "A field that indicates the addressing mode of the GPU.",
       [](auto&, auto&) -> Opt { return std::string("None"); }},
      {{"accounting.mode"}, "", "A flag that indicates whether accounting mode is enabled for the GPU.",
       [](auto& g, auto&) { return en(g.accounting); }},
      {{"accounting.buffer_size"}, "",
       "The size of the circular buffer that holds list of processes that can be queried for accounting stats.",
       [](auto& g, auto&) { return num(g.accounting_buf); }},
      {{"driver_model.current"}, "", "The driver model currently in use. Always \"N/A\" on Linux.",
       [](auto&, auto&) { return na(); }},
      {{"driver_model.pending"}, "", "The driver model that will be used on the next reboot. Always \"N/A\" on Linux.",
       [](auto&, auto&) { return na(); }},
      {{"vbios_version"}, "", "The BIOS of the GPU board.", [](auto& g, auto&) -> Opt { return g.vbios; }},
      {{"inforom.img", "inforom.image"}, "", "Global version of the infoROM image.",
       [](auto& g, auto&) -> Opt { return g.inforom_img.empty() ? na() : Opt(g.inforom_img); }},
      {{"inforom.oem"}, "", "Version for the OEM configuration data.",
       [](auto& g, auto&) { return g.inforom_oem.ok() ? Opt(g.inforom_oem.v) : na(); }},
      {{"inforom.ecc"}, "", "Version for the ECC recording data.",
       [](auto& g, auto&) { return g.inforom_ecc.ok() ? Opt(g.inforom_ecc.v) : na(); }},
      {{"inforom.pwr", "inforom.power"}, "", "Version for the power management data.",
       [](auto& g, auto&) { return g.inforom_pwr.ok() ? Opt(g.inforom_pwr.v) : na(); }},
      {{"gom.current", "gpu_operation_mode.current"}, "", "The GOM currently in use.",
       [](auto&, auto&) { return na(); }},
      {{"gom.pending", "gpu_operation_mode.pending"}, "", "The GOM that will be used on the next reboot.",
       [](auto&, auto&) { return na(); }},
      {{"fan.speed"}, "%",
       "The fan speed value is the percent of the product's maximum noise tolerance fan speed that the device's fan "
       "is currently intended to run at.",
       [](auto& g, auto&) { return num(g.fan); }},
      {{"pstate"}, "", "The current performance state for the GPU. States range from P0 (maximum performance) to P12 "
                       "(minimum performance).",
       [](auto& g, auto&) -> Opt {
         if (!g.pstate.ok() || g.pstate.v == NVML_PSTATE_UNKNOWN) return na();
         return fmt("P%d", (int)g.pstate.v);
       }},
      {{"clocks_event_reasons.supported", "clocks_throttle_reasons.supported"}, "",
       "Bitmask of supported clock event reasons.",
       [](auto& g, auto&) -> Opt {
         return g.reasons_supported.ok() ? Opt(fmt("0x%016llX", g.reasons_supported.v)) : na();
       }},
      {{"clocks_event_reasons.active", "clocks_throttle_reasons.active"}, "", "Bitmask of active clock event reasons.",
       [](auto& g, auto&) -> Opt { return g.reasons.ok() ? Opt(fmt("0x%016llX", g.reasons.v)) : na(); }},
      {{"clocks_event_reasons.gpu_idle", "clocks_throttle_reasons.gpu_idle"}, "",
       "Nothing is running on the GPU and the clocks are dropping to Idle state.",
       [](auto& g, auto&) { return reason(g, nvmlClocksEventReasonGpuIdle); }},
      {{"clocks_event_reasons.applications_clocks_setting", "clocks_throttle_reasons.applications_clocks_setting"}, "",
       "GPU clocks are limited by applications clocks setting.",
       [](auto& g, auto&) { return reason(g, nvmlClocksEventReasonApplicationsClocksSetting); }},
      {{"clocks_event_reasons.sw_power_cap", "clocks_throttle_reasons.sw_power_cap"}, "",
       "SW Power Scaling algorithm is reducing the clocks below requested clocks.",
       [](auto& g, auto&) { return reason(g, nvmlClocksEventReasonSwPowerCap); }},
      {{"clocks_event_reasons.hw_slowdown", "clocks_throttle_reasons.hw_slowdown"}, "",
       "HW Slowdown (reducing the core clocks by a factor of 2 or more) is engaged.",
       [](auto& g, auto&) { return reason(g, nvmlClocksThrottleReasonHwSlowdown); }},
      {{"clocks_event_reasons.hw_thermal_slowdown", "clocks_throttle_reasons.hw_thermal_slowdown"}, "",
       "HW Thermal Slowdown is engaged.",
       [](auto& g, auto&) { return reason(g, nvmlClocksThrottleReasonHwThermalSlowdown); }},
      {{"clocks_event_reasons.hw_power_brake_slowdown", "clocks_throttle_reasons.hw_power_brake_slowdown"}, "",
       "HW Power Brake Slowdown is engaged.",
       [](auto& g, auto&) { return reason(g, nvmlClocksThrottleReasonHwPowerBrakeSlowdown); }},
      {{"clocks_event_reasons.sw_thermal_slowdown", "clocks_throttle_reasons.sw_thermal_slowdown"}, "",
       "SW Thermal capping algorithm is reducing clocks below requested clocks.",
       [](auto& g, auto&) { return reason(g, nvmlClocksEventReasonSwThermalSlowdown); }},
      {{"clocks_event_reasons.sync_boost", "clocks_throttle_reasons.sync_boost"}, "",
       "Sync Boost: this GPU has been added to a Sync boost group with nvidia-smi or DCGM.",
       [](auto& g, auto&) { return reason(g, nvmlClocksEventReasonSyncBoost); }},
      {{"memory.total"}, "MiB", "Total installed GPU memory.",
       [](auto& g, auto&) -> Opt { return g.mem.ok() ? Opt(std::to_string(g.mem.v.total >> 20)) : na(); }},
      {{"memory.reserved"}, "MiB", "Total memory reserved by the NVIDIA driver and firmware.",
       [](auto& g, auto&) -> Opt { return g.mem.ok() ? Opt(std::to_string(g.mem.v.reserved >> 20)) : na(); }},
      {{"memory.used"}, "MiB", "Total memory allocated by active contexts.",
       [](auto& g, auto&) -> Opt { return g.mem.ok() ? Opt(std::to_string(g.mem.v.used >> 20)) : na(); }},
      {{"memory.free"}, "MiB", "Total free memory.",
       [](auto& g, auto&) -> Opt { return g.mem.ok() ? Opt(std::to_string(g.mem.v.free >> 20)) : na(); }},
      {{"compute_mode"}, "",
       "The compute mode flag indicates whether individual or multiple compute applications may run on the GPU.",
       [](auto& g, auto&) -> Opt {
         return g.compute_mode.ok() ? Opt(compute_mode_name(g.compute_mode.v, false)) : na();
       }},
      {{"compute_cap"}, "", "The CUDA Compute Capability, represented as Major DOT Minor.",
       [](auto& g, auto&) -> Opt {
         return g.cc_major.ok() ? Opt(fmt("%d.%d", g.cc_major.v, g.cc_minor.v)) : na();
       }},
      {{"utilization.gpu"}, "%",
       "Percent of time over the past sample period during which one or more kernels was executing on the GPU.",
       [](auto& g, auto&) -> Opt { return g.util.ok() ? Opt(std::to_string(g.util.v.gpu)) : na(); }},
      {{"utilization.memory"}, "%",
       "Percent of time over the past sample period during which global (device) memory was being read or written.",
       [](auto& g, auto&) -> Opt { return g.util.ok() ? Opt(std::to_string(g.util.v.memory)) : na(); }},
      {{"utilization.encoder"}, "%", "Percent of time over the past sample period during which the GPU's video "
                                     "encoder was being used.",
       [](auto& g, auto&) { return num(g.enc_util); }},
      {{"utilization.decoder"}, "%", "Percent of time over the past sample period during which the GPU's video "
                                     "decoder was being used.",
       [](auto& g, auto&) { return num(g.dec_util); }},
      {{"utilization.jpeg"}, "%", "Percent of time over the past sample period during which the GPU's JPEG decoder "
                                  "was being used.",
       [](auto& g, auto&) { return num(g.jpg_util); }},
      {{"utilization.ofa"}, "%", "Percent of time over the past sample period during which the GPU's OFA (Optical "
                                 "Flow Accelerator) was being used.",
       [](auto& g, auto&) { return num(g.ofa_util); }},
      {{"encoder.stats.sessionCount"}, "", "Number of encoder sessions running on the GPU.",
       [](auto& g, auto&) { return num(g.enc_sessions); }},
      {{"encoder.stats.averageFps"}, "", "Average FPS of all sessions running on the GPU.",
       [](auto& g, auto&) { return num(g.enc_fps); }},
      {{"encoder.stats.averageLatency"}, "", "Average latency in microseconds of all sessions running on the GPU.",
       [](auto& g, auto&) { return num(g.enc_latency); }},
      {{"ecc.mode.current"}, "", "The ECC mode that the GPU is currently operating under.",
       [](auto& g, auto&) { return en(g.ecc_cur); }},
      {{"ecc.mode.pending"}, "", "The ECC mode that the GPU will operate under after the next reboot.",
       [](auto& g, auto&) { return en(g.ecc_pend); }},
      {{"ecc.errors.corrected.volatile.total"}, "", "Total errors detected across entire chip (volatile).",
       [](auto& g, auto&) { return num(g.ecc_vol_cor); }},
      {{"ecc.errors.corrected.aggregate.total"}, "", "Total errors detected across entire chip (aggregate).",
       [](auto& g, auto&) { return num(g.ecc_agg_cor); }},
      {{"ecc.errors.uncorrected.volatile.total"}, "", "Total errors detected across entire chip (volatile).",
       [](auto& g, auto&) { return num(g.ecc_vol_unc); }},
      {{"ecc.errors.uncorrected.aggregate.total"}, "", "Total errors detected across entire chip (aggregate).",
       [](auto& g, auto&) { return num(g.ecc_agg_unc); }},
      {{"retired_pages.single_bit_ecc.count", "retired_pages.sbe"}, "",
       "The number of GPU device memory pages that have been retired due to multiple single bit ECC errors.",
       [](auto& g, auto&) { return num(g.retired_sbe); }},
      {{"retired_pages.double_bit.count", "retired_pages.dbe"}, "",
       "The number of GPU device memory pages that have been retired due to a double bit ECC error.",
       [](auto& g, auto&) { return num(g.retired_dbe); }},
      {{"retired_pages.pending"}, "", "Checks if any GPU device memory pages are pending retirement on the next reboot.",
       [](auto& g, auto&) -> Opt {
         if (!g.retired_pending.ok()) return na();
         return std::string(g.retired_pending.v == NVML_FEATURE_ENABLED ? "Yes" : "No");
       }},
      {{"remapped_rows.correctable"}, "", "Number of rows remapped due to correctable errors.",
       [](auto& g, auto&) { return num(g.remap_cor); }},
      {{"remapped_rows.uncorrectable"}, "", "Number of rows remapped due to uncorrectable errors.",
       [](auto& g, auto&) { return num(g.remap_unc); }},
      {{"remapped_rows.pending"}, "", "Whether or not a row remapping is pending.",
       [](auto& g, auto&) -> Opt {
         if (!g.remap_pending.ok()) return na();
         return std::string(g.remap_pending.v ? "Yes" : "No");
       }},
      {{"remapped_rows.failure"}, "", "Whether or not a row remapping has failed in the past.",
       [](auto& g, auto&) -> Opt {
         if (!g.remap_failure.ok()) return na();
         return std::string(g.remap_failure.v ? "Yes" : "No");
       }},
      {{"temperature.gpu"}, "", "Core GPU temperature. in degrees C.", [](auto& g, auto&) { return num(g.temp); }},
      {{"temperature.gpu.tlimit"}, "",
       "GPU T.Limit temperature, in degrees C. Difference between current temperature and maximum operating "
       "temperature.",
       [](auto& g, auto&) { return num(g.margin); }},
      {{"temperature.memory"}, "", "HBM memory temperature. in degrees C.",
       [](auto& g, auto&) { return num(g.mem_temp); }},
      {{"power.management"}, "", "A flag that indicates whether power management is enabled.",
       [](auto& g, auto&) { return en(g.power_mgmt); }},
      {{"power.draw"}, "W", "The last measured power draw for the entire board, in watts.",
       [](auto& g, auto&) { return pw(g.power); }},
      {{"power.draw.average"}, "W", "The last measured average power draw for the entire board, in watts.",
       [](auto& g, auto&) { return pw(g.power_avg); }},
      {{"power.draw.instant"}, "W", "The last measured instant power draw for the entire board, in watts.",
       [](auto& g, auto&) { return pw(g.power); }},
      {{"power.limit"}, "W", "The software power limit in watts.", [](auto& g, auto&) { return pw(g.power_limit); }},
      {{"enforced.power.limit"}, "W", "The power management algorithm's power ceiling, in watts.",
       [](auto& g, auto&) { return pw(g.power_enforced); }},
      {{"power.default_limit"}, "W", "The default power management algorithm's power ceiling, in watts.",
       [](auto& g, auto&) { return pw(g.power_default); }},
      {{"power.min_limit"}, "W", "The minimum value in watts that power limit can be set to.",
       [](auto& g, auto&) { return pw(g.power_min); }},
      {{"power.max_limit"}, "W", "The maximum value in watts that power limit can be set to.",
       [](auto& g, auto&) { return pw(g.power_max); }},
      {{"clocks.current.graphics", "clocks.gr"}, "MHz", "Current frequency of graphics (shader) clock.",
       [](auto& g, auto&) { return mhz(g.clk_gr); }},
      {{"clocks.current.sm", "clocks.sm"}, "MHz", "Current frequency of SM (Streaming Multiprocessor) clock.",
       [](auto& g, auto&) { return mhz(g.clk_sm); }},
      {{"clocks.current.memory", "clocks.mem"}, "MHz", "Current frequency of memory clock.",
       [](auto& g, auto&) { return mhz(g.clk_mem); }},
      {{"clocks.current.video", "clocks.video"}, "MHz", "Current frequency of video encoder/decoder clock.",
       [](auto& g, auto&) { return mhz(g.clk_video); }},
      {{"clocks.applications.graphics", "clocks.applications.gr"}, "MHz",
       "User specified frequency of graphics (shader) clock.", [](auto& g, auto&) { return mhz(g.app_gr); }},
      {{"clocks.applications.memory", "clocks.applications.mem"}, "MHz", "User specified frequency of memory clock.",
       [](auto& g, auto&) { return mhz(g.app_mem); }},
      {{"clocks.default_applications.graphics", "clocks.default_applications.gr"}, "MHz",
       "Default frequency of applications graphics (shader) clock.",
       [](auto& g, auto&) { return mhz(g.def_app_gr); }},
      {{"clocks.default_applications.memory", "clocks.default_applications.mem"}, "MHz",
       "Default frequency of applications memory clock.", [](auto& g, auto&) { return mhz(g.def_app_mem); }},
      {{"clocks.max.graphics", "clocks.max.gr"}, "MHz", "Maximum frequency of graphics (shader) clock.",
       [](auto& g, auto&) { return mhz(g.max_gr); }},
      {{"clocks.max.sm"}, "MHz", "Maximum frequency of SM (Streaming Multiprocessor) clock.",
       [](auto& g, auto&) { return mhz(g.max_sm); }},
      {{"clocks.max.memory", "clocks.max.mem"}, "MHz", "Maximum frequency of memory clock.",
       [](auto& g, auto&) { return mhz(g.max_mem); }},
      {{"mig.mode.current"}, "", "The MIG mode that the GPU is currently operating under.",
       [](auto& g, auto&) -> Opt {
         if (!g.mig_cur.ok()) return na();
         return std::string(g.mig_cur.v == NVML_DEVICE_MIG_ENABLE ? "Enabled" : "Disabled");
       }},
      {{"mig.mode.pending"}, "", "The MIG mode that the GPU will operate under after reset.",
       [](auto& g, auto&) -> Opt {
         if (!g.mig_pend.ok()) return na();
         return std::string(g.mig_pend.v == NVML_DEVICE_MIG_ENABLE ? "Enabled" : "Disabled");
       }},
      {{"gsp.mode.current"}, "", "The GSP mode that the GPU is currently operating under.",
       [](auto& g, auto&) -> Opt {
         if (!g.gsp_mode.ok()) return na();
         return std::string(g.gsp_mode.v ? "Enabled" : "Disabled");
       }},
      {{"reset_status.reset_required"}, "", "Whether a GPU reset is required.",
       [](auto&, auto&) -> Opt { return std::string("No"); }},
      {{"reset_status.drain_and_reset_recommended"}, "", "Whether a drain and reset is recommended.",
       [](auto&, auto&) -> Opt { return std::string("No"); }},
      {{"fabric.state"}, "", "Current state of GPU fabric registration process.",
       [](auto&, auto&) { return na(); }},
      {{"fabric.status"}, "", "Error status, valid only if gpu fabric registration state is \"completed\"",
       [](auto&, auto&) { return na(); }},
  };
  return f;
}

const FieldDef* find_field(const std::vector<FieldDef>& defs, const std::string& name) {
  std::string n = lower(name);
  for (auto& f : defs)
    for (auto* a : f.names)
      if (lower(a) == n) return &f;
  return nullptr;
}

// Champs de --query-compute-apps
struct AppField {
  std::vector<const char*> names;
  const char* unit;
  const char* help;
  std::function<Opt(const GpuSnap&, const ProcRow&)> get;
};

const std::vector<AppField>& app_fields() {
  static const std::vector<AppField> f = {
      {{"timestamp"}, "", "The timestamp of when the query was made in format \"YYYY/MM/DD HH:MM:SS.msec\".",
       [](auto&, auto&) -> Opt { return now_csv_stamp(); }},
      {{"gpu_name"}, "", "The official product name of the GPU.", [](auto& g, auto&) -> Opt { return g.name; }},
      {{"gpu_bus_id"}, "", "PCI bus id as \"domain:bus:device.function\", in hex.",
       [](auto& g, auto&) -> Opt { return g.bus_id; }},
      {{"gpu_serial"}, "", "This number matches the serial number physically printed on each board.",
       [](auto& g, auto&) -> Opt { return g.serial.ok() ? Opt(g.serial.v) : na(); }},
      {{"gpu_uuid"}, "", "This value is the globally unique immutable alphanumeric identifier of the GPU.",
       [](auto& g, auto&) -> Opt { return g.uuid; }},
      {{"pid"}, "", "Process ID of the compute application",
       [](auto&, auto& p) -> Opt { return std::to_string(p.pid); }},
      {{"process_name", "name"}, "", "Process Name", [](auto&, auto& p) -> Opt { return p.name; }},
      {{"used_gpu_memory", "used_memory"}, "MiB",
       "Amount memory used on the device by the context. Not available on Windows when running in WDDM mode because "
       "Windows KMD manages all the memory not NVIDIA driver.",
       [](auto&, auto& p) -> Opt { return std::to_string(p.mem >> 20); }},
  };
  return f;
}

std::string header_of(const char* name, const char* unit, bool nounits) {
  if (!*unit) return name;
  return fmt("%s [%s]", name, unit);
}

std::string value_of(const Opt& v, const char* unit, bool nounits) {
  if (!v) return "[N/A]";
  if (!*unit || nounits) return *v;
  return *v + " " + unit;
}

}  // namespace

int query_gpu(const SysInfo& sys, const std::vector<GpuSnap>& gpus, const Options& o, bool header) {
  std::vector<const FieldDef*> sel;
  for (auto& name : split(o.query_gpu, ',')) {
    const FieldDef* f = find_field(gpu_fields(), name);
    if (!f) {
      printf("Field \"%s\" is not a valid field to query.\n\n", name.c_str());
      return 2;
    }
    sel.push_back(f);
  }
  if (sel.empty()) {
    printf("No fields specified for --query-gpu.\n\n");
    return 2;
  }
  if (header && !o.noheader) {
    std::string line;
    for (size_t i = 0; i < sel.size(); i++)
      line += (i ? ", " : "") + header_of(sel[i]->names[0], sel[i]->unit, o.nounits);
    printf("%s\n", line.c_str());
  }
  for (const GpuSnap& g : gpus) {
    std::string line;
    for (size_t i = 0; i < sel.size(); i++) line += (i ? ", " : "") + value_of(sel[i]->get(g, sys), sel[i]->unit, o.nounits);
    printf("%s\n", line.c_str());
  }
  return 0;
}

int query_apps(const std::vector<GpuSnap>& gpus, const Options& o, bool header) {
  std::vector<const AppField*> sel;
  for (auto& name : split(o.query_apps, ',')) {
    const AppField* f = nullptr;
    for (auto& d : app_fields())
      for (auto* a : d.names)
        if (lower(a) == lower(name)) f = &d;
    if (!f) {
      printf("Field \"%s\" is not a valid field to query.\n\n", name.c_str());
      return 2;
    }
    sel.push_back(f);
  }
  if (sel.empty()) {
    printf("No fields specified for --query-compute-apps.\n\n");
    return 2;
  }
  if (header && !o.noheader) {
    std::string line;
    for (size_t i = 0; i < sel.size(); i++)
      line += (i ? ", " : "") + header_of(sel[i]->names[0], sel[i]->unit, o.nounits);
    printf("%s\n", line.c_str());
  }
  for (const GpuSnap& g : gpus)
    for (const ProcRow& p : g.procs) {
      std::string line;
      for (size_t i = 0; i < sel.size(); i++)
        line += (i ? ", " : "") + value_of(sel[i]->get(g, p), sel[i]->unit, o.nounits);
      printf("%s\n", line.c_str());
    }
  return 0;
}

void help_query_gpu() {
  printf("List of valid properties to query for the switch \"--query-gpu=\":\n\n");
  for (auto& f : gpu_fields()) {
    std::string names;
    for (size_t i = 0; i < f.names.size(); i++) names += fmt("%s\"%s\"", i ? " or " : "", f.names[i]);
    printf("%s\n%s\n\n", names.c_str(), f.help);
  }
}

void help_query_apps() {
  printf("List of valid properties to query for the switch \"--query-compute-apps=\":\n\n");
  for (auto& f : app_fields()) {
    std::string names;
    for (size_t i = 0; i < f.names.size(); i++) names += fmt("%s\"%s\"", i ? " or " : "", f.names[i]);
    printf("%s\n%s\n\n", names.c_str(), f.help);
  }
}

}  // namespace smi
