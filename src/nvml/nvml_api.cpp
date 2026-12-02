// gpuemu — libnvidia-ml.so.1 émulée : implémentation de l'API C NVML.
//
// Seuls les GPU NVIDIA de la configuration active (GPUEMU_GPUS...) sont visibles.
// Comme le vrai NVML, CUDA_VISIBLE_DEVICES n'a aucun effet ici.
// Sans GPU NVIDIA émulé, nvmlInit renvoie NVML_ERROR_DRIVER_NOT_LOADED : c'est
// exactement ce que fait le vrai pilote userspace installé sur une machine sans
// module noyau NVIDIA (vérifié avec libnvidia-ml.so.595.99.02).
#define NVML_NO_UNVERSIONED_FUNC_DEFS
#include <sched.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "gpuemu/common.h"
#include "nvml_model.h"
#include "nvml_types.h"

using namespace gpuemu;
using gpuemu::nvml::Dyn;
using gpuemu::nvml::Proc;

// --- Vérifications d'ABI (tailles identiques au nvml.h officiel) -------------
static_assert(sizeof(nvmlPciInfo_t) == 68);
static_assert(sizeof(nvmlPciInfoLegacy_t) == 52);
static_assert(sizeof(nvmlPciInfoExt_v1_t) == 64 && offsetof(nvmlPciInfoExt_v1_t, busId) == 32);
static_assert(sizeof(nvmlMemory_t) == 24);
static_assert(sizeof(nvmlMemory_v2_t) == 40 && offsetof(nvmlMemory_v2_t, total) == 8);
static_assert(nvmlMemory_v2 == 0x02000028);
static_assert(sizeof(nvmlBAR1Memory_t) == 24);
static_assert(sizeof(nvmlProcessInfo_v1_t) == 16);
static_assert(sizeof(nvmlProcessInfo_v2_t) == 24 && sizeof(nvmlProcessInfo_t) == 24);
static_assert(sizeof(nvmlProcessDetail_v1_t) == 32);
static_assert(nvmlProcessDetailList_v1 == 0x1000018);
static_assert(sizeof(nvmlUtilization_t) == 8);
static_assert(sizeof(nvmlEccErrorCounts_t) == 32);
static_assert(sizeof(nvmlValue_t) == 8 && sizeof(nvmlSample_t) == 16);
static_assert(sizeof(nvmlFieldValue_t) == 40 && offsetof(nvmlFieldValue_t, value) == 32);
static_assert(sizeof(nvmlViolationTime_t) == 16);
static_assert(sizeof(nvmlProcessUtilizationSample_t) == 32);
static_assert(sizeof(nvmlProcessUtilizationInfo_v1_t) == 40);
static_assert(nvmlProcessesUtilizationInfo_v1 == 0x01000018);
static_assert(sizeof(nvmlEventData_t) == 32);
static_assert(sizeof(nvmlDeviceAttributes_t) == 40);
static_assert(sizeof(nvmlGpuDynamicPstatesInfo_t) == 4 + 8 * 16);
static_assert(sizeof(nvmlGpuThermalSettings_t) == 4 + 3 * 20);
static_assert(nvmlFanSpeedInfo_v1 == 0x100000C);
static_assert(nvmlTemperature_v1 == 0x100000C);
static_assert(nvmlMarginTemperature_v1 == 0x1000008);
static_assert(nvmlCoolerInfo_v1 == 0x1000010);
static_assert(nvmlUUID_v1 == 0x1000034);
static_assert(nvmlSystemDriverBranchInfo_v1 == 0x1000054);
static_assert(nvmlSystemConfComputeSettings_v1 == 0x1000014);
static_assert(nvmlPciInfoExt_v1 == 0x1000040);
static_assert(sizeof(nvmlAccountingStats_t) == 56);
static_assert(sizeof(nvmlBridgeChipHierarchy_t) == 4 + 128 * 8);
static_assert(sizeof(nvmlEncoderSessionInfo_t) == 32);
static_assert(sizeof(nvmlFBCSessionInfo_t) == 48);
static_assert(sizeof(nvmlHwbcEntry_t) == 36);

// Structure supplémentaire (non déclarée dans l'en-tête public)
typedef struct {
  unsigned int version;
  unsigned int value;  // 0 = aucun, 1 = HMM, 2 = ATS
} nvmlDeviceAddressingMode_v1_t;
#define nvmlDeviceAddressingMode_v1 NVML_STRUCT_VERSION(DeviceAddressingMode, 1)

namespace {

// ---------------------------------------------------------------------------
// État global : compteur de références nvmlInit / nvmlShutdown
// ---------------------------------------------------------------------------
std::mutex g_init_mu;
std::atomic<int> g_refcount{0};

bool is_init() { return g_refcount.load(std::memory_order_acquire) > 0; }

nvmlReturn_t dev_of(nvmlDevice_t h, const nvmlDevice_st** out) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!nvml::valid_handle(h)) return NVML_ERROR_INVALID_ARGUMENT;
  *out = h;
  return NVML_SUCCESS;
}

// Récupère l'appareil `h` dans `d` ou renvoie l'erreur NVML correspondante.
#define DEV(h)                                                          \
  const nvmlDevice_st* d = nullptr;                                     \
  if (nvmlReturn_t dev_ret_ = dev_of((h), &d); dev_ret_ != NVML_SUCCESS) \
  return dev_ret_
#define NEED(ptr) \
  if (!(ptr)) return NVML_ERROR_INVALID_ARGUMENT

nvmlReturn_t put_str(char* buf, unsigned len, const std::string& s) {
  if (!buf) return NVML_ERROR_INVALID_ARGUMENT;
  if (len < s.size() + 1) return NVML_ERROR_INSUFFICIENT_SIZE;
  memcpy(buf, s.c_str(), s.size() + 1);
  return NVML_SUCCESS;
}

const GpuProfile& prof(const nvmlDevice_st* d) { return *d->prof; }

unsigned pcie_max_gen(const nvmlDevice_st* d) { return prof(d).pcie_gen > 0 ? (unsigned)prof(d).pcie_gen : 4; }
unsigned pcie_max_width(const nvmlDevice_st* d) { return prof(d).pcie_width > 0 ? (unsigned)prof(d).pcie_width : 16; }
unsigned gen_speed_mbps(unsigned gen) {
  static const unsigned s[] = {0, 2500, 5000, 8000, 16000, 32000, 64000, 128000};
  return gen < 8 ? s[gen] : 0;
}

uint16_t pci_vendor(const nvmlDevice_st* d) { return prof(d).pci_vendor ? prof(d).pci_vendor : 0x10de; }
unsigned pci_device_id(const nvmlDevice_st* d) { return ((unsigned)prof(d).pci_device << 16) | pci_vendor(d); }
unsigned pci_subsys_id(const nvmlDevice_st* d) {
  uint16_t sv = prof(d).pci_subsys_vendor ? prof(d).pci_subsys_vendor : pci_vendor(d);
  return ((unsigned)prof(d).pci_subsys_device << 16) | sv;
}

bool has_nvenc(const nvmlDevice_st* d) {
  const std::string& c = prof(d).chip;
  return !(c == "GA100" || c == "GH100" || c == "GB100");
}
// Retrait de pages (Volta / Turing avec ECC) ou remappage de lignes (Ampere+ avec ECC)
bool retired_pages_capable(const nvmlDevice_st* d) { return d->ecc && prof(d).cc_major < 8; }
bool row_remap_capable(const nvmlDevice_st* d) { return d->ecc && prof(d).cc_major >= 8; }

// Horloges mémoire prises en charge (ordre décroissant)
std::vector<unsigned> mem_clocks(const nvmlDevice_st* d) {
  if (d->hbm) return {d->max_mem};
  std::vector<unsigned> v{d->max_mem};
  if (d->geforce && d->max_mem > 5000) v.push_back(d->max_mem - 250);
  if (d->max_mem > 5001) v.push_back(5001);
  v.push_back(810);
  v.push_back(405);
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

std::vector<nvmlPstates_t> pstates_of(const nvmlDevice_st* d) {
  if (d->hbm) return {NVML_PSTATE_0};
  if (d->geforce) return {NVML_PSTATE_0, NVML_PSTATE_2, NVML_PSTATE_5, NVML_PSTATE_8};
  return {NVML_PSTATE_0, NVML_PSTATE_8};
}

uint64_t energy_mj(const nvmlDevice_st* d, const Dyn& s) {
  // Énergie depuis le « chargement du pilote » (= démarrage de la machine) :
  // consommation au repos * temps écoulé + un supplément par noyau exécuté.
  timespec ts;
  clock_gettime(CLOCK_BOOTTIME, &ts);
  uint64_t ms = (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
  uint64_t idle_w = nvml::idle_power_mw(*d) / 1000ull;
  return ms * idle_w + s.kernels * 40ull;
}

// Masque des processeurs en ligne (/sys/devices/system/cpu/online)
std::vector<int> online_cpus() {
  std::vector<int> cpus;
  std::string txt;
  if (read_file("/sys/devices/system/cpu/online", txt)) {
    size_t pos = 0;
    txt = str_trim(txt);
    while (pos < txt.size()) {
      size_t e = txt.find(',', pos);
      if (e == std::string::npos) e = txt.size();
      std::string r = txt.substr(pos, e - pos);
      int a = 0, b = 0;
      if (sscanf(r.c_str(), "%d-%d", &a, &b) == 2) {
        for (int i = a; i <= b; i++) cpus.push_back(i);
      } else if (sscanf(r.c_str(), "%d", &a) == 1) {
        cpus.push_back(a);
      }
      pos = e + 1;
    }
  }
  if (cpus.empty()) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    for (long i = 0; i < (n > 0 ? n : 1); i++) cpus.push_back((int)i);
  }
  return cpus;
}

bool parse_bus_id(const char* s, unsigned& dom, unsigned& bus, unsigned& dev) {
  unsigned a = 0, b = 0, c = 0, f = 0;
  std::string t = str_trim(s);
  if (sscanf(t.c_str(), "%x:%x:%x.%x", &a, &b, &c, &f) == 4) {
    dom = a, bus = b, dev = c;
    return true;
  }
  if (sscanf(t.c_str(), "%x:%x.%x", &b, &c, &f) == 3) {
    dom = 0, bus = b, dev = c;
    return true;
  }
  if (sscanf(t.c_str(), "%x:%x:%x", &a, &b, &c) == 3) {
    dom = a, bus = b, dev = c;
    return true;
  }
  return false;
}

template <class T, class F>
nvmlReturn_t fill_process_array(const std::vector<Proc>& procs, unsigned* count, T* infos, F fill) {
  NEED(count);
  unsigned n = (unsigned)procs.size();
  if (*count < n) {
    *count = n;
    return NVML_ERROR_INSUFFICIENT_SIZE;
  }
  if (n && !infos) return NVML_ERROR_INVALID_ARGUMENT;
  for (unsigned i = 0; i < n; i++) {
    memset(&infos[i], 0, sizeof(T));
    fill(infos[i], procs[i]);
  }
  *count = n;
  return NVML_SUCCESS;
}

nvmlReturn_t setter_prelude(nvmlDevice_t h, const nvmlDevice_st** out) {
  if (nvmlReturn_t r = dev_of(h, out); r != NVML_SUCCESS) return r;
  if (geteuid() != 0) return NVML_ERROR_NO_PERMISSION;  // comme le vrai pilote
  return NVML_SUCCESS;
}
#define SETTER(h)                                                              \
  const nvmlDevice_st* d = nullptr;                                            \
  if (nvmlReturn_t set_ret_ = setter_prelude((h), &d); set_ret_ != NVML_SUCCESS) \
  return set_ret_

nvmlReturn_t do_init(unsigned flags) {
  std::lock_guard<std::mutex> lk(g_init_mu);
  auto& table = nvml::device_table();
  if (table.empty()) {
    GE_DEBUG("nvml", "nvmlInit : aucun GPU NVIDIA émulé -> NVML_ERROR_DRIVER_NOT_LOADED");
    return NVML_ERROR_DRIVER_NOT_LOADED;
  }
  g_refcount.fetch_add(1, std::memory_order_acq_rel);
  GE_DEBUG("nvml", "nvmlInit(flags=0x%x) : %zu GPU NVIDIA émulé(s)", flags, table.size());
  return NVML_SUCCESS;
}

}  // namespace

bool gpuemu::nvml::initialized() { return is_init(); }

// ===========================================================================
// Initialisation et erreurs
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlInit_v2(void) { return do_init(0); }
GPUEMU_EXPORT nvmlReturn_t nvmlInit(void) { return do_init(0); }
GPUEMU_EXPORT nvmlReturn_t nvmlInitWithFlags(unsigned int flags) { return do_init(flags); }

GPUEMU_EXPORT nvmlReturn_t nvmlShutdown(void) {
  std::lock_guard<std::mutex> lk(g_init_mu);
  if (g_refcount.load() <= 0) return NVML_ERROR_UNINITIALIZED;
  g_refcount.fetch_sub(1, std::memory_order_acq_rel);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT const char* nvmlErrorString(nvmlReturn_t result) {
  switch (result) {
    case NVML_SUCCESS: return "Success";
    case NVML_ERROR_UNINITIALIZED: return "Uninitialized";
    case NVML_ERROR_INVALID_ARGUMENT: return "Invalid Argument";
    case NVML_ERROR_NOT_SUPPORTED: return "Not Supported";
    case NVML_ERROR_NO_PERMISSION: return "Insufficient Permissions";
    case NVML_ERROR_ALREADY_INITIALIZED: return "Already Initialized";
    case NVML_ERROR_NOT_FOUND: return "Not Found";
    case NVML_ERROR_INSUFFICIENT_SIZE: return "Insufficient Size";
    case NVML_ERROR_INSUFFICIENT_POWER: return "Insufficient External Power";
    case NVML_ERROR_DRIVER_NOT_LOADED: return "Driver Not Loaded";
    case NVML_ERROR_TIMEOUT: return "Timeout";
    case NVML_ERROR_IRQ_ISSUE: return "Interrupt Request Issue";
    case NVML_ERROR_LIBRARY_NOT_FOUND: return "NVML Shared Library Not Found";
    case NVML_ERROR_FUNCTION_NOT_FOUND: return "Function Not Found";
    case NVML_ERROR_CORRUPTED_INFOROM: return "Corrupted infoROM";
    case NVML_ERROR_GPU_IS_LOST: return "GPU is lost";
    case NVML_ERROR_RESET_REQUIRED: return "GPU requires reset";
    case NVML_ERROR_OPERATING_SYSTEM: return "GPU access blocked by the operating system";
    case NVML_ERROR_LIB_RM_VERSION_MISMATCH: return "Driver/library version mismatch";
    case NVML_ERROR_IN_USE: return "In use by another client";
    case NVML_ERROR_MEMORY: return "Insufficient Memory";
    case NVML_ERROR_NO_DATA: return "No data";
    case NVML_ERROR_VGPU_ECC_NOT_SUPPORTED: return "vGPU ECC not supported";
    case NVML_ERROR_INSUFFICIENT_RESOURCES: return "Insufficient Resources";
    case NVML_ERROR_FREQ_NOT_SUPPORTED: return "Invalid Frequency";
    case NVML_ERROR_ARGUMENT_VERSION_MISMATCH: return "Argument version mismatch";
    case NVML_ERROR_DEPRECATED: return "Requested functionality has been deprecated";
    case NVML_ERROR_NOT_READY: return "System is not in ready state";
    case NVML_ERROR_GPU_NOT_FOUND: return "No supported GPUs were found";
    case NVML_ERROR_INVALID_STATE: return "Resource not in correct state to perform requested operation";
    case NVML_ERROR_RESET_TYPE_NOT_SUPPORTED: return "Reset type is not supported for given device";
    default: return "Unknown Error";
  }
}

// ===========================================================================
// Système
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetDriverVersion(char* version, unsigned int length) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  return put_str(version, length, emu_config().nvidia_driver_version);
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetNVMLVersion(char* version, unsigned int length) {
  // Utilisable sans nvmlInit (comme le vrai) : "<CUDA majeur>.<version du pilote>"
  int cuda = emu_config().cuda_driver_version;
  return put_str(version, length, std::to_string(cuda / 1000) + "." + emu_config().nvidia_driver_version);
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetCudaDriverVersion(int* cudaDriverVersion) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(cudaDriverVersion);
  *cudaDriverVersion = emu_config().cuda_driver_version;
  return NVML_SUCCESS;
}
GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetCudaDriverVersion_v2(int* cudaDriverVersion) {
  return nvmlSystemGetCudaDriverVersion(cudaDriverVersion);
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetProcessName(unsigned int pid, char* name, unsigned int length) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!name || length == 0) return NVML_ERROR_INVALID_ARGUMENT;
  std::string n = nvml::process_name(pid);
  if (n.empty()) return NVML_ERROR_NOT_FOUND;
  copy_cstr(name, length, n);  // tronqué si nécessaire, comme le vrai pilote
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetHicVersion(unsigned int* hwbcCount, nvmlHwbcEntry_t* hwbcEntries) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(hwbcCount);
  *hwbcCount = 0;  // aucune carte S-class / pont matériel
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetTopologyGpuSet(unsigned int cpuNumber, unsigned int* count,
                                                       nvmlDevice_t* deviceArray) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(count);
  auto cpus = online_cpus();
  if (std::find(cpus.begin(), cpus.end(), (int)cpuNumber) == cpus.end()) return NVML_ERROR_INVALID_ARGUMENT;
  auto& t = nvml::device_table();
  if (*count == 0 || !deviceArray) {
    *count = (unsigned)t.size();
    return NVML_SUCCESS;
  }
  unsigned n = std::min<unsigned>(*count, (unsigned)t.size());
  for (unsigned i = 0; i < n; i++) deviceArray[i] = t[i];
  *count = n;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetDriverBranch(nvmlSystemDriverBranchInfo_t* branchInfo, unsigned int length) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(branchInfo);
  if (branchInfo->version != nvmlSystemDriverBranchInfo_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  std::string drv = emu_config().nvidia_driver_version;
  std::string branch = "r" + drv.substr(0, drv.find('.')) + "_00";
  unsigned cap = std::min<unsigned>(length, NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE);
  return put_str(branchInfo->branch, cap, branch);
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetConfComputeState(nvmlConfComputeSystemState_t* state) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(state);
  memset(state, 0, sizeof *state);  // informatique confidentielle indisponible / désactivée
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetConfComputeCapabilities(nvmlConfComputeSystemCaps_t* capabilities) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(capabilities);
  memset(capabilities, 0, sizeof *capabilities);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlSystemGetConfComputeSettings(nvmlSystemConfComputeSettings_t* settings) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(settings);
  if (settings->version != nvmlSystemConfComputeSettings_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  unsigned v = settings->version;
  memset(settings, 0, sizeof *settings);
  settings->version = v;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlUnitGetCount(unsigned int* unitCount) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(unitCount);
  *unitCount = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlGetExcludedDeviceCount(unsigned int* deviceCount) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(deviceCount);
  *deviceCount = 0;
  return NVML_SUCCESS;
}
GPUEMU_EXPORT nvmlReturn_t nvmlGetExcludedDeviceInfoByIndex(unsigned int index, nvmlExcludedDeviceInfo_t* info) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  return NVML_ERROR_INVALID_ARGUMENT;
}
GPUEMU_EXPORT nvmlReturn_t nvmlGetBlacklistDeviceCount(unsigned int* deviceCount) {
  return nvmlGetExcludedDeviceCount(deviceCount);
}
GPUEMU_EXPORT nvmlReturn_t nvmlGetBlacklistDeviceInfoByIndex(unsigned int index, nvmlExcludedDeviceInfo_t* info) {
  return nvmlGetExcludedDeviceInfoByIndex(index, info);
}

// ===========================================================================
// Énumération et identité
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int* deviceCount) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(deviceCount);
  *deviceCount = (unsigned)nvml::device_table().size();
  return NVML_SUCCESS;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCount(unsigned int* deviceCount) { return nvmlDeviceGetCount_v2(deviceCount); }

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t* device) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(device);
  auto& t = nvml::device_table();
  if (index >= t.size()) return NVML_ERROR_INVALID_ARGUMENT;
  *device = t[index];
  return NVML_SUCCESS;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t* device) {
  return nvmlDeviceGetHandleByIndex_v2(index, device);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetHandleBySerial(const char* serial, nvmlDevice_t* device) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!serial || !device || !*serial) return NVML_ERROR_INVALID_ARGUMENT;
  std::string s = str_trim(serial);
  for (auto* d : nvml::device_table())
    if (!d->serial.empty() && d->serial == s) {
      *device = d;
      return NVML_SUCCESS;
    }
  return NVML_ERROR_NOT_FOUND;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetHandleByUUID(const char* uuid, nvmlDevice_t* device) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!uuid || !device || !*uuid) return NVML_ERROR_INVALID_ARGUMENT;
  std::string u = str_lower(str_trim(uuid));
  for (auto* d : nvml::device_table()) {
    if (u == str_lower(d->emu->uuid_str) || u == d->emu->uuid_plain) {
      *device = d;
      return NVML_SUCCESS;
    }
  }
  return NVML_ERROR_NOT_FOUND;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetHandleByUUIDV(const nvmlUUID_t* uuid, nvmlDevice_t* device) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!uuid || !device) return NVML_ERROR_INVALID_ARGUMENT;
  if (uuid->version != nvmlUUID_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  if (uuid->type == NVML_UUID_TYPE_ASCII) {
    char tmp[NVML_DEVICE_UUID_ASCII_LEN + 1] = {};
    memcpy(tmp, uuid->value.str, NVML_DEVICE_UUID_ASCII_LEN);
    return nvmlDeviceGetHandleByUUID(tmp, device);
  }
  if (uuid->type == NVML_UUID_TYPE_BINARY) {
    for (auto* d : nvml::device_table())
      if (memcmp(d->emu->uuid, uuid->value.bytes, 16) == 0) {
        *device = d;
        return NVML_SUCCESS;
      }
    return NVML_ERROR_NOT_FOUND;
  }
  return NVML_ERROR_INVALID_ARGUMENT;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char* pciBusId, nvmlDevice_t* device) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!pciBusId || !device) return NVML_ERROR_INVALID_ARGUMENT;
  unsigned dom, bus, dev;
  if (!parse_bus_id(pciBusId, dom, bus, dev)) return NVML_ERROR_INVALID_ARGUMENT;
  for (auto* d : nvml::device_table()) {
    const EmuDevice* e = d->emu;
    if ((unsigned)e->pci_domain == dom && (unsigned)e->pci_bus == bus && (unsigned)e->pci_dev == dev) {
      *device = d;
      return NVML_SUCCESS;
    }
  }
  return NVML_ERROR_NOT_FOUND;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetHandleByPciBusId(const char* pciBusId, nvmlDevice_t* device) {
  return nvmlDeviceGetHandleByPciBusId_v2(pciBusId, device);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char* name, unsigned int length) {
  DEV(device);
  return put_str(name, length, prof(d).name);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetBrand(nvmlDevice_t device, nvmlBrandType_t* type) {
  DEV(device);
  NEED(type);
  *type = d->brand;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetArchitecture(nvmlDevice_t device, nvmlDeviceArchitecture_t* arch) {
  DEV(device);
  NEED(arch);
  *arch = d->arch;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetIndex(nvmlDevice_t device, unsigned int* index) {
  DEV(device);
  NEED(index);
  *index = d->nvml_index;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSerial(nvmlDevice_t device, char* serial, unsigned int length) {
  DEV(device);
  NEED(serial);
  if (d->serial.empty()) return NVML_ERROR_NOT_SUPPORTED;
  return put_str(serial, length, d->serial);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char* uuid, unsigned int length) {
  DEV(device);
  return put_str(uuid, length, d->emu->uuid_str);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMinorNumber(nvmlDevice_t device, unsigned int* minorNumber) {
  DEV(device);
  NEED(minorNumber);
  *minorNumber = (unsigned)d->emu->minor;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetModuleId(nvmlDevice_t device, unsigned int* moduleId) {
  DEV(device);
  NEED(moduleId);
  *moduleId = d->nvml_index + 1;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetBoardId(nvmlDevice_t device, unsigned int* boardId) {
  DEV(device);
  NEED(boardId);
  *boardId = d->board_id;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMultiGpuBoard(nvmlDevice_t device, unsigned int* multiGpuBool) {
  DEV(device);
  NEED(multiGpuBool);
  *multiGpuBool = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetBoardPartNumber(nvmlDevice_t device, char* partNumber, unsigned int length) {
  DEV(device);
  NEED(partNumber);
  return NVML_ERROR_NOT_SUPPORTED;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetVbiosVersion(nvmlDevice_t device, char* version, unsigned int length) {
  DEV(device);
  return put_str(version, length, prof(d).vbios_version);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetInforomVersion(nvmlDevice_t device, nvmlInforomObject_t object, char* version,
                                                       unsigned int length) {
  DEV(device);
  NEED(version);
  switch (object) {
    case NVML_INFOROM_OEM: return put_str(version, length, "2.0");
    case NVML_INFOROM_ECC:
      if (!d->ecc) return NVML_ERROR_NOT_SUPPORTED;
      return put_str(version, length, "6.16");
    case NVML_INFOROM_POWER:
    case NVML_INFOROM_DEN: return NVML_ERROR_NOT_SUPPORTED;
    default: return NVML_ERROR_INVALID_ARGUMENT;
  }
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetInforomImageVersion(nvmlDevice_t device, char* version, unsigned int length) {
  DEV(device);
  return put_str(version, length, d->inforom_image);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetInforomConfigurationChecksum(nvmlDevice_t device, unsigned int* checksum) {
  DEV(device);
  NEED(checksum);
  *checksum = (unsigned)(d->seed >> 32);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceValidateInforom(nvmlDevice_t device) {
  DEV(device);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCudaComputeCapability(nvmlDevice_t device, int* major, int* minor) {
  DEV(device);
  if (!major || !minor) return NVML_ERROR_INVALID_ARGUMENT;
  *major = prof(d).cc_major;
  *minor = prof(d).cc_minor;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetNumGpuCores(nvmlDevice_t device, unsigned int* numCores) {
  DEV(device);
  NEED(numCores);
  unsigned n = (unsigned)std::max(0, prof(d).compute_units * prof(d).cores_per_cu);
  if (!n) return NVML_ERROR_NOT_SUPPORTED;
  *numCores = n;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMemoryBusWidth(nvmlDevice_t device, unsigned int* busWidth) {
  DEV(device);
  NEED(busWidth);
  if (prof(d).memory_bus_width <= 0) return NVML_ERROR_NOT_SUPPORTED;
  *busWidth = (unsigned)prof(d).memory_bus_width;
  return NVML_SUCCESS;
}

// Uniquement pour les poignées d'instances MIG (documentation NVML)
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAttributes_v2(nvmlDevice_t device, nvmlDeviceAttributes_t* attributes) {
  DEV(device);
  NEED(attributes);
  return NVML_ERROR_NOT_SUPPORTED;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAttributes(nvmlDevice_t device, nvmlDeviceAttributes_t* attributes) {
  return nvmlDeviceGetAttributes_v2(device, attributes);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetIrqNum(nvmlDevice_t device, unsigned int* irqNum) {
  DEV(device);
  NEED(irqNum);
  *irqNum = d->irq;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGspFirmwareVersion(nvmlDevice_t device, char* version) {
  DEV(device);
  NEED(version);
  if (!d->gsp) return NVML_ERROR_NOT_SUPPORTED;
  copy_cstr(version, NVML_GSP_FIRMWARE_VERSION_BUF_SIZE, emu_config().nvidia_driver_version);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGspFirmwareMode(nvmlDevice_t device, unsigned int* isEnabled,
                                                        unsigned int* defaultMode) {
  DEV(device);
  if (!isEnabled || !defaultMode) return NVML_ERROR_INVALID_ARGUMENT;
  *isEnabled = d->gsp ? 1 : 0;
  *defaultMode = d->gsp ? 1 : 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAddressingMode(nvmlDevice_t device, nvmlDeviceAddressingMode_v1_t* mode) {
  DEV(device);
  NEED(mode);
  if (mode->version != nvmlDeviceAddressingMode_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  mode->value = 0;  // ni HMM ni ATS
  return NVML_SUCCESS;
}

// ===========================================================================
// PCI / PCIe
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPciInfo_v3(nvmlDevice_t device, nvmlPciInfo_t* pci) {
  DEV(device);
  NEED(pci);
  const EmuDevice* e = d->emu;
  memset(pci, 0, sizeof *pci);
  snprintf(pci->busIdLegacy, sizeof pci->busIdLegacy, NVML_DEVICE_PCI_BUS_ID_LEGACY_FMT, (unsigned)e->pci_domain,
           (unsigned)e->pci_bus, (unsigned)e->pci_dev);
  snprintf(pci->busId, sizeof pci->busId, NVML_DEVICE_PCI_BUS_ID_FMT, (unsigned)e->pci_domain, (unsigned)e->pci_bus,
           (unsigned)e->pci_dev);
  pci->domain = (unsigned)e->pci_domain;
  pci->bus = (unsigned)e->pci_bus;
  pci->device = (unsigned)e->pci_dev;
  pci->pciDeviceId = pci_device_id(d);
  pci->pciSubSystemId = pci_subsys_id(d);
  return NVML_SUCCESS;
}

// Anciennes versions : disposition à 52 octets (busId sur 16 caractères)
static nvmlReturn_t pci_info_legacy(nvmlDevice_t device, nvmlPciInfoLegacy_t* pci) {
  DEV(device);
  NEED(pci);
  const EmuDevice* e = d->emu;
  memset(pci, 0, sizeof *pci);
  snprintf(pci->busId, sizeof pci->busId, NVML_DEVICE_PCI_BUS_ID_LEGACY_FMT, (unsigned)e->pci_domain,
           (unsigned)e->pci_bus, (unsigned)e->pci_dev);
  pci->domain = (unsigned)e->pci_domain;
  pci->bus = (unsigned)e->pci_bus;
  pci->device = (unsigned)e->pci_dev;
  pci->pciDeviceId = pci_device_id(d);
  pci->pciSubSystemId = pci_subsys_id(d);
  return NVML_SUCCESS;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPciInfo(nvmlDevice_t device, nvmlPciInfoLegacy_t* pci) {
  return pci_info_legacy(device, pci);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPciInfo_v2(nvmlDevice_t device, nvmlPciInfoLegacy_t* pci) {
  return pci_info_legacy(device, pci);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPciInfoExt(nvmlDevice_t device, nvmlPciInfoExt_t* pci) {
  DEV(device);
  NEED(pci);
  if (pci->version != nvmlPciInfoExt_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  const EmuDevice* e = d->emu;
  unsigned v = pci->version;
  memset(pci, 0, sizeof *pci);
  pci->version = v;
  pci->domain = (unsigned)e->pci_domain;
  pci->bus = (unsigned)e->pci_bus;
  pci->device = (unsigned)e->pci_dev;
  pci->pciDeviceId = pci_device_id(d);
  pci->pciSubSystemId = pci_subsys_id(d);
  pci->baseClass = (prof(d).pci_class >> 16) & 0xff;
  pci->subClass = (prof(d).pci_class >> 8) & 0xff;
  snprintf(pci->busId, sizeof pci->busId, NVML_DEVICE_PCI_BUS_ID_FMT, (unsigned)e->pci_domain, (unsigned)e->pci_bus,
           (unsigned)e->pci_dev);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetBusType(nvmlDevice_t device, nvmlBusType_t* type) {
  DEV(device);
  NEED(type);
  *type = NVML_BUS_TYPE_PCIE;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMaxPcieLinkGeneration(nvmlDevice_t device, unsigned int* maxLinkGen) {
  DEV(device);
  NEED(maxLinkGen);
  *maxLinkGen = pcie_max_gen(d);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGpuMaxPcieLinkGeneration(nvmlDevice_t device, unsigned int* maxLinkGenDevice) {
  return nvmlDeviceGetMaxPcieLinkGeneration(device, maxLinkGenDevice);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMaxPcieLinkWidth(nvmlDevice_t device, unsigned int* maxLinkWidth) {
  DEV(device);
  NEED(maxLinkWidth);
  *maxLinkWidth = pcie_max_width(d);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t device, unsigned int* currLinkGen) {
  DEV(device);
  NEED(currLinkGen);
  *currLinkGen = nvml::sample(*d).pcie_gen;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t device, unsigned int* currLinkWidth) {
  DEV(device);
  NEED(currLinkWidth);
  *currLinkWidth = pcie_max_width(d);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPcieThroughput(nvmlDevice_t device, nvmlPcieUtilCounter_t counter,
                                                       unsigned int* value) {
  DEV(device);
  NEED(value);
  Dyn s = nvml::sample(*d);
  if (counter == NVML_PCIE_UTIL_TX_BYTES) *value = s.pcie_tx_kbs;
  else if (counter == NVML_PCIE_UTIL_RX_BYTES) *value = s.pcie_rx_kbs;
  else return NVML_ERROR_INVALID_ARGUMENT;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPcieReplayCounter(nvmlDevice_t device, unsigned int* value) {
  DEV(device);
  NEED(value);
  *value = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPcieLinkMaxSpeed(nvmlDevice_t device, unsigned int* maxSpeed) {
  DEV(device);
  NEED(maxSpeed);
  *maxSpeed = gen_speed_mbps(pcie_max_gen(d));  // en Mbps (ex. 16000 pour Gen4)
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPcieSpeed(nvmlDevice_t device, unsigned int* pcieSpeed) {
  DEV(device);
  NEED(pcieSpeed);
  *pcieSpeed = gen_speed_mbps(nvml::sample(*d).pcie_gen);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetBridgeChipInfo(nvmlDevice_t device, nvmlBridgeChipHierarchy_t* bridgeHierarchy) {
  DEV(device);
  NEED(bridgeHierarchy);
  return NVML_ERROR_NOT_SUPPORTED;  // pas de pont PLX / BR04 sur ces cartes
}

// ===========================================================================
// Topologie / affinité
// ===========================================================================
static nvmlReturn_t fill_cpu_mask(unsigned int size, unsigned long* set) {
  if (!set || size == 0) return NVML_ERROR_INVALID_ARGUMENT;
  memset(set, 0, size * sizeof(unsigned long));
  const unsigned bits = 8 * sizeof(unsigned long);
  for (int c : online_cpus())
    if ((unsigned)c / bits < size) set[(unsigned)c / bits] |= 1ul << ((unsigned)c % bits);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCpuAffinity(nvmlDevice_t device, unsigned int cpuSetSize, unsigned long* cpuSet) {
  DEV(device);
  return fill_cpu_mask(cpuSetSize, cpuSet);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCpuAffinityWithinScope(nvmlDevice_t device, unsigned int cpuSetSize,
                                                               unsigned long* cpuSet, nvmlAffinityScope_t scope) {
  DEV(device);
  if (scope != NVML_AFFINITY_SCOPE_NODE && scope != NVML_AFFINITY_SCOPE_SOCKET) return NVML_ERROR_INVALID_ARGUMENT;
  return fill_cpu_mask(cpuSetSize, cpuSet);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMemoryAffinity(nvmlDevice_t device, unsigned int nodeSetSize,
                                                       unsigned long* nodeSet, nvmlAffinityScope_t scope) {
  DEV(device);
  if (!nodeSet || nodeSetSize == 0) return NVML_ERROR_INVALID_ARGUMENT;
  if (scope != NVML_AFFINITY_SCOPE_NODE && scope != NVML_AFFINITY_SCOPE_SOCKET) return NVML_ERROR_INVALID_ARGUMENT;
  memset(nodeSet, 0, nodeSetSize * sizeof(unsigned long));
  nodeSet[0] = 1;  // nœud NUMA 0
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetCpuAffinity(nvmlDevice_t device) {
  DEV(device);
  // Toutes les CPU sont « proches » du GPU émulé : on laisse l'affinité inchangée.
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceClearCpuAffinity(nvmlDevice_t device) {
  DEV(device);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetNumaNodeId(nvmlDevice_t device, unsigned int* node) {
  DEV(device);
  NEED(node);
  return NVML_ERROR_NOT_SUPPORTED;  // uniquement sur les systèmes à mémoire cohérente (Grace)
}

static nvmlGpuTopologyLevel_t topo_level(const nvmlDevice_st* a, const nvmlDevice_st* b) {
  return a == b ? NVML_TOPOLOGY_INTERNAL : NVML_TOPOLOGY_HOSTBRIDGE;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTopologyCommonAncestor(nvmlDevice_t device1, nvmlDevice_t device2,
                                                               nvmlGpuTopologyLevel_t* pathInfo) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!nvml::valid_handle(device1) || !nvml::valid_handle(device2) || !pathInfo) return NVML_ERROR_INVALID_ARGUMENT;
  *pathInfo = topo_level(device1, device2);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTopologyNearestGpus(nvmlDevice_t device, nvmlGpuTopologyLevel_t level,
                                                            unsigned int* count, nvmlDevice_t* deviceArray) {
  DEV(device);
  NEED(count);
  std::vector<nvmlDevice_st*> near;
  for (auto* o : nvml::device_table())
    if (o != d && topo_level(d, o) <= level) near.push_back(o);
  if (*count == 0) {
    *count = (unsigned)near.size();
    return NVML_SUCCESS;
  }
  NEED(deviceArray);
  unsigned n = std::min<unsigned>(*count, (unsigned)near.size());
  for (unsigned i = 0; i < n; i++) deviceArray[i] = near[i];
  *count = n;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetP2PStatus(nvmlDevice_t device1, nvmlDevice_t device2,
                                                  nvmlGpuP2PCapsIndex_t p2pIndex, nvmlGpuP2PStatus_t* p2pStatus) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!nvml::valid_handle(device1) || !nvml::valid_handle(device2) || !p2pStatus) return NVML_ERROR_INVALID_ARGUMENT;
  if ((unsigned)p2pIndex >= NVML_P2P_CAPS_INDEX_UNKNOWN) return NVML_ERROR_INVALID_ARGUMENT;
  const nvmlDevice_st* a = device1;
  const nvmlDevice_st* b = device2;
  if (p2pIndex == NVML_P2P_CAPS_INDEX_NVLINK) *p2pStatus = NVML_P2P_STATUS_NOT_SUPPORTED;
  else if (a->geforce || b->geforce) *p2pStatus = NVML_P2P_STATUS_CHIPSET_NOT_SUPPORTED;
  else *p2pStatus = NVML_P2P_STATUS_OK;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceOnSameBoard(nvmlDevice_t device1, nvmlDevice_t device2, int* onSameBoard) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!nvml::valid_handle(device1) || !nvml::valid_handle(device2) || !onSameBoard) return NVML_ERROR_INVALID_ARGUMENT;
  *onSameBoard = device1 == device2 ? 1 : 0;
  return NVML_SUCCESS;
}

// ===========================================================================
// Modes
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDisplayMode(nvmlDevice_t device, nvmlEnableState_t* display) {
  DEV(device);
  NEED(display);
  // Contrôleur VGA (0x0300) : sorties d'affichage initialisées ; contrôleur 3D : aucune.
  *display = ((prof(d).pci_class >> 8) & 0xffff) == 0x0300 ? NVML_FEATURE_ENABLED : NVML_FEATURE_DISABLED;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDisplayActive(nvmlDevice_t device, nvmlEnableState_t* isActive) {
  DEV(device);
  NEED(isActive);
  *isActive = NVML_FEATURE_DISABLED;  // aucun écran branché
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPersistenceMode(nvmlDevice_t device, nvmlEnableState_t* mode) {
  DEV(device);
  NEED(mode);
  *mode = d->persistence.load() ? NVML_FEATURE_ENABLED : NVML_FEATURE_DISABLED;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetComputeMode(nvmlDevice_t device, nvmlComputeMode_t* mode) {
  DEV(device);
  NEED(mode);
  *mode = (nvmlComputeMode_t)d->compute_mode.load();
  return NVML_SUCCESS;
}

// WDDM / TCC / MCDM : Windows uniquement
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDriverModel_v2(nvmlDevice_t device, nvmlDriverModel_t* current,
                                                       nvmlDriverModel_t* pending) {
  DEV(device);
  return NVML_ERROR_NOT_SUPPORTED;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDriverModel(nvmlDevice_t device, nvmlDriverModel_t* current,
                                                    nvmlDriverModel_t* pending) {
  return nvmlDeviceGetDriverModel_v2(device, current, pending);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGpuOperationMode(nvmlDevice_t device, nvmlGpuOperationMode_t* current,
                                                         nvmlGpuOperationMode_t* pending) {
  DEV(device);
  return NVML_ERROR_NOT_SUPPORTED;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAccountingMode(nvmlDevice_t device, nvmlEnableState_t* mode) {
  DEV(device);
  NEED(mode);
  *mode = NVML_FEATURE_DISABLED;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAccountingBufferSize(nvmlDevice_t device, unsigned int* bufferSize) {
  DEV(device);
  NEED(bufferSize);
  *bufferSize = 4000;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAccountingPids(nvmlDevice_t device, unsigned int* count, unsigned int* pids) {
  DEV(device);
  NEED(count);
  *count = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAccountingStats(nvmlDevice_t device, unsigned int pid,
                                                        nvmlAccountingStats_t* stats) {
  DEV(device);
  NEED(stats);
  return NVML_ERROR_NOT_FOUND;  // comptabilité désactivée : aucune statistique
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAPIRestriction(nvmlDevice_t device, nvmlRestrictedAPI_t apiType,
                                                       nvmlEnableState_t* isRestricted) {
  DEV(device);
  NEED(isRestricted);
  if ((unsigned)apiType >= NVML_RESTRICTED_API_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  if (d->geforce) return NVML_ERROR_NOT_SUPPORTED;
  *isRestricted = NVML_FEATURE_ENABLED;  // réservé à root par défaut
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetVirtualizationMode(nvmlDevice_t device,
                                                           nvmlGpuVirtualizationMode_t* pVirtualMode) {
  DEV(device);
  NEED(pVirtualMode);
  *pVirtualMode = NVML_GPU_VIRTUALIZATION_MODE_NONE;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAutoBoostedClocksEnabled(nvmlDevice_t device, nvmlEnableState_t* isEnabled,
                                                                 nvmlEnableState_t* defaultIsEnabled) {
  DEV(device);
  return NVML_ERROR_NOT_SUPPORTED;  // pas d'auto-boost configurable depuis Volta
}

// ===========================================================================
// MIG : pris en charge sur A100/H100/H200/B200 mais toujours désactivé
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMigMode(nvmlDevice_t device, unsigned int* currentMode,
                                                unsigned int* pendingMode) {
  DEV(device);
  if (!currentMode || !pendingMode) return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->mig_capable) return NVML_ERROR_NOT_SUPPORTED;
  *currentMode = NVML_DEVICE_MIG_DISABLE;
  *pendingMode = NVML_DEVICE_MIG_DISABLE;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceIsMigDeviceHandle(nvmlDevice_t device, unsigned int* isMigDevice) {
  DEV(device);
  NEED(isMigDevice);
  *isMigDevice = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMaxMigDeviceCount(nvmlDevice_t device, unsigned int* count) {
  DEV(device);
  NEED(count);
  *count = 0;  // MIG désactivé
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMigDeviceHandleByIndex(nvmlDevice_t device, unsigned int index,
                                                               nvmlDevice_t* migDevice) {
  DEV(device);
  NEED(migDevice);
  return d->mig_capable ? NVML_ERROR_NOT_FOUND : NVML_ERROR_NOT_SUPPORTED;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDeviceHandleFromMigDeviceHandle(nvmlDevice_t migDevice, nvmlDevice_t* device) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  return NVML_ERROR_INVALID_ARGUMENT;  // aucune poignée MIG n'existe
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGpuInstanceId(nvmlDevice_t device, unsigned int* id) {
  DEV(device);
  NEED(id);
  return NVML_ERROR_NOT_SUPPORTED;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetComputeInstanceId(nvmlDevice_t device, unsigned int* id) {
  DEV(device);
  NEED(id);
  return NVML_ERROR_NOT_SUPPORTED;
}

// ===========================================================================
// Mémoire
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t* memory) {
  DEV(device);
  NEED(memory);
  Dyn s = nvml::sample(*d);
  memory->total = s.total;
  memory->used = s.used_v1;
  memory->free = s.free_v1;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMemoryInfo_v2(nvmlDevice_t device, nvmlMemory_v2_t* memory) {
  DEV(device);
  NEED(memory);
  if (memory->version != nvmlMemory_v2) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  Dyn s = nvml::sample(*d);
  memory->total = s.total;
  memory->reserved = s.reserved;
  memory->used = s.used;
  memory->free = s.free;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetBAR1MemoryInfo(nvmlDevice_t device, nvmlBAR1Memory_t* bar1Memory) {
  DEV(device);
  NEED(bar1Memory);
  Dyn s = nvml::sample(*d);
  uint64_t total = prof(d).bar1_bytes ? prof(d).bar1_bytes : (256ull << 20);
  uint64_t used = std::min<uint64_t>(total, (1ull << 20) + (2ull << 20) * s.procs.size());
  bar1Memory->bar1Total = total;
  bar1Memory->bar1Used = used;
  bar1Memory->bar1Free = total - used;
  return NVML_SUCCESS;
}

// ===========================================================================
// ECC (aucune erreur sur un GPU émulé)
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetEccMode(nvmlDevice_t device, nvmlEnableState_t* current,
                                                nvmlEnableState_t* pending) {
  DEV(device);
  if (!current || !pending) return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->ecc) return NVML_ERROR_NOT_SUPPORTED;
  *current = NVML_FEATURE_ENABLED;
  *pending = NVML_FEATURE_ENABLED;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDefaultEccMode(nvmlDevice_t device, nvmlEnableState_t* defaultMode) {
  DEV(device);
  NEED(defaultMode);
  if (!d->ecc) return NVML_ERROR_NOT_SUPPORTED;
  *defaultMode = NVML_FEATURE_ENABLED;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTotalEccErrors(nvmlDevice_t device, nvmlMemoryErrorType_t errorType,
                                                       nvmlEccCounterType_t counterType, unsigned long long* eccCounts) {
  DEV(device);
  NEED(eccCounts);
  if ((unsigned)errorType >= NVML_MEMORY_ERROR_TYPE_COUNT || (unsigned)counterType >= NVML_ECC_COUNTER_TYPE_COUNT)
    return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->ecc) return NVML_ERROR_NOT_SUPPORTED;
  *eccCounts = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDetailedEccErrors(nvmlDevice_t device, nvmlMemoryErrorType_t errorType,
                                                          nvmlEccCounterType_t counterType,
                                                          nvmlEccErrorCounts_t* eccCounts) {
  DEV(device);
  NEED(eccCounts);
  if ((unsigned)errorType >= NVML_MEMORY_ERROR_TYPE_COUNT || (unsigned)counterType >= NVML_ECC_COUNTER_TYPE_COUNT)
    return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->ecc) return NVML_ERROR_NOT_SUPPORTED;
  memset(eccCounts, 0, sizeof *eccCounts);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMemoryErrorCounter(nvmlDevice_t device, nvmlMemoryErrorType_t errorType,
                                                           nvmlEccCounterType_t counterType,
                                                           nvmlMemoryLocation_t locationType, unsigned long long* count) {
  DEV(device);
  NEED(count);
  if ((unsigned)errorType >= NVML_MEMORY_ERROR_TYPE_COUNT || (unsigned)counterType >= NVML_ECC_COUNTER_TYPE_COUNT ||
      (unsigned)locationType >= NVML_MEMORY_LOCATION_COUNT)
    return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->ecc) return NVML_ERROR_NOT_SUPPORTED;
  switch (locationType) {
    case NVML_MEMORY_LOCATION_L1_CACHE:
    case NVML_MEMORY_LOCATION_L2_CACHE:
    case NVML_MEMORY_LOCATION_DRAM:
    case NVML_MEMORY_LOCATION_REGISTER_FILE:
    case NVML_MEMORY_LOCATION_SRAM: *count = 0; return NVML_SUCCESS;
    default: return NVML_ERROR_NOT_SUPPORTED;
  }
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetRetiredPages(nvmlDevice_t device, nvmlPageRetirementCause_t cause,
                                                     unsigned int* pageCount, unsigned long long* addresses) {
  DEV(device);
  NEED(pageCount);
  if ((unsigned)cause >= NVML_PAGE_RETIREMENT_CAUSE_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  if (!retired_pages_capable(d)) return NVML_ERROR_NOT_SUPPORTED;
  *pageCount = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetRetiredPages_v2(nvmlDevice_t device, nvmlPageRetirementCause_t cause,
                                                        unsigned int* pageCount, unsigned long long* addresses,
                                                        unsigned long long* timestamps) {
  return nvmlDeviceGetRetiredPages(device, cause, pageCount, addresses);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetRetiredPagesPendingStatus(nvmlDevice_t device, nvmlEnableState_t* isPending) {
  DEV(device);
  NEED(isPending);
  if (!retired_pages_capable(d)) return NVML_ERROR_NOT_SUPPORTED;
  *isPending = NVML_FEATURE_DISABLED;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetRemappedRows(nvmlDevice_t device, unsigned int* corrRows, unsigned int* uncRows,
                                                     unsigned int* isPending, unsigned int* failureOccurred) {
  DEV(device);
  if (!corrRows || !uncRows || !isPending || !failureOccurred) return NVML_ERROR_INVALID_ARGUMENT;
  if (!row_remap_capable(d)) return NVML_ERROR_NOT_SUPPORTED;
  *corrRows = *uncRows = *isPending = *failureOccurred = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetRowRemapperHistogram(nvmlDevice_t device,
                                                             nvmlRowRemapperHistogramValues_t* values) {
  DEV(device);
  NEED(values);
  if (!row_remap_capable(d)) return NVML_ERROR_NOT_SUPPORTED;
  memset(values, 0, sizeof *values);
  values->max = d->hbm ? 640 : 192;  // toutes les banques ont leur disponibilité maximale
  return NVML_SUCCESS;
}

// ===========================================================================
// Thermique / ventilation
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, nvmlTemperatureSensors_t sensorType,
                                                    unsigned int* temp) {
  DEV(device);
  NEED(temp);
  if (sensorType != NVML_TEMPERATURE_GPU) return NVML_ERROR_INVALID_ARGUMENT;
  *temp = nvml::sample(*d).temp;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTemperatureV(nvmlDevice_t device, nvmlTemperature_t* temperature) {
  DEV(device);
  NEED(temperature);
  if (temperature->version != nvmlTemperature_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  if (temperature->sensorType != NVML_TEMPERATURE_GPU) return NVML_ERROR_INVALID_ARGUMENT;
  temperature->temperature = (int)nvml::sample(*d).temp;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTemperatureThreshold(nvmlDevice_t device,
                                                             nvmlTemperatureThresholds_t thresholdType,
                                                             unsigned int* temp) {
  DEV(device);
  NEED(temp);
  unsigned v = 0;
  switch (thresholdType) {
    case NVML_TEMPERATURE_THRESHOLD_SHUTDOWN: v = d->t_shutdown; break;
    case NVML_TEMPERATURE_THRESHOLD_SLOWDOWN: v = d->t_slowdown; break;
    case NVML_TEMPERATURE_THRESHOLD_MEM_MAX: v = d->t_mem_max; break;
    case NVML_TEMPERATURE_THRESHOLD_GPU_MAX: v = d->t_gpu_max; break;
    case NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_MIN: v = d->t_acoustic_min; break;
    case NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_CURR: v = d->t_acoustic_cur; break;
    case NVML_TEMPERATURE_THRESHOLD_ACOUSTIC_MAX: v = d->t_acoustic_max; break;
    case NVML_TEMPERATURE_THRESHOLD_GPS_CURR: v = 0; break;
    default: return NVML_ERROR_INVALID_ARGUMENT;
  }
  if (!v) return NVML_ERROR_NOT_SUPPORTED;
  *temp = v;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMarginTemperature(nvmlDevice_t device, nvmlMarginTemperature_t* marginTempInfo) {
  DEV(device);
  NEED(marginTempInfo);
  if (marginTempInfo->version != nvmlMarginTemperature_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  if (!d->margin_temp) return NVML_ERROR_NOT_SUPPORTED;
  marginTempInfo->marginTemperature = (int)d->t_gpu_max - (int)nvml::sample(*d).temp;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetThermalSettings(nvmlDevice_t device, unsigned int sensorIndex,
                                                        nvmlGpuThermalSettings_t* pThermalSettings) {
  DEV(device);
  NEED(pThermalSettings);
  if (sensorIndex != 0 && sensorIndex != (unsigned)NVML_THERMAL_TARGET_ALL) return NVML_ERROR_INVALID_ARGUMENT;
  memset(pThermalSettings, 0, sizeof *pThermalSettings);
  pThermalSettings->count = 1;
  auto& s0 = pThermalSettings->sensor[0];
  s0.controller = NVML_THERMAL_CONTROLLER_GPU_INTERNAL;
  s0.defaultMinTemp = 0;
  s0.defaultMaxTemp = (int)d->t_shutdown;
  s0.currentTemp = (int)nvml::sample(*d).temp;
  s0.target = NVML_THERMAL_TARGET_GPU;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetNumFans(nvmlDevice_t device, unsigned int* numFans) {
  DEV(device);
  NEED(numFans);
  if (!d->has_fans) return NVML_ERROR_NOT_SUPPORTED;  // refroidissement passif
  *numFans = d->num_fans;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetFanSpeed(nvmlDevice_t device, unsigned int* speed) {
  DEV(device);
  NEED(speed);
  if (!d->has_fans) return NVML_ERROR_NOT_SUPPORTED;
  *speed = nvml::sample(*d).fan;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetFanSpeed_v2(nvmlDevice_t device, unsigned int fan, unsigned int* speed) {
  DEV(device);
  NEED(speed);
  if (!d->has_fans) return NVML_ERROR_NOT_SUPPORTED;
  if (fan >= d->num_fans) return NVML_ERROR_INVALID_ARGUMENT;
  *speed = nvml::sample(*d).fan;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetFanSpeedRPM(nvmlDevice_t device, nvmlFanSpeedInfo_t* fanSpeed) {
  DEV(device);
  NEED(fanSpeed);
  if (fanSpeed->version != nvmlFanSpeedInfo_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  if (!d->has_fans) return NVML_ERROR_NOT_SUPPORTED;
  if (fanSpeed->fan >= d->num_fans) return NVML_ERROR_INVALID_ARGUMENT;
  fanSpeed->speed = nvml::sample(*d).fan * 3300 / 100 + fanSpeed->fan * 7;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTargetFanSpeed(nvmlDevice_t device, unsigned int fan, unsigned int* targetSpeed) {
  return nvmlDeviceGetFanSpeed_v2(device, fan, targetSpeed);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMinMaxFanSpeed(nvmlDevice_t device, unsigned int* minSpeed,
                                                       unsigned int* maxSpeed) {
  DEV(device);
  if (!minSpeed || !maxSpeed) return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->has_fans) return NVML_ERROR_NOT_SUPPORTED;
  *minSpeed = 30;
  *maxSpeed = 100;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetFanControlPolicy_v2(nvmlDevice_t device, unsigned int fan,
                                                            nvmlFanControlPolicy_t* policy) {
  DEV(device);
  NEED(policy);
  if (!d->has_fans) return NVML_ERROR_NOT_SUPPORTED;
  if (fan >= d->num_fans) return NVML_ERROR_INVALID_ARGUMENT;
  *policy = NVML_FAN_POLICY_TEMPERATURE_CONTINOUS_SW;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCoolerInfo(nvmlDevice_t device, nvmlCoolerInfo_t* coolerInfo) {
  DEV(device);
  NEED(coolerInfo);
  if (coolerInfo->version != nvmlCoolerInfo_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  if (!d->has_fans) return NVML_ERROR_NOT_SUPPORTED;
  if (coolerInfo->index >= d->num_fans) return NVML_ERROR_INVALID_ARGUMENT;
  coolerInfo->signalType = NVML_THERMAL_COOLER_SIGNAL_VARIABLE;
  coolerInfo->target = NVML_THERMAL_COOLER_TARGET_GPU_RELATED;
  return NVML_SUCCESS;
}

// ===========================================================================
// Puissance
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int* power) {
  DEV(device);
  NEED(power);
  *power = nvml::sample(*d).power_mw;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPowerManagementMode(nvmlDevice_t device, nvmlEnableState_t* mode) {
  DEV(device);
  NEED(mode);
  *mode = NVML_FEATURE_ENABLED;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPowerManagementLimit(nvmlDevice_t device, unsigned int* limit) {
  DEV(device);
  NEED(limit);
  *limit = nvml::power_limit(*d);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPowerManagementLimitConstraints(nvmlDevice_t device, unsigned int* minLimit,
                                                                        unsigned int* maxLimit) {
  DEV(device);
  if (!minLimit || !maxLimit) return NVML_ERROR_INVALID_ARGUMENT;
  *minLimit = d->pl_min_mw;
  *maxLimit = d->pl_max_mw;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPowerManagementDefaultLimit(nvmlDevice_t device, unsigned int* defaultLimit) {
  DEV(device);
  NEED(defaultLimit);
  *defaultLimit = d->tdp_mw;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t device, unsigned int* limit) {
  return nvmlDeviceGetPowerManagementLimit(device, limit);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetTotalEnergyConsumption(nvmlDevice_t device, unsigned long long* energy) {
  DEV(device);
  NEED(energy);
  *energy = energy_mj(d, nvml::sample(*d));
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPowerSource(nvmlDevice_t device, nvmlPowerSource_t* powerSource) {
  DEV(device);
  NEED(powerSource);
  return NVML_ERROR_NOT_SUPPORTED;  // cartes de bureau / serveur (pas de batterie)
}

// ===========================================================================
// Horloges / performances
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, nvmlClockType_t type, unsigned int* clock) {
  DEV(device);
  NEED(clock);
  if ((unsigned)type >= NVML_CLOCK_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  Dyn s = nvml::sample(*d);
  switch (type) {
    case NVML_CLOCK_GRAPHICS:
    case NVML_CLOCK_SM: *clock = s.gr; break;
    case NVML_CLOCK_MEM: *clock = s.mem; break;
    default: *clock = s.video; break;
  }
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMaxClockInfo(nvmlDevice_t device, nvmlClockType_t type, unsigned int* clock) {
  DEV(device);
  NEED(clock);
  switch (type) {
    case NVML_CLOCK_GRAPHICS:
    case NVML_CLOCK_SM: *clock = d->max_gr; break;
    case NVML_CLOCK_MEM: *clock = d->max_mem; break;
    case NVML_CLOCK_VIDEO: *clock = d->max_video; break;
    default: return NVML_ERROR_INVALID_ARGUMENT;
  }
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDefaultApplicationsClock(nvmlDevice_t device, nvmlClockType_t clockType,
                                                                 unsigned int* clockMHz) {
  DEV(device);
  NEED(clockMHz);
  if ((unsigned)clockType >= NVML_CLOCK_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->default_app_gr) return NVML_ERROR_NOT_SUPPORTED;  // GeForce / stations de travail
  switch (clockType) {
    case NVML_CLOCK_GRAPHICS:
    case NVML_CLOCK_SM: *clockMHz = d->default_app_gr; break;
    case NVML_CLOCK_MEM: *clockMHz = d->default_app_mem; break;
    default: return NVML_ERROR_NOT_SUPPORTED;
  }
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetApplicationsClock(nvmlDevice_t device, nvmlClockType_t clockType,
                                                          unsigned int* clockMHz) {
  DEV(device);
  NEED(clockMHz);
  if ((unsigned)clockType >= NVML_CLOCK_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->default_app_gr) return NVML_ERROR_NOT_SUPPORTED;
  switch (clockType) {
    case NVML_CLOCK_GRAPHICS:
    case NVML_CLOCK_SM: *clockMHz = d->app_gr.load() ? d->app_gr.load() : d->default_app_gr; break;
    case NVML_CLOCK_MEM: *clockMHz = d->app_mem.load() ? d->app_mem.load() : d->default_app_mem; break;
    default: return NVML_ERROR_NOT_SUPPORTED;
  }
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMaxCustomerBoostClock(nvmlDevice_t device, nvmlClockType_t clockType,
                                                              unsigned int* clockMHz) {
  DEV(device);
  NEED(clockMHz);
  if ((unsigned)clockType >= NVML_CLOCK_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  if (!d->datacenter) return NVML_ERROR_NOT_SUPPORTED;
  switch (clockType) {
    case NVML_CLOCK_GRAPHICS:
    case NVML_CLOCK_SM: *clockMHz = d->max_gr; break;
    case NVML_CLOCK_MEM: *clockMHz = d->max_mem; break;
    default: *clockMHz = d->max_video; break;
  }
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetClock(nvmlDevice_t device, nvmlClockType_t clockType, nvmlClockId_t clockId,
                                              unsigned int* clockMHz) {
  switch (clockId) {
    case NVML_CLOCK_ID_CURRENT: return nvmlDeviceGetClockInfo(device, clockType, clockMHz);
    case NVML_CLOCK_ID_APP_CLOCK_TARGET: return nvmlDeviceGetApplicationsClock(device, clockType, clockMHz);
    case NVML_CLOCK_ID_APP_CLOCK_DEFAULT: return nvmlDeviceGetDefaultApplicationsClock(device, clockType, clockMHz);
    case NVML_CLOCK_ID_CUSTOMER_BOOST_MAX: return nvmlDeviceGetMaxCustomerBoostClock(device, clockType, clockMHz);
    default: {
      DEV(device);
      return NVML_ERROR_INVALID_ARGUMENT;
    }
  }
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSupportedMemoryClocks(nvmlDevice_t device, unsigned int* count,
                                                              unsigned int* clocksMHz) {
  DEV(device);
  NEED(count);
  auto v = mem_clocks(d);
  if (*count < v.size()) {
    *count = (unsigned)v.size();
    return NVML_ERROR_INSUFFICIENT_SIZE;
  }
  NEED(clocksMHz);
  for (size_t i = 0; i < v.size(); i++) clocksMHz[i] = v[i];
  *count = (unsigned)v.size();
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSupportedGraphicsClocks(nvmlDevice_t device, unsigned int memoryClockMHz,
                                                                unsigned int* count, unsigned int* clocksMHz) {
  DEV(device);
  NEED(count);
  auto mc = mem_clocks(d);
  if (std::find(mc.begin(), mc.end(), memoryClockMHz) == mc.end()) return NVML_ERROR_NOT_FOUND;
  std::vector<unsigned> v;
  for (int c = (int)d->max_gr; c >= (int)d->idle_gr; c -= 15) v.push_back((unsigned)c);
  if (*count < v.size()) {
    *count = (unsigned)v.size();
    return NVML_ERROR_INSUFFICIENT_SIZE;
  }
  NEED(clocksMHz);
  for (size_t i = 0; i < v.size(); i++) clocksMHz[i] = v[i];
  *count = (unsigned)v.size();
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPerformanceState(nvmlDevice_t device, nvmlPstates_t* pState) {
  DEV(device);
  NEED(pState);
  *pState = nvml::sample(*d).pstate;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetPowerState(nvmlDevice_t device, nvmlPstates_t* pState) {
  return nvmlDeviceGetPerformanceState(device, pState);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSupportedPerformanceStates(nvmlDevice_t device, nvmlPstates_t* pstates,
                                                                   unsigned int size) {
  DEV(device);
  NEED(pstates);
  // `size` est la taille du tableau en octets (cf. pynvml / nvidia-smi)
  auto v = pstates_of(d);
  unsigned entries = size / sizeof(nvmlPstates_t);
  if (entries < v.size()) return NVML_ERROR_INSUFFICIENT_SIZE;
  for (unsigned i = 0; i < entries; i++) pstates[i] = i < v.size() ? v[i] : NVML_PSTATE_UNKNOWN;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMinMaxClockOfPState(nvmlDevice_t device, nvmlClockType_t type,
                                                            nvmlPstates_t pstate, unsigned int* minClockMHz,
                                                            unsigned int* maxClockMHz) {
  DEV(device);
  if (!minClockMHz || !maxClockMHz || (unsigned)type >= NVML_CLOCK_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  auto ps = pstates_of(d);
  if (std::find(ps.begin(), ps.end(), pstate) == ps.end()) return NVML_ERROR_NOT_SUPPORTED;
  unsigned mem_p2 = (d->geforce && d->max_mem > 5000) ? d->max_mem - 250 : d->max_mem;
  switch (type) {
    case NVML_CLOCK_GRAPHICS:
    case NVML_CLOCK_SM:
      *minClockMHz = d->idle_gr;
      *maxClockMHz = pstate == NVML_PSTATE_8 ? std::min(d->max_gr, 1200u) : d->max_gr;
      break;
    case NVML_CLOCK_MEM:
      if (pstate == NVML_PSTATE_0) *minClockMHz = *maxClockMHz = d->max_mem;
      else if (pstate == NVML_PSTATE_2) *minClockMHz = *maxClockMHz = mem_p2;
      else if (pstate == NVML_PSTATE_5) *minClockMHz = *maxClockMHz = 810;
      else *minClockMHz = *maxClockMHz = d->idle_mem;
      break;
    default:
      *minClockMHz = d->idle_video;
      *maxClockMHz = d->max_video;
      break;
  }
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDynamicPstatesInfo(nvmlDevice_t device,
                                                           nvmlGpuDynamicPstatesInfo_t* pDynamicPstatesInfo) {
  DEV(device);
  NEED(pDynamicPstatesInfo);
  Dyn s = nvml::sample(*d);
  memset(pDynamicPstatesInfo, 0, sizeof *pDynamicPstatesInfo);
  auto set = [&](int dom, unsigned pct, unsigned inc, unsigned dec) {
    auto& u = pDynamicPstatesInfo->utilization[dom];
    u.bIsPresent = 1;
    u.percentage = pct;
    u.incThreshold = inc;
    u.decThreshold = dec;
  };
  set(NVML_GPU_UTILIZATION_DOMAIN_GPU, (unsigned)s.util, 30, 15);
  set(NVML_GPU_UTILIZATION_DOMAIN_FB, (unsigned)s.mem_util, 30, 15);
  set(NVML_GPU_UTILIZATION_DOMAIN_VID, 0, 40, 15);
  set(NVML_GPU_UTILIZATION_DOMAIN_BUS, s.util ? (unsigned)std::max(1, s.util / 8) : 0, 30, 15);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCurrentClocksEventReasons(nvmlDevice_t device,
                                                                  unsigned long long* clocksEventReasons) {
  DEV(device);
  NEED(clocksEventReasons);
  *clocksEventReasons = nvml::sample(*d).reasons;
  return NVML_SUCCESS;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetCurrentClocksThrottleReasons(nvmlDevice_t device,
                                                                     unsigned long long* clocksThrottleReasons) {
  return nvmlDeviceGetCurrentClocksEventReasons(device, clocksThrottleReasons);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSupportedClocksEventReasons(nvmlDevice_t device,
                                                                    unsigned long long* supportedClocksEventReasons) {
  DEV(device);
  NEED(supportedClocksEventReasons);
  *supportedClocksEventReasons = nvmlClocksEventReasonAll;
  return NVML_SUCCESS;
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSupportedClocksThrottleReasons(nvmlDevice_t device,
                                                                       unsigned long long* supportedClocksThrottleReasons) {
  return nvmlDeviceGetSupportedClocksEventReasons(device, supportedClocksThrottleReasons);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetViolationStatus(nvmlDevice_t device, nvmlPerfPolicyType_t perfPolicyType,
                                                        nvmlViolationTime_t* violTime) {
  DEV(device);
  NEED(violTime);
  unsigned p = (unsigned)perfPolicyType;
  if (!(p <= NVML_PERF_POLICY_RELIABILITY || p == NVML_PERF_POLICY_TOTAL_APP_CLOCKS ||
        p == NVML_PERF_POLICY_TOTAL_BASE_CLOCKS))
    return NVML_ERROR_INVALID_ARGUMENT;
  violTime->referenceTime = nvml::now_us_epoch();
  violTime->violationTime = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetAdaptiveClockInfoStatus(nvmlDevice_t device, unsigned int* adaptiveClockStatus) {
  DEV(device);
  NEED(adaptiveClockStatus);
  *adaptiveClockStatus = d->arch >= NVML_DEVICE_ARCH_AMPERE && d->arch != NVML_DEVICE_ARCH_UNKNOWN
                             ? NVML_ADAPTIVE_CLOCKING_INFO_STATUS_ENABLED
                             : NVML_ADAPTIVE_CLOCKING_INFO_STATUS_DISABLED;
  return NVML_SUCCESS;
}

// ===========================================================================
// Utilisation
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t* utilization) {
  DEV(device);
  NEED(utilization);
  Dyn s = nvml::sample(*d);
  utilization->gpu = (unsigned)s.util;
  utilization->memory = (unsigned)s.mem_util;
  return NVML_SUCCESS;
}

static nvmlReturn_t engine_util(nvmlDevice_t device, unsigned* utilization, unsigned* period, bool supported) {
  DEV(device);
  if (!utilization || !period) return NVML_ERROR_INVALID_ARGUMENT;
  if (!supported) return NVML_ERROR_NOT_SUPPORTED;
  *utilization = 0;  // pas d'encodage / décodage vidéo émulé
  *period = 167000;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                           unsigned int* samplingPeriodUs) {
  return engine_util(device, utilization, samplingPeriodUs, true);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetDecoderUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                           unsigned int* samplingPeriodUs) {
  return engine_util(device, utilization, samplingPeriodUs, true);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetJpgUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                       unsigned int* samplingPeriodUs) {
  bool ok = nvml::valid_handle(device) && device->arch >= NVML_DEVICE_ARCH_AMPERE &&
            device->arch != NVML_DEVICE_ARCH_UNKNOWN;
  return engine_util(device, utilization, samplingPeriodUs, ok);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetOfaUtilization(nvmlDevice_t device, unsigned int* utilization,
                                                       unsigned int* samplingPeriodUs) {
  bool ok = nvml::valid_handle(device) && device->arch >= NVML_DEVICE_ARCH_AMPERE &&
            device->arch != NVML_DEVICE_ARCH_UNKNOWN;
  return engine_util(device, utilization, samplingPeriodUs, ok);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderCapacity(nvmlDevice_t device, nvmlEncoderType_t encoderQueryType,
                                                        unsigned int* encoderCapacity) {
  DEV(device);
  NEED(encoderCapacity);
  if (encoderQueryType != NVML_ENCODER_QUERY_H264 && encoderQueryType != NVML_ENCODER_QUERY_HEVC &&
      encoderQueryType != NVML_ENCODER_QUERY_AV1)
    return NVML_ERROR_INVALID_ARGUMENT;
  if (!has_nvenc(d)) return NVML_ERROR_NOT_SUPPORTED;
  if (encoderQueryType == NVML_ENCODER_QUERY_AV1 && prof(d).cc_int() < 89) return NVML_ERROR_NOT_SUPPORTED;
  *encoderCapacity = 100;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderStats(nvmlDevice_t device, unsigned int* sessionCount,
                                                     unsigned int* averageFps, unsigned int* averageLatency) {
  DEV(device);
  if (!sessionCount || !averageFps || !averageLatency) return NVML_ERROR_INVALID_ARGUMENT;
  *sessionCount = *averageFps = *averageLatency = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetEncoderSessions(nvmlDevice_t device, unsigned int* sessionCount,
                                                        nvmlEncoderSessionInfo_t* sessionInfos) {
  DEV(device);
  NEED(sessionCount);
  *sessionCount = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetFBCStats(nvmlDevice_t device, nvmlFBCStats_t* fbcStats) {
  DEV(device);
  NEED(fbcStats);
  memset(fbcStats, 0, sizeof *fbcStats);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetFBCSessions(nvmlDevice_t device, unsigned int* sessionCount,
                                                    nvmlFBCSessionInfo_t* sessionInfo) {
  DEV(device);
  NEED(sessionCount);
  *sessionCount = 0;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSamples(nvmlDevice_t device, nvmlSamplingType_t type,
                                                unsigned long long lastSeenTimeStamp, nvmlValueType_t* sampleValType,
                                                unsigned int* sampleCount, nvmlSample_t* samples) {
  DEV(device);
  if (!sampleValType || !sampleCount) return NVML_ERROR_INVALID_ARGUMENT;
  Dyn s = nvml::sample(*d);
  unsigned v = 0;
  switch (type) {
    case NVML_TOTAL_POWER_SAMPLES: v = s.power_mw; break;
    case NVML_GPU_UTILIZATION_SAMPLES: v = (unsigned)s.util; break;
    case NVML_MEMORY_UTILIZATION_SAMPLES: v = (unsigned)s.mem_util; break;
    case NVML_ENC_UTILIZATION_SAMPLES:
    case NVML_DEC_UTILIZATION_SAMPLES:
    case NVML_JPG_UTILIZATION_SAMPLES:
    case NVML_OFA_UTILIZATION_SAMPLES: v = 0; break;
    case NVML_PROCESSOR_CLK_SAMPLES: v = s.gr; break;
    case NVML_MEMORY_CLK_SAMPLES: v = s.mem; break;
    case NVML_MODULE_POWER_SAMPLES: return NVML_ERROR_NOT_SUPPORTED;
    default: return NVML_ERROR_INVALID_ARGUMENT;
  }
  *sampleValType = NVML_VALUE_TYPE_UNSIGNED_INT;
  uint64_t now = nvml::now_us_epoch();
  if (lastSeenTimeStamp >= now) return NVML_ERROR_NOT_FOUND;
  if (!samples) {
    *sampleCount = 1;
    return NVML_SUCCESS;
  }
  if (*sampleCount == 0) return NVML_ERROR_INSUFFICIENT_SIZE;
  samples[0].timeStamp = now;
  samples[0].sampleValue.ullVal = 0;
  samples[0].sampleValue.uiVal = v;
  *sampleCount = 1;
  return NVML_SUCCESS;
}

// Répartit l'utilisation de l'appareil entre ses processus (au prorata de la mémoire).
static std::vector<std::pair<unsigned, unsigned>> split_util(const Dyn& s, int total) {
  std::vector<std::pair<unsigned, unsigned>> r;
  uint64_t sum = 0;
  for (auto& p : s.procs) sum += p.mem;
  for (auto& p : s.procs) {
    double share = sum ? (double)p.mem / (double)sum : 1.0 / (double)s.procs.size();
    r.push_back({p.pid, (unsigned)std::lround(total * share)});
  }
  return r;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetProcessUtilization(nvmlDevice_t device,
                                                           nvmlProcessUtilizationSample_t* utilization,
                                                           unsigned int* processSamplesCount,
                                                           unsigned long long lastSeenTimeStamp) {
  DEV(device);
  NEED(processSamplesCount);
  Dyn s = nvml::sample(*d);
  uint64_t now = nvml::now_us_epoch();
  if (s.procs.empty() || lastSeenTimeStamp >= now) return NVML_ERROR_NOT_FOUND;
  unsigned n = (unsigned)s.procs.size();
  if (!utilization || *processSamplesCount < n) {
    *processSamplesCount = n;
    return NVML_ERROR_INSUFFICIENT_SIZE;
  }
  auto sm = split_util(s, s.util);
  auto mem = split_util(s, s.mem_util);
  for (unsigned i = 0; i < n; i++) {
    memset(&utilization[i], 0, sizeof utilization[i]);
    utilization[i].pid = sm[i].first;
    utilization[i].timeStamp = now;
    utilization[i].smUtil = sm[i].second;
    utilization[i].memUtil = mem[i].second;
  }
  *processSamplesCount = n;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetProcessesUtilizationInfo(nvmlDevice_t device,
                                                                 nvmlProcessesUtilizationInfo_t* procesesUtilInfo) {
  DEV(device);
  NEED(procesesUtilInfo);
  if (procesesUtilInfo->version != nvmlProcessesUtilizationInfo_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  Dyn s = nvml::sample(*d);
  uint64_t now = nvml::now_us_epoch();
  if (s.procs.empty() || procesesUtilInfo->lastSeenTimeStamp >= now) return NVML_ERROR_NOT_FOUND;
  unsigned n = (unsigned)s.procs.size();
  if (!procesesUtilInfo->procUtilArray || procesesUtilInfo->processSamplesCount < n) {
    procesesUtilInfo->processSamplesCount = n;
    return NVML_ERROR_INSUFFICIENT_SIZE;
  }
  auto sm = split_util(s, s.util);
  auto mem = split_util(s, s.mem_util);
  for (unsigned i = 0; i < n; i++) {
    auto& e = procesesUtilInfo->procUtilArray[i];
    memset(&e, 0, sizeof e);
    e.timeStamp = now;
    e.pid = sm[i].first;
    e.smUtil = sm[i].second;
    e.memUtil = mem[i].second;
  }
  procesesUtilInfo->processSamplesCount = n;
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetFieldValues(nvmlDevice_t device, int valuesCount, nvmlFieldValue_t* values) {
  DEV(device);
  if (valuesCount <= 0 || !values) return NVML_ERROR_INVALID_ARGUMENT;
  Dyn s = nvml::sample(*d);
  long long ts = (long long)nvml::now_us_epoch();
  for (int i = 0; i < valuesCount; i++) {
    nvmlFieldValue_t& f = values[i];
    f.timestamp = ts;
    f.latencyUsec = 0;
    f.value.ullVal = 0;
    f.nvmlReturn = NVML_SUCCESS;
    auto u32 = [&](unsigned v) {
      f.valueType = NVML_VALUE_TYPE_UNSIGNED_INT;
      f.value.uiVal = v;
    };
    auto u64 = [&](unsigned long long v) {
      f.valueType = NVML_VALUE_TYPE_UNSIGNED_LONG_LONG;
      f.value.ullVal = v;
    };
    auto s32 = [&](int v) {
      f.valueType = NVML_VALUE_TYPE_SIGNED_INT;
      f.value.siVal = v;
    };
    auto unsupported = [&] { f.nvmlReturn = NVML_ERROR_NOT_SUPPORTED; };
    const bool gpu_scope = f.scopeId == 0;
    switch (f.fieldId) {
      case NVML_FI_DEV_ECC_CURRENT:
      case NVML_FI_DEV_ECC_PENDING: d->ecc ? u32(1) : unsupported(); break;
      case NVML_FI_DEV_ECC_SBE_VOL_TOTAL:
      case NVML_FI_DEV_ECC_DBE_VOL_TOTAL:
      case NVML_FI_DEV_ECC_SBE_AGG_TOTAL:
      case NVML_FI_DEV_ECC_DBE_AGG_TOTAL: d->ecc ? u64(0) : unsupported(); break;
      case NVML_FI_DEV_RETIRED_SBE:
      case NVML_FI_DEV_RETIRED_DBE:
      case NVML_FI_DEV_RETIRED_PENDING:
      case NVML_FI_DEV_RETIRED_PENDING_SBE:
      case NVML_FI_DEV_RETIRED_PENDING_DBE: retired_pages_capable(d) ? u64(0) : unsupported(); break;
      case NVML_FI_DEV_MEMORY_TEMP: d->hbm ? u32(s.mem_temp) : unsupported(); break;
      case NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION: u64(energy_mj(d, s)); break;
      case NVML_FI_DEV_NVLINK_LINK_COUNT: u32(0); break;
      case NVML_FI_DEV_PCIE_REPLAY_COUNTER:
      case NVML_FI_DEV_PCIE_REPLAY_ROLLOVER_COUNTER: u32(0); break;
      case NVML_FI_DEV_REMAPPED_COR:
      case NVML_FI_DEV_REMAPPED_UNC:
      case NVML_FI_DEV_REMAPPED_PENDING:
      case NVML_FI_DEV_REMAPPED_FAILURE: row_remap_capable(d) ? u32(0) : unsupported(); break;
      case NVML_FI_DEV_POWER_AVERAGE: gpu_scope ? u32(s.power_avg_mw) : unsupported(); break;
      case NVML_FI_DEV_POWER_INSTANT: gpu_scope ? u32(s.power_mw) : unsupported(); break;
      case NVML_FI_DEV_POWER_MIN_LIMIT: gpu_scope ? u32(d->pl_min_mw) : unsupported(); break;
      case NVML_FI_DEV_POWER_MAX_LIMIT: gpu_scope ? u32(d->pl_max_mw) : unsupported(); break;
      case NVML_FI_DEV_POWER_DEFAULT_LIMIT: gpu_scope ? u32(d->tdp_mw) : unsupported(); break;
      case NVML_FI_DEV_POWER_CURRENT_LIMIT:
      case NVML_FI_DEV_POWER_REQUESTED_LIMIT: gpu_scope ? u32(nvml::power_limit(*d)) : unsupported(); break;
      case NVML_FI_DEV_ENERGY: gpu_scope ? u64(energy_mj(d, s)) : unsupported(); break;
      case NVML_FI_DEV_TEMPERATURE_SHUTDOWN_TLIMIT:
        d->margin_temp ? s32((int)d->t_gpu_max - (int)d->t_shutdown) : unsupported();
        break;
      case NVML_FI_DEV_TEMPERATURE_SLOWDOWN_TLIMIT:
        d->margin_temp ? s32((int)d->t_gpu_max - (int)d->t_slowdown) : unsupported();
        break;
      case NVML_FI_DEV_TEMPERATURE_GPU_MAX_TLIMIT: d->margin_temp ? s32(0) : unsupported(); break;
      default: unsupported(); break;
    }
  }
  return NVML_SUCCESS;
}

// ===========================================================================
// Processus (segment partagé gpuemu)
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t device, unsigned int* infoCount,
                                                                   nvmlProcessInfo_t* infos) {
  DEV(device);
  return fill_process_array(nvml::processes_of(*d), infoCount, infos, [](nvmlProcessInfo_t& o, const Proc& p) {
    o.pid = p.pid;
    o.usedGpuMemory = p.mem;
    o.gpuInstanceId = 0xFFFFFFFFu;
    o.computeInstanceId = 0xFFFFFFFFu;
  });
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v2(nvmlDevice_t device, unsigned int* infoCount,
                                                                   nvmlProcessInfo_v2_t* infos) {
  DEV(device);
  return fill_process_array(nvml::processes_of(*d), infoCount, infos, [](nvmlProcessInfo_v2_t& o, const Proc& p) {
    o.pid = p.pid;
    o.usedGpuMemory = p.mem;
    o.gpuInstanceId = 0xFFFFFFFFu;
    o.computeInstanceId = 0xFFFFFFFFu;
  });
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetComputeRunningProcesses(nvmlDevice_t device, unsigned int* infoCount,
                                                                nvmlProcessInfo_v1_t* infos) {
  DEV(device);
  return fill_process_array(nvml::processes_of(*d), infoCount, infos, [](nvmlProcessInfo_v1_t& o, const Proc& p) {
    o.pid = p.pid;
    o.usedGpuMemory = p.mem;
  });
}

// Aucun processus graphique ni MPS sur un GPU émulé
template <class T>
static nvmlReturn_t no_processes(nvmlDevice_t device, unsigned* infoCount, T* infos) {
  DEV(device);
  return fill_process_array(std::vector<Proc>{}, infoCount, infos, [](T&, const Proc&) {});
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v3(nvmlDevice_t device, unsigned int* infoCount,
                                                                    nvmlProcessInfo_t* infos) {
  return no_processes(device, infoCount, infos);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses_v2(nvmlDevice_t device, unsigned int* infoCount,
                                                                    nvmlProcessInfo_v2_t* infos) {
  return no_processes(device, infoCount, infos);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetGraphicsRunningProcesses(nvmlDevice_t device, unsigned int* infoCount,
                                                                 nvmlProcessInfo_v1_t* infos) {
  return no_processes(device, infoCount, infos);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMPSComputeRunningProcesses_v3(nvmlDevice_t device, unsigned int* infoCount,
                                                                      nvmlProcessInfo_t* infos) {
  return no_processes(device, infoCount, infos);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMPSComputeRunningProcesses_v2(nvmlDevice_t device, unsigned int* infoCount,
                                                                      nvmlProcessInfo_v2_t* infos) {
  return no_processes(device, infoCount, infos);
}
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetMPSComputeRunningProcesses(nvmlDevice_t device, unsigned int* infoCount,
                                                                   nvmlProcessInfo_v1_t* infos) {
  return no_processes(device, infoCount, infos);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetRunningProcessDetailList(nvmlDevice_t device, nvmlProcessDetailList_t* plist) {
  DEV(device);
  NEED(plist);
  if (plist->version != nvmlProcessDetailList_v1) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  std::vector<Proc> procs;
  if (plist->mode == NVML_PROCESS_MODE_COMPUTE) procs = nvml::processes_of(*d);
  else if (plist->mode != NVML_PROCESS_MODE_GRAPHICS && plist->mode != NVML_PROCESS_MODE_MPS)
    return NVML_ERROR_INVALID_ARGUMENT;
  return fill_process_array(procs, &plist->numProcArrayEntries, plist->procArray,
                            [](nvmlProcessDetail_v1_t& o, const Proc& p) {
                              o.pid = p.pid;
                              o.usedGpuMemory = p.mem;
                              o.gpuInstanceId = 0xFFFFFFFFu;
                              o.computeInstanceId = 0xFFFFFFFFu;
                              o.usedGpuCcProtectedMemory = 0;
                            });
}

// ===========================================================================
// Événements : aucun événement n'est jamais émis (attente = délai écoulé)
// ===========================================================================
struct nvmlEventSet_st {
  uint32_t magic = 0x45565453;  // "EVTS"
  std::atomic<unsigned long long> types{0};
};

static unsigned long long supported_events(const nvmlDevice_st* d) {
  unsigned long long t = nvmlEventTypePState | nvmlEventTypeXidCriticalError | nvmlEventTypeClock;
  if (d->ecc) t |= nvmlEventTypeSingleBitEccError | nvmlEventTypeDoubleBitEccError;
  if (d->mig_capable) t |= nvmlEventMigConfigChange;
  return t;
}

GPUEMU_EXPORT nvmlReturn_t nvmlEventSetCreate(nvmlEventSet_t* set) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  NEED(set);
  *set = new nvmlEventSet_st();
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceGetSupportedEventTypes(nvmlDevice_t device, unsigned long long* eventTypes) {
  DEV(device);
  NEED(eventTypes);
  *eventTypes = supported_events(d);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceRegisterEvents(nvmlDevice_t device, unsigned long long eventTypes,
                                                    nvmlEventSet_t set) {
  DEV(device);
  if (!set || set->magic != 0x45565453) return NVML_ERROR_INVALID_ARGUMENT;
  if (eventTypes & ~supported_events(d)) return NVML_ERROR_NOT_SUPPORTED;
  set->types.fetch_or(eventTypes);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlEventSetWait_v2(nvmlEventSet_t set, nvmlEventData_t* data, unsigned int timeoutms) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!set || set->magic != 0x45565453 || !data) return NVML_ERROR_INVALID_ARGUMENT;
  if (timeoutms) {
    timespec ts{(time_t)(timeoutms / 1000), (long)(timeoutms % 1000) * 1000000L};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
  }
  return NVML_ERROR_TIMEOUT;
}
GPUEMU_EXPORT nvmlReturn_t nvmlEventSetWait(nvmlEventSet_t set, nvmlEventData_t* data, unsigned int timeoutms) {
  return nvmlEventSetWait_v2(set, data, timeoutms);
}

GPUEMU_EXPORT nvmlReturn_t nvmlEventSetFree(nvmlEventSet_t set) {
  if (!is_init()) return NVML_ERROR_UNINITIALIZED;
  if (!set || set->magic != 0x45565453) return NVML_ERROR_INVALID_ARGUMENT;
  set->magic = 0;
  delete set;
  return NVML_SUCCESS;
}

// ===========================================================================
// Modifications : refusées hors root (NVML_ERROR_NO_PERMISSION, comme le vrai
// pilote) ; en root, appliquées à ce processus uniquement.
// ===========================================================================
GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetPersistenceMode(nvmlDevice_t device, nvmlEnableState_t mode) {
  SETTER(device);
  if (mode != NVML_FEATURE_DISABLED && mode != NVML_FEATURE_ENABLED) return NVML_ERROR_INVALID_ARGUMENT;
  d->persistence.store(mode == NVML_FEATURE_ENABLED);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetComputeMode(nvmlDevice_t device, nvmlComputeMode_t mode) {
  SETTER(device);
  if ((unsigned)mode >= NVML_COMPUTEMODE_COUNT) return NVML_ERROR_INVALID_ARGUMENT;
  if (mode == NVML_COMPUTEMODE_EXCLUSIVE_THREAD) return NVML_ERROR_NOT_SUPPORTED;
  d->compute_mode.store(mode);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetPowerManagementLimit(nvmlDevice_t device, unsigned int limit) {
  SETTER(device);
  if (limit < d->pl_min_mw || limit > d->pl_max_mw) return NVML_ERROR_INVALID_ARGUMENT;
  d->power_limit_mw.store(limit);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetPowerManagementLimit_v2(nvmlDevice_t device, nvmlPowerValue_v2_t* powerValue) {
  if (!powerValue) return NVML_ERROR_INVALID_ARGUMENT;
  if (powerValue->version != nvmlPowerValue_v2) return NVML_ERROR_ARGUMENT_VERSION_MISMATCH;
  if (powerValue->powerScope != 0) {
    SETTER(device);
    (void)d;
    return NVML_ERROR_NOT_SUPPORTED;
  }
  return nvmlDeviceSetPowerManagementLimit(device, powerValue->powerValueMw);
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetApplicationsClocks(nvmlDevice_t device, unsigned int memClockMHz,
                                                           unsigned int graphicsClockMHz) {
  SETTER(device);
  if (!d->default_app_gr) return NVML_ERROR_NOT_SUPPORTED;
  auto mc = mem_clocks(d);
  if (std::find(mc.begin(), mc.end(), memClockMHz) == mc.end() || graphicsClockMHz > d->max_gr ||
      graphicsClockMHz < d->idle_gr)
    return NVML_ERROR_INVALID_ARGUMENT;
  d->app_mem.store(memClockMHz);
  d->app_gr.store(graphicsClockMHz);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceResetApplicationsClocks(nvmlDevice_t device) {
  SETTER(device);
  if (!d->default_app_gr) return NVML_ERROR_NOT_SUPPORTED;
  d->app_mem.store(0);
  d->app_gr.store(0);
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetGpuLockedClocks(nvmlDevice_t device, unsigned int minGpuClockMHz,
                                                        unsigned int maxGpuClockMHz) {
  SETTER(device);
  if (minGpuClockMHz > maxGpuClockMHz) return NVML_ERROR_INVALID_ARGUMENT;
  d->locked_gr_max.store(std::min(maxGpuClockMHz, d->max_gr));
  return NVML_SUCCESS;
}

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceResetGpuLockedClocks(nvmlDevice_t device) {
  SETTER(device);
  d->locked_gr_max.store(0);
  return NVML_SUCCESS;
}

#define NVML_SETTER_NOT_SUPPORTED(name, ...)                     \
  GPUEMU_EXPORT nvmlReturn_t name(nvmlDevice_t device, ##__VA_ARGS__) { \
    SETTER(device);                                              \
    (void)d;                                                     \
    return NVML_ERROR_NOT_SUPPORTED;                             \
  }

NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetEccMode, nvmlEnableState_t)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceClearEccErrorCounts, nvmlEccCounterType_t)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetDriverModel, nvmlDriverModel_t, unsigned int)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetMemoryLockedClocks, unsigned int, unsigned int)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceResetMemoryLockedClocks)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetAutoBoostedClocksEnabled, nvmlEnableState_t)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetDefaultAutoBoostedClocksEnabled, nvmlEnableState_t, unsigned int)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetGpuOperationMode, nvmlGpuOperationMode_t)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetAPIRestriction, nvmlRestrictedAPI_t, nvmlEnableState_t)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetAccountingMode, nvmlEnableState_t)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceClearAccountingPids)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetFanSpeed_v2, unsigned int, unsigned int)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetDefaultFanSpeed_v2, unsigned int)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetFanControlPolicy, unsigned int, nvmlFanControlPolicy_t)
NVML_SETTER_NOT_SUPPORTED(nvmlDeviceSetTemperatureThreshold, nvmlTemperatureThresholds_t, int*)

GPUEMU_EXPORT nvmlReturn_t nvmlDeviceSetMigMode(nvmlDevice_t device, unsigned int mode, nvmlReturn_t* activationStatus) {
  SETTER(device);
  if (!activationStatus) return NVML_ERROR_INVALID_ARGUMENT;
  *activationStatus = NVML_ERROR_NOT_SUPPORTED;
  return NVML_ERROR_NOT_SUPPORTED;
}
