// gpuemu — OpenCL : plateformes, appareils et requêtes d'informations
//
// Une plateforme par fabricant présent dans la liste des GPU émulés, avec les
// chaînes des vrais pilotes (NVIDIA CUDA, AMD APP / ROCm, Intel NEO).
#include <time.h>

#include <algorithm>
#include <cmath>
#include <mutex>

#include "gpuemu/shared_state.h"
#include "ocl_internal.h"

using namespace gpuemu;
using namespace gpuemu::ocl;

namespace gpuemu::ocl {

std::string join(const std::vector<std::string>& v, const char* sep) {
  std::string r;
  for (size_t i = 0; i < v.size(); i++) {
    if (i) r += sep;
    r += v[i];
  }
  return r;
}

uint64_t now_ns() { return shm::now_ns(); }

// Octets alloués par appareil (pour CL_DEVICE_GLOBAL_FREE_MEMORY_AMD)
std::atomic<int64_t> g_dev_alloc[shm::kMaxDevices];

namespace {

constexpr cl_version V(int a, int b, int c) { return CL_MAKE_VERSION(a, b, c); }

const char* kNvPlatformVersionFmt = "OpenCL 3.0 CUDA %d.%d.%d";
const char* kAmdAppVersion = "3649.0";

bool is_gcn_family(const std::string& gfx) { return gfx.rfind("gfx9", 0) == 0 || gfx.rfind("gfx8", 0) == 0; }

int intel_eus_per_xecore(const GpuProfile& p) { return p.intel_gen == "Xe-HPG" || p.intel_gen == "Xe-LPG" ? 16 : 8; }

void setup_nvidia(_cl_device_id& d) {
  const GpuProfile& p = *d.prof;
  d.name = p.name;
  d.vendor_str = "NVIDIA Corporation";
  d.driver_version = emu_config().nvidia_driver_version;
  d.version = "OpenCL 3.0 CUDA";
  d.numeric_version = V(3, 0, 0);
  d.c_version = "OpenCL C 1.2 ";
  d.c_all_versions = {V(1, 0, 0), V(1, 1, 0), V(1, 2, 0), V(3, 0, 0)};
  d.compute_units = (cl_uint)p.compute_units;
  d.max_wg = (size_t)p.max_threads_per_block;
  for (int i = 0; i < 3; i++) d.max_items[i] = (size_t)p.max_block_dim[i];
  d.local_mem = p.shared_mem_per_block ? p.shared_mem_per_block : 49152;
  d.const_mem = p.const_mem ? p.const_mem : 65536;
  d.global_mem = p.vram_bytes;
  d.max_alloc = std::max<cl_ulong>(p.vram_bytes / 4, 128ull << 20);
  d.max_param_size = 4352;
  d.max_const_args = 9;
  d.mem_base_align_bits = 4096;
  d.cacheline = 128;
  d.global_cache = (cl_ulong)p.compute_units * 28672;
  d.profiling_res_ns = 1000;
  cl_uint pv[7] = {1, 1, 1, 1, 1, 1, 0};
  memcpy(d.pref_vec, pv, sizeof pv);
  d.fp64 = true;
  d.fp16 = false;
  d.wavefront = 32;
  d.svm_caps = CL_DEVICE_SVM_COARSE_GRAIN_BUFFER;
  d.atomic_caps = CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP;
  d.fence_caps = CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP;
  d.non_uniform_wg = false;
  d.wg_collective = false;
  d.generic_as = false;
  d.printf_buffer = 1u << 20;
  d.latest_conformance = "v2022-10-05-00";
  d.ext_list = {"cl_khr_global_int32_base_atomics", "cl_khr_global_int32_extended_atomics",
                "cl_khr_local_int32_base_atomics",  "cl_khr_local_int32_extended_atomics",
                "cl_khr_fp64",                      "cl_khr_byte_addressable_store",
                "cl_khr_icd",                       "cl_nv_compiler_options",
                "cl_nv_device_attribute_query",     "cl_nv_pragma_unroll",
                "cl_nv_copy_opts",                  "cl_khr_int64_base_atomics",
                "cl_khr_int64_extended_atomics",    "cl_khr_device_uuid",
                "cl_khr_pci_bus_info",              "cl_khr_create_command_queue",
                "cl_khr_suggested_local_work_size"};
  d.c_features = {"__opencl_c_fp64", "__opencl_c_int64"};
  // Cible PTX : celle de l'appareil (bornée à sm_90 : ISA PTX 8.0)
  int cc = p.cc_int();
  if (cc > 90) cc = 90;
  if (cc < 50) cc = 50;
  d.ptx_arch = "sm_" + std::to_string(cc);
  d.ptx_isa = 80;
}

void setup_amd(_cl_device_id& d) {
  const GpuProfile& p = *d.prof;
  bool gcn = is_gcn_family(p.gfx_target);
  d.name = p.gfx_target.empty() ? "gfx1100" : p.gfx_target;
  if (gcn) d.name += ":sramecc+:xnack-";
  d.board_name = p.name;
  d.vendor_str = "Advanced Micro Devices, Inc.";
  d.driver_version = std::string(kAmdAppVersion) + " (HSA1.1,LC)";
  d.version = "OpenCL 2.0 ";
  d.numeric_version = V(2, 0, 0);
  d.c_version = "OpenCL C 2.0 ";
  d.c_all_versions = {V(1, 0, 0), V(1, 1, 0), V(1, 2, 0), V(2, 0, 0)};
  // ROCm (mode WGP) annonce les WGP sur RDNA : 2 CU par unité.
  d.compute_units = (cl_uint)(gcn ? p.compute_units : std::max(1, p.compute_units / 2));
  d.max_wg = 256;
  d.max_items[0] = d.max_items[1] = d.max_items[2] = 1024;
  d.local_mem = 65536;
  d.global_mem = p.vram_bytes;
  d.max_alloc = (cl_ulong)((double)p.vram_bytes * 0.85);
  d.const_mem = d.max_alloc;
  d.max_param_size = 1024;
  d.max_const_args = 8;
  d.mem_base_align_bits = 1024;
  d.cacheline = gcn ? 64 : 128;
  d.global_cache = p.l2_cache_bytes ? p.l2_cache_bytes : (4ull << 20);
  d.profiling_res_ns = 1;
  cl_uint pv[7] = {4, 2, 1, 1, 1, 1, 1};
  memcpy(d.pref_vec, pv, sizeof pv);
  d.fp64 = p.fp64_ratio > 0;
  d.fp16 = true;
  d.wavefront = (cl_uint)(p.warp_size ? p.warp_size : (gcn ? 64 : 32));
  d.svm_caps = CL_DEVICE_SVM_COARSE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_BUFFER;
  d.atomic_caps = CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL | CL_DEVICE_ATOMIC_ORDER_SEQ_CST |
                  CL_DEVICE_ATOMIC_SCOPE_WORK_ITEM | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP | CL_DEVICE_ATOMIC_SCOPE_DEVICE;
  d.fence_caps = d.atomic_caps;
  d.non_uniform_wg = true;
  d.wg_collective = true;
  d.generic_as = true;
  d.printf_buffer = 4u << 20;
  d.latest_conformance = "";
  d.ext_list = {"cl_khr_fp64",
                "cl_khr_global_int32_base_atomics",
                "cl_khr_global_int32_extended_atomics",
                "cl_khr_local_int32_base_atomics",
                "cl_khr_local_int32_extended_atomics",
                "cl_khr_int64_base_atomics",
                "cl_khr_int64_extended_atomics",
                "cl_khr_byte_addressable_store",
                "cl_khr_fp16",
                "cl_amd_device_attribute_query",
                "cl_khr_create_command_queue",
                "cl_khr_device_uuid",
                "cl_khr_pci_bus_info"};
  if (!d.fp64) d.ext_list.erase(d.ext_list.begin());
  d.c_features = {};
  d.ptx_arch = "sm_80";
  d.ptx_isa = 80;
}

void setup_intel(_cl_device_id& d) {
  const GpuProfile& p = *d.prof;
  d.name = p.name;
  d.vendor_str = "Intel(R) Corporation";
  d.driver_version = emu_config().intel_driver_version;
  d.version = "OpenCL 3.0 NEO ";
  d.numeric_version = V(3, 0, 0);
  d.c_version = "OpenCL C 1.2 ";
  d.c_all_versions = {V(1, 0, 0), V(1, 1, 0), V(1, 2, 0), V(3, 0, 0)};
  d.compute_units = (cl_uint)(p.compute_units * intel_eus_per_xecore(p));
  d.max_wg = 1024;
  d.max_items[0] = d.max_items[1] = d.max_items[2] = 1024;
  d.local_mem = 65536;
  d.global_mem = p.vram_bytes;
  d.max_alloc = std::min<cl_ulong>(p.vram_bytes, 4294959104ull);
  d.const_mem = d.max_alloc;
  d.max_param_size = 2048;
  d.max_const_args = 8;
  d.mem_base_align_bits = 1024;
  d.cacheline = 64;
  d.global_cache = p.l2_cache_bytes ? p.l2_cache_bytes : (4ull << 20);
  d.profiling_res_ns = 52;
  cl_uint pv[7] = {16, 8, 4, 1, 1, 1, 8};
  memcpy(d.pref_vec, pv, sizeof pv);
  d.fp64 = p.fp64_ratio > 0;
  d.fp16 = true;
  d.wavefront = 32;
  d.svm_caps = CL_DEVICE_SVM_COARSE_GRAIN_BUFFER | CL_DEVICE_SVM_FINE_GRAIN_BUFFER;
  d.atomic_caps = CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL | CL_DEVICE_ATOMIC_ORDER_SEQ_CST |
                  CL_DEVICE_ATOMIC_SCOPE_WORK_ITEM | CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP | CL_DEVICE_ATOMIC_SCOPE_DEVICE |
                  CL_DEVICE_ATOMIC_SCOPE_ALL_DEVICES;
  d.fence_caps = d.atomic_caps;
  d.non_uniform_wg = true;
  d.wg_collective = true;
  d.generic_as = true;
  d.printf_buffer = 4u << 20;
  d.latest_conformance = "v2023-05-16-00";
  d.ext_list = {"cl_khr_byte_addressable_store",
                "cl_khr_device_uuid",
                "cl_khr_fp16",
                "cl_khr_global_int32_base_atomics",
                "cl_khr_global_int32_extended_atomics",
                "cl_khr_icd",
                "cl_khr_local_int32_base_atomics",
                "cl_khr_local_int32_extended_atomics",
                "cl_intel_subgroups",
                "cl_intel_subgroups_short",
                "cl_intel_subgroups_char",
                "cl_intel_subgroups_long",
                "cl_khr_create_command_queue",
                "cl_khr_subgroups",
                "cl_khr_subgroup_shuffle",
                "cl_khr_subgroup_shuffle_relative",
                "cl_khr_subgroup_ballot",
                "cl_khr_subgroup_non_uniform_vote",
                "cl_khr_subgroup_extended_types",
                "cl_intel_device_attribute_query",
                "cl_khr_suggested_local_work_size",
                "cl_khr_int64_base_atomics",
                "cl_khr_int64_extended_atomics",
                "cl_khr_pci_bus_info"};
  if (d.fp64) d.ext_list.insert(d.ext_list.begin() + 3, "cl_khr_fp64");
  d.c_features = {"__opencl_c_int64",
                  "__opencl_c_atomic_order_acq_rel",
                  "__opencl_c_atomic_order_seq_cst",
                  "__opencl_c_atomic_scope_device",
                  "__opencl_c_atomic_scope_all_devices",
                  "__opencl_c_generic_address_space",
                  "__opencl_c_program_scope_global_variables",
                  "__opencl_c_work_group_collective_functions",
                  "__opencl_c_subgroups"};
  if (d.fp64) d.c_features.push_back("__opencl_c_fp64");
  d.ptx_arch = "sm_80";
  d.ptx_isa = 80;
}

struct Registry {
  std::vector<cl_platform_id> plats;
  std::vector<cl_device_id> devs;
};

Registry* build_registry() {
  auto* r = new Registry();
  const auto& devs = emu_devices();
  if (devs.empty()) return r;

  // Ordre des plateformes : ordre de première apparition du fabricant.
  std::vector<Vendor> order;
  for (auto& e : devs)
    if (std::find(order.begin(), order.end(), e.vendor()) == order.end()) order.push_back(e.vendor());

  for (Vendor v : order) {
    auto* p = new _cl_platform_id();
    p->vendor = v;
    p->profile = "FULL_PROFILE";
    switch (v) {
      case Vendor::NVIDIA: {
        int cv = emu_config().cuda_driver_version;
        p->name = "NVIDIA CUDA";
        p->vendor_str = "NVIDIA Corporation";
        p->version = format(kNvPlatformVersionFmt, cv / 1000, (cv % 1000) / 10, 94);
        p->numeric_version = V(3, 0, 0);
        p->icd_suffix = "NV";
        break;
      }
      case Vendor::AMD:
        p->name = "AMD Accelerated Parallel Processing";
        p->vendor_str = "Advanced Micro Devices, Inc.";
        p->version = std::string("OpenCL 2.1 AMD-APP (") + kAmdAppVersion + ")";
        p->numeric_version = V(2, 1, 0);
        p->icd_suffix = "AMD";
        p->extensions = "cl_khr_icd cl_amd_event_callback";
        break;
      case Vendor::INTEL:
        p->name = "Intel(R) OpenCL Graphics";
        p->vendor_str = "Intel(R) Corporation";
        p->version = "OpenCL 3.0 ";
        p->numeric_version = V(3, 0, 0);
        p->icd_suffix = "INTEL";
        break;
    }
    for (auto& e : devs) {
      if (e.vendor() != v) continue;
      auto* d = new _cl_device_id();
      d->platform = p;
      d->emu = &e;
      d->prof = e.profile;
      d->vendor = v;
      switch (v) {
        case Vendor::NVIDIA: setup_nvidia(*d); break;
        case Vendor::AMD: setup_amd(*d); break;
        case Vendor::INTEL: setup_intel(*d); break;
      }
      d->extensions = join(d->ext_list, " ");
      d->single_fp = CL_FP_DENORM | CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST | CL_FP_ROUND_TO_ZERO |
                     CL_FP_ROUND_TO_INF | CL_FP_FMA | CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT;
      d->double_fp = d->fp64 ? (CL_FP_DENORM | CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST | CL_FP_ROUND_TO_ZERO |
                                CL_FP_ROUND_TO_INF | CL_FP_FMA)
                             : 0;
      d->half_fp = d->fp16 ? (CL_FP_DENORM | CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST | CL_FP_ROUND_TO_ZERO |
                              CL_FP_ROUND_TO_INF | CL_FP_FMA)
                           : 0;
      p->devices.push_back(d);
      r->devs.push_back(d);
    }
    // Extensions de plateforme : intersection des extensions des appareils
    if (p->extensions.empty()) {
      std::vector<std::string> common = p->devices[0]->ext_list;
      for (auto* d : p->devices) {
        std::vector<std::string> keep;
        for (auto& x : common)
          if (std::find(d->ext_list.begin(), d->ext_list.end(), x) != d->ext_list.end()) keep.push_back(x);
        common = keep;
      }
      p->extensions = join(common, " ");
    }
    r->plats.push_back(p);
  }
  return r;
}

Registry& registry() {
  static Registry* r = build_registry();
  return *r;
}

std::vector<cl_name_version> name_versions(const std::vector<std::string>& names, cl_version ver) {
  std::vector<cl_name_version> v;
  for (auto& n : names) {
    cl_name_version nv{};
    nv.version = ver;
    copy_cstr(nv.name, sizeof nv.name, n);
    v.push_back(nv);
  }
  return v;
}

std::vector<std::string> split_ws(const std::string& s) {
  std::vector<std::string> r;
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && s[i] == ' ') i++;
    size_t j = i;
    while (j < s.size() && s[j] != ' ') j++;
    if (j > i) r.push_back(s.substr(i, j - i));
    i = j;
  }
  return r;
}

}  // namespace

const std::vector<cl_platform_id>& platforms() { return registry().plats; }

bool valid_platform(cl_platform_id p) {
  for (auto x : registry().plats)
    if (x == p) return true;
  return false;
}

bool valid_device(cl_device_id d) {
  for (auto x : registry().devs)
    if (x == d) return true;
  return false;
}

}  // namespace gpuemu::ocl

// ===========================================================================
// API : plateformes
// ===========================================================================
static cl_int get_platform_ids(cl_uint num_entries, cl_platform_id* platforms_out, cl_uint* num_platforms) {
  if ((num_entries == 0 && platforms_out) || (!platforms_out && !num_platforms)) return CL_INVALID_VALUE;
  const auto& ps = platforms();
  if (num_platforms) *num_platforms = (cl_uint)ps.size();
  if (platforms_out)
    for (cl_uint i = 0; i < num_entries && i < ps.size(); i++) platforms_out[i] = ps[i];
  if (ps.empty()) {
    static std::once_flag once;
    std::call_once(once, [] {
      GE_INFO(OCL_COMP, "aucun GPU émulé (GPUEMU_GPUS vide) : aucune plateforme OpenCL");
    });
    return CL_PLATFORM_NOT_FOUND_KHR;
  }
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetPlatformIDs(cl_uint num_entries, cl_platform_id* platforms_out, cl_uint* num_platforms) {
  return get_platform_ids(num_entries, platforms_out, num_platforms);
}

GPUEMU_EXPORT cl_int clIcdGetPlatformIDsKHR(cl_uint num_entries, cl_platform_id* platforms_out,
                                            cl_uint* num_platforms) {
  return get_platform_ids(num_entries, platforms_out, num_platforms);
}

static cl_platform_id default_platform(cl_platform_id p) {
  if (p) return p;
  const auto& ps = platforms();
  return ps.empty() ? nullptr : ps[0];
}

GPUEMU_EXPORT cl_int clGetPlatformInfo(cl_platform_id platform, cl_platform_info param_name, size_t sz,
                                       void* val, size_t* ret) {
  platform = default_platform(platform);
  if (!valid_platform(platform)) return CL_INVALID_PLATFORM;
  auto* p = platform;
  switch (param_name) {
    case CL_PLATFORM_PROFILE: return ret_str(sz, val, ret, p->profile);
    case CL_PLATFORM_VERSION: return ret_str(sz, val, ret, p->version);
    case CL_PLATFORM_NAME: return ret_str(sz, val, ret, p->name);
    case CL_PLATFORM_VENDOR: return ret_str(sz, val, ret, p->vendor_str);
    case CL_PLATFORM_EXTENSIONS: return ret_str(sz, val, ret, p->extensions);
    case CL_PLATFORM_ICD_SUFFIX_KHR: return ret_str(sz, val, ret, p->icd_suffix);
    case CL_PLATFORM_HOST_TIMER_RESOLUTION: return ret_val(sz, val, ret, (cl_ulong)1);
    case CL_PLATFORM_NUMERIC_VERSION: return ret_val(sz, val, ret, p->numeric_version);
    case CL_PLATFORM_EXTENSIONS_WITH_VERSION:
      return ret_vec(sz, val, ret, name_versions(split_ws(p->extensions), CL_MAKE_VERSION(1, 0, 0)));
    default: return CL_INVALID_VALUE;
  }
}

// ===========================================================================
// API : appareils
// ===========================================================================
GPUEMU_EXPORT cl_int clGetDeviceIDs(cl_platform_id platform, cl_device_type type, cl_uint num_entries,
                                    cl_device_id* devices, cl_uint* num_devices) {
  platform = default_platform(platform);
  if (!valid_platform(platform)) return CL_INVALID_PLATFORM;
  const cl_device_type known = CL_DEVICE_TYPE_DEFAULT | CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU |
                               CL_DEVICE_TYPE_ACCELERATOR | CL_DEVICE_TYPE_CUSTOM;
  if (type != CL_DEVICE_TYPE_ALL && (type & ~known)) return CL_INVALID_DEVICE_TYPE;
  if ((num_entries == 0 && devices) || (!devices && !num_devices)) return CL_INVALID_VALUE;
  std::vector<cl_device_id> sel;
  if (type == CL_DEVICE_TYPE_ALL || (type & CL_DEVICE_TYPE_GPU))
    sel = platform->devices;
  else if (type & CL_DEVICE_TYPE_DEFAULT)
    sel = {platform->devices[0]};
  if (sel.empty()) {
    if (num_devices) *num_devices = 0;
    return CL_DEVICE_NOT_FOUND;
  }
  if (num_devices) *num_devices = (cl_uint)sel.size();
  if (devices)
    for (cl_uint i = 0; i < num_entries && i < sel.size(); i++) devices[i] = sel[i];
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetDeviceInfo(cl_device_id device, cl_device_info param, size_t sz, void* val, size_t* ret) {
  if (!valid_device(device)) return CL_INVALID_DEVICE;
  const _cl_device_id& d = *device;
  const GpuProfile& p = *d.prof;
  const EmuDevice& e = *d.emu;
  auto U = [&](cl_uint v) { return ret_val(sz, val, ret, v); };
  auto UL = [&](cl_ulong v) { return ret_val(sz, val, ret, v); };
  auto SZ = [&](size_t v) { return ret_val(sz, val, ret, v); };
  auto B = [&](bool v) { return ret_val(sz, val, ret, (cl_bool)(v ? CL_TRUE : CL_FALSE)); };
  auto S = [&](const std::string& s) { return ret_str(sz, val, ret, s); };
  auto BF = [&](cl_bitfield v) { return ret_val(sz, val, ret, v); };
  const bool nv = d.vendor == Vendor::NVIDIA, amd = d.vendor == Vendor::AMD, intel = d.vendor == Vendor::INTEL;
  auto has_ext = [&](const char* x) {
    return std::find(d.ext_list.begin(), d.ext_list.end(), x) != d.ext_list.end();
  };

  switch (param) {
    case CL_DEVICE_TYPE: return BF(CL_DEVICE_TYPE_GPU);
    case CL_DEVICE_VENDOR_ID: return U(p.pci_vendor ? p.pci_vendor : vendor_pci_id(p.vendor));
    case CL_DEVICE_MAX_COMPUTE_UNITS: return U(d.compute_units);
    case CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: return U(3);
    case CL_DEVICE_MAX_WORK_GROUP_SIZE: return SZ(d.max_wg);
    case CL_DEVICE_MAX_WORK_ITEM_SIZES: return ret_info(sz, val, ret, d.max_items, sizeof d.max_items);
    case CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR:
    case CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR: return U(d.pref_vec[0]);
    case CL_DEVICE_PREFERRED_VECTOR_WIDTH_SHORT:
    case CL_DEVICE_NATIVE_VECTOR_WIDTH_SHORT: return U(d.pref_vec[1]);
    case CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT:
    case CL_DEVICE_NATIVE_VECTOR_WIDTH_INT: return U(d.pref_vec[2]);
    case CL_DEVICE_PREFERRED_VECTOR_WIDTH_LONG:
    case CL_DEVICE_NATIVE_VECTOR_WIDTH_LONG: return U(d.pref_vec[3]);
    case CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT:
    case CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT: return U(d.pref_vec[4]);
    case CL_DEVICE_PREFERRED_VECTOR_WIDTH_DOUBLE:
    case CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE: return U(d.fp64 ? d.pref_vec[5] : 0);
    case CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF:
    case CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF: return U(d.fp16 ? d.pref_vec[6] : 0);
    case CL_DEVICE_MAX_CLOCK_FREQUENCY: return U((cl_uint)p.boost_clock_mhz);
    case CL_DEVICE_ADDRESS_BITS: return U(64);
    case CL_DEVICE_MAX_READ_IMAGE_ARGS:
    case CL_DEVICE_MAX_WRITE_IMAGE_ARGS:
    case CL_DEVICE_MAX_READ_WRITE_IMAGE_ARGS:
    case CL_DEVICE_MAX_SAMPLERS: return U(0);
    case CL_DEVICE_MAX_MEM_ALLOC_SIZE: return UL(d.max_alloc);
    case CL_DEVICE_IMAGE2D_MAX_WIDTH:
    case CL_DEVICE_IMAGE2D_MAX_HEIGHT:
    case CL_DEVICE_IMAGE3D_MAX_WIDTH:
    case CL_DEVICE_IMAGE3D_MAX_HEIGHT:
    case CL_DEVICE_IMAGE3D_MAX_DEPTH:
    case CL_DEVICE_IMAGE_MAX_BUFFER_SIZE:
    case CL_DEVICE_IMAGE_MAX_ARRAY_SIZE: return SZ(0);
    case CL_DEVICE_IMAGE_SUPPORT: return B(false);
    case CL_DEVICE_IMAGE_PITCH_ALIGNMENT:
    case CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT: return U(0);
    case CL_DEVICE_MAX_PARAMETER_SIZE: return SZ(d.max_param_size);
    case CL_DEVICE_MEM_BASE_ADDR_ALIGN: return U(d.mem_base_align_bits);
    case CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE: return U(128);
    case CL_DEVICE_SINGLE_FP_CONFIG: return BF(d.single_fp);
    case CL_DEVICE_DOUBLE_FP_CONFIG: return BF(d.double_fp);
    case CL_DEVICE_HALF_FP_CONFIG: return BF(d.half_fp);
    case CL_DEVICE_GLOBAL_MEM_CACHE_TYPE: return U(CL_READ_WRITE_CACHE);
    case CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE: return U(d.cacheline);
    case CL_DEVICE_GLOBAL_MEM_CACHE_SIZE: return UL(d.global_cache);
    case CL_DEVICE_GLOBAL_MEM_SIZE: return UL(d.global_mem);
    case CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE: return UL(d.const_mem);
    case CL_DEVICE_MAX_CONSTANT_ARGS: return U(d.max_const_args);
    case CL_DEVICE_LOCAL_MEM_TYPE: return U(CL_LOCAL);
    case CL_DEVICE_LOCAL_MEM_SIZE: return UL(d.local_mem);
    case CL_DEVICE_ERROR_CORRECTION_SUPPORT: return B(p.ecc);
    case CL_DEVICE_HOST_UNIFIED_MEMORY: return B(p.integrated);
    case CL_DEVICE_PROFILING_TIMER_RESOLUTION: return SZ(d.profiling_res_ns);
    case CL_DEVICE_ENDIAN_LITTLE: return B(true);
    case CL_DEVICE_AVAILABLE: return B(true);
    case CL_DEVICE_COMPILER_AVAILABLE: return B(true);
    case CL_DEVICE_LINKER_AVAILABLE: return B(true);
    case CL_DEVICE_EXECUTION_CAPABILITIES: return BF(CL_EXEC_KERNEL);
    case CL_DEVICE_QUEUE_ON_HOST_PROPERTIES:
      return BF(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE);
    case CL_DEVICE_NAME: return S(d.name);
    case CL_DEVICE_VENDOR: return S(d.vendor_str);
    case CL_DRIVER_VERSION: return S(d.driver_version);
    case CL_DEVICE_PROFILE: return S("FULL_PROFILE");
    case CL_DEVICE_VERSION: return S(d.version);
    case CL_DEVICE_EXTENSIONS: return S(d.extensions);
    case CL_DEVICE_PLATFORM: return ret_val(sz, val, ret, d.platform);
    case CL_DEVICE_OPENCL_C_VERSION: return S(d.c_version);
    case CL_DEVICE_BUILT_IN_KERNELS: return S("");
    case CL_DEVICE_PARENT_DEVICE: return ret_val(sz, val, ret, (cl_device_id) nullptr);
    case CL_DEVICE_PARTITION_MAX_SUB_DEVICES: return U(0);
    case CL_DEVICE_PARTITION_PROPERTIES:
    case CL_DEVICE_PARTITION_TYPE: return ret_val(sz, val, ret, (cl_device_partition_property)0);
    case CL_DEVICE_PARTITION_AFFINITY_DOMAIN: return BF(0);
    case CL_DEVICE_REFERENCE_COUNT: return U(1);
    case CL_DEVICE_PREFERRED_INTEROP_USER_SYNC: return B(true);
    case CL_DEVICE_PRINTF_BUFFER_SIZE: return SZ(d.printf_buffer);
    case CL_DEVICE_MAX_GLOBAL_VARIABLE_SIZE: return SZ(d.generic_as ? 65536 : 0);
    case CL_DEVICE_GLOBAL_VARIABLE_PREFERRED_TOTAL_SIZE: return SZ(d.generic_as ? 65536 : 0);
    case CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES: return BF(0);
    case CL_DEVICE_QUEUE_ON_DEVICE_PREFERRED_SIZE:
    case CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE:
    case CL_DEVICE_MAX_ON_DEVICE_QUEUES:
    case CL_DEVICE_MAX_ON_DEVICE_EVENTS:
    case CL_DEVICE_MAX_PIPE_ARGS:
    case CL_DEVICE_PIPE_MAX_ACTIVE_RESERVATIONS:
    case CL_DEVICE_PIPE_MAX_PACKET_SIZE: return U(0);
    case CL_DEVICE_SVM_CAPABILITIES: return BF(d.svm_caps);
    case CL_DEVICE_PREFERRED_PLATFORM_ATOMIC_ALIGNMENT:
    case CL_DEVICE_PREFERRED_GLOBAL_ATOMIC_ALIGNMENT:
    case CL_DEVICE_PREFERRED_LOCAL_ATOMIC_ALIGNMENT: return U(0);
    case CL_DEVICE_IL_VERSION: return S("");
    case CL_DEVICE_ILS_WITH_VERSION:
    case CL_DEVICE_BUILT_IN_KERNELS_WITH_VERSION: return ret_info(sz, val, ret, nullptr, 0);
    case CL_DEVICE_MAX_NUM_SUB_GROUPS: return U((cl_uint)(d.max_wg / d.sub_group_size));
    case CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS: return B(true);
    case CL_DEVICE_NUMERIC_VERSION: return U(d.numeric_version);
    case CL_DEVICE_EXTENSIONS_WITH_VERSION: return ret_vec(sz, val, ret, name_versions(d.ext_list, CL_MAKE_VERSION(1, 0, 0)));
    case CL_DEVICE_ATOMIC_MEMORY_CAPABILITIES: return BF(d.atomic_caps);
    case CL_DEVICE_ATOMIC_FENCE_CAPABILITIES: return BF(d.fence_caps);
    case CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT: return B(d.non_uniform_wg);
    case CL_DEVICE_OPENCL_C_ALL_VERSIONS: {
      std::vector<cl_name_version> v;
      for (cl_version x : d.c_all_versions) {
        cl_name_version nv{};
        nv.version = x;
        copy_cstr(nv.name, sizeof nv.name, "OpenCL C");
        v.push_back(nv);
      }
      return ret_vec(sz, val, ret, v);
    }
    case CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: return SZ(intel ? 64 : d.wavefront);
    case CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT: return B(d.wg_collective);
    case CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT: return B(d.generic_as);
    case CL_DEVICE_OPENCL_C_FEATURES: return ret_vec(sz, val, ret, name_versions(d.c_features, CL_MAKE_VERSION(3, 0, 0)));
    case CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES: return BF(0);
    case CL_DEVICE_PIPE_SUPPORT: return B(false);
    case CL_DEVICE_LATEST_CONFORMANCE_VERSION_PASSED: return S(d.latest_conformance);

    // --- cl_khr_device_uuid --------------------------------------------
    case CL_DEVICE_UUID_KHR: return ret_info(sz, val, ret, e.uuid, 16);
    case CL_DRIVER_UUID_KHR: {
      uint8_t u[16] = {};
      std::string key = std::string("gpuemu-opencl-") + d.driver_version;
      uint64_t h = 1469598103934665603ull;
      for (unsigned char c : key) h = (h ^ c) * 1099511628211ull;
      memcpy(u, &h, 8);
      h = (h ^ 0x5bd1e995ull) * 1099511628211ull;
      memcpy(u + 8, &h, 8);
      return ret_info(sz, val, ret, u, 16);
    }
    case CL_DEVICE_LUID_VALID_KHR: return B(false);
    case CL_DEVICE_LUID_KHR: {
      uint8_t l[8] = {};
      return ret_info(sz, val, ret, l, 8);
    }
    case CL_DEVICE_NODE_MASK_KHR: return U(0);

    // --- cl_khr_pci_bus_info -------------------------------------------
    case CL_DEVICE_PCI_BUS_INFO_KHR: {
      cl_device_pci_bus_info_khr b{(cl_uint)e.pci_domain, (cl_uint)e.pci_bus, (cl_uint)e.pci_dev,
                                   (cl_uint)e.pci_func};
      return ret_val(sz, val, ret, b);
    }

    // --- Sous-groupes Intel ----------------------------------------------
    case CL_DEVICE_SUB_GROUP_SIZES_INTEL: {
      if (!intel) return CL_INVALID_VALUE;
      size_t s[1] = {d.sub_group_size};
      return ret_info(sz, val, ret, s, sizeof s);
    }
    default: break;
  }

  // --- cl_nv_device_attribute_query --------------------------------------
  if (nv) {
    switch (param) {
      case CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV: return U((cl_uint)p.cc_major);
      case CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV: return U((cl_uint)p.cc_minor);
      case CL_DEVICE_REGISTERS_PER_BLOCK_NV: return U((cl_uint)p.regs_per_block);
      case CL_DEVICE_WARP_SIZE_NV: return U(32);
      case CL_DEVICE_GPU_OVERLAP_NV: return B(true);
      case CL_DEVICE_KERNEL_EXEC_TIMEOUT_NV: return B(false);
      case CL_DEVICE_INTEGRATED_MEMORY_NV: return B(p.integrated);
      case CL_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT_NV: return U((cl_uint)p.async_engines);
      case CL_DEVICE_PCI_BUS_ID_NV: return U((cl_uint)e.pci_bus);
      case CL_DEVICE_PCI_SLOT_ID_NV: return U((cl_uint)((e.pci_dev << 3) | e.pci_func));
      case CL_DEVICE_PCI_DOMAIN_ID_NV: return U((cl_uint)e.pci_domain);
      default: break;
    }
  }

  // --- cl_amd_device_attribute_query -------------------------------------
  if (amd) {
    bool gcn = is_gcn_family(p.gfx_target);
    int gfx_major = 0, gfx_minor = 0;
    if (p.gfx_target.size() > 3) {
      std::string num = p.gfx_target.substr(3);
      // gfx1100 -> 11.0, gfx942 -> 9.4, gfx90a -> 9.0
      if (num.size() >= 4) {
        gfx_major = atoi(num.substr(0, 2).c_str());
        gfx_minor = num[2] - '0';
      } else if (!num.empty()) {
        gfx_major = num[0] - '0';
        gfx_minor = num.size() > 1 ? (isdigit((unsigned char)num[1]) ? num[1] - '0' : 0) : 0;
      }
    }
    switch (param) {
      case CL_DEVICE_BOARD_NAME_AMD: return S(d.board_name);
      case CL_DEVICE_TOPOLOGY_AMD: {
        cl_device_topology_amd t{};
        t.pcie.type = CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD;
        t.pcie.bus = (cl_char)e.pci_bus;
        t.pcie.device = (cl_char)e.pci_dev;
        t.pcie.function = (cl_char)e.pci_func;
        return ret_val(sz, val, ret, t);
      }
      case CL_DEVICE_PCIE_ID_AMD: return U(p.pci_device);
      case CL_DEVICE_PROFILING_TIMER_OFFSET_AMD: return UL(0);
      case CL_DEVICE_GLOBAL_FREE_MEMORY_AMD: {
        int64_t used = e.index < shm::kMaxDevices ? g_dev_alloc[e.index].load() : 0;
        uint64_t freeb = p.vram_bytes > (uint64_t)std::max<int64_t>(used, 0) ? p.vram_bytes - used : 0;
        size_t v[2] = {(size_t)(freeb >> 10), (size_t)(freeb >> 10)};
        return ret_info(sz, val, ret, v, sizeof v);
      }
      case CL_DEVICE_SIMD_PER_COMPUTE_UNIT_AMD: return U(gcn ? 4 : 4);
      case CL_DEVICE_SIMD_WIDTH_AMD: return U(gcn ? 16 : 32);
      case CL_DEVICE_SIMD_INSTRUCTION_WIDTH_AMD: return U(1);
      case CL_DEVICE_WAVEFRONT_WIDTH_AMD: return U(d.wavefront);
      case CL_DEVICE_GLOBAL_MEM_CHANNELS_AMD: return U((cl_uint)std::max(1, p.memory_bus_width / 32));
      case CL_DEVICE_GLOBAL_MEM_CHANNEL_BANKS_AMD: return U(4);
      case CL_DEVICE_GLOBAL_MEM_CHANNEL_BANK_WIDTH_AMD: return U(256);
      case CL_DEVICE_LOCAL_MEM_SIZE_PER_COMPUTE_UNIT_AMD: return U((cl_uint)(gcn ? 65536 : 131072));
      case CL_DEVICE_LOCAL_MEM_BANKS_AMD: return U(32);
      case CL_DEVICE_THREAD_TRACE_SUPPORTED_AMD: return B(false);
      case CL_DEVICE_GFXIP_MAJOR_AMD: return U((cl_uint)gfx_major);
      case CL_DEVICE_GFXIP_MINOR_AMD: return U((cl_uint)gfx_minor);
      case CL_DEVICE_AVAILABLE_ASYNC_QUEUES_AMD: return U(8);
      case CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_AMD: return SZ(256);
      case CL_DEVICE_MAX_WORK_GROUP_SIZE_AMD: return SZ(1024);
      case CL_DEVICE_PREFERRED_CONSTANT_BUFFER_SIZE_AMD: return SZ(16384);
      default: break;
    }
  }

  // --- cl_intel_device_attribute_query -----------------------------------
  if (intel && has_ext("cl_intel_device_attribute_query")) {
    int eus = intel_eus_per_xecore(p);
    int slices = std::max(1, p.compute_units / 4);
    switch (param) {
      case CL_DEVICE_IP_VERSION_INTEL: {
        unsigned a = 0, b = 0, c = 0;
        sscanf(p.intel_ip_version.c_str(), "%u.%u.%u", &a, &b, &c);
        return U((a << 22) | (b << 14) | c);
      }
      case CL_DEVICE_ID_INTEL: return U(p.pci_device);
      case CL_DEVICE_NUM_SLICES_INTEL: return U((cl_uint)slices);
      case CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL: return U((cl_uint)(p.compute_units / slices));
      case CL_DEVICE_NUM_EUS_PER_SUB_SLICE_INTEL: return U((cl_uint)eus);
      case CL_DEVICE_NUM_THREADS_PER_EU_INTEL: return U(8);
      case CL_DEVICE_FEATURE_CAPABILITIES_INTEL:
        return BF(CL_DEVICE_FEATURE_FLAG_DP4A_INTEL | (p.intel_gen != "Xe-LP" ? CL_DEVICE_FEATURE_FLAG_DPAS_INTEL : 0));
      default: break;
    }
  }
  return CL_INVALID_VALUE;
}

GPUEMU_EXPORT cl_int clCreateSubDevices(cl_device_id in_device, const cl_device_partition_property* properties,
                                        cl_uint num_devices, cl_device_id* out_devices, cl_uint* num_devices_ret) {
  if (!valid_device(in_device)) return CL_INVALID_DEVICE;
  if (!properties) return CL_INVALID_VALUE;
  // Le partitionnement n'est pas pris en charge (CL_DEVICE_PARTITION_MAX_SUB_DEVICES = 0).
  return CL_INVALID_VALUE;
}

GPUEMU_EXPORT cl_int clRetainDevice(cl_device_id device) {
  return valid_device(device) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

GPUEMU_EXPORT cl_int clReleaseDevice(cl_device_id device) {
  return valid_device(device) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

GPUEMU_EXPORT cl_int clGetDeviceAndHostTimer(cl_device_id device, cl_ulong* device_timestamp,
                                             cl_ulong* host_timestamp) {
  if (!valid_device(device)) return CL_INVALID_DEVICE;
  if (!device_timestamp || !host_timestamp) return CL_INVALID_VALUE;
  cl_ulong t = now_ns();
  *device_timestamp = t;
  *host_timestamp = t;
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetHostTimer(cl_device_id device, cl_ulong* host_timestamp) {
  if (!valid_device(device)) return CL_INVALID_DEVICE;
  if (!host_timestamp) return CL_INVALID_VALUE;
  *host_timestamp = now_ns();
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clUnloadCompiler(void) { return CL_SUCCESS; }

GPUEMU_EXPORT cl_int clUnloadPlatformCompiler(cl_platform_id platform) {
  return valid_platform(platform) ? CL_SUCCESS : CL_INVALID_PLATFORM;
}
