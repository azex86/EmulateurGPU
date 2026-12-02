// gpuemu — OpenCL : noyaux, arguments et lancement (clEnqueueNDRangeKernel)
//
// Lancement : grille = global / local par dimension. Le décalage global, la
// taille globale, le nombre de groupes et la taille de groupe « mise en file »
// sont transmis au noyau via la variable de module __gpuemu_ndr (lue par
// get_global_id() & co dans gpuemu_opencl.h). Les tailles de groupes non
// uniformes (OpenCL 2.0+) sont réalisées par plusieurs lancements (au plus 8 :
// zone uniforme + restes de chaque dimension).
#include <algorithm>
#include <mutex>

#include "gpuemu/shared_state.h"
#include "ocl_internal.h"

using namespace gpuemu;
using namespace gpuemu::ocl;

namespace gpuemu::ocl {
namespace {

// Doit correspondre à __gpuemu_ndr_t dans share/opencl/gpuemu_opencl.h
struct NdrParams {
  uint64_t goff[3];
  uint64_t gsize[3];
  uint32_t grpoff[3];
  uint32_t ngroups[3];
  uint32_t lenq[3];
  uint32_t dim;
};
static_assert(sizeof(NdrParams) == 88, "disposition de __gpuemu_ndr_t");

constexpr size_t kWgScratchBytes = 512;  // zone réservée aux fonctions collectives (work_group_*)
constexpr size_t kLocalArgAlign = 128;

bool valid_kernel(cl_kernel k) { return valid_obj(k, MAGIC_KERNEL); }

void destroy_kernel(cl_kernel k) {
  cl_program p = k->program;
  k->magic = MAGIC_DEAD;
  delete k;
  p->kernels_attached--;
  release_program_int(p);
}

// Construction réussie (exécutable) pour l'appareil
const DeviceBuild* exe_build(cl_program p, cl_device_id d) {
  auto it = p->builds.find(d);
  if (it == p->builds.end() || it->second.status != CL_BUILD_SUCCESS ||
      it->second.bin_type != CL_PROGRAM_BINARY_TYPE_EXECUTABLE || !it->second.module)
    return nullptr;
  return &it->second;
}

cl_kernel create_kernel(cl_program program, const std::string& name, cl_int* err) {
  auto* k = new _cl_kernel();
  k->program = program;
  k->name = name;
  {
    std::lock_guard<std::mutex> lk(program->mtx);
    for (auto d : program->devices) {
      const DeviceBuild* b = exe_build(program, d);
      if (!b) continue;
      const ptx::Kernel* kk = ptx::module_get_kernel(*b->module, name);
      if (!kk) continue;
      k->kern[d] = kk;
      if (!k->desc) {
        k->desc = &ptx::kernel_desc(*kk);
        auto it = b->kinfo.find(name);
        if (it != b->kinfo.end()) k->info = it->second;
      }
    }
  }
  if (!k->desc) {
    delete k;
    *err = CL_INVALID_KERNEL_NAME;
    return nullptr;
  }
  k->info.name = name;
  if (k->info.args.size() != k->desc->params.size()) {
    // Incohérence annotations / signature : la signature PTX fait foi
    k->info.args.resize(k->desc->params.size());
    k->info.has_arg_info = false;
  }
  k->args.resize(k->desc->params.size());
  retain_int(program);
  program->kernels_attached++;
  *err = CL_SUCCESS;
  return k;
}

bool arg_is_local(const _cl_kernel* k, size_t i) {
  const auto& pd = k->desc->params[i];
  if (pd.ptr_space == ptx::StateSpace::Shared) return true;
  return k->info.has_arg_info && k->info.args[i].addr == CL_KERNEL_ARG_ADDRESS_LOCAL;
}

bool arg_is_mem(const _cl_kernel* k, size_t i) {
  if (arg_is_local(k, i)) return false;
  const auto& pd = k->desc->params[i];
  if (pd.ptr_space == ptx::StateSpace::Global || pd.ptr_space == ptx::StateSpace::Const) return true;
  if (k->info.has_arg_info)
    return k->info.args[i].addr == CL_KERNEL_ARG_ADDRESS_GLOBAL || k->info.args[i].addr == CL_KERNEL_ARG_ADDRESS_CONSTANT;
  return pd.is_pointer;
}

size_t kernel_max_wg(const _cl_kernel* k, cl_device_id d) {
  size_t m = d->max_wg;
  if (k->desc->max_threads) m = std::min<size_t>(m, k->desc->max_threads);
  if (k->info.reqd_wg[0]) m = std::min(m, k->info.reqd_wg[0] * k->info.reqd_wg[1] * k->info.reqd_wg[2]);
  return m;
}

size_t largest_divisor(size_t g, size_t cap) {
  if (cap == 0) return 1;
  for (size_t l = std::min(g, cap); l > 1; l--)
    if (g % l == 0) return l;
  return 1;
}

// Taille de groupe choisie quand local_work_size est NULL
void choose_local(const _cl_kernel* k, cl_device_id d, bool nonuniform, cl_uint dim, const size_t* g, size_t* l) {
  size_t budget = std::min<size_t>(kernel_max_wg(k, d), 256);
  for (cl_uint i = 0; i < 3; i++) l[i] = 1;
  for (cl_uint i = 0; i < dim; i++) {
    size_t cap = std::min(budget, d->max_items[i]);
    if (dim > 1 && i == 0) cap = std::min<size_t>(cap, 32);
    size_t best = largest_divisor(g[i], cap);
    size_t want = std::min(g[i], cap);
    if (nonuniform && best * 4 < want) best = want;
    l[i] = std::max<size_t>(best, 1);
    budget = std::max<size_t>(budget / l[i], 1);
  }
}

// Placement des arguments __local dans la mémoire partagée dynamique :
// [zone collective éventuelle][arg0][arg1]... (alignés sur 128 octets)
void local_mem_layout(const ptx::KernelDesc* desc, const DeviceBuild* b, const std::vector<ArgSlot>& args,
                      std::vector<uint64_t>& offs, size_t& dyn_bytes) {
  size_t base = desc->dynamic_shared_offset;
  size_t cur = base + (b && b->uses_wg_scratch ? kWgScratchBytes : 0);
  offs.assign(args.size(), 0);
  for (size_t i = 0; i < args.size(); i++) {
    if (args[i].kind != ArgKind::Local) continue;
    cur = (cur + kLocalArgAlign - 1) & ~(kLocalArgAlign - 1);
    offs[i] = cur;
    cur += args[i].local_size;
  }
  dyn_bytes = cur - base;
}

size_t kernel_local_mem(const _cl_kernel* k, const DeviceBuild* b) {
  std::vector<uint64_t> offs;
  size_t dyn = 0;
  local_mem_layout(k->desc, b, k->args, offs, dyn);
  return k->desc->static_shared_bytes + dyn;
}

cl_int map_launch_error(const ptx::LaunchResult& r) {
  switch (r.status) {
    case ptx::LaunchStatus::Ok: return CL_SUCCESS;
    case ptx::LaunchStatus::InvalidConfig: return CL_INVALID_WORK_GROUP_SIZE;
    case ptx::LaunchStatus::Unsupported: return CL_INVALID_OPERATION;
    default: return CL_OUT_OF_RESOURCES;
  }
}

const char* status_name(ptx::LaunchStatus s) {
  switch (s) {
    case ptx::LaunchStatus::Ok: return "ok";
    case ptx::LaunchStatus::InvalidConfig: return "configuration invalide";
    case ptx::LaunchStatus::OutOfResources: return "ressources insuffisantes";
    case ptx::LaunchStatus::Trap: return "trap";
    case ptx::LaunchStatus::IllegalAddress: return "accès mémoire illégal";
    case ptx::LaunchStatus::MisalignedAddress: return "accès mémoire mal aligné";
    case ptx::LaunchStatus::IllegalInstruction: return "instruction illégale";
    case ptx::LaunchStatus::Deadlock: return "interblocage (barrière)";
    case ptx::LaunchStatus::Unsupported: return "non pris en charge";
    case ptx::LaunchStatus::AssertFailed: return "assertion échouée";
  }
  return "?";
}

}  // namespace
}  // namespace gpuemu::ocl

// ===========================================================================
// API : création / destruction
// ===========================================================================
GPUEMU_EXPORT cl_kernel clCreateKernel(cl_program program, const char* kernel_name, cl_int* errcode_ret) {
  if (!valid_program(program)) return set_err<_cl_kernel>(errcode_ret, CL_INVALID_PROGRAM);
  if (!kernel_name) return set_err<_cl_kernel>(errcode_ret, CL_INVALID_VALUE);
  bool any = false;
  {
    std::lock_guard<std::mutex> lk(program->mtx);
    for (auto d : program->devices)
      if (exe_build(program, d)) any = true;
  }
  if (!any) return set_err<_cl_kernel>(errcode_ret, CL_INVALID_PROGRAM_EXECUTABLE);
  cl_int err;
  cl_kernel k = create_kernel(program, kernel_name, &err);
  return set_err(errcode_ret, err, k);
}

GPUEMU_EXPORT cl_int clCreateKernelsInProgram(cl_program program, cl_uint num_kernels, cl_kernel* kernels,
                                              cl_uint* num_kernels_ret) {
  if (!valid_program(program)) return CL_INVALID_PROGRAM;
  std::vector<std::string> names;
  {
    std::lock_guard<std::mutex> lk(program->mtx);
    for (auto d : program->devices)
      if (const DeviceBuild* b = exe_build(program, d)) {
        names = b->kernel_names;
        break;
      }
  }
  bool any = false;
  {
    std::lock_guard<std::mutex> lk(program->mtx);
    for (auto d : program->devices)
      if (exe_build(program, d)) any = true;
  }
  if (!any) return CL_INVALID_PROGRAM_EXECUTABLE;
  if (kernels && num_kernels < names.size()) return CL_INVALID_VALUE;
  if (num_kernels_ret) *num_kernels_ret = (cl_uint)names.size();
  if (kernels) {
    for (size_t i = 0; i < names.size(); i++) {
      cl_int err;
      kernels[i] = create_kernel(program, names[i], &err);
      if (err != CL_SUCCESS) {
        for (size_t j = 0; j < i; j++) clReleaseKernel(kernels[j]);
        return err;
      }
    }
  }
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_kernel clCloneKernel(cl_kernel source_kernel, cl_int* errcode_ret) {
  if (!valid_kernel(source_kernel)) return set_err<_cl_kernel>(errcode_ret, CL_INVALID_KERNEL);
  cl_int err;
  cl_kernel k = create_kernel(source_kernel->program, source_kernel->name, &err);
  if (!k) return set_err<_cl_kernel>(errcode_ret, err);
  std::lock_guard<std::mutex> lk(source_kernel->mtx);
  k->args = source_kernel->args;
  k->svm_ptrs = source_kernel->svm_ptrs;
  return set_err(errcode_ret, CL_SUCCESS, k);
}

GPUEMU_EXPORT cl_int clRetainKernel(cl_kernel k) {
  if (!valid_kernel(k) || k->ext_refs() == 0) return CL_INVALID_KERNEL;
  retain_ext(k);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clReleaseKernel(cl_kernel k) {
  if (!valid_kernel(k) || k->ext_refs() == 0) return CL_INVALID_KERNEL;
  if (release_ext(k)) destroy_kernel(k);
  return CL_SUCCESS;
}

// ===========================================================================
// API : arguments
// ===========================================================================
GPUEMU_EXPORT cl_int clSetKernelArg(cl_kernel k, cl_uint idx, size_t arg_size, const void* arg_value) {
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  if (idx >= k->args.size()) return CL_INVALID_ARG_INDEX;
  const auto& pd = k->desc->params[idx];
  ArgSlot s;
  if (arg_is_local(k, idx)) {
    if (arg_value) return CL_INVALID_ARG_VALUE;
    if (arg_size == 0) return CL_INVALID_ARG_SIZE;
    s.kind = ArgKind::Local;
    s.local_size = arg_size;
  } else if (arg_is_mem(k, idx)) {
    if (arg_size != sizeof(cl_mem)) return CL_INVALID_ARG_SIZE;
    cl_mem m = arg_value ? *(const cl_mem*)arg_value : nullptr;
    if (m) {
      if (!valid_mem(m) || m->ctx != k->program->ctx) return CL_INVALID_MEM_OBJECT;
      if (m->type != CL_MEM_OBJECT_BUFFER) return CL_INVALID_ARG_VALUE;
    }
    s.kind = ArgKind::Mem;
    s.mem = m;
  } else {
    if (!arg_value) return CL_INVALID_ARG_VALUE;
    if (arg_size != pd.size) return CL_INVALID_ARG_SIZE;
    s.kind = ArgKind::Value;
    s.bytes.assign((const uint8_t*)arg_value, (const uint8_t*)arg_value + arg_size);
    s.bytes.resize(pd.size, 0);
  }
  std::lock_guard<std::mutex> lk(k->mtx);
  k->args[idx] = std::move(s);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clSetKernelArgSVMPointer(cl_kernel k, cl_uint idx, const void* arg_value) {
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  if (idx >= k->args.size()) return CL_INVALID_ARG_INDEX;
  if (!arg_is_mem(k, idx)) return CL_INVALID_ARG_INDEX;
  ArgSlot s;
  s.kind = ArgKind::Svm;
  s.svm = arg_value;
  std::lock_guard<std::mutex> lk(k->mtx);
  k->args[idx] = s;
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clSetKernelExecInfo(cl_kernel k, cl_kernel_exec_info param_name, size_t sz, const void* val) {
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  if (!val) return CL_INVALID_VALUE;
  switch (param_name) {
    case CL_KERNEL_EXEC_INFO_SVM_PTRS: {
      if (sz % sizeof(void*)) return CL_INVALID_VALUE;
      std::lock_guard<std::mutex> lk(k->mtx);
      k->svm_ptrs.assign((const void* const*)val, (const void* const*)val + sz / sizeof(void*));
      return CL_SUCCESS;
    }
    case CL_KERNEL_EXEC_INFO_SVM_FINE_GRAIN_SYSTEM: {
      if (sz != sizeof(cl_bool)) return CL_INVALID_VALUE;
      bool en = *(const cl_bool*)val;
      if (en)
        for (auto d : k->program->devices)
          if (!(d->svm_caps & CL_DEVICE_SVM_FINE_GRAIN_SYSTEM)) return CL_INVALID_OPERATION;
      return CL_SUCCESS;
    }
    default: return CL_INVALID_VALUE;
  }
}

// ===========================================================================
// API : informations
// ===========================================================================
GPUEMU_EXPORT cl_int clGetKernelInfo(cl_kernel k, cl_kernel_info param_name, size_t sz, void* val, size_t* ret) {
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  switch (param_name) {
    case CL_KERNEL_FUNCTION_NAME: return ret_str(sz, val, ret, k->name);
    case CL_KERNEL_NUM_ARGS: return ret_val(sz, val, ret, (cl_uint)k->args.size());
    case CL_KERNEL_REFERENCE_COUNT: return ret_val(sz, val, ret, (cl_uint)k->ext_refs());
    case CL_KERNEL_CONTEXT: return ret_val(sz, val, ret, k->program->ctx);
    case CL_KERNEL_PROGRAM: return ret_val(sz, val, ret, k->program);
    case CL_KERNEL_ATTRIBUTES: return ret_str(sz, val, ret, k->info.attributes());
    default: return CL_INVALID_VALUE;
  }
}

GPUEMU_EXPORT cl_int clGetKernelArgInfo(cl_kernel k, cl_uint idx, cl_kernel_arg_info param_name, size_t sz, void* val,
                                        size_t* ret) {
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  if (idx >= k->args.size()) return CL_INVALID_ARG_INDEX;
  const ArgInfo& a = k->info.args[idx];
  switch (param_name) {
    case CL_KERNEL_ARG_ADDRESS_QUALIFIER: {
      cl_kernel_arg_address_qualifier q = a.addr;
      if (!k->info.has_arg_info)
        q = arg_is_local(k, idx) ? CL_KERNEL_ARG_ADDRESS_LOCAL
            : k->desc->params[idx].ptr_space == ptx::StateSpace::Const ? CL_KERNEL_ARG_ADDRESS_CONSTANT
            : arg_is_mem(k, idx) ? CL_KERNEL_ARG_ADDRESS_GLOBAL
                                 : CL_KERNEL_ARG_ADDRESS_PRIVATE;
      return ret_val(sz, val, ret, q);
    }
    case CL_KERNEL_ARG_ACCESS_QUALIFIER:
      return ret_val(sz, val, ret, (cl_kernel_arg_access_qualifier)(k->info.has_arg_info ? a.access : CL_KERNEL_ARG_ACCESS_NONE));
    case CL_KERNEL_ARG_TYPE_NAME:
      if (!k->info.has_arg_info) return CL_KERNEL_ARG_INFO_NOT_AVAILABLE;
      return ret_str(sz, val, ret, a.type_name);
    case CL_KERNEL_ARG_TYPE_QUALIFIER:
      if (!k->info.has_arg_info) return CL_KERNEL_ARG_INFO_NOT_AVAILABLE;
      return ret_val(sz, val, ret, a.type_qual);
    case CL_KERNEL_ARG_NAME:
      if (!k->info.has_arg_names) return CL_KERNEL_ARG_INFO_NOT_AVAILABLE;
      return ret_str(sz, val, ret, a.name);
    default: return CL_INVALID_VALUE;
  }
}

static cl_int kernel_device(cl_kernel k, cl_device_id& device) {
  if (!device) {
    if (k->program->devices.size() != 1) return CL_INVALID_DEVICE;
    device = k->program->devices[0];
  }
  if (!valid_device(device) || !k->kern.count(device)) return CL_INVALID_DEVICE;
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id device, cl_kernel_work_group_info param_name,
                                              size_t sz, void* val, size_t* ret) {
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  cl_int err = kernel_device(k, device);
  if (err != CL_SUCCESS) return err;
  const DeviceBuild* b;
  {
    std::lock_guard<std::mutex> lk(k->program->mtx);
    b = exe_build(k->program, device);
  }
  switch (param_name) {
    case CL_KERNEL_WORK_GROUP_SIZE: return ret_val(sz, val, ret, kernel_max_wg(k, device));
    case CL_KERNEL_COMPILE_WORK_GROUP_SIZE: return ret_info(sz, val, ret, k->info.reqd_wg, sizeof k->info.reqd_wg);
    case CL_KERNEL_LOCAL_MEM_SIZE: {
      std::lock_guard<std::mutex> lk(k->mtx);
      return ret_val(sz, val, ret, (cl_ulong)kernel_local_mem(k, b));
    }
    case CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE:
      return ret_val(sz, val, ret, (size_t)(device->vendor == Vendor::AMD ? device->wavefront : device->sub_group_size));
    case CL_KERNEL_PRIVATE_MEM_SIZE: return ret_val(sz, val, ret, (cl_ulong)k->desc->local_bytes);
    case CL_KERNEL_GLOBAL_WORK_SIZE: return CL_INVALID_VALUE;
    case CL_KERNEL_SPILL_MEM_SIZE_INTEL:
      if (device->vendor != Vendor::INTEL) return CL_INVALID_VALUE;
      return ret_val(sz, val, ret, (cl_ulong)0);
    case CL_KERNEL_COMPILE_SUB_GROUP_SIZE_INTEL:
      if (device->vendor != Vendor::INTEL) return CL_INVALID_VALUE;
      return ret_val(sz, val, ret, (size_t)k->info.reqd_sg_size);
    default: return CL_INVALID_VALUE;
  }
}

GPUEMU_EXPORT cl_int clGetKernelSubGroupInfo(cl_kernel k, cl_device_id device, cl_kernel_sub_group_info param_name,
                                             size_t in_size, const void* in_val, size_t sz, void* val, size_t* ret) {
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  cl_int err = kernel_device(k, device);
  if (err != CL_SUCCESS) return err;
  const size_t sg = device->sub_group_size;
  auto local_product = [&](size_t& prod) -> cl_int {
    if (!in_val || in_size == 0 || in_size % sizeof(size_t) || in_size > 3 * sizeof(size_t)) return CL_INVALID_VALUE;
    prod = 1;
    for (size_t i = 0; i < in_size / sizeof(size_t); i++) prod *= ((const size_t*)in_val)[i];
    return CL_SUCCESS;
  };
  switch (param_name) {
    case CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE: {
      size_t p;
      if ((err = local_product(p)) != CL_SUCCESS) return err;
      return ret_val(sz, val, ret, std::min(p, sg));
    }
    case CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE: {
      size_t p;
      if ((err = local_product(p)) != CL_SUCCESS) return err;
      return ret_val(sz, val, ret, (p + sg - 1) / sg);
    }
    case CL_KERNEL_LOCAL_SIZE_FOR_SUB_GROUP_COUNT: {
      if (!in_val || in_size != sizeof(size_t)) return CL_INVALID_VALUE;
      size_t n = *(const size_t*)in_val;
      size_t dims = sz / sizeof(size_t);
      if (val && (dims == 0 || dims > 3 || sz % sizeof(size_t))) return CL_INVALID_VALUE;
      size_t out[3] = {0, 0, 0};
      if (n * sg <= kernel_max_wg(k, device) && n > 0) {
        out[0] = n * sg;
        out[1] = out[2] = 1;
      }
      return ret_info(sz, val, ret, out, (val ? dims : 3) * sizeof(size_t));
    }
    case CL_KERNEL_MAX_NUM_SUB_GROUPS: return ret_val(sz, val, ret, (kernel_max_wg(k, device) + sg - 1) / sg);
    case CL_KERNEL_COMPILE_NUM_SUB_GROUPS: return ret_val(sz, val, ret, (size_t)0);
    case CL_KERNEL_COMPILE_SUB_GROUP_SIZE_INTEL: return ret_val(sz, val, ret, (size_t)k->info.reqd_sg_size);
    default: return CL_INVALID_VALUE;
  }
}

GPUEMU_EXPORT cl_int clGetKernelSubGroupInfoKHR(cl_kernel k, cl_device_id device, cl_kernel_sub_group_info param_name,
                                                size_t in_size, const void* in_val, size_t sz, void* val, size_t* ret) {
  return clGetKernelSubGroupInfo(k, device, param_name, in_size, in_val, sz, val, ret);
}

// ===========================================================================
// API : lancement
// ===========================================================================
GPUEMU_EXPORT cl_int clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint work_dim,
                                            const size_t* global_work_offset, const size_t* global_work_size,
                                            const size_t* local_work_size, cl_uint nwait, const cl_event* wait,
                                            cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  if (k->program->ctx != q->ctx) return CL_INVALID_CONTEXT;
  cl_device_id dev = q->dev;
  const DeviceBuild* b;
  std::shared_ptr<std::shared_mutex> launch_mtx;
  {
    std::lock_guard<std::mutex> lk(k->program->mtx);
    b = exe_build(k->program, dev);
    if (b) launch_mtx = b->launch_mtx;
  }
  auto kit = k->kern.find(dev);
  if (!b || kit == k->kern.end()) return CL_INVALID_PROGRAM_EXECUTABLE;
  const ptx::Kernel* pk = kit->second;
  if (work_dim < 1 || work_dim > 3) return CL_INVALID_WORK_DIMENSION;
  if (!global_work_size) return CL_INVALID_GLOBAL_WORK_SIZE;
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;

  size_t g[3] = {1, 1, 1}, l[3] = {1, 1, 1}, off[3] = {0, 0, 0};
  bool empty = false;
  for (cl_uint i = 0; i < work_dim; i++) {
    g[i] = global_work_size[i];
    if (g[i] == 0) empty = true;
    if (global_work_offset) {
      off[i] = global_work_offset[i];
      if (g[i] + off[i] < g[i]) return CL_INVALID_GLOBAL_OFFSET;
    }
  }

  // Copie des arguments (instantané au moment de la soumission)
  std::vector<ArgSlot> args;
  {
    std::lock_guard<std::mutex> lk(k->mtx);
    args = k->args;
  }
  for (auto& a : args)
    if (a.kind == ArgKind::Unset) return CL_INVALID_KERNEL_ARGS;
  if (empty) return enqueue(q, CL_COMMAND_NDRANGE_KERNEL, nwait, wait, event, false, nullptr);

  const bool nonuniform_ok = !b->uniform_wg && dev->non_uniform_wg;
  const size_t maxwg = kernel_max_wg(k, dev);
  const auto& ki = k->info;
  if (local_work_size) {
    size_t prod = 1;
    for (cl_uint i = 0; i < work_dim; i++) {
      l[i] = local_work_size[i];
      if (l[i] == 0) return CL_INVALID_WORK_GROUP_SIZE;
      if (l[i] > dev->max_items[i]) return CL_INVALID_WORK_ITEM_SIZE;
      prod *= l[i];
    }
    if (prod > maxwg) return CL_INVALID_WORK_GROUP_SIZE;
    if (ki.reqd_wg[0])
      for (cl_uint i = 0; i < 3; i++)
        if (l[i] != (ki.reqd_wg[i] ? ki.reqd_wg[i] : 1)) return CL_INVALID_WORK_GROUP_SIZE;
    for (cl_uint i = 0; i < work_dim; i++)
      if (g[i] % l[i] && !nonuniform_ok) return CL_INVALID_WORK_GROUP_SIZE;
  } else if (ki.reqd_wg[0]) {
    for (cl_uint i = 0; i < 3; i++) l[i] = ki.reqd_wg[i] ? ki.reqd_wg[i] : 1;
    for (cl_uint i = 0; i < work_dim; i++)
      if (g[i] % l[i] && !nonuniform_ok) return CL_INVALID_WORK_GROUP_SIZE;
  } else {
    choose_local(k, dev, nonuniform_ok, work_dim, g, l);
  }
  for (cl_uint i = 0; i < 3; i++)
    if ((g[i] + l[i] - 1) / l[i] > 0xffffffffull) return CL_INVALID_GLOBAL_WORK_SIZE;

  // Mémoire locale
  std::vector<uint64_t> local_offs;
  size_t dyn_bytes = 0;
  local_mem_layout(k->desc, b, args, local_offs, dyn_bytes);
  if (k->desc->static_shared_bytes + dyn_bytes > dev->local_mem) return CL_OUT_OF_RESOURCES;

  // Paramètres empaquetés
  const auto& params = k->desc->params;
  std::vector<uint8_t> pbuf(std::max<uint32_t>(k->desc->param_bytes, 8), 0);
  std::vector<cl_mem> mems;
  for (size_t i = 0; i < params.size(); i++) {
    const auto& pd = params[i];
    if (pd.offset + pd.size > pbuf.size()) pbuf.resize(pd.offset + pd.size, 0);
    uint8_t* dst = pbuf.data() + pd.offset;
    const ArgSlot& a = args[i];
    uint64_t v = 0;
    switch (a.kind) {
      case ArgKind::Local: v = local_offs[i]; memcpy(dst, &v, std::min<size_t>(pd.size, 8)); break;
      case ArgKind::Mem:
        v = (uint64_t)(uintptr_t)mem_ptr(a.mem);
        if (a.mem) mems.push_back(a.mem);
        memcpy(dst, &v, std::min<size_t>(pd.size, 8));
        break;
      case ArgKind::Svm: v = (uint64_t)(uintptr_t)a.svm; memcpy(dst, &v, std::min<size_t>(pd.size, 8)); break;
      case ArgKind::Value: memcpy(dst, a.bytes.data(), std::min(a.bytes.size(), (size_t)pd.size)); break;
      case ArgKind::Unset: break;
    }
  }

  // Découpage en régions (tailles non uniformes)
  struct Region {
    ptx::Dim3 grid, block;
    uint32_t grpoff[3];
  };
  std::vector<Region> regions;
  {
    size_t qn[3], r[3];
    for (int i = 0; i < 3; i++) {
      qn[i] = g[i] / l[i];
      r[i] = g[i] % l[i];
    }
    for (int mask = 0; mask < 8; mask++) {
      Region rg{};
      bool ok = true;
      uint32_t gd[3], bd[3];
      for (int i = 0; i < 3; i++) {
        bool rem = mask & (1 << i);
        if (rem) {
          if (!r[i]) ok = false;
          gd[i] = 1;
          bd[i] = (uint32_t)r[i];
          rg.grpoff[i] = (uint32_t)qn[i];
        } else {
          if (!qn[i]) ok = false;
          gd[i] = (uint32_t)qn[i];
          bd[i] = (uint32_t)l[i];
          rg.grpoff[i] = 0;
        }
      }
      if (!ok) continue;
      rg.grid = {gd[0], gd[1], gd[2]};
      rg.block = {bd[0], bd[1], bd[2]};
      regions.push_back(rg);
    }
  }
  NdrParams ndr{};
  for (int i = 0; i < 3; i++) {
    ndr.goff[i] = off[i];
    ndr.gsize[i] = g[i];
    ndr.ngroups[i] = (uint32_t)((g[i] + l[i] - 1) / l[i]);
    ndr.lenq[i] = (uint32_t)l[i];
  }
  ndr.dim = work_dim;
  bool needs_ndr_var = regions.size() > 1 || off[0] || off[1] || off[2];
  if (!b->ndr && needs_ndr_var) {
    GE_WARN(OCL_COMP, "noyau « %s » : module sans variable __gpuemu_ndr (PTX externe) : décalage global / groupes "
            "non uniformes ignorés", k->name.c_str());
  }

  std::string kname = k->name;
  void* ndr_ptr = b->ndr;
  size_t ndr_size = b->ndr_size;
  int dev_index = dev->emu->index;
  int sm_count = (int)dev->prof->compute_units;
  uint32_t dyn = (uint32_t)dyn_bytes;
  cl_context ctx = q->ctx;
  std::atomic<cl_int>* sticky = &q->sticky_error;
  // La file (et donc sticky_error) reste vivante pendant la commande (référence interne).
  auto fn = [=]() -> cl_int {
    std::unique_lock<std::shared_mutex> lk(*launch_mtx);
    for (auto& rg : regions) {
      if (ndr_ptr && ndr_size >= sizeof(NdrParams)) {
        NdrParams n = ndr;
        for (int i = 0; i < 3; i++) n.grpoff[i] = rg.grpoff[i];
        memcpy(ndr_ptr, &n, sizeof n);
      }
      ptx::LaunchConfig cfg;
      cfg.grid = rg.grid;
      cfg.block = rg.block;
      cfg.dynamic_shared_bytes = dyn;
      cfg.params = pbuf.data();
      cfg.device_index = dev_index;
      cfg.sm_count = sm_count;
      uint64_t t0 = shm::now_ns();
      ptx::LaunchResult res = ptx::launch(*pk, cfg);
      uint64_t t1 = shm::now_ns();
      shm::report_kernel(dev_index, t0, t1);
      if (!res.ok()) {
        cl_int e = map_launch_error(res);
        std::string msg = format("noyau « %s » : %s", kname.c_str(),
                                 res.message.empty() ? status_name(res.status) : res.message.c_str());
        GE_ERROR(OCL_COMP, "%s", msg.c_str());
        context_notify(ctx, "CL_OUT_OF_RESOURCES error executing CL_COMMAND_NDRANGE_KERNEL (" + msg + ")");
        if (e == CL_OUT_OF_RESOURCES) sticky->store(CL_OUT_OF_RESOURCES);
        return e;
      }
    }
    return CL_SUCCESS;
  };
  return enqueue(q, CL_COMMAND_NDRANGE_KERNEL, nwait, wait, event, false, fn, mems);
}

GPUEMU_EXPORT cl_int clEnqueueTask(cl_command_queue q, cl_kernel k, cl_uint nwait, const cl_event* wait,
                                   cl_event* event) {
  size_t one = 1;
  return clEnqueueNDRangeKernel(q, k, 1, nullptr, &one, &one, nwait, wait, event);
}

GPUEMU_EXPORT cl_int clEnqueueNativeKernel(cl_command_queue q, void (*)(void*), void*, size_t, cl_uint, const cl_mem*,
                                           const void**, cl_uint, const cl_event*, cl_event*) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  return CL_INVALID_OPERATION;  // CL_EXEC_NATIVE_KERNEL non pris en charge (GPU)
}

GPUEMU_EXPORT cl_int clGetKernelSuggestedLocalWorkSizeKHR(cl_command_queue q, cl_kernel k, cl_uint work_dim,
                                                          const size_t* global_work_offset,
                                                          const size_t* global_work_size, size_t* suggested) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid_kernel(k)) return CL_INVALID_KERNEL;
  if (work_dim < 1 || work_dim > 3) return CL_INVALID_WORK_DIMENSION;
  if (!global_work_size || !suggested) return CL_INVALID_VALUE;
  const DeviceBuild* b;
  {
    std::lock_guard<std::mutex> lk(k->program->mtx);
    b = exe_build(k->program, q->dev);
  }
  if (!b || !k->kern.count(q->dev)) return CL_INVALID_PROGRAM_EXECUTABLE;
  size_t g[3] = {1, 1, 1}, l[3];
  for (cl_uint i = 0; i < work_dim; i++) {
    g[i] = global_work_size[i];
    if (!g[i]) return CL_INVALID_GLOBAL_WORK_SIZE;
  }
  if (k->info.reqd_wg[0]) {
    for (cl_uint i = 0; i < work_dim; i++) suggested[i] = k->info.reqd_wg[i];
    return CL_SUCCESS;
  }
  choose_local(k, q->dev, !b->uniform_wg && q->dev->non_uniform_wg, work_dim, g, l);
  for (cl_uint i = 0; i < work_dim; i++) suggested[i] = l[i];
  return CL_SUCCESS;
}
