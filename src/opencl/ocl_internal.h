// gpuemu — implémentation OpenCL : structures internes partagées
//
// Tous les objets OpenCL (plateformes, appareils, contextes, files, mémoire,
// programmes, noyaux, événements) commencent par un pointeur vers la table de
// répartition ICD (cl_icd_dispatch) : la bibliothèque est ainsi utilisable
// directement (elle remplace le chargeur libOpenCL.so.1) ET comme pilote ICD
// derrière un vrai chargeur (clIcdGetPlatformIDsKHR).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "cl_types.h"
#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "gpuemu/engine.h"
#include "gpuemu/profile.h"

#define OCL_COMP "opencl"

namespace gpuemu::ocl {

// ---------------------------------------------------------------------------
// Base commune : table ICD + nombre magique + compteurs de références
// ---------------------------------------------------------------------------
enum : uint32_t {
  MAGIC_PLATFORM = 0x6f63506c,
  MAGIC_DEVICE = 0x6f634465,
  MAGIC_CONTEXT = 0x6f634378,
  MAGIC_QUEUE = 0x6f635175,
  MAGIC_MEM = 0x6f634d65,
  MAGIC_PROGRAM = 0x6f635072,
  MAGIC_KERNEL = 0x6f634b65,
  MAGIC_EVENT = 0x6f634576,
  MAGIC_DEAD = 0xdeadbeef,
};

const void* icd_dispatch_table();

// Compteur combiné : 32 bits de poids fort = références externes (API),
// 32 bits de poids faible = références internes (objets enfants, commandes).
// L'objet est détruit quand les deux tombent à zéro (décision atomique unique).
struct ObjBase {
  const void* dispatch;
  uint32_t magic;
  std::atomic<uint64_t> rc{1ull << 32};
  explicit ObjBase(uint32_t m) : dispatch(icd_dispatch_table()), magic(m) {}
  uint32_t ext_refs() const { return (uint32_t)(rc.load() >> 32); }
};
inline void retain_ext(ObjBase* o) { o->rc.fetch_add(1ull << 32); }
inline bool release_ext(ObjBase* o) { return o->rc.fetch_sub(1ull << 32) - (1ull << 32) == 0; }
inline void retain_int(ObjBase* o) { o->rc.fetch_add(1); }
inline bool release_int(ObjBase* o) { return o->rc.fetch_sub(1) - 1 == 0; }

template <class T>
inline bool valid_obj(const T* o, uint32_t magic) {
  return o && o->magic == magic && o->ext_refs() + (uint32_t)(o->rc.load() & 0xffffffffu) > 0;
}

// ---------------------------------------------------------------------------
// Plateformes et appareils (statiques pour la durée du processus)
// ---------------------------------------------------------------------------
}  // namespace gpuemu::ocl

struct _cl_platform_id : gpuemu::ocl::ObjBase {
  _cl_platform_id() : ObjBase(gpuemu::ocl::MAGIC_PLATFORM) {}
  gpuemu::Vendor vendor = gpuemu::Vendor::NVIDIA;
  std::vector<cl_device_id> devices;
  std::string profile, version, name, vendor_str, extensions, icd_suffix;
  cl_version numeric_version = 0;
};

struct _cl_device_id : gpuemu::ocl::ObjBase {
  _cl_device_id() : ObjBase(gpuemu::ocl::MAGIC_DEVICE) {}
  cl_platform_id platform = nullptr;
  const gpuemu::EmuDevice* emu = nullptr;
  const gpuemu::GpuProfile* prof = nullptr;
  gpuemu::Vendor vendor = gpuemu::Vendor::NVIDIA;

  std::string name, vendor_str, driver_version, version, c_version, board_name, latest_conformance;
  std::vector<std::string> ext_list;    // extensions annoncées
  std::string extensions;               // idem, séparées par des espaces
  std::vector<std::string> c_features;  // __opencl_c_* (OpenCL 3.0)
  cl_version numeric_version = 0;
  std::vector<cl_version> c_all_versions;

  bool fp64 = false, fp16 = false;
  bool non_uniform_wg = false, wg_collective = false, generic_as = false;
  cl_uint compute_units = 1;
  cl_uint sub_group_size = 32;          // taille effective des sous-groupes (warp du moteur)
  cl_uint wavefront = 32;               // taille annoncée (AMD : 32 ou 64)
  size_t max_wg = 1024;
  size_t max_items[3] = {1024, 1024, 64};
  cl_ulong max_alloc = 0, global_mem = 0, local_mem = 49152, const_mem = 65536;
  cl_ulong global_cache = 0;
  cl_uint cacheline = 128;
  cl_uint mem_base_align_bits = 4096;
  size_t max_param_size = 4352;
  cl_uint max_const_args = 9;
  size_t printf_buffer = 1u << 20;
  size_t profiling_res_ns = 1000;
  cl_uint pref_vec[7] = {1, 1, 1, 1, 1, 1, 0};  // char short int long float double half
  cl_device_svm_capabilities svm_caps = 0;
  cl_device_atomic_capabilities atomic_caps = 0, fence_caps = 0;
  cl_device_fp_config single_fp = 0, double_fp = 0, half_fp = 0;

  // Compilation : cible PTX passée à clang
  std::string ptx_arch;   // "sm_89"
  int ptx_isa = 80;       // +ptx80
};

namespace gpuemu::ocl {

// Liste de toutes les plateformes (vide si aucun GPU émulé).
const std::vector<cl_platform_id>& platforms();
bool valid_device(cl_device_id d);
bool valid_platform(cl_platform_id p);

// ---------------------------------------------------------------------------
// Contextes
// ---------------------------------------------------------------------------
}  // namespace gpuemu::ocl

struct _cl_context : gpuemu::ocl::ObjBase {
  _cl_context() : ObjBase(gpuemu::ocl::MAGIC_CONTEXT) {}
  cl_platform_id platform = nullptr;
  std::vector<cl_device_id> devices;
  std::vector<cl_context_properties> props;  // tableau terminé par 0 (vide si NULL)
  cl_ctx_notify_fn notify = nullptr;
  void* notify_data = nullptr;
  std::mutex mtx;
  std::vector<std::pair<cl_ctx_destructor_fn, void*>> dtor_cbs;
  std::map<uintptr_t, size_t> svm;  // allocations SVM (adresse -> taille)
  bool has_device(cl_device_id d) const {
    for (auto x : devices)
      if (x == d) return true;
    return false;
  }
};

// ---------------------------------------------------------------------------
// Événements
// ---------------------------------------------------------------------------
struct _cl_event : gpuemu::ocl::ObjBase {
  _cl_event() : ObjBase(gpuemu::ocl::MAGIC_EVENT) {}
  cl_context ctx = nullptr;
  cl_command_queue queue = nullptr;  // nul pour les événements utilisateur
  cl_command_type type = 0;
  std::atomic<cl_int> status{CL_QUEUED};
  bool profiling = false;
  bool user = false;
  bool user_set = false;
  uint64_t t_queued = 0, t_submit = 0, t_start = 0, t_end = 0;
  struct Cb {
    cl_int when;
    cl_event_notify_fn fn;
    void* data;
    bool fired;
  };
  std::mutex mtx;
  std::vector<Cb> callbacks;
  bool done() const { return status.load() <= 0; }
};

// ---------------------------------------------------------------------------
// Files de commandes
// ---------------------------------------------------------------------------
struct _cl_command_queue : gpuemu::ocl::ObjBase {
  _cl_command_queue() : ObjBase(gpuemu::ocl::MAGIC_QUEUE) {}
  cl_context ctx = nullptr;
  cl_device_id dev = nullptr;
  cl_command_queue_properties props = 0;
  std::vector<cl_queue_properties> prop_array;
  std::mutex mtx;
  cl_event last = nullptr;          // dernière commande (ordre in-order)
  cl_event last_barrier = nullptr;  // dernière barrière (files hors ordre)
  std::vector<cl_event> outstanding;
  std::atomic<cl_int> sticky_error{CL_SUCCESS};
  bool in_order() const { return !(props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE); }
};

// ---------------------------------------------------------------------------
// Objets mémoire
// ---------------------------------------------------------------------------
struct _cl_mem : gpuemu::ocl::ObjBase {
  _cl_mem() : ObjBase(gpuemu::ocl::MAGIC_MEM) {}
  cl_context ctx = nullptr;
  cl_mem_object_type type = CL_MEM_OBJECT_BUFFER;
  cl_mem_flags flags = 0;
  size_t size = 0;
  char* data = nullptr;        // stockage (mémoire hôte = mémoire « device »)
  void* host_ptr = nullptr;    // CL_MEM_HOST_PTR
  bool owns = false;
  bool mmapped = false;
  size_t alloc_bytes = 0;
  cl_mem parent = nullptr;     // sous-tampon
  size_t offset = 0;
  bool uses_svm = false;
  int acct_device = -1;        // appareil auquel la mémoire est imputée (shm)
  std::atomic<int> map_count{0};
  std::vector<cl_mem_properties> props;
  std::mutex mtx;
  std::vector<std::pair<cl_mem_notify_fn, void*>> dtor_cbs;
};

namespace gpuemu::ocl {

// ---------------------------------------------------------------------------
// Programmes
// ---------------------------------------------------------------------------
struct ArgInfo {
  cl_kernel_arg_address_qualifier addr = CL_KERNEL_ARG_ADDRESS_PRIVATE;
  cl_kernel_arg_access_qualifier access = CL_KERNEL_ARG_ACCESS_NONE;
  cl_kernel_arg_type_qualifier type_qual = CL_KERNEL_ARG_TYPE_NONE;
  std::string type_name;
  std::string name;
};

struct KernelInfo {
  std::string name;
  bool has_arg_info = false;    // types/qualificatifs connus (métadonnées IR)
  bool has_arg_names = false;   // compilé avec -cl-kernel-arg-info
  std::vector<ArgInfo> args;
  size_t reqd_wg[3] = {0, 0, 0};
  size_t wg_hint[3] = {0, 0, 0};
  std::string vec_type_hint;
  cl_uint reqd_sg_size = 0;
  std::string attributes() const;
};

struct DeviceBuild {
  cl_build_status status = CL_BUILD_NONE;
  std::string log;
  std::string options;
  cl_program_binary_type bin_type = CL_PROGRAM_BINARY_TYPE_NONE;
  std::string ptx;            // exécutable (texte PTX annoté)
  std::string ir;             // objet compilé / bibliothèque (IR LLVM texte)
  std::shared_ptr<ptx::Module> module;
  std::map<std::string, KernelInfo> kinfo;
  std::vector<std::string> kernel_names;  // ordre de déclaration
  int cl_std = 120;           // version OpenCL C utilisée (120, 200, 300...)
  bool uniform_wg = true;     // tailles de groupes non uniformes interdites
  void* ndr = nullptr;        // variable __gpuemu_ndr du module (paramètres NDRange)
  size_t ndr_size = 0;
  bool uses_wg_scratch = false;  // fonctions collectives : zone réservée en mémoire partagée dynamique
  size_t global_var_bytes = 0;
  std::shared_ptr<std::shared_mutex> launch_mtx = std::make_shared<std::shared_mutex>();
};

}  // namespace gpuemu::ocl

struct _cl_program : gpuemu::ocl::ObjBase {
  _cl_program() : ObjBase(gpuemu::ocl::MAGIC_PROGRAM) {}
  cl_context ctx = nullptr;
  std::vector<cl_device_id> devices;
  std::string source;
  bool from_source = false;
  bool from_binary = false;
  std::mutex mtx;
  std::map<cl_device_id, gpuemu::ocl::DeviceBuild> builds;
  std::atomic<int> kernels_attached{0};
  std::atomic<bool> building{false};
};

// ---------------------------------------------------------------------------
// Noyaux
// ---------------------------------------------------------------------------
namespace gpuemu::ocl {
enum class ArgKind : uint8_t { Unset, Value, Mem, Local, Svm };
struct ArgSlot {
  ArgKind kind = ArgKind::Unset;
  std::vector<uint8_t> bytes;  // valeur brute (Value)
  cl_mem mem = nullptr;        // Mem (peut être nul : pointeur NULL)
  size_t local_size = 0;       // Local
  const void* svm = nullptr;   // Svm
};
}  // namespace gpuemu::ocl

struct _cl_kernel : gpuemu::ocl::ObjBase {
  _cl_kernel() : ObjBase(gpuemu::ocl::MAGIC_KERNEL) {}
  cl_program program = nullptr;
  std::string name;
  std::map<cl_device_id, const gpuemu::ptx::Kernel*> kern;  // par appareil
  const gpuemu::ptx::KernelDesc* desc = nullptr;            // signature (premier appareil construit)
  gpuemu::ocl::KernelInfo info;
  std::mutex mtx;
  std::vector<gpuemu::ocl::ArgSlot> args;
  std::vector<const void*> svm_ptrs;
};

namespace gpuemu::ocl {

// ---------------------------------------------------------------------------
// Aides pour les requêtes clGet*Info
// ---------------------------------------------------------------------------
inline cl_int ret_info(size_t sz, void* val, size_t* ret, const void* src, size_t n) {
  if (val) {
    if (sz < n) return CL_INVALID_VALUE;
    if (n) memcpy(val, src, n);
  }
  if (ret) *ret = n;
  return CL_SUCCESS;
}
template <class T>
inline cl_int ret_val(size_t sz, void* val, size_t* ret, const T& v) {
  return ret_info(sz, val, ret, &v, sizeof(T));
}
inline cl_int ret_str(size_t sz, void* val, size_t* ret, const std::string& s) {
  return ret_info(sz, val, ret, s.c_str(), s.size() + 1);
}
template <class T>
inline cl_int ret_vec(size_t sz, void* val, size_t* ret, const std::vector<T>& v) {
  return ret_info(sz, val, ret, v.data(), v.size() * sizeof(T));
}

template <class T>
inline T* set_err(cl_int* errcode_ret, cl_int e, T* r = nullptr) {
  if (errcode_ret) *errcode_ret = e;
  return r;
}

// ---------------------------------------------------------------------------
// Événements / ordonnanceur (ocl_queue.cpp)
// ---------------------------------------------------------------------------
cl_event new_event(cl_context ctx, cl_command_queue q, cl_command_type type);
void event_set_status(cl_event e, cl_int status);
void event_wait(cl_event e);
void destroy_event(cl_event e);
void release_event_int(cl_event e);
void release_queue_int(cl_command_queue q);
void release_context_int(cl_context c);
void release_mem_int(cl_mem m);
void release_program_int(cl_program p);

// Valide une liste d'attente d'événements (contexte de la file).
cl_int check_wait_list(cl_context ctx, cl_uint n, const cl_event* list);

// Soumet une commande. `fn` est exécutée (éventuellement plus tard, quand ses
// dépendances sont satisfaites) et renvoie CL_SUCCESS ou un code d'erreur
// négatif qui devient le statut de l'événement. Les objets mémoire de `mems`
// sont retenus jusqu'à la fin de la commande.
cl_int enqueue(cl_command_queue q, cl_command_type type, cl_uint nwait, const cl_event* wait, cl_event* out_event,
               bool blocking, std::function<cl_int()> fn, std::vector<cl_mem> mems = {},
               bool barrier = false);

// Notifie le contexte d'une erreur (pfn_notify de clCreateContext).
void context_notify(cl_context ctx, const std::string& msg);

// ---------------------------------------------------------------------------
// Mémoire (ocl_memory.cpp)
// ---------------------------------------------------------------------------
bool valid_mem(cl_mem m);
// Adresse « device » (= hôte) d'un tampon.
inline char* mem_ptr(cl_mem m) { return m ? m->data : nullptr; }
// Taille d'une allocation SVM contenant ptr (0 si inconnue).
size_t svm_lookup(cl_context ctx, const void* ptr, uintptr_t* base = nullptr);

// ---------------------------------------------------------------------------
// Programmes (ocl_program.cpp)
// ---------------------------------------------------------------------------
bool valid_program(cl_program p);
// Version OpenCL C maximale de l'appareil (ex. 120, 200, 300)
int device_c_version(cl_device_id d);

// ---------------------------------------------------------------------------
// Divers
// ---------------------------------------------------------------------------
std::string join(const std::vector<std::string>& v, const char* sep);
uint64_t now_ns();

}  // namespace gpuemu::ocl
