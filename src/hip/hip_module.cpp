// gpuemu — runtime HIP émulé : binaires embarqués, modules, lancement de noyaux,
// variables de module et occupation.
//
// Les noyaux sont exécutés par le moteur PTX de gpuemu. Le binaire embarqué par
// le compilateur (ou passé à hipModuleLoadData) doit donc CONTENIR DU PTX :
//   - PTX brut (produit par gpuemu-hipcc, terminé par un octet nul) ;
//   - enveloppe HIP (« HIPF », 0x48495046) pointant vers l'un des formats suivants ;
//   - bundle clang « __CLANG_OFFLOAD_BUNDLE__ » contenant une entrée PTX ;
//   - fatbin NVIDIA (0xBA55ED50) contenant une entrée PTX non compressée.
// Un code objet AMDGPU (ELF amdgcn) ne peut pas être exécuté : hipErrorNoBinaryForGpu.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <set>
#include <string_view>
#include <unordered_map>

#include "hip_internal.h"

using namespace gpuemu;
using namespace gpuemu::hip;
namespace eng = gpuemu::ptx;

namespace gpuemu::hip {
namespace {

constexpr uint32_t kHipFatMagic = 0x48495046;   // « HIPF »
constexpr uint32_t kCudaFatMagic = 0x466243b1;  // enveloppe __cudaRegisterFatBinary
constexpr uint32_t kNvFatbinMagic = 0xBA55ED50;
constexpr char kBundleMagic[] = "__CLANG_OFFLOAD_BUNDLE__";  // 24 octets
constexpr size_t kBundleMagicLen = 24;
constexpr uint16_t kEmAmdgpu = 224;
constexpr uint16_t kEmCuda = 190;

struct Wrapper {
  uint32_t magic;
  uint32_t version;
  const void* binary;
  const void* dummy;
};

// Longueur d'un texte PTX de taille inconnue : jusqu'au premier octet nul ou au
// premier caractère de contrôle inattendu (protection contre les données qui
// suivent un PTX non terminé dans la section .hip_fatbin).
size_t ptx_text_length(const char* p, size_t cap) {
  size_t n = 0;
  while (n < cap) {
    unsigned char c = (unsigned char)p[n];
    if (c == 0) break;
    if (c < 0x20 && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') break;
    n++;
  }
  return n;
}

bool looks_like_ptx(const char* p, size_t n) {
  size_t i = 0;
  while (i < n && isspace((unsigned char)p[i])) i++;
  if (i + 1 < n && p[i] == '/' && (p[i + 1] == '/' || p[i + 1] == '*')) return true;
  std::string_view s(p, std::min<size_t>(n, 8192));
  return s.find(".version") != std::string_view::npos && s.find(".target") != std::string_view::npos;
}

struct ScanResult {
  std::string ptx;
  std::vector<std::string> amd_isa;   // architectures AMDGPU rencontrées
  bool nv_sass = false;               // cubin NVIDIA (SASS)
  bool compressed = false;            // conteneur compressé non pris en charge
};

void scan(const void* image, size_t size, ScanResult& r, int depth);

void scan_elf(const unsigned char* p, size_t size, const std::string& hint, ScanResult& r) {
  uint16_t machine = 0;
  if (size == 0 || size >= 20) memcpy(&machine, p + 18, 2);
  if (machine == kEmAmdgpu) r.amd_isa.push_back(hint.empty() ? "amdgcn" : hint);
  else if (machine == kEmCuda) r.nv_sass = true;
}

void scan_bundle(const unsigned char* p, size_t size, ScanResult& r, int depth) {
  uint64_t n = 0;
  memcpy(&n, p + kBundleMagicLen, 8);
  if (n > 4096) return;
  size_t off = kBundleMagicLen + 8;
  for (uint64_t i = 0; i < n; i++) {
    uint64_t eoff, esize, tsize;
    memcpy(&eoff, p + off, 8);
    memcpy(&esize, p + off + 8, 8);
    memcpy(&tsize, p + off + 16, 8);
    if (tsize > 4096) return;
    std::string triple((const char*)p + off + 24, tsize);
    off += 24 + tsize;
    if (esize == 0) continue;
    if (size && eoff + esize > size) continue;
    const unsigned char* e = p + eoff;
    if (triple.find("amdgcn") != std::string::npos && esize >= 4 && memcmp(e, "\x7f" "ELF", 4) == 0) {
      size_t dash = triple.rfind('-');
      r.amd_isa.push_back(dash != std::string::npos ? triple.substr(dash + 1) : triple);
      continue;
    }
    if (triple.rfind("host-", 0) == 0) continue;
    scan(e, esize, r, depth + 1);
    if (!r.ptx.empty()) return;
  }
}

void scan_nv_fatbin(const unsigned char* p, size_t size, ScanResult& r) {
  uint16_t hsize = 0;
  uint64_t fsize = 0;
  memcpy(&hsize, p + 6, 2);
  memcpy(&fsize, p + 8, 8);
  size_t off = hsize, end = (size_t)hsize + fsize;
  if (size && end > size) end = size;
  std::string best;
  uint32_t best_arch = 0;
  while (off + 64 <= end) {
    uint16_t kind;
    uint32_t ehsize, arch;
    uint64_t psize, flags;
    memcpy(&kind, p + off, 2);
    memcpy(&ehsize, p + off + 4, 4);
    memcpy(&psize, p + off + 8, 8);
    memcpy(&arch, p + off + 28, 4);
    memcpy(&flags, p + off + 40, 8);
    if (ehsize < 64 || ehsize > 4096) break;
    const char* payload = (const char*)p + off + ehsize;
    if (kind == 1) {  // PTX
      if (flags & 0x2000) {
        r.compressed = true;
      } else {
        size_t len = ptx_text_length(payload, psize);
        if (looks_like_ptx(payload, len) && arch >= best_arch) {
          best.assign(payload, len);
          best_arch = arch;
        }
      }
    } else if (kind == 2) {
      r.nv_sass = true;
    }
    off += ehsize + psize;
  }
  if (!best.empty()) r.ptx = std::move(best);
}

void scan(const void* image, size_t size, ScanResult& r, int depth) {
  if (!image || depth > 4) return;
  const unsigned char* p = (const unsigned char*)image;
  uint32_t magic = 0;
  memcpy(&magic, p, 4);
  if (magic == kHipFatMagic || magic == kCudaFatMagic) {
    const Wrapper* w = (const Wrapper*)image;
    scan(w->binary, 0, r, depth + 1);
    return;
  }
  if (memcmp(p, kBundleMagic, kBundleMagicLen) == 0) {
    scan_bundle(p, size, r, depth);
    return;
  }
  if (memcmp(p, "CCOB", 4) == 0) {  // bundle clang compressé (zstd/zlib)
    r.compressed = true;
    return;
  }
  if (magic == kNvFatbinMagic) {
    scan_nv_fatbin(p, size, r);
    return;
  }
  if (memcmp(p, "\x7f" "ELF", 4) == 0) {
    scan_elf(p, size, "", r);
    return;
  }
  size_t len = ptx_text_length((const char*)p, size ? size : (size_t)1 << 30);
  if (looks_like_ptx((const char*)p, len)) r.ptx.assign((const char*)p, len);
}

}  // namespace

std::shared_ptr<CodeObject> parse_image(const void* image, size_t size, const std::string& origin) {
  auto co = std::make_shared<CodeObject>();
  co->origin = origin;
  ScanResult r;
  scan(image, size, r, 0);
  if (!r.ptx.empty()) {
    co->ptx = std::move(r.ptx);
    GE_DEBUG(GE_HIP, "%s : PTX trouvé (%zu octets)", origin.c_str(), co->ptx.size());
    return co;
  }
  if (!r.amd_isa.empty()) {
    std::string archs;
    for (auto& a : r.amd_isa) archs += (archs.empty() ? "" : ", ") + a;
    co->status = hipErrorNoBinaryForGpu;
    co->status_msg = "ISA AMDGPU non supportée par gpuemu : recompilez avec gpuemu-hipcc (" + origin +
                     " ne contient que du code objet AMDGPU : " + archs + ")";
  } else if (r.nv_sass) {
    co->status = hipErrorNoBinaryForGpu;
    co->status_msg = origin + " : code SASS NVIDIA sans PTX, non exécutable par gpuemu";
  } else if (r.compressed) {
    co->status = hipErrorNoBinaryForGpu;
    co->status_msg = origin + " : conteneur compressé non pris en charge (recompilez avec gpuemu-hipcc)";
  } else {
    co->status = hipErrorInvalidImage;
    co->status_msg = origin + " : format de binaire inconnu (PTX attendu)";
  }
  return co;
}

hipError_t CodeObject::module_for(int ordinal, std::shared_ptr<eng::Module>* out) {
  if (status != hipSuccess) return status;
  std::lock_guard<std::mutex> lk(mu);
  auto it = per_dev.find(ordinal);
  if (it != per_dev.end()) {
    *out = it->second;
    return hipSuccess;
  }
  auto er = per_dev_err.find(ordinal);
  if (er != per_dev_err.end()) return er->second.first;
  std::string err;
  std::shared_ptr<eng::Module> m = eng::load_ptx(ptx, &err);
  if (!m) {
    GE_ERROR(GE_HIP, "%s : échec du chargement du PTX par le moteur : %s", origin.c_str(), err.c_str());
    per_dev_err[ordinal] = {hipErrorInvalidKernelFile, err};
    return hipErrorInvalidKernelFile;
  }
  per_dev[ordinal] = m;
  *out = m;
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// Registres globaux (jamais détruits : utilisés jusqu'aux destructeurs atexit)
// ---------------------------------------------------------------------------
namespace {
struct FatBin {
  std::shared_ptr<CodeObject> co;
};
struct VarInfo {
  std::shared_ptr<CodeObject> co;
  std::string name;
  size_t size = 0;
  void** managed_ptr = nullptr;  // variable __managed__ : pointeur hôte mis à jour
};
struct Registry {
  std::mutex mu;
  std::unordered_map<const void*, ihipModuleSymbol_t*> funcs;
  std::map<uintptr_t, VarInfo> vars;
};
Registry& reg() {
  static Registry* r = new Registry();
  return *r;
}

hipError_t status_error(CodeObject& co, const char* what) {
  static std::mutex mu;
  static std::set<CodeObject*> logged;
  std::lock_guard<std::mutex> lk(mu);
  if (logged.insert(&co).second) GE_ERROR(GE_HIP, "%s : %s", what, co.status_msg.c_str());
  return co.status;
}
}  // namespace

ihipModuleSymbol_t* lookup_host_function(const void* host_fn) {
  Registry& r = reg();
  std::lock_guard<std::mutex> lk(r.mu);
  auto it = r.funcs.find(host_fn);
  return it == r.funcs.end() ? nullptr : it->second;
}

hipError_t symbol_address(const void* symbol, int ordinal, void** dev_ptr, size_t* size) {
  VarInfo v;
  size_t offset = 0;
  {
    Registry& r = reg();
    std::lock_guard<std::mutex> lk(r.mu);
    uintptr_t s = (uintptr_t)symbol;
    auto it = r.vars.upper_bound(s);
    if (it == r.vars.begin()) return hipErrorInvalidSymbol;
    --it;
    if (s >= it->first + std::max<size_t>(it->second.size, 1)) return hipErrorInvalidSymbol;
    v = it->second;
    offset = s - it->first;
  }
  if (v.co->status != hipSuccess) return status_error(*v.co, v.name.c_str());
  std::shared_ptr<eng::Module> m;
  if (hipError_t e = v.co->module_for(ordinal, &m)) return e;
  void* p = nullptr;
  size_t sz = 0;
  if (!eng::module_get_global(*m, v.name, &p, &sz)) return hipErrorInvalidSymbol;
  *dev_ptr = (char*)p + offset;
  *size = sz - std::min(sz, offset);
  return hipSuccess;
}

hipError_t kernel_desc_for(ihipModuleSymbol_t* f, int ordinal, const eng::KernelDesc** out) {
  if (!f) return hipErrorInvalidDeviceFunction;
  if (f->co->status != hipSuccess) return status_error(*f->co, f->name.c_str());
  std::shared_ptr<eng::Module> m;
  if (hipError_t e = f->co->module_for(ordinal, &m)) return e;
  const eng::Kernel* k = eng::module_get_kernel(*m, f->name);
  if (!k) return hipErrorInvalidDeviceFunction;
  *out = &eng::kernel_desc(*k);
  return hipSuccess;
}

namespace {
std::atomic<int> g_pending[shm::kMaxDevices];
}
void set_pending_error(int ordinal, hipError_t e) {
  if (ordinal >= 0 && ordinal < shm::kMaxDevices) g_pending[ordinal].store((int)e);
}
hipError_t take_pending_error(int ordinal) {
  if (ordinal < 0 || ordinal >= shm::kMaxDevices) return hipSuccess;
  return (hipError_t)g_pending[ordinal].exchange(0);
}

void report_launch(int ordinal, uint64_t t0, uint64_t t1) {
  if (const Device* d = device(ordinal)) shm::report_kernel(d->global_index, t0, t1);
}

// ---------------------------------------------------------------------------
// Lancement
// ---------------------------------------------------------------------------
static hipError_t map_status(eng::LaunchStatus s) {
  switch (s) {
    case eng::LaunchStatus::Ok: return hipSuccess;
    case eng::LaunchStatus::InvalidConfig: return hipErrorInvalidConfiguration;
    case eng::LaunchStatus::OutOfResources: return hipErrorLaunchOutOfResources;
    case eng::LaunchStatus::Trap: return hipErrorLaunchFailure;
    case eng::LaunchStatus::IllegalAddress: return hipErrorIllegalAddress;
    case eng::LaunchStatus::MisalignedAddress: return hipErrorIllegalAddress;
    case eng::LaunchStatus::IllegalInstruction: return hipErrorLaunchFailure;
    case eng::LaunchStatus::Deadlock: return hipErrorLaunchTimeOut;
    case eng::LaunchStatus::Unsupported: return hipErrorNotSupported;
    case eng::LaunchStatus::AssertFailed: return hipErrorAssert;
  }
  return hipErrorLaunchFailure;
}

hipError_t launch(ihipModuleSymbol_t* f, dim3 grid, dim3 block, size_t shmem, hipStream_t stream, void** args,
                  void** extra) {
  if (!f) return hipErrorInvalidDeviceFunction;
  int dev = 0;
  if (hipError_t e = resolve_stream(stream, &dev)) return e;
  const Device* d = device(dev);
  const GpuProfile& g = *d->prof;

  // Validation de la configuration (comme le matériel)
  uint64_t threads = (uint64_t)block.x * block.y * block.z;
  if (grid.x == 0 || grid.y == 0 || grid.z == 0 || threads == 0) return hipErrorInvalidConfiguration;
  if (block.x > 1024 || block.y > 1024 || block.z > 1024 || threads > (uint64_t)g.max_threads_per_block)
    return hipErrorInvalidConfiguration;
  if ((uint64_t)grid.x * block.x > UINT32_MAX || (uint64_t)grid.y * block.y > UINT32_MAX ||
      (uint64_t)grid.z * block.z > UINT32_MAX)
    return hipErrorInvalidConfiguration;

  if (f->co->status != hipSuccess) return status_error(*f->co, f->name.c_str());
  std::shared_ptr<eng::Module> m;
  if (hipError_t e = f->co->module_for(dev, &m)) return e;
  const eng::Kernel* k = eng::module_get_kernel(*m, f->name);
  if (!k) {
    GE_ERROR(GE_HIP, "noyau « %s » introuvable dans %s", f->name.c_str(), f->co->origin.c_str());
    return hipErrorInvalidDeviceFunction;
  }
  const eng::KernelDesc& kd = eng::kernel_desc(*k);
  if (kd.max_threads && threads > kd.max_threads) return hipErrorInvalidConfiguration;
  uint64_t smem_limit = std::max<uint64_t>(g.shared_mem_per_block, f->max_dynamic_shared > 0 ? (uint64_t)f->max_dynamic_shared : 0);
  smem_limit = std::max<uint64_t>(smem_limit, g.shared_mem_per_block_optin);
  if ((uint64_t)kd.static_shared_bytes + shmem > smem_limit) {
    GE_ERROR(GE_HIP, "noyau « %s » : mémoire partagée demandée (%u + %zu octets) > limite (%llu)", f->name.c_str(),
             kd.static_shared_bytes, shmem, (unsigned long long)smem_limit);
    return hipErrorInvalidValue;
  }

  // Paramètres
  std::vector<uint8_t> params;
  if (args) {
    params = eng::pack_params(kd, args);
  } else if (extra) {
    const void* buf = nullptr;
    size_t bsize = 0;
    for (int i = 0; extra[i] != HIP_LAUNCH_PARAM_END && i < 64; i += 2) {
      if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_POINTER) buf = extra[i + 1];
      else if (extra[i] == HIP_LAUNCH_PARAM_BUFFER_SIZE) bsize = *(const size_t*)extra[i + 1];
      else return hipErrorInvalidValue;
    }
    if (!buf && kd.param_bytes) return hipErrorInvalidValue;
    params.assign(kd.param_bytes, 0);
    if (buf) memcpy(params.data(), buf, std::min<size_t>(bsize ? bsize : kd.param_bytes, kd.param_bytes));
  } else if (kd.param_bytes) {
    return hipErrorInvalidValue;
  }

  eng::LaunchConfig cfg;
  cfg.grid = {grid.x, grid.y, grid.z};
  cfg.block = {block.x, block.y, block.z};
  cfg.dynamic_shared_bytes = (uint32_t)shmem;
  cfg.params = params.empty() ? nullptr : params.data();
  cfg.device_index = d->global_index;
  cfg.sm_count = g.compute_units;
  static std::atomic<uint64_t> gridid{1};
  cfg.gridid = gridid.fetch_add(1);

  GE_TRACE(GE_HIP, "lancement %s grille=(%u,%u,%u) bloc=(%u,%u,%u) smem=%zu appareil=%d", f->name.c_str(), grid.x,
           grid.y, grid.z, block.x, block.y, block.z, shmem, dev);
  uint64_t t0 = shm::now_ns();
  eng::LaunchResult r = eng::launch(*k, cfg);
  uint64_t t1 = shm::now_ns();
  report_launch(dev, t0, t1);
  if (!r.ok()) {
    GE_ERROR(GE_HIP, "échec du noyau « %s » : %s", f->name.c_str(), r.message.c_str());
    hipError_t e = map_status(r.status);
    set_pending_error(dev, e);
    return e;
  }
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// Occupation
// ---------------------------------------------------------------------------
hipError_t occupancy_blocks(ihipModuleSymbol_t* f, int block_size, size_t dyn_shared, int* blocks) {
  if (!blocks || block_size <= 0) return hipErrorInvalidValue;
  if (hipError_t e = check_init()) return e;
  int dev = current_device();
  const eng::KernelDesc* kd = nullptr;
  if (hipError_t e = kernel_desc_for(f, dev, &kd)) return e;
  const Device* d = device(dev);
  const GpuProfile& g = *d->prof;
  if (block_size > g.max_threads_per_block || (kd->max_threads && (unsigned)block_size > kd->max_threads)) {
    *blocks = 0;
    return hipSuccess;
  }
  int wave = d->warp_size;
  int waves_per_block = (block_size + wave - 1) / wave;
  int max_waves = g.max_threads_per_cu / wave;
  int n = std::min(g.max_blocks_per_cu, max_waves / std::max(1, waves_per_block));
  uint64_t smem = (uint64_t)kd->static_shared_bytes + dyn_shared;
  if (smem > 0) n = std::min<int64_t>(n, g.shared_mem_per_cu / smem);
  *blocks = std::max(0, n);
  return hipSuccess;
}

hipError_t occupancy_potential(ihipModuleSymbol_t* f, size_t dyn_shared, int block_limit, int* grid, int* block) {
  if (!grid || !block) return hipErrorInvalidValue;
  if (hipError_t e = check_init()) return e;
  int dev = current_device();
  const eng::KernelDesc* kd = nullptr;
  if (hipError_t e = kernel_desc_for(f, dev, &kd)) return e;
  const Device* d = device(dev);
  int wave = d->warp_size;
  int maxb = d->prof->max_threads_per_block;
  if (block_limit > 0) maxb = std::min(maxb, block_limit);
  if (kd->max_threads) maxb = std::min<int>(maxb, (int)kd->max_threads);
  int best_bs = 0, best_blocks = 0;
  long best_active = -1;
  for (int bs = maxb; bs > 0; bs -= (bs % wave ? bs % wave : wave)) {
    int nb = 0;
    occupancy_blocks(f, bs, dyn_shared, &nb);
    long active = (long)nb * bs;
    if (active > best_active) {
      best_active = active;
      best_bs = bs;
      best_blocks = nb;
    }
  }
  *block = best_bs;
  *grid = best_blocks * d->prof->compute_units;
  return hipSuccess;
}

}  // namespace gpuemu::hip

// ===========================================================================
// Enregistrement par le code hôte généré par clang (-x hip)
// ===========================================================================
GPUEMU_EXPORT void** __hipRegisterFatBinary(const void* data) {
  auto* fb = new FatBin();
  const Wrapper* w = (const Wrapper*)data;
  char origin[64];
  snprintf(origin, sizeof origin, "binaire embarqué %p", data);
  if (!w || (w->magic != kHipFatMagic && w->magic != kCudaFatMagic)) {
    fb->co = std::make_shared<CodeObject>();
    fb->co->origin = origin;
    fb->co->status = hipErrorInvalidImage;
    fb->co->status_msg = "enveloppe de binaire HIP invalide (magic attendu 0x48495046)";
  } else {
    fb->co = parse_image(w->binary, 0, origin);
  }
  if (fb->co->status != hipSuccess) GE_WARN(GE_HIP, "%s", fb->co->status_msg.c_str());
  return (void**)fb;
}

GPUEMU_EXPORT void __hipUnregisterFatBinary(void** modules) {
  // Appelé à la sortie du programme : on conserve les structures (d'autres
  // destructeurs peuvent encore lancer des opérations), rien à libérer.
  (void)modules;
}

GPUEMU_EXPORT void __hipRegisterFunction(void** modules, const void* hostFunction, char* deviceFunction,
                                         const char* deviceName, unsigned int threadLimit, void* tid, void* bid,
                                         dim3* blockDim, dim3* gridDim, int* wSize) {
  if (!modules || !hostFunction) return;
  auto* fb = (FatBin*)modules;
  auto* f = new ihipModuleSymbol_t();
  f->co = fb->co;
  f->name = deviceName ? deviceName : (deviceFunction ? deviceFunction : "");
  f->host_handle = hostFunction;
  Registry& r = reg();
  std::lock_guard<std::mutex> lk(r.mu);
  auto it = r.funcs.find(hostFunction);
  if (it == r.funcs.end() || it->second->co->status != hipSuccess) r.funcs[hostFunction] = f;
  GE_TRACE(GE_HIP, "noyau enregistré : %s (%p)", f->name.c_str(), hostFunction);
}

GPUEMU_EXPORT void __hipRegisterVar(void** modules, void* var, char* hostVar, char* deviceVar, int ext, size_t size,
                                    int constant, int global) {
  if (!modules || !var) return;
  auto* fb = (FatBin*)modules;
  VarInfo v;
  v.co = fb->co;
  v.name = deviceVar ? deviceVar : (hostVar ? hostVar : "");
  v.size = size;
  Registry& r = reg();
  std::lock_guard<std::mutex> lk(r.mu);
  r.vars[(uintptr_t)var] = v;
}

GPUEMU_EXPORT void __hipRegisterManagedVar(void* hipModule, void** pointer, void* init_value, const char* name,
                                           size_t size, unsigned align) {
  if (!hipModule || !pointer || !name) return;
  auto* fb = (FatBin*)hipModule;
  // La variable gérée est la variable globale du module chargé pour l'appareil 0 :
  // le code hôte y accède via *pointer, les noyaux via son symbole PTX.
  void* p = nullptr;
  std::shared_ptr<eng::Module> m;
  size_t sz = 0;
  if (device_count() > 0 && fb->co->module_for(0, &m) == hipSuccess && eng::module_get_global(*m, name, &p, &sz)) {
    if (init_value) memcpy(p, init_value, std::min(size, sz));
  } else {
    GE_WARN(GE_HIP, "variable __managed__ « %s » : module indisponible, mémoire hôte isolée utilisée", name);
    p = calloc(1, std::max<size_t>(size, 1));
    if (p && init_value) memcpy(p, init_value, size);
  }
  *pointer = p;
}

GPUEMU_EXPORT void __hipRegisterSurface(void** modules, void* var, char* hostVar, char* deviceVar, int type, int ext) {
  GE_WARN(GE_HIP, "surfaces non émulées (%s)", deviceVar ? deviceVar : "?");
}
GPUEMU_EXPORT void __hipRegisterTexture(void** modules, void* var, char* hostVar, char* deviceVar, int type, int norm,
                                        int ext) {
  GE_WARN(GE_HIP, "textures non émulées (%s)", deviceVar ? deviceVar : "?");
}

// --- Configuration d'appel (<<< >>>) -------------------------------------------------
namespace {
struct CallConfig {
  dim3 grid, block;
  size_t shmem = 0;
  hipStream_t stream = nullptr;
};
thread_local gpuemu::TlsBox<std::vector<CallConfig>> t_configs_box;
thread_local gpuemu::TlsBox<std::vector<uint8_t>> t_setup_args_box;
#define t_configs (t_configs_box.get())
#define t_setup_args (t_setup_args_box.get())
}  // namespace

GPUEMU_EXPORT hipError_t __hipPushCallConfiguration(dim3 gridDim, dim3 blockDim, size_t sharedMem, hipStream_t stream) {
  t_configs.push_back({gridDim, blockDim, sharedMem, stream});
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t __hipPopCallConfiguration(dim3* gridDim, dim3* blockDim, size_t* sharedMem,
                                                   hipStream_t* stream) {
  if (t_configs.empty()) return ret(hipErrorMissingConfiguration);
  CallConfig c = t_configs.back();
  t_configs.pop_back();
  if (gridDim) *gridDim = c.grid;
  if (blockDim) *blockDim = c.block;
  if (sharedMem) *sharedMem = c.shmem;
  if (stream) *stream = c.stream;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipConfigureCall(dim3 gridDim, dim3 blockDim, size_t sharedMem, hipStream_t stream) {
  t_setup_args.clear();
  return __hipPushCallConfiguration(gridDim, blockDim, sharedMem, stream);
}
GPUEMU_EXPORT hipError_t hipSetupArgument(const void* arg, size_t size, size_t offset) {
  if (!arg && size) return ret(hipErrorInvalidValue);
  if (t_setup_args.size() < offset + size) t_setup_args.resize(offset + size);
  if (size) memcpy(t_setup_args.data() + offset, arg, size);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipLaunchByPtr(const void* func) {
  CallConfig c;
  if (t_configs.empty()) return ret(hipErrorMissingConfiguration);
  c = t_configs.back();
  t_configs.pop_back();
  ihipModuleSymbol_t* f = lookup_host_function(func);
  if (!f) return ret(hipErrorInvalidDeviceFunction);
  size_t sz = t_setup_args.size();
  void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, t_setup_args.data(), HIP_LAUNCH_PARAM_BUFFER_SIZE, &sz,
                   HIP_LAUNCH_PARAM_END};
  hipError_t e = launch(f, c.grid, c.block, c.shmem, c.stream, nullptr, extra);
  t_setup_args.clear();
  return ret(e);
}

// --- Lancements ---------------------------------------------------------------------
static hipError_t launch_host(const void* fn, dim3 grid, dim3 block, void** args, size_t shmem, hipStream_t stream) {
  if (hipError_t e = check_init()) return e;
  ihipModuleSymbol_t* f = lookup_host_function(fn);
  if (!f) {
    GE_ERROR(GE_HIP, "hipLaunchKernel : fonction %p non enregistrée (noyau inconnu)", fn);
    return hipErrorInvalidDeviceFunction;
  }
  return launch(f, grid, block, shmem, stream, args, nullptr);
}

GPUEMU_EXPORT hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks, void** args,
                                         size_t sharedMemBytes, hipStream_t stream) {
  return ret(launch_host(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream));
}
GPUEMU_EXPORT hipError_t hipLaunchCooperativeKernel(const void* f, dim3 gridDim, dim3 blockDim, void** kernelParams,
                                                    unsigned int sharedMemBytes, hipStream_t stream) {
  return ret(launch_host(f, gridDim, blockDim, kernelParams, sharedMemBytes, stream));
}
static hipError_t multi_launch(hipLaunchParams* lp, int n, unsigned flags) {
  if (!lp || n <= 0) return hipErrorInvalidValue;
  for (int i = 0; i < n; i++) {
    int dev = 0;
    if (hipError_t e = resolve_stream(lp[i].stream, &dev)) return e;
    int saved = current_device();
    set_current_device(dev);
    hipError_t e = launch_host(lp[i].func, lp[i].gridDim, lp[i].blockDim, lp[i].args, lp[i].sharedMem, lp[i].stream);
    set_current_device(saved);
    if (e) return e;
  }
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipLaunchCooperativeKernelMultiDevice(hipLaunchParams* lp, int n, unsigned int flags) {
  return ret(multi_launch(lp, n, flags));
}
GPUEMU_EXPORT hipError_t hipExtLaunchMultiKernelMultiDevice(hipLaunchParams* lp, int n, unsigned int flags) {
  return ret(multi_launch(lp, n, flags));
}
GPUEMU_EXPORT hipError_t hipExtLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks, void** args,
                                            size_t sharedMemBytes, hipStream_t stream, hipEvent_t startEvent,
                                            hipEvent_t stopEvent, int flags) {
  int dev = 0;
  if (hipError_t e = resolve_stream(stream, &dev)) return ret(e);
  if (startEvent && !valid_event(startEvent)) return ret(hipErrorInvalidHandle);
  if (stopEvent && !valid_event(stopEvent)) return ret(hipErrorInvalidHandle);
  if (startEvent) record_event(startEvent, dev);
  hipError_t e = launch_host(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream);
  if (stopEvent) record_event(stopEvent, dev);
  return ret(e);
}
GPUEMU_EXPORT hipError_t hipLaunchKernelExC(const hipLaunchConfig_t* config, const void* fPtr, void** args) {
  if (!config) return ret(hipErrorInvalidValue);
  return ret(launch_host(fPtr, config->gridDim, config->blockDim, args, config->dynamicSmemBytes, config->stream));
}
GPUEMU_EXPORT hipError_t hipDrvLaunchKernelEx(const HIP_LAUNCH_CONFIG* c, hipFunction_t f, void** params,
                                              void** extra) {
  if (!c || !f) return ret(hipErrorInvalidValue);
  return ret(launch(f, dim3(c->gridDimX, c->gridDimY, c->gridDimZ), dim3(c->blockDimX, c->blockDimY, c->blockDimZ),
                    c->sharedMemBytes, c->hStream, params, extra));
}

// ===========================================================================
// API module (hipModuleLoad...)
// ===========================================================================
static hipError_t load_module(hipModule_t* module, const void* image, size_t size, const std::string& origin) {
  if (!module || !image) return hipErrorInvalidValue;
  if (hipError_t e = check_init()) return e;
  auto co = parse_image(image, size, origin);
  if (co->status != hipSuccess) {
    GE_ERROR(GE_HIP, "%s", co->status_msg.c_str());
    return co->status;
  }
  // Validation immédiate du PTX (comme un vrai chargement de module)
  std::shared_ptr<eng::Module> m;
  if (hipError_t e = co->module_for(current_device(), &m)) return e;
  auto* mod = new ihipModule_t();
  mod->co = co;
  *module = mod;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipModuleLoad(hipModule_t* module, const char* fname) {
  if (!module || !fname) return ret(hipErrorInvalidValue);
  std::string data;
  if (!read_file(fname, data)) return ret(hipErrorFileNotFound);
  data.push_back('\0');
  return ret(load_module(module, data.data(), data.size() - 1, fname));
}
GPUEMU_EXPORT hipError_t hipModuleLoadData(hipModule_t* module, const void* image) {
  return ret(load_module(module, image, 0, "hipModuleLoadData"));
}
GPUEMU_EXPORT hipError_t hipModuleLoadDataEx(hipModule_t* module, const void* image, unsigned int numOptions,
                                             hipJitOption* options, void** optionValues) {
  return ret(load_module(module, image, 0, "hipModuleLoadDataEx"));
}
GPUEMU_EXPORT hipError_t hipModuleLoadFatBinary(hipModule_t* module, const void* fatbin) {
  return ret(load_module(module, fatbin, 0, "hipModuleLoadFatBinary"));
}
GPUEMU_EXPORT hipError_t hipModuleUnload(hipModule_t module) {
  if (!module) return ret(hipErrorInvalidResourceHandle);
  delete module;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t module, const char* kname) {
  if (!function || !module || !kname) return ret(hipErrorInvalidValue);
  std::lock_guard<std::mutex> lk(module->mu);
  auto it = module->funcs.find(kname);
  if (it != module->funcs.end()) {
    *function = it->second.get();
    return hipSuccess;
  }
  std::shared_ptr<eng::Module> m;
  if (hipError_t e = module->co->module_for(current_device(), &m)) return ret(e);
  if (!eng::module_get_kernel(*m, kname)) return ret(hipErrorNotFound);
  auto f = std::make_unique<ihipModuleSymbol_t>();
  f->co = module->co;
  f->name = kname;
  *function = f.get();
  module->funcs[kname] = std::move(f);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipModuleGetFunctionCount(unsigned int* count, hipModule_t mod) {
  if (!count || !mod) return ret(hipErrorInvalidValue);
  std::shared_ptr<eng::Module> m;
  if (hipError_t e = mod->co->module_for(current_device(), &m)) return ret(e);
  *count = (unsigned)eng::module_kernel_names(*m).size();
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipModuleGetGlobal(hipDeviceptr_t* dptr, size_t* bytes, hipModule_t hmod, const char* name) {
  if (!hmod || !name) return ret(hipErrorInvalidValue);
  std::shared_ptr<eng::Module> m;
  if (hipError_t e = hmod->co->module_for(current_device(), &m)) return ret(e);
  void* p = nullptr;
  size_t sz = 0;
  if (!eng::module_get_global(*m, name, &p, &sz)) return ret(hipErrorNotFound);
  if (dptr) *dptr = p;
  if (bytes) *bytes = sz;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipModuleLaunchKernel(hipFunction_t f, unsigned int gx, unsigned int gy, unsigned int gz,
                                               unsigned int bx, unsigned int by, unsigned int bz,
                                               unsigned int sharedMemBytes, hipStream_t stream, void** kernelParams,
                                               void** extra) {
  if (!f) return ret(hipErrorInvalidResourceHandle);
  return ret(launch(f, dim3(gx, gy, gz), dim3(bx, by, bz), sharedMemBytes, stream, kernelParams,
                    kernelParams ? nullptr : extra));
}
GPUEMU_EXPORT hipError_t hipModuleLaunchCooperativeKernel(hipFunction_t f, unsigned int gx, unsigned int gy,
                                                          unsigned int gz, unsigned int bx, unsigned int by,
                                                          unsigned int bz, unsigned int sharedMemBytes,
                                                          hipStream_t stream, void** kernelParams) {
  return hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, sharedMemBytes, stream, kernelParams, nullptr);
}
GPUEMU_EXPORT hipError_t hipModuleLaunchCooperativeKernelMultiDevice(hipFunctionLaunchParams* lp,
                                                                     unsigned int numDevices, unsigned int flags) {
  if (!lp || numDevices == 0) return ret(hipErrorInvalidValue);
  for (unsigned i = 0; i < numDevices; i++) {
    hipError_t e = hipModuleLaunchKernel(lp[i].function, lp[i].gridDimX, lp[i].gridDimY, lp[i].gridDimZ,
                                         lp[i].blockDimX, lp[i].blockDimY, lp[i].blockDimZ, lp[i].sharedMemBytes,
                                         lp[i].hStream, lp[i].kernelParams, nullptr);
    if (e) return e;
  }
  return hipSuccess;
}

// hipExtModuleLaunchKernel / hipHccModuleLaunchKernel : tailles GLOBALES (threads), pas des blocs.
static hipError_t ext_module_launch(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly,
                                    uint32_t lz, size_t shmem, hipStream_t stream, void** params, void** extra,
                                    hipEvent_t start, hipEvent_t stop) {
  if (!f) return hipErrorInvalidResourceHandle;
  if (lx == 0 || ly == 0 || lz == 0) return hipErrorInvalidConfiguration;
  int dev = 0;
  if (hipError_t e = resolve_stream(stream, &dev)) return e;
  if (start && valid_event(start)) record_event(start, dev);
  hipError_t e = launch(f, dim3((gx + lx - 1) / lx, (gy + ly - 1) / ly, (gz + lz - 1) / lz), dim3(lx, ly, lz), shmem,
                        stream, params, params ? nullptr : extra);
  if (stop && valid_event(stop)) record_event(stop, dev);
  return e;
}
GPUEMU_EXPORT hipError_t hipExtModuleLaunchKernel(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz,
                                                  uint32_t lx, uint32_t ly, uint32_t lz, size_t shmem,
                                                  hipStream_t stream, void** params, void** extra, hipEvent_t start,
                                                  hipEvent_t stop, uint32_t flags) {
  return ret(ext_module_launch(f, gx, gy, gz, lx, ly, lz, shmem, stream, params, extra, start, stop));
}
GPUEMU_EXPORT hipError_t hipHccModuleLaunchKernel(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz,
                                                  uint32_t lx, uint32_t ly, uint32_t lz, size_t shmem,
                                                  hipStream_t stream, void** params, void** extra, hipEvent_t start,
                                                  hipEvent_t stop) {
  return ret(ext_module_launch(f, gx, gy, gz, lx, ly, lz, shmem, stream, params, extra, start, stop));
}
// Variantes C++ (symboles « mangled » exportés par la vraie bibliothèque, même
// signature que les fonctions C : on les définit via une étiquette assembleur).
__attribute__((visibility("default"))) hipError_t gpuemu_cpp_hipExtModuleLaunchKernel(
    hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz, size_t shmem,
    hipStream_t stream, void** params, void** extra, hipEvent_t start, hipEvent_t stop,
    uint32_t flags) __asm__("_Z24hipExtModuleLaunchKernelP18ihipModuleSymbol_tjjjjjjmP12ihipStream_tPPvS4_P11ihipEvent_tS6_j");
hipError_t gpuemu_cpp_hipExtModuleLaunchKernel(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx,
                                               uint32_t ly, uint32_t lz, size_t shmem, hipStream_t stream,
                                               void** params, void** extra, hipEvent_t start, hipEvent_t stop,
                                               uint32_t flags) {
  return ret(ext_module_launch(f, gx, gy, gz, lx, ly, lz, shmem, stream, params, extra, start, stop));
}
__attribute__((visibility("default"))) hipError_t gpuemu_cpp_hipHccModuleLaunchKernel(
    hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly, uint32_t lz, size_t shmem,
    hipStream_t stream, void** params, void** extra, hipEvent_t start,
    hipEvent_t stop) __asm__("_Z24hipHccModuleLaunchKernelP18ihipModuleSymbol_tjjjjjjmP12ihipStream_tPPvS4_P11ihipEvent_tS6_");
hipError_t gpuemu_cpp_hipHccModuleLaunchKernel(hipFunction_t f, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx,
                                               uint32_t ly, uint32_t lz, size_t shmem, hipStream_t stream,
                                               void** params, void** extra, hipEvent_t start, hipEvent_t stop) {
  return ret(ext_module_launch(f, gx, gy, gz, lx, ly, lz, shmem, stream, params, extra, start, stop));
}

// --- Attributs de fonctions ------------------------------------------------------------
static void fill_func_attrs(const ihipModuleSymbol_t* f, const eng::KernelDesc& kd, const Device& d,
                            hipFuncAttributes* a) {
  memset(a, 0, sizeof *a);
  a->binaryVersion = d.gfx_major * 10 + d.gfx_minor;
  a->ptxVersion = a->binaryVersion;
  a->cacheModeCA = 0;
  a->constSizeBytes = 0;
  a->localSizeBytes = kd.local_bytes;
  a->sharedSizeBytes = kd.static_shared_bytes;
  int dyn = (int)d.prof->shared_mem_per_block - (int)kd.static_shared_bytes;
  a->maxDynamicSharedSizeBytes = f->max_dynamic_shared >= 0 ? f->max_dynamic_shared : std::max(0, dyn);
  a->maxThreadsPerBlock = kd.max_threads ? (int)kd.max_threads : d.prof->max_threads_per_block;
  a->numRegs = (int)kd.num_regs;
  a->preferredShmemCarveout = f->preferred_carveout;
}

GPUEMU_EXPORT hipError_t hipFuncGetAttributes(struct hipFuncAttributes* attr, const void* func) {
  if (!attr) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  ihipModuleSymbol_t* f = lookup_host_function(func);
  if (!f) return ret(hipErrorInvalidDeviceFunction);
  const eng::KernelDesc* kd = nullptr;
  if (hipError_t e = kernel_desc_for(f, current_device(), &kd)) return ret(e);
  fill_func_attrs(f, *kd, *device(current_device()), attr);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipFuncGetAttribute(int* value, hipFunction_attribute attrib, hipFunction_t f) {
  if (!value || !f) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  const eng::KernelDesc* kd = nullptr;
  if (hipError_t e = kernel_desc_for(f, current_device(), &kd)) return ret(e);
  hipFuncAttributes a;
  fill_func_attrs(f, *kd, *device(current_device()), &a);
  switch (attrib) {
    case HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *value = a.maxThreadsPerBlock; break;
    case HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *value = (int)a.sharedSizeBytes; break;
    case HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: *value = (int)a.constSizeBytes; break;
    case HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: *value = (int)a.localSizeBytes; break;
    case HIP_FUNC_ATTRIBUTE_NUM_REGS: *value = a.numRegs; break;
    case HIP_FUNC_ATTRIBUTE_PTX_VERSION: *value = a.ptxVersion; break;
    case HIP_FUNC_ATTRIBUTE_BINARY_VERSION: *value = a.binaryVersion; break;
    case HIP_FUNC_ATTRIBUTE_CACHE_MODE_CA: *value = a.cacheModeCA; break;
    case HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *value = a.maxDynamicSharedSizeBytes; break;
    case HIP_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: *value = a.preferredShmemCarveout; break;
    default: return ret(hipErrorInvalidValue);
  }
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipFuncSetAttribute(const void* func, hipFuncAttribute attr, int value) {
  ihipModuleSymbol_t* f = lookup_host_function(func);
  if (!f) return ret(hipErrorInvalidDeviceFunction);
  switch (attr) {
    case hipFuncAttributeMaxDynamicSharedMemorySize: {
      const Device* d = device(current_device());
      if (value < 0 || (d && (unsigned)value > d->prof->shared_mem_per_block_optin)) return ret(hipErrorInvalidValue);
      f->max_dynamic_shared = value;
      return hipSuccess;
    }
    case hipFuncAttributePreferredSharedMemoryCarveout:
      if (value < -1 || value > 100) return ret(hipErrorInvalidValue);
      f->preferred_carveout = value;
      return hipSuccess;
    default: return ret(hipErrorInvalidValue);
  }
}
GPUEMU_EXPORT hipError_t hipFuncSetCacheConfig(const void* func, hipFuncCache_t config) {
  return lookup_host_function(func) ? hipSuccess : ret(hipErrorInvalidDeviceFunction);
}
GPUEMU_EXPORT hipError_t hipFuncSetSharedMemConfig(const void* func, hipSharedMemConfig config) {
  return lookup_host_function(func) ? hipSuccess : ret(hipErrorInvalidDeviceFunction);
}
GPUEMU_EXPORT hipError_t hipGetFuncBySymbol(hipFunction_t* functionPtr, const void* symbolPtr) {
  if (!functionPtr) return ret(hipErrorInvalidValue);
  ihipModuleSymbol_t* f = lookup_host_function(symbolPtr);
  if (!f) return ret(hipErrorInvalidDeviceFunction);
  *functionPtr = f;
  return hipSuccess;
}
GPUEMU_EXPORT const char* hipKernelNameRef(const hipFunction_t f) { return f ? f->name.c_str() : nullptr; }
GPUEMU_EXPORT const char* hipKernelNameRefByPtr(const void* hostFunction, hipStream_t stream) {
  ihipModuleSymbol_t* f = lookup_host_function(hostFunction);
  return f ? f->name.c_str() : nullptr;
}

// --- Occupation (API publique) -----------------------------------------------------------
GPUEMU_EXPORT hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, const void* f, int blockSize,
                                                                      size_t dyn) {
  ihipModuleSymbol_t* s = lookup_host_function(f);
  if (!s) return ret(hipErrorInvalidDeviceFunction);
  return ret(occupancy_blocks(s, blockSize, dyn, numBlocks));
}
GPUEMU_EXPORT hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, const void* f,
                                                                               int blockSize, size_t dyn,
                                                                               unsigned int flags) {
  return hipOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, f, blockSize, dyn);
}
GPUEMU_EXPORT hipError_t hipOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, const void* f, size_t dyn,
                                                           int limit) {
  ihipModuleSymbol_t* s = lookup_host_function(f);
  if (!s) return ret(hipErrorInvalidDeviceFunction);
  return ret(occupancy_potential(s, dyn, limit, gridSize, blockSize));
}
GPUEMU_EXPORT hipError_t hipModuleOccupancyMaxPotentialBlockSize(int* gridSize, int* blockSize, hipFunction_t f,
                                                                 size_t dyn, int limit) {
  if (!f) return ret(hipErrorInvalidResourceHandle);
  return ret(occupancy_potential(f, dyn, limit, gridSize, blockSize));
}
GPUEMU_EXPORT hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(int* gridSize, int* blockSize,
                                                                          hipFunction_t f, size_t dyn, int limit,
                                                                          unsigned int flags) {
  return hipModuleOccupancyMaxPotentialBlockSize(gridSize, blockSize, f, dyn, limit);
}
GPUEMU_EXPORT hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, hipFunction_t f,
                                                                            int blockSize, size_t dyn) {
  if (!f) return ret(hipErrorInvalidResourceHandle);
  return ret(occupancy_blocks(f, blockSize, dyn, numBlocks));
}
GPUEMU_EXPORT hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* numBlocks, hipFunction_t f,
                                                                                     int blockSize, size_t dyn,
                                                                                     unsigned int flags) {
  return hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, f, blockSize, dyn);
}
