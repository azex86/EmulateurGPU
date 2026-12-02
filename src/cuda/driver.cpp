// gpuemu — libcuda.so.1 émulée : API « driver » CUDA
//
// La mémoire « device » est de la mémoire hôte (adressage virtuel unifié) : un
// CUdeviceptr est directement utilisable par le CPU. Les noyaux PTX sont
// exécutés par le moteur gpuemu::ptx ; l'exécution est synchrone (les flux et
// événements respectent donc trivialement l'ordre CUDA).
#include <dlfcn.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "cuda.h"
#include "fatbin.h"
#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "gpuemu/engine.h"
#include "gpuemu/shared_state.h"

using namespace gpuemu;

#define API GPUEMU_EXPORT

namespace {

constexpr uint32_t kCtxMagic = 0x43545831, kModMagic = 0x4d4f4431, kFunMagic = 0x46554e31, kStrMagic = 0x53545231,
                   kEvtMagic = 0x45565431, kLibMagic = 0x4c494231, kLnkMagic = 0x4c4e4b31, kPoolMagic = 0x504f4f31,
                   kGraphMagic = 0x47525031, kNodeMagic = 0x4e4f4431, kExecMagic = 0x45584531;

struct Ctx;

struct FuncRec {
  uint32_t magic = kFunMagic;
  struct ModRec* mod = nullptr;
  const ptx::Kernel* k = nullptr;
  int max_dyn_smem = 0;
  int carveout = -1;
  CUfunc_cache cache = CU_FUNC_CACHE_PREFER_NONE;
};

struct ModRec {
  uint32_t magic = kModMagic;
  Ctx* ctx = nullptr;
  std::shared_ptr<ptx::Module> m;
  std::map<std::string, std::unique_ptr<FuncRec>> funcs;
  std::mutex mu;
};

struct Ctx {
  uint32_t magic = kCtxMagic;
  int dev = 0;                    // ordinal visible
  const EmuDevice* ed = nullptr;
  unsigned flags = 0;
  bool primary = false;
  bool alive = true;
  uint64_t id = 0;
  std::atomic<int> sticky{CUDA_SUCCESS};
  size_t limits[CU_LIMIT_MAX] = {};
  CUfunc_cache cache = CU_FUNC_CACHE_PREFER_NONE;
  CUsharedconfig shconf = CU_SHARED_MEM_CONFIG_DEFAULT_BANK_SIZE;
};

struct StreamRec {
  uint32_t magic = kStrMagic;
  Ctx* ctx = nullptr;
  unsigned flags = 0;
  int priority = 0;
  uint64_t id = 0;
  uint64_t cap_id = 0;                // capture en cours sur ce flux (0 = aucune)
  std::vector<CUgraphNode> cap_deps;  // dépendances des prochains nœuds capturés
};

struct EventRec {
  uint32_t magic = kEvtMagic;
  unsigned flags = 0;
  bool recorded = false;
  uint64_t t_ns = 0;
  uint64_t cap_id = 0;                // enregistré pendant une capture : point de jonction entre flux
  std::vector<CUgraphNode> cap_deps;
};

struct LibRec {
  uint32_t magic = kLibMagic;
  ModRec* mod = nullptr;
};

struct LinkRec {
  uint32_t magic = kLnkMagic;
  std::string ptx;
  std::string out;
  char* info_log = nullptr;
  size_t info_size = 0;
  char* err_log = nullptr;
  size_t err_size = 0;
};

struct PoolRec {
  uint32_t magic = kPoolMagic;
  int dev = 0;
  uint64_t release_threshold = 0;
  uint64_t used = 0, high = 0;
};

enum class AllocKind { Device, Host, Managed, Registered, Vmm };
struct AllocRec {
  size_t size = 0;
  int dev = 0;           // ordinal visible
  AllocKind kind = AllocKind::Device;
  bool mmapped = false;
  unsigned flags = 0;
  Ctx* ctx = nullptr;
};

struct VmmHandle {
  size_t size = 0;
  int dev = 0;
  void* backing = nullptr;  // mémoire réelle (mmap) mappée lors de cuMemMap
};

// ---------------------------------------------------------------------------
// État global
// ---------------------------------------------------------------------------
struct Driver {
  std::mutex mu;
  bool inited = false;
  std::vector<const EmuDevice*> devs;   // appareils visibles (après CUDA_VISIBLE_DEVICES)
  std::vector<Ctx*> primary;            // contexte primaire par appareil
  std::vector<int> primary_refs;
  std::vector<unsigned> primary_flags;
  std::vector<uint64_t> used;           // mémoire allouée par appareil
  std::map<uintptr_t, AllocRec> allocs; // par adresse de début
  std::unordered_map<uint64_t, VmmHandle> vmm;
  uint64_t next_vmm = 1;
  std::set<void*> live;                 // objets valides (contexte, module...)
  std::atomic<uint64_t> next_id{1};
  std::vector<PoolRec*> pools;
};

Driver& D() {
  static Driver* d = new Driver();
  return *d;
}

thread_local TlsBox<std::vector<Ctx*>> t_ctx_box;
#define t_ctx_stack (t_ctx_box.get())

uint64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

std::vector<const EmuDevice*> compute_visible() {
  auto all = emu_devices_of(Vendor::NVIDIA);
  const char* env = getenv("CUDA_VISIBLE_DEVICES");
  if (!env) return all;
  std::vector<const EmuDevice*> out;
  std::string s = env;
  size_t pos = 0;
  while (pos <= s.size()) {
    size_t e = s.find(',', pos);
    if (e == std::string::npos) e = s.size();
    std::string item = str_trim(s.substr(pos, e - pos));
    pos = e + 1;
    if (item.empty()) break;
    const EmuDevice* found = nullptr;
    if (item.rfind("GPU-", 0) == 0 || item.rfind("gpu-", 0) == 0) {
      for (auto* d : all)
        if (d->uuid_str.compare(0, item.size(), item) == 0) found = d;
    } else {
      char* endp = nullptr;
      long idx = strtol(item.c_str(), &endp, 10);
      if (endp && *endp == 0 && idx >= 0 && idx < (long)all.size()) found = all[(size_t)idx];
    }
    if (!found) break;  // comme CUDA : la liste s'arrête au premier élément invalide
    if (std::find(out.begin(), out.end(), found) == out.end()) out.push_back(found);
    if (e >= s.size()) break;
  }
  return out;
}

bool ensure_init() {
  Driver& d = D();
  std::lock_guard<std::mutex> lk(d.mu);
  if (d.inited) return true;
  d.devs = compute_visible();
  d.primary.assign(d.devs.size(), nullptr);
  d.primary_refs.assign(d.devs.size(), 0);
  d.primary_flags.assign(d.devs.size(), 0);
  d.used.assign(d.devs.size(), 0);
  d.inited = true;
  if (const char* t = getenv("GPUEMU_THREADS")) ptx::set_worker_threads(atoi(t));
  else if (emu_config().worker_threads > 0) ptx::set_worker_threads(emu_config().worker_threads);
  return true;
}

#define CHECK_INIT()                                  \
  do {                                                \
    if (!D().inited) return CUDA_ERROR_NOT_INITIALIZED; \
  } while (0)

bool valid_dev(CUdevice dev) { return dev >= 0 && (size_t)dev < D().devs.size(); }
const GpuProfile& prof(CUdevice dev) { return *D().devs[(size_t)dev]->profile; }

bool is_live(void* p) {
  std::lock_guard<std::mutex> lk(D().mu);
  return D().live.count(p) != 0;
}
void add_live(void* p) {
  std::lock_guard<std::mutex> lk(D().mu);
  D().live.insert(p);
}
void del_live(void* p) {
  std::lock_guard<std::mutex> lk(D().mu);
  D().live.erase(p);
}

Ctx* current_ctx() { return t_ctx_stack.empty() ? nullptr : t_ctx_stack.back(); }

Ctx* make_ctx(int dev, unsigned flags, bool primary) {
  auto* c = new Ctx();
  c->dev = dev;
  c->ed = D().devs[(size_t)dev];
  c->flags = flags;
  c->primary = primary;
  c->id = D().next_id++;
  c->limits[CU_LIMIT_STACK_SIZE] = 1024;
  c->limits[CU_LIMIT_PRINTF_FIFO_SIZE] = 1 << 20;
  c->limits[CU_LIMIT_MALLOC_HEAP_SIZE] = 8 << 20;
  c->limits[CU_LIMIT_DEV_RUNTIME_SYNC_DEPTH] = 2;
  c->limits[CU_LIMIT_DEV_RUNTIME_PENDING_LAUNCH_COUNT] = 2048;
  c->limits[CU_LIMIT_MAX_L2_FETCH_GRANULARITY] = 64;
  add_live(c);
  return c;
}

uint64_t mem_reserved(int dev) {
  uint64_t v = D().devs[(size_t)dev]->vram_bytes;
  return std::min<uint64_t>(v / 48, 448ull << 20);  // réserve du pilote (contexte, pages, ...)
}

// ---------------------------------------------------------------------------
// Allocation de la mémoire « device »
// ---------------------------------------------------------------------------
void* raw_alloc(size_t size, bool& mmapped) {
  size_t sz = std::max<size_t>(size, 1);
  if (sz >= (256u << 10)) {
    size_t r = (sz + 4095) & ~(size_t)4095;
    void* p = mmap(nullptr, r, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    mmapped = true;
    return p;
  }
  mmapped = false;
  void* p = aligned_alloc(256, (sz + 255) & ~(size_t)255);
  if (p) memset(p, 0, sz);
  return p;
}

void raw_free(void* p, size_t size, bool mmapped) {
  if (mmapped) munmap(p, (std::max<size_t>(size, 1) + 4095) & ~(size_t)4095);
  else free(p);
}

ptx::MemKind mem_kind(AllocKind k) {
  switch (k) {
    case AllocKind::Device: return ptx::MemKind::Device;
    case AllocKind::Host: return ptx::MemKind::Host;
    case AllocKind::Managed: return ptx::MemKind::Managed;
    case AllocKind::Registered: return ptx::MemKind::Registered;
    case AllocKind::Vmm: return ptx::MemKind::Mapped;
  }
  return ptx::MemKind::Device;
}

CUresult dev_alloc(int dev, size_t size, AllocKind kind, unsigned flags, void** out) {
  Driver& d = D();
  if (size == 0) return CUDA_ERROR_INVALID_VALUE;
  bool counts = kind == AllocKind::Device || kind == AllocKind::Managed;
  if (counts) {
    std::lock_guard<std::mutex> lk(d.mu);
    uint64_t cap = d.devs[(size_t)dev]->vram_bytes - mem_reserved(dev);
    if (d.used[(size_t)dev] + size > cap) return CUDA_ERROR_OUT_OF_MEMORY;
    d.used[(size_t)dev] += size;
  }
  bool mm = false;
  void* p = raw_alloc(size, mm);
  if (!p) {
    if (counts) {
      std::lock_guard<std::mutex> lk(d.mu);
      d.used[(size_t)dev] -= size;
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  {
    std::lock_guard<std::mutex> lk(d.mu);
    AllocRec r;
    r.size = size;
    r.dev = dev;
    r.kind = kind;
    r.mmapped = mm;
    r.flags = flags;
    r.ctx = current_ctx();
    d.allocs[(uintptr_t)p] = r;
  }
  if (counts) shm::add_mem(d.devs[(size_t)dev]->index, (int64_t)size);
  ptx::mem_register(p, size, mem_kind(kind));
  *out = p;
  return CUDA_SUCCESS;
}

CUresult dev_free(void* p, AllocKind expect1, AllocKind expect2) {
  Driver& d = D();
  AllocRec r;
  {
    std::lock_guard<std::mutex> lk(d.mu);
    auto it = d.allocs.find((uintptr_t)p);
    if (it == d.allocs.end() || (it->second.kind != expect1 && it->second.kind != expect2)) return CUDA_ERROR_INVALID_VALUE;
    r = it->second;
    d.allocs.erase(it);
    if (r.kind == AllocKind::Device || r.kind == AllocKind::Managed) d.used[(size_t)r.dev] -= r.size;
  }
  if (r.kind == AllocKind::Device || r.kind == AllocKind::Managed)
    shm::add_mem(d.devs[(size_t)r.dev]->index, -(int64_t)r.size);
  ptx::mem_unregister(p);
  raw_free(p, r.size, r.mmapped);
  return CUDA_SUCCESS;
}

// Recherche l'allocation contenant ptr
bool find_alloc(uintptr_t ptr, uintptr_t* base, AllocRec* rec) {
  Driver& d = D();
  std::lock_guard<std::mutex> lk(d.mu);
  auto it = d.allocs.upper_bound(ptr);
  if (it == d.allocs.begin()) return false;
  --it;
  if (ptr >= it->first && ptr < it->first + std::max<size_t>(it->second.size, 1)) {
    if (base) *base = it->first;
    if (rec) *rec = it->second;
    return true;
  }
  return false;
}

// Contexte courant obligatoire
#define NEED_CTX(c)                                   \
  CHECK_INIT();                                       \
  Ctx* c = current_ctx();                             \
  if (!c) return CUDA_ERROR_INVALID_CONTEXT;          \
  if (!c->alive) return CUDA_ERROR_CONTEXT_IS_DESTROYED

CUresult sticky(Ctx* c) { return c ? (CUresult)c->sticky.load() : CUDA_SUCCESS; }

// ---------------------------------------------------------------------------
// Chargement de modules
// ---------------------------------------------------------------------------
CUresult load_module(Ctx* c, const void* image, ModRec** out, std::string* log) {
  std::vector<cuda::FatbinEntry> entries;
  std::string err;
  if (!cuda::parse_image(image, entries, &err)) {
    if (log) *log = err;
    GE_WARN("cuda", "chargement de module impossible : %s", err.c_str());
    return CUDA_ERROR_INVALID_IMAGE;
  }
  std::string ptxs, why;
  if (!cuda::select_ptx(entries, c->ed->profile->cc_int(), ptxs, &why)) {
    if (log) *log = why;
    GE_WARN("cuda", "%s", why.c_str());
    return CUDA_ERROR_NO_BINARY_FOR_GPU;
  }
  auto m = ptx::load_ptx(ptxs, &err);
  if (!m) {
    if (log) *log = err;
    GE_WARN("cuda", "%s", err.c_str());
    return CUDA_ERROR_INVALID_PTX;
  }
  auto* mr = new ModRec();
  mr->ctx = c;
  mr->m = m;
  add_live(mr);
  *out = mr;
  return CUDA_SUCCESS;
}

void apply_jit_logs(unsigned n, CUjit_option* opts, void** vals, const std::string& info, const std::string& err) {
  for (unsigned i = 0; i < n && opts && vals; i++) {
    if (opts[i] == CU_JIT_INFO_LOG_BUFFER || opts[i] == CU_JIT_ERROR_LOG_BUFFER) {
      char* buf = (char*)vals[i];
      size_t cap = 0;
      for (unsigned j = 0; j < n; j++)
        if ((opts[i] == CU_JIT_INFO_LOG_BUFFER && opts[j] == CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES) ||
            (opts[i] == CU_JIT_ERROR_LOG_BUFFER && opts[j] == CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES))
          cap = (size_t)(uintptr_t)vals[j];
      if (buf && cap) copy_cstr(buf, cap, opts[i] == CU_JIT_INFO_LOG_BUFFER ? info : err);
    }
  }
}

FuncRec* get_func(ModRec* mr, const char* name) {
  std::lock_guard<std::mutex> lk(mr->mu);
  auto it = mr->funcs.find(name);
  if (it != mr->funcs.end()) return it->second.get();
  const ptx::Kernel* k = ptx::module_get_kernel(*mr->m, name);
  if (!k) return nullptr;
  auto f = std::make_unique<FuncRec>();
  f->mod = mr;
  f->k = k;
  const auto& kd = ptx::kernel_desc(*k);
  f->max_dyn_smem = (int)std::max<int64_t>(0, (int64_t)mr->ctx->ed->profile->shared_mem_per_block - kd.static_shared_bytes);
  FuncRec* r = f.get();
  mr->funcs[name] = std::move(f);
  add_live(r);
  return r;
}

// ---------------------------------------------------------------------------
// Lancement
// ---------------------------------------------------------------------------
std::atomic<uint64_t> g_gridid{1};


// ---------------------------------------------------------------------------
// Graphes CUDA et capture de flux
//
// Les flux étant synchrones, un graphe est une liste d'opérations (fermetures) rejouées
// dans un ordre topologique de ses dépendances. Pendant une capture, chaque opération
// émise sur un flux capturé (noyau, copie, memset, fonction hôte...) est enregistrée au
// lieu d'être exécutée ; les flux rejoignent une capture via les événements (fork/join).
// ---------------------------------------------------------------------------
using NodeFn = std::function<CUresult()>;

// Ressources détenues par un graphe et ses exécutables (objets utilisateur)
struct GraphKeep {
  std::vector<std::pair<void (*)(void*), void*>> rel;
  ~GraphKeep() {
    for (auto& r : rel) r.first(r.second);
  }
};

struct GraphRec;
struct NodeRec {
  uint32_t magic = kNodeMagic;
  GraphRec* g = nullptr;
  CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
  NodeFn fn;
  std::vector<NodeRec*> deps;
  std::string desc;
};

struct GraphRec {
  uint32_t magic = kGraphMagic;
  std::vector<std::unique_ptr<NodeRec>> nodes;
  std::shared_ptr<GraphKeep> keep = std::make_shared<GraphKeep>();
};

struct ExecRec {
  uint32_t magic = kExecMagic;
  std::vector<NodeFn> ops;
  std::shared_ptr<GraphKeep> keep;
};

struct CaptureRec {
  uint64_t id = 0;
  GraphRec* g = nullptr;
  StreamRec* origin = nullptr;
  std::vector<StreamRec*> streams;  // flux participants (origine comprise)
  bool owns_graph = true;
  bool invalidated = false;
  CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_GLOBAL;
};

std::mutex g_cap_mu;
std::map<uint64_t, CaptureRec*> g_captures;
uint64_t g_next_capture = 1;
std::atomic<int> g_ncaptures{0};  // captures actives (test rapide pour le crochet PyTorch)

GraphRec* graph_ref(CUgraph g) {
  auto* r = (GraphRec*)g;
  return (r && is_live(r) && r->magic == kGraphMagic) ? r : nullptr;
}
NodeRec* node_ref(CUgraphNode n) {
  auto* r = (NodeRec*)n;
  return (r && is_live(r) && r->magic == kNodeMagic) ? r : nullptr;
}

GraphRec* new_graph() {
  auto* g = new GraphRec();
  add_live(g);
  return g;
}
void delete_graph(GraphRec* g) {
  for (auto& n : g->nodes) del_live(n.get());
  del_live(g);
  delete g;
}

NodeRec* add_node(GraphRec* g, CUgraphNodeType type, NodeFn fn, const std::vector<NodeRec*>& deps, std::string desc) {
  auto n = std::make_unique<NodeRec>();
  n->g = g;
  n->type = type;
  n->fn = std::move(fn);
  n->deps = deps;
  n->desc = std::move(desc);
  NodeRec* p = n.get();
  add_live(p);
  g->nodes.push_back(std::move(n));
  return p;
}

// Capture active sur le flux (nullptr sinon). Le flux par défaut n'est jamais capturé.
CaptureRec* stream_capture(CUstream h) {
  if (!h || h == CU_STREAM_LEGACY || h == CU_STREAM_PER_THREAD || !is_live(h)) return nullptr;
  auto* s = (StreamRec*)h;
  if (s->magic != kStrMagic || !s->cap_id) return nullptr;
  std::lock_guard<std::mutex> lk(g_cap_mu);
  auto it = g_captures.find(s->cap_id);
  return it == g_captures.end() ? nullptr : it->second;
}

// Enregistre l'opération si le flux est en capture (renvoie true), sinon ne fait rien.
bool capture_op(CUstream h, CUgraphNodeType type, NodeFn fn, std::string desc) {
  CaptureRec* c = stream_capture(h);
  if (!c) return false;
  auto* s = (StreamRec*)h;
  std::vector<NodeRec*> deps;
  for (CUgraphNode d : s->cap_deps) deps.push_back((NodeRec*)d);
  NodeRec* n = add_node(c->g, type, std::move(fn), deps, std::move(desc));
  s->cap_deps.assign(1, (CUgraphNode)n);
  return true;
}

// Exécute l'opération immédiatement, ou l'enregistre si le flux est capturé
CUresult stream_op(CUstream h, CUgraphNodeType type, NodeFn fn, const char* desc) {
  if (capture_op(h, type, fn, desc)) return CUDA_SUCCESS;
  return fn();
}

// Ordre d'exécution : tri topologique stable (ordre d'insertion entre nœuds prêts)
bool topo_order(GraphRec* g, std::vector<NodeRec*>& out) {
  std::unordered_map<NodeRec*, size_t> idx;
  for (size_t i = 0; i < g->nodes.size(); i++) idx[g->nodes[i].get()] = i;
  std::vector<int> indeg(g->nodes.size(), 0);
  std::vector<std::vector<size_t>> succ(g->nodes.size());
  for (size_t i = 0; i < g->nodes.size(); i++)
    for (NodeRec* d : g->nodes[i]->deps) {
      auto it = idx.find(d);
      if (it == idx.end()) continue;
      indeg[i]++;
      succ[it->second].push_back(i);
    }
  std::set<size_t> ready;
  for (size_t i = 0; i < indeg.size(); i++)
    if (!indeg[i]) ready.insert(i);
  while (!ready.empty()) {
    size_t i = *ready.begin();
    ready.erase(ready.begin());
    out.push_back(g->nodes[i].get());
    for (size_t j : succ[i])
      if (--indeg[j] == 0) ready.insert(j);
  }
  return out.size() == g->nodes.size();  // faux : cycle
}

CUresult run_ops(const std::vector<NodeFn>& ops) {
  for (const auto& op : ops) {
    CUresult r = op();
    if (r != CUDA_SUCCESS) return r;
  }
  return CUDA_SUCCESS;
}

// Instanciation : copie des opérations (le graphe peut ensuite être modifié ou détruit)
CUresult instantiate(GraphRec* g, ExecRec** out) {
  std::vector<NodeRec*> order;
  if (!topo_order(g, order)) return CUDA_ERROR_INVALID_VALUE;
  auto* e = new ExecRec();
  for (NodeRec* n : order)
    if (n->fn) e->ops.push_back(n->fn);
  e->keep = g->keep;
  add_live(e);
  *out = e;
  return CUDA_SUCCESS;
}

const char* node_type_name(CUgraphNodeType t) {
  switch (t) {
    case CU_GRAPH_NODE_TYPE_KERNEL: return "KERNEL";
    case CU_GRAPH_NODE_TYPE_MEMCPY: return "MEMCPY";
    case CU_GRAPH_NODE_TYPE_MEMSET: return "MEMSET";
    case CU_GRAPH_NODE_TYPE_HOST: return "HOST";
    case CU_GRAPH_NODE_TYPE_GRAPH: return "GRAPH";
    case CU_GRAPH_NODE_TYPE_EMPTY: return "EMPTY";
    default: return "OTHER";
  }
}

CUresult map_launch(const ptx::LaunchResult& r, Ctx* c) {
  CUresult e;
  switch (r.status) {
    case ptx::LaunchStatus::Ok: return CUDA_SUCCESS;
    case ptx::LaunchStatus::InvalidConfig: e = CUDA_ERROR_INVALID_VALUE; break;
    case ptx::LaunchStatus::OutOfResources: e = CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES; break;
    case ptx::LaunchStatus::IllegalAddress: e = CUDA_ERROR_ILLEGAL_ADDRESS; break;
    case ptx::LaunchStatus::MisalignedAddress: e = CUDA_ERROR_MISALIGNED_ADDRESS; break;
    case ptx::LaunchStatus::IllegalInstruction: e = CUDA_ERROR_ILLEGAL_INSTRUCTION; break;
    case ptx::LaunchStatus::AssertFailed: e = CUDA_ERROR_ASSERT; break;
    case ptx::LaunchStatus::Trap: e = CUDA_ERROR_LAUNCH_FAILED; break;
    case ptx::LaunchStatus::Deadlock: e = CUDA_ERROR_LAUNCH_TIMEOUT; break;
    case ptx::LaunchStatus::Unsupported: e = CUDA_ERROR_NOT_SUPPORTED; break;
    default: e = CUDA_ERROR_LAUNCH_FAILED;
  }
  GE_WARN("cuda", "échec d'exécution du noyau : %s", r.message.c_str());
  // Les erreurs d'exécution corrompent le contexte (comme sur un vrai GPU)
  if (e != CUDA_ERROR_INVALID_VALUE && e != CUDA_ERROR_NOT_SUPPORTED && e != CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES && c)
    c->sticky.store(e);
  return e;
}

// Validation d'un lancement et copie de ses paramètres : *out exécute le noyau (immédiatement ou au rejeu d'un graphe)
CUresult prepare_launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned shmem, void** params, void** extra, NodeFn* out) {
  CHECK_INIT();
  auto* fr = (FuncRec*)f;
  if (!fr || !is_live(fr) || fr->magic != kFunMagic) return CUDA_ERROR_INVALID_HANDLE;
  Ctx* c = fr->mod->ctx;
  if (!c->alive) return CUDA_ERROR_CONTEXT_IS_DESTROYED;
  if (CUresult s = sticky(c)) return s;
  const GpuProfile& p = *c->ed->profile;
  const auto& kd = ptx::kernel_desc(*fr->k);
  uint64_t nthr = (uint64_t)bx * by * bz;
  if (!gx || !gy || !gz || !bx || !by || !bz) return CUDA_ERROR_INVALID_VALUE;
  if (bx > (unsigned)p.max_block_dim[0] || by > (unsigned)p.max_block_dim[1] || bz > (unsigned)p.max_block_dim[2] ||
      nthr > (uint64_t)p.max_threads_per_block)
    return CUDA_ERROR_INVALID_VALUE;
  if (kd.max_threads && nthr > kd.max_threads) return CUDA_ERROR_INVALID_VALUE;
  if (gx > (uint64_t)p.max_grid_dim[0] || gy > (uint64_t)p.max_grid_dim[1] || gz > (uint64_t)p.max_grid_dim[2])
    return CUDA_ERROR_INVALID_VALUE;
  if ((int)shmem > fr->max_dyn_smem || kd.static_shared_bytes + shmem > p.shared_mem_per_block_optin) {
    GE_DEBUG("cuda", "mémoire partagée dynamique demandée %u > max %d (cuFuncSetAttribute requis)", shmem, fr->max_dyn_smem);
    return CUDA_ERROR_INVALID_VALUE;
  }
  std::vector<uint8_t> buf;
  if (params) {
    buf = ptx::pack_params(kd, params);
  } else if (extra) {
    void* bp = nullptr;
    size_t bs = 0;
    for (int i = 0; extra[i] != CU_LAUNCH_PARAM_END; i += 2) {
      if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) bp = extra[i + 1];
      else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE) bs = *(size_t*)extra[i + 1];
      else return CUDA_ERROR_INVALID_VALUE;
    }
    buf.assign(std::max<size_t>(kd.param_bytes, 1), 0);
    if (bp) memcpy(buf.data(), bp, std::min<size_t>(bs, buf.size()));
  } else if (kd.param_bytes) {
    return CUDA_ERROR_INVALID_VALUE;
  } else {
    buf.assign(1, 0);
  }
  ptx::LaunchConfig cfg;
  cfg.grid = {gx, gy, gz};
  cfg.block = {bx, by, bz};
  cfg.dynamic_shared_bytes = shmem;
  cfg.device_index = c->ed->index;
  cfg.sm_count = p.compute_units;
  auto pbuf = std::make_shared<std::vector<uint8_t>>(std::move(buf));
  // Exécution (immédiate, ou à chaque rejeu du graphe si le flux est capturé)
  NodeFn run = [fr, c, cfg, pbuf]() mutable {
    if (CUresult s = sticky(c)) return s;
    cfg.params = pbuf->data();
    cfg.gridid = g_gridid++;
    uint64_t t0 = shm::now_ns();
    ptx::LaunchResult r = ptx::launch(*fr->k, cfg);
    uint64_t t1 = shm::now_ns();
    shm::report_kernel(c->ed->index, t0, t1);
    GE_TRACE("cuda", "noyau %s <<<(%u,%u,%u),(%u,%u,%u),%u>>> : %.3f ms", ptx::kernel_desc(*fr->k).name.c_str(), cfg.grid.x,
             cfg.grid.y, cfg.grid.z, cfg.block.x, cfg.block.y, cfg.block.z, cfg.dynamic_shared_bytes, (t1 - t0) / 1e6);
    return map_launch(r, c);
  };
  *out = std::move(run);
  return CUDA_SUCCESS;
}

CUresult launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                unsigned shmem, CUstream hStream, void** params, void** extra) {
  CHECK_INIT();
  if (hStream && hStream != CU_STREAM_LEGACY && hStream != CU_STREAM_PER_THREAD && !is_live(hStream))
    return CUDA_ERROR_INVALID_HANDLE;
  NodeFn run;
  if (CUresult r = prepare_launch(f, gx, gy, gz, bx, by, bz, shmem, params, extra, &run)) return r;
  if (capture_op(hStream, CU_GRAPH_NODE_TYPE_KERNEL, run, ptx::kernel_desc(*((FuncRec*)f)->k).name)) return CUDA_SUCCESS;
  return run();
}

// ---------------------------------------------------------------------------
// Copies 2D / 3D
// ---------------------------------------------------------------------------
uint8_t* mc_ptr(CUmemorytype t, const void* host, CUdeviceptr dev) {
  if (t == CU_MEMORYTYPE_HOST) return (uint8_t*)host;
  if (t == CU_MEMORYTYPE_DEVICE || t == CU_MEMORYTYPE_UNIFIED) return (uint8_t*)(uintptr_t)dev;
  return nullptr;  // tableaux CUDA (CUarray) non supportés
}

CUresult copy2d(const CUDA_MEMCPY2D* c) {
  if (!c) return CUDA_ERROR_INVALID_VALUE;
  uint8_t* s = mc_ptr(c->srcMemoryType, c->srcHost, c->srcDevice);
  uint8_t* d = mc_ptr(c->dstMemoryType, c->dstHost, c->dstDevice);
  if (!s || !d) return CUDA_ERROR_NOT_SUPPORTED;
  size_t sp = c->srcPitch ? c->srcPitch : c->WidthInBytes, dp = c->dstPitch ? c->dstPitch : c->WidthInBytes;
  for (size_t y = 0; y < c->Height; y++)
    memmove(d + (c->dstY + y) * dp + c->dstXInBytes, s + (c->srcY + y) * sp + c->srcXInBytes, c->WidthInBytes);
  return CUDA_SUCCESS;
}

CUresult copy3d(const CUDA_MEMCPY3D* c) {
  if (!c) return CUDA_ERROR_INVALID_VALUE;
  uint8_t* s = mc_ptr(c->srcMemoryType, c->srcHost, c->srcDevice);
  uint8_t* d = mc_ptr(c->dstMemoryType, c->dstHost, c->dstDevice);
  if (!s || !d) return CUDA_ERROR_NOT_SUPPORTED;
  size_t sp = c->srcPitch ? c->srcPitch : c->WidthInBytes, dp = c->dstPitch ? c->dstPitch : c->WidthInBytes;
  size_t sh = c->srcHeight ? c->srcHeight : c->Height, dh = c->dstHeight ? c->dstHeight : c->Height;
  for (size_t z = 0; z < c->Depth; z++)
    for (size_t y = 0; y < c->Height; y++)
      memmove(d + ((c->dstZ + z) * dh + c->dstY + y) * dp + c->dstXInBytes,
              s + ((c->srcZ + z) * sh + c->srcY + y) * sp + c->srcXInBytes, c->WidthInBytes);
  return CUDA_SUCCESS;
}

template <class T>
void fill(CUdeviceptr dst, T v, size_t n) {
  T* p = (T*)(uintptr_t)dst;
  if (sizeof(T) == 1) memset(p, (int)v, n);
  else std::fill(p, p + n, v);
}

template <class T>
void fill2d(CUdeviceptr dst, size_t pitch, T v, size_t w, size_t h) {
  for (size_t y = 0; y < h; y++) fill<T>(dst + y * pitch, v, w);
}

int occupancy_blocks(FuncRec* fr, int block, size_t dyn) {
  const GpuProfile& p = *fr->mod->ctx->ed->profile;
  const auto& kd = ptx::kernel_desc(*fr->k);
  if (block <= 0 || block > p.max_threads_per_block) return 0;
  int warps = (block + 31) / 32;
  int by_threads = p.max_threads_per_cu / (warps * 32);
  int regs = (int)std::min<uint32_t>(kd.num_regs, 64);  // estimation (le PTX surestime les registres)
  int by_regs = regs ? p.regs_per_cu / std::max(1, regs * warps * 32) : p.max_blocks_per_cu;
  size_t smem = kd.static_shared_bytes + dyn + p.reserved_shared_mem_per_block;
  int by_smem = smem ? (int)(p.shared_mem_per_cu / smem) : p.max_blocks_per_cu;
  return std::max(0, std::min({by_threads, by_regs, by_smem, p.max_blocks_per_cu}));
}

}  // namespace

// ===========================================================================
// API exportée
// ===========================================================================
extern "C" {

// --- Erreurs ---------------------------------------------------------------
static const char* err_name(CUresult e) {
  switch (e) {
#define E(x) case x: return #x;
    E(CUDA_SUCCESS) E(CUDA_ERROR_INVALID_VALUE) E(CUDA_ERROR_OUT_OF_MEMORY) E(CUDA_ERROR_NOT_INITIALIZED)
    E(CUDA_ERROR_DEINITIALIZED) E(CUDA_ERROR_PROFILER_DISABLED) E(CUDA_ERROR_STUB_LIBRARY) E(CUDA_ERROR_NO_DEVICE)
    E(CUDA_ERROR_INVALID_DEVICE) E(CUDA_ERROR_INVALID_IMAGE) E(CUDA_ERROR_INVALID_CONTEXT)
    E(CUDA_ERROR_CONTEXT_ALREADY_CURRENT) E(CUDA_ERROR_MAP_FAILED) E(CUDA_ERROR_NO_BINARY_FOR_GPU)
    E(CUDA_ERROR_ECC_UNCORRECTABLE) E(CUDA_ERROR_UNSUPPORTED_LIMIT) E(CUDA_ERROR_PEER_ACCESS_UNSUPPORTED)
    E(CUDA_ERROR_INVALID_PTX) E(CUDA_ERROR_JIT_COMPILER_NOT_FOUND) E(CUDA_ERROR_UNSUPPORTED_PTX_VERSION)
    E(CUDA_ERROR_INVALID_SOURCE) E(CUDA_ERROR_FILE_NOT_FOUND) E(CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND)
    E(CUDA_ERROR_SHARED_OBJECT_INIT_FAILED) E(CUDA_ERROR_OPERATING_SYSTEM) E(CUDA_ERROR_INVALID_HANDLE)
    E(CUDA_ERROR_ILLEGAL_STATE) E(CUDA_ERROR_NOT_FOUND) E(CUDA_ERROR_NOT_READY) E(CUDA_ERROR_ILLEGAL_ADDRESS)
    E(CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES) E(CUDA_ERROR_LAUNCH_TIMEOUT) E(CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED)
    E(CUDA_ERROR_PEER_ACCESS_NOT_ENABLED) E(CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE) E(CUDA_ERROR_CONTEXT_IS_DESTROYED)
    E(CUDA_ERROR_ASSERT) E(CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED) E(CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED)
    E(CUDA_ERROR_ILLEGAL_INSTRUCTION) E(CUDA_ERROR_MISALIGNED_ADDRESS) E(CUDA_ERROR_LAUNCH_FAILED)
    E(CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE) E(CUDA_ERROR_NOT_PERMITTED) E(CUDA_ERROR_NOT_SUPPORTED)
    E(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED) E(CUDA_ERROR_UNKNOWN)
#undef E
    default: return nullptr;
  }
}

static const char* err_string(CUresult e) {
  switch (e) {
    case CUDA_SUCCESS: return "no error";
    case CUDA_ERROR_INVALID_VALUE: return "invalid argument";
    case CUDA_ERROR_OUT_OF_MEMORY: return "out of memory";
    case CUDA_ERROR_NOT_INITIALIZED: return "initialization error";
    case CUDA_ERROR_DEINITIALIZED: return "driver shutting down";
    case CUDA_ERROR_NO_DEVICE: return "no CUDA-capable device is detected";
    case CUDA_ERROR_INVALID_DEVICE: return "invalid device ordinal";
    case CUDA_ERROR_INVALID_IMAGE: return "device kernel image is invalid";
    case CUDA_ERROR_INVALID_CONTEXT: return "invalid device context";
    case CUDA_ERROR_NO_BINARY_FOR_GPU: return "no kernel image is available for execution on the device";
    case CUDA_ERROR_INVALID_PTX: return "a PTX JIT compilation failed";
    case CUDA_ERROR_FILE_NOT_FOUND: return "file not found";
    case CUDA_ERROR_INVALID_HANDLE: return "invalid resource handle";
    case CUDA_ERROR_NOT_FOUND: return "named symbol not found";
    case CUDA_ERROR_NOT_READY: return "device not ready";
    case CUDA_ERROR_ILLEGAL_ADDRESS: return "an illegal memory access was encountered";
    case CUDA_ERROR_MISALIGNED_ADDRESS: return "misaligned address";
    case CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES: return "too many resources requested for launch";
    case CUDA_ERROR_LAUNCH_TIMEOUT: return "the launch timed out and was terminated";
    case CUDA_ERROR_ASSERT: return "device-side assert triggered";
    case CUDA_ERROR_ILLEGAL_INSTRUCTION: return "an illegal instruction was encountered";
    case CUDA_ERROR_LAUNCH_FAILED: return "unspecified launch failure";
    case CUDA_ERROR_NOT_SUPPORTED: return "operation not supported";
    case CUDA_ERROR_NOT_PERMITTED: return "operation not permitted";
    case CUDA_ERROR_CONTEXT_IS_DESTROYED: return "context is destroyed";
    case CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: return "peer access is already enabled";
    case CUDA_ERROR_PEER_ACCESS_NOT_ENABLED: return "peer access has not been enabled";
    case CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED: return "part or all of the requested memory range is already mapped";
    case CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED: return "pointer does not correspond to a registered memory region";
    case CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: return "operation not permitted when stream is capturing";
    default: return "unknown error";
  }
}

API CUresult cuGetErrorName(CUresult error, const char** pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  const char* n = err_name(error);
  *pStr = n;
  return n ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

API CUresult cuGetErrorString(CUresult error, const char** pStr) {
  if (!pStr) return CUDA_ERROR_INVALID_VALUE;
  *pStr = err_string(error);
  return CUDA_SUCCESS;
}

// --- Initialisation ----------------------------------------------------------
API CUresult cuInit(unsigned int Flags) {
  if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
  ensure_init();
  if (D().devs.empty()) {
    GE_DEBUG("cuda", "cuInit : aucun GPU NVIDIA émulé (GPUEMU_GPUS=%s)", emu_config().gpus_spec.c_str());
    return CUDA_ERROR_NO_DEVICE;
  }
  return CUDA_SUCCESS;
}

API CUresult cuDriverGetVersion(int* v) {
  if (!v) return CUDA_ERROR_INVALID_VALUE;
  *v = emu_config().cuda_driver_version;
  return CUDA_SUCCESS;
}

API CUresult cuGetExportTable(const void** ppExportTable, const CUuuid* pExportTableId) {
  if (ppExportTable) *ppExportTable = nullptr;
  GE_DEBUG("cuda", "cuGetExportTable : tables privées non émulées (utilisez le runtime partagé libcudart de gpuemu)");
  return CUDA_ERROR_NOT_SUPPORTED;
}

// --- Appareils ---------------------------------------------------------------
API CUresult cuDeviceGetCount(int* count) {
  CHECK_INIT();
  if (!count) return CUDA_ERROR_INVALID_VALUE;
  *count = (int)D().devs.size();
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGet(CUdevice* device, int ordinal) {
  CHECK_INIT();
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(ordinal)) return CUDA_ERROR_INVALID_DEVICE;
  *device = ordinal;
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetName(char* name, int len, CUdevice dev) {
  CHECK_INIT();
  if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  copy_cstr(name, (size_t)len, prof(dev).name);
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetUuid(CUuuid* uuid, CUdevice dev) {
  CHECK_INIT();
  if (!uuid) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  memcpy(uuid->bytes, D().devs[(size_t)dev]->uuid, 16);
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice dev) { return cuDeviceGetUuid(uuid, dev); }

API CUresult cuDeviceGetLuid(char* luid, unsigned int* mask, CUdevice dev) { return CUDA_ERROR_NOT_SUPPORTED; }

API CUresult cuDeviceTotalMem_v2(size_t* bytes, CUdevice dev) {
  CHECK_INIT();
  if (!bytes) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  *bytes = D().devs[(size_t)dev]->vram_bytes;
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetAttribute(int* pi, CUdevice_attribute a, CUdevice dev) {
  CHECK_INIT();
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  const GpuProfile& p = prof(dev);
  const EmuDevice& ed = *D().devs[(size_t)dev];
  int cc = p.cc_int();
  int v = 0;
  switch (a) {
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: v = p.max_threads_per_block; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: v = p.max_block_dim[0]; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: v = p.max_block_dim[1]; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: v = p.max_block_dim[2]; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: v = (int)p.max_grid_dim[0]; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: v = (int)p.max_grid_dim[1]; break;
    case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: v = (int)p.max_grid_dim[2]; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: v = (int)p.shared_mem_per_block; break;
    case CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: v = (int)p.const_mem; break;
    case CU_DEVICE_ATTRIBUTE_WARP_SIZE: v = 32; break;
    case CU_DEVICE_ATTRIBUTE_MAX_PITCH: v = 2147483647; break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: v = p.regs_per_block; break;
    case CU_DEVICE_ATTRIBUTE_CLOCK_RATE: v = p.boost_clock_mhz * 1000; break;
    case CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT: v = 512; break;
    case CU_DEVICE_ATTRIBUTE_GPU_OVERLAP: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: v = p.compute_units; break;
    case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_INTEGRATED: v = p.integrated; break;
    case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_WIDTH: v = 131072; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_WIDTH: v = 131072; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_HEIGHT: v = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT:
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH: v = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_HEIGHT: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LAYERED_LAYERS: v = 2048; break;
    case CU_DEVICE_ATTRIBUTE_SURFACE_ALIGNMENT: v = 512; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_ECC_ENABLED: v = p.ecc; break;
    case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: v = ed.pci_bus; break;
    case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: v = ed.pci_dev; break;
    case CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: v = ed.pci_domain; break;
    case CU_DEVICE_ATTRIBUTE_TCC_DRIVER: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: v = p.memory_clock_mhz * 1000; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: v = p.memory_bus_width; break;
    case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: v = (int)p.l2_cache_bytes; break;
    case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: v = p.max_threads_per_cu; break;
    case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT: v = p.async_engines; break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_WIDTH: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LAYERED_LAYERS: v = 2048; break;
    case CU_DEVICE_ATTRIBUTE_CAN_TEX2D_GATHER: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_GATHER_HEIGHT: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_WIDTH_ALTERNATE: case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_HEIGHT_ALTERNATE: v = 8192; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE3D_DEPTH_ALTERNATE: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT: v = 32; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_WIDTH: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURECUBEMAP_LAYERED_LAYERS: v = 2046; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_WIDTH: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_HEIGHT: v = 65536; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_HEIGHT:
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE3D_DEPTH: v = 16384; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_WIDTH:
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_HEIGHT: case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_WIDTH:
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_WIDTH: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE1D_LAYERED_LAYERS: case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE2D_LAYERED_LAYERS: v = 2048; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACECUBEMAP_LAYERED_LAYERS: v = 2046; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_LINEAR_WIDTH: v = 268435456; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_HEIGHT: v = 131072; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_LINEAR_PITCH: v = 2097120; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_WIDTH: case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_HEIGHT: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: v = p.cc_major; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: v = p.cc_minor; break;
    case CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE1D_MIPMAPPED_WIDTH: v = 32768; break;
    case CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: v = (int)p.shared_mem_per_cu; break;
    case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: v = p.regs_per_cu; break;
    case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD_GROUP_ID: v = dev; break;
    case CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO: v = p.fp64_ratio > 0 ? (int)std::lround(1.0 / p.fp64_ratio) : 64; break;
    case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1: case CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1:
    case CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR_V1: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: v = (int)p.shared_mem_per_block_optin; break;
    case CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_HANDLE_SUPPORTED: case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_WIN32_KMT_HANDLE_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR: v = p.max_blocks_per_cu; break;
    case CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED: v = cc >= 80; break;
    case CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: v = cc >= 80 ? (int)(p.l2_cache_bytes * 3 / 4) : 0; break;
    case CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: v = cc >= 80 ? 134213632 : 0; break;
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK: v = (int)p.reserved_shared_mem_per_block; break;
    case CU_DEVICE_ATTRIBUTE_SPARSE_CUDA_ARRAY_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_TIMELINE_SEMAPHORE_INTEROP_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: v = 1; break;
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEMPOOL_SUPPORTED_HANDLE_TYPES: v = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR; break;
    case CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH: v = cc >= 90; break;
    case CU_DEVICE_ATTRIBUTE_DEFERRED_MAPPING_CUDA_ARRAY_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS: case CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MEM_SYNC_DOMAIN_COUNT: v = cc >= 90 ? 4 : 1; break;
    case CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS_SUPPORTED: v = cc >= 90; break;
    case CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_UNIFIED_FUNCTION_POINTERS: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_NUMA_CONFIG: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_NUMA_ID: v = -1; break;
    case CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_MPS_ENABLED: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID: v = 0; break;
    case CU_DEVICE_ATTRIBUTE_D3D12_CIG_SUPPORTED: v = 0; break;
    case 136: case 137: case 138: v = 0; break;                               // réservés / CIG Vulkan
    case 139: v = (int)(((uint32_t)p.pci_device << 16) | p.pci_vendor); break; // GPU_PCI_DEVICE_ID
    case 140: v = (int)(((uint32_t)p.pci_subsys_device << 16) | p.pci_subsys_vendor); break;  // GPU_PCI_SUBSYSTEM_ID
    case 141: case 142: case 143: case 145: case 146: case 147: v = 0; break;
    case 144: v = 1; break;  // HOST_MEMORY_POOLS_SUPPORTED
    default: return CUDA_ERROR_INVALID_VALUE;
  }
  *pi = v;
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetProperties(CUdevprop* prop, CUdevice dev) {
  CHECK_INIT();
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  const GpuProfile& p = prof(dev);
  prop->maxThreadsPerBlock = p.max_threads_per_block;
  for (int i = 0; i < 3; i++) {
    prop->maxThreadsDim[i] = p.max_block_dim[i];
    prop->maxGridSize[i] = (int)p.max_grid_dim[i];
  }
  prop->sharedMemPerBlock = (int)p.shared_mem_per_block;
  prop->totalConstantMemory = (int)p.const_mem;
  prop->SIMDWidth = 32;
  prop->memPitch = 2147483647;
  prop->regsPerBlock = p.regs_per_block;
  prop->clockRate = p.boost_clock_mhz * 1000;
  prop->textureAlign = 512;
  return CUDA_SUCCESS;
}

API CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice dev) {
  CHECK_INIT();
  if (!major || !minor) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  *major = prof(dev).cc_major;
  *minor = prof(dev).cc_minor;
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetPCIBusId(char* id, int len, CUdevice dev) {
  CHECK_INIT();
  if (!id || len <= 0) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  copy_cstr(id, (size_t)len, D().devs[(size_t)dev]->pci_bus_id_cuda);
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetByPCIBusId(CUdevice* dev, const char* id) {
  CHECK_INIT();
  if (!dev || !id) return CUDA_ERROR_INVALID_VALUE;
  unsigned dom = 0, bus = 0, d = 0, fn = 0;
  if (sscanf(id, "%x:%x:%x.%x", &dom, &bus, &d, &fn) < 3) {
    dom = 0;
    if (sscanf(id, "%x:%x.%x", &bus, &d, &fn) < 2) return CUDA_ERROR_INVALID_VALUE;
  }
  for (size_t i = 0; i < D().devs.size(); i++) {
    auto* e = D().devs[i];
    if ((unsigned)e->pci_domain == dom && (unsigned)e->pci_bus == bus && (unsigned)e->pci_dev == d) {
      *dev = (CUdevice)i;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_DEVICE;
}

API CUresult cuDeviceCanAccessPeer(int* can, CUdevice dev, CUdevice peer) {
  CHECK_INIT();
  if (!can) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev) || !valid_dev(peer)) return CUDA_ERROR_INVALID_DEVICE;
  *can = dev != peer ? 1 : 0;
  return CUDA_SUCCESS;
}

API CUresult cuDeviceGetP2PAttribute(int* value, CUdevice_P2PAttribute attrib, CUdevice src, CUdevice dst) {
  CHECK_INIT();
  if (!value) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(src) || !valid_dev(dst)) return CUDA_ERROR_INVALID_DEVICE;
  *value = attrib == CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK ? 0 : 1;
  return CUDA_SUCCESS;
}

static PoolRec* default_pool(int dev) {
  Driver& d = D();
  std::lock_guard<std::mutex> lk(d.mu);
  if (d.pools.size() < d.devs.size()) d.pools.resize(d.devs.size(), nullptr);
  if (!d.pools[(size_t)dev]) {
    d.pools[(size_t)dev] = new PoolRec();
    d.pools[(size_t)dev]->dev = dev;
    d.live.insert(d.pools[(size_t)dev]);
  }
  return d.pools[(size_t)dev];
}

API CUresult cuDeviceGetDefaultMemPool(CUmemoryPool* pool, CUdevice dev) {
  CHECK_INIT();
  if (!pool) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  *pool = (CUmemoryPool)default_pool(dev);
  return CUDA_SUCCESS;
}
API CUresult cuDeviceGetMemPool(CUmemoryPool* pool, CUdevice dev) { return cuDeviceGetDefaultMemPool(pool, dev); }
API CUresult cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool) {
  CHECK_INIT();
  return valid_dev(dev) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_DEVICE;
}

// --- Contextes ---------------------------------------------------------------
API CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) {
  CHECK_INIT();
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  Driver& d = D();
  std::lock_guard<std::mutex> lk(d.mu);
  Ctx*& c = d.primary[(size_t)dev];
  if (!c || !c->alive) {
    d.mu.unlock();
    Ctx* nc = make_ctx(dev, d.primary_flags[(size_t)dev], true);
    d.mu.lock();
    c = nc;
  }
  d.primary_refs[(size_t)dev]++;
  *pctx = (CUcontext)c;
  return CUDA_SUCCESS;
}

API CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
  CHECK_INIT();
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  std::lock_guard<std::mutex> lk(D().mu);
  if (D().primary_refs[(size_t)dev] > 0) D().primary_refs[(size_t)dev]--;
  // Le contexte primaire est conservé (pas de destruction effective : coût nul en émulation)
  return CUDA_SUCCESS;
}

API CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
  CHECK_INIT();
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  std::lock_guard<std::mutex> lk(D().mu);
  D().primary_flags[(size_t)dev] = flags;
  if (D().primary[(size_t)dev]) D().primary[(size_t)dev]->flags = flags;
  return CUDA_SUCCESS;
}

API CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int* flags, int* active) {
  CHECK_INIT();
  if (!flags || !active) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  std::lock_guard<std::mutex> lk(D().mu);
  *flags = D().primary_flags[(size_t)dev];
  *active = D().primary_refs[(size_t)dev] > 0 ? 1 : 0;
  return CUDA_SUCCESS;
}

API CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
  CHECK_INIT();
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  std::lock_guard<std::mutex> lk(D().mu);
  if (Ctx* c = D().primary[(size_t)dev]) c->sticky.store(CUDA_SUCCESS);
  D().primary_refs[(size_t)dev] = 0;
  return CUDA_SUCCESS;
}

API CUresult cuCtxCreate_v2(CUcontext* pctx, unsigned int flags, CUdevice dev) {
  CHECK_INIT();
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  Ctx* c = make_ctx(dev, flags, false);
  t_ctx_stack.push_back(c);
  *pctx = (CUcontext)c;
  return CUDA_SUCCESS;
}

API CUresult cuCtxCreate_v3(CUcontext* pctx, void* params, int nparams, unsigned int flags, CUdevice dev) {
  return cuCtxCreate_v2(pctx, flags, dev);
}

API CUresult cuCtxCreate_v4(CUcontext* pctx, void* params, unsigned int flags, CUdevice dev) {
  return cuCtxCreate_v2(pctx, flags, dev);
}

API CUresult cuCtxDestroy_v2(CUcontext ctx) {
  CHECK_INIT();
  auto* c = (Ctx*)ctx;
  if (!c || !is_live(c) || c->magic != kCtxMagic) return CUDA_ERROR_INVALID_CONTEXT;
  if (c->primary) return CUDA_ERROR_INVALID_CONTEXT;
  c->alive = false;
  auto& st = t_ctx_stack;
  st.erase(std::remove(st.begin(), st.end(), c), st.end());
  del_live(c);
  return CUDA_SUCCESS;
}

API CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
  CHECK_INIT();
  auto* c = (Ctx*)ctx;
  if (!c || !is_live(c)) return CUDA_ERROR_INVALID_CONTEXT;
  t_ctx_stack.push_back(c);
  return CUDA_SUCCESS;
}

API CUresult cuCtxPopCurrent_v2(CUcontext* pctx) {
  CHECK_INIT();
  if (t_ctx_stack.empty()) return CUDA_ERROR_INVALID_CONTEXT;
  if (pctx) *pctx = (CUcontext)t_ctx_stack.back();
  t_ctx_stack.pop_back();
  return CUDA_SUCCESS;
}

API CUresult cuCtxSetCurrent(CUcontext ctx) {
  CHECK_INIT();
  auto* c = (Ctx*)ctx;
  if (!c) {
    if (!t_ctx_stack.empty()) t_ctx_stack.pop_back();
    return CUDA_SUCCESS;
  }
  if (!is_live(c)) return CUDA_ERROR_INVALID_CONTEXT;
  if (t_ctx_stack.empty()) t_ctx_stack.push_back(c);
  else t_ctx_stack.back() = c;
  return CUDA_SUCCESS;
}

API CUresult cuCtxGetCurrent(CUcontext* pctx) {
  CHECK_INIT();
  if (!pctx) return CUDA_ERROR_INVALID_VALUE;
  *pctx = (CUcontext)current_ctx();
  return CUDA_SUCCESS;
}

API CUresult cuCtxGetDevice(CUdevice* device) {
  NEED_CTX(c);
  if (!device) return CUDA_ERROR_INVALID_VALUE;
  *device = c->dev;
  return CUDA_SUCCESS;
}

API CUresult cuCtxGetFlags(unsigned int* flags) {
  NEED_CTX(c);
  if (!flags) return CUDA_ERROR_INVALID_VALUE;
  *flags = c->flags;
  return CUDA_SUCCESS;
}

API CUresult cuCtxSetFlags(unsigned int flags) {
  NEED_CTX(c);
  c->flags = flags;
  return CUDA_SUCCESS;
}

API CUresult cuCtxGetId(CUcontext ctx, unsigned long long* id) {
  CHECK_INIT();
  Ctx* c = ctx ? (Ctx*)ctx : current_ctx();
  if (!c || !id) return CUDA_ERROR_INVALID_CONTEXT;
  *id = c->id;
  return CUDA_SUCCESS;
}

API CUresult cuCtxSynchronize(void) {
  NEED_CTX(c);
  return sticky(c);
}

API CUresult cuCtxSetLimit(CUlimit limit, size_t value) {
  NEED_CTX(c);
  if ((int)limit < 0 || limit >= CU_LIMIT_MAX) return CUDA_ERROR_UNSUPPORTED_LIMIT;
  c->limits[limit] = value;
  return CUDA_SUCCESS;
}

API CUresult cuCtxGetLimit(size_t* pvalue, CUlimit limit) {
  NEED_CTX(c);
  if (!pvalue) return CUDA_ERROR_INVALID_VALUE;
  if ((int)limit < 0 || limit >= CU_LIMIT_MAX) return CUDA_ERROR_UNSUPPORTED_LIMIT;
  *pvalue = c->limits[limit];
  return CUDA_SUCCESS;
}

API CUresult cuCtxGetCacheConfig(CUfunc_cache* cfg) {
  NEED_CTX(c);
  if (!cfg) return CUDA_ERROR_INVALID_VALUE;
  *cfg = c->cache;
  return CUDA_SUCCESS;
}
API CUresult cuCtxSetCacheConfig(CUfunc_cache cfg) {
  NEED_CTX(c);
  c->cache = cfg;
  return CUDA_SUCCESS;
}
API CUresult cuCtxGetSharedMemConfig(CUsharedconfig* cfg) {
  NEED_CTX(c);
  if (!cfg) return CUDA_ERROR_INVALID_VALUE;
  *cfg = c->shconf;
  return CUDA_SUCCESS;
}
API CUresult cuCtxSetSharedMemConfig(CUsharedconfig cfg) {
  NEED_CTX(c);
  c->shconf = cfg;
  return CUDA_SUCCESS;
}
API CUresult cuCtxGetApiVersion(CUcontext ctx, unsigned int* version) {
  CHECK_INIT();
  if (!version) return CUDA_ERROR_INVALID_VALUE;
  *version = 3020;
  return CUDA_SUCCESS;
}
API CUresult cuCtxGetStreamPriorityRange(int* least, int* greatest) {
  CHECK_INIT();
  if (least) *least = 0;
  if (greatest) *greatest = -5;
  return CUDA_SUCCESS;
}
API CUresult cuCtxResetPersistingL2Cache(void) { return CUDA_SUCCESS; }
API CUresult cuCtxEnablePeerAccess(CUcontext peer, unsigned int flags) {
  NEED_CTX(c);
  if (!peer || !is_live(peer)) return CUDA_ERROR_INVALID_CONTEXT;
  return CUDA_SUCCESS;
}
API CUresult cuCtxDisablePeerAccess(CUcontext peer) {
  NEED_CTX(c);
  return CUDA_SUCCESS;
}

// --- Modules -----------------------------------------------------------------
API CUresult cuModuleLoadDataEx(CUmodule* module, const void* image, unsigned int n, CUjit_option* opts, void** vals) {
  NEED_CTX(c);
  if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
  ModRec* mr = nullptr;
  std::string log;
  CUresult r = load_module(c, image, &mr, &log);
  apply_jit_logs(n, opts, vals, r == CUDA_SUCCESS ? "gpuemu : module PTX chargé (exécution émulée sur CPU)" : "", log);
  if (r != CUDA_SUCCESS) return r;
  *module = (CUmodule)mr;
  return CUDA_SUCCESS;
}

API CUresult cuModuleLoadData(CUmodule* module, const void* image) { return cuModuleLoadDataEx(module, image, 0, nullptr, nullptr); }
API CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatCubin) { return cuModuleLoadData(module, fatCubin); }

API CUresult cuModuleLoad(CUmodule* module, const char* fname) {
  NEED_CTX(c);
  if (!module || !fname) return CUDA_ERROR_INVALID_VALUE;
  std::string data;
  if (!read_file(fname, data)) return CUDA_ERROR_FILE_NOT_FOUND;
  data.push_back('\0');
  return cuModuleLoadData(module, data.data());
}

API CUresult cuModuleUnload(CUmodule hmod) {
  CHECK_INIT();
  auto* mr = (ModRec*)hmod;
  if (!mr || !is_live(mr) || mr->magic != kModMagic) return CUDA_ERROR_INVALID_HANDLE;
  for (auto& kv : mr->funcs) del_live(kv.second.get());
  del_live(mr);
  delete mr;
  return CUDA_SUCCESS;
}

API CUresult cuModuleGetLoadingMode(CUmoduleLoadingMode* mode) {
  if (!mode) return CUDA_ERROR_INVALID_VALUE;
  *mode = CU_MODULE_LAZY_LOADING;
  return CUDA_SUCCESS;
}

API CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) {
  CHECK_INIT();
  auto* mr = (ModRec*)hmod;
  if (!hfunc || !name) return CUDA_ERROR_INVALID_VALUE;
  if (!mr || !is_live(mr) || mr->magic != kModMagic) return CUDA_ERROR_INVALID_HANDLE;
  FuncRec* f = get_func(mr, name);
  if (!f) return CUDA_ERROR_NOT_FOUND;
  *hfunc = (CUfunction)f;
  return CUDA_SUCCESS;
}

API CUresult cuModuleGetFunctionCount(unsigned int* count, CUmodule hmod) {
  auto* mr = (ModRec*)hmod;
  if (!count || !mr || !is_live(mr)) return CUDA_ERROR_INVALID_VALUE;
  *count = (unsigned)ptx::module_kernel_names(*mr->m).size();
  return CUDA_SUCCESS;
}

API CUresult cuModuleEnumerateFunctions(CUfunction* fns, unsigned int n, CUmodule hmod) {
  auto* mr = (ModRec*)hmod;
  if (!fns || !mr || !is_live(mr)) return CUDA_ERROR_INVALID_VALUE;
  auto names = ptx::module_kernel_names(*mr->m);
  for (unsigned i = 0; i < n && i < names.size(); i++) fns[i] = (CUfunction)get_func(mr, names[i].c_str());
  return CUDA_SUCCESS;
}

API CUresult cuModuleGetGlobal_v2(CUdeviceptr* dptr, size_t* bytes, CUmodule hmod, const char* name) {
  CHECK_INIT();
  auto* mr = (ModRec*)hmod;
  if (!name) return CUDA_ERROR_INVALID_VALUE;
  if (!mr || !is_live(mr) || mr->magic != kModMagic) return CUDA_ERROR_INVALID_HANDLE;
  void* p = nullptr;
  size_t sz = 0;
  if (!ptx::module_get_global(*mr->m, name, &p, &sz)) return CUDA_ERROR_NOT_FOUND;
  if (dptr) *dptr = (CUdeviceptr)(uintptr_t)p;
  if (bytes) *bytes = sz;
  return CUDA_SUCCESS;
}

// Édition de liens : les entrées PTX sont concaténées
API CUresult cuLinkCreate_v2(unsigned int n, CUjit_option* opts, void** vals, CUlinkState* out) {
  CHECK_INIT();
  if (!out) return CUDA_ERROR_INVALID_VALUE;
  auto* l = new LinkRec();
  for (unsigned i = 0; i < n && opts && vals; i++) {
    switch (opts[i]) {
      case CU_JIT_INFO_LOG_BUFFER: l->info_log = (char*)vals[i]; break;
      case CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: l->info_size = (size_t)(uintptr_t)vals[i]; break;
      case CU_JIT_ERROR_LOG_BUFFER: l->err_log = (char*)vals[i]; break;
      case CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: l->err_size = (size_t)(uintptr_t)vals[i]; break;
      default: break;
    }
  }
  add_live(l);
  *out = (CUlinkState)l;
  return CUDA_SUCCESS;
}

API CUresult cuLinkAddData_v2(CUlinkState st, CUjitInputType type, void* data, size_t size, const char* name,
                              unsigned int n, CUjit_option* opts, void** vals) {
  auto* l = (LinkRec*)st;
  if (!l || !is_live(l) || !data) return CUDA_ERROR_INVALID_VALUE;
  if (type == CU_JIT_INPUT_PTX) {
    l->ptx.append((const char*)data, strnlen((const char*)data, size ? size : (size_t)-1));
    l->ptx.push_back('\n');
    return CUDA_SUCCESS;
  }
  if (type == CU_JIT_INPUT_FATBINARY || type == CU_JIT_INPUT_CUBIN) {
    std::vector<cuda::FatbinEntry> e;
    std::string ptxs;
    int cc = current_ctx() ? current_ctx()->ed->profile->cc_int() : 80;
    if (cuda::parse_image(data, e, nullptr) && cuda::select_ptx(e, cc, ptxs, nullptr)) {
      l->ptx += ptxs + "\n";
      return CUDA_SUCCESS;
    }
  }
  GE_WARN("cuda", "cuLinkAddData : entrée de type %d ignorée (%s) — seul le PTX est supporté", (int)type, name ? name : "?");
  return CUDA_SUCCESS;
}

API CUresult cuLinkAddFile_v2(CUlinkState st, CUjitInputType type, const char* path, unsigned int n, CUjit_option* opts,
                              void** vals) {
  std::string data;
  if (!path || !read_file(path, data)) return CUDA_ERROR_FILE_NOT_FOUND;
  data.push_back('\0');
  return cuLinkAddData_v2(st, type, data.data(), data.size(), path, n, opts, vals);
}

API CUresult cuLinkComplete(CUlinkState st, void** cubinOut, size_t* sizeOut) {
  auto* l = (LinkRec*)st;
  if (!l || !is_live(l) || !cubinOut) return CUDA_ERROR_INVALID_VALUE;
  std::string err;
  if (!ptx::load_ptx(l->ptx, &err)) {
    if (l->err_log && l->err_size) copy_cstr(l->err_log, l->err_size, err);
    return CUDA_ERROR_INVALID_PTX;
  }
  if (l->info_log && l->info_size) copy_cstr(l->info_log, l->info_size, "gpuemu : édition de liens PTX réussie");
  l->out = l->ptx;
  l->out.push_back('\0');
  *cubinOut = l->out.data();
  if (sizeOut) *sizeOut = l->out.size();
  return CUDA_SUCCESS;
}

API CUresult cuLinkDestroy(CUlinkState st) {
  auto* l = (LinkRec*)st;
  if (!l || !is_live(l)) return CUDA_ERROR_INVALID_HANDLE;
  del_live(l);
  delete l;
  return CUDA_SUCCESS;
}

// --- Bibliothèques (CUDA 12) -------------------------------------------------
API CUresult cuLibraryLoadData(CUlibrary* library, const void* code, CUjit_option* jo, void** jv, unsigned int nj,
                               CUlibraryOption* lo, void** lv, unsigned int nl) {
  NEED_CTX(c);
  if (!library || !code) return CUDA_ERROR_INVALID_VALUE;
  ModRec* mr = nullptr;
  CUresult r = load_module(c, code, &mr, nullptr);
  if (r != CUDA_SUCCESS) return r;
  auto* l = new LibRec();
  l->mod = mr;
  add_live(l);
  *library = (CUlibrary)l;
  return CUDA_SUCCESS;
}

API CUresult cuLibraryLoadFromFile(CUlibrary* library, const char* fileName, CUjit_option* jo, void** jv, unsigned int nj,
                                   CUlibraryOption* lo, void** lv, unsigned int nl) {
  std::string data;
  if (!fileName || !read_file(fileName, data)) return CUDA_ERROR_FILE_NOT_FOUND;
  data.push_back('\0');
  return cuLibraryLoadData(library, data.data(), jo, jv, nj, lo, lv, nl);
}

API CUresult cuLibraryUnload(CUlibrary library) {
  auto* l = (LibRec*)library;
  if (!l || !is_live(l)) return CUDA_ERROR_INVALID_HANDLE;
  cuModuleUnload((CUmodule)l->mod);
  del_live(l);
  delete l;
  return CUDA_SUCCESS;
}

API CUresult cuLibraryGetKernel(CUkernel* k, CUlibrary library, const char* name) {
  auto* l = (LibRec*)library;
  if (!k || !name) return CUDA_ERROR_INVALID_VALUE;
  if (!l || !is_live(l)) return CUDA_ERROR_INVALID_HANDLE;
  FuncRec* f = get_func(l->mod, name);
  if (!f) return CUDA_ERROR_NOT_FOUND;
  *k = (CUkernel)f;
  return CUDA_SUCCESS;
}

API CUresult cuLibraryGetKernelCount(unsigned int* count, CUlibrary library) {
  auto* l = (LibRec*)library;
  if (!l || !is_live(l)) return CUDA_ERROR_INVALID_HANDLE;
  return cuModuleGetFunctionCount(count, (CUmodule)l->mod);
}

API CUresult cuLibraryEnumerateKernels(CUkernel* ks, unsigned int n, CUlibrary library) {
  auto* l = (LibRec*)library;
  if (!l || !is_live(l)) return CUDA_ERROR_INVALID_HANDLE;
  return cuModuleEnumerateFunctions((CUfunction*)ks, n, (CUmodule)l->mod);
}

API CUresult cuLibraryGetModule(CUmodule* mod, CUlibrary library) {
  auto* l = (LibRec*)library;
  if (!mod) return CUDA_ERROR_INVALID_VALUE;
  if (!l || !is_live(l)) return CUDA_ERROR_INVALID_HANDLE;
  *mod = (CUmodule)l->mod;
  return CUDA_SUCCESS;
}

API CUresult cuLibraryGetGlobal(CUdeviceptr* dptr, size_t* bytes, CUlibrary library, const char* name) {
  auto* l = (LibRec*)library;
  if (!l || !is_live(l)) return CUDA_ERROR_INVALID_HANDLE;
  return cuModuleGetGlobal_v2(dptr, bytes, (CUmodule)l->mod, name);
}

API CUresult cuLibraryGetManaged(CUdeviceptr* dptr, size_t* bytes, CUlibrary library, const char* name) {
  return cuLibraryGetGlobal(dptr, bytes, library, name);
}

API CUresult cuKernelGetFunction(CUfunction* f, CUkernel k) {
  if (!f || !k || !is_live(k)) return CUDA_ERROR_INVALID_HANDLE;
  *f = (CUfunction)k;
  return CUDA_SUCCESS;
}

API CUresult cuFuncGetAttribute(int* pi, CUfunction_attribute a, CUfunction hfunc);
API CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute a, int value);

API CUresult cuKernelGetAttribute(int* pi, CUfunction_attribute a, CUkernel k, CUdevice dev) {
  return cuFuncGetAttribute(pi, a, (CUfunction)k);
}
API CUresult cuKernelSetAttribute(CUfunction_attribute a, int val, CUkernel k, CUdevice dev) {
  return cuFuncSetAttribute((CUfunction)k, a, val);
}
API CUresult cuKernelGetName(const char** name, CUkernel k) {
  auto* f = (FuncRec*)k;
  if (!name || !f || !is_live(f)) return CUDA_ERROR_INVALID_VALUE;
  *name = ptx::kernel_desc(*f->k).name.c_str();
  return CUDA_SUCCESS;
}

// --- Fonctions ---------------------------------------------------------------
API CUresult cuFuncGetAttribute(int* pi, CUfunction_attribute a, CUfunction hfunc) {
  CHECK_INIT();
  auto* f = (FuncRec*)hfunc;
  if (!pi) return CUDA_ERROR_INVALID_VALUE;
  if (!f || !is_live(f) || f->magic != kFunMagic) return CUDA_ERROR_INVALID_HANDLE;
  const auto& kd = ptx::kernel_desc(*f->k);
  const GpuProfile& p = *f->mod->ctx->ed->profile;
  switch (a) {
    case CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = kd.max_threads ? (int)kd.max_threads : p.max_threads_per_block; break;
    case CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: *pi = (int)kd.static_shared_bytes; break;
    case CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: *pi = 0; break;
    case CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: *pi = (int)kd.local_bytes; break;
    case CU_FUNC_ATTRIBUTE_NUM_REGS: *pi = (int)std::min<uint32_t>(kd.num_regs, 255); break;
    case CU_FUNC_ATTRIBUTE_PTX_VERSION: *pi = p.cc_int(); break;
    case CU_FUNC_ATTRIBUTE_BINARY_VERSION: *pi = p.cc_int(); break;
    case CU_FUNC_ATTRIBUTE_CACHE_MODE_CA: *pi = 0; break;
    case CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: *pi = f->max_dyn_smem; break;
    case CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: *pi = f->carveout; break;
    default: *pi = 0; break;
  }
  return CUDA_SUCCESS;
}

API CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute a, int value) {
  CHECK_INIT();
  auto* f = (FuncRec*)hfunc;
  if (!f || !is_live(f) || f->magic != kFunMagic) return CUDA_ERROR_INVALID_HANDLE;
  const GpuProfile& p = *f->mod->ctx->ed->profile;
  const auto& kd = ptx::kernel_desc(*f->k);
  if (a == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES) {
    if (value < 0 || (uint64_t)value + kd.static_shared_bytes > p.shared_mem_per_block_optin) return CUDA_ERROR_INVALID_VALUE;
    f->max_dyn_smem = value;
  } else if (a == CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT) {
    f->carveout = value;
  }
  return CUDA_SUCCESS;
}

API CUresult cuFuncSetCacheConfig(CUfunction hfunc, CUfunc_cache cfg) {
  auto* f = (FuncRec*)hfunc;
  if (!f || !is_live(f)) return CUDA_ERROR_INVALID_HANDLE;
  f->cache = cfg;
  return CUDA_SUCCESS;
}
API CUresult cuFuncSetSharedMemConfig(CUfunction hfunc, CUsharedconfig cfg) {
  return (hfunc && is_live(hfunc)) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}
API CUresult cuFuncGetModule(CUmodule* hmod, CUfunction hfunc) {
  auto* f = (FuncRec*)hfunc;
  if (!hmod || !f || !is_live(f)) return CUDA_ERROR_INVALID_VALUE;
  *hmod = (CUmodule)f->mod;
  return CUDA_SUCCESS;
}
API CUresult cuFuncGetName(const char** name, CUfunction hfunc) { return cuKernelGetName(name, (CUkernel)hfunc); }
API CUresult cuFuncGetParamInfo(CUfunction hfunc, size_t idx, size_t* off, size_t* size) {
  auto* f = (FuncRec*)hfunc;
  if (!f || !is_live(f)) return CUDA_ERROR_INVALID_HANDLE;
  const auto& kd = ptx::kernel_desc(*f->k);
  if (idx >= kd.params.size()) return CUDA_ERROR_INVALID_VALUE;
  if (off) *off = kd.params[idx].offset;
  if (size) *size = kd.params[idx].size;
  return CUDA_SUCCESS;
}
API CUresult cuFuncIsLoaded(int* state, CUfunction f) {
  if (state) *state = 1;
  return CUDA_SUCCESS;
}
API CUresult cuFuncLoad(CUfunction f) { return CUDA_SUCCESS; }

// --- Lancements --------------------------------------------------------------
API CUresult cuLaunchKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx,
                            unsigned int by, unsigned int bz, unsigned int shmem, CUstream s, void** params, void** extra) {
  return launch(f, gx, gy, gz, bx, by, bz, shmem, s, params, extra);
}

API CUresult cuLaunchKernelEx(const CUlaunchConfig* cfg, CUfunction f, void** params, void** extra) {
  if (!cfg) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned i = 0; i < cfg->numAttrs && cfg->attrs; i++) {
    if (cfg->attrs[i].id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
      auto& cd = cfg->attrs[i].value.clusterDim;
      if (cd.x * cd.y * cd.z > 1) GE_INFO("cuda", "clusters de blocs (%ux%ux%u) émulés comme des blocs indépendants", cd.x, cd.y, cd.z);
    }
  }
  return launch(f, cfg->gridDimX, cfg->gridDimY, cfg->gridDimZ, cfg->blockDimX, cfg->blockDimY, cfg->blockDimZ,
                cfg->sharedMemBytes, cfg->hStream, params, extra);
}

API CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx,
                                       unsigned int by, unsigned int bz, unsigned int shmem, CUstream s, void** params) {
  return launch(f, gx, gy, gz, bx, by, bz, shmem, s, params, nullptr);
}

API CUresult cuLaunchHostFunc(CUstream s, CUhostFn fn, void* userData) {
  CHECK_INIT();
  if (!fn) return CUDA_ERROR_INVALID_VALUE;
  return stream_op(s, CU_GRAPH_NODE_TYPE_HOST, [fn, userData] {
    fn(userData);
    return CUDA_SUCCESS;
  }, "host");
}

// --- Occupation ----------------------------------------------------------------
API CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(int* nb, CUfunction func, int block, size_t dyn,
                                                                  unsigned int flags) {
  auto* f = (FuncRec*)func;
  if (!nb) return CUDA_ERROR_INVALID_VALUE;
  if (!f || !is_live(f)) return CUDA_ERROR_INVALID_HANDLE;
  *nb = occupancy_blocks(f, block, dyn);
  return CUDA_SUCCESS;
}
API CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* nb, CUfunction func, int block, size_t dyn) {
  return cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(nb, func, block, dyn, 0);
}
API CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int* minGrid, int* blockSize, CUfunction func,
                                                       CUoccupancyB2DSize b2d, size_t dyn, int limit, unsigned int flags) {
  auto* f = (FuncRec*)func;
  if (!minGrid || !blockSize) return CUDA_ERROR_INVALID_VALUE;
  if (!f || !is_live(f)) return CUDA_ERROR_INVALID_HANDLE;
  const GpuProfile& p = *f->mod->ctx->ed->profile;
  int maxb = p.max_threads_per_block;
  const auto& kd = ptx::kernel_desc(*f->k);
  if (kd.max_threads) maxb = std::min<int>(maxb, (int)kd.max_threads);
  if (limit > 0) maxb = std::min(maxb, limit);
  int best = 32, best_occ = -1;
  for (int b = (maxb / 32) * 32; b >= 32; b -= 32) {
    size_t d = b2d ? b2d(b) : dyn;
    int occ = occupancy_blocks(f, b, d) * b;
    if (occ > best_occ) {
      best_occ = occ;
      best = b;
    }
  }
  *blockSize = best;
  *minGrid = std::max(1, best_occ / best) * p.compute_units;
  return CUDA_SUCCESS;
}
API CUresult cuOccupancyMaxPotentialBlockSize(int* minGrid, int* blockSize, CUfunction func, CUoccupancyB2DSize b2d,
                                              size_t dyn, int limit) {
  return cuOccupancyMaxPotentialBlockSizeWithFlags(minGrid, blockSize, func, b2d, dyn, limit, 0);
}
API CUresult cuOccupancyAvailableDynamicSMemPerBlock(size_t* dyn, CUfunction func, int numBlocks, int blockSize) {
  auto* f = (FuncRec*)func;
  if (!dyn || !f || !is_live(f) || numBlocks <= 0) return CUDA_ERROR_INVALID_VALUE;
  const GpuProfile& p = *f->mod->ctx->ed->profile;
  const auto& kd = ptx::kernel_desc(*f->k);
  size_t per = p.shared_mem_per_cu / (size_t)numBlocks;
  per = std::min<size_t>(per, p.shared_mem_per_block_optin);
  *dyn = per > kd.static_shared_bytes + p.reserved_shared_mem_per_block ? per - kd.static_shared_bytes - p.reserved_shared_mem_per_block : 0;
  return CUDA_SUCCESS;
}

// --- Mémoire -----------------------------------------------------------------
API CUresult cuMemGetInfo_v2(size_t* freeb, size_t* total) {
  NEED_CTX(c);
  uint64_t tot = c->ed->vram_bytes;
  uint64_t used;
  {
    std::lock_guard<std::mutex> lk(D().mu);
    used = D().used[(size_t)c->dev];
  }
  // + mémoire des autres processus sur le même GPU émulé
  for (auto& pi : shm::list_processes())
    if (pi.device == c->ed->index && pi.pid != getpid()) used += pi.mem_used;
  uint64_t res = mem_reserved(c->dev);
  if (freeb) *freeb = (size_t)(tot > used + res ? tot - used - res : 0);
  if (total) *total = (size_t)tot;
  return CUDA_SUCCESS;
}

API CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t size) {
  NEED_CTX(c);
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  if (CUresult s = sticky(c)) return s;
  void* p = nullptr;
  CUresult r = dev_alloc(c->dev, size, AllocKind::Device, 0, &p);
  if (r == CUDA_SUCCESS) *dptr = (CUdeviceptr)(uintptr_t)p;
  return r;
}

API CUresult cuMemAllocPitch_v2(CUdeviceptr* dptr, size_t* pitch, size_t w, size_t h, unsigned int esz) {
  NEED_CTX(c);
  if (!dptr || !pitch || !w || !h) return CUDA_ERROR_INVALID_VALUE;
  size_t pt = (w + 511) & ~(size_t)511;
  *pitch = pt;
  return cuMemAlloc_v2(dptr, pt * h);
}

API CUresult cuMemFree_v2(CUdeviceptr dptr) {
  CHECK_INIT();
  if (!dptr) return CUDA_SUCCESS;
  return dev_free((void*)(uintptr_t)dptr, AllocKind::Device, AllocKind::Managed);
}

API CUresult cuMemGetAddressRange_v2(CUdeviceptr* base, size_t* size, CUdeviceptr dptr) {
  CHECK_INIT();
  uintptr_t b;
  AllocRec r;
  if (!find_alloc((uintptr_t)dptr, &b, &r)) return CUDA_ERROR_NOT_FOUND;
  if (base) *base = b;
  if (size) *size = r.size;
  return CUDA_SUCCESS;
}

API CUresult cuMemAllocHost_v2(void** pp, size_t size) {
  NEED_CTX(c);
  if (!pp) return CUDA_ERROR_INVALID_VALUE;
  return dev_alloc(c->dev, size, AllocKind::Host, 0, pp);
}

API CUresult cuMemHostAlloc(void** pp, size_t size, unsigned int flags) {
  NEED_CTX(c);
  if (!pp) return CUDA_ERROR_INVALID_VALUE;
  return dev_alloc(c->dev, size, AllocKind::Host, flags, pp);
}

API CUresult cuMemFreeHost(void* p) {
  CHECK_INIT();
  return dev_free(p, AllocKind::Host, AllocKind::Host);
}

API CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr* pdptr, void* p, unsigned int flags) {
  CHECK_INIT();
  if (!pdptr || !p) return CUDA_ERROR_INVALID_VALUE;
  *pdptr = (CUdeviceptr)(uintptr_t)p;
  return CUDA_SUCCESS;
}

API CUresult cuMemHostGetFlags(unsigned int* flags, void* p) {
  CHECK_INIT();
  AllocRec r;
  if (!flags || !find_alloc((uintptr_t)p, nullptr, &r)) return CUDA_ERROR_INVALID_VALUE;
  *flags = r.flags;
  return CUDA_SUCCESS;
}

API CUresult cuMemAllocManaged(CUdeviceptr* dptr, size_t size, unsigned int flags) {
  NEED_CTX(c);
  if (!dptr) return CUDA_ERROR_INVALID_VALUE;
  void* p = nullptr;
  CUresult r = dev_alloc(c->dev, size, AllocKind::Managed, flags, &p);
  if (r == CUDA_SUCCESS) *dptr = (CUdeviceptr)(uintptr_t)p;
  return r;
}

API CUresult cuMemHostRegister_v2(void* p, size_t size, unsigned int flags) {
  NEED_CTX(c);
  if (!p || !size) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(D().mu);
  if (D().allocs.count((uintptr_t)p)) return CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED;
  AllocRec r;
  r.size = size;
  r.dev = c->dev;
  r.kind = AllocKind::Registered;
  r.flags = flags;
  r.ctx = c;
  D().allocs[(uintptr_t)p] = r;
  ptx::mem_register(p, size, ptx::MemKind::Registered);
  return CUDA_SUCCESS;
}

API CUresult cuMemHostUnregister(void* p) {
  CHECK_INIT();
  std::lock_guard<std::mutex> lk(D().mu);
  auto it = D().allocs.find((uintptr_t)p);
  if (it == D().allocs.end() || it->second.kind != AllocKind::Registered) return CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED;
  D().allocs.erase(it);
  ptx::mem_unregister(p);
  return CUDA_SUCCESS;
}

#define MEMCPY_GUARD()                      \
  CHECK_INIT();                             \
  if (CUresult s = sticky(current_ctx())) return s

API CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t n) {
  MEMCPY_GUARD();
  if (n) memmove((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, n);
  return CUDA_SUCCESS;
}
API CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) {
  return stream_op(s, CU_GRAPH_NODE_TYPE_MEMCPY, [=] { return cuMemcpy(dst, src, n); }, "memcpy");
}
API CUresult cuMemcpyPeer(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc, size_t n) { return cuMemcpy(dst, src, n); }
API CUresult cuMemcpyPeerAsync(CUdeviceptr dst, CUcontext dc, CUdeviceptr src, CUcontext sc, size_t n, CUstream s) {
  return cuMemcpyAsync(dst, src, n, s);
}
API CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void* src, size_t n) {
  MEMCPY_GUARD();
  if (n && (!dst || !src)) return CUDA_ERROR_INVALID_VALUE;
  if (n) memcpy((void*)(uintptr_t)dst, src, n);
  return CUDA_SUCCESS;
}
API CUresult cuMemcpyDtoH_v2(void* dst, CUdeviceptr src, size_t n) {
  MEMCPY_GUARD();
  if (n && (!dst || !src)) return CUDA_ERROR_INVALID_VALUE;
  if (n) memcpy(dst, (const void*)(uintptr_t)src, n);
  return CUDA_SUCCESS;
}
API CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t n) { return cuMemcpy(dst, src, n); }
API CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void* src, size_t n, CUstream s) {
  return stream_op(s, CU_GRAPH_NODE_TYPE_MEMCPY, [=] { return cuMemcpyHtoD_v2(dst, src, n); }, "memcpy HtoD");
}
API CUresult cuMemcpyDtoHAsync_v2(void* dst, CUdeviceptr src, size_t n, CUstream s) {
  return stream_op(s, CU_GRAPH_NODE_TYPE_MEMCPY, [=] { return cuMemcpyDtoH_v2(dst, src, n); }, "memcpy DtoH");
}
API CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, size_t n, CUstream s) { return cuMemcpyAsync(dst, src, n, s); }
API CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D* c) { MEMCPY_GUARD(); return copy2d(c); }
API CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* c) { MEMCPY_GUARD(); return copy2d(c); }
API CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* c, CUstream s) {
  MEMCPY_GUARD();
  CUDA_MEMCPY2D p = *c;
  return stream_op(s, CU_GRAPH_NODE_TYPE_MEMCPY, [p] { return copy2d(&p); }, "memcpy 2D");
}
API CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D* c) { MEMCPY_GUARD(); return copy3d(c); }
API CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* c, CUstream s) {
  MEMCPY_GUARD();
  CUDA_MEMCPY3D p = *c;
  return stream_op(s, CU_GRAPH_NODE_TYPE_MEMCPY, [p] { return copy3d(&p); }, "memcpy 3D");
}

API CUresult cuMemsetD8_v2(CUdeviceptr d, unsigned char v, size_t n) { MEMCPY_GUARD(); fill<uint8_t>(d, v, n); return CUDA_SUCCESS; }
API CUresult cuMemsetD16_v2(CUdeviceptr d, unsigned short v, size_t n) { MEMCPY_GUARD(); fill<uint16_t>(d, v, n); return CUDA_SUCCESS; }
API CUresult cuMemsetD32_v2(CUdeviceptr d, unsigned int v, size_t n) { MEMCPY_GUARD(); fill<uint32_t>(d, v, n); return CUDA_SUCCESS; }
API CUresult cuMemsetD2D8_v2(CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h) { MEMCPY_GUARD(); fill2d<uint8_t>(d, p, v, w, h); return CUDA_SUCCESS; }
API CUresult cuMemsetD2D16_v2(CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h) { MEMCPY_GUARD(); fill2d<uint16_t>(d, p, v, w, h); return CUDA_SUCCESS; }
API CUresult cuMemsetD2D32_v2(CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h) { MEMCPY_GUARD(); fill2d<uint32_t>(d, p, v, w, h); return CUDA_SUCCESS; }
#define MEMSET_OP(call) stream_op(s, CU_GRAPH_NODE_TYPE_MEMSET, [=] { return call; }, "memset")
API CUresult cuMemsetD8Async(CUdeviceptr d, unsigned char v, size_t n, CUstream s) { return MEMSET_OP(cuMemsetD8_v2(d, v, n)); }
API CUresult cuMemsetD16Async(CUdeviceptr d, unsigned short v, size_t n, CUstream s) { return MEMSET_OP(cuMemsetD16_v2(d, v, n)); }
API CUresult cuMemsetD32Async(CUdeviceptr d, unsigned int v, size_t n, CUstream s) { return MEMSET_OP(cuMemsetD32_v2(d, v, n)); }
API CUresult cuMemsetD2D8Async(CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h, CUstream s) {
  return MEMSET_OP(cuMemsetD2D8_v2(d, p, v, w, h));
}
API CUresult cuMemsetD2D16Async(CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h, CUstream s) {
  return MEMSET_OP(cuMemsetD2D16_v2(d, p, v, w, h));
}
API CUresult cuMemsetD2D32Async(CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h, CUstream s) {
  return MEMSET_OP(cuMemsetD2D32_v2(d, p, v, w, h));
}
#undef MEMSET_OP

API CUresult cuMemPrefetchAsync(CUdeviceptr p, size_t n, CUdevice dst, CUstream s) { CHECK_INIT(); return CUDA_SUCCESS; }
API CUresult cuMemPrefetchAsync_v2(CUdeviceptr p, size_t n, CUmemLocation loc, unsigned int flags, CUstream s) { CHECK_INIT(); return CUDA_SUCCESS; }
API CUresult cuMemAdvise(CUdeviceptr p, size_t n, CUmem_advise a, CUdevice dev) { CHECK_INIT(); return CUDA_SUCCESS; }
API CUresult cuMemAdvise_v2(CUdeviceptr p, size_t n, CUmem_advise a, CUmemLocation loc) { CHECK_INIT(); return CUDA_SUCCESS; }
API CUresult cuMemRangeGetAttribute(void* data, size_t size, CUmem_range_attribute a, CUdeviceptr p, size_t n) {
  CHECK_INIT();
  if (data && size >= 4) *(int*)data = a == CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY ? 0 : -1;
  return CUDA_SUCCESS;
}

API CUresult cuPointerGetAttribute(void* data, CUpointer_attribute a, CUdeviceptr ptr) {
  CHECK_INIT();
  if (!data) return CUDA_ERROR_INVALID_VALUE;
  uintptr_t base;
  AllocRec r;
  bool known = find_alloc((uintptr_t)ptr, &base, &r);
  if (!known && a != CU_POINTER_ATTRIBUTE_MEMORY_TYPE && a != CU_POINTER_ATTRIBUTE_IS_MANAGED) return CUDA_ERROR_INVALID_VALUE;
  switch (a) {
    case CU_POINTER_ATTRIBUTE_CONTEXT: *(CUcontext*)data = (CUcontext)(r.ctx ? r.ctx : D().primary[(size_t)r.dev]); break;
    case CU_POINTER_ATTRIBUTE_MEMORY_TYPE:
      if (!known) return CUDA_ERROR_INVALID_VALUE;
      *(unsigned*)data = (r.kind == AllocKind::Host || r.kind == AllocKind::Registered) ? CU_MEMORYTYPE_HOST : CU_MEMORYTYPE_DEVICE;
      break;
    case CU_POINTER_ATTRIBUTE_DEVICE_POINTER: *(CUdeviceptr*)data = ptr; break;
    case CU_POINTER_ATTRIBUTE_HOST_POINTER: *(void**)data = (void*)(uintptr_t)ptr; break;
    case CU_POINTER_ATTRIBUTE_SYNC_MEMOPS: *(int*)data = 1; break;
    case CU_POINTER_ATTRIBUTE_BUFFER_ID: *(unsigned long long*)data = (unsigned long long)base; break;
    case CU_POINTER_ATTRIBUTE_IS_MANAGED: *(int*)data = known && r.kind == AllocKind::Managed; break;
    case CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL: *(int*)data = r.dev; break;
    case CU_POINTER_ATTRIBUTE_RANGE_START_ADDR: *(CUdeviceptr*)data = base; break;
    case CU_POINTER_ATTRIBUTE_RANGE_SIZE: *(size_t*)data = r.size; break;
    case CU_POINTER_ATTRIBUTE_MAPPED: *(int*)data = 1; break;
    case CU_POINTER_ATTRIBUTE_ACCESS_FLAGS: *(unsigned*)data = 3; break;
    case CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: *(void**)data = nullptr; break;
    default: return CUDA_ERROR_INVALID_VALUE;
  }
  return CUDA_SUCCESS;
}

API CUresult cuPointerGetAttributes(unsigned int n, CUpointer_attribute* attrs, void** data, CUdeviceptr ptr) {
  CHECK_INIT();
  if (!attrs || !data) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned i = 0; i < n; i++) {
    CUresult r = cuPointerGetAttribute(data[i], attrs[i], ptr);
    if (r != CUDA_SUCCESS) {
      // Pointeur inconnu : comme CUDA, on renvoie des valeurs neutres
      if (attrs[i] == CU_POINTER_ATTRIBUTE_MEMORY_TYPE) *(unsigned*)data[i] = 0;
      else if (attrs[i] == CU_POINTER_ATTRIBUTE_CONTEXT) *(CUcontext*)data[i] = nullptr;
      else if (attrs[i] == CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL) *(int*)data[i] = -2;
      else if (attrs[i] == CU_POINTER_ATTRIBUTE_IS_MANAGED) *(int*)data[i] = 0;
    }
  }
  return CUDA_SUCCESS;
}

API CUresult cuPointerSetAttribute(const void* value, CUpointer_attribute a, CUdeviceptr ptr) { return CUDA_SUCCESS; }

// Pools de mémoire (allocation asynchrone = allocation directe)
API CUresult cuMemAllocAsync(CUdeviceptr* dptr, size_t size, CUstream s) { return cuMemAlloc_v2(dptr, size); }
API CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream s) { return cuMemFree_v2(dptr); }
API CUresult cuMemAllocFromPoolAsync(CUdeviceptr* dptr, size_t size, CUmemoryPool pool, CUstream s) { return cuMemAlloc_v2(dptr, size); }
API CUresult cuMemPoolCreate(CUmemoryPool* pool, const CUmemPoolProps* props) {
  CHECK_INIT();
  if (!pool || !props) return CUDA_ERROR_INVALID_VALUE;
  auto* p = new PoolRec();
  p->dev = props->location.id;
  add_live(p);
  *pool = (CUmemoryPool)p;
  return CUDA_SUCCESS;
}
API CUresult cuMemPoolDestroy(CUmemoryPool pool) {
  if (!pool || !is_live(pool)) return CUDA_ERROR_INVALID_VALUE;
  del_live(pool);
  return CUDA_SUCCESS;
}
API CUresult cuMemPoolSetAttribute(CUmemoryPool pool, CUmemPool_attribute a, void* v) {
  auto* p = (PoolRec*)pool;
  if (!p || !is_live(p) || !v) return CUDA_ERROR_INVALID_VALUE;
  if (a == CU_MEMPOOL_ATTR_RELEASE_THRESHOLD) p->release_threshold = *(uint64_t*)v;
  return CUDA_SUCCESS;
}
API CUresult cuMemPoolGetAttribute(CUmemoryPool pool, CUmemPool_attribute a, void* v) {
  auto* p = (PoolRec*)pool;
  if (!p || !is_live(p) || !v) return CUDA_ERROR_INVALID_VALUE;
  switch (a) {
    case CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: *(uint64_t*)v = p->release_threshold; break;
    case CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES: case CU_MEMPOOL_ATTR_REUSE_ALLOW_OPPORTUNISTIC:
    case CU_MEMPOOL_ATTR_REUSE_ALLOW_INTERNAL_DEPENDENCIES: *(int*)v = 1; break;
    default: *(uint64_t*)v = 0; break;
  }
  return CUDA_SUCCESS;
}
API CUresult cuMemPoolTrimTo(CUmemoryPool pool, size_t keep) { return CUDA_SUCCESS; }
API CUresult cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc* map, size_t count) { return CUDA_SUCCESS; }

// Mémoire virtuelle (réservation d'adresses + mappage de blocs physiques)
API CUresult cuMemGetAllocationGranularity(size_t* g, const CUmemAllocationProp* prop, CUmemAllocationGranularity_flags o) {
  if (!g) return CUDA_ERROR_INVALID_VALUE;
  *g = 2u << 20;
  return CUDA_SUCCESS;
}

API CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t align, CUdeviceptr addr, unsigned long long flags) {
  CHECK_INIT();
  if (!ptr || !size) return CUDA_ERROR_INVALID_VALUE;
  size_t al = std::max<size_t>(align, 2u << 20);
  void* p = mmap(addr ? (void*)(uintptr_t)addr : nullptr, size + al, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
  uintptr_t a = ((uintptr_t)p + al - 1) & ~(uintptr_t)(al - 1);
  if (a > (uintptr_t)p) munmap(p, a - (uintptr_t)p);
  size_t tail = (uintptr_t)p + size + al - (a + size);
  if (tail) munmap((void*)(a + size), tail);
  *ptr = (CUdeviceptr)a;
  return CUDA_SUCCESS;
}

API CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
  munmap((void*)(uintptr_t)ptr, size);
  return CUDA_SUCCESS;
}

API CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t size, const CUmemAllocationProp* prop, unsigned long long flags) {
  CHECK_INIT();
  if (!h || !prop || !size) return CUDA_ERROR_INVALID_VALUE;
  int dev = prop->location.id;
  if (!valid_dev(dev)) return CUDA_ERROR_INVALID_DEVICE;
  Driver& d = D();
  std::lock_guard<std::mutex> lk(d.mu);
  uint64_t cap = d.devs[(size_t)dev]->vram_bytes - mem_reserved(dev);
  if (d.used[(size_t)dev] + size > cap) return CUDA_ERROR_OUT_OF_MEMORY;
  d.used[(size_t)dev] += size;
  VmmHandle vh;
  vh.size = size;
  vh.dev = dev;
  uint64_t id = d.next_vmm++;
  d.vmm[id] = vh;
  *h = id;
  shm::add_mem(d.devs[(size_t)dev]->index, (int64_t)size);
  return CUDA_SUCCESS;
}

API CUresult cuMemRelease(CUmemGenericAllocationHandle h) {
  Driver& d = D();
  std::lock_guard<std::mutex> lk(d.mu);
  auto it = d.vmm.find(h);
  if (it == d.vmm.end()) return CUDA_ERROR_INVALID_VALUE;
  d.used[(size_t)it->second.dev] -= it->second.size;
  shm::add_mem(d.devs[(size_t)it->second.dev]->index, -(int64_t)it->second.size);
  d.vmm.erase(it);
  return CUDA_SUCCESS;
}

API CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle h, unsigned long long flags) {
  Driver& d = D();
  {
    std::lock_guard<std::mutex> lk(d.mu);
    if (!d.vmm.count(h)) return CUDA_ERROR_INVALID_VALUE;
  }
  void* p = mmap((void*)(uintptr_t)ptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
  std::lock_guard<std::mutex> lk(d.mu);
  AllocRec r;
  r.size = size;
  r.dev = d.vmm[h].dev;
  r.kind = AllocKind::Vmm;
  d.allocs[(uintptr_t)ptr] = r;
  ptx::mem_register((void*)(uintptr_t)ptr, size, ptx::MemKind::Mapped);
  return CUDA_SUCCESS;
}

API CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
  mmap((void*)(uintptr_t)ptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
  std::lock_guard<std::mutex> lk(D().mu);
  D().allocs.erase((uintptr_t)ptr);
  ptx::mem_unregister((void*)(uintptr_t)ptr);
  return CUDA_SUCCESS;
}

API CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) { return CUDA_SUCCESS; }
API CUresult cuMemGetAccess(unsigned long long* flags, const CUmemLocation* loc, CUdeviceptr ptr) {
  if (flags) *flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return CUDA_SUCCESS;
}
API CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle* h, void* addr) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp* prop, CUmemGenericAllocationHandle h) {
  if (!prop) return CUDA_ERROR_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(D().mu);
  auto it = D().vmm.find(h);
  if (it == D().vmm.end()) return CUDA_ERROR_INVALID_VALUE;
  memset(prop, 0, sizeof *prop);
  prop->type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop->location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop->location.id = it->second.dev;
  return CUDA_SUCCESS;
}

// --- Flux --------------------------------------------------------------------
API CUresult cuStreamCreateWithPriority(CUstream* ph, unsigned int flags, int priority) {
  NEED_CTX(c);
  if (!ph) return CUDA_ERROR_INVALID_VALUE;
  auto* s = new StreamRec();
  s->ctx = c;
  s->flags = flags;
  s->priority = std::max(-5, std::min(0, priority));
  s->id = D().next_id++;
  add_live(s);
  *ph = (CUstream)s;
  return CUDA_SUCCESS;
}
API CUresult cuStreamCreate(CUstream* ph, unsigned int flags) { return cuStreamCreateWithPriority(ph, flags, 0); }

static StreamRec* sref(CUstream s) {
  if (!s || s == CU_STREAM_LEGACY || s == CU_STREAM_PER_THREAD) return nullptr;
  return is_live(s) ? (StreamRec*)s : (StreamRec*)-1;
}

API CUresult cuStreamGetPriority(CUstream h, int* prio) {
  StreamRec* s = sref(h);
  if (!prio || s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  *prio = s ? s->priority : 0;
  return CUDA_SUCCESS;
}
API CUresult cuStreamGetFlags(CUstream h, unsigned int* flags) {
  StreamRec* s = sref(h);
  if (!flags || s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  *flags = s ? s->flags : 0;
  return CUDA_SUCCESS;
}
API CUresult cuStreamGetId(CUstream h, unsigned long long* id) {
  StreamRec* s = sref(h);
  if (!id || s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  *id = s ? s->id : 0;
  return CUDA_SUCCESS;
}
API CUresult cuStreamGetCtx(CUstream h, CUcontext* pctx) {
  StreamRec* s = sref(h);
  if (!pctx || s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  *pctx = (CUcontext)(s ? s->ctx : current_ctx());
  return CUDA_SUCCESS;
}
API CUresult cuStreamWaitEvent(CUstream h, CUevent he, unsigned int flags) {
  StreamRec* s = sref(h);
  if (s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  auto* e = (EventRec*)he;
  if (!e || !is_live(e)) return CUDA_ERROR_INVALID_HANDLE;
  if (!e->cap_id) return CUDA_SUCCESS;
  // Événement enregistré pendant une capture : le flux rejoint la capture (fork) ou fusionne ses dépendances (join)
  std::lock_guard<std::mutex> lk(g_cap_mu);
  auto it = g_captures.find(e->cap_id);
  if (it == g_captures.end()) return CUDA_SUCCESS;
  if (!s) return CUDA_ERROR_STREAM_CAPTURE_IMPLICIT;
  if (s->cap_id && s->cap_id != e->cap_id) return CUDA_ERROR_STREAM_CAPTURE_ISOLATION;
  if (!s->cap_id) {
    s->cap_id = e->cap_id;
    s->cap_deps = e->cap_deps;
    it->second->streams.push_back(s);
  } else {
    for (CUgraphNode d : e->cap_deps)
      if (std::find(s->cap_deps.begin(), s->cap_deps.end(), d) == s->cap_deps.end()) s->cap_deps.push_back(d);
  }
  return CUDA_SUCCESS;
}
API CUresult cuStreamAddCallback(CUstream h, CUstreamCallback cb, void* ud, unsigned int flags) {
  if (!cb) return CUDA_ERROR_INVALID_VALUE;
  if (stream_capture(h)) return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
  cb(h, CUDA_SUCCESS, ud);
  return CUDA_SUCCESS;
}
API CUresult cuStreamAttachMemAsync(CUstream h, CUdeviceptr p, size_t len, unsigned int flags) { return CUDA_SUCCESS; }
// Synchronisation d'un flux en capture : interdite, la capture est invalidée
static CUresult capture_violation(CUstream h) {
  CaptureRec* c = stream_capture(h);
  if (!c) return CUDA_SUCCESS;
  c->invalidated = true;
  GE_WARN("cuda", "synchronisation d'un flux en cours de capture : capture invalidée");
  return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
}
API CUresult cuStreamQuery(CUstream h) {
  if (sref(h) == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  if (CUresult r = capture_violation(h)) return r;
  return sticky(current_ctx());
}
API CUresult cuStreamSynchronize(CUstream h) {
  CHECK_INIT();
  if (sref(h) == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  if (CUresult r = capture_violation(h)) return r;
  return sticky(current_ctx());
}
API CUresult cuStreamDestroy_v2(CUstream h) {
  StreamRec* s = sref(h);
  if (!s || s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  del_live(s);
  delete s;
  return CUDA_SUCCESS;
}
static CUresult begin_capture(CUstream h, CUstreamCaptureMode mode, GraphRec* into, const CUgraphNode* deps, size_t ndeps) {
  CHECK_INIT();
  StreamRec* s = sref(h);
  if (s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  if (!s) return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;  // flux par défaut : non capturable
  std::lock_guard<std::mutex> lk(g_cap_mu);
  if (s->cap_id) return CUDA_ERROR_ILLEGAL_STATE;
  auto* c = new CaptureRec();
  c->id = g_next_capture++;
  c->g = into ? into : new_graph();
  c->owns_graph = !into;
  c->origin = s;
  c->streams.push_back(s);
  c->mode = mode;
  g_captures[c->id] = c;
  g_ncaptures++;
  s->cap_id = c->id;
  s->cap_deps.assign(deps, deps + ndeps);
  GE_DEBUG("cuda", "début de capture %llu sur le flux %llu", (unsigned long long)c->id, (unsigned long long)s->id);
  return CUDA_SUCCESS;
}
API CUresult cuStreamBeginCapture_v2(CUstream h, CUstreamCaptureMode mode) { return begin_capture(h, mode, nullptr, nullptr, 0); }
API CUresult cuStreamBeginCaptureToGraph(CUstream h, CUgraph g, const CUgraphNode* deps, const void* edges, size_t n,
                                         CUstreamCaptureMode mode) {
  GraphRec* gr = graph_ref(g);
  if (!gr) return CUDA_ERROR_INVALID_VALUE;
  return begin_capture(h, mode, gr, deps, n);
}
API CUresult cuStreamEndCapture(CUstream h, CUgraph* out) {
  StreamRec* s = sref(h);
  if (!out) return CUDA_ERROR_INVALID_VALUE;
  if (!s || s == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  CaptureRec* c = nullptr;
  {
    std::lock_guard<std::mutex> lk(g_cap_mu);
    auto it = g_captures.find(s->cap_id);
    if (!s->cap_id || it == g_captures.end()) return CUDA_ERROR_ILLEGAL_STATE;
    c = it->second;
    if (c->origin != s) return CUDA_ERROR_STREAM_CAPTURE_UNMATCHED;
    for (StreamRec* x : c->streams) {
      if (!is_live(x)) continue;
      x->cap_id = 0;
      x->cap_deps.clear();
    }
    g_captures.erase(it);
    g_ncaptures--;
  }
  GE_DEBUG("cuda", "fin de capture %llu : %zu nœud(s)", (unsigned long long)c->id, c->g->nodes.size());
  if (c->invalidated) {
    if (c->owns_graph) delete_graph(c->g);
    delete c;
    *out = nullptr;
    return CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
  }
  *out = (CUgraph)c->g;
  delete c;
  return CUDA_SUCCESS;
}
API CUresult cuStreamIsCapturing(CUstream h, CUstreamCaptureStatus* st) {
  if (!st) return CUDA_ERROR_INVALID_VALUE;
  if (sref(h) == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  CaptureRec* c = stream_capture(h);
  *st = !c ? CU_STREAM_CAPTURE_STATUS_NONE : c->invalidated ? CU_STREAM_CAPTURE_STATUS_INVALIDATED : CU_STREAM_CAPTURE_STATUS_ACTIVE;
  return CUDA_SUCCESS;
}
API CUresult cuStreamGetCaptureInfo_v2(CUstream h, CUstreamCaptureStatus* st, cuuint64_t* id, CUgraph* g,
                                       const CUgraphNode** deps, size_t* ndeps) {
  if (sref(h) == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  CaptureRec* c = stream_capture(h);
  if (st) *st = !c ? CU_STREAM_CAPTURE_STATUS_NONE : c->invalidated ? CU_STREAM_CAPTURE_STATUS_INVALIDATED : CU_STREAM_CAPTURE_STATUS_ACTIVE;
  if (!c) {
    if (id) *id = 0;
    if (g) *g = nullptr;
    if (deps) *deps = nullptr;
    if (ndeps) *ndeps = 0;
    return CUDA_SUCCESS;
  }
  auto* s = (StreamRec*)h;
  if (id) *id = c->id;
  if (g) *g = (CUgraph)c->g;
  if (deps) *deps = s->cap_deps.empty() ? nullptr : s->cap_deps.data();
  if (ndeps) *ndeps = s->cap_deps.size();
  return CUDA_SUCCESS;
}
API CUresult cuStreamGetCaptureInfo_v3(CUstream h, CUstreamCaptureStatus* st, cuuint64_t* id, CUgraph* g,
                                       const CUgraphNode** deps, const void** edges, size_t* ndeps) {
  if (edges) *edges = nullptr;
  return cuStreamGetCaptureInfo_v2(h, st, id, g, deps, ndeps);
}
API CUresult cuStreamUpdateCaptureDependencies(CUstream h, CUgraphNode* deps, size_t n, unsigned int flags) {
  CaptureRec* c = stream_capture(h);
  if (!c) return CUDA_ERROR_ILLEGAL_STATE;
  auto* s = (StreamRec*)h;
  if (flags == 1) s->cap_deps.clear();  // CU_STREAM_SET_CAPTURE_DEPENDENCIES
  for (size_t i = 0; i < n; i++) s->cap_deps.push_back(deps[i]);
  return CUDA_SUCCESS;
}
API CUresult cuStreamUpdateCaptureDependencies_v2(CUstream h, CUgraphNode* deps, const void* edges, size_t n, unsigned int flags) {
  return cuStreamUpdateCaptureDependencies(h, deps, n, flags);
}
API CUresult cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode* mode) { return CUDA_SUCCESS; }

// --- Événements ----------------------------------------------------------------
API CUresult cuEventCreate(CUevent* ph, unsigned int flags) {
  CHECK_INIT();
  if (!ph) return CUDA_ERROR_INVALID_VALUE;
  auto* e = new EventRec();
  e->flags = flags;
  add_live(e);
  *ph = (CUevent)e;
  return CUDA_SUCCESS;
}
API CUresult cuEventRecordWithFlags(CUevent h, CUstream s, unsigned int flags) {
  auto* e = (EventRec*)h;
  if (!e || !is_live(e)) return CUDA_ERROR_INVALID_HANDLE;
  if (CaptureRec* c = stream_capture(s)) {
    e->cap_id = c->id;
    e->cap_deps = ((StreamRec*)s)->cap_deps;
    return CUDA_SUCCESS;
  }
  e->cap_id = 0;
  e->cap_deps.clear();
  e->recorded = true;
  e->t_ns = now_ns();
  return CUDA_SUCCESS;
}
API CUresult cuEventRecord(CUevent h, CUstream s) { return cuEventRecordWithFlags(h, s, 0); }
API CUresult cuEventQuery(CUevent h) { return (h && is_live(h)) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE; }
API CUresult cuEventSynchronize(CUevent h) {
  if (!h || !is_live(h)) return CUDA_ERROR_INVALID_HANDLE;
  return sticky(current_ctx());
}
API CUresult cuEventDestroy_v2(CUevent h) {
  auto* e = (EventRec*)h;
  if (!e || !is_live(e)) return CUDA_ERROR_INVALID_HANDLE;
  del_live(e);
  delete e;
  return CUDA_SUCCESS;
}
API CUresult cuEventElapsedTime(float* ms, CUevent hs, CUevent he) {
  auto *a = (EventRec*)hs, *b = (EventRec*)he;
  if (!ms) return CUDA_ERROR_INVALID_VALUE;
  if (!a || !b || !is_live(a) || !is_live(b)) return CUDA_ERROR_INVALID_HANDLE;
  if ((a->flags | b->flags) & CU_EVENT_DISABLE_TIMING) return CUDA_ERROR_INVALID_HANDLE;
  if (!a->recorded || !b->recorded) return CUDA_ERROR_NOT_READY;
  *ms = (float)((double)((int64_t)b->t_ns - (int64_t)a->t_ns) / 1e6);
  return CUDA_SUCCESS;
}
API CUresult cuEventElapsedTime_v2(float* ms, CUevent hs, CUevent he) { return cuEventElapsedTime(ms, hs, he); }

// --- Profileur ---------------------------------------------------------------
API CUresult cuProfilerInitialize(const char* c, const char* o, int m) { return CUDA_SUCCESS; }
API CUresult cuProfilerStart(void) { return CUDA_SUCCESS; }
API CUresult cuProfilerStop(void) { return CUDA_SUCCESS; }

// --- Graphes ------------------------------------------------------------------
static CUresult graph_add(CUgraphNode* out, CUgraph hg, const CUgraphNode* deps, size_t n, CUgraphNodeType type, NodeFn fn,
                          std::string desc) {
  GraphRec* g = graph_ref(hg);
  if (!out || !g || (n && !deps)) return CUDA_ERROR_INVALID_VALUE;
  std::vector<NodeRec*> dv;
  for (size_t i = 0; i < n; i++) {
    NodeRec* d = node_ref(deps[i]);
    if (!d || d->g != g) return CUDA_ERROR_INVALID_VALUE;
    dv.push_back(d);
  }
  *out = (CUgraphNode)add_node(g, type, std::move(fn), dv, std::move(desc));
  return CUDA_SUCCESS;
}
API CUresult cuGraphCreate(CUgraph* g, unsigned int flags) {
  CHECK_INIT();
  if (!g || flags) return CUDA_ERROR_INVALID_VALUE;
  *g = (CUgraph)new_graph();
  return CUDA_SUCCESS;
}
API CUresult cuGraphDestroy(CUgraph hg) {
  GraphRec* g = graph_ref(hg);
  if (!g) return CUDA_ERROR_INVALID_VALUE;
  delete_graph(g);
  return CUDA_SUCCESS;
}
API CUresult cuGraphClone(CUgraph* out, CUgraph hg) {
  GraphRec* g = graph_ref(hg);
  if (!out || !g) return CUDA_ERROR_INVALID_VALUE;
  GraphRec* c = new_graph();
  c->keep = g->keep;
  std::unordered_map<NodeRec*, NodeRec*> map;
  for (auto& n : g->nodes) {
    std::vector<NodeRec*> deps;
    for (NodeRec* d : n->deps) deps.push_back(map[d]);
    map[n.get()] = add_node(c, n->type, n->fn, deps, n->desc);
  }
  *out = (CUgraph)c;
  return CUDA_SUCCESS;
}
static CUresult add_kernel_node(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, CUfunction f, unsigned gx,
                                unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shmem, void** params,
                                void** extra) {
  if (!f || !is_live(f) || ((FuncRec*)f)->magic != kFunMagic) return CUDA_ERROR_INVALID_VALUE;
  NodeFn run;
  if (CUresult r = prepare_launch(f, gx, gy, gz, bx, by, bz, shmem, params, extra, &run)) return r;
  return graph_add(out, g, deps, n, CU_GRAPH_NODE_TYPE_KERNEL, std::move(run), ptx::kernel_desc(*((FuncRec*)f)->k).name);
}
API CUresult cuGraphAddKernelNode(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, const CUDA_KERNEL_NODE_PARAMS_v1* p) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  return add_kernel_node(out, g, deps, n, p->func, p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX, p->blockDimY,
                         p->blockDimZ, p->sharedMemBytes, p->kernelParams, p->extra);
}
API CUresult cuGraphAddKernelNode_v2(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, const CUDA_KERNEL_NODE_PARAMS* p) {
  if (!p) return CUDA_ERROR_INVALID_VALUE;
  CUfunction f = p->func;
  if (!f && p->kern && cuKernelGetFunction(&f, p->kern) != CUDA_SUCCESS) return CUDA_ERROR_INVALID_VALUE;
  return add_kernel_node(out, g, deps, n, f, p->gridDimX, p->gridDimY, p->gridDimZ, p->blockDimX, p->blockDimY, p->blockDimZ,
                         p->sharedMemBytes, p->kernelParams, p->extra);
}
API CUresult cuGraphAddMemcpyNode(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, const CUDA_MEMCPY3D* c, CUcontext ctx) {
  if (!c) return CUDA_ERROR_INVALID_VALUE;
  CUDA_MEMCPY3D p = *c;
  return graph_add(out, g, deps, n, CU_GRAPH_NODE_TYPE_MEMCPY, [p] { return copy3d(&p); }, "memcpy");
}
API CUresult cuGraphAddMemsetNode(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, const CUDA_MEMSET_NODE_PARAMS* m,
                                  CUcontext ctx) {
  if (!m || (m->elementSize != 1 && m->elementSize != 2 && m->elementSize != 4)) return CUDA_ERROR_INVALID_VALUE;
  CUDA_MEMSET_NODE_PARAMS p = *m;
  return graph_add(out, g, deps, n, CU_GRAPH_NODE_TYPE_MEMSET, [p] {
    size_t h = std::max<size_t>(p.height, 1), pitch = p.height > 1 ? p.pitch : p.width * p.elementSize;
    switch (p.elementSize) {
      case 1: return cuMemsetD2D8_v2(p.dst, pitch, (unsigned char)p.value, p.width, h);
      case 2: return cuMemsetD2D16_v2(p.dst, pitch, (unsigned short)p.value, p.width, h);
      default: return cuMemsetD2D32_v2(p.dst, pitch, p.value, p.width, h);
    }
  }, "memset");
}
API CUresult cuGraphAddHostNode(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, const CUDA_HOST_NODE_PARAMS* h) {
  if (!h || !h->fn) return CUDA_ERROR_INVALID_VALUE;
  CUhostFn fn = h->fn;
  void* ud = h->userData;
  return graph_add(out, g, deps, n, CU_GRAPH_NODE_TYPE_HOST, [fn, ud] {
    fn(ud);
    return CUDA_SUCCESS;
  }, "host");
}
API CUresult cuGraphAddEmptyNode(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n) {
  return graph_add(out, g, deps, n, CU_GRAPH_NODE_TYPE_EMPTY, nullptr, "empty");
}
API CUresult cuGraphAddChildGraphNode(CUgraphNode* out, CUgraph g, const CUgraphNode* deps, size_t n, CUgraph child) {
  GraphRec* c = graph_ref(child);
  if (!c) return CUDA_ERROR_INVALID_VALUE;
  ExecRec* e = nullptr;
  if (CUresult r = instantiate(c, &e)) return r;
  std::shared_ptr<ExecRec> ex(e, [](ExecRec* x) { del_live(x); delete x; });
  return graph_add(out, g, deps, n, CU_GRAPH_NODE_TYPE_GRAPH, [ex] { return run_ops(ex->ops); }, "child graph");
}
API CUresult cuGraphAddDependencies(CUgraph hg, const CUgraphNode* from, const CUgraphNode* to, size_t n) {
  GraphRec* g = graph_ref(hg);
  if (!g || (n && (!from || !to))) return CUDA_ERROR_INVALID_VALUE;
  for (size_t i = 0; i < n; i++) {
    NodeRec *a = node_ref(from[i]), *b = node_ref(to[i]);
    if (!a || !b || a->g != g || b->g != g) return CUDA_ERROR_INVALID_VALUE;
    b->deps.push_back(a);
  }
  return CUDA_SUCCESS;
}
API CUresult cuGraphAddDependencies_v2(CUgraph g, const CUgraphNode* from, const CUgraphNode* to, const void* edges, size_t n) {
  return cuGraphAddDependencies(g, from, to, n);
}
API CUresult cuGraphGetNodes(CUgraph hg, CUgraphNode* nodes, size_t* n) {
  GraphRec* g = graph_ref(hg);
  if (!g || !n) return CUDA_ERROR_INVALID_VALUE;
  if (nodes)
    for (size_t i = 0; i < *n && i < g->nodes.size(); i++) nodes[i] = (CUgraphNode)g->nodes[i].get();
  *n = g->nodes.size();
  return CUDA_SUCCESS;
}
API CUresult cuGraphGetRootNodes(CUgraph hg, CUgraphNode* nodes, size_t* n) {
  GraphRec* g = graph_ref(hg);
  if (!g || !n) return CUDA_ERROR_INVALID_VALUE;
  std::vector<CUgraphNode> roots;
  for (auto& x : g->nodes)
    if (x->deps.empty()) roots.push_back((CUgraphNode)x.get());
  if (nodes)
    for (size_t i = 0; i < *n && i < roots.size(); i++) nodes[i] = roots[i];
  *n = roots.size();
  return CUDA_SUCCESS;
}
API CUresult cuGraphNodeGetType(CUgraphNode h, CUgraphNodeType* t) {
  NodeRec* n = node_ref(h);
  if (!n || !t) return CUDA_ERROR_INVALID_VALUE;
  *t = n->type;
  return CUDA_SUCCESS;
}
API CUresult cuGraphNodeGetDependencies(CUgraphNode h, CUgraphNode* deps, size_t* nd) {
  NodeRec* n = node_ref(h);
  if (!n || !nd) return CUDA_ERROR_INVALID_VALUE;
  if (deps)
    for (size_t i = 0; i < *nd && i < n->deps.size(); i++) deps[i] = (CUgraphNode)n->deps[i];
  *nd = n->deps.size();
  return CUDA_SUCCESS;
}
API CUresult cuGraphInstantiateWithFlags(CUgraphExec* out, CUgraph hg, unsigned long long flags) {
  GraphRec* g = graph_ref(hg);
  if (!out || !g) return CUDA_ERROR_INVALID_VALUE;
  ExecRec* e = nullptr;
  if (CUresult r = instantiate(g, &e)) return r;
  *out = (CUgraphExec)e;
  return CUDA_SUCCESS;
}
API CUresult cuGraphInstantiate_v2(CUgraphExec* out, CUgraph g, CUgraphNode* err_node, char* log, size_t log_size) {
  if (err_node) *err_node = nullptr;
  if (log && log_size) log[0] = 0;
  return cuGraphInstantiateWithFlags(out, g, 0);
}
API CUresult cuGraphInstantiateWithParams(CUgraphExec* out, CUgraph g, void* params) {
  // CUDA_GRAPH_INSTANTIATE_PARAMS : { flags, hUploadStream, hErrNode_out, result_out }
  struct P { cuuint64_t flags; CUstream upload; CUgraphNode err; int result; };
  CUresult r = cuGraphInstantiateWithFlags(out, g, params ? ((P*)params)->flags : 0);
  if (params) {
    ((P*)params)->err = nullptr;
    ((P*)params)->result = r == CUDA_SUCCESS ? 0 : 1;
  }
  return r;
}
static ExecRec* exec_ref(CUgraphExec h) {
  auto* e = (ExecRec*)h;
  return (e && is_live(e) && e->magic == kExecMagic) ? e : nullptr;
}
API CUresult cuGraphLaunch(CUgraphExec he, CUstream s) {
  CHECK_INIT();
  ExecRec* e = exec_ref(he);
  if (!e) return CUDA_ERROR_INVALID_VALUE;
  if (sref(s) == (StreamRec*)-1) return CUDA_ERROR_INVALID_HANDLE;
  // Lancement d'un graphe dans une capture : nœud « graphe enfant »
  auto ops = std::make_shared<std::vector<NodeFn>>(e->ops);
  auto keep = e->keep;
  return stream_op(s, CU_GRAPH_NODE_TYPE_GRAPH, [ops, keep] { return run_ops(*ops); }, "graph");
}
API CUresult cuGraphUpload(CUgraphExec he, CUstream s) { return exec_ref(he) ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE; }
API CUresult cuGraphExecDestroy(CUgraphExec he) {
  ExecRec* e = exec_ref(he);
  if (!e) return CUDA_ERROR_INVALID_VALUE;
  del_live(e);
  delete e;
  return CUDA_SUCCESS;
}
// Mise à jour d'un exécutable : non supportée (l'application ré-instancie le graphe)
API CUresult cuGraphExecUpdate_v2(CUgraphExec he, CUgraph g, void* info) { return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE; }
API CUresult cuGraphExecUpdate(CUgraphExec he, CUgraph g, CUgraphNode* err, int* res) {
  if (err) *err = nullptr;
  if (res) *res = 1;  // CU_GRAPH_EXEC_UPDATE_ERROR
  return CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE;
}
API CUresult cuGraphDebugDotPrint(CUgraph hg, const char* path, unsigned int flags) {
  GraphRec* g = graph_ref(hg);
  if (!g || !path) return CUDA_ERROR_INVALID_VALUE;
  FILE* f = fopen(path, "w");
  if (!f) return CUDA_ERROR_OPERATING_SYSTEM;
  fprintf(f, "digraph gpuemu_graph {\n");
  std::unordered_map<NodeRec*, size_t> idx;
  for (size_t i = 0; i < g->nodes.size(); i++) {
    idx[g->nodes[i].get()] = i;
    fprintf(f, "  n%zu [label=\"%s\\n%s\"];\n", i, node_type_name(g->nodes[i]->type), g->nodes[i]->desc.c_str());
  }
  for (size_t i = 0; i < g->nodes.size(); i++)
    for (NodeRec* d : g->nodes[i]->deps)
      if (idx.count(d)) fprintf(f, "  n%zu -> n%zu;\n", idx[d], i);
  fprintf(f, "}\n");
  fclose(f);
  return CUDA_SUCCESS;
}

// --- Points d'entrée privés gpuemu (runtime, crochet PyTorch) -------------------
// Exécute fn(data) sur le flux, ou l'enregistre dans le graphe en cours de capture ;
// dtor(data) est appelé quand l'opération ne peut plus être rejouée.
API CUresult gpuemu_enqueue(CUstream s, void (*fn)(void*), void* data, void (*dtor)(void*)) {
  if (!fn) return CUDA_ERROR_INVALID_VALUE;
  if (stream_capture(s)) {
    std::shared_ptr<void> owner(data, [dtor](void* p) {
      if (dtor) dtor(p);
    });
    capture_op(s, CU_GRAPH_NODE_TYPE_HOST, [fn, owner] {
      fn(owner.get());
      return CUDA_SUCCESS;
    }, "gpuemu");
    return CUDA_SUCCESS;
  }
  fn(data);
  if (dtor) dtor(data);
  return CUDA_SUCCESS;
}
// Nombre de captures de flux en cours (0 : aucune vérification de flux nécessaire)
API int gpuemu_capture_active(void) { return g_ncaptures.load(std::memory_order_relaxed); }
// Associe au graphe une libération à effectuer quand le graphe et ses exécutables sont détruits
API CUresult gpuemu_graph_keep(CUgraph hg, void (*release)(void*), void* arg) {
  GraphRec* g = graph_ref(hg);
  if (!g || !release) return CUDA_ERROR_INVALID_VALUE;
  g->keep->rel.push_back({release, arg});
  return CUDA_SUCCESS;
}

// --- Opérations mémoire sur flux --------------------------------------------
API CUresult cuStreamWriteValue32_v2(CUstream s, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
  __atomic_store_n((uint32_t*)(uintptr_t)addr, value, __ATOMIC_SEQ_CST);
  return CUDA_SUCCESS;
}
API CUresult cuStreamWriteValue64_v2(CUstream s, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
  __atomic_store_n((uint64_t*)(uintptr_t)addr, value, __ATOMIC_SEQ_CST);
  return CUDA_SUCCESS;
}
API CUresult cuStreamWaitValue32_v2(CUstream s, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
  // Exécution synchrone : la valeur doit déjà être là ; on attend brièvement sinon
  for (int i = 0; i < 1000000; i++) {
    uint32_t v = __atomic_load_n((uint32_t*)(uintptr_t)addr, __ATOMIC_SEQ_CST);
    bool ok = (flags & 3) == 0 ? (int32_t)(v - value) >= 0 : (flags & 3) == 1 ? v == value : (flags & 3) == 2 ? (v & value) != 0 : ~(v | value) != 0;
    if (ok) return CUDA_SUCCESS;
  }
  return CUDA_ERROR_LAUNCH_TIMEOUT;
}
API CUresult cuStreamWaitValue64_v2(CUstream s, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
  uint64_t v = __atomic_load_n((uint64_t*)(uintptr_t)addr, __ATOMIC_SEQ_CST);
  return (int64_t)(v - value) >= 0 || v == value ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
}
API CUresult cuStreamWriteValue32(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return cuStreamWriteValue32_v2(s, a, v, f); }
API CUresult cuStreamWriteValue64(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return cuStreamWriteValue64_v2(s, a, v, f); }
API CUresult cuStreamWaitValue32(CUstream s, CUdeviceptr a, cuuint32_t v, unsigned int f) { return cuStreamWaitValue32_v2(s, a, v, f); }
API CUresult cuStreamWaitValue64(CUstream s, CUdeviceptr a, cuuint64_t v, unsigned int f) { return cuStreamWaitValue64_v2(s, a, v, f); }

// --- Fonctionnalités récentes non émulées (green contexts, multicast, TMA...) --
API CUresult cuGreenCtxCreate(void** g, void* desc, CUdevice dev, unsigned int flags) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuGreenCtxDestroy(void* g) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuGreenCtxStreamCreate(CUstream* s, void* g, unsigned int flags, int prio) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuCtxFromGreenCtx(CUcontext* c, void* g) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuDeviceGetDevResource(CUdevice dev, void* res, int type) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuDevSmResourceSplitByCount(void* r, unsigned int* n, const void* in, void* rem, unsigned int f, unsigned int c) {
  return CUDA_ERROR_NOT_SUPPORTED;
}
API CUresult cuDevResourceGenerateDesc(void* d, void* r, unsigned int n) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuMulticastCreate(CUmemGenericAllocationHandle* h, const void* prop) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuMulticastAddDevice(CUmemGenericAllocationHandle h, CUdevice d) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuMulticastBindMem(CUmemGenericAllocationHandle h, size_t o, CUmemGenericAllocationHandle m, size_t mo, size_t s,
                                unsigned long long f) {
  return CUDA_ERROR_NOT_SUPPORTED;
}
API CUresult cuMulticastUnbind(CUmemGenericAllocationHandle h, CUdevice d, size_t o, size_t s) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuMemExportToShareableHandle(void* sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType t, unsigned long long f) {
  return CUDA_ERROR_NOT_SUPPORTED;
}
API CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* h, void* sh, CUmemAllocationHandleType t) {
  return CUDA_ERROR_NOT_SUPPORTED;
}
API CUresult cuTensorMapEncodeTiled(void* tm, int dt, cuuint32_t rank, void* addr, const cuuint64_t* dims, const cuuint64_t* strides,
                                    const cuuint32_t* box, const cuuint32_t* es, int il, int sw, int l2, int oob) {
  return CUDA_ERROR_NOT_SUPPORTED;
}
API CUresult cuLogsRegisterCallback(void* cb, void* ud, void** h) { return CUDA_SUCCESS; }
API CUresult cuLogsUnregisterCallback(void* h) { return CUDA_SUCCESS; }
API CUresult cuCheckpointProcessGetState(int pid, int* st) { return CUDA_ERROR_NOT_SUPPORTED; }

// --- Fonctions IPC : non supportées --------------------------------------------
API CUresult cuIpcGetMemHandle(void* h, CUdeviceptr p) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuIpcOpenMemHandle_v2(CUdeviceptr* p, void* h, unsigned int flags) { return CUDA_ERROR_NOT_SUPPORTED; }
API CUresult cuIpcCloseMemHandle(CUdeviceptr p) { return CUDA_ERROR_NOT_SUPPORTED; }

// --- Résolution dynamique des points d'entrée --------------------------------
static void* self_handle() {
  static void* h = [] {
    Dl_info info;
    if (dladdr((void*)&cuInit, &info) && info.dli_fname) return dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    return (void*)nullptr;
  }();
  return h;
}

static void* lookup_versioned(const char* sym, int ver) {
  struct V { const char* name; int minver; const char* real; };
  static const V table[] = {
      {"cuCtxCreate", 12050, "cuCtxCreate_v4"},  {"cuCtxCreate", 11040, "cuCtxCreate_v3"}, {"cuCtxCreate", 3020, "cuCtxCreate_v2"},
      {"cuGetProcAddress", 12000, "cuGetProcAddress_v2"}, {"cuGetProcAddress", 0, "cuGetProcAddress"},
      {"cuStreamGetCaptureInfo", 12030, "cuStreamGetCaptureInfo_v3"}, {"cuStreamGetCaptureInfo", 11030, "cuStreamGetCaptureInfo_v2"},
      {"cuDeviceGetUuid", 11040, "cuDeviceGetUuid_v2"}, {"cuDeviceGetUuid", 0, "cuDeviceGetUuid"},
      {"cuMemPrefetchAsync", 12020, "cuMemPrefetchAsync_v2"}, {"cuMemPrefetchAsync", 0, "cuMemPrefetchAsync"},
      {"cuMemAdvise", 12020, "cuMemAdvise_v2"}, {"cuMemAdvise", 0, "cuMemAdvise"},
      {"cuEventElapsedTime", 12080, "cuEventElapsedTime_v2"}, {"cuEventElapsedTime", 0, "cuEventElapsedTime"},
  };
  void* h = self_handle();
  if (!h) return nullptr;
  bool in_table = false;
  for (auto& v : table) {
    if (strcmp(v.name, sym) != 0) continue;
    in_table = true;
    if (ver >= v.minver) return dlsym(h, v.real);
  }
  if (in_table) return nullptr;
  std::string v2 = std::string(sym) + "_v2";
  if (void* p = dlsym(h, v2.c_str())) return p;
  return dlsym(h, sym);
}

API CUresult cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, unsigned long long flags,
                                 CUdriverProcAddressQueryResult* status) {
  if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
  void* p = lookup_versioned(symbol, cudaVersion);
  *pfn = p;
  if (status) *status = p ? CU_GET_PROC_ADDRESS_SUCCESS : CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  if (!p) GE_DEBUG("cuda", "cuGetProcAddress : « %s » (version %d) non disponible", symbol, cudaVersion);
  return p ? CUDA_SUCCESS : CUDA_ERROR_NOT_FOUND;
}

#undef cuGetProcAddress
API CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, unsigned long long flags) {
  return cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, nullptr);
}

// --- Alias non versionnés (signature identique) --------------------------------
#undef cuCtxDestroy
#undef cuCtxPopCurrent
#undef cuCtxPushCurrent
#undef cuStreamDestroy
#undef cuEventDestroy
#undef cuDevicePrimaryCtxRelease
#undef cuDevicePrimaryCtxReset
#undef cuDevicePrimaryCtxSetFlags
#undef cuMemHostRegister
#undef cuLinkCreate
#undef cuLinkAddData
#undef cuLinkAddFile
#undef cuStreamBeginCapture
#undef cuStreamGetCaptureInfo
API CUresult cuStreamBeginCapture(CUstream h) { return begin_capture(h, CU_STREAM_CAPTURE_MODE_GLOBAL, nullptr, nullptr, 0); }
API CUresult cuStreamGetCaptureInfo(CUstream h, CUstreamCaptureStatus* st, cuuint64_t* id) {
  return cuStreamGetCaptureInfo_v2(h, st, id, nullptr, nullptr, nullptr);
}
API CUresult cuCtxDestroy(CUcontext c) { return cuCtxDestroy_v2(c); }
API CUresult cuCtxPopCurrent(CUcontext* c) { return cuCtxPopCurrent_v2(c); }
API CUresult cuCtxPushCurrent(CUcontext c) { return cuCtxPushCurrent_v2(c); }
API CUresult cuStreamDestroy(CUstream s) { return cuStreamDestroy_v2(s); }
API CUresult cuEventDestroy(CUevent e) { return cuEventDestroy_v2(e); }
API CUresult cuDevicePrimaryCtxRelease(CUdevice d) { return cuDevicePrimaryCtxRelease_v2(d); }
API CUresult cuDevicePrimaryCtxReset(CUdevice d) { return cuDevicePrimaryCtxReset_v2(d); }
API CUresult cuDevicePrimaryCtxSetFlags(CUdevice d, unsigned int f) { return cuDevicePrimaryCtxSetFlags_v2(d, f); }
API CUresult cuMemHostRegister(void* p, size_t n, unsigned int f) { return cuMemHostRegister_v2(p, n, f); }
API CUresult cuLinkCreate(unsigned int n, CUjit_option* o, void** v, CUlinkState* s) { return cuLinkCreate_v2(n, o, v, s); }
API CUresult cuLinkAddData(CUlinkState st, CUjitInputType t, void* d, size_t sz, const char* nm, unsigned int n,
                           CUjit_option* o, void** v) {
  return cuLinkAddData_v2(st, t, d, sz, nm, n, o, v);
}
API CUresult cuLinkAddFile(CUlinkState st, CUjitInputType t, const char* p, unsigned int n, CUjit_option* o, void** v) {
  return cuLinkAddFile_v2(st, t, p, n, o, v);
}

// --- Fonction interne : identité de l'appareil (utilisée par libcudart) ------
API int gpuemu_cuda_device_index(int ordinal) {
  ensure_init();
  if (!valid_dev(ordinal)) return -1;
  return D().devs[(size_t)ordinal]->index;
}

}  // extern "C"
