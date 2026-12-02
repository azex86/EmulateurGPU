// gpuemu — libnccl.so.2 de substitution (communications collectives entre GPU émulés)
//
// La bibliothèque NCCL de NVIDIA exécute ses collectives avec des noyaux GPU (SASS) :
// inutilisable sur les GPU émulés. Ici, la mémoire « device » étant de la mémoire hôte,
// les collectives sont réalisées par le CPU :
//   - entre processus (torchrun, un processus par GPU) via un segment de mémoire
//     partagée POSIX nommé d'après le ncclUniqueId : emplacements par rang pour les
//     collectives (découpées en tranches) et tampons circulaires par paire de rangs pour
//     send/recv ;
//   - l'ordre de réduction est fixe (rang 0, 1, ...) : tous les rangs obtiennent des
//     résultats identiques au bit près.
// Les opérations sont synchrones (comme les flux de gpuemu) ; pendant la capture d'un
// graphe CUDA, elles sont enregistrées dans le graphe (point d'entrée gpuemu_enqueue).
// Un rang qui disparaît (processus terminé) ou ncclCommAbort débloque les autres avec une
// erreur au lieu d'un blocage indéfini.
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#define API extern "C" __attribute__((visibility("default")))

// --- Types de l'ABI NCCL 2.x -------------------------------------------------------
typedef enum {
  ncclSuccess = 0,
  ncclUnhandledCudaError = 1,
  ncclSystemError = 2,
  ncclInternalError = 3,
  ncclInvalidArgument = 4,
  ncclInvalidUsage = 5,
  ncclRemoteError = 6,
  ncclInProgress = 7,
  ncclTimeout = 8,
  ncclNumResults = 9
} ncclResult_t;
typedef enum {
  ncclInt8 = 0,
  ncclUint8 = 1,
  ncclInt32 = 2,
  ncclUint32 = 3,
  ncclInt64 = 4,
  ncclUint64 = 5,
  ncclFloat16 = 6,
  ncclFloat32 = 7,
  ncclFloat64 = 8,
  ncclBfloat16 = 9,
  ncclFloat8e4m3 = 10,
  ncclFloat8e5m2 = 11,
  ncclNumTypes = 12
} ncclDataType_t;
typedef enum { ncclSum = 0, ncclProd = 1, ncclMax = 2, ncclMin = 3, ncclAvg = 4, ncclNumOps = 5 } ncclRedOp_t;
typedef enum { ncclScalarDevice = 0, ncclScalarHostImmediate = 1 } ncclScalarResidence_t;
typedef struct {
  char internal[128];
} ncclUniqueId;
typedef struct {
  size_t size;
  unsigned int magic, version;
  int blocking;  // seul champ lu ; les suivants dépendent de la version
} ncclConfigHead;
typedef struct {
  size_t size;
  unsigned int magic, version;
  float estimatedTime;
} ncclSimInfo_t;
typedef void* cudaStream_t;
typedef struct ncclComm* ncclComm_t;

#define NCCL_SPLIT_NOCOLOR -1
static const int kVersion = 23007;  // annoncée : NCCL 2.30.7

namespace {

// --- Journal (NCCL_DEBUG=INFO|WARN) -------------------------------------------------
int debug_level() {
  static int lvl = [] {
    const char* d = getenv("NCCL_DEBUG");
    if (!d) return 0;
    std::string s(d);
    for (auto& c : s) c = (char)toupper(c);
    return s == "INFO" || s == "TRACE" ? 2 : s == "WARN" ? 1 : 0;
  }();
  return lvl;
}
void log_info(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void log_info(const char* fmt, ...) {
  if (debug_level() < 2) return;
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  fprintf(stderr, "%d NCCL INFO [gpuemu] %s\n", (int)getpid(), buf);
}

// Objets par thread sans destructeur : utilisables pendant la sortie du processus (destructeurs
// globaux de PyTorch qui appellent encore NCCL après la destruction des thread_local ordinaires)
template <class T>
struct TlsBox {
  T* p;
  T& get() {
    if (!p) p = new T();
    return *p;
  }
};
thread_local TlsBox<std::string> t_last_error_box;
#define t_last_error (t_last_error_box.get())
ncclResult_t fail(ncclResult_t r, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
ncclResult_t fail(ncclResult_t r, const char* fmt, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  t_last_error = buf;
  if (debug_level() >= 1) fprintf(stderr, "%d NCCL WARN [gpuemu] %s\n", (int)getpid(), buf);
  return r;
}

// --- Points d'entrée du pilote CUDA émulé (libcuda de gpuemu) ----------------------
struct Driver {
  int (*ctx_get_device)(int*) = nullptr;
  int (*mem_alloc)(uint64_t*, size_t) = nullptr;
  int (*mem_free)(uint64_t) = nullptr;
  int (*capture_active)() = nullptr;
  int (*is_capturing)(void*, int*) = nullptr;
  int (*enqueue)(void*, void (*)(void*), void*, void (*)(void*)) = nullptr;
};
const Driver& drv() {
  static const Driver d = [] {
    Driver x;
    x.ctx_get_device = (int (*)(int*))dlsym(RTLD_DEFAULT, "cuCtxGetDevice");
    x.mem_alloc = (int (*)(uint64_t*, size_t))dlsym(RTLD_DEFAULT, "cuMemAlloc_v2");
    x.mem_free = (int (*)(uint64_t))dlsym(RTLD_DEFAULT, "cuMemFree_v2");
    x.capture_active = (int (*)())dlsym(RTLD_DEFAULT, "gpuemu_capture_active");
    x.is_capturing = (int (*)(void*, int*))dlsym(RTLD_DEFAULT, "cuStreamIsCapturing");
    x.enqueue = (int (*)(void*, void (*)(void*), void*, void (*)(void*)))dlsym(RTLD_DEFAULT, "gpuemu_enqueue");
    return x;
  }();
  return d;
}

// --- Segment partagé ------------------------------------------------------------------
constexpr char kIdMagic[16] = "GPUEMU-NCCL-ID1";
constexpr int kMaxRanks = 512;
constexpr size_t kSlot = 4u << 20;  // tranche par rang pour les collectives
constexpr size_t kChan = 1u << 20;  // tampon circulaire par paire (src, dst)

struct RankInfo {
  std::atomic<int32_t> pid;
  int32_t dev;
  int32_t color, key;  // ncclCommSplit
};

struct Shared {
  std::atomic<uint32_t> attached;
  std::atomic<uint32_t> abort;
  uint32_t nranks;
  uint32_t pad;
  alignas(64) std::atomic<uint64_t> bar_count;
  alignas(64) std::atomic<uint64_t> bar_gen;
  alignas(64) RankInfo info[kMaxRanks];
};

struct Chan {  // tampon circulaire src -> dst
  alignas(64) std::atomic<uint64_t> head;  // octets écrits
  alignas(64) std::atomic<uint64_t> tail;  // octets lus
};

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

struct Layout {
  size_t chans_off, slots_off, data_off, total;
  explicit Layout(int n) {
    chans_off = align_up(sizeof(Shared), 4096);
    size_t chans_sz = align_up(sizeof(Chan) * (size_t)n * n, 4096);
    slots_off = chans_off + chans_sz;
    data_off = slots_off + kSlot * (size_t)n;
    total = data_off + kChan * (size_t)n * n;
  }
};

}  // namespace

// --- Communicateur ------------------------------------------------------------------
struct ncclComm {
  int rank = 0, nranks = 1, dev = 0;
  ncclUniqueId id;
  std::string shm_name;
  uint8_t* base = nullptr;
  size_t size = 0;
  Shared* sh = nullptr;
  Layout lay{1};
  uint32_t split_seq = 0;
  std::atomic<int> async_error{ncclSuccess};
  bool aborted = false;
  std::map<int, std::pair<double, const void*>> premul;  // opérations PreMulSum : scalaire immédiat ou pointeur device
  std::map<int, ncclDataType_t> premul_type;
  int next_op = ncclNumOps;

  Chan* chan(int src, int dst) { return (Chan*)(base + lay.chans_off) + (size_t)src * nranks + dst; }
  uint8_t* chan_data(int src, int dst) { return base + lay.data_off + kChan * ((size_t)src * nranks + dst); }
  uint8_t* slot(int r) { return base + lay.slots_off + kSlot * (size_t)r; }
};

namespace {

uint64_t now_ms() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000 + (uint64_t)t.tv_nsec / 1000000;
}

// Attente active puis passive ; vérifie l'abandon et la présence des autres processus
template <class Pred>
ncclResult_t wait_until(ncclComm* c, Pred done, const char* what) {
  uint64_t t0 = now_ms(), last_check = t0;
  for (uint64_t spins = 0;; spins++) {
    if (done()) return ncclSuccess;
    if (spins < 2000) {
      __builtin_ia32_pause();
      continue;
    }
    if (spins < 4000) {
      sched_yield();
      continue;
    }
    struct timespec ts = {0, 50000};
    nanosleep(&ts, nullptr);
    uint64_t t = now_ms();
    if (t - last_check >= 200) {
      last_check = t;
      if (c->sh->abort.load()) {
        c->async_error = ncclRemoteError;
        return fail(ncclRemoteError, "communicateur interrompu (ncclCommAbort) pendant %s", what);
      }
      for (int r = 0; r < c->nranks; r++) {
        int pid = c->sh->info[r].pid.load();
        if (pid > 0 && pid != getpid() && kill(pid, 0) != 0 && errno == ESRCH) {
          c->async_error = ncclRemoteError;
          return fail(ncclRemoteError, "le rang %d (processus %d) s'est terminé pendant %s", r, pid, what);
        }
      }
      static const uint64_t timeout = (uint64_t)atoll(getenv("GPUEMU_NCCL_TIMEOUT") ? getenv("GPUEMU_NCCL_TIMEOUT") : "0") * 1000;
      if (timeout && t - t0 > timeout) {
        c->async_error = ncclTimeout;
        return fail(ncclTimeout, "délai dépassé pendant %s (GPUEMU_NCCL_TIMEOUT)", what);
      }
    }
  }
}

ncclResult_t barrier(ncclComm* c, const char* what) {
  if (c->nranks == 1) return ncclSuccess;
  Shared* sh = c->sh;
  uint64_t gen = sh->bar_gen.load(std::memory_order_acquire);
  if (sh->bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == (uint64_t)c->nranks) {
    sh->bar_count.store(0, std::memory_order_relaxed);
    sh->bar_gen.fetch_add(1, std::memory_order_release);
    return ncclSuccess;
  }
  return wait_until(c, [&] { return sh->bar_gen.load(std::memory_order_acquire) != gen; }, what);
}

// --- Types de données et réductions ---------------------------------------------------
size_t type_size(ncclDataType_t t) {
  switch (t) {
    case ncclInt8: case ncclUint8: case ncclFloat8e4m3: case ncclFloat8e5m2: return 1;
    case ncclFloat16: case ncclBfloat16: return 2;
    case ncclInt32: case ncclUint32: case ncclFloat32: return 4;
    case ncclInt64: case ncclUint64: case ncclFloat64: return 8;
    default: return 0;
  }
}

float h2f(uint16_t h) {
  uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      e = 127 - 15 + 1;
      while (!(m & 0x400)) { m <<= 1; e--; }
      u = s | (e << 23) | ((m & 0x3ff) << 13);
    }
  } else if (e == 31) u = s | 0x7f800000 | (m << 13);
  else u = s | ((e + 127 - 15) << 23) | (m << 13);
  float f;
  memcpy(&f, &u, 4);
  return f;
}
uint16_t f2h(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000;
  int32_t e = (int32_t)((u >> 23) & 0xff) - 127 + 15;
  uint32_t m = u & 0x7fffff;
  if (((u >> 23) & 0xff) == 0xff) return (uint16_t)(s | 0x7c00 | (m ? 0x200 : 0));
  if (e >= 31) return (uint16_t)(s | 0x7c00);
  if (e <= 0) {
    if (e < -10) return (uint16_t)s;
    m |= 0x800000;
    uint32_t shift = (uint32_t)(14 - e);
    uint32_t hm = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (hm & 1))) hm++;
    return (uint16_t)(s | hm);
  }
  uint32_t hm = m >> 13, rem = m & 0x1fff;
  uint32_t r = s | ((uint32_t)e << 10) | hm;
  if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) r++;
  return (uint16_t)r;
}
float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
uint16_t f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
// FP8 (OCP) : e4m3 (biais 7, pas d'infini, NaN = S.1111.111) et e5m2 (biais 15)
float fp8_to_f(uint8_t v, bool e4m3) {
  int eb = e4m3 ? 4 : 5, mb = 7 - eb, bias = e4m3 ? 7 : 15;
  int s = v >> 7, e = (v >> mb) & ((1 << eb) - 1), m = v & ((1 << mb) - 1);
  float r;
  if (e4m3 && e == 15 && m == 7) r = NAN;
  else if (!e4m3 && e == 31) r = m ? NAN : INFINITY;
  else if (e == 0) r = std::ldexp((float)m, 1 - bias - mb);
  else r = std::ldexp(1.f + (float)m / (float)(1 << mb), e - bias);
  return s ? -r : r;
}
uint8_t f_to_fp8(float f, bool e4m3) {
  // Recherche du plus proche (256 valeurs) : simple et exact (arrondi au plus proche, pair)
  if (std::isnan(f)) return e4m3 ? 0x7f : 0x7e;
  uint8_t best = 0;
  float bd = INFINITY;
  for (int v = 0; v < 256; v++) {
    float x = fp8_to_f((uint8_t)v, e4m3);
    if (std::isnan(x)) continue;
    float d = std::fabs(x - f);
    if (d < bd || (d == bd && !(v & 1))) { bd = d; best = (uint8_t)v; }
  }
  return best;
}

template <class T>
void reduce_typed(T* dst, const T* src, size_t n, int op) {
  switch (op) {
    case ncclProd: for (size_t i = 0; i < n; i++) dst[i] = (T)(dst[i] * src[i]); break;
    case ncclMax: for (size_t i = 0; i < n; i++) dst[i] = std::max(dst[i], src[i]); break;
    case ncclMin: for (size_t i = 0; i < n; i++) dst[i] = std::min(dst[i], src[i]); break;
    default: for (size_t i = 0; i < n; i++) dst[i] = (T)(dst[i] + src[i]); break;
  }
}

// Réduction sur des types « stockés » convertis en float
template <float (*Load)(uint16_t), uint16_t (*Store)(float)>
void reduce_16(uint16_t* dst, const uint16_t* src, size_t n, int op) {
  for (size_t i = 0; i < n; i++) {
    float a = Load(dst[i]), b = Load(src[i]), r;
    switch (op) {
      case ncclProd: r = a * b; break;
      case ncclMax: r = std::max(a, b); break;
      case ncclMin: r = std::min(a, b); break;
      default: r = a + b;
    }
    dst[i] = Store(r);
  }
}

void reduce_fp8(uint8_t* dst, const uint8_t* src, size_t n, int op, bool e4m3) {
  for (size_t i = 0; i < n; i++) {
    float a = fp8_to_f(dst[i], e4m3), b = fp8_to_f(src[i], e4m3), r;
    switch (op) {
      case ncclProd: r = a * b; break;
      case ncclMax: r = std::max(a, b); break;
      case ncclMin: r = std::min(a, b); break;
      default: r = a + b;
    }
    dst[i] = f_to_fp8(r, e4m3);
  }
}

// dst = dst (op) src, n éléments
void reduce_into(void* dst, const void* src, size_t n, ncclDataType_t t, int op) {
  switch (t) {
    case ncclInt8: reduce_typed((int8_t*)dst, (const int8_t*)src, n, op); break;
    case ncclUint8: reduce_typed((uint8_t*)dst, (const uint8_t*)src, n, op); break;
    case ncclInt32: reduce_typed((int32_t*)dst, (const int32_t*)src, n, op); break;
    case ncclUint32: reduce_typed((uint32_t*)dst, (const uint32_t*)src, n, op); break;
    case ncclInt64: reduce_typed((int64_t*)dst, (const int64_t*)src, n, op); break;
    case ncclUint64: reduce_typed((uint64_t*)dst, (const uint64_t*)src, n, op); break;
    case ncclFloat32: reduce_typed((float*)dst, (const float*)src, n, op); break;
    case ncclFloat64: reduce_typed((double*)dst, (const double*)src, n, op); break;
    case ncclFloat16: reduce_16<h2f, f2h>((uint16_t*)dst, (const uint16_t*)src, n, op); break;
    case ncclBfloat16: reduce_16<bf2f, f2bf>((uint16_t*)dst, (const uint16_t*)src, n, op); break;
    case ncclFloat8e4m3: reduce_fp8((uint8_t*)dst, (const uint8_t*)src, n, op, true); break;
    case ncclFloat8e5m2: reduce_fp8((uint8_t*)dst, (const uint8_t*)src, n, op, false); break;
    default: break;
  }
}

// x *= s (moyenne : s = 1/n ; PreMulSum : s = scalaire). Entiers : division entière pour la moyenne.
void scale(void* p, size_t n, ncclDataType_t t, double s, bool avg_div, int nranks) {
  switch (t) {
#define INT_CASE(E, T)                                                           \
  case E:                                                                         \
    for (size_t i = 0; i < n; i++)                                                \
      ((T*)p)[i] = avg_div ? (T)(((T*)p)[i] / (T)nranks) : (T)(((T*)p)[i] * s);   \
    break;
    INT_CASE(ncclInt8, int8_t) INT_CASE(ncclUint8, uint8_t) INT_CASE(ncclInt32, int32_t)
    INT_CASE(ncclUint32, uint32_t) INT_CASE(ncclInt64, int64_t) INT_CASE(ncclUint64, uint64_t)
#undef INT_CASE
    case ncclFloat32: for (size_t i = 0; i < n; i++) ((float*)p)[i] = (float)(((float*)p)[i] * s); break;
    case ncclFloat64: for (size_t i = 0; i < n; i++) ((double*)p)[i] *= s; break;
    case ncclFloat16: for (size_t i = 0; i < n; i++) ((uint16_t*)p)[i] = f2h((float)(h2f(((uint16_t*)p)[i]) * s)); break;
    case ncclBfloat16: for (size_t i = 0; i < n; i++) ((uint16_t*)p)[i] = f2bf((float)(bf2f(((uint16_t*)p)[i]) * s)); break;
    case ncclFloat8e4m3:
    case ncclFloat8e5m2: {
      bool e4 = t == ncclFloat8e4m3;
      for (size_t i = 0; i < n; i++) ((uint8_t*)p)[i] = f_to_fp8((float)(fp8_to_f(((uint8_t*)p)[i], e4) * s), e4);
      break;
    }
    default: break;
  }
}

double read_scalar(const void* p, ncclDataType_t t) {
  switch (t) {
    case ncclInt8: return *(const int8_t*)p;
    case ncclUint8: return *(const uint8_t*)p;
    case ncclInt32: return *(const int32_t*)p;
    case ncclUint32: return *(const uint32_t*)p;
    case ncclInt64: return (double)*(const int64_t*)p;
    case ncclUint64: return (double)*(const uint64_t*)p;
    case ncclFloat16: return h2f(*(const uint16_t*)p);
    case ncclBfloat16: return bf2f(*(const uint16_t*)p);
    case ncclFloat32: return *(const float*)p;
    case ncclFloat64: return *(const double*)p;
    case ncclFloat8e4m3: return fp8_to_f(*(const uint8_t*)p, true);
    case ncclFloat8e5m2: return fp8_to_f(*(const uint8_t*)p, false);
    default: return 1.0;
  }
}

// Opération de base (somme, ...) et pré-multiplication éventuelle d'une opération utilisateur
struct OpInfo {
  int base = ncclSum;
  bool avg = false;
  bool premul = false;
  double scalar = 1.0;
};
bool op_info(ncclComm* c, int op, ncclDataType_t t, OpInfo* o) {
  if (op >= ncclSum && op < ncclNumOps) {
    o->base = op == ncclAvg ? ncclSum : op;
    o->avg = op == ncclAvg;
    return true;
  }
  auto it = c->premul.find(op);
  if (it == c->premul.end()) return false;
  o->base = ncclSum;
  o->premul = true;
  o->scalar = it->second.second ? read_scalar(it->second.second, c->premul_type[op]) : it->second.first;
  return true;
}

// Réduction de nranks sources (même taille) dans dst, ordre 0..n-1
void reduce_sources(ncclComm* c, void* dst, const std::vector<const uint8_t*>& srcs, size_t n, ncclDataType_t t, const OpInfo& o) {
  size_t bytes = n * type_size(t);
  if (o.premul) {
    std::vector<uint8_t> tmp(bytes);
    memcpy(dst, srcs[0], bytes);
    scale(dst, n, t, o.scalar, false, c->nranks);
    for (size_t r = 1; r < srcs.size(); r++) {
      memcpy(tmp.data(), srcs[r], bytes);
      scale(tmp.data(), n, t, o.scalar, false, c->nranks);
      reduce_into(dst, tmp.data(), n, t, ncclSum);
    }
    return;
  }
  if (dst != srcs[0]) memmove(dst, srcs[0], bytes);
  for (size_t r = 1; r < srcs.size(); r++) reduce_into(dst, srcs[r], n, t, o.base);
  if (o.avg) {
    bool is_int = t <= ncclUint64;
    scale(dst, n, t, 1.0 / c->nranks, is_int, c->nranks);
  }
}

// --- Collectives (tranches de kSlot octets) -------------------------------------------
ncclResult_t check_comm(ncclComm* c) {
  if (!c) return fail(ncclInvalidArgument, "communicateur nul");
  if (c->aborted) return fail(ncclInvalidUsage, "communicateur interrompu");
  if (c->async_error != ncclSuccess) return (ncclResult_t)c->async_error.load();
  return ncclSuccess;
}

ncclResult_t do_allreduce(ncclComm* c, const void* send, void* recv, size_t count, ncclDataType_t t, int op, int root, bool all) {
  size_t es = type_size(t);
  OpInfo o;
  if (!es) return fail(ncclInvalidArgument, "type de données invalide %d", (int)t);
  if (!op_info(c, op, t, &o)) return fail(ncclInvalidArgument, "opération de réduction invalide %d", op);
  if (c->nranks == 1) {
    if (all || c->rank == root) {
      if (send != recv) memmove(recv, send, count * es);
      if (o.premul) scale(recv, count, t, o.scalar, false, 1);
    }
    return ncclSuccess;
  }
  size_t per = kSlot / es;
  for (size_t off = 0; off < count; off += per) {
    size_t n = std::min(per, count - off);
    memcpy(c->slot(c->rank), (const uint8_t*)send + off * es, n * es);
    if (ncclResult_t r = barrier(c, "une réduction")) return r;
    if (all || c->rank == root) {
      std::vector<const uint8_t*> srcs;
      for (int k = 0; k < c->nranks; k++) srcs.push_back(c->slot(k));
      reduce_sources(c, (uint8_t*)recv + off * es, srcs, n, t, o);
    }
    if (ncclResult_t r = barrier(c, "une réduction")) return r;
  }
  return ncclSuccess;
}

ncclResult_t do_broadcast(ncclComm* c, const void* send, void* recv, size_t count, ncclDataType_t t, int root) {
  size_t es = type_size(t);
  if (!es) return fail(ncclInvalidArgument, "type de données invalide %d", (int)t);
  if (root < 0 || root >= c->nranks) return fail(ncclInvalidArgument, "racine %d invalide", root);
  if (c->nranks == 1) {
    if (send != recv) memmove(recv, send, count * es);
    return ncclSuccess;
  }
  size_t bytes = count * es;
  for (size_t off = 0; off < bytes; off += kSlot) {
    size_t n = std::min(kSlot, bytes - off);
    if (c->rank == root) memcpy(c->slot(root), (const uint8_t*)send + off, n);
    if (ncclResult_t r = barrier(c, "une diffusion")) return r;
    if (c->rank == root) {
      if (send != recv) memmove((uint8_t*)recv + off, (const uint8_t*)send + off, n);
    } else {
      memcpy((uint8_t*)recv + off, c->slot(root), n);
    }
    if (ncclResult_t r = barrier(c, "une diffusion")) return r;
  }
  return ncclSuccess;
}

// all_gather (root < 0) ou gather vers root
ncclResult_t do_allgather(ncclComm* c, const void* send, void* recv, size_t count, ncclDataType_t t, int root) {
  size_t es = type_size(t);
  if (!es) return fail(ncclInvalidArgument, "type de données invalide %d", (int)t);
  size_t bytes = count * es;
  if (c->nranks == 1) {
    if (root <= 0 && (const void*)((uint8_t*)recv) != send) memmove(recv, send, bytes);
    return ncclSuccess;
  }
  for (size_t off = 0; off < bytes; off += kSlot) {
    size_t n = std::min(kSlot, bytes - off);
    memcpy(c->slot(c->rank), (const uint8_t*)send + off, n);
    if (ncclResult_t r = barrier(c, "un rassemblement")) return r;
    if (root < 0 || c->rank == root)
      for (int k = 0; k < c->nranks; k++) memcpy((uint8_t*)recv + (size_t)k * bytes + off, c->slot(k), n);
    if (ncclResult_t r = barrier(c, "un rassemblement")) return r;
  }
  return ncclSuccess;
}

// reduce_scatter : rang r reçoit la réduction des segments r ; alltoall : rang r reçoit les segments r de chacun ;
// scatter : rang r reçoit le segment r de la racine
enum class Exch { ReduceScatter, AllToAll, Scatter };
ncclResult_t do_exchange(ncclComm* c, const void* send, void* recv, size_t count, ncclDataType_t t, int op, int root, Exch kind) {
  size_t es = type_size(t);
  if (!es) return fail(ncclInvalidArgument, "type de données invalide %d", (int)t);
  OpInfo o;
  if (kind == Exch::ReduceScatter && !op_info(c, op, t, &o)) return fail(ncclInvalidArgument, "opération de réduction invalide %d", op);
  size_t bytes = count * es;
  int n = c->nranks;
  if (n == 1) {
    if (send != recv) memmove(recv, send, bytes);
    if (kind == Exch::ReduceScatter && o.premul) scale(recv, count, t, o.scalar, false, 1);
    return ncclSuccess;
  }
  size_t piece = kSlot / (size_t)n / es * es;  // octets par destination dans une tranche
  for (size_t off = 0; off < bytes; off += piece) {
    size_t len = std::min(piece, bytes - off);
    if (kind != Exch::Scatter || c->rank == root)
      for (int d = 0; d < n; d++) memcpy(c->slot(c->rank) + (size_t)d * piece, (const uint8_t*)send + (size_t)d * bytes + off, len);
    if (ncclResult_t r = barrier(c, "un échange")) return r;
    uint8_t* out = (uint8_t*)recv + off;
    if (kind == Exch::ReduceScatter) {
      std::vector<const uint8_t*> srcs;
      for (int k = 0; k < n; k++) srcs.push_back(c->slot(k) + (size_t)c->rank * piece);
      reduce_sources(c, out, srcs, len / es, t, o);
    } else if (kind == Exch::AllToAll) {
      for (int k = 0; k < n; k++) memcpy((uint8_t*)recv + (size_t)k * bytes + off, c->slot(k) + (size_t)c->rank * piece, len);
    } else {
      memcpy(out, c->slot(root) + (size_t)c->rank * piece, len);
    }
    if (ncclResult_t r = barrier(c, "un échange")) return r;
  }
  return ncclSuccess;
}

// --- Point à point (tampons circulaires) ------------------------------------------------
struct P2P {
  bool send;
  ncclComm* c;
  int peer;
  uint8_t* buf;
  size_t bytes, done;
};

// Fait progresser une opération ; renvoie true si terminée
bool p2p_progress(P2P& p) {
  int src = p.send ? p.c->rank : p.peer, dst = p.send ? p.peer : p.c->rank;
  Chan* ch = p.c->chan(src, dst);
  uint8_t* data = p.c->chan_data(src, dst);
  while (p.done < p.bytes) {
    uint64_t head = ch->head.load(std::memory_order_acquire), tail = ch->tail.load(std::memory_order_acquire);
    size_t avail = p.send ? kChan - (size_t)(head - tail) : (size_t)(head - tail);
    if (!avail) return false;
    uint64_t pos = p.send ? head : tail;
    size_t at = (size_t)(pos % kChan);
    size_t n = std::min({avail, p.bytes - p.done, kChan - at});
    if (p.send) {
      memcpy(data + at, p.buf + p.done, n);
      ch->head.store(head + n, std::memory_order_release);
    } else {
      memcpy(p.buf + p.done, data + at, n);
      ch->tail.store(tail + n, std::memory_order_release);
    }
    p.done += n;
  }
  return true;
}

ncclResult_t run_p2p(std::vector<P2P>& ops) {
  if (ops.empty()) return ncclSuccess;
  for (auto& p : ops) {
    if (p.peer < 0 || p.peer >= p.c->nranks) return fail(ncclInvalidArgument, "pair %d invalide", p.peer);
    if (p.peer == p.c->rank) return fail(ncclInvalidUsage, "send/recv vers soi-même non supporté");
  }
  return wait_until(ops[0].c, [&] {
    bool all = true;
    for (auto& p : ops) all = p2p_progress(p) && all;
    return all;
  }, "un échange point à point");
}

// --- Groupes et exécution différée ----------------------------------------------------------
struct PendingOp {
  ncclComm* comm;
  void* stream;
  std::function<ncclResult_t()> coll;  // collective (vide pour send/recv)
  bool is_p2p = false;
  P2P p2p{};
};
thread_local int t_group_depth = 0;
thread_local TlsBox<std::vector<PendingOp>> t_pending_box;
#define t_pending (t_pending_box.get())

ncclResult_t execute(std::vector<PendingOp>& ops) {
  std::vector<P2P> p2p;
  for (auto& o : ops)
    if (o.is_p2p) p2p.push_back(o.p2p);
  if (ncclResult_t r = run_p2p(p2p)) return r;
  for (auto& o : ops)
    if (!o.is_p2p)
      if (ncclResult_t r = o.coll()) return r;
  return ncclSuccess;
}

// Exécute maintenant, ou enregistre dans le graphe CUDA si le flux est en capture
ncclResult_t submit(std::vector<PendingOp> ops) {
  if (ops.empty()) return ncclSuccess;
  const Driver& d = drv();
  void* stream = ops[0].stream;
  int st = 0;
  if (d.capture_active && d.capture_active() > 0 && d.is_capturing && d.enqueue && d.is_capturing(stream, &st) == 0 && st == 1) {
    auto* saved = new std::vector<PendingOp>(std::move(ops));
    d.enqueue(stream, [](void* p) {
      auto& v = *(std::vector<PendingOp>*)p;
      std::vector<PendingOp> copy = v;
      if (ncclResult_t r = execute(copy)) v[0].comm->async_error = r;
    }, saved, [](void* p) { delete (std::vector<PendingOp>*)p; });
    return ncclSuccess;
  }
  ncclResult_t r = execute(ops);
  if (r != ncclSuccess && r != ncclInvalidArgument && r != ncclInvalidUsage) ops[0].comm->async_error = r;
  return r;
}

ncclResult_t enqueue_op(PendingOp op) {
  if (ncclResult_t r = check_comm(op.comm)) return r;
  if (t_group_depth > 0) {
    t_pending.push_back(std::move(op));
    return ncclSuccess;
  }
  std::vector<PendingOp> v;
  v.push_back(std::move(op));
  return submit(std::move(v));
}

PendingOp coll(ncclComm_t comm, cudaStream_t s, std::function<ncclResult_t()> f) {
  PendingOp o;
  o.comm = comm;
  o.stream = s;
  o.coll = std::move(f);
  return o;
}

// --- Création des communicateurs ------------------------------------------------------------
std::string shm_name_for(const ncclUniqueId& id) {
  uint64_t key;
  memcpy(&key, id.internal + 16, 8);
  char b[96];
  snprintf(b, sizeof b, "/gpuemu-nccl-%u-%016llx", (unsigned)getuid(), (unsigned long long)key);
  return b;
}

int current_device() {
  int dev = 0;
  if (drv().ctx_get_device) drv().ctx_get_device(&dev);
  return dev;
}

std::mutex g_comms_mu;
std::vector<ncclComm*>& live_comms() {
  static auto* v = new std::vector<ncclComm*>();
  return *v;
}
void register_comm(ncclComm* c) {
  std::lock_guard<std::mutex> lk(g_comms_mu);
  live_comms().push_back(c);
}
// Retire le communicateur du registre ; faux s'il était inconnu (déjà détruit)
bool unregister_comm(ncclComm* c) {
  std::lock_guard<std::mutex> lk(g_comms_mu);
  auto& v = live_comms();
  auto it = std::find(v.begin(), v.end(), c);
  if (it == v.end()) return false;
  v.erase(it);
  return true;
}

ncclResult_t init_rank(ncclComm_t* out, int nranks, const ncclUniqueId& id, int rank, const char* name_override = nullptr) {
  if (!out) return fail(ncclInvalidArgument, "pointeur de communicateur nul");
  if (nranks < 1 || nranks > kMaxRanks) return fail(ncclInvalidArgument, "nombre de rangs %d invalide (max %d)", nranks, kMaxRanks);
  if (rank < 0 || rank >= nranks) return fail(ncclInvalidArgument, "rang %d invalide", rank);
  if (memcmp(id.internal, kIdMagic, sizeof kIdMagic) != 0)
    return fail(ncclInvalidArgument, "identifiant unique invalide (non produit par ncclGetUniqueId de gpuemu)");
  auto c = std::make_unique<ncclComm>();
  c->rank = rank;
  c->nranks = nranks;
  c->id = id;
  c->dev = current_device();
  c->lay = Layout(nranks);
  c->size = c->lay.total;
  c->shm_name = name_override ? name_override : shm_name_for(id);
  int fd = shm_open(c->shm_name.c_str(), O_CREAT | O_RDWR, 0600);
  if (fd < 0) return fail(ncclSystemError, "shm_open(%s) : %s", c->shm_name.c_str(), strerror(errno));
  struct stat stt;
  if (fstat(fd, &stt) == 0 && (size_t)stt.st_size < c->size && ftruncate(fd, (off_t)c->size) != 0) {
    close(fd);
    return fail(ncclSystemError, "ftruncate : %s", strerror(errno));
  }
  void* p = mmap(nullptr, c->size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return fail(ncclSystemError, "mmap : %s", strerror(errno));
  c->base = (uint8_t*)p;
  c->sh = (Shared*)p;
  c->sh->info[rank].dev = c->dev;
  c->sh->info[rank].pid.store(getpid());
  c->sh->attached.fetch_add(1);
  log_info("ncclCommInitRank : rang %d/%d, GPU %d, segment %s", rank, nranks, c->dev, c->shm_name.c_str());
  ncclComm* cp = c.get();
  ncclResult_t r = wait_until(cp, [&] { return cp->sh->attached.load() >= (uint32_t)nranks; }, "l'initialisation du communicateur");
  if (r != ncclSuccess) {
    munmap(c->base, c->size);
    return r;
  }
  if (ncclResult_t br = barrier(cp, "l'initialisation du communicateur")) {
    munmap(c->base, c->size);
    return br;
  }
  if (rank == 0) shm_unlink(c->shm_name.c_str());  // tous les rangs sont attachés : le nom n'est plus nécessaire
  register_comm(c.get());
  *out = c.release();
  return ncclSuccess;
}

void destroy(ncclComm* c, bool abort) {
  if (!c || !unregister_comm(c)) return;
  log_info("%s : rang %d/%d", abort ? "ncclCommAbort" : "ncclCommDestroy", c->rank, c->nranks);
  if (abort && c->sh) c->sh->abort.store(1);
  if (c->base) munmap(c->base, c->size);
  delete c;
}

}  // namespace

// ===========================================================================================
// API NCCL
// ===========================================================================================
API ncclResult_t ncclGetVersion(int* v) {
  if (!v) return ncclInvalidArgument;
  *v = kVersion;
  return ncclSuccess;
}

API const char* ncclGetErrorString(ncclResult_t r) {
  switch (r) {
    case ncclSuccess: return "no error";
    case ncclUnhandledCudaError: return "unhandled cuda error (run with NCCL_DEBUG=INFO for details)";
    case ncclSystemError: return "unhandled system error (run with NCCL_DEBUG=INFO for details)";
    case ncclInternalError: return "internal error - please report this issue to the NCCL developers";
    case ncclInvalidArgument: return "invalid argument (run with NCCL_DEBUG=WARN for details)";
    case ncclInvalidUsage: return "invalid usage (run with NCCL_DEBUG=WARN for details)";
    case ncclRemoteError: return "remote process exited or there was a network error";
    case ncclInProgress: return "NCCL operation in progress";
    case ncclTimeout: return "NCCL operation timed out";
    default: return "unknown result code";
  }
}

API const char* ncclGetLastError(ncclComm_t) { return t_last_error.c_str(); }

API ncclResult_t ncclGetUniqueId(ncclUniqueId* id) {
  if (!id) return ncclInvalidArgument;
  memset(id->internal, 0, sizeof id->internal);
  memcpy(id->internal, kIdMagic, sizeof kIdMagic);
  std::random_device rd;
  uint64_t key = ((uint64_t)rd() << 32) ^ rd() ^ ((uint64_t)getpid() << 16) ^ (uint64_t)now_ms();
  memcpy(id->internal + 16, &key, 8);
  return ncclSuccess;
}

API ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId id, int rank) { return init_rank(comm, nranks, id, rank); }
API ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId id, int rank, void* config) {
  return init_rank(comm, nranks, id, rank);
}
API ncclResult_t ncclCommInitRankScalable(ncclComm_t* comm, int nranks, int rank, int nId, ncclUniqueId* ids, void* config) {
  if (!ids || nId < 1) return fail(ncclInvalidArgument, "identifiants manquants");
  return init_rank(comm, nranks, ids[0], rank);
}
API ncclResult_t ncclCommInitAll(ncclComm_t* comms, int ndev, const int* devlist) {
  // Plusieurs rangs dans un seul processus (un fil) : non supporté par cette implémentation
  if (ndev == 1 && comms) {
    ncclUniqueId id;
    ncclGetUniqueId(&id);
    return init_rank(comms, 1, id, 0);
  }
  return fail(ncclInvalidUsage, "gpuemu : ncclCommInitAll (plusieurs GPU dans un même processus) non supporté ; "
                                "utilisez un processus par GPU (torchrun, DistributedDataParallel)");
}
API ncclResult_t ncclCommGetUniqueId(ncclComm_t comm, ncclUniqueId* id) {
  if (!comm || !id) return ncclInvalidArgument;
  *id = comm->id;
  return ncclSuccess;
}

API ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, void* config) {
  if (ncclResult_t r = check_comm(comm)) return r;
  if (!newcomm) return ncclInvalidArgument;
  RankInfo* info = comm->sh->info;
  info[comm->rank].color = color;
  info[comm->rank].key = key;
  if (ncclResult_t r = barrier(comm, "ncclCommSplit")) return r;
  std::vector<std::pair<std::pair<int, int>, int>> members;  // ((clé, rang), rang)
  for (int r = 0; r < comm->nranks; r++)
    if (info[r].color == color) members.push_back({{info[r].key, r}, r});
  if (ncclResult_t r = barrier(comm, "ncclCommSplit")) return r;
  uint32_t seq = comm->split_seq++;
  if (color == NCCL_SPLIT_NOCOLOR) {
    *newcomm = nullptr;
    return ncclSuccess;
  }
  std::sort(members.begin(), members.end());
  int newrank = 0;
  for (size_t i = 0; i < members.size(); i++)
    if (members[i].second == comm->rank) newrank = (int)i;
  ncclUniqueId id = comm->id;
  uint64_t k;
  memcpy(&k, id.internal + 16, 8);
  k = k * 0x9e3779b97f4a7c15ull + ((uint64_t)seq << 32) + (uint32_t)color + 1;
  memcpy(id.internal + 16, &k, 8);
  return init_rank(newcomm, (int)members.size(), id, newrank);
}
API ncclResult_t ncclCommShrink(ncclComm_t comm, int* exclude, int nexclude, ncclComm_t* newcomm, void* config, int flags) {
  if (!comm) return ncclInvalidArgument;
  bool excluded = false;
  for (int i = 0; i < nexclude; i++) excluded = excluded || exclude[i] == comm->rank;
  return ncclCommSplit(comm, excluded ? NCCL_SPLIT_NOCOLOR : 0, comm->rank, newcomm, config);
}
API ncclResult_t ncclCommGrow(ncclComm_t comm, int nranks, const ncclUniqueId* id, int rank, ncclComm_t* newcomm, void* config) {
  return fail(ncclInvalidUsage, "gpuemu : ncclCommGrow non supporté");
}

API ncclResult_t ncclCommFinalize(ncclComm_t comm) {
  if (!comm) return ncclInvalidArgument;
  log_info("ncclCommFinalize : rang %d/%d", comm->rank, comm->nranks);
  if (comm->aborted || comm->async_error != ncclSuccess) return ncclSuccess;
  return barrier(comm, "ncclCommFinalize");
}
API ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  destroy(comm, false);
  return ncclSuccess;
}
API ncclResult_t ncclCommAbort(ncclComm_t comm) {
  destroy(comm, true);
  return ncclSuccess;
}
API ncclResult_t ncclCommRevoke(ncclComm_t comm, int flags) {
  if (comm && comm->sh) comm->sh->abort.store(1);
  return ncclSuccess;
}
API ncclResult_t ncclCommSuspend(ncclComm_t, int) { return ncclSuccess; }
API ncclResult_t ncclCommResume(ncclComm_t) { return ncclSuccess; }
API ncclResult_t ncclCommGetAsyncError(ncclComm_t comm, ncclResult_t* err) {
  if (!comm || !err) return ncclInvalidArgument;
  *err = (ncclResult_t)comm->async_error.load();
  return ncclSuccess;
}
API ncclResult_t ncclCommCount(const ncclComm_t comm, int* count) {
  if (!comm || !count) return ncclInvalidArgument;
  *count = comm->nranks;
  return ncclSuccess;
}
API ncclResult_t ncclCommCuDevice(const ncclComm_t comm, int* dev) {
  if (!comm || !dev) return ncclInvalidArgument;
  *dev = comm->dev;
  return ncclSuccess;
}
API ncclResult_t ncclCommUserRank(const ncclComm_t comm, int* rank) {
  if (!comm || !rank) return ncclInvalidArgument;
  *rank = comm->rank;
  return ncclSuccess;
}
API ncclResult_t ncclCommMemStats(ncclComm_t comm, int stat, uint64_t* value) {
  if (value) *value = 0;
  return ncclSuccess;
}
API ncclResult_t ncclCommRegister(const ncclComm_t comm, void* buff, size_t size, void** handle) {
  if (handle) *handle = buff;
  return ncclSuccess;
}
API ncclResult_t ncclCommDeregister(const ncclComm_t comm, void* handle) { return ncclSuccess; }
API ncclResult_t ncclMemAlloc(void** ptr, size_t size) {
  if (!ptr) return ncclInvalidArgument;
  uint64_t p = 0;
  if (!drv().mem_alloc || drv().mem_alloc(&p, std::max<size_t>(size, 1)) != 0) return fail(ncclUnhandledCudaError, "cuMemAlloc a échoué");
  *ptr = (void*)(uintptr_t)p;
  return ncclSuccess;
}
API ncclResult_t ncclMemFree(void* ptr) {
  if (ptr && drv().mem_free) drv().mem_free((uint64_t)(uintptr_t)ptr);
  return ncclSuccess;
}

API ncclResult_t ncclRedOpCreatePreMulSum(int* op, void* scalar, ncclDataType_t t, ncclScalarResidence_t residence, ncclComm_t comm) {
  if (!op || !scalar || !comm) return ncclInvalidArgument;
  int id = comm->next_op++;
  if (residence == ncclScalarHostImmediate) comm->premul[id] = {read_scalar(scalar, t), nullptr};
  else comm->premul[id] = {0.0, scalar};  // lu au moment de l'exécution (mémoire « device » = hôte)
  comm->premul_type[id] = t;
  *op = id;
  return ncclSuccess;
}
API ncclResult_t ncclRedOpDestroy(int op, ncclComm_t comm) {
  if (comm) {
    comm->premul.erase(op);
    comm->premul_type.erase(op);
  }
  return ncclSuccess;
}

// --- Collectives ---------------------------------------------------------------------------
API ncclResult_t ncclAllReduce(const void* s, void* r, size_t n, ncclDataType_t t, int op, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_allreduce(c, s, r, n, t, op, 0, true); }));
}
API ncclResult_t ncclReduce(const void* s, void* r, size_t n, ncclDataType_t t, int op, int root, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_allreduce(c, s, r, n, t, op, root, false); }));
}
API ncclResult_t ncclBroadcast(const void* s, void* r, size_t n, ncclDataType_t t, int root, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_broadcast(c, s, r, n, t, root); }));
}
API ncclResult_t ncclBcast(void* buf, size_t n, ncclDataType_t t, int root, ncclComm_t c, cudaStream_t st) {
  return ncclBroadcast(buf, buf, n, t, root, c, st);
}
API ncclResult_t ncclAllGather(const void* s, void* r, size_t n, ncclDataType_t t, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_allgather(c, s, r, n, t, -1); }));
}
API ncclResult_t ncclGather(const void* s, void* r, size_t n, ncclDataType_t t, int root, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_allgather(c, s, r, n, t, root); }));
}
API ncclResult_t ncclReduceScatter(const void* s, void* r, size_t n, ncclDataType_t t, int op, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_exchange(c, s, r, n, t, op, 0, Exch::ReduceScatter); }));
}
API ncclResult_t ncclAlltoAll(const void* s, void* r, size_t n, ncclDataType_t t, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_exchange(c, s, r, n, t, 0, 0, Exch::AllToAll); }));
}
API ncclResult_t ncclScatter(const void* s, void* r, size_t n, ncclDataType_t t, int root, ncclComm_t c, cudaStream_t st) {
  return enqueue_op(coll(c, st, [=] { return do_exchange(c, s, r, n, t, 0, root, Exch::Scatter); }));
}
API ncclResult_t ncclSend(const void* s, size_t n, ncclDataType_t t, int peer, ncclComm_t c, cudaStream_t st) {
  PendingOp o;
  o.comm = c;
  o.stream = st;
  o.is_p2p = true;
  o.p2p = P2P{true, c, peer, (uint8_t*)s, n * type_size(t), 0};
  return enqueue_op(std::move(o));
}
API ncclResult_t ncclRecv(void* r, size_t n, ncclDataType_t t, int peer, ncclComm_t c, cudaStream_t st) {
  PendingOp o;
  o.comm = c;
  o.stream = st;
  o.is_p2p = true;
  o.p2p = P2P{false, c, peer, (uint8_t*)r, n * type_size(t), 0};
  return enqueue_op(std::move(o));
}

API ncclResult_t ncclGroupStart() {
  t_group_depth++;
  return ncclSuccess;
}
API ncclResult_t ncclGroupEnd() {
  if (t_group_depth <= 0) return fail(ncclInvalidUsage, "ncclGroupEnd sans ncclGroupStart");
  if (--t_group_depth > 0) return ncclSuccess;
  std::vector<PendingOp> ops;
  ops.swap(t_pending);
  return submit(std::move(ops));
}
API ncclResult_t ncclGroupSimulateEnd(ncclSimInfo_t* info) {
  if (info) info->estimatedTime = 0.f;
  if (t_group_depth > 0 && --t_group_depth == 0) t_pending.clear();
  return ncclSuccess;
}

// --- Fonctionnalités non émulées (mémoire symétrique, API device) ----------------------------
#define UNSUPPORTED(name) \
  API ncclResult_t name() { return fail(ncclInvalidUsage, "gpuemu : %s non supporté", #name); }
UNSUPPORTED(ncclCommWindowRegister)
UNSUPPORTED(ncclCommWindowDeregister)
UNSUPPORTED(ncclWinGetUserPtr)
UNSUPPORTED(ncclDevCommCreate)
UNSUPPORTED(ncclDevCommDestroy)
UNSUPPORTED(ncclGetLsaMultimemDevicePointer)
UNSUPPORTED(ncclGetPeerDevicePointer)
UNSUPPORTED(ncclPutSignal)
UNSUPPORTED(ncclSignal)
UNSUPPORTED(ncclWaitSignal)
#undef UNSUPPORTED
