// gpuemu — runtime HIP émulé : flux (streams) et événements.
//
// Toutes les opérations sont exécutées de façon synchrone au moment de l'appel
// (les noyaux sont lancés par le moteur PTX de manière bloquante). Un flux est
// donc toujours « terminé » ; les événements enregistrent l'horloge monotone au
// moment de hipEventRecord, ce qui donne des durées réelles avec
// hipEventElapsedTime.
#include <sched.h>

#include <cstring>
#include <set>

#include "hip_internal.h"

using namespace gpuemu;
using namespace gpuemu::hip;

namespace gpuemu::hip {
namespace {
std::mutex g_mu;
std::set<ihipStream_t*> g_streams;
std::set<ihipEvent_t*> g_events;
std::atomic<unsigned long long> g_next_stream_id{1};
}  // namespace

hipError_t resolve_stream(hipStream_t s, int* dev) {
  if (hipError_t e = check_init()) return e;
  if (s == nullptr || s == hipStreamLegacy || s == hipStreamPerThread) {
    *dev = current_device();
    return hipSuccess;
  }
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_streams.count(s)) return hipErrorInvalidHandle;
  *dev = s->device;
  return hipSuccess;
}

bool valid_event(hipEvent_t e) {
  if (!e) return false;
  std::lock_guard<std::mutex> lk(g_mu);
  return g_events.count(e) != 0;
}

void record_event(hipEvent_t e, int dev) {
  e->device = dev;
  e->time_ns.store(shm::now_ns());
  e->recorded.store(true);
}

}  // namespace gpuemu::hip

// ===========================================================================
// Flux
// ===========================================================================
static hipError_t create_stream(hipStream_t* s, unsigned flags, int priority) {
  if (!s) return hipErrorInvalidValue;
  if (hipError_t e = check_init()) return e;
  if (flags & ~(unsigned)hipStreamNonBlocking) return hipErrorInvalidValue;
  auto* st = new ihipStream_t();
  st->device = current_device();
  st->flags = flags;
  st->priority = priority < -1 ? -1 : (priority > 1 ? 1 : priority);
  st->id = g_next_stream_id.fetch_add(1);
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_streams.insert(st);
  }
  *s = st;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipStreamCreate(hipStream_t* s) { return ret(create_stream(s, 0, 0)); }
GPUEMU_EXPORT hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned int flags) {
  return ret(create_stream(s, flags, 0));
}
GPUEMU_EXPORT hipError_t hipStreamCreateWithPriority(hipStream_t* s, unsigned int flags, int priority) {
  return ret(create_stream(s, flags, priority));
}
GPUEMU_EXPORT hipError_t hipExtStreamCreateWithCUMask(hipStream_t* s, uint32_t cuMaskSize, const uint32_t* cuMask) {
  if (cuMaskSize == 0 || !cuMask) return ret(hipErrorInvalidValue);
  hipError_t e = create_stream(s, 0, 0);
  if (e == hipSuccess) (*s)->cu_mask.assign(cuMask, cuMask + cuMaskSize);
  return ret(e);
}
GPUEMU_EXPORT hipError_t hipExtStreamGetCUMask(hipStream_t s, uint32_t cuMaskSize, uint32_t* cuMask) {
  int dev = 0;
  if (!cuMask) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  int cus = device(dev)->prof->compute_units;
  if (cuMaskSize * 32 < (uint32_t)cus) return ret(hipErrorInvalidValue);
  memset(cuMask, 0, cuMaskSize * sizeof(uint32_t));
  bool custom = s && s != hipStreamLegacy && s != hipStreamPerThread && !s->cu_mask.empty();
  for (int i = 0; i < cus; i++) {
    bool on = true;
    if (custom) on = (size_t)(i / 32) < s->cu_mask.size() && (s->cu_mask[i / 32] >> (i % 32) & 1);
    if (on) cuMask[i / 32] |= 1u << (i % 32);
  }
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipStreamDestroy(hipStream_t s) {
  if (!s) return ret(hipErrorInvalidHandle);
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_streams.erase(s)) return ret(hipErrorInvalidHandle);
  }
  delete s;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipStreamSynchronize(hipStream_t s) {
  int dev = 0;
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  return ret(take_pending_error(dev));
}
GPUEMU_EXPORT hipError_t hipStreamQuery(hipStream_t s) {
  int dev = 0;
  return ret(resolve_stream(s, &dev));  // toujours terminé : hipSuccess
}
GPUEMU_EXPORT hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t e, unsigned int flags) {
  int dev = 0;
  if (hipError_t r = resolve_stream(s, &dev)) return ret(r);
  if (!valid_event(e)) return ret(hipErrorInvalidHandle);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamGetFlags(hipStream_t s, unsigned int* flags) {
  int dev = 0;
  if (!flags) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  *flags = (s && s != hipStreamLegacy && s != hipStreamPerThread) ? s->flags : 0;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamGetPriority(hipStream_t s, int* priority) {
  int dev = 0;
  if (!priority) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  *priority = (s && s != hipStreamLegacy && s != hipStreamPerThread) ? s->priority : 0;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamGetDevice(hipStream_t s, hipDevice_t* device_out) {
  int dev = 0;
  if (!device_out) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  *device_out = dev;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamGetId(hipStream_t s, unsigned long long* id) {
  int dev = 0;
  if (!id) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  *id = (s && s != hipStreamLegacy && s != hipStreamPerThread) ? s->id : 0;
  return hipSuccess;
}
GPUEMU_EXPORT int hipGetStreamDeviceId(hipStream_t s) {
  int dev = 0;
  if (resolve_stream(s, &dev) != hipSuccess) return -1;
  return dev;
}

GPUEMU_EXPORT hipError_t hipStreamAddCallback(hipStream_t s, hipStreamCallback_t cb, void* user, unsigned int flags) {
  int dev = 0;
  if (!cb || flags != 0) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  cb(s, hipSuccess, user);  // tout le travail antérieur est déjà terminé
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipLaunchHostFunc(hipStream_t s, hipHostFn_t fn, void* user) {
  int dev = 0;
  if (!fn) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  fn(user);
  return hipSuccess;
}

// --- Capture : jamais active dans l'émulation -------------------------------------
GPUEMU_EXPORT hipError_t hipStreamIsCapturing(hipStream_t s, hipStreamCaptureStatus* st) {
  int dev = 0;
  if (!st) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  *st = hipStreamCaptureStatusNone;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamGetCaptureInfo(hipStream_t s, hipStreamCaptureStatus* st, unsigned long long* id) {
  int dev = 0;
  if (!st) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  *st = hipStreamCaptureStatusNone;
  if (id) *id = 0;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamGetCaptureInfo_v2(hipStream_t s, hipStreamCaptureStatus* st, unsigned long long* id,
                                                    hipGraph_t* graph, const hipGraphNode_t** deps, size_t* ndeps) {
  int dev = 0;
  if (!st) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  *st = hipStreamCaptureStatusNone;
  if (id) *id = 0;
  if (graph) *graph = nullptr;
  if (deps) *deps = nullptr;
  if (ndeps) *ndeps = 0;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode* mode) {
  if (!mode) return ret(hipErrorInvalidValue);
  static thread_local hipStreamCaptureMode cur = hipStreamCaptureModeGlobal;
  std::swap(cur, *mode);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode mode) {
  GE_WARN(GE_HIP, "hipStreamBeginCapture : la capture de graphes n'est pas émulée");
  return ret(hipErrorNotSupported);
}
GPUEMU_EXPORT hipError_t hipStreamEndCapture(hipStream_t s, hipGraph_t* g) {
  return ret(hipErrorIllegalState);
}

// --- Attente / écriture de valeurs ---------------------------------------------------
template <class T>
static bool wait_cond(volatile T* p, T value, unsigned flags, T mask) {
  T v = *p;
  switch (flags) {
    case hipStreamWaitValueGte: return (int64_t)((v & mask) - value) >= 0;
    case hipStreamWaitValueEq: return (v & mask) == value;
    case hipStreamWaitValueAnd: return (v & mask & value) != 0;
    case hipStreamWaitValueNor: return ~((v & mask) | value) != 0;
  }
  return true;
}
template <class T>
static hipError_t stream_wait(hipStream_t s, void* ptr, T value, unsigned flags, T mask) {
  int dev = 0;
  if (!ptr || flags > hipStreamWaitValueNor) return hipErrorInvalidValue;
  if (hipError_t e = resolve_stream(s, &dev)) return e;
  // Le flux étant synchrone, l'attente bloque l'appelant jusqu'à ce que la condition
  // soit vraie (écrite par un autre thread hôte) — 10 s au plus.
  uint64_t t0 = shm::now_ns();
  while (!wait_cond<T>((volatile T*)ptr, value, flags, mask)) {
    if (shm::now_ns() - t0 > 10000000000ull) {
      GE_WARN(GE_HIP, "hipStreamWaitValue : condition jamais satisfaite après 10 s, abandon de l'attente");
      break;
    }
    sched_yield();
  }
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamWaitValue32(hipStream_t s, void* ptr, uint32_t value, unsigned int flags,
                                              uint32_t mask) {
  return ret(stream_wait<uint32_t>(s, ptr, value, flags, mask));
}
GPUEMU_EXPORT hipError_t hipStreamWaitValue64(hipStream_t s, void* ptr, uint64_t value, unsigned int flags,
                                              uint64_t mask) {
  return ret(stream_wait<uint64_t>(s, ptr, value, flags, mask));
}
GPUEMU_EXPORT hipError_t hipStreamWriteValue32(hipStream_t s, void* ptr, uint32_t value, unsigned int flags) {
  int dev = 0;
  if (!ptr) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  __atomic_store_n((uint32_t*)ptr, value, __ATOMIC_SEQ_CST);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamWriteValue64(hipStream_t s, void* ptr, uint64_t value, unsigned int flags) {
  int dev = 0;
  if (!ptr) return ret(hipErrorInvalidValue);
  if (hipError_t e = resolve_stream(s, &dev)) return ret(e);
  __atomic_store_n((uint64_t*)ptr, value, __ATOMIC_SEQ_CST);
  return hipSuccess;
}

// ===========================================================================
// Événements
// ===========================================================================
static hipError_t create_event(hipEvent_t* e, unsigned flags) {
  if (!e) return hipErrorInvalidValue;
  if (hipError_t r = check_init()) return r;
  const unsigned allowed = hipEventBlockingSync | hipEventDisableTiming | hipEventInterprocess |
                           hipEventDisableSystemFence | hipEventReleaseToDevice | hipEventReleaseToSystem;
  if (flags & ~allowed) return hipErrorInvalidValue;
  if ((flags & hipEventInterprocess) && !(flags & hipEventDisableTiming)) return hipErrorInvalidValue;
  auto* ev = new ihipEvent_t();
  ev->flags = flags;
  ev->device = current_device();
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_events.insert(ev);
  }
  *e = ev;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipEventCreate(hipEvent_t* e) { return ret(create_event(e, 0)); }
GPUEMU_EXPORT hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned flags) { return ret(create_event(e, flags)); }

GPUEMU_EXPORT hipError_t hipEventRecord(hipEvent_t e, hipStream_t s) {
  if (!valid_event(e)) return ret(hipErrorInvalidHandle);
  int dev = 0;
  if (hipError_t r = resolve_stream(s, &dev)) return ret(r);
  record_event(e, dev);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipEventRecordWithFlags(hipEvent_t e, hipStream_t s, unsigned int flags) {
  return hipEventRecord(e, s);
}
GPUEMU_EXPORT hipError_t hipEventDestroy(hipEvent_t e) {
  if (!e) return ret(hipErrorInvalidHandle);
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_events.erase(e)) return ret(hipErrorInvalidHandle);
  }
  delete e;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipEventSynchronize(hipEvent_t e) {
  if (!valid_event(e)) return ret(hipErrorInvalidHandle);
  return ret(e->recorded.load() ? take_pending_error(e->device) : hipSuccess);
}
GPUEMU_EXPORT hipError_t hipEventQuery(hipEvent_t e) {
  if (!valid_event(e)) return ret(hipErrorInvalidHandle);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
  if (!ms) return ret(hipErrorInvalidValue);
  if (!valid_event(start) || !valid_event(stop)) return ret(hipErrorInvalidHandle);
  if ((start->flags | stop->flags) & hipEventDisableTiming) return ret(hipErrorInvalidHandle);
  // Documentation HIP : événement jamais enregistré => hipErrorInvalidHandle
  if (!start->recorded.load() || !stop->recorded.load()) return ret(hipErrorInvalidHandle);
  int64_t d = (int64_t)stop->time_ns.load() - (int64_t)start->time_ns.load();
  *ms = (float)((double)d / 1e6);
  return hipSuccess;
}
