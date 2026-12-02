// gpuemu — runtime HIP émulé : allocations, copies, remplissages, attributs de
// pointeurs, pools et IPC.
//
// Modèle : la mémoire « device » EST de la mémoire hôte (adressage unifié) ; le
// moteur PTX y accède directement. Les grosses allocations utilisent
// mmap(MAP_NORESERVE) : on peut ainsi réserver jusqu'à la VRAM du profil (192 Gio
// pour un MI300X) même si la machine a moins de RAM ; seules les pages touchées
// consomment réellement de la mémoire. Au-delà de la VRAM restante (tous processus
// confondus, via /dev/shm), hipMalloc renvoie hipErrorOutOfMemory.
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

#include "hip_internal.h"

using namespace gpuemu;
using namespace gpuemu::hip;

namespace gpuemu::hip {
namespace {

constexpr size_t kMmapThreshold = 64 << 10;  // au-delà : mmap (alignement page)
constexpr size_t kDeviceAlign = 256;
constexpr size_t kPitchAlign = 256;          // valeur observée sur ROCm 7.1 (hipMallocPitch)

std::mutex g_mu;
std::map<uintptr_t, Allocation> g_allocs;   // clé = adresse de base
uint64_t g_used[shm::kMaxDevices] = {};     // octets comptabilisés par ce processus

size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// Allocation brute (zéro-initialisée pour mmap). fd >= 0 : mémoire partageable (IPC).
void* raw_alloc(size_t size, size_t align, bool* is_mmap, size_t* mapped) {
  if (size >= kMmapThreshold) {
    size_t len = round_up(size, 4096);
    void* p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    *is_mmap = true;
    *mapped = len;
    return p;
  }
  void* p = nullptr;
  if (posix_memalign(&p, align, std::max<size_t>(size, 1)) != 0) return nullptr;
  *is_mmap = false;
  *mapped = size;
  return p;
}

void raw_free(const Allocation& a) {
  if (a.kind == AllocKind::Registered) return;
  if (a.is_mmap) munmap((void*)a.base, a.mapped);
  else free((void*)a.base);
  if (a.fd >= 0) close(a.fd);
}

uint64_t vram_used_all(int ordinal) {
  const Device* d = device(ordinal);
  uint64_t shared = shm::device_activity(d->global_index).mem_used;
  return std::max<uint64_t>(shared, g_used[ordinal]);
}

}  // namespace

bool find_allocation(const void* ptr, Allocation* out) {
  uintptr_t p = (uintptr_t)ptr;
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_allocs.upper_bound(p);
  if (it == g_allocs.begin()) return false;
  --it;
  const Allocation& a = it->second;
  size_t extent = std::max<size_t>(a.size, 1);
  if (p >= a.base && p < a.base + extent) {
    if (out) *out = a;
    return true;
  }
  return false;
}

uint64_t process_mem_used(int ordinal) {
  if (ordinal < 0 || ordinal >= shm::kMaxDevices) return 0;
  std::lock_guard<std::mutex> lk(g_mu);
  return g_used[ordinal];
}

// Enregistrement pour la vérification des accès (GPUEMU_MEMCHECK)
static void mc_register(const Allocation& a) {
  static const ptx::MemKind kinds[] = {ptx::MemKind::Device, ptx::MemKind::Host, ptx::MemKind::Managed, ptx::MemKind::Registered,
                                       ptx::MemKind::Ipc};
  ptx::mem_register((void*)a.base, a.size, kinds[(int)a.kind]);
}

void free_device_allocations(int ordinal) {
  std::vector<Allocation> victims;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    for (auto it = g_allocs.begin(); it != g_allocs.end();) {
      const Allocation& a = it->second;
      if (a.device == ordinal && (a.kind == AllocKind::Device || a.kind == AllocKind::Managed)) {
        victims.push_back(a);
        if (a.counted) g_used[ordinal] -= a.size;
        ptx::mem_unregister((void*)a.base);
        it = g_allocs.erase(it);
      } else {
        ++it;
      }
    }
  }
  const Device* d = device(ordinal);
  for (auto& a : victims) {
    if (a.counted && d) shm::add_mem(d->global_index, -(int64_t)a.size);
    raw_free(a);
  }
}

// Allocation enregistrée. `enforce` : refuse au-delà de la VRAM restante.
static hipError_t do_alloc(void** out, size_t size, int ordinal, AllocKind kind, unsigned flags, bool count,
                           bool enforce) {
  if (!out) return hipErrorInvalidValue;
  *out = nullptr;
  if (hipError_t e = check_init()) return e;
  const Device* d = device(ordinal);
  if (!d) return hipErrorInvalidDevice;
  if (size == 0) return hipSuccess;  // ROCm : succès avec un pointeur nul
  if (count && enforce) {
    uint64_t total = d->emu->vram_bytes;
    uint64_t used = vram_used_all(ordinal);
    if (size > total || used + size > total) {
      GE_DEBUG(GE_HIP, "hipMalloc(%zu) refusé : VRAM émulée épuisée (%llu/%llu octets utilisés)", size,
               (unsigned long long)used, (unsigned long long)total);
      return hipErrorOutOfMemory;
    }
  }
  Allocation a;
  bool is_mmap = false;
  size_t mapped = 0;
  void* p = raw_alloc(size, kind == AllocKind::Host ? 4096 : kDeviceAlign, &is_mmap, &mapped);
  if (!p) return hipErrorOutOfMemory;
  a.base = (uintptr_t)p;
  a.size = size;
  a.mapped = mapped;
  a.kind = kind;
  a.device = ordinal;
  a.flags = flags;
  a.is_mmap = is_mmap;
  a.counted = count;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_allocs[a.base] = a;
    mc_register(a);
    if (count) g_used[ordinal] += size;
  }
  if (count) shm::add_mem(d->global_index, (int64_t)size);
  *out = p;
  return hipSuccess;
}

static hipError_t do_free(void* ptr, bool host_api) {
  if (!ptr) return hipSuccess;
  Allocation a;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_allocs.find((uintptr_t)ptr);
    if (it == g_allocs.end()) return hipErrorInvalidValue;
    a = it->second;
    if (a.kind == AllocKind::Registered || a.kind == AllocKind::Ipc) return hipErrorInvalidValue;
    if (host_api && a.kind != AllocKind::Host) return hipErrorInvalidValue;
    g_allocs.erase(it);
    ptx::mem_unregister(ptr);
    if (a.counted) g_used[a.device] -= a.size;
  }
  if (a.counted) {
    if (const Device* d = device(a.device)) shm::add_mem(d->global_index, -(int64_t)a.size);
  }
  raw_free(a);
  return hipSuccess;
}

}  // namespace gpuemu::hip

// ===========================================================================
// Allocation
// ===========================================================================
GPUEMU_EXPORT hipError_t hipMalloc(void** ptr, size_t size) {
  return ret(do_alloc(ptr, size, current_device(), AllocKind::Device, 0, true, true));
}

GPUEMU_EXPORT hipError_t hipExtMallocWithFlags(void** ptr, size_t size, unsigned int flags) {
  if (flags > hipDeviceMallocContiguous && flags != 8) return ret(hipErrorInvalidValue);
  return ret(do_alloc(ptr, size, current_device(), AllocKind::Device, flags, true, true));
}

GPUEMU_EXPORT hipError_t hipMallocManaged(void** ptr, size_t size, unsigned int flags) {
  if (flags != hipMemAttachGlobal && flags != hipMemAttachHost) return ret(hipErrorInvalidValue);
  // Mémoire gérée : comptabilisée sur l'appareil courant, sursouscription autorisée (comme HMM).
  return ret(do_alloc(ptr, size, current_device(), AllocKind::Managed, flags, true, false));
}

GPUEMU_EXPORT hipError_t hipFree(void* ptr) { return ret(do_free(ptr, false)); }

GPUEMU_EXPORT hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
  if ((flags & hipHostMallocCoherent) && (flags & hipHostMallocNonCoherent)) return ret(hipErrorInvalidValue);
  return ret(do_alloc(ptr, size, current_device(), AllocKind::Host, flags, false, false));
}
GPUEMU_EXPORT hipError_t hipHostAlloc(void** ptr, size_t size, unsigned int flags) {
  return hipHostMalloc(ptr, size, flags);
}
GPUEMU_EXPORT hipError_t hipMallocHost(void** ptr, size_t size) { return hipHostMalloc(ptr, size, 0); }
GPUEMU_EXPORT hipError_t hipMemAllocHost(void** ptr, size_t size) { return hipHostMalloc(ptr, size, 0); }
GPUEMU_EXPORT hipError_t hipHostFree(void* ptr) { return ret(do_free(ptr, true)); }
GPUEMU_EXPORT hipError_t hipFreeHost(void* ptr) { return ret(do_free(ptr, true)); }

GPUEMU_EXPORT hipError_t hipHostRegister(void* host, size_t size, unsigned int flags) {
  if (!host || size == 0) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  std::lock_guard<std::mutex> lk(g_mu);
  uintptr_t b = (uintptr_t)host;
  // Chevauchement avec une zone déjà enregistrée ?
  auto it = g_allocs.upper_bound(b + size - 1);
  if (it != g_allocs.begin()) {
    --it;
    if (it->second.base + std::max<size_t>(it->second.size, 1) > b && it->second.kind == AllocKind::Registered)
      return ret(hipErrorHostMemoryAlreadyRegistered);
  }
  Allocation a;
  a.base = b;
  a.size = size;
  a.mapped = size;
  a.kind = AllocKind::Registered;
  a.device = current_device();
  a.flags = flags;
  g_allocs[b] = a;
  mc_register(a);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipHostUnregister(void* host) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_allocs.find((uintptr_t)host);
  if (it == g_allocs.end() || it->second.kind != AllocKind::Registered) return ret(hipErrorHostMemoryNotRegistered);
  g_allocs.erase(it);
  ptx::mem_unregister(host);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipHostGetDevicePointer(void** dev, void* host, unsigned int flags) {
  if (!dev || !host) return ret(hipErrorInvalidValue);
  Allocation a;
  if (!find_allocation(host, &a) || (a.kind != AllocKind::Host && a.kind != AllocKind::Registered))
    return ret(hipErrorInvalidValue);
  *dev = host;  // adressage unifié : même adresse
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipHostGetFlags(unsigned int* flags, void* host) {
  if (!flags || !host) return ret(hipErrorInvalidValue);
  Allocation a;
  if (!find_allocation(host, &a) || (a.kind != AllocKind::Host && a.kind != AllocKind::Registered))
    return ret(hipErrorInvalidValue);
  *flags = a.flags;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipMallocPitch(void** ptr, size_t* pitch, size_t width, size_t height) {
  if (!ptr || !pitch) return ret(hipErrorInvalidValue);
  size_t p = round_up(std::max<size_t>(width, 1), kPitchAlign);
  hipError_t e = do_alloc(ptr, p * height, current_device(), AllocKind::Device, 0, true, true);
  if (e == hipSuccess) *pitch = p;
  return ret(e);
}

GPUEMU_EXPORT hipError_t hipMemAllocPitch(hipDeviceptr_t* dptr, size_t* pitch, size_t width, size_t height,
                                          unsigned int elementSizeBytes) {
  if (elementSizeBytes != 4 && elementSizeBytes != 8 && elementSizeBytes != 16) return ret(hipErrorInvalidValue);
  return hipMallocPitch(dptr, pitch, width, height);
}

GPUEMU_EXPORT hipError_t hipMalloc3D(hipPitchedPtr* pp, hipExtent ext) {
  if (!pp) return ret(hipErrorInvalidValue);
  size_t p = round_up(std::max<size_t>(ext.width, 1), kPitchAlign);
  void* ptr = nullptr;
  hipError_t e = do_alloc(&ptr, p * ext.height * ext.depth, current_device(), AllocKind::Device, 0, true, true);
  if (e != hipSuccess) return ret(e);
  pp->ptr = ptr;
  pp->pitch = p;
  pp->xsize = ext.width;
  pp->ysize = ext.height;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipMallocAsync(void** ptr, size_t size, hipStream_t stream) {
  int dev = 0;
  if (hipError_t e = resolve_stream(stream, &dev)) return ret(e);
  return ret(do_alloc(ptr, size, dev, AllocKind::Device, 0, true, true));
}
GPUEMU_EXPORT hipError_t hipFreeAsync(void* ptr, hipStream_t stream) {
  int dev = 0;
  if (hipError_t e = resolve_stream(stream, &dev)) return ret(e);
  return ret(do_free(ptr, false));
}

// --- Pools mémoire minimaux -----------------------------------------------------
struct ihipMemPoolHandle_t {
  int device = 0;
  uint64_t release_threshold = 0;
};
static ihipMemPoolHandle_t* default_pool(int dev) {
  static std::vector<ihipMemPoolHandle_t>* pools = [] {
    auto* v = new std::vector<ihipMemPoolHandle_t>(std::max(1, device_count()));
    for (size_t i = 0; i < v->size(); i++) (*v)[i].device = (int)i;
    return v;
  }();
  return &(*pools)[dev];
}
static thread_local gpuemu::TlsBox<std::map<int, hipMemPool_t>> t_current_pool_box;
#define t_current_pool (t_current_pool_box.get())

GPUEMU_EXPORT hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t* pool, int dev) {
  if (!pool) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  *pool = default_pool(dev);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDeviceGetMemPool(hipMemPool_t* pool, int dev) {
  if (!pool) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  auto it = t_current_pool.find(dev);
  *pool = it != t_current_pool.end() ? it->second : default_pool(dev);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipDeviceSetMemPool(int dev, hipMemPool_t pool) {
  if (!pool) return ret(hipErrorInvalidValue);
  if (!device(dev)) return ret(hipErrorInvalidDevice);
  t_current_pool[dev] = pool;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipMallocFromPoolAsync(void** ptr, size_t size, hipMemPool_t pool, hipStream_t stream) {
  if (!pool) return ret(hipErrorInvalidValue);
  return ret(do_alloc(ptr, size, pool->device, AllocKind::Device, 0, true, true));
}
GPUEMU_EXPORT hipError_t hipMemPoolTrimTo(hipMemPool_t pool, size_t) {
  return pool ? hipSuccess : ret(hipErrorInvalidValue);
}
GPUEMU_EXPORT hipError_t hipMemPoolSetAttribute(hipMemPool_t pool, hipMemPoolAttr attr, void* value) {
  if (!pool || !value) return ret(hipErrorInvalidValue);
  switch (attr) {
    case hipMemPoolAttrReleaseThreshold: pool->release_threshold = *(uint64_t*)value; return hipSuccess;
    case hipMemPoolReuseFollowEventDependencies:
    case hipMemPoolReuseAllowOpportunistic:
    case hipMemPoolReuseAllowInternalDependencies:
    case hipMemPoolAttrReservedMemHigh:
    case hipMemPoolAttrUsedMemHigh: return hipSuccess;
    default: return ret(hipErrorInvalidValue);
  }
}
GPUEMU_EXPORT hipError_t hipMemPoolGetAttribute(hipMemPool_t pool, hipMemPoolAttr attr, void* value) {
  if (!pool || !value) return ret(hipErrorInvalidValue);
  switch (attr) {
    case hipMemPoolAttrReleaseThreshold: *(uint64_t*)value = pool->release_threshold; return hipSuccess;
    case hipMemPoolReuseFollowEventDependencies:
    case hipMemPoolReuseAllowOpportunistic:
    case hipMemPoolReuseAllowInternalDependencies: *(int*)value = 1; return hipSuccess;
    case hipMemPoolAttrReservedMemCurrent:
    case hipMemPoolAttrReservedMemHigh:
    case hipMemPoolAttrUsedMemCurrent:
    case hipMemPoolAttrUsedMemHigh: *(uint64_t*)value = process_mem_used(pool->device); return hipSuccess;
    default: return ret(hipErrorInvalidValue);
  }
}

// ===========================================================================
// Informations
// ===========================================================================
GPUEMU_EXPORT hipError_t hipMemGetInfo(size_t* free_b, size_t* total_b) {
  if (!free_b || !total_b) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  int dev = current_device();
  uint64_t total = device(dev)->emu->vram_bytes;
  uint64_t used = vram_used_all(dev);
  *total_b = total;
  *free_b = used >= total ? 0 : total - used;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipMemPtrGetInfo(void* ptr, size_t* size) {
  if (!ptr || !size) return ret(hipErrorInvalidValue);
  Allocation a;
  if (!find_allocation(ptr, &a)) return ret(hipErrorInvalidValue);
  *size = a.size;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipMemGetAddressRange(hipDeviceptr_t* pbase, size_t* psize, hipDeviceptr_t dptr) {
  Allocation a;
  if (!dptr || !find_allocation(dptr, &a)) return ret(hipErrorNotFound);
  if (pbase) *pbase = (void*)a.base;
  if (psize) *psize = a.size;
  return hipSuccess;
}

static hipMemoryType mem_type_of(const Allocation& a) {
  switch (a.kind) {
    case AllocKind::Device:
    case AllocKind::Ipc: return hipMemoryTypeDevice;
    case AllocKind::Managed: return hipMemoryTypeManaged;
    case AllocKind::Host:
    case AllocKind::Registered: return hipMemoryTypeHost;
  }
  return hipMemoryTypeUnregistered;
}

GPUEMU_EXPORT hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attr, const void* ptr) {
  if (!attr) return ret(hipErrorInvalidValue);
  memset(attr, 0, sizeof *attr);
  Allocation a;
  if (!ptr || !find_allocation(ptr, &a)) {
    // ROCm 6+ : succès, type « non enregistré », appareil hipInvalidDeviceId
    attr->type = hipMemoryTypeUnregistered;
    attr->device = hipInvalidDeviceId;
    return hipSuccess;
  }
  attr->type = mem_type_of(a);
  attr->device = a.device;
  attr->devicePointer = const_cast<void*>(ptr);
  attr->hostPointer = (a.kind == AllocKind::Device || a.kind == AllocKind::Ipc) ? nullptr : const_cast<void*>(ptr);
  attr->isManaged = a.kind == AllocKind::Managed ? 1 : 0;
  attr->allocationFlags = a.flags;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipPointerGetAttribute(void* data, hipPointer_attribute attribute, hipDeviceptr_t ptr) {
  if (!data) return ret(hipErrorInvalidValue);
  Allocation a;
  if (!ptr || !find_allocation(ptr, &a)) return ret(hipErrorInvalidValue);
  switch (attribute) {
    case HIP_POINTER_ATTRIBUTE_CONTEXT: {
      hipCtx_t c = nullptr;
      hipDevicePrimaryCtxRetain(&c, a.device);
      *(hipCtx_t*)data = c;
      break;
    }
    case HIP_POINTER_ATTRIBUTE_MEMORY_TYPE: *(unsigned int*)data = (unsigned)mem_type_of(a); break;
    case HIP_POINTER_ATTRIBUTE_DEVICE_POINTER: *(void**)data = ptr; break;
    case HIP_POINTER_ATTRIBUTE_HOST_POINTER:
      *(void**)data = (a.kind == AllocKind::Device || a.kind == AllocKind::Ipc) ? nullptr : ptr;
      break;
    case HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS: *(bool*)data = true; break;
    case HIP_POINTER_ATTRIBUTE_BUFFER_ID: *(unsigned long long*)data = (unsigned long long)a.base; break;
    case HIP_POINTER_ATTRIBUTE_IS_MANAGED: *(bool*)data = a.kind == AllocKind::Managed; break;
    case HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL: *(int*)data = a.device; break;
    case HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE: *(bool*)data = a.kind == AllocKind::Device && a.is_mmap; break;
    case HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR: *(void**)data = (void*)a.base; break;
    case HIP_POINTER_ATTRIBUTE_RANGE_SIZE: *(size_t*)data = a.size; break;
    case HIP_POINTER_ATTRIBUTE_MAPPED: *(bool*)data = true; break;
    case HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES: *(unsigned int*)data = 0; break;
    case HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE: *(bool*)data = false; break;
    case HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS: *(unsigned int*)data = 3; break;
    case HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE: *(hipMemPool_t*)data = nullptr; break;
    default: return ret(hipErrorInvalidValue);
  }
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipDrvPointerGetAttributes(unsigned int n, hipPointer_attribute* attrs, void** data,
                                                    hipDeviceptr_t ptr) {
  if (!attrs || !data) return ret(hipErrorInvalidValue);
  for (unsigned i = 0; i < n; i++)
    if (hipError_t e = hipPointerGetAttribute(data[i], attrs[i], ptr)) return e;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipPointerSetAttribute(const void* value, hipPointer_attribute attribute, hipDeviceptr_t ptr) {
  if (!value || !find_allocation(ptr, nullptr)) return ret(hipErrorInvalidValue);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipMemPrefetchAsync(const void* p, size_t count, int dev, hipStream_t stream) {
  if (!p) return ret(hipErrorInvalidValue);
  if (dev != hipCpuDeviceId && !device(dev)) return ret(hipErrorInvalidDevice);
  int sd = 0;
  return ret(resolve_stream(stream, &sd));
}
GPUEMU_EXPORT hipError_t hipMemAdvise(const void* p, size_t count, hipMemoryAdvise advice, int dev) {
  if (!p || count == 0) return ret(hipErrorInvalidValue);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipMemRangeGetAttribute(void* data, size_t data_size, hipMemRangeAttribute attribute,
                                                 const void* p, size_t count) {
  if (!data || !p || data_size < 4) return ret(hipErrorInvalidValue);
  switch (attribute) {
    case hipMemRangeAttributeReadMostly:
    case hipMemRangeAttributeCoherencyMode: *(int*)data = 0; break;
    case hipMemRangeAttributePreferredLocation: *(int*)data = hipInvalidDeviceId; break;
    case hipMemRangeAttributeLastPrefetchLocation: *(int*)data = current_device(); break;
    case hipMemRangeAttributeAccessedBy:
      for (size_t i = 0; i < data_size / 4; i++) ((int*)data)[i] = hipInvalidDeviceId;
      break;
    default: return ret(hipErrorInvalidValue);
  }
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipMemRangeGetAttributes(void** data, size_t* sizes, hipMemRangeAttribute* attrs, size_t n,
                                                  const void* p, size_t count) {
  if (!data || !sizes || !attrs) return ret(hipErrorInvalidValue);
  for (size_t i = 0; i < n; i++)
    if (hipError_t e = hipMemRangeGetAttribute(data[i], sizes[i], attrs[i], p, count)) return e;
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipStreamAttachMemAsync(hipStream_t stream, void* p, size_t length, unsigned int flags) {
  int dev = 0;
  return ret(resolve_stream(stream, &dev));
}

// ===========================================================================
// IPC : les grosses allocations sont re-projetées dans un memfd partageable,
// que l'autre processus ouvre via /proc/<pid>/fd/<fd>.
// ===========================================================================
namespace {
struct IpcHandle {
  uint32_t magic;  // "GEIP"
  int32_t pid;
  int32_t fd;
  int32_t device;
  uint64_t size;
  uint64_t mapped;
  uint64_t base;   // adresse dans le processus d'origine (diagnostic)
};
constexpr uint32_t kIpcMagic = 0x50494547;
static_assert(sizeof(IpcHandle) <= HIP_IPC_HANDLE_SIZE, "poignée IPC trop grande");
}  // namespace

GPUEMU_EXPORT hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* devPtr) {
  if (!handle || !devPtr) return ret(hipErrorInvalidValue);
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_allocs.find((uintptr_t)devPtr);
  if (it == g_allocs.end()) return ret(hipErrorInvalidValue);
  Allocation& a = it->second;
  if (a.kind != AllocKind::Device || !a.is_mmap) return ret(hipErrorInvalidValue);
  if (a.fd < 0) {
    // Conversion en mémoire partagée : copie dans un memfd puis projection MAP_FIXED
    // à la même adresse (le pointeur de l'application reste valide).
    int fd = memfd_create("gpuemu-hip-ipc", MFD_CLOEXEC);
    if (fd < 0) return ret(hipErrorOutOfMemory);
    if (ftruncate(fd, (off_t)a.mapped) != 0) {
      close(fd);
      return ret(hipErrorOutOfMemory);
    }
    void* tmp = mmap(nullptr, a.mapped, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (tmp == MAP_FAILED) {
      close(fd);
      return ret(hipErrorOutOfMemory);
    }
    memcpy(tmp, (void*)a.base, a.size);
    munmap(tmp, a.mapped);
    void* p = mmap((void*)a.base, a.mapped, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
    if (p == MAP_FAILED) {
      close(fd);
      return ret(hipErrorOutOfMemory);
    }
    a.fd = fd;
  }
  memset(handle, 0, sizeof *handle);
  IpcHandle h{kIpcMagic, (int32_t)getpid(), a.fd, a.device, a.size, a.mapped, a.base};
  memcpy(handle->reserved, &h, sizeof h);
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipIpcOpenMemHandle(void** devPtr, hipIpcMemHandle_t handle, unsigned int flags) {
  if (!devPtr) return ret(hipErrorInvalidValue);
  IpcHandle h;
  memcpy(&h, handle.reserved, sizeof h);
  if (h.magic != kIpcMagic) return ret(hipErrorInvalidValue);
  if (h.pid == getpid()) return ret(hipErrorInvalidContext);  // comme CUDA : pas dans le même processus
  std::string path = "/proc/" + std::to_string(h.pid) + "/fd/" + std::to_string(h.fd);
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  if (fd < 0) return ret(hipErrorInvalidValue);
  void* p = mmap(nullptr, h.mapped, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) {
    close(fd);
    return ret(hipErrorOutOfMemory);
  }
  Allocation a;
  a.base = (uintptr_t)p;
  a.size = h.size;
  a.mapped = h.mapped;
  a.kind = AllocKind::Ipc;
  a.device = device(h.device) ? h.device : current_device();
  a.is_mmap = true;
  a.fd = fd;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_allocs[a.base] = a;
    mc_register(a);
  }
  *devPtr = p;
  return hipSuccess;
}

GPUEMU_EXPORT hipError_t hipIpcCloseMemHandle(void* devPtr) {
  Allocation a;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_allocs.find((uintptr_t)devPtr);
    if (it == g_allocs.end() || it->second.kind != AllocKind::Ipc) return ret(hipErrorInvalidValue);
    a = it->second;
    g_allocs.erase(it);
    ptx::mem_unregister(devPtr);
  }
  munmap((void*)a.base, a.mapped);
  close(a.fd);
  return hipSuccess;
}

// ===========================================================================
// Copies
// ===========================================================================
namespace {
bool valid_kind(hipMemcpyKind k) { return (k >= hipMemcpyHostToHost && k <= hipMemcpyDefault) || k == hipMemcpyDeviceToDeviceNoCU; }

// Vérifie qu'une plage tombant dans une allocation connue n'en dépasse pas la fin.
bool range_ok(const void* p, size_t n) {
  Allocation a;
  if (!find_allocation(p, &a)) return true;  // mémoire hôte quelconque : non vérifiable
  return (uintptr_t)p + n <= a.base + std::max(a.size, a.mapped);
}

hipError_t copy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
  if (n == 0) return hipSuccess;
  if (!dst || !src) return hipErrorInvalidValue;
  if (!valid_kind(kind)) return hipErrorInvalidMemcpyDirection;
  if (!range_ok(dst, n) || !range_ok(src, n)) return hipErrorInvalidValue;
  memmove(dst, src, n);
  return hipSuccess;
}

hipError_t copy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                  hipMemcpyKind kind) {
  if (width == 0 || height == 0) return hipSuccess;
  if (!dst || !src) return hipErrorInvalidValue;
  if (!valid_kind(kind)) return hipErrorInvalidMemcpyDirection;
  if (width > dpitch || width > spitch) return hipErrorInvalidPitchValue;
  if (!range_ok(dst, dpitch * (height - 1) + width) || !range_ok(src, spitch * (height - 1) + width))
    return hipErrorInvalidValue;
  for (size_t y = 0; y < height; y++) memmove((char*)dst + y * dpitch, (const char*)src + y * spitch, width);
  return hipSuccess;
}

hipError_t stream_ok(hipStream_t s) {
  int dev = 0;
  return resolve_stream(s, &dev);
}
}  // namespace

GPUEMU_EXPORT hipError_t hipMemcpy(void* dst, const void* src, size_t n, hipMemcpyKind kind) {
  return ret(copy(dst, src, n, kind));
}
GPUEMU_EXPORT hipError_t hipMemcpyWithStream(void* dst, const void* src, size_t n, hipMemcpyKind kind,
                                             hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return ret(copy(dst, src, n, kind));
}
GPUEMU_EXPORT hipError_t hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return ret(copy(dst, src, n, kind));
}
GPUEMU_EXPORT hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, const void* src, size_t n) {
  return ret(copy(dst, src, n, hipMemcpyHostToDevice));
}
GPUEMU_EXPORT hipError_t hipMemcpyDtoH(void* dst, hipDeviceptr_t src, size_t n) {
  return ret(copy(dst, src, n, hipMemcpyDeviceToHost));
}
GPUEMU_EXPORT hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src, size_t n) {
  return ret(copy(dst, src, n, hipMemcpyDeviceToDevice));
}
GPUEMU_EXPORT hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, const void* src, size_t n, hipStream_t s) {
  return hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s);
}
GPUEMU_EXPORT hipError_t hipMemcpyDtoHAsync(void* dst, hipDeviceptr_t src, size_t n, hipStream_t s) {
  return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, s);
}
GPUEMU_EXPORT hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src, size_t n, hipStream_t s) {
  return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, s);
}
GPUEMU_EXPORT hipError_t hipMemcpyPeer(void* dst, int dstDev, const void* src, int srcDev, size_t n) {
  if (!device(dstDev) || !device(srcDev)) return ret(hipErrorInvalidDevice);
  return ret(copy(dst, src, n, hipMemcpyDeviceToDevice));
}
GPUEMU_EXPORT hipError_t hipMemcpyPeerAsync(void* dst, int dstDev, const void* src, int srcDev, size_t n,
                                            hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemcpyPeer(dst, dstDev, src, srcDev, n);
}
GPUEMU_EXPORT hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                     size_t height, hipMemcpyKind kind) {
  return ret(copy2d(dst, dpitch, src, spitch, width, height, kind));
}
GPUEMU_EXPORT hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                          size_t height, hipMemcpyKind kind, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return ret(copy2d(dst, dpitch, src, spitch, width, height, kind));
}

static hipError_t param2d(const hip_Memcpy2D* c) {
  if (!c) return hipErrorInvalidValue;
  if (c->srcMemoryType == hipMemoryTypeArray || c->dstMemoryType == hipMemoryTypeArray) return hipErrorNotSupported;
  const char* s = (const char*)(c->srcMemoryType == hipMemoryTypeHost ? c->srcHost : c->srcDevice);
  char* d = (char*)(c->dstMemoryType == hipMemoryTypeHost ? c->dstHost : c->dstDevice);
  if (!s || !d) return hipErrorInvalidValue;
  s += c->srcY * c->srcPitch + c->srcXInBytes;
  d += c->dstY * c->dstPitch + c->dstXInBytes;
  size_t sp = c->srcPitch ? c->srcPitch : c->WidthInBytes;
  size_t dp = c->dstPitch ? c->dstPitch : c->WidthInBytes;
  return copy2d(d, dp, s, sp, c->WidthInBytes, c->Height, hipMemcpyDefault);
}
GPUEMU_EXPORT hipError_t hipMemcpyParam2D(const hip_Memcpy2D* c) { return ret(param2d(c)); }
GPUEMU_EXPORT hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D* c, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return ret(param2d(c));
}

static hipError_t copy3d(const hipMemcpy3DParms* p) {
  if (!p) return hipErrorInvalidValue;
  if (p->srcArray || p->dstArray) return hipErrorNotSupported;  // tableaux HIP non émulés
  const hipExtent& e = p->extent;
  if (e.width == 0 || e.height == 0 || e.depth == 0) return hipSuccess;
  const hipPitchedPtr& s = p->srcPtr;
  const hipPitchedPtr& d = p->dstPtr;
  if (!s.ptr || !d.ptr) return hipErrorInvalidValue;
  size_t sp = s.pitch ? s.pitch : e.width, dp = d.pitch ? d.pitch : e.width;
  size_t sy = s.ysize ? s.ysize : e.height, dy = d.ysize ? d.ysize : e.height;
  for (size_t z = 0; z < e.depth; z++) {
    const char* sb = (const char*)s.ptr + (p->srcPos.z + z) * sp * sy + p->srcPos.y * sp + p->srcPos.x;
    char* db = (char*)d.ptr + (p->dstPos.z + z) * dp * dy + p->dstPos.y * dp + p->dstPos.x;
    if (hipError_t r = copy2d(db, dp, sb, sp, e.width, e.height, p->kind)) return r;
  }
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipMemcpy3D(const struct hipMemcpy3DParms* p) { return ret(copy3d(p)); }
GPUEMU_EXPORT hipError_t hipMemcpy3DAsync(const struct hipMemcpy3DParms* p, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return ret(copy3d(p));
}

// --- Symboles ------------------------------------------------------------------
static hipError_t symbol_copy(const void* symbol, void* host, size_t n, size_t offset, bool to_symbol) {
  if (!symbol) return hipErrorInvalidSymbol;
  if (hipError_t e = check_init()) return e;
  void* dev = nullptr;
  size_t size = 0;
  if (hipError_t e = symbol_address(symbol, current_device(), &dev, &size)) return e;
  if (offset + n > size) return hipErrorInvalidValue;
  if (n == 0) return hipSuccess;
  if (!host) return hipErrorInvalidValue;
  if (to_symbol) memmove((char*)dev + offset, host, n);
  else memmove(host, (char*)dev + offset, n);
  return hipSuccess;
}
GPUEMU_EXPORT hipError_t hipMemcpyToSymbol(const void* symbol, const void* src, size_t n, size_t offset,
                                           hipMemcpyKind kind) {
  if (!valid_kind(kind)) return ret(hipErrorInvalidMemcpyDirection);
  return ret(symbol_copy(symbol, const_cast<void*>(src), n, offset, true));
}
GPUEMU_EXPORT hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src, size_t n, size_t offset,
                                                hipMemcpyKind kind, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemcpyToSymbol(symbol, src, n, offset, kind);
}
GPUEMU_EXPORT hipError_t hipMemcpyFromSymbol(void* dst, const void* symbol, size_t n, size_t offset,
                                             hipMemcpyKind kind) {
  if (!valid_kind(kind)) return ret(hipErrorInvalidMemcpyDirection);
  return ret(symbol_copy(symbol, dst, n, offset, false));
}
GPUEMU_EXPORT hipError_t hipMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t n, size_t offset,
                                                  hipMemcpyKind kind, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemcpyFromSymbol(dst, symbol, n, offset, kind);
}
GPUEMU_EXPORT hipError_t hipGetSymbolAddress(void** devPtr, const void* symbol) {
  if (!devPtr) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  size_t size = 0;
  return ret(symbol_address(symbol, current_device(), devPtr, &size));
}
GPUEMU_EXPORT hipError_t hipGetSymbolSize(size_t* size, const void* symbol) {
  if (!size) return ret(hipErrorInvalidValue);
  if (hipError_t e = check_init()) return ret(e);
  void* p = nullptr;
  return ret(symbol_address(symbol, current_device(), &p, size));
}

// ===========================================================================
// Remplissages
// ===========================================================================
namespace {
template <class T>
hipError_t fill(void* dst, T value, size_t count) {
  if (count == 0) return hipSuccess;
  if (!dst) return hipErrorInvalidValue;
  if (!range_ok(dst, count * sizeof(T))) return hipErrorInvalidValue;
  if (sizeof(T) == 1) {
    memset(dst, (int)(unsigned char)value, count);
  } else {
    T* p = (T*)dst;
    std::fill(p, p + count, value);
  }
  return hipSuccess;
}
template <class T>
hipError_t fill2d(void* dst, size_t pitch, T value, size_t width, size_t height) {
  if (width == 0 || height == 0) return hipSuccess;
  if (!dst) return hipErrorInvalidValue;
  if (width * sizeof(T) > pitch) return hipErrorInvalidPitchValue;
  for (size_t y = 0; y < height; y++)
    if (hipError_t e = fill<T>((char*)dst + y * pitch, value, width)) return e;
  return hipSuccess;
}
hipError_t fill3d(hipPitchedPtr p, int value, hipExtent e) {
  if (e.width == 0 || e.height == 0 || e.depth == 0) return hipSuccess;
  size_t ys = p.ysize ? p.ysize : e.height;
  for (size_t z = 0; z < e.depth; z++)
    if (hipError_t r = fill2d<unsigned char>((char*)p.ptr + z * p.pitch * ys, p.pitch, (unsigned char)value,
                                             e.width, e.height))
      return r;
  return hipSuccess;
}
}  // namespace

GPUEMU_EXPORT hipError_t hipMemset(void* dst, int value, size_t n) { return ret(fill<unsigned char>(dst, value, n)); }
GPUEMU_EXPORT hipError_t hipMemsetAsync(void* dst, int value, size_t n, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemset(dst, value, n);
}
GPUEMU_EXPORT hipError_t hipMemsetD8(hipDeviceptr_t d, unsigned char v, size_t n) {
  return ret(fill<unsigned char>(d, v, n));
}
GPUEMU_EXPORT hipError_t hipMemsetD8Async(hipDeviceptr_t d, unsigned char v, size_t n, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemsetD8(d, v, n);
}
GPUEMU_EXPORT hipError_t hipMemsetD16(hipDeviceptr_t d, unsigned short v, size_t n) {
  return ret(fill<unsigned short>(d, v, n));
}
GPUEMU_EXPORT hipError_t hipMemsetD16Async(hipDeviceptr_t d, unsigned short v, size_t n, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemsetD16(d, v, n);
}
GPUEMU_EXPORT hipError_t hipMemsetD32(hipDeviceptr_t d, int v, size_t n) { return ret(fill<int>(d, v, n)); }
GPUEMU_EXPORT hipError_t hipMemsetD32Async(hipDeviceptr_t d, int v, size_t n, hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemsetD32(d, v, n);
}
GPUEMU_EXPORT hipError_t hipMemset2D(void* dst, size_t pitch, int value, size_t width, size_t height) {
  return ret(fill2d<unsigned char>(dst, pitch, (unsigned char)value, width, height));
}
GPUEMU_EXPORT hipError_t hipMemset2DAsync(void* dst, size_t pitch, int value, size_t width, size_t height,
                                          hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemset2D(dst, pitch, value, width, height);
}
GPUEMU_EXPORT hipError_t hipMemset3D(hipPitchedPtr p, int value, hipExtent e) { return ret(fill3d(p, value, e)); }
GPUEMU_EXPORT hipError_t hipMemset3DAsync(hipPitchedPtr p, int value, hipExtent e, hipStream_t s) {
  if (hipError_t r = stream_ok(s)) return ret(r);
  return ret(fill3d(p, value, e));
}
GPUEMU_EXPORT hipError_t hipMemsetD2D8(hipDeviceptr_t d, size_t pitch, unsigned char v, size_t w, size_t h) {
  return ret(fill2d<unsigned char>(d, pitch, v, w, h));
}
GPUEMU_EXPORT hipError_t hipMemsetD2D16(hipDeviceptr_t d, size_t pitch, unsigned short v, size_t w, size_t h) {
  return ret(fill2d<unsigned short>(d, pitch, v, w, h));
}
GPUEMU_EXPORT hipError_t hipMemsetD2D32(hipDeviceptr_t d, size_t pitch, unsigned int v, size_t w, size_t h) {
  return ret(fill2d<unsigned int>(d, pitch, v, w, h));
}
GPUEMU_EXPORT hipError_t hipMemsetD2D8Async(hipDeviceptr_t d, size_t pitch, unsigned char v, size_t w, size_t h,
                                            hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemsetD2D8(d, pitch, v, w, h);
}
GPUEMU_EXPORT hipError_t hipMemsetD2D16Async(hipDeviceptr_t d, size_t pitch, unsigned short v, size_t w, size_t h,
                                             hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemsetD2D16(d, pitch, v, w, h);
}
GPUEMU_EXPORT hipError_t hipMemsetD2D32Async(hipDeviceptr_t d, size_t pitch, unsigned int v, size_t w, size_t h,
                                             hipStream_t s) {
  if (hipError_t e = stream_ok(s)) return ret(e);
  return hipMemsetD2D32(d, pitch, v, w, h);
}
