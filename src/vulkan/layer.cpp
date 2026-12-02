// gpuemu — couche Vulkan VK_LAYER_GPUEMU_emulation (libgpuemu_vulkan_layer.so)
//
// But : qu'une application Vulkan (ncnn, vulkaninfo...) voie les GPU émulés
// (GPUEMU_GPUS) alors que le calcul est fait par lavapipe (Vulkan logiciel de Mesa).
//
// Principe : UN appareil lavapipe RÉEL par GPU émulé.
//   La session émulée fait charger N fois le pilote lavapipe par le chargeur Vulkan
//   (N manifestes ICD distincts listés dans VK_ADD_DRIVER_FILES, les autres pilotes étant
//   écartés par VK_LOADER_DRIVERS_SELECT, voir CMakeLists.txt) :
//   le chargeur crée alors N VkPhysicalDevice lavapipe indépendants. La couche associe
//   le i-ème au i-ème GPU émulé et ne fait que RÉÉCRIRE les réponses des requêtes
//   d'identité. Les handles ne sont jamais enveloppés : toutes les autres fonctions
//   (y compris celles d'extensions inconnues de la couche) vont directement à lavapipe.
//   Les appareils non-lavapipe (vrai GPU) et les lavapipe surnuméraires sont masqués
//   (GPUEMU_VULKAN_SHOW_REAL=1 : vrais appareils ajoutés après les GPU émulés).
//
// Ce qui est MAQUILLÉ (informatif, sans effet sur l'exécution) :
//   VkPhysicalDeviceProperties : vendorID, deviceID, deviceType, driverVersion,
//                                deviceName, pipelineCacheUUID
//   VkPhysicalDeviceIDProperties / Vulkan11Properties : deviceUUID (= UUID gpuemu), driverUUID
//   VkPhysicalDeviceDriverProperties / Vulkan12Properties : driverID, driverName,
//                                driverInfo, conformanceVersion
//   VkPhysicalDevicePCIBusInfoPropertiesEXT : bus PCI gpuemu        } extensions purement
//   VkPhysicalDeviceDrmPropertiesEXT : /dev/dri/cardN et renderDN  } informatives fournies
//                                par la couche (retirées de vkCreateDevice avant lavapipe)
//   Mémoire : taille du tas DEVICE_LOCAL = VRAM du profil, + un tas hôte (sans type de
//             mémoire) ; VK_EXT_memory_budget : usage = allocations de ce processus,
//             budget borné par la VRAM restante ET par la RAM réellement disponible.
//   En-tête des caches de pipelines (vendorID/deviceID/UUID) traduit dans les deux sens.
//
// Ce qui reste RÉEL (influence l'exécution) : apiVersion, toutes les limites (taille des
// work-groups, mémoire partagée, alignements...), sous-groupes (taille, opérations,
// étages), fonctionnalités, extensions, formats, files d'attente, types de mémoire
// (nombre, drapeaux, indices), maxMemoryAllocationSize, conformité des shaders...
//
// Intégration supervision : la mémoire allouée (vkAllocateMemory) et l'activité des files
// (soumission → attente) sont publiées dans l'état partagé gpuemu (nvidia-smi, rocm-smi).
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "gpuemu/shared_state.h"
#include "vk_identity.h"

namespace gpuemu::vk {
namespace {

constexpr const char* kLayerName = "VK_LAYER_GPUEMU_emulation";
constexpr uint32_t kDrmMajor = 226;

// Extensions d'appareil purement informatives, implémentées ENTIÈREMENT par la couche
// (aucune commande, aucune fonctionnalité : seulement une structure de propriétés).
const VkExtensionProperties kLayerDeviceExts[] = {
    {VK_EXT_PCI_BUS_INFO_EXTENSION_NAME, VK_EXT_PCI_BUS_INFO_SPEC_VERSION},
    {VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME, VK_EXT_PHYSICAL_DEVICE_DRM_SPEC_VERSION},
};

using Key = void*;
// Clé de dispatch d'un objet dispatchable (le chargeur y place sa table de dispatch).
Key key_of(const void* h) { return h ? *(void* const*)h : nullptr; }

template <class T>
uint64_t handle_u64(T h) {
  if constexpr (std::is_pointer_v<T>) return (uint64_t)(uintptr_t)h;
  else return (uint64_t)h;
}

struct InstanceData;

struct PhysData {
  InstanceData* inst = nullptr;
  VkPhysicalDevice handle = VK_NULL_HANDLE;
  bool lavapipe = false;
  int emu_index = -1;                  // -1 : appareil transmis tel quel
  const EmuDevice* emu = nullptr;
  Identity id;                         // identité maquillée (si emu)
  VkPhysicalDeviceProperties real{};   // propriétés réelles (lavapipe)
  RealDriverInfo real_drv;             // version / driverInfo / UUID de cache réels
  bool native_ext[std::size(kLayerDeviceExts)] = {};
};

struct InstanceData {
  VkInstance instance = VK_NULL_HANDLE;
  bool emulate = false;
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  PFN_vkDestroyInstance DestroyInstance = nullptr;
  PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
  PFN_vkEnumeratePhysicalDeviceGroups EnumeratePhysicalDeviceGroups = nullptr;
  PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
  PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2 = nullptr;
  PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;

  std::mutex refresh_mu;
  std::vector<std::unique_ptr<PhysData>> phys;  // tous les appareils réels vus
  std::vector<PhysData*> visible;               // ordre présenté à l'application
  size_t next_emu = 0;                          // prochain GPU émulé à attribuer
};

struct DeviceData {
  VkDevice device = VK_NULL_HANDLE;
  int emu_index = -1;
  // Valeurs réelles et maquillées de l'en-tête de cache de pipelines
  uint32_t real_vendor = 0, real_device = 0, fake_vendor = 0, fake_device = 0;
  uint8_t real_uuid[VK_UUID_SIZE] = {}, fake_uuid[VK_UUID_SIZE] = {};

  PFN_vkGetDeviceProcAddr gdpa = nullptr;
  PFN_vkDestroyDevice DestroyDevice = nullptr;
  PFN_vkAllocateMemory AllocateMemory = nullptr;
  PFN_vkFreeMemory FreeMemory = nullptr;
  PFN_vkGetPipelineCacheData GetPipelineCacheData = nullptr;
  PFN_vkCreatePipelineCache CreatePipelineCache = nullptr;
  PFN_vkQueueSubmit QueueSubmit = nullptr;
  PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
  PFN_vkQueueSubmit2 QueueSubmit2KHR = nullptr;
  PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
  PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
  PFN_vkWaitForFences WaitForFences = nullptr;
  PFN_vkGetFenceStatus GetFenceStatus = nullptr;

  std::mutex mu;
  std::unordered_map<uint64_t, VkDeviceSize> allocs;  // VkDeviceMemory → taille
  std::atomic<uint64_t> busy_since{0};                 // 1re soumission non encore attendue
};

struct Globals {
  std::mutex mu;
  std::unordered_map<Key, InstanceData*> instances;  // clé de dispatch de VkInstance
  std::unordered_map<Key, InstanceData*> pd_keys;    // clé de dispatch des VkPhysicalDevice
  std::unordered_map<VkPhysicalDevice, PhysData*> phys;
  std::unordered_map<Key, DeviceData*> devices;      // clé de dispatch de VkDevice (= VkQueue)
  std::atomic<int64_t> used[shm::kMaxDevices] = {};  // octets alloués par ce processus
};

// Jamais détruit : des appels peuvent survenir pendant la sortie du processus.
Globals& G() {
  static Globals* g = new Globals();
  return *g;
}

bool show_real_devices() { return env_long("GPUEMU_VULKAN_SHOW_REAL", 0) != 0; }

template <class T>
VkResult fill_out(const std::vector<T>& src, uint32_t* pCount, T* pOut) {
  if (!pOut) {
    *pCount = (uint32_t)src.size();
    return VK_SUCCESS;
  }
  uint32_t n = std::min<uint32_t>(*pCount, (uint32_t)src.size());
  for (uint32_t i = 0; i < n; i++) pOut[i] = src[i];
  *pCount = n;
  return n < src.size() ? VK_INCOMPLETE : VK_SUCCESS;
}

InstanceData* instance_of(VkInstance inst) {
  std::lock_guard<std::mutex> lk(G().mu);
  auto it = G().instances.find(key_of(inst));
  return it == G().instances.end() ? nullptr : it->second;
}

// Appareil physique → données de la couche (nullptr si inconnu) et instance propriétaire.
PhysData* phys_of(VkPhysicalDevice pd, InstanceData** inst) {
  std::lock_guard<std::mutex> lk(G().mu);
  auto& g = G();
  if (auto it = g.phys.find(pd); it != g.phys.end()) {
    *inst = it->second->inst;
    return it->second;
  }
  *inst = nullptr;
  if (auto it = g.pd_keys.find(key_of(pd)); it != g.pd_keys.end()) *inst = it->second;
  else if (auto jt = g.instances.find(key_of(pd)); jt != g.instances.end()) *inst = jt->second;
  else if (!g.instances.empty()) *inst = g.instances.begin()->second;  // même chaîne : mêmes fonctions
  return nullptr;
}

DeviceData* device_of(const void* dispatchable) {
  std::lock_guard<std::mutex> lk(G().mu);
  auto it = G().devices.find(key_of(dispatchable));
  return it == G().devices.end() ? nullptr : it->second;
}

bool is_lavapipe(const VkPhysicalDeviceProperties& p, VkDriverId drv) {
  if (drv == VK_DRIVER_ID_MESA_LLVMPIPE) return true;
  return p.vendorID == VK_VENDOR_ID_MESA && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU &&
         strncmp(p.deviceName, "llvmpipe", 8) == 0;
}

// Interroge le VRAI pilote (couche suivante) sur un nouvel appareil.
void query_real(InstanceData* in, PhysData& p) {
  in->GetPhysicalDeviceProperties(p.handle, &p.real);
  VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  if (in->GetPhysicalDeviceProperties2 && p.real.apiVersion >= VK_API_VERSION_1_2) {
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &drv};
    in->GetPhysicalDeviceProperties2(p.handle, &p2);
  }
  p.lavapipe = is_lavapipe(p.real, drv.driverID);
  if (in->EnumerateDeviceExtensionProperties) {
    uint32_t n = 0;
    if (in->EnumerateDeviceExtensionProperties(p.handle, nullptr, &n, nullptr) == VK_SUCCESS) {
      std::vector<VkExtensionProperties> e(n);
      in->EnumerateDeviceExtensionProperties(p.handle, nullptr, &n, e.data());
      e.resize(n);
      for (size_t k = 0; k < std::size(kLayerDeviceExts); k++)
        for (auto& x : e)
          if (!strcmp(x.extensionName, kLayerDeviceExts[k].extensionName)) p.native_ext[k] = true;
    }
  }
  p.real_drv.driver_version = p.real.driverVersion;
  p.real_drv.driver_info = drv.driverInfo;
  memcpy(p.real_drv.pipeline_cache_uuid, p.real.pipelineCacheUUID, VK_UUID_SIZE);
}

// (Ré)énumère les appareils réels et recalcule la liste visible.
VkResult refresh(InstanceData* in) {
  std::lock_guard<std::mutex> rl(in->refresh_mu);
  std::vector<VkPhysicalDevice> real;
  VkResult r;
  do {
    uint32_t n = 0;
    r = in->EnumeratePhysicalDevices(in->instance, &n, nullptr);
    if (r < 0) return r;
    real.resize(n);
    r = in->EnumeratePhysicalDevices(in->instance, &n, real.data());
    if (r < 0) return r;
    real.resize(n);
  } while (r == VK_INCOMPLETE);

  // Nouveaux appareils : interrogés hors du verrou global.
  std::vector<std::unique_ptr<PhysData>> fresh;
  {
    std::lock_guard<std::mutex> lk(G().mu);
    for (VkPhysicalDevice h : real)
      if (!G().phys.count(h)) {
        auto p = std::make_unique<PhysData>();
        p->inst = in;
        p->handle = h;
        fresh.push_back(std::move(p));
      }
  }
  for (auto& p : fresh) query_real(in, *p);

  const auto& emus = emu_devices();
  std::lock_guard<std::mutex> lk(G().mu);
  for (auto& p : fresh) {
    if (p->lavapipe && in->next_emu < emus.size()) {
      p->emu_index = (int)in->next_emu++;
      p->emu = &emus[(size_t)p->emu_index];
      p->id = make_identity(*p->emu, emu_config(), p->real_drv);
      GE_INFO("vulkan", "appareil lavapipe %p → GPU émulé %d (%s)", (void*)p->handle, p->emu_index,
              p->id.device_name.c_str());
    }
    G().phys[p->handle] = p.get();
    G().pd_keys[key_of(p->handle)] = in;
    in->phys.push_back(std::move(p));
  }

  std::vector<PhysData*> emulated, others;
  size_t n_lvp = 0;
  for (VkPhysicalDevice h : real) {
    PhysData* p = G().phys[h];
    if (p->lavapipe) n_lvp++;
    (p->emu ? emulated : others).push_back(p);
  }
  std::stable_sort(emulated.begin(), emulated.end(),
                   [](const PhysData* a, const PhysData* b) { return a->emu_index < b->emu_index; });
  in->visible = emulated;
  if (emulated.empty() || show_real_devices())
    for (PhysData* p : others)
      if (!(p->lavapipe && !emulated.empty())) in->visible.push_back(p);  // lavapipe en trop : masqué

  static std::atomic<bool> warned{false};  // une fois par processus
  if (emulated.size() < emus.size() && !warned.exchange(true)) {
    if (n_lvp == 0)
      GE_WARN("vulkan",
              "aucun appareil lavapipe : les GPU émulés ne sont pas visibles en Vulkan (manifestes ICD "
              "gpuemu_lvp_NN.json absents de VK_ADD_DRIVER_FILES ?)");
    else
      GE_WARN("vulkan",
              "%zu GPU émulé(s) mais %zu instance(s) lavapipe : %zu GPU émulé(s) visible(s) en Vulkan "
              "(VK_ADD_DRIVER_FILES doit lister un manifeste gpuemu_lvp_NN.json par GPU)",
              emus.size(), n_lvp, emulated.size());
  }
  return VK_SUCCESS;
}

// --- Maquillage des propriétés --------------------------------------------------------

void patch_props(const PhysData& p, VkPhysicalDeviceProperties& pr) {
  const Identity& id = p.id;
  pr.vendorID = id.vendor_id;
  pr.deviceID = id.device_id;
  pr.deviceType = id.device_type;
  pr.driverVersion = id.driver_version;
  copy_cstr(pr.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE, id.device_name);
  memcpy(pr.pipelineCacheUUID, id.pipeline_cache_uuid, VK_UUID_SIZE);
  // apiVersion, limits et sparseProperties restent ceux de lavapipe.
}

void patch_driver(const Identity& id, VkDriverId& drv_id, char* name, char* info, VkConformanceVersion& conf) {
  drv_id = id.driver_id;
  copy_cstr(name, VK_MAX_DRIVER_NAME_SIZE, id.driver_name);
  copy_cstr(info, VK_MAX_DRIVER_INFO_SIZE, id.driver_info);
  conf = id.conformance;
}

void patch_props_chain(const PhysData& p, void* pNext) {
  const Identity& id = p.id;
  for (auto* s = (VkBaseOutStructure*)pNext; s; s = s->pNext) {
    switch (s->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
        auto* q = (VkPhysicalDeviceIDProperties*)s;
        memcpy(q->deviceUUID, id.device_uuid, VK_UUID_SIZE);
        memcpy(q->driverUUID, id.driver_uuid, VK_UUID_SIZE);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
        auto* q = (VkPhysicalDeviceVulkan11Properties*)s;  // sous-groupes : inchangés (réels)
        memcpy(q->deviceUUID, id.device_uuid, VK_UUID_SIZE);
        memcpy(q->driverUUID, id.driver_uuid, VK_UUID_SIZE);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
        auto* q = (VkPhysicalDeviceDriverProperties*)s;
        patch_driver(id, q->driverID, q->driverName, q->driverInfo, q->conformanceVersion);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
        auto* q = (VkPhysicalDeviceVulkan12Properties*)s;  // contrôles flottants etc. : inchangés
        patch_driver(id, q->driverID, q->driverName, q->driverInfo, q->conformanceVersion);
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT: {
        auto* q = (VkPhysicalDevicePCIBusInfoPropertiesEXT*)s;
        q->pciDomain = id.pci_domain;
        q->pciBus = id.pci_bus;
        q->pciDevice = id.pci_device;
        q->pciFunction = id.pci_function;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT: {
        auto* q = (VkPhysicalDeviceDrmPropertiesEXT*)s;
        q->hasPrimary = VK_TRUE;
        q->hasRender = VK_TRUE;
        q->primaryMajor = kDrmMajor;
        q->primaryMinor = id.drm_primary_minor;
        q->renderMajor = kDrmMajor;
        q->renderMinor = id.drm_render_minor;
        break;
      }
      default:
        break;
    }
  }
}

// Tas : le premier tas DEVICE_LOCAL prend la taille de la VRAM ; un tas hôte (sans type de
// mémoire, donc jamais utilisé pour une allocation) est ajouté comme sur un GPU discret.
// Les types de mémoire (nombre, drapeaux, heapIndex) ne sont PAS modifiés.
void patch_memory(const PhysData& p, VkPhysicalDeviceMemoryProperties& m, VkPhysicalDeviceMemoryBudgetPropertiesEXT* b) {
  uint32_t n = m.memoryHeapCount;
  int dl = -1;
  VkDeviceSize host_size = 0;
  for (uint32_t i = 0; i < n; i++) {
    host_size = std::max(host_size, m.memoryHeaps[i].size);
    if (dl < 0 && (m.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) dl = (int)i;
  }
  // RAM réellement disponible selon lavapipe (budget - usage du tas réel)
  VkDeviceSize real_avail = 0;
  if (b && dl >= 0)
    real_avail = b->heapBudget[dl] > b->heapUsage[dl] ? b->heapBudget[dl] - b->heapUsage[dl] : 0;
  VkDeviceSize vram = p.id.vram_bytes;
  if (dl >= 0 && vram) m.memoryHeaps[dl].size = vram;
  bool host_heap = dl >= 0 && n < VK_MAX_MEMORY_HEAPS;
  if (host_heap) {
    m.memoryHeaps[n].size = host_size;
    m.memoryHeaps[n].flags = 0;
    m.memoryHeapCount = n + 1;
  }
  if (b && dl >= 0) {
    int idx = p.emu_index;
    int64_t own = idx < shm::kMaxDevices ? std::max<int64_t>(0, G().used[idx].load()) : 0;
    uint64_t total = shm::device_activity(idx).mem_used;  // tous les processus
    uint64_t others = total > (uint64_t)own ? total - (uint64_t)own : 0;
    VkDeviceSize budget = vram > others ? vram - others : 0;
    budget = std::min<VkDeviceSize>(budget, (VkDeviceSize)own + real_avail);
    budget = std::max<VkDeviceSize>(budget, (VkDeviceSize)own);
    b->heapUsage[dl] = (VkDeviceSize)own;
    b->heapBudget[dl] = budget;
    if (host_heap) {
      b->heapUsage[n] = 0;
      b->heapBudget[n] = real_avail;
    }
    for (uint32_t i = m.memoryHeapCount; i < VK_MAX_MEMORY_HEAPS; i++) b->heapBudget[i] = b->heapUsage[i] = 0;
  }
}

// --- Fonctions d'instance -------------------------------------------------------------

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance, const char* pName);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char* pName);

VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* alloc,
                                              VkInstance* pInstance) {
  auto* link = (VkLayerInstanceCreateInfo*)ci->pNext;
  while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && link->function == VK_LAYER_LINK_INFO))
    link = (VkLayerInstanceCreateInfo*)link->pNext;
  if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;  // la couche suivante lira le maillon suivant
  auto create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
  if (!create) return VK_ERROR_INITIALIZATION_FAILED;
  VkResult r = create(ci, alloc, pInstance);
  if (r != VK_SUCCESS) return r;

  auto* in = new InstanceData();
  VkInstance i = *pInstance;
  in->instance = i;
  in->gipa = gipa;
  in->emulate = !emu_devices().empty();
#define GE_LOAD(name) in->name = (PFN_vk##name)gipa(i, "vk" #name)
  GE_LOAD(DestroyInstance);
  GE_LOAD(EnumeratePhysicalDevices);
  GE_LOAD(EnumeratePhysicalDeviceGroups);
  GE_LOAD(GetPhysicalDeviceProperties);
  GE_LOAD(GetPhysicalDeviceProperties2);
  GE_LOAD(GetPhysicalDeviceMemoryProperties);
  GE_LOAD(GetPhysicalDeviceMemoryProperties2);
  GE_LOAD(EnumerateDeviceExtensionProperties);
#undef GE_LOAD
  if (!in->EnumeratePhysicalDeviceGroups)
    in->EnumeratePhysicalDeviceGroups = (PFN_vkEnumeratePhysicalDeviceGroups)gipa(i, "vkEnumeratePhysicalDeviceGroupsKHR");
  if (!in->GetPhysicalDeviceProperties2)
    in->GetPhysicalDeviceProperties2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(i, "vkGetPhysicalDeviceProperties2KHR");
  if (!in->GetPhysicalDeviceMemoryProperties2)
    in->GetPhysicalDeviceMemoryProperties2 =
        (PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(i, "vkGetPhysicalDeviceMemoryProperties2KHR");
  {
    std::lock_guard<std::mutex> lk(G().mu);
    G().instances[key_of(i)] = in;
  }
  GE_DEBUG("vulkan", "instance %p créée (%s)", (void*)i, in->emulate ? "émulation active" : "transparente");
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance instance, const VkAllocationCallbacks* alloc) {
  InstanceData* in = nullptr;
  {
    std::lock_guard<std::mutex> lk(G().mu);
    auto it = G().instances.find(key_of(instance));
    if (it == G().instances.end()) return;
    in = it->second;
    G().instances.erase(it);
    for (auto& p : in->phys) {
      G().phys.erase(p->handle);
      auto k = G().pd_keys.find(key_of(p->handle));
      if (k != G().pd_keys.end() && k->second == in) G().pd_keys.erase(k);
    }
  }
  if (in->DestroyInstance) in->DestroyInstance(instance, alloc);
  delete in;
}

VKAPI_ATTR VkResult VKAPI_CALL EnumeratePhysicalDevices(VkInstance instance, uint32_t* pCount, VkPhysicalDevice* pDevs) {
  InstanceData* in = instance_of(instance);
  if (!in) return VK_ERROR_INITIALIZATION_FAILED;
  if (!in->emulate) return in->EnumeratePhysicalDevices(instance, pCount, pDevs);
  VkResult r = refresh(in);
  if (r < 0) return r;
  std::vector<VkPhysicalDevice> vis;
  {
    std::lock_guard<std::mutex> lk(in->refresh_mu);
    for (PhysData* p : in->visible) vis.push_back(p->handle);
  }
  return fill_out(vis, pCount, pDevs);
}

VKAPI_ATTR VkResult VKAPI_CALL EnumeratePhysicalDeviceGroups(VkInstance instance, uint32_t* pCount,
                                                             VkPhysicalDeviceGroupProperties* pGroups) {
  InstanceData* in = instance_of(instance);
  if (!in || !in->EnumeratePhysicalDeviceGroups) return VK_ERROR_INITIALIZATION_FAILED;
  if (!in->emulate) return in->EnumeratePhysicalDeviceGroups(instance, pCount, pGroups);
  VkResult r = refresh(in);
  if (r < 0) return r;
  std::vector<VkPhysicalDeviceGroupProperties> real;
  do {
    uint32_t n = 0;
    r = in->EnumeratePhysicalDeviceGroups(instance, &n, nullptr);
    if (r < 0) return r;
    real.assign(n, VkPhysicalDeviceGroupProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES});
    r = in->EnumeratePhysicalDeviceGroups(instance, &n, real.data());
    if (r < 0) return r;
    real.resize(n);
  } while (r == VK_INCOMPLETE);

  std::vector<PhysData*> vis;
  {
    std::lock_guard<std::mutex> lk(in->refresh_mu);
    vis = in->visible;
  }
  // Un groupe par groupe réel contenant des appareils visibles, dans l'ordre des appareils visibles.
  std::vector<VkPhysicalDeviceGroupProperties> out;
  std::vector<bool> used(real.size(), false);
  for (PhysData* p : vis) {
    size_t gi = real.size();
    for (size_t g = 0; g < real.size() && gi == real.size(); g++)
      for (uint32_t k = 0; k < real[g].physicalDeviceCount; k++)
        if (real[g].physicalDevices[k] == p->handle) gi = g;
    VkPhysicalDeviceGroupProperties grp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES};
    if (gi == real.size()) {  // appareil hors groupe (ne devrait pas arriver) : groupe singleton
      grp.physicalDeviceCount = 1;
      grp.physicalDevices[0] = p->handle;
      out.push_back(grp);
      continue;
    }
    if (used[gi]) continue;
    used[gi] = true;
    for (PhysData* q : vis)
      for (uint32_t k = 0; k < real[gi].physicalDeviceCount; k++)
        if (real[gi].physicalDevices[k] == q->handle) grp.physicalDevices[grp.physicalDeviceCount++] = q->handle;
    grp.subsetAllocation = grp.physicalDeviceCount > 1 ? real[gi].subsetAllocation : VK_FALSE;
    out.push_back(grp);
  }
  if (!pGroups) {
    *pCount = (uint32_t)out.size();
    return VK_SUCCESS;
  }
  uint32_t n = std::min<uint32_t>(*pCount, (uint32_t)out.size());
  for (uint32_t i = 0; i < n; i++) {  // sType/pNext de l'application préservés
    pGroups[i].physicalDeviceCount = out[i].physicalDeviceCount;
    memcpy(pGroups[i].physicalDevices, out[i].physicalDevices, sizeof out[i].physicalDevices);
    pGroups[i].subsetAllocation = out[i].subsetAllocation;
  }
  *pCount = n;
  return n < out.size() ? VK_INCOMPLETE : VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties(VkPhysicalDevice pd, VkPhysicalDeviceProperties* pProps) {
  InstanceData* in;
  PhysData* p = phys_of(pd, &in);
  if (!in) return;
  in->GetPhysicalDeviceProperties(pd, pProps);
  if (p && p->emu) patch_props(*p, *pProps);
}

VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* pProps) {
  InstanceData* in;
  PhysData* p = phys_of(pd, &in);
  if (!in) return;
  if (in->GetPhysicalDeviceProperties2) in->GetPhysicalDeviceProperties2(pd, pProps);
  else in->GetPhysicalDeviceProperties(pd, &pProps->properties);
  if (p && p->emu) {
    patch_props(*p, pProps->properties);
    patch_props_chain(*p, pProps->pNext);
  }
}

VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceMemoryProperties(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties* pMem) {
  InstanceData* in;
  PhysData* p = phys_of(pd, &in);
  if (!in) return;
  in->GetPhysicalDeviceMemoryProperties(pd, pMem);
  if (p && p->emu) patch_memory(*p, *pMem, nullptr);
}

VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2* pMem) {
  InstanceData* in;
  PhysData* p = phys_of(pd, &in);
  if (!in) return;
  if (in->GetPhysicalDeviceMemoryProperties2) in->GetPhysicalDeviceMemoryProperties2(pd, pMem);
  else in->GetPhysicalDeviceMemoryProperties(pd, &pMem->memoryProperties);
  if (!p || !p->emu) return;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT* budget = nullptr;
  for (auto* s = (VkBaseOutStructure*)pMem->pNext; s; s = s->pNext)
    if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT)
      budget = (VkPhysicalDeviceMemoryBudgetPropertiesEXT*)s;
  patch_memory(*p, pMem->memoryProperties, budget);
}

VKAPI_ATTR VkResult VKAPI_CALL EnumerateDeviceExtensionProperties(VkPhysicalDevice pd, const char* pLayerName,
                                                                  uint32_t* pCount, VkExtensionProperties* pProps) {
  if (pLayerName && !strcmp(pLayerName, kLayerName)) {
    std::vector<VkExtensionProperties> mine(std::begin(kLayerDeviceExts), std::end(kLayerDeviceExts));
    return fill_out(mine, pCount, pProps);
  }
  InstanceData* in;
  PhysData* p = phys_of(pd, &in);
  if (!in || !in->EnumerateDeviceExtensionProperties) return VK_ERROR_INITIALIZATION_FAILED;
  if (pLayerName || !p || !p->emu) return in->EnumerateDeviceExtensionProperties(pd, pLayerName, pCount, pProps);
  // Liste RÉELLE de lavapipe + les extensions informatives de la couche
  std::vector<VkExtensionProperties> all;
  VkResult r;
  do {
    uint32_t n = 0;
    r = in->EnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    if (r < 0) return r;
    all.resize(n);
    r = in->EnumerateDeviceExtensionProperties(pd, nullptr, &n, all.data());
    if (r < 0) return r;
    all.resize(n);
  } while (r == VK_INCOMPLETE);
  for (size_t k = 0; k < std::size(kLayerDeviceExts); k++)
    if (!p->native_ext[k]) all.push_back(kLayerDeviceExts[k]);
  return fill_out(all, pCount, pProps);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo* ci,
                                            const VkAllocationCallbacks* alloc, VkDevice* pDevice) {
  auto* link = (VkLayerDeviceCreateInfo*)ci->pNext;
  while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && link->function == VK_LAYER_LINK_INFO))
    link = (VkLayerDeviceCreateInfo*)link->pNext;
  if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;

  InstanceData* in;
  PhysData* p = phys_of(pd, &in);
  auto create = (PFN_vkCreateDevice)gipa(in ? in->instance : VK_NULL_HANDLE, "vkCreateDevice");
  if (!create) return VK_ERROR_INITIALIZATION_FAILED;

  // Les extensions fournies par la couche ne sont pas transmises à lavapipe.
  VkDeviceCreateInfo ci2 = *ci;
  std::vector<const char*> exts;
  if (p && p->emu) {
    for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
      const char* e = ci->ppEnabledExtensionNames[i];
      bool ours = false;
      for (size_t k = 0; k < std::size(kLayerDeviceExts); k++)
        if (!strcmp(e, kLayerDeviceExts[k].extensionName) && !p->native_ext[k]) ours = true;
      if (!ours) exts.push_back(e);
    }
    ci2.enabledExtensionCount = (uint32_t)exts.size();
    ci2.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
  }
  VkResult r = create(pd, &ci2, alloc, pDevice);
  if (r != VK_SUCCESS) return r;

  auto* dd = new DeviceData();
  VkDevice d = *pDevice;
  dd->device = d;
  dd->gdpa = gdpa;
  if (p && p->emu) {
    dd->emu_index = p->emu_index;
    dd->real_vendor = p->real.vendorID;
    dd->real_device = p->real.deviceID;
    memcpy(dd->real_uuid, p->real.pipelineCacheUUID, VK_UUID_SIZE);
    dd->fake_vendor = p->id.vendor_id;
    dd->fake_device = p->id.device_id;
    memcpy(dd->fake_uuid, p->id.pipeline_cache_uuid, VK_UUID_SIZE);
  }
#define GE_LOAD(name) dd->name = (PFN_vk##name)gdpa(d, "vk" #name)
  GE_LOAD(DestroyDevice);
  GE_LOAD(AllocateMemory);
  GE_LOAD(FreeMemory);
  GE_LOAD(GetPipelineCacheData);
  GE_LOAD(CreatePipelineCache);
  GE_LOAD(QueueSubmit);
  GE_LOAD(QueueSubmit2);
  GE_LOAD(QueueWaitIdle);
  GE_LOAD(DeviceWaitIdle);
  GE_LOAD(WaitForFences);
  GE_LOAD(GetFenceStatus);
#undef GE_LOAD
  dd->QueueSubmit2KHR = (PFN_vkQueueSubmit2)gdpa(d, "vkQueueSubmit2KHR");
  {
    std::lock_guard<std::mutex> lk(G().mu);
    G().devices[key_of(d)] = dd;
  }
  return VK_SUCCESS;
}

// --- Fonctions d'appareil -------------------------------------------------------------

void account(DeviceData* dd, int64_t delta) {
  if (dd->emu_index < 0 || dd->emu_index >= shm::kMaxDevices || !delta) return;
  G().used[dd->emu_index] += delta;
  shm::add_mem(dd->emu_index, delta);
}

VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice device, const VkAllocationCallbacks* alloc) {
  DeviceData* dd = nullptr;
  {
    std::lock_guard<std::mutex> lk(G().mu);
    auto it = G().devices.find(key_of(device));
    if (it == G().devices.end()) return;
    dd = it->second;
    G().devices.erase(it);
  }
  int64_t leaked = 0;
  for (auto& a : dd->allocs) leaked += (int64_t)a.second;  // mémoire non libérée par l'application
  account(dd, -leaked);
  if (dd->DestroyDevice) dd->DestroyDevice(device, alloc);
  delete dd;
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info,
                                              const VkAllocationCallbacks* alloc, VkDeviceMemory* pMem) {
  DeviceData* dd = device_of(device);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->AllocateMemory(device, info, alloc, pMem);
  if (r == VK_SUCCESS && dd->emu_index >= 0) {
    {
      std::lock_guard<std::mutex> lk(dd->mu);
      dd->allocs[handle_u64(*pMem)] = info->allocationSize;
    }
    account(dd, (int64_t)info->allocationSize);
  }
  return r;
}

VKAPI_ATTR void VKAPI_CALL FreeMemory(VkDevice device, VkDeviceMemory mem, const VkAllocationCallbacks* alloc) {
  DeviceData* dd = device_of(device);
  if (!dd) return;
  int64_t size = 0;
  if (mem != VK_NULL_HANDLE && dd->emu_index >= 0) {
    std::lock_guard<std::mutex> lk(dd->mu);
    auto it = dd->allocs.find(handle_u64(mem));
    if (it != dd->allocs.end()) {
      size = (int64_t)it->second;
      dd->allocs.erase(it);
    }
  }
  dd->FreeMemory(device, mem, alloc);
  account(dd, -size);
}

// En-tête VkPipelineCacheHeaderVersionOne : 16 octets puis l'UUID (32 octets en tout).
struct CacheHeader {
  uint32_t size, version, vendor, device;
  uint8_t uuid[VK_UUID_SIZE];
};
static_assert(sizeof(CacheHeader) == 32);

// lavapipe écrit SES identifiants dans l'en-tête : on les remplace par ceux du GPU émulé
// (une application qui valide l'en-tête contre vkGetPhysicalDeviceProperties l'accepte).
VKAPI_ATTR VkResult VKAPI_CALL GetPipelineCacheData(VkDevice device, VkPipelineCache cache, size_t* pSize, void* pData) {
  DeviceData* dd = device_of(device);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->GetPipelineCacheData(device, cache, pSize, pData);
  if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && pData && dd->emu_index >= 0 && *pSize >= sizeof(CacheHeader)) {
    CacheHeader h;
    memcpy(&h, pData, sizeof h);
    if (h.version == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && h.vendor == dd->real_vendor && h.device == dd->real_device &&
        !memcmp(h.uuid, dd->real_uuid, VK_UUID_SIZE)) {
      h.vendor = dd->fake_vendor;
      h.device = dd->fake_device;
      memcpy(h.uuid, dd->fake_uuid, VK_UUID_SIZE);
      memcpy(pData, &h, sizeof h);
    }
  }
  return r;
}

// ... et l'inverse au rechargement, pour que lavapipe reconnaisse ses données.
VKAPI_ATTR VkResult VKAPI_CALL CreatePipelineCache(VkDevice device, const VkPipelineCacheCreateInfo* ci,
                                                   const VkAllocationCallbacks* alloc, VkPipelineCache* pCache) {
  DeviceData* dd = device_of(device);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  if (dd->emu_index >= 0 && ci->initialDataSize >= sizeof(CacheHeader) && ci->pInitialData) {
    CacheHeader h;
    memcpy(&h, ci->pInitialData, sizeof h);
    if (h.version == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && h.vendor == dd->fake_vendor && h.device == dd->fake_device &&
        !memcmp(h.uuid, dd->fake_uuid, VK_UUID_SIZE)) {
      std::vector<uint8_t> data((const uint8_t*)ci->pInitialData, (const uint8_t*)ci->pInitialData + ci->initialDataSize);
      h.vendor = dd->real_vendor;
      h.device = dd->real_device;
      memcpy(h.uuid, dd->real_uuid, VK_UUID_SIZE);
      memcpy(data.data(), &h, sizeof h);
      VkPipelineCacheCreateInfo ci2 = *ci;
      ci2.pInitialData = data.data();
      return dd->CreatePipelineCache(device, &ci2, alloc, pCache);
    }
  }
  return dd->CreatePipelineCache(device, ci, alloc, pCache);
}

// Activité (taux d'utilisation de nvidia-smi / rocm-smi) : intervalle entre la première
// soumission et l'attente qui la termine.
void mark_busy(DeviceData* dd) {
  if (dd->emu_index < 0) return;
  uint64_t zero = 0;
  dd->busy_since.compare_exchange_strong(zero, shm::now_ns());
}
void mark_idle(DeviceData* dd) {
  if (dd->emu_index < 0) return;
  uint64_t t0 = dd->busy_since.exchange(0);
  if (t0) shm::report_kernel(dd->emu_index, t0, shm::now_ns());
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo* s, VkFence f) {
  DeviceData* dd = device_of(q);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->QueueSubmit(q, n, s, f);
  if (r == VK_SUCCESS && n) mark_busy(dd);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2* s, VkFence f) {
  DeviceData* dd = device_of(q);
  if (!dd || !dd->QueueSubmit2) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->QueueSubmit2(q, n, s, f);
  if (r == VK_SUCCESS && n) mark_busy(dd);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2KHR(VkQueue q, uint32_t n, const VkSubmitInfo2* s, VkFence f) {
  DeviceData* dd = device_of(q);
  if (!dd || !dd->QueueSubmit2KHR) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->QueueSubmit2KHR(q, n, s, f);
  if (r == VK_SUCCESS && n) mark_busy(dd);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL QueueWaitIdle(VkQueue q) {
  DeviceData* dd = device_of(q);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->QueueWaitIdle(q);
  if (r == VK_SUCCESS) mark_idle(dd);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL DeviceWaitIdle(VkDevice device) {
  DeviceData* dd = device_of(device);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->DeviceWaitIdle(device);
  if (r == VK_SUCCESS) mark_idle(dd);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL WaitForFences(VkDevice device, uint32_t n, const VkFence* f, VkBool32 all, uint64_t timeout) {
  DeviceData* dd = device_of(device);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->WaitForFences(device, n, f, all, timeout);
  if (r == VK_SUCCESS) mark_idle(dd);
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL GetFenceStatus(VkDevice device, VkFence f) {
  DeviceData* dd = device_of(device);
  if (!dd) return VK_ERROR_DEVICE_LOST;
  VkResult r = dd->GetFenceStatus(device, f);
  if (r == VK_SUCCESS) mark_idle(dd);
  return r;
}

// --- Résolution des fonctions ---------------------------------------------------------

struct Entry {
  const char* name;
  PFN_vkVoidFunction fn;
};
#define GE_FN(n, f) {n, (PFN_vkVoidFunction)(f)}

const Entry kInstanceFns[] = {
    GE_FN("vkGetInstanceProcAddr", GetInstanceProcAddr),
    GE_FN("vkCreateInstance", CreateInstance),
    GE_FN("vkDestroyInstance", DestroyInstance),
    GE_FN("vkEnumeratePhysicalDevices", EnumeratePhysicalDevices),
    GE_FN("vkEnumeratePhysicalDeviceGroups", EnumeratePhysicalDeviceGroups),
    GE_FN("vkEnumeratePhysicalDeviceGroupsKHR", EnumeratePhysicalDeviceGroups),
    GE_FN("vkGetPhysicalDeviceProperties", GetPhysicalDeviceProperties),
    GE_FN("vkGetPhysicalDeviceProperties2", GetPhysicalDeviceProperties2),
    GE_FN("vkGetPhysicalDeviceProperties2KHR", GetPhysicalDeviceProperties2),
    GE_FN("vkGetPhysicalDeviceMemoryProperties", GetPhysicalDeviceMemoryProperties),
    GE_FN("vkGetPhysicalDeviceMemoryProperties2", GetPhysicalDeviceMemoryProperties2),
    GE_FN("vkGetPhysicalDeviceMemoryProperties2KHR", GetPhysicalDeviceMemoryProperties2),
    GE_FN("vkEnumerateDeviceExtensionProperties", EnumerateDeviceExtensionProperties),
    GE_FN("vkCreateDevice", CreateDevice),
};

// Fonctions d'appareil interceptées (exposées seulement si la couche suivante les fournit).
const Entry kDeviceFns[] = {
    GE_FN("vkGetDeviceProcAddr", GetDeviceProcAddr),
    GE_FN("vkDestroyDevice", DestroyDevice),
    GE_FN("vkAllocateMemory", AllocateMemory),
    GE_FN("vkFreeMemory", FreeMemory),
    GE_FN("vkGetPipelineCacheData", GetPipelineCacheData),
    GE_FN("vkCreatePipelineCache", CreatePipelineCache),
    GE_FN("vkQueueSubmit", QueueSubmit),
    GE_FN("vkQueueSubmit2", QueueSubmit2),
    GE_FN("vkQueueSubmit2KHR", QueueSubmit2KHR),
    GE_FN("vkQueueWaitIdle", QueueWaitIdle),
    GE_FN("vkDeviceWaitIdle", DeviceWaitIdle),
    GE_FN("vkWaitForFences", WaitForFences),
    GE_FN("vkGetFenceStatus", GetFenceStatus),
};
#undef GE_FN

PFN_vkVoidFunction find_device_fn(const char* name) {
  for (auto& e : kDeviceFns)
    if (!strcmp(e.name, name)) return e.fn;
  return nullptr;
}

// Sans GPU émulé (GPUEMU_GPUS vide ou invalide) ou pour un appareil non émulé, la couche est
// transparente : seules la création/destruction d'instance et d'appareil passent par elle
// (indispensable pour connaître les fonctions suivantes et libérer ses données), tout le
// reste est résolu directement plus bas.
bool always_intercepted(const char* name) {
  return !strcmp(name, "vkGetInstanceProcAddr") || !strcmp(name, "vkCreateInstance") ||
         !strcmp(name, "vkDestroyInstance") || !strcmp(name, "vkCreateDevice") ||
         !strcmp(name, "vkGetDeviceProcAddr") || !strcmp(name, "vkDestroyDevice");
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char* pName) {
  if (!pName) return nullptr;
  if (!strcmp(pName, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)GetDeviceProcAddr;
  DeviceData* dd = device_of(device);
  if (!dd) return nullptr;
  PFN_vkVoidFunction next = dd->gdpa(device, pName);
  // Fonction absente plus bas (extension non activée) : NULL, comme le pilote.
  if (!next) return nullptr;
  if (dd->emu_index < 0 && !always_intercepted(pName)) return next;
  PFN_vkVoidFunction mine = find_device_fn(pName);
  return mine ? mine : next;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance, const char* pName) {
  if (!pName) return nullptr;
  InstanceData* in = instance ? instance_of(instance) : nullptr;
  bool passthrough = in && !in->emulate && !always_intercepted(pName);
  if (!passthrough) {
    for (auto& e : kInstanceFns)
      if (!strcmp(e.name, pName)) return e.fn;
    if (PFN_vkVoidFunction f = find_device_fn(pName)) return f;
  }
  return in ? in->gipa(instance, pName) : nullptr;
}

}  // namespace
}  // namespace gpuemu::vk

// --- Points d'entrée exportés ---------------------------------------------------------

GPUEMU_EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* p) {
  if (!p || p->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
  if (p->loaderLayerInterfaceVersion >= 2) {
    p->pfnGetInstanceProcAddr = gpuemu::vk::GetInstanceProcAddr;
    p->pfnGetDeviceProcAddr = gpuemu::vk::GetDeviceProcAddr;
    // Aucun handle n'est enveloppé : les fonctions d'appareil physique inconnues de la
    // couche n'ont pas à passer par elle.
    p->pfnGetPhysicalDeviceProcAddr = nullptr;
    p->loaderLayerInterfaceVersion = 2;
  }
  return VK_SUCCESS;
}

// Anciens chargeurs (interface < 2) : symboles standard.
GPUEMU_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char* pName) {
  return gpuemu::vk::GetInstanceProcAddr(instance, pName);
}

GPUEMU_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* pName) {
  return gpuemu::vk::GetDeviceProcAddr(device, pName);
}
