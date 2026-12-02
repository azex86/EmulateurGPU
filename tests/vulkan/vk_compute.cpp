// gpuemu — test de calcul Vulkan au travers de la couche VK_LAYER_GPUEMU_emulation
//
// Pour CHAQUE appareil visible :
//   - affiche l'identité vue par l'application (nom, PCI, pilote, UUID, tas mémoire...)
//   - addition de vecteurs (1 Mi flottants) : résultat exact attendu
//   - réduction sous-groupes + mémoire partagée + atomiques : somme entière exacte, et
//     gl_SubgroupSize vu par le shader == subgroupSize annoncé (donc réel)
//   - cache de pipelines : l'en-tête porte l'identité annoncée et se recharge
//   - VK_EXT_memory_budget : l'usage suit les allocations
//   - création d'appareil avec VK_EXT_pci_bus_info activée (extension fournie par la couche)
// Code de sortie 0 si tout est correct.
//
//   vk_compute            tous les tests
//   vk_compute --info     identité seulement
//   vk_compute --hold S   alloue 256 Mio par appareil et attend S secondes (supervision)
#include <unistd.h>
#include <vulkan/vulkan.h>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "shaders_spv.h"

#define VK_CHECK(x)                                                                   \
  do {                                                                                \
    VkResult r_ = (x);                                                                \
    if (r_ != VK_SUCCESS) {                                                           \
      fprintf(stderr, "ÉCHEC %s:%d : %s -> VkResult %d\n", __FILE__, __LINE__, #x, r_); \
      exit(1);                                                                        \
    }                                                                                 \
  } while (0)

static int g_fail = 0;
#define EXPECT(c, ...)                        \
  do {                                        \
    if (!(c)) {                               \
      fprintf(stderr, "ÉCHEC : " __VA_ARGS__); \
      fprintf(stderr, "\n");                  \
      g_fail++;                               \
    }                                         \
  } while (0)

static bool has_ext(VkPhysicalDevice pd, const char* name) {
  uint32_t n = 0;
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> e(n);
  vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, e.data());
  for (auto& x : e)
    if (!strcmp(x.extensionName, name)) return true;
  return false;
}

static std::string uuid_str(const uint8_t* u) {
  char b[40];
  snprintf(b, sizeof b, "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1], u[2], u[3],
           u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
  return b;
}

static const char* type_str(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
  }
}

struct Buf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* ptr = nullptr;
  VkDeviceSize size = 0;
};

struct Gpu {
  uint32_t index = 0;
  VkPhysicalDevice pd = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties mem{};
  VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  bool budget_ext = false;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  uint32_t qfam = 0;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkPipelineCache cache = VK_NULL_HANDLE;

  Buf make_buffer(VkDeviceSize size) {
    Buf b;
    b.size = size;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &b.buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, b.buf, &req);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mem.memoryTypeCount && type == UINT32_MAX; i++)
      if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want) type = i;
    if (type == UINT32_MAX) {
      fprintf(stderr, "ÉCHEC : aucun type de mémoire HOST_VISIBLE|HOST_COHERENT\n");
      exit(1);
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    VK_CHECK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.ptr));
    return b;
  }

  void free_buffer(Buf& b) {
    vkUnmapMemory(dev, b.mem);
    vkDestroyBuffer(dev, b.buf, nullptr);
    vkFreeMemory(dev, b.mem, nullptr);
    b = Buf();
  }

  // Exécute un shader de calcul (liaisons 0..n-1 = bufs, push constant = n) et attend la fin.
  void run(const uint32_t* code, size_t code_size, std::vector<Buf*> bufs, uint32_t n, uint32_t groups) {
    std::vector<VkDescriptorSetLayoutBinding> binds(bufs.size());
    for (uint32_t i = 0; i < bufs.size(); i++)
      binds[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = (uint32_t)binds.size();
    dli.pBindings = binds.data();
    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = code_size;
    smi.pCode = code;
    VkShaderModule sm;
    VK_CHECK(vkCreateShaderModule(dev, &smi, nullptr, &sm));
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
    cpi.layout = pl;
    VkPipeline pipe;
    VK_CHECK(vkCreateComputePipelines(dev, cache, 1, &cpi, nullptr, &pipe));

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t)bufs.size()};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    VkDescriptorPool dp;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpi, nullptr, &dp));
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = dp;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    VkDescriptorSet ds;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dai, &ds));
    std::vector<VkDescriptorBufferInfo> dbi(bufs.size());
    std::vector<VkWriteDescriptorSet> w(bufs.size());
    for (uint32_t i = 0; i < bufs.size(); i++) {
      dbi[i] = {bufs[i]->buf, 0, VK_WHOLE_SIZE};
      w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dbi[i], nullptr};
    }
    vkUpdateDescriptorSets(dev, (uint32_t)w.size(), w.data(), 0, nullptr);

    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &n);
    vkCmdDispatch(cb, groups, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    VK_CHECK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK_CHECK(vkCreateFence(dev, &fi, nullptr, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));

    vkDestroyFence(dev, fence, nullptr);
    vkFreeCommandBuffers(dev, pool, 1, &cb);
    vkDestroyDescriptorPool(dev, dp, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
  }

  VkDeviceSize heap0_usage() {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 m2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b};
    vkGetPhysicalDeviceMemoryProperties2(pd, &m2);
    return b.heapUsage[0];
  }
};

static void describe(Gpu& g) {
  VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
  VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &idp};
  VkPhysicalDevicePCIBusInfoPropertiesEXT pci{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT, &drv};
  g.subgroup.pNext = &pci;
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &g.subgroup};
  bool has_pci = has_ext(g.pd, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
  if (!has_pci) g.subgroup.pNext = &drv;
  vkGetPhysicalDeviceProperties2(g.pd, &p2);
  g.subgroup.pNext = nullptr;
  vkGetPhysicalDeviceProperties(g.pd, &g.props);
  vkGetPhysicalDeviceMemoryProperties(g.pd, &g.mem);
  g.budget_ext = has_ext(g.pd, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

  EXPECT(!strcmp(p2.properties.deviceName, g.props.deviceName), "vkGetPhysicalDeviceProperties et ...2 divergent");
  EXPECT(!memcmp(p2.properties.pipelineCacheUUID, g.props.pipelineCacheUUID, VK_UUID_SIZE), "pipelineCacheUUID divergent");
  const VkPhysicalDeviceProperties& p = g.props;
  printf("GPU%u : nom=\"%s\" vendor=0x%04x device=0x%04x type=%s api=%u.%u.%u driverVersion=0x%08x\n", g.index,
         p.deviceName, p.vendorID, p.deviceID, type_str(p.deviceType), VK_API_VERSION_MAJOR(p.apiVersion),
         VK_API_VERSION_MINOR(p.apiVersion), VK_API_VERSION_PATCH(p.apiVersion), p.driverVersion);
  printf("GPU%u : pilote id=%d nom=\"%s\" info=\"%s\" uuid=%s\n", g.index, (int)drv.driverID, drv.driverName,
         drv.driverInfo, uuid_str(idp.deviceUUID).c_str());
  if (has_pci)
    printf("GPU%u : pci=%04x:%02x:%02x.%x\n", g.index, pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
  for (uint32_t h = 0; h < g.mem.memoryHeapCount; h++)
    printf("GPU%u : tas%u=%" PRIu64 " Mio%s\n", g.index, h, (uint64_t)(g.mem.memoryHeaps[h].size >> 20),
           (g.mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL" : "");
  printf("GPU%u : sous-groupes=%u ops=0x%x memoire_partagee=%u workgroup_max=%u\n", g.index, g.subgroup.subgroupSize,
         g.subgroup.supportedOperations, p.limits.maxComputeSharedMemorySize, p.limits.maxComputeWorkGroupInvocations);
}

static void create_device(Gpu& g) {
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, qf.data());
  g.qfam = UINT32_MAX;
  for (uint32_t i = 0; i < nq && g.qfam == UINT32_MAX; i++)
    if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) g.qfam = i;
  EXPECT(g.qfam != UINT32_MAX, "pas de file de calcul");
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qi.queueFamilyIndex = g.qfam;
  qi.queueCount = 1;
  qi.pQueuePriorities = &prio;
  std::vector<const char*> exts;
  // Extension fournie par la couche (lavapipe ne l'a pas) : la création doit réussir.
  if (has_ext(g.pd, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) exts.push_back(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
  if (g.budget_ext) exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  di.queueCreateInfoCount = 1;
  di.pQueueCreateInfos = &qi;
  di.enabledExtensionCount = (uint32_t)exts.size();
  di.ppEnabledExtensionNames = exts.data();
  VK_CHECK(vkCreateDevice(g.pd, &di, nullptr, &g.dev));
  vkGetDeviceQueue(g.dev, g.qfam, 0, &g.queue);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.queueFamilyIndex = g.qfam;
  VK_CHECK(vkCreateCommandPool(g.dev, &pci, nullptr, &g.pool));
  VkPipelineCacheCreateInfo cci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  VK_CHECK(vkCreatePipelineCache(g.dev, &cci, nullptr, &g.cache));
}

static void test_vecadd(Gpu& g) {
  const uint32_t n = 1u << 20;
  Buf a = g.make_buffer(n * 4), b = g.make_buffer(n * 4), c = g.make_buffer(n * 4);
  float *pa = (float*)a.ptr, *pb = (float*)b.ptr, *pc = (float*)c.ptr;
  for (uint32_t i = 0; i < n; i++) {
    pa[i] = (float)i * 0.5f;
    pb[i] = (float)(n - i) * 0.25f;
    pc[i] = -1.0f;
  }
  g.run(spv_vecadd, sizeof spv_vecadd, {&a, &b, &c}, n, (n + 63) / 64);
  uint32_t bad = 0;
  for (uint32_t i = 0; i < n; i++)
    if (pc[i] != (float)i * 0.5f + (float)(n - i) * 0.25f) bad++;
  EXPECT(bad == 0, "GPU%u vecadd : %u résultats faux sur %u", g.index, bad, n);
  printf("GPU%u : vecadd %u éléments : %s\n", g.index, n, bad ? "FAUX" : "exact");
  g.free_buffer(a);
  g.free_buffer(b);
  g.free_buffer(c);
}

static void test_reduce(Gpu& g) {
  const uint32_t n = 1000003;  // non multiple de 256 : groupe partiel
  Buf in = g.make_buffer(n * 4), out = g.make_buffer(16);
  uint32_t* p = (uint32_t*)in.ptr;
  uint64_t expect = 0;
  for (uint32_t i = 0; i < n; i++) {
    p[i] = (i * 2654435761u) % 1000u;
    expect += p[i];
  }
  memset(out.ptr, 0, 16);
  g.run(spv_reduce, sizeof spv_reduce, {&in, &out}, n, (n + 255) / 256);
  uint32_t* o = (uint32_t*)out.ptr;
  EXPECT(o[0] == (uint32_t)expect, "GPU%u réduction : %u au lieu de %u", g.index, o[0], (uint32_t)expect);
  EXPECT(o[1] == g.subgroup.subgroupSize, "GPU%u : gl_SubgroupSize=%u mais subgroupSize annoncé=%u", g.index, o[1],
         g.subgroup.subgroupSize);
  EXPECT(o[2] * o[1] == 256, "GPU%u : gl_NumSubgroups=%u incohérent", g.index, o[2]);
  printf("GPU%u : réduction %u éléments = %u (attendu %u), gl_SubgroupSize=%u gl_NumSubgroups=%u\n", g.index, n, o[0],
         (uint32_t)expect, o[1], o[2]);
  g.free_buffer(in);
  g.free_buffer(out);
}

static void test_pipeline_cache(Gpu& g) {
  size_t sz = 0;
  VK_CHECK(vkGetPipelineCacheData(g.dev, g.cache, &sz, nullptr));
  std::vector<uint8_t> data(sz);
  VK_CHECK(vkGetPipelineCacheData(g.dev, g.cache, &sz, data.data()));
  EXPECT(sz >= 32, "cache de pipelines trop petit");
  uint32_t hdr[4];
  memcpy(hdr, data.data(), 16);
  EXPECT(hdr[2] == g.props.vendorID && hdr[3] == g.props.deviceID, "GPU%u : en-tête de cache 0x%x/0x%x ≠ 0x%x/0x%x",
         g.index, hdr[2], hdr[3], g.props.vendorID, g.props.deviceID);
  EXPECT(!memcmp(data.data() + 16, g.props.pipelineCacheUUID, VK_UUID_SIZE), "GPU%u : UUID de l'en-tête de cache ≠ pipelineCacheUUID", g.index);
  // Rechargement : le contenu doit être accepté par le pilote (même taille relue)
  VkPipelineCacheCreateInfo cci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  cci.initialDataSize = sz;
  cci.pInitialData = data.data();
  VkPipelineCache c2;
  VK_CHECK(vkCreatePipelineCache(g.dev, &cci, nullptr, &c2));
  size_t sz2 = 0;
  VK_CHECK(vkGetPipelineCacheData(g.dev, c2, &sz2, nullptr));
  EXPECT(sz2 == sz, "GPU%u : cache rechargé de %zu octets au lieu de %zu (en-tête refusé ?)", g.index, sz2, sz);
  vkDestroyPipelineCache(g.dev, c2, nullptr);
  // (lavapipe ne met pas les pipelines de calcul en cache : souvent l'en-tête seul)
  printf("GPU%u : cache de pipelines %zu octets, en-tête 0x%04x/0x%04x, rechargé : %zu octets\n", g.index, sz, hdr[2],
         hdr[3], sz2);
}

static void test_budget(Gpu& g) {
  if (!g.budget_ext) return;
  VkDeviceSize before = g.heap0_usage();
  Buf b = g.make_buffer(64u << 20);
  VkDeviceSize during = g.heap0_usage();
  g.free_buffer(b);
  VkDeviceSize after = g.heap0_usage();
  EXPECT(during >= before + (64u << 20) && after <= during - (64u << 20), "GPU%u : budget mémoire incohérent", g.index);
  printf("GPU%u : budget tas0 usage %" PRIu64 " → %" PRIu64 " → %" PRIu64 " Mio\n", g.index, (uint64_t)(before >> 20),
         (uint64_t)(during >> 20), (uint64_t)(after >> 20));
}

int main(int argc, char** argv) {
  bool info_only = argc > 1 && !strcmp(argv[1], "--info");
  int hold = argc > 2 && !strcmp(argv[1], "--hold") ? atoi(argv[2]) : 0;
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "gpuemu-vk-compute";
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance inst;
  VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

  uint32_t n = 0;
  VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, nullptr));
  std::vector<VkPhysicalDevice> pds(n);
  VK_CHECK(vkEnumeratePhysicalDevices(inst, &n, pds.data()));
  printf("%u appareil(s) Vulkan\n", n);

  // Groupes : un groupe par appareil, dans le même ordre
  uint32_t ng = 0;
  VK_CHECK(vkEnumeratePhysicalDeviceGroups(inst, &ng, nullptr));
  std::vector<VkPhysicalDeviceGroupProperties> groups(ng, {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES});
  VK_CHECK(vkEnumeratePhysicalDeviceGroups(inst, &ng, groups.data()));
  EXPECT(ng == n, "%u groupes pour %u appareils", ng, n);
  for (uint32_t i = 0; i < ng && i < n; i++)
    EXPECT(groups[i].physicalDeviceCount == 1 && groups[i].physicalDevices[0] == pds[i], "groupe %u incohérent", i);
  // Énumération partielle : VK_INCOMPLETE attendu
  if (n > 1) {
    uint32_t one = 1;
    VkPhysicalDevice tmp;
    EXPECT(vkEnumeratePhysicalDevices(inst, &one, &tmp) == VK_INCOMPLETE && tmp == pds[0], "énumération partielle incorrecte");
  }

  std::vector<Gpu> gpus(n);
  for (uint32_t i = 0; i < n; i++) {
    gpus[i].index = i;
    gpus[i].pd = pds[i];
    describe(gpus[i]);
  }
  if (hold > 0) {
    std::vector<Buf> held;
    for (auto& g : gpus) {
      create_device(g);
      held.push_back(g.make_buffer(256u << 20));
      test_vecadd(g);
    }
    printf("PRÊT\n");
    fflush(stdout);
    sleep((unsigned)hold);
    for (size_t i = 0; i < gpus.size(); i++) {
      gpus[i].free_buffer(held[i]);
      vkDestroyPipelineCache(gpus[i].dev, gpus[i].cache, nullptr);
      vkDestroyCommandPool(gpus[i].dev, gpus[i].pool, nullptr);
      vkDestroyDevice(gpus[i].dev, nullptr);
    }
  } else if (!info_only) {
    for (auto& g : gpus) create_device(g);  // tous les appareils ouverts simultanément
    for (auto& g : gpus) {
      test_vecadd(g);
      test_reduce(g);
      test_pipeline_cache(g);
      test_budget(g);
    }
    for (auto& g : gpus) {
      vkDestroyPipelineCache(g.dev, g.cache, nullptr);
      vkDestroyCommandPool(g.dev, g.pool, nullptr);
      vkDestroyDevice(g.dev, nullptr);
    }
  }
  vkDestroyInstance(inst, nullptr);
  printf("%s\n", g_fail ? "RÉSULTAT : ÉCHEC" : "RÉSULTAT : OK");
  return g_fail ? 1 : 0;
}
