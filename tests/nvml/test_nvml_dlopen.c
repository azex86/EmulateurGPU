/*
 * gpuemu — test de libnvidia-ml.so.1 émulée, chargée comme le ferait une
 * application tierce : dlopen("libnvidia-ml.so.1") + dlsym (aucun lien direct).
 *
 * Vérifie que c'est bien la bibliothèque gpuemu qui est chargée (et non celle du
 * pilote installé dans /usr/lib), puis contrôle l'ABI (versions de structures,
 * protocoles de taille de tampon, codes d'erreur) et la cohérence des valeurs.
 *
 * Variables d'environnement :
 *   EXPECT_COUNT=<n>         nombre de GPU NVIDIA attendus
 *   EXPECT_NO_DRIVER=1       on attend NVML_ERROR_DRIVER_NOT_LOADED à l'init
 *   EXPECT_PID=<pid>         un processus qui doit apparaître dans la liste...
 *   EXPECT_PID_GPU=<index>   ...sur ce GPU (index NVML)...
 *   EXPECT_PID_MIB=<Mio>     ...avec cette quantité de mémoire
 *   EXPECT_BUSY_GPU=<index>  un GPU qui doit afficher une activité > 0 %
 *
 * Code de sortie : nombre d'échecs.
 */
#define _GNU_SOURCE
#define NVML_NO_UNVERSIONED_FUNC_DEFS
#include <dlfcn.h>
#include <link.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "nvml_types.h"

static int g_fail = 0, g_ok = 0;
static void* g_lib = NULL;

#define CHECK(cond, ...)                 \
  do {                                   \
    if (cond) {                          \
      g_ok++;                            \
    } else {                             \
      g_fail++;                          \
      printf("ÉCHEC %s:%d : ", __FILE__, __LINE__); \
      printf(__VA_ARGS__);               \
      printf("\n");                      \
    }                                    \
  } while (0)

/* Résolution dynamique : F(nom) -> pointeur de fonction typé « générique » */
static void* sym(const char* name) {
  void* p = dlsym(g_lib, name);
  if (!p) {
    g_fail++;
    printf("ÉCHEC : symbole absent %s\n", name);
  }
  return p;
}
#define FN(ret, name, ...) ret (*name)(__VA_ARGS__) = (ret(*)(__VA_ARGS__))sym(#name)

static long env_long(const char* n, long def) {
  const char* v = getenv(n);
  return v && *v ? atol(v) : def;
}

int main(void) {
  g_lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!g_lib) {
    printf("ÉCHEC : dlopen(libnvidia-ml.so.1) : %s\n", dlerror());
    return 1;
  }
  struct link_map* lm = NULL;
  dlinfo(g_lib, RTLD_DI_LINKMAP, &lm);
  printf("bibliothèque chargée : %s\n", lm ? lm->l_name : "?");
  CHECK(lm && strstr(lm->l_name, "gpuemu") != NULL && strncmp(lm->l_name, "/usr/lib", 8) != 0,
        "la bibliothèque chargée n'est pas celle de gpuemu (%s)", lm ? lm->l_name : "?");

  FN(nvmlReturn_t, nvmlInit_v2, void);
  FN(nvmlReturn_t, nvmlInit, void);
  FN(nvmlReturn_t, nvmlShutdown, void);
  FN(const char*, nvmlErrorString, nvmlReturn_t);
  FN(nvmlReturn_t, nvmlDeviceGetCount_v2, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetCount, unsigned*);
  FN(nvmlReturn_t, nvmlSystemGetNVMLVersion, char*, unsigned);
  FN(nvmlReturn_t, nvmlSystemGetDriverVersion, char*, unsigned);
  FN(nvmlReturn_t, nvmlSystemGetCudaDriverVersion_v2, int*);

  /* --- Avant nvmlInit -------------------------------------------------- */
  unsigned count = 0;
  char buf[256];
  CHECK(nvmlDeviceGetCount_v2(&count) == NVML_ERROR_UNINITIALIZED, "count avant init");
  CHECK(nvmlShutdown() == NVML_ERROR_UNINITIALIZED, "shutdown avant init");
  CHECK(strcmp(nvmlErrorString(NVML_ERROR_DRIVER_NOT_LOADED), "Driver Not Loaded") == 0, "nvmlErrorString(9)");
  CHECK(strcmp(nvmlErrorString((nvmlReturn_t)12345), "Unknown Error") == 0, "nvmlErrorString(inconnu)");
  CHECK(nvmlSystemGetNVMLVersion(buf, sizeof buf) == NVML_SUCCESS && strncmp(buf, "13.", 3) == 0,
        "version NVML sans init : %s", buf);
  CHECK(nvmlSystemGetNVMLVersion(buf, 4) == NVML_ERROR_INSUFFICIENT_SIZE, "version NVML tampon trop petit");

  nvmlReturn_t r = nvmlInit_v2();
  if (env_long("EXPECT_NO_DRIVER", 0)) {
    CHECK(r == NVML_ERROR_DRIVER_NOT_LOADED, "init sans GPU : attendu 9, obtenu %d", r);
    CHECK(nvmlDeviceGetCount_v2(&count) == NVML_ERROR_UNINITIALIZED, "count après échec d'init");
    printf("%d vérifications OK, %d échecs\n", g_ok, g_fail);
    return g_fail;
  }
  CHECK(r == NVML_SUCCESS, "nvmlInit_v2 -> %d (%s)", r, nvmlErrorString(r));
  if (r != NVML_SUCCESS) return g_fail;
  CHECK(nvmlInit() == NVML_SUCCESS, "nvmlInit (v1) imbriqué");
  CHECK(nvmlShutdown() == NVML_SUCCESS, "shutdown imbriqué");

  CHECK(nvmlSystemGetDriverVersion(buf, sizeof buf) == NVML_SUCCESS, "driver version");
  printf("pilote %s\n", buf);
  int cuda = 0;
  CHECK(nvmlSystemGetCudaDriverVersion_v2(&cuda) == NVML_SUCCESS && cuda >= 12000, "version CUDA %d", cuda);

  CHECK(nvmlDeviceGetCount_v2(&count) == NVML_SUCCESS, "count");
  unsigned count1 = 0;
  CHECK(nvmlDeviceGetCount(&count1) == NVML_SUCCESS && count1 == count, "count v1");
  long expect = env_long("EXPECT_COUNT", -1);
  if (expect >= 0) CHECK((long)count == expect, "count = %u, attendu %ld", count, expect);
  printf("%u GPU NVIDIA\n", count);

  FN(nvmlReturn_t, nvmlDeviceGetHandleByIndex_v2, unsigned, nvmlDevice_t*);
  FN(nvmlReturn_t, nvmlDeviceGetHandleByUUID, const char*, nvmlDevice_t*);
  FN(nvmlReturn_t, nvmlDeviceGetHandleByPciBusId_v2, const char*, nvmlDevice_t*);
  FN(nvmlReturn_t, nvmlDeviceGetHandleBySerial, const char*, nvmlDevice_t*);
  FN(nvmlReturn_t, nvmlDeviceGetName, nvmlDevice_t, char*, unsigned);
  FN(nvmlReturn_t, nvmlDeviceGetUUID, nvmlDevice_t, char*, unsigned);
  FN(nvmlReturn_t, nvmlDeviceGetSerial, nvmlDevice_t, char*, unsigned);
  FN(nvmlReturn_t, nvmlDeviceGetIndex, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetMinorNumber, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetBrand, nvmlDevice_t, nvmlBrandType_t*);
  FN(nvmlReturn_t, nvmlDeviceGetArchitecture, nvmlDevice_t, nvmlDeviceArchitecture_t*);
  FN(nvmlReturn_t, nvmlDeviceGetPciInfo_v3, nvmlDevice_t, nvmlPciInfo_t*);
  FN(nvmlReturn_t, nvmlDeviceGetPciInfo, nvmlDevice_t, nvmlPciInfoLegacy_t*);
  FN(nvmlReturn_t, nvmlDeviceGetPciInfoExt, nvmlDevice_t, nvmlPciInfoExt_t*);
  FN(nvmlReturn_t, nvmlDeviceGetCudaComputeCapability, nvmlDevice_t, int*, int*);
  FN(nvmlReturn_t, nvmlDeviceGetMemoryInfo, nvmlDevice_t, nvmlMemory_t*);
  FN(nvmlReturn_t, nvmlDeviceGetMemoryInfo_v2, nvmlDevice_t, nvmlMemory_v2_t*);
  FN(nvmlReturn_t, nvmlDeviceGetBAR1MemoryInfo, nvmlDevice_t, nvmlBAR1Memory_t*);
  FN(nvmlReturn_t, nvmlDeviceGetTemperature, nvmlDevice_t, nvmlTemperatureSensors_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetTemperatureV, nvmlDevice_t, nvmlTemperature_t*);
  FN(nvmlReturn_t, nvmlDeviceGetTemperatureThreshold, nvmlDevice_t, nvmlTemperatureThresholds_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetPowerUsage, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetPowerManagementLimitConstraints, nvmlDevice_t, unsigned*, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetPowerManagementLimit, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetEnforcedPowerLimit, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetClockInfo, nvmlDevice_t, nvmlClockType_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetMaxClockInfo, nvmlDevice_t, nvmlClockType_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetPerformanceState, nvmlDevice_t, nvmlPstates_t*);
  FN(nvmlReturn_t, nvmlDeviceGetUtilizationRates, nvmlDevice_t, nvmlUtilization_t*);
  FN(nvmlReturn_t, nvmlDeviceGetFanSpeed, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetNumFans, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetEccMode, nvmlDevice_t, nvmlEnableState_t*, nvmlEnableState_t*);
  FN(nvmlReturn_t, nvmlDeviceGetMigMode, nvmlDevice_t, unsigned*, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetComputeRunningProcesses_v3, nvmlDevice_t, unsigned*, nvmlProcessInfo_t*);
  FN(nvmlReturn_t, nvmlDeviceGetComputeRunningProcesses, nvmlDevice_t, unsigned*, nvmlProcessInfo_v1_t*);
  FN(nvmlReturn_t, nvmlDeviceGetGraphicsRunningProcesses_v3, nvmlDevice_t, unsigned*, nvmlProcessInfo_t*);
  FN(nvmlReturn_t, nvmlDeviceGetRunningProcessDetailList, nvmlDevice_t, nvmlProcessDetailList_t*);
  FN(nvmlReturn_t, nvmlSystemGetProcessName, unsigned, char*, unsigned);
  FN(nvmlReturn_t, nvmlDeviceGetFieldValues, nvmlDevice_t, int, nvmlFieldValue_t*);
  FN(nvmlReturn_t, nvmlDeviceGetSupportedMemoryClocks, nvmlDevice_t, unsigned*, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetSupportedGraphicsClocks, nvmlDevice_t, unsigned, unsigned*, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetCurrPcieLinkGeneration, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetMaxPcieLinkGeneration, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetCurrPcieLinkWidth, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetTopologyCommonAncestor, nvmlDevice_t, nvmlDevice_t, nvmlGpuTopologyLevel_t*);
  FN(nvmlReturn_t, nvmlDeviceGetCurrentClocksThrottleReasons, nvmlDevice_t, unsigned long long*);
  FN(nvmlReturn_t, nvmlDeviceGetTotalEnergyConsumption, nvmlDevice_t, unsigned long long*);
  FN(nvmlReturn_t, nvmlDeviceGetSamples, nvmlDevice_t, nvmlSamplingType_t, unsigned long long, nvmlValueType_t*,
     unsigned*, nvmlSample_t*);
  FN(nvmlReturn_t, nvmlDeviceGetNumGpuCores, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetMemoryBusWidth, nvmlDevice_t, unsigned*);
  FN(nvmlReturn_t, nvmlDeviceGetVbiosVersion, nvmlDevice_t, char*, unsigned);
  FN(nvmlReturn_t, nvmlDeviceGetGpuInstances, void);  /* fonction sans objet : NOT_SUPPORTED */
  FN(nvmlReturn_t, nvmlDeviceSetPersistenceMode, nvmlDevice_t, nvmlEnableState_t);

  /* Poignée invalide */
  nvmlDevice_t bogus = (nvmlDevice_t)(void*)&count;
  CHECK(nvmlDeviceGetName(bogus, buf, sizeof buf) == NVML_ERROR_INVALID_ARGUMENT, "poignée invalide");
  nvmlDevice_t h0;
  CHECK(nvmlDeviceGetHandleByIndex_v2(count, &h0) == NVML_ERROR_INVALID_ARGUMENT, "index hors limites");
  CHECK(nvmlDeviceGetHandleByUUID("GPU-00000000-0000-0000-0000-000000000000", &h0) == NVML_ERROR_NOT_FOUND,
        "UUID inconnu");
  CHECK(nvmlDeviceGetGpuInstances() == NVML_ERROR_NOT_SUPPORTED, "fonction MIG sans objet");

  for (unsigned i = 0; i < count; i++) {
    nvmlDevice_t h, h2;
    CHECK(nvmlDeviceGetHandleByIndex_v2(i, &h) == NVML_SUCCESS, "handle %u", i);
    char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE], uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE], serial[64];
    CHECK(nvmlDeviceGetName(h, name, sizeof name) == NVML_SUCCESS, "nom");
    CHECK(nvmlDeviceGetName(h, buf, 4) == NVML_ERROR_INSUFFICIENT_SIZE, "nom : tampon trop petit");
    CHECK(nvmlDeviceGetUUID(h, uuid, sizeof uuid) == NVML_SUCCESS && strncmp(uuid, "GPU-", 4) == 0 &&
              strlen(uuid) == 40,
          "UUID %s", uuid);
    unsigned idx = 99;
    CHECK(nvmlDeviceGetIndex(h, &idx) == NVML_SUCCESS && idx == i, "index %u", idx);
    unsigned minor = 99;
    CHECK(nvmlDeviceGetMinorNumber(h, &minor) == NVML_SUCCESS, "minor");
    CHECK(nvmlDeviceGetHandleByUUID(uuid, &h2) == NVML_SUCCESS && h2 == h, "aller-retour UUID");

    nvmlPciInfo_t pci;
    memset(&pci, 0xAB, sizeof pci);
    CHECK(nvmlDeviceGetPciInfo_v3(h, &pci) == NVML_SUCCESS, "pci v3");
    CHECK((pci.pciDeviceId & 0xffff) == 0x10de, "vendor id 0x%x", pci.pciDeviceId);
    char expect_bus[32];
    snprintf(expect_bus, sizeof expect_bus, "%08X:%02X:%02X.0", pci.domain, pci.bus, pci.device);
    CHECK(strcmp(pci.busId, expect_bus) == 0, "busId %s", pci.busId);
    snprintf(expect_bus, sizeof expect_bus, "%04X:%02X:%02X.0", pci.domain, pci.bus, pci.device);
    CHECK(strcmp(pci.busIdLegacy, expect_bus) == 0, "busIdLegacy %s", pci.busIdLegacy);
    CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci.busId, &h2) == NVML_SUCCESS && h2 == h, "aller-retour PCI");
    CHECK(nvmlDeviceGetHandleByPciBusId_v2(pci.busIdLegacy, &h2) == NVML_SUCCESS && h2 == h, "aller-retour PCI court");
    nvmlPciInfoLegacy_t old;
    CHECK(nvmlDeviceGetPciInfo(h, &old) == NVML_SUCCESS && strcmp(old.busId, pci.busIdLegacy) == 0 &&
              old.pciDeviceId == pci.pciDeviceId,
          "pci v1 (disposition historique)");
    nvmlPciInfoExt_t ext;
    memset(&ext, 0, sizeof ext);
    ext.version = 12;
    CHECK(nvmlDeviceGetPciInfoExt(h, &ext) == NVML_ERROR_ARGUMENT_VERSION_MISMATCH, "pciExt mauvaise version");
    ext.version = nvmlPciInfoExt_v1;
    CHECK(nvmlDeviceGetPciInfoExt(h, &ext) == NVML_SUCCESS && ext.baseClass == 3 && ext.bus == pci.bus, "pciExt");

    if (nvmlDeviceGetSerial(h, serial, sizeof serial) == NVML_SUCCESS)
      CHECK(nvmlDeviceGetHandleBySerial(serial, &h2) == NVML_SUCCESS && h2 == h, "aller-retour numéro de série");
    else
      strcpy(serial, "N/A");

    nvmlBrandType_t brand;
    nvmlDeviceArchitecture_t arch;
    int major = 0, minor_cc = 0;
    CHECK(nvmlDeviceGetBrand(h, &brand) == NVML_SUCCESS, "marque");
    CHECK(nvmlDeviceGetArchitecture(h, &arch) == NVML_SUCCESS && arch >= NVML_DEVICE_ARCH_PASCAL &&
              arch <= NVML_DEVICE_ARCH_BLACKWELL,
          "architecture %u", arch);
    CHECK(nvmlDeviceGetCudaComputeCapability(h, &major, &minor_cc) == NVML_SUCCESS && major >= 6, "CC %d.%d", major,
          minor_cc);
    unsigned cores = 0, bw = 0;
    CHECK(nvmlDeviceGetNumGpuCores(h, &cores) == NVML_SUCCESS && cores > 1000, "cœurs %u", cores);
    CHECK(nvmlDeviceGetMemoryBusWidth(h, &bw) == NVML_SUCCESS && bw >= 128, "bus mémoire %u", bw);
    CHECK(nvmlDeviceGetVbiosVersion(h, buf, sizeof buf) == NVML_SUCCESS && strlen(buf) > 4, "VBIOS");

    /* Mémoire : v2 (reserved exclu de used) et v1 (reserved inclus) */
    nvmlMemory_v2_t m2;
    memset(&m2, 0, sizeof m2);
    m2.version = 1;
    CHECK(nvmlDeviceGetMemoryInfo_v2(h, &m2) == NVML_ERROR_ARGUMENT_VERSION_MISMATCH, "mémoire v2 mauvaise version");
    m2.version = nvmlMemory_v2;
    CHECK(nvmlDeviceGetMemoryInfo_v2(h, &m2) == NVML_SUCCESS, "mémoire v2");
    CHECK(m2.total == m2.reserved + m2.used + m2.free, "total = réservé + utilisé + libre");
    nvmlMemory_t m1;
    CHECK(nvmlDeviceGetMemoryInfo(h, &m1) == NVML_SUCCESS && m1.total == m2.total, "mémoire v1");
    CHECK(m1.used == m2.used + m2.reserved && m1.total == m1.used + m1.free, "cohérence v1/v2");
    nvmlBAR1Memory_t bar1;
    CHECK(nvmlDeviceGetBAR1MemoryInfo(h, &bar1) == NVML_SUCCESS && bar1.bar1Total == bar1.bar1Used + bar1.bar1Free,
          "BAR1");

    /* Thermique / puissance / horloges */
    unsigned t = 0, tv_shut = 0, tv_slow = 0, p = 0, pmin = 0, pmax = 0, plim = 0, penf = 0;
    CHECK(nvmlDeviceGetTemperature(h, NVML_TEMPERATURE_GPU, &t) == NVML_SUCCESS && t > 15 && t < 95, "temp %u", t);
    CHECK(nvmlDeviceGetTemperature(h, (nvmlTemperatureSensors_t)7, &t) == NVML_ERROR_INVALID_ARGUMENT, "capteur invalide");
    nvmlTemperature_t tv;
    tv.version = nvmlTemperature_v1;
    tv.sensorType = NVML_TEMPERATURE_GPU;
    CHECK(nvmlDeviceGetTemperatureV(h, &tv) == NVML_SUCCESS && tv.temperature > 15, "TemperatureV");
    CHECK(nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_SHUTDOWN, &tv_shut) == NVML_SUCCESS &&
              nvmlDeviceGetTemperatureThreshold(h, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN, &tv_slow) == NVML_SUCCESS &&
              tv_shut > tv_slow,
          "seuils %u/%u", tv_shut, tv_slow);
    CHECK(nvmlDeviceGetPowerUsage(h, &p) == NVML_SUCCESS, "puissance");
    CHECK(nvmlDeviceGetPowerManagementLimitConstraints(h, &pmin, &pmax) == NVML_SUCCESS && pmin < pmax, "contraintes");
    CHECK(nvmlDeviceGetPowerManagementLimit(h, &plim) == NVML_SUCCESS && plim >= pmin && plim <= pmax, "limite");
    CHECK(nvmlDeviceGetEnforcedPowerLimit(h, &penf) == NVML_SUCCESS && penf == plim, "limite appliquée");
    CHECK(p > 1000 && p <= plim, "puissance %u mW <= limite %u mW", p, plim);
    unsigned gr = 0, mgr = 0, mem = 0, mmem = 0;
    CHECK(nvmlDeviceGetClockInfo(h, NVML_CLOCK_SM, &gr) == NVML_SUCCESS &&
              nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_SM, &mgr) == NVML_SUCCESS && gr > 0 && gr <= mgr,
          "horloge SM %u <= %u", gr, mgr);
    CHECK(nvmlDeviceGetClockInfo(h, NVML_CLOCK_MEM, &mem) == NVML_SUCCESS &&
              nvmlDeviceGetMaxClockInfo(h, NVML_CLOCK_MEM, &mmem) == NVML_SUCCESS && mem > 0 && mem <= mmem,
          "horloge mémoire %u <= %u", mem, mmem);
    unsigned nmc = 0;
    CHECK(nvmlDeviceGetSupportedMemoryClocks(h, &nmc, NULL) == NVML_ERROR_INSUFFICIENT_SIZE && nmc >= 1,
          "horloges mémoire : protocole de taille");
    unsigned mcs[16];
    nmc = 16;
    CHECK(nvmlDeviceGetSupportedMemoryClocks(h, &nmc, mcs) == NVML_SUCCESS && mcs[0] == mmem, "horloges mémoire");
    unsigned ngc = 0;
    CHECK(nvmlDeviceGetSupportedGraphicsClocks(h, mcs[0], &ngc, NULL) == NVML_ERROR_INSUFFICIENT_SIZE && ngc > 10,
          "horloges graphiques : protocole de taille");
    nvmlPstates_t ps;
    CHECK(nvmlDeviceGetPerformanceState(h, &ps) == NVML_SUCCESS && ps <= NVML_PSTATE_15, "P-state");
    nvmlUtilization_t u;
    CHECK(nvmlDeviceGetUtilizationRates(h, &u) == NVML_SUCCESS && u.gpu <= 100 && u.memory <= 100, "utilisation");
    unsigned long long reasons = 0, e1 = 0, e2 = 0;
    CHECK(nvmlDeviceGetCurrentClocksThrottleReasons(h, &reasons) == NVML_SUCCESS, "throttle reasons");
    if (u.gpu == 0) CHECK(reasons & nvmlClocksEventReasonGpuIdle, "inactif => GpuIdle");
    CHECK(nvmlDeviceGetTotalEnergyConsumption(h, &e1) == NVML_SUCCESS, "énergie");
    usleep(20000);
    CHECK(nvmlDeviceGetTotalEnergyConsumption(h, &e2) == NVML_SUCCESS && e2 >= e1, "énergie monotone");

    unsigned fans = 0, fan = 0;
    if (nvmlDeviceGetNumFans(h, &fans) == NVML_SUCCESS)
      CHECK(nvmlDeviceGetFanSpeed(h, &fan) == NVML_SUCCESS && fan >= 30 && fan <= 100, "ventilateur %u%%", fan);
    else
      CHECK(nvmlDeviceGetFanSpeed(h, &fan) == NVML_ERROR_NOT_SUPPORTED, "pas de ventilateur => NOT_SUPPORTED");

    nvmlEnableState_t ecur, epend;
    r = nvmlDeviceGetEccMode(h, &ecur, &epend);
    CHECK(r == NVML_SUCCESS || r == NVML_ERROR_NOT_SUPPORTED, "ECC");
    unsigned mig_c, mig_p;
    r = nvmlDeviceGetMigMode(h, &mig_c, &mig_p);
    CHECK(r == NVML_ERROR_NOT_SUPPORTED || (r == NVML_SUCCESS && mig_c == NVML_DEVICE_MIG_DISABLE), "MIG désactivé");

    unsigned gen = 0, mgen = 0, width = 0;
    CHECK(nvmlDeviceGetCurrPcieLinkGeneration(h, &gen) == NVML_SUCCESS &&
              nvmlDeviceGetMaxPcieLinkGeneration(h, &mgen) == NVML_SUCCESS && gen >= 1 && gen <= mgen,
          "PCIe gen %u/%u", gen, mgen);
    CHECK(nvmlDeviceGetCurrPcieLinkWidth(h, &width) == NVML_SUCCESS && width >= 8, "PCIe largeur");

    nvmlGpuTopologyLevel_t lvl;
    CHECK(nvmlDeviceGetTopologyCommonAncestor(h, h, &lvl) == NVML_SUCCESS && lvl == NVML_TOPOLOGY_INTERNAL, "topologie");

    /* Valeurs de champs */
    nvmlFieldValue_t fv[3];
    memset(fv, 0, sizeof fv);
    fv[0].fieldId = NVML_FI_DEV_POWER_INSTANT;
    fv[1].fieldId = NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION;
    fv[2].fieldId = 9999;
    CHECK(nvmlDeviceGetFieldValues(h, 3, fv) == NVML_SUCCESS && fv[0].nvmlReturn == NVML_SUCCESS &&
              fv[0].valueType == NVML_VALUE_TYPE_UNSIGNED_INT && fv[1].value.ullVal >= e1 &&
              fv[2].nvmlReturn == NVML_ERROR_NOT_SUPPORTED,
          "field values");
    nvmlValueType_t vt;
    unsigned ns = 0;
    nvmlSample_t smp[4];
    CHECK(nvmlDeviceGetSamples(h, NVML_GPU_UTILIZATION_SAMPLES, 0, &vt, &ns, NULL) == NVML_SUCCESS && ns >= 1,
          "échantillons (taille)");
    ns = 4;
    CHECK(nvmlDeviceGetSamples(h, NVML_GPU_UTILIZATION_SAMPLES, 0, &vt, &ns, smp) == NVML_SUCCESS && ns >= 1 &&
              smp[0].sampleValue.uiVal <= 100,
          "échantillons");

    /* Processus : protocole de taille (_v3, v1, liste détaillée) */
    unsigned np = 0;
    r = nvmlDeviceGetComputeRunningProcesses_v3(h, &np, NULL);
    CHECK(r == NVML_SUCCESS || r == NVML_ERROR_INSUFFICIENT_SIZE, "processus : taille");
    nvmlProcessInfo_t procs[64];
    nvmlProcessInfo_v1_t procs1[64];
    np = 64;
    CHECK(nvmlDeviceGetComputeRunningProcesses_v3(h, &np, procs) == NVML_SUCCESS, "processus _v3");
    unsigned np1 = 64;
    CHECK(nvmlDeviceGetComputeRunningProcesses(h, &np1, procs1) == NVML_SUCCESS && np1 == np, "processus v1");
    unsigned long long sum = 0;
    for (unsigned k = 0; k < np; k++) {
      sum += procs[k].usedGpuMemory;
      CHECK(procs[k].gpuInstanceId == 0xFFFFFFFFu && procs[k].computeInstanceId == 0xFFFFFFFFu, "GI/CI hors MIG");
      CHECK(procs1[k].pid == procs[k].pid && procs1[k].usedGpuMemory == procs[k].usedGpuMemory, "v1 == v3");
      char pname[128];
      CHECK(nvmlSystemGetProcessName(procs[k].pid, pname, sizeof pname) == NVML_SUCCESS, "nom du processus");
      printf("  processus %u (%s) : %llu Mio\n", procs[k].pid, pname, procs[k].usedGpuMemory >> 20);
    }
    CHECK(m2.used >= sum, "mémoire utilisée >= somme des processus");
    unsigned ng = 5;
    CHECK(nvmlDeviceGetGraphicsRunningProcesses_v3(h, &ng, procs) == NVML_SUCCESS && ng == 0, "pas de processus graphique");
    nvmlProcessDetail_v1_t det[64];
    nvmlProcessDetailList_t dl;
    memset(&dl, 0, sizeof dl);
    dl.version = nvmlProcessDetailList_v1;
    dl.mode = NVML_PROCESS_MODE_COMPUTE;
    dl.numProcArrayEntries = 64;
    dl.procArray = det;
    CHECK(nvmlDeviceGetRunningProcessDetailList(h, &dl) == NVML_SUCCESS && dl.numProcArrayEntries == np,
          "liste détaillée des processus");

    long epid = env_long("EXPECT_PID", 0);
    if (epid && (long)i == env_long("EXPECT_PID_GPU", -1)) {
      int found = 0;
      for (unsigned k = 0; k < np; k++)
        if ((long)procs[k].pid == epid) {
          found = 1;
          CHECK((long long)(procs[k].usedGpuMemory >> 20) == env_long("EXPECT_PID_MIB", -1),
                "mémoire du processus %ld : %llu Mio", epid, procs[k].usedGpuMemory >> 20);
        }
      CHECK(found, "processus %ld absent du GPU %u", epid, i);
      CHECK(m2.used >= ((unsigned long long)env_long("EXPECT_PID_MIB", 0) << 20), "mémoire utilisée du GPU");
    }
    if ((long)i == env_long("EXPECT_BUSY_GPU", -1)) {
      CHECK(u.gpu > 0, "GPU %u actif : utilisation %u%%", i, u.gpu);
      CHECK(!(reasons & nvmlClocksEventReasonGpuIdle), "GPU actif : pas de GpuIdle");
    }

    printf("GPU %u : %s | %s | série %s | %s | CC %d.%d | %u°C %u mW/%u mW | SM %u/%u MHz | mém %llu/%llu Mio "
           "(réservé %llu) | util %u%% | %u proc.\n",
           i, name, uuid, serial, pci.busId, major, minor_cc, t, p, plim, gr, mgr, m2.used >> 20, m2.total >> 20,
           m2.reserved >> 20, u.gpu, np);
  }

  /* Les modifications sont refusées sans root, comme avec le vrai pilote */
  if (count && geteuid() != 0) {
    nvmlDevice_t h;
    nvmlDeviceGetHandleByIndex_v2(0, &h);
    CHECK(nvmlDeviceSetPersistenceMode(h, NVML_FEATURE_ENABLED) == NVML_ERROR_NO_PERMISSION, "setter sans root");
  }

  CHECK(nvmlShutdown() == NVML_SUCCESS, "shutdown");
  CHECK(nvmlDeviceGetCount_v2(&count) == NVML_ERROR_UNINITIALIZED, "count après shutdown");
  printf("%d vérifications OK, %d échecs\n", g_ok, g_fail);
  return g_fail;
}
