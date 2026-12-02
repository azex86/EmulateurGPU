// gpuemu — runtime HIP émulé : déclarations internes partagées entre les fichiers
// de libamdhip64.so.7 (non installé).
#pragma once

#include <hip/hip_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "gpuemu/engine.h"
#include "gpuemu/profile.h"
#include "gpuemu/shared_state.h"

#define GE_HIP "hip"

namespace gpuemu::hip {

// ---------------------------------------------------------------------------
// Appareils visibles
// ---------------------------------------------------------------------------
struct Device {
  const EmuDevice* emu = nullptr;      // identité partagée (UUID, PCI, ...)
  const GpuProfile* prof = nullptr;
  int ordinal = 0;                     // index HIP (après HIP_VISIBLE_DEVICES)
  int global_index = 0;                // index global gpuemu (statistiques /dev/shm)
  std::string gfx;                     // « gfx942 »
  std::string arch_name;               // « gfx942:sramecc+:xnack- »
  int gfx_major = 0, gfx_minor = 0, gfx_stepping = 0;
  bool cdna = false;                   // gfx9xx (Instinct / GCN)
  std::string unique_id_hex;           // 16 chiffres hexadécimaux (rocm-smi « Unique ID »)
  int warp_size = 64;                  // taille de wavefront annoncée (profil)
};

// Liste des appareils AMD visibles par HIP (filtrée par ROCR_VISIBLE_DEVICES,
// puis HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES). Calculée une fois.
const std::vector<Device>& devices();
int device_count();
const Device* device(int ordinal);   // nullptr si ordinal invalide
int current_device();                // appareil courant du thread (0 par défaut)
void set_current_device(int ordinal);

// Construit la chaîne gcnArchName réaliste (« gfx942:sramecc+:xnack- », « gfx1100 »)
std::string make_arch_name(const std::string& gfx);
// Décompose « gfx90a » en (9, 0, 10)
void parse_gfx(const std::string& gfx, int* major, int* minor, int* stepping);

// ---------------------------------------------------------------------------
// Erreurs : chaque point d'entrée renvoie via ret() qui mémorise la dernière erreur
// (sémantique ROCm 6+ / CUDA : un succès n'efface pas l'erreur mémorisée).
// ---------------------------------------------------------------------------
hipError_t ret(hipError_t e);
hipError_t check_init();  // hipErrorNoDevice si aucun GPU AMD émulé

// ---------------------------------------------------------------------------
// Mémoire
// ---------------------------------------------------------------------------
enum class AllocKind { Device, Host, Managed, Registered, Ipc };

struct Allocation {
  uintptr_t base = 0;
  size_t size = 0;          // taille demandée
  size_t mapped = 0;        // taille réellement réservée (mmap)
  AllocKind kind = AllocKind::Device;
  int device = 0;           // ordinal HIP
  unsigned flags = 0;
  bool is_mmap = false;
  bool counted = false;     // comptabilisée dans la VRAM émulée
  int fd = -1;              // memfd (partage IPC) ou -1
};

// Recherche l'allocation contenant ptr (copie dans *out). false si inconnue.
bool find_allocation(const void* ptr, Allocation* out);
// Libère toutes les allocations « device » de l'appareil (hipDeviceReset)
void free_device_allocations(int ordinal);
// Mémoire utilisée par ce processus sur l'appareil (octets)
uint64_t process_mem_used(int ordinal);

// ---------------------------------------------------------------------------
// Flux et événements
// ---------------------------------------------------------------------------
constexpr uint32_t kStreamMagic = 0x53545245;  // "STRE"
constexpr uint32_t kEventMagic = 0x45564e54;   // "EVNT"

}  // namespace gpuemu::hip

struct ihipStream_t {
  uint32_t magic = gpuemu::hip::kStreamMagic;
  int device = 0;
  unsigned flags = 0;
  int priority = 0;
  unsigned long long id = 0;
  std::vector<uint32_t> cu_mask;
};

struct ihipEvent_t {
  uint32_t magic = gpuemu::hip::kEventMagic;
  unsigned flags = 0;
  int device = 0;
  std::atomic<bool> recorded{false};
  std::atomic<uint64_t> time_ns{0};
};

namespace gpuemu::hip {

// Résout un flux (0, hipStreamLegacy, hipStreamPerThread ou flux créé) vers son
// appareil. Renvoie hipErrorInvalidHandle (ou hipErrorContextIsDestroyed) si invalide.
hipError_t resolve_stream(hipStream_t s, int* device);
bool valid_event(hipEvent_t e);
void record_event(hipEvent_t e, int device);

// ---------------------------------------------------------------------------
// Code objets, modules, noyaux
// ---------------------------------------------------------------------------
struct CodeObject {
  std::string origin;           // description (pour les journaux)
  std::string ptx;              // PTX extrait (vide si aucun)
  hipError_t status = hipSuccess;  // erreur d'extraction (ex. hipErrorNoBinaryForGpu)
  std::string status_msg;
  std::mutex mu;
  // Instanciation paresseuse par appareil (variables __device__ propres à chaque GPU)
  std::map<int, std::shared_ptr<gpuemu::ptx::Module>> per_dev;
  std::map<int, std::pair<hipError_t, std::string>> per_dev_err;

  // Module chargé pour l'appareil (charge le PTX au premier appel).
  hipError_t module_for(int ordinal, std::shared_ptr<gpuemu::ptx::Module>* out);
};

// Analyse une image binaire (PTX brut, enveloppe HIPF, bundle clang, fatbin NVIDIA,
// ELF AMDGPU...). `size` = 0 si inconnue. Ne charge pas le PTX (paresseux).
std::shared_ptr<CodeObject> parse_image(const void* image, size_t size, const std::string& origin);

}  // namespace gpuemu::hip

struct ihipModuleSymbol_t {  // == hipFunction_t
  std::shared_ptr<gpuemu::hip::CodeObject> co;
  std::string name;
  const void* host_handle = nullptr;  // poignée hôte (noyau enregistré) ou nullptr
  int max_dynamic_shared = -1;        // hipFuncAttributeMaxDynamicSharedMemorySize
  int preferred_carveout = -1;
};

struct ihipModule_t {
  std::shared_ptr<gpuemu::hip::CodeObject> co;
  std::mutex mu;
  std::map<std::string, std::unique_ptr<ihipModuleSymbol_t>> funcs;
};

namespace gpuemu::hip {

// Noyau enregistré par __hipRegisterFunction (clé = poignée hôte)
ihipModuleSymbol_t* lookup_host_function(const void* host_fn);
// Lance un noyau (synchrone). args = tableau de pointeurs vers les arguments
// (style hipLaunchKernel) ou nullptr si `extra` fournit un tampon empaqueté.
hipError_t launch(ihipModuleSymbol_t* f, dim3 grid, dim3 block, size_t shmem, hipStream_t stream, void** args,
                  void** extra);
// Descripteur du noyau pour l'appareil courant (charge le module si besoin)
hipError_t kernel_desc_for(ihipModuleSymbol_t* f, int ordinal, const gpuemu::ptx::KernelDesc** out);
// Adresse device (et taille) d'une variable __device__/__constant__ enregistrée
hipError_t symbol_address(const void* symbol, int ordinal, void** dev_ptr, size_t* size);

// Occupation (blocs actifs par CU) d'un noyau
hipError_t occupancy_blocks(ihipModuleSymbol_t* f, int block_size, size_t dyn_shared, int* blocks);
hipError_t occupancy_potential(ihipModuleSymbol_t* f, size_t dyn_shared, int block_limit, int* grid, int* block);

// Statistiques : appareil courant d'un lancement
void report_launch(int ordinal, uint64_t t0, uint64_t t1);

// Erreur « asynchrone » d'un noyau : renvoyée aussi (une fois) par la prochaine
// synchronisation de l'appareil (hipDeviceSynchronize, hipStreamSynchronize...),
// comme sur le vrai matériel où l'échec n'est connu qu'à la synchronisation.
void set_pending_error(int ordinal, hipError_t e);
hipError_t take_pending_error(int ordinal);

}  // namespace gpuemu::hip
