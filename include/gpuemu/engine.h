// gpuemu — moteur d'exécution PTX sur CPU (API publique interne)
//
// Le moteur charge du PTX (texte), le décode en une représentation interne et
// l'exécute sur le CPU en respectant le modèle SIMT : grille de blocs, blocs de
// threads regroupés en warps de 32, mémoire partagée par bloc, barrières,
// opérations de warp (shfl/vote/match/redux), atomiques, etc.
//
// Modèle mémoire : une adresse « device » globale EST une adresse hôte valide
// (adressage virtuel unifié). La mémoire partagée et locale utilise des fenêtres
// (offsets) converties via cvta, comme sur le matériel.
//
// Les blocs sont répartis sur un pool de threads CPU (GPUEMU_THREADS, défaut :
// nombre de cœurs). Les lancements sont synchrones.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gpuemu::ptx {

struct Dim3 {
  uint32_t x = 1, y = 1, z = 1;
};

enum class StateSpace : uint8_t { Generic, Global, Shared, Local, Const, Param };

struct ParamDesc {
  std::string name;
  uint32_t offset = 0;      // position dans le tampon de paramètres
  uint32_t size = 0;        // octets
  uint32_t align = 1;
  bool is_pointer = false;  // déclaré « .ptr » (indicatif)
  StateSpace ptr_space = StateSpace::Generic;  // « .ptr .shared » => offset en mémoire partagée
};

struct KernelDesc {
  std::string name;
  std::vector<ParamDesc> params;
  uint32_t param_bytes = 0;            // taille totale du tampon de paramètres
  uint32_t static_shared_bytes = 0;    // .shared déclarés statiquement
  uint32_t dynamic_shared_offset = 0;  // offset (fenêtre partagée) du début de la mémoire dynamique
  uint32_t local_bytes = 0;            // mémoire locale par thread (fonction d'entrée)
  uint32_t num_regs = 0;               // registres déclarés (approximation de « registers per thread »)
  uint32_t max_threads = 0;            // .maxntid / .reqntid (0 = non spécifié)
  Dim3 reqntid{0, 0, 0};
};

class Module;
class Kernel;

// Charge un module PTX. Retourne nullptr et remplit *err en cas d'erreur.
std::shared_ptr<Module> load_ptx(const std::string& ptx_text, std::string* err);

const Kernel* module_get_kernel(const Module& m, const std::string& name);
std::vector<std::string> module_kernel_names(const Module& m);
// Variable .global / .const du module : adresse hôte (stable) et taille.
bool module_get_global(const Module& m, const std::string& name, void** ptr, size_t* size);
const KernelDesc& kernel_desc(const Kernel& k);
const Module& kernel_module(const Kernel& k);

struct LaunchConfig {
  Dim3 grid, block;
  uint32_t dynamic_shared_bytes = 0;
  const void* params = nullptr;  // tampon empaqueté selon KernelDesc::params
  int device_index = 0;          // utilisé pour %smid, les statistiques, etc.
  int sm_count = 1;              // valeur de %nsmid
  uint64_t gridid = 0;
};

enum class LaunchStatus {
  Ok,
  InvalidConfig,
  OutOfResources,
  Trap,
  IllegalAddress,
  IllegalInstruction,
  Deadlock,
  Unsupported,
  AssertFailed,
  MisalignedAddress,
};

struct LaunchResult {
  LaunchStatus status = LaunchStatus::Ok;
  std::string message;
  bool ok() const { return status == LaunchStatus::Ok; }
};

// Exécute le noyau (synchrone). Thread-safe : plusieurs lancements peuvent
// avoir lieu en parallèle depuis des threads hôtes différents.
LaunchResult launch(const Kernel& k, const LaunchConfig& cfg);

// Empaquette des arguments de style CUDA (tableau de pointeurs vers chaque
// argument) dans un tampon conforme à la signature PTX du noyau.
std::vector<uint8_t> pack_params(const KernelDesc& d, void* const* args);

// Nombre de threads CPU utilisés (0 = automatique).
void set_worker_threads(int n);
int worker_threads();

// ---------------------------------------------------------------------------
// Vérification des accès mémoire (GPUEMU_MEMCHECK=1), à la manière de compute-sanitizer :
// chaque accès global/générique d'un noyau est comparé aux zones enregistrées par les
// runtimes (allocations device, mémoire hôte épinglée/enregistrée, variables de module,
// tas device). Un accès hors zone, dans une zone libérée ou mal aligné est signalé avec
// le noyau, le thread, la ligne source et l'allocation la plus proche.
// ---------------------------------------------------------------------------
enum class MemKind : uint8_t { Device, Host, Managed, Registered, Mapped, Module, Heap, Ipc };
bool memcheck_enabled();  // GPUEMU_MEMCHECK, lu une seule fois
// GPUEMU_RACECHECK=1 : détection des accès concurrents en mémoire partagée (threads de warps
// différents accédant au même octet sans barrière intermédiaire, dont au moins une écriture)
bool racecheck_enabled();
void mem_register(const void* p, size_t n, MemKind kind);
void mem_unregister(const void* p);
// Vrai si [a, a + n) est entièrement contenu dans une zone enregistrée
bool mem_check(uintptr_t a, size_t n);
// Explication d'un accès invalide (allocation la plus proche, zone libérée, pointeur nul...)
std::string mem_describe(uintptr_t a, size_t n);

// Statistiques globales (pour le débogage / les outils)
struct EngineStats {
  uint64_t kernels = 0;
  uint64_t warp_instructions = 0;
  uint64_t thread_instructions = 0;
};
EngineStats stats();

}  // namespace gpuemu::ptx
