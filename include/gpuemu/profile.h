// gpuemu — profils de GPU (base de données des modèles émulés)
//
// Un profil décrit un modèle de GPU réel (identité PCI, mémoire, unités de calcul,
// horloges, limites matérielles...). Les profils intégrés proviennent de
// profiles/gpus.json (embarqué à la compilation). L'utilisateur peut en ajouter
// ou en surcharger via :
//   - $GPUEMU_PROFILES (chemin d'un fichier JSON)
//   - ~/.config/gpuemu/gpus.json et ~/.config/gpuemu/gpus.d/*.json
// Un profil utilisateur peut hériter d'un autre avec "base": "<id>".
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace gpuemu {

enum class Vendor { NVIDIA, AMD, INTEL };

const char* vendor_key(Vendor v);         // "nvidia" | "amd" | "intel"
const char* vendor_full_name(Vendor v);   // "NVIDIA Corporation", "Advanced Micro Devices, Inc. [AMD/ATI]", "Intel Corporation"
uint16_t vendor_pci_id(Vendor v);         // 0x10de | 0x1002 | 0x8086

struct GpuProfile {
  // --- Identité -----------------------------------------------------------
  std::string id;                    // identifiant court, ex. "rtx4090"
  std::vector<std::string> aliases;  // autres noms acceptés
  std::string name;                  // nom marketing complet, ex. "NVIDIA GeForce RTX 4090"
  Vendor vendor = Vendor::NVIDIA;
  std::string brand;                 // "GeForce", "Tesla", "Data Center", "Radeon", "Instinct", "Arc", ...
  std::string architecture;          // "Ada Lovelace", "RDNA 3", "Xe-HPG", ...
  std::string chip;                  // "AD102", "Navi 31", "ACM-G10", ...
  int release_year = 0;

  // NVIDIA : compute capability (ex. 8.9)
  int cc_major = 0, cc_minor = 0;
  // AMD : cible ISA (ex. "gfx1100")
  std::string gfx_target;
  // Intel : génération / IP (ex. "Xe-HPG", "12.55.8")
  std::string intel_gen;
  std::string intel_ip_version;

  // --- PCI ---------------------------------------------------------------
  uint16_t pci_vendor = 0;           // déduit du fabricant si absent
  uint16_t pci_device = 0;
  uint16_t pci_subsys_vendor = 0;
  uint16_t pci_subsys_device = 0;
  uint8_t pci_revision = 0xa1;
  uint32_t pci_class = 0x030000;     // 0x030000 = VGA, 0x030200 = 3D controller, 0x038000 = Display controller
  int pcie_gen = 4;
  int pcie_width = 16;

  // --- Mémoire -----------------------------------------------------------
  uint64_t vram_bytes = 0;           // taille totale de la VRAM
  std::string memory_type;           // "GDDR6X", "HBM3", ...
  int memory_bus_width = 0;          // bits
  int memory_clock_mhz = 0;          // horloge mémoire (au sens CUDA memoryClockRate / 1000)
  double memory_bandwidth_gbs = 0;   // Go/s
  uint64_t l2_cache_bytes = 0;
  uint64_t l1_cache_bytes = 0;       // par SM/CU
  uint64_t bar1_bytes = 256ull << 20;

  // --- Calcul ------------------------------------------------------------
  int compute_units = 0;             // SM (NVIDIA), CU (AMD), Xe-cores (Intel)
  int cores_per_cu = 0;              // ALU FP32 par unité
  int warp_size = 0;                 // warp / wavefront / sous-groupe par défaut (0 = selon l'archi)
  int max_threads_per_block = 1024;
  int max_block_dim[3] = {1024, 1024, 64};
  int64_t max_grid_dim[3] = {0, 0, 0};  // 0 = selon l'archi
  int max_threads_per_cu = 0;        // 0 = selon l'archi (idem pour les champs suivants)
  int max_blocks_per_cu = 0;
  int regs_per_block = 0;
  int regs_per_cu = 0;
  uint32_t shared_mem_per_block = 0;
  uint32_t shared_mem_per_block_optin = 0;
  uint32_t shared_mem_per_cu = 0;
  uint32_t reserved_shared_mem_per_block = 0;
  uint32_t const_mem = 0;
  int async_engines = 2;
  int base_clock_mhz = 0;
  int boost_clock_mhz = 0;
  double fp32_tflops = 0;            // calculé si absent : CU * cores * 2 * boost
  double fp64_ratio = 0;             // débit FP64 / FP32 (0 = selon l'archi)

  // --- Divers ------------------------------------------------------------
  int tdp_watts = 0;
  bool ecc = false;
  bool integrated = false;
  std::string form_factor = "PCIe"; // "PCIe", "SXM4", "SXM5", "OAM", ...
  std::string vbios_version;
  int num_fans = 1;

  // Aides
  std::string cc_string() const;     // "8.9"
  int cc_int() const { return cc_major * 10 + cc_minor; }  // 89
  std::string sm_arch() const;       // "sm_89"
  uint64_t vram_mib() const { return vram_bytes >> 20; }
};

class ProfileDB {
 public:
  // Base globale (chargée paresseusement, thread-safe).
  static const ProfileDB& instance();

  const std::vector<GpuProfile>& all() const { return profiles_; }
  // Recherche tolérante : id, alias, ou nom normalisé ("RTX 4090" == "rtx4090").
  const GpuProfile* find(const std::string& key) const;
  // Erreurs rencontrées lors du chargement (fichiers utilisateur invalides, ...)
  const std::vector<std::string>& load_errors() const { return errors_; }

  // Chargement depuis un texte JSON (utilisé en interne et par les tests).
  bool load_json_text(const std::string& text, const std::string& origin);

 private:
  ProfileDB() = default;
  void finalize(GpuProfile& p);  // complète les champs dérivés / valeurs par défaut
  std::vector<GpuProfile> profiles_;
  std::vector<std::string> errors_;
};

// Applique aux champs non renseignés les valeurs par défaut de l'architecture
// (threads/SM, mémoire partagée, etc.). Appelé automatiquement par ProfileDB.
void apply_arch_defaults(GpuProfile& p);

}  // namespace gpuemu
