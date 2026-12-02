// gpuemu — lecture des conteneurs de code GPU NVIDIA (fatbin) et extraction du PTX
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gpuemu::cuda {

constexpr uint32_t kFatbinWrapperMagic = 0x466243b1;  // __fatBinC_Wrapper_t
constexpr uint32_t kFatbinMagic = 0xBA55ED50;         // en-tête de fatbin

struct FatbinEntry {
  int kind = 0;        // 1 = PTX, 2 = ELF (SASS)
  int arch = 0;        // ex. 80 pour sm_80 / compute_80
  bool compressed = false;
  std::string data;    // contenu décompressé (rempli à la demande : voir entry_data)
  // Données brutes dans l'image (non copiées) :
  const uint8_t* raw = nullptr;
  size_t raw_size = 0;
  uint64_t flags = 0;
  uint64_t decompressed_size = 0;
  bool loaded = false;
};

// Décompresse / copie le contenu d'une entrée si nécessaire. Renvoie false en cas d'échec.
bool entry_data(FatbinEntry& e, std::string* err = nullptr);

// Analyse une image (wrapper, fatbin, PTX texte ou ELF) et renvoie les entrées trouvées.
// Retourne false si l'image n'est pas reconnue.
bool parse_image(const void* image, std::vector<FatbinEntry>& out, std::string* err);

// Choisit le PTX le plus adapté à une compute capability (ex. 89). Renvoie false si aucun PTX.
// `why` reçoit une explication en cas d'échec (ex. « uniquement du SASS sm_80 »).
bool select_ptx(std::vector<FatbinEntry>& entries, int device_cc, std::string& ptx, std::string* why);

// Décompression ZSTD (via libzstd.so.1 chargée dynamiquement)
bool zstd_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len);

// Construit un fatbin (format NVIDIA) contenant les entrées PTX fournies.
std::string build_fatbin(const std::vector<FatbinEntry>& entries);

// Décompression LZ4 (format bloc). Renvoie false si les données sont invalides.
bool lz4_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len);

}  // namespace gpuemu::cuda
