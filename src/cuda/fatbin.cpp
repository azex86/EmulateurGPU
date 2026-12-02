#include "fatbin.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstring>

#include "gpuemu/common.h"

namespace gpuemu::cuda {

namespace {

// En-tête global du fatbin
struct FatHeader {
  uint32_t magic;
  uint16_t version;
  uint16_t header_size;
  uint64_t fat_size;  // taille des entrées qui suivent
};

// En-tête d'une entrée (format reconstitué : outils de rétro-ingénierie publics)
struct EntryHeader {
  uint16_t kind;            // 1 = PTX, 2 = ELF
  uint16_t unknown1;
  uint32_t header_size;
  uint64_t size;            // taille (alignée) des données
  uint32_t compressed_size;
  uint32_t unknown2;
  uint16_t minor;
  uint16_t major;
  uint32_t arch;
  uint32_t obj_name_offset;
  uint32_t obj_name_len;
  uint64_t flags;
  uint64_t zero;
  uint64_t decompressed_size;
};
static_assert(sizeof(EntryHeader) == 64, "taille d'en-tête fatbin inattendue");

constexpr uint64_t kFlag64Bit = 0x1;
constexpr uint64_t kFlagLinux = 0x10;
constexpr uint64_t kFlagCompressLz4 = 0x2000;
constexpr uint64_t kFlagCompressZstd = 0x8000;

bool looks_like_ptx(const char* p, size_t n) {
  size_t lim = std::min<size_t>(n, 1 << 16);
  std::string_view s(p, strnlen(p, lim));
  return s.find(".version") != std::string_view::npos && (s.find(".target") != std::string_view::npos);
}

bool parse_fatbin(const uint8_t* base, std::vector<FatbinEntry>& out, std::string* err) {
  FatHeader h;
  memcpy(&h, base, sizeof h);
  if (h.magic != kFatbinMagic) return false;
  const uint8_t* p = base + h.header_size;
  const uint8_t* end = p + h.fat_size;
  while (p + sizeof(EntryHeader) <= end) {
    EntryHeader e;
    memcpy(&e, p, sizeof e);
    if (e.header_size < sizeof(EntryHeader) && e.header_size != 0x40) break;
    if (e.header_size == 0 || e.size > (uint64_t)(end - p)) break;
    const uint8_t* data = p + e.header_size;
    FatbinEntry fe;
    fe.kind = e.kind;
    fe.arch = (int)e.arch;
    fe.flags = e.flags;
    fe.raw = data;
    fe.compressed = (e.flags & (kFlagCompressLz4 | kFlagCompressZstd)) != 0 ||
                    (e.decompressed_size && e.compressed_size && e.compressed_size < e.decompressed_size);
    fe.raw_size = fe.compressed && e.compressed_size ? e.compressed_size : (size_t)e.size;
    fe.decompressed_size = e.decompressed_size;
    out.push_back(std::move(fe));
    p = data + e.size;
  }
  return true;
}

}  // namespace

bool zstd_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
  using Fn = size_t (*)(void*, size_t, const void*, size_t);
  using IsErr = unsigned (*)(size_t);
  static Fn fn = nullptr;
  static IsErr is_err = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    void* h = dlopen("libzstd.so.1", RTLD_NOW | RTLD_LOCAL);
    if (h) {
      fn = (Fn)dlsym(h, "ZSTD_decompress");
      is_err = (IsErr)dlsym(h, "ZSTD_isError");
    }
    if (!fn) GE_WARN("cuda", "libzstd.so.1 introuvable : les fatbins compressés en ZSTD ne peuvent pas être lus");
  }
  if (!fn) return false;
  size_t r = fn(dst, dst_len, src, src_len);
  return !(is_err && is_err(r)) && r == dst_len;
}

bool entry_data(FatbinEntry& e, std::string* err) {
  if (e.loaded) return !e.data.empty();
  e.loaded = true;
  if (!e.raw) return !e.data.empty();
  if (e.compressed) {
    if (!e.decompressed_size) {
      if (err) *err = "taille décompressée inconnue";
      return false;
    }
    e.data.assign(e.decompressed_size, '\0');
    bool is_zstd = e.raw_size >= 4 && e.raw[0] == 0x28 && e.raw[1] == 0xb5 && e.raw[2] == 0x2f && e.raw[3] == 0xfd;
    bool ok = is_zstd ? zstd_decompress(e.raw, e.raw_size, (uint8_t*)e.data.data(), e.data.size())
                      : lz4_decompress(e.raw, e.raw_size, (uint8_t*)e.data.data(), e.data.size());
    if (!ok) {
      GE_WARN("cuda", "entrée fatbin compressée (%s, flags 0x%llx) illisible", is_zstd ? "ZSTD" : "LZ4",
              (unsigned long long)e.flags);
      if (err) *err = "décompression du fatbin impossible";
      e.data.clear();
      return false;
    }
  } else {
    e.data.assign((const char*)e.raw, e.raw_size);
  }
  if (e.kind == 1) e.data.resize(strnlen(e.data.data(), e.data.size()));
  return !e.data.empty();
}

bool lz4_decompress(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len) {
  const uint8_t* ip = src;
  const uint8_t* iend = src + src_len;
  uint8_t* op = dst;
  uint8_t* oend = dst + dst_len;
  while (ip < iend) {
    unsigned token = *ip++;
    size_t lit = token >> 4;
    if (lit == 15) {
      unsigned b;
      do {
        if (ip >= iend) return false;
        b = *ip++;
        lit += b;
      } while (b == 255);
    }
    if ((size_t)(iend - ip) < lit || (size_t)(oend - op) < lit) return false;
    memcpy(op, ip, lit);
    op += lit;
    ip += lit;
    if (ip >= iend) break;  // dernière séquence : littéraux seuls
    if (iend - ip < 2) return false;
    size_t off = (size_t)ip[0] | ((size_t)ip[1] << 8);
    ip += 2;
    if (off == 0 || off > (size_t)(op - dst)) return false;
    size_t ml = token & 15;
    if (ml == 15) {
      unsigned b;
      do {
        if (ip >= iend) return false;
        b = *ip++;
        ml += b;
      } while (b == 255);
    }
    ml += 4;
    if ((size_t)(oend - op) < ml) return false;
    const uint8_t* m = op - off;
    for (size_t k = 0; k < ml; k++) op[k] = m[k];  // recouvrement autorisé
    op += ml;
  }
  return true;
}

bool parse_image(const void* image, std::vector<FatbinEntry>& out, std::string* err) {
  if (!image) return false;
  const uint8_t* p = (const uint8_t*)image;
  uint32_t magic;
  memcpy(&magic, p, 4);
  if (magic == kFatbinWrapperMagic) {
    const void* inner;
    memcpy(&inner, p + 8, sizeof inner);
    return parse_image(inner, out, err);
  }
  if (magic == kFatbinMagic) return parse_fatbin(p, out, err);
  if (p[0] == 0x7f && p[1] == 'E' && p[2] == 'L' && p[3] == 'F') {
    FatbinEntry e;
    e.kind = 2;
    out.push_back(e);
    return true;
  }
  // Wrapper HIP (« HIPF ») contenant un pointeur vers les données
  if (magic == 0x48495046) {
    const void* inner;
    memcpy(&inner, p + 8, sizeof inner);
    return parse_image(inner, out, err);
  }
  if (looks_like_ptx((const char*)p, 1 << 20)) {
    FatbinEntry e;
    e.kind = 1;
    e.data = (const char*)p;
    const char* t = strstr(e.data.c_str(), ".target");
    if (t) {
      const char* s = strstr(t, "sm_");
      if (s) e.arch = atoi(s + 3);
    }
    out.push_back(std::move(e));
    return true;
  }
  if (err) *err = "format d'image inconnu (ni PTX, ni fatbin, ni ELF)";
  return false;
}

bool select_ptx(std::vector<FatbinEntry>& entries, int device_cc, std::string& ptx, std::string* why) {
  std::vector<int> sass;
  bool strict = env_long("GPUEMU_STRICT_ARCH", 0) != 0;
  // Ordre de préférence : PTX le plus récent <= appareil, puis (mode permissif) le plus ancien au-delà
  std::vector<FatbinEntry*> cand;
  for (auto& e : entries) {
    if (e.kind == 2) sass.push_back(e.arch);
    if (e.kind == 1) cand.push_back(&e);
  }
  std::sort(cand.begin(), cand.end(), [&](FatbinEntry* a, FatbinEntry* b) {
    bool ia = a->arch <= device_cc, ib = b->arch <= device_cc;
    if (ia != ib) return ia;
    return ia ? a->arch > b->arch : a->arch < b->arch;
  });
  int too_new = 0;
  for (FatbinEntry* e : cand) {
    if (e->arch > device_cc) {
      if (strict) { too_new = e->arch; continue; }
      GE_INFO("cuda", "PTX compute_%d plus récent que l'appareil (sm_%d) : exécuté quand même (GPUEMU_STRICT_ARCH=1 pour refuser)",
              e->arch, device_cc);
    }
    if (entry_data(*e, nullptr)) {
      ptx = e->data;
      return true;
    }
  }
  if (why) {
    if (too_new) {
      *why = format("le PTX disponible (compute_%d) est trop récent pour sm_%d", too_new, device_cc);
    } else if (!cand.empty()) {
      *why = "le PTX du binaire n'a pas pu être décompressé";
    } else if (!sass.empty()) {
      std::sort(sass.begin(), sass.end());
      sass.erase(std::unique(sass.begin(), sass.end()), sass.end());
      std::string l;
      for (int a : sass) l += (l.empty() ? "" : ", ") + format("sm_%d", a);
      *why = "le binaire ne contient que du code machine natif (" + l +
             ") et pas de PTX : gpuemu ne peut exécuter que du PTX. Recompilez avec "
             "-gencode arch=compute_XX,code=compute_XX (ou utilisez gpuemu-cc).";
    } else {
      *why = "aucun code GPU exploitable dans l'image";
    }
  }
  return false;
}

std::string build_fatbin(const std::vector<FatbinEntry>& entries) {
  std::string body;
  for (auto& e : entries) {
    EntryHeader h;
    memset(&h, 0, sizeof h);
    h.kind = (uint16_t)e.kind;
    h.unknown1 = 0x0101;
    h.header_size = sizeof(EntryHeader);
    std::string data = e.data;
    if (e.kind == 1) data.push_back('\0');
    while (data.size() % 8) data.push_back('\0');
    h.size = data.size();
    h.unknown2 = 0;
    h.minor = 0;
    h.major = 8;
    h.arch = (uint32_t)e.arch;
    h.flags = kFlag64Bit | kFlagLinux;
    body.append((const char*)&h, sizeof h);
    body += data;
  }
  FatHeader fh;
  fh.magic = kFatbinMagic;
  fh.version = 1;
  fh.header_size = sizeof(FatHeader);
  fh.fat_size = body.size();
  std::string out((const char*)&fh, sizeof fh);
  out += body;
  return out;
}

}  // namespace gpuemu::cuda
