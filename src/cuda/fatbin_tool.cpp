// gpuemu — « fatbinary » de substitution : assemble un fatbin NVIDIA contenant le PTX.
// Compatible avec la ligne de commande utilisée par clang :
//   fatbinary -64 --create out.fatbin --image=profile=compute_89,file=k.s [...]
//   fatbinary --create out.fatbin --image3=kind=ptx,sm=89,file=k.s [...]
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "fatbin.h"
#include "gpuemu/common.h"

using namespace gpuemu;

static std::string field(const std::string& spec, const char* key) {
  std::string k = std::string(key) + "=";
  size_t p = 0;
  while (p < spec.size()) {
    size_t e = spec.find(',', p);
    if (e == std::string::npos) e = spec.size();
    std::string item = spec.substr(p, e - p);
    if (item.compare(0, k.size(), k) == 0) {
      // « file= » est le dernier champ et peut contenir des virgules
      if (std::string(key) == "file") return spec.substr(p + k.size());
      return item.substr(k.size());
    }
    p = e + 1;
  }
  return "";
}

int main(int argc, char** argv) {
  std::string out;
  std::vector<cuda::FatbinEntry> entries;
  std::set<std::string> seen;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--version" || a == "-V") {
      printf("fatbinary: gpuemu (substitut de NVIDIA fatbinary)\nCuda compilation tools, release 12.8, V12.8.0\n");
      return 0;
    }
    if ((a == "--create" || a == "-create") && i + 1 < argc) { out = argv[++i]; continue; }
    if (a.rfind("--create=", 0) == 0) { out = a.substr(9); continue; }
    std::string spec;
    bool v3 = false;
    if (a.rfind("--image3=", 0) == 0) { spec = a.substr(9); v3 = true; }
    else if (a.rfind("--image=", 0) == 0) spec = a.substr(8);
    else if (a == "--image" && i + 1 < argc) spec = argv[++i];
    else continue;  // options ignorées (-64, --cmdline, --compress...)
    std::string file = field(spec, "file");
    int arch = 0;
    bool is_ptx_kind = false;
    if (v3) {
      arch = atoi(field(spec, "sm").c_str());
      is_ptx_kind = field(spec, "kind") == "ptx";
    } else {
      std::string prof = field(spec, "profile");
      size_t u = prof.find('_');
      if (u != std::string::npos) arch = atoi(prof.c_str() + u + 1);
      is_ptx_kind = prof.rfind("compute_", 0) == 0;
    }
    std::string data;
    if (!read_file(file, data)) {
      fprintf(stderr, "fatbinary (gpuemu) : fichier illisible %s\n", file.c_str());
      return 1;
    }
    bool looks_ptx = data.find(".version") != std::string::npos && data.find(".target") != std::string::npos;
    if (!looks_ptx) {
      if (!is_ptx_kind) fprintf(stderr, "fatbinary (gpuemu) : image non PTX ignorée (%s)\n", file.c_str());
      continue;
    }
    if (!seen.insert(data).second) continue;  // le « cubin » de notre ptxas est une copie du PTX
    cuda::FatbinEntry e;
    e.kind = 1;
    e.arch = arch;
    e.data = data;
    entries.push_back(std::move(e));
  }
  if (out.empty()) {
    fprintf(stderr, "fatbinary (gpuemu) : --create <fichier> manquant\n");
    return 1;
  }
  if (entries.empty()) {
    fprintf(stderr, "fatbinary (gpuemu) : aucune image PTX fournie\n");
    return 1;
  }
  if (!write_file(out, cuda::build_fatbin(entries))) {
    fprintf(stderr, "fatbinary (gpuemu) : écriture impossible de %s\n", out.c_str());
    return 1;
  }
  return 0;
}
