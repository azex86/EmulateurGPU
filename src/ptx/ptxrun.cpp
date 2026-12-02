// gpuemu-ptxrun — exécute un noyau PTX depuis la ligne de commande (outil de test du moteur)
//
// Usage : gpuemu-ptxrun fichier.ptx noyau gx[,gy,gz] bx[,by,bz] [arg...] [--shared N] [--print N]
// Arguments : i32:V  u32:V  i64:V  f32:V  f64:V
//             buf:TYPE:N:MOTIF   (TYPE = f32|f64|i32|u32 ; MOTIF = zero|iota|ones|rand)
// Après exécution, les N premières valeurs de chaque tampon sont affichées.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gpuemu/common.h"
#include "gpuemu/engine.h"

using namespace gpuemu;
using namespace gpuemu::ptx;

struct Buf {
  std::string type;
  size_t n;
  std::vector<uint8_t> data;
};

static Dim3 parse_dim(const char* s) {
  Dim3 d;
  sscanf(s, "%u,%u,%u", &d.x, &d.y, &d.z);
  if (!d.y) d.y = 1;
  if (!d.z) d.z = 1;
  return d;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage : %s fichier.ptx noyau grille bloc [args...]\n", argv[0]);
    return 2;
  }
  std::string text;
  if (!read_file(argv[1], text)) {
    fprintf(stderr, "fichier illisible : %s\n", argv[1]);
    return 1;
  }
  std::string err;
  auto mod = load_ptx(text, &err);
  if (!mod) {
    fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  const Kernel* k = module_get_kernel(*mod, argv[2]);
  if (!k) {
    fprintf(stderr, "noyau introuvable : %s ; disponibles :", argv[2]);
    for (auto& n : module_kernel_names(*mod)) fprintf(stderr, " %s", n.c_str());
    fprintf(stderr, "\n");
    return 1;
  }
  LaunchConfig cfg;
  cfg.grid = parse_dim(argv[3]);
  cfg.block = parse_dim(argv[4]);
  cfg.sm_count = 128;
  int print_n = 8;
  std::vector<Buf> bufs;
  bufs.reserve(64);
  std::vector<std::vector<uint8_t>> scalars;
  std::vector<void*> args;
  for (int i = 5; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--shared" && i + 1 < argc) { cfg.dynamic_shared_bytes = (uint32_t)atoi(argv[++i]); continue; }
    if (a == "--print" && i + 1 < argc) { print_n = atoi(argv[++i]); continue; }
    size_t c = a.find(':');
    std::string ty = a.substr(0, c), v = c == std::string::npos ? "" : a.substr(c + 1);
    std::vector<uint8_t> s(8, 0);
    if (ty == "i32") { int32_t x = (int32_t)strtol(v.c_str(), nullptr, 0); memcpy(s.data(), &x, 4); }
    else if (ty == "u32") { uint32_t x = (uint32_t)strtoul(v.c_str(), nullptr, 0); memcpy(s.data(), &x, 4); }
    else if (ty == "i64") { int64_t x = strtoll(v.c_str(), nullptr, 0); memcpy(s.data(), &x, 8); }
    else if (ty == "f32") { float x = strtof(v.c_str(), nullptr); memcpy(s.data(), &x, 4); }
    else if (ty == "f64") { double x = strtod(v.c_str(), nullptr); memcpy(s.data(), &x, 8); }
    else if (ty == "buf") {
      Buf b;
      char tbuf[16] = {}, pat[16] = "zero";
      size_t n = 0;
      sscanf(v.c_str(), "%15[^:]:%zu:%15s", tbuf, &n, pat);
      b.type = tbuf;
      b.n = n;
      size_t es = (b.type == "f64") ? 8 : 4;
      b.data.assign(n * es, 0);
      for (size_t j = 0; j < n; j++) {
        double val = !strcmp(pat, "iota") ? (double)j : !strcmp(pat, "ones") ? 1.0 : !strcmp(pat, "rand") ? (double)(rand() % 1000) / 100.0 : 0.0;
        if (b.type == "f32") { float f = (float)val; memcpy(&b.data[j * 4], &f, 4); }
        else if (b.type == "f64") memcpy(&b.data[j * 8], &val, 8);
        else { int32_t x = (int32_t)val; memcpy(&b.data[j * 4], &x, 4); }
      }
      bufs.push_back(std::move(b));
      void* p = bufs.back().data.data();
      memcpy(s.data(), &p, 8);
    } else {
      fprintf(stderr, "argument invalide : %s\n", a.c_str());
      return 2;
    }
    scalars.push_back(s);
  }
  for (auto& s : scalars) args.push_back(s.data());
  auto params = pack_params(kernel_desc(*k), args.data());
  cfg.params = params.data();
  auto t0 = std::chrono::steady_clock::now();
  LaunchResult r = launch(*k, cfg);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (!r.ok()) {
    fprintf(stderr, "ÉCHEC : %s\n", r.message.c_str());
    return 1;
  }
  auto st = stats();
  printf("OK en %.2f ms (%llu instructions warp, %llu instructions thread, %d threads CPU)\n", ms,
         (unsigned long long)st.warp_instructions, (unsigned long long)st.thread_instructions, worker_threads());
  for (size_t bi = 0; bi < bufs.size(); bi++) {
    auto& b = bufs[bi];
    printf("buf%zu[%s] :", bi, b.type.c_str());
    for (size_t j = 0; j < b.n && (int)j < print_n; j++) {
      if (b.type == "f32") { float f; memcpy(&f, &b.data[j * 4], 4); printf(" %g", f); }
      else if (b.type == "f64") { double f; memcpy(&f, &b.data[j * 8], 8); printf(" %g", f); }
      else if (b.type == "u32") { uint32_t x; memcpy(&x, &b.data[j * 4], 4); printf(" %u", x); }
      else { int32_t x; memcpy(&x, &b.data[j * 4], 4); printf(" %d", x); }
    }
    if ((int)b.n > print_n) printf(" ...");
    printf("\n");
  }
  return 0;
}
