// gpuemu — outil en ligne de commande : choix du GPU émulé, activation, diagnostic
//
//   gpuemu list [--vendor nvidia|amd|intel]     modèles disponibles
//   gpuemu info <modèle>                        caractéristiques détaillées d'un modèle
//   gpuemu run [--gpu SPEC] [opts] -- cmd ...   lance une commande avec les GPU émulés
//   gpuemu shell [--gpu SPEC] [opts]            ouvre un shell en mode émulé
//   gpuemu env [--gpu SPEC] [opts]              affiche les variables à évaluer (eval "$(gpuemu env)")
//   gpuemu enable <SPEC> [--bashrc]             active l'émulation par défaut (configuration persistante)
//   gpuemu disable                              désactive l'émulation par défaut
//   gpuemu status                               configuration, appareils et processus actifs
//   gpuemu version
//
// SPEC : « rtx4090 », « a100-80gb:4 », « rtx4090,mi300x,arc-a770 », ...
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "fakefs.h"
#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "gpuemu/shared_state.h"

using namespace gpuemu;

namespace {

const char* kVersion = "0.1.0";

std::string root_dir() {
  char buf[4096];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n <= 0) return ".";
  buf[n] = 0;
  std::string p = buf;
  p = p.substr(0, p.rfind('/'));  // .../bin
  return p.substr(0, p.rfind('/'));
}

bool is_tty() { return isatty(1); }
const char* B() { return is_tty() ? "\033[1m" : ""; }
const char* G() { return is_tty() ? "\033[32m" : ""; }
const char* Y() { return is_tty() ? "\033[33m" : ""; }
const char* N() { return is_tty() ? "\033[0m" : ""; }

std::string arch_of(const GpuProfile& p) {
  switch (p.vendor) {
    case Vendor::NVIDIA: return "sm_" + std::to_string(p.cc_major) + std::to_string(p.cc_minor);
    case Vendor::AMD: return p.gfx_target;
    case Vendor::INTEL: return p.intel_gen;
  }
  return "?";
}

std::string human_bytes(uint64_t b) {
  double g = (double)b / (1024.0 * 1024 * 1024);
  if (g >= 1) return format("%.0f Go", g);
  return format("%.0f Mo", (double)b / (1024.0 * 1024));
}

void print_profile_errors() {
  for (auto& e : ProfileDB::instance().load_errors()) fprintf(stderr, "%sattention%s : %s\n", Y(), N(), e.c_str());
}

// ---------------------------------------------------------------------------
int cmd_list(int argc, char** argv) {
  std::string vendor;
  for (int i = 0; i < argc; i++) {
    std::string a = argv[i];
    if ((a == "--vendor" || a == "-v") && i + 1 < argc) vendor = str_lower(argv[++i]);
    else if (a.rfind("--vendor=", 0) == 0) vendor = str_lower(a.substr(9));
    else vendor = str_lower(a);
  }
  print_profile_errors();
  printf("%s%-12s %-38s %-14s %-12s %5s %9s %8s%s\n", B(), "ID", "NOM", "ARCHITECTURE", "CIBLE", "UNITÉS", "MÉMOIRE", "FP32", N());
  Vendor last = Vendor::INTEL;
  bool first = true;
  for (auto& p : ProfileDB::instance().all()) {
    if (!vendor.empty() && vendor != vendor_key(p.vendor)) continue;
    if (!first && p.vendor != last) printf("\n");
    first = false;
    last = p.vendor;
    printf("%-12s %-38s %-14s %-12s %5d %9s %5.1f TF\n", p.id.c_str(), p.name.c_str(), p.architecture.c_str(),
           arch_of(p).c_str(), p.compute_units, human_bytes(p.vram_bytes).c_str(), p.fp32_tflops);
  }
  printf("\nUnités : SM (NVIDIA), CU (AMD), Xe-cores (Intel). Profils personnalisés : %s/gpus.json\n", config_dir().c_str());
  return 0;
}

int cmd_info(int argc, char** argv) {
  if (argc < 1) {
    fprintf(stderr, "usage : gpuemu info <modèle>\n");
    return 2;
  }
  const GpuProfile* p = ProfileDB::instance().find(argv[0]);
  if (!p) {
    fprintf(stderr, "modèle inconnu : %s (voir « gpuemu list »)\n", argv[0]);
    return 1;
  }
  auto row = [](const char* k, const std::string& v) { printf("  %-32s %s\n", k, v.c_str()); };
  printf("%s%s%s  (id : %s)\n", B(), p->name.c_str(), N(), p->id.c_str());
  row("Fabricant", vendor_full_name(p->vendor));
  row("Gamme", p->brand);
  row("Architecture / puce", p->architecture + " / " + p->chip);
  if (p->vendor == Vendor::NVIDIA) row("Compute capability", p->cc_string() + "  (" + p->sm_arch() + ")");
  if (p->vendor == Vendor::AMD) row("Cible ISA", p->gfx_target);
  if (p->vendor == Vendor::INTEL) row("Génération / IP", p->intel_gen + " / " + p->intel_ip_version);
  row("Identifiant PCI", format("%04x:%04x (sous-système %04x:%04x, rév. %02x, classe %06x)", p->pci_vendor, p->pci_device,
                                p->pci_subsys_vendor, p->pci_subsys_device, p->pci_revision, p->pci_class));
  row("PCIe", format("Gen %d x%d", p->pcie_gen, p->pcie_width));
  row("Unités de calcul", format("%d × %d cœurs FP32 = %d", p->compute_units, p->cores_per_cu, p->compute_units * p->cores_per_cu));
  row("Horloges (base / boost)", format("%d / %d MHz", p->base_clock_mhz, p->boost_clock_mhz));
  row("Performance FP32 théorique", format("%.1f TFLOPS (FP64 : %.2f TFLOPS)", p->fp32_tflops, p->fp32_tflops * p->fp64_ratio));
  row("Mémoire", format("%s %s, bus %d bits, %.0f Go/s", human_bytes(p->vram_bytes).c_str(), p->memory_type.c_str(),
                        p->memory_bus_width, p->memory_bandwidth_gbs));
  row("Cache L2", format("%llu Kio", (unsigned long long)(p->l2_cache_bytes >> 10)));
  row("Warp / wavefront / sous-groupe", std::to_string(p->warp_size));
  row("Threads max par bloc / par unité", format("%d / %d", p->max_threads_per_block, p->max_threads_per_cu));
  row("Blocs max par unité", std::to_string(p->max_blocks_per_cu));
  row("Registres par bloc / par unité", format("%d / %d", p->regs_per_block, p->regs_per_cu));
  row("Mém. partagée par bloc (max opt-in)", format("%u Kio (%u Kio)", p->shared_mem_per_block >> 10, p->shared_mem_per_block_optin >> 10));
  row("Mém. partagée par unité", format("%u Kio", p->shared_mem_per_cu >> 10));
  row("TDP", format("%d W", p->tdp_watts));
  row("ECC / format", std::string(p->ecc ? "oui" : "non") + " / " + p->form_factor);
  row("VBIOS", p->vbios_version);
  return 0;
}

// ---------------------------------------------------------------------------
struct EnvOpts {
  std::string spec;
  int threads = 0;
  bool toolkit = false;
  bool no_preload = false;
  bool show_host_gpus = false;
  std::string log;
};

// Analyse les options communes ; renvoie l'indice du premier argument non consommé
int parse_env_opts(int argc, char** argv, EnvOpts& o, bool stop_at_positional) {
  int i = 0;
  for (; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&](const char* name) -> std::string {
      size_t n = strlen(name);
      if (a.size() > n && a.compare(0, n, name) == 0 && a[n] == '=') return a.substr(n + 1);
      if (a == name && i + 1 < argc) return argv[++i];
      return "\x01";
    };
    std::string v;
    if (a == "--") { i++; break; }
    if ((v = val("--gpu")) != "\x01" || (v = val("-g")) != "\x01") { o.spec = v; continue; }
    if ((v = val("--threads")) != "\x01" || (v = val("-j")) != "\x01") { o.threads = atoi(v.c_str()); continue; }
    if ((v = val("--log")) != "\x01") { o.log = v; continue; }
    if (a == "--toolkit") { o.toolkit = true; continue; }
    if (a == "--no-sysfs") { o.no_preload = true; continue; }
    if (a == "--show-host-gpus") { o.show_host_gpus = true; continue; }
    if (stop_at_positional || a[0] != '-') break;
    fprintf(stderr, "option inconnue : %s\n", a.c_str());
    return -1;
  }
  return i;
}

std::string config_value(const std::string& key) {
  std::string txt;
  if (!read_file(config_dir() + "/config", txt)) return "";
  size_t pos = 0;
  while (pos < txt.size()) {
    size_t e = txt.find('\n', pos);
    if (e == std::string::npos) e = txt.size();
    std::string line = str_trim(txt.substr(pos, e - pos));
    pos = e + 1;
    size_t eq = line.find('=');
    if (line.empty() || line[0] == '#' || eq == std::string::npos) continue;
    if (str_trim(line.substr(0, eq)) == key) return str_trim(line.substr(eq + 1));
  }
  return "";
}

// Valeur spéciale : la variable doit être retirée de l'environnement
const std::string kUnset = std::string("\x7fgpuemu-unset");

// Calcule l'environnement à appliquer. Renvoie false (avec message) si la spécification est invalide.
bool build_env(const EnvOpts& o, std::vector<std::pair<std::string, std::string>>& env) {
  std::string spec = o.spec;
  if (spec.empty()) spec = env_str("GPUEMU_GPUS");
  if (spec.empty()) spec = config_value("gpus");
  if (spec.empty()) {
    fprintf(stderr, "aucun GPU choisi : utilisez --gpu <modèle> ou « gpuemu enable <modèle> » (voir « gpuemu list »)\n");
    return false;
  }
  std::vector<const GpuProfile*> profs;
  std::string err;
  if (!parse_gpu_spec(spec, profs, &err)) {
    fprintf(stderr, "%s\n", err.c_str());
    return false;
  }
  // Spécification normalisée (identifiants canoniques)
  std::string norm;
  for (size_t i = 0; i < profs.size();) {
    size_t j = i;
    while (j < profs.size() && profs[j] == profs[i]) j++;
    if (!norm.empty()) norm += ",";
    norm += profs[i]->id;
    if (j - i > 1) norm += ":" + std::to_string(j - i);
    i = j;
  }
  std::string root = root_dir();
  auto prepend = [](const std::string& add, const char* var) {
    std::string cur = env_str(var);
    return cur.empty() ? add : add + ":" + cur;
  };
  env.push_back({"GPUEMU_GPUS", norm});
  env.push_back({"GPUEMU_ROOT", root});
  env.push_back({"GPUEMU_ACTIVE", "1"});
  if (o.threads > 0) env.push_back({"GPUEMU_THREADS", std::to_string(o.threads)});
  if (!o.log.empty()) env.push_back({"GPUEMU_LOG", o.log});
  if (o.show_host_gpus) env.push_back({"GPUEMU_HOST_GPUS", "show"});
  std::string libs = root + "/lib/gpuemu/nvidia:" + root + "/lib/gpuemu/amd:" + root + "/lib/gpuemu/opencl";
  env.push_back({"LD_LIBRARY_PATH", prepend(libs, "LD_LIBRARY_PATH")});
  std::string path = root + "/lib/gpuemu/bin:" + root + "/bin";
  if (o.toolkit) {
    path = root + "/share/gpuemu/cuda/bin:" + path;
    env.push_back({"CUDA_HOME", root + "/share/gpuemu/cuda"});
    env.push_back({"CUDA_PATH", root + "/share/gpuemu/cuda"});
  }
  env.push_back({"PATH", prepend(path, "PATH")});
  // Crochet Python (PyTorch...) : sitecustomize.py de gpuemu
  env.push_back({"PYTHONPATH", prepend(root + "/share/gpuemu/python", "PYTHONPATH")});
  // Vulkan (ncnn...) : couche implicite gpuemu au-dessus de N instances de lavapipe (une par GPU émulé)
  std::string vk = root + "/share/gpuemu/vulkan";
  if (access((vk + "/implicit_layer.d/gpuemu_layer.json").c_str(), R_OK) == 0) {
    size_t n = std::min<size_t>(profs.size(), 64);
    std::string icds;
    for (size_t k = 0; k < n; k++) icds += format("%s%s/icd.d/gpuemu_lvp_%02zu.json", k ? ":" : "", vk.c_str(), k);
    if (profs.size() > 64) fprintf(stderr, "gpuemu : Vulkan limité à 64 GPU émulés\n");
    env.push_back({"VK_ADD_IMPLICIT_LAYER_PATH", prepend(vk + "/implicit_layer.d", "VK_ADD_IMPLICIT_LAYER_PATH")});
    env.push_back({"VK_ADD_DRIVER_FILES", icds});
    env.push_back({"VK_LOADER_DRIVERS_SELECT", "*gpuemu_lvp_*"});
    // Un manifeste unique imposé court-circuite les couches dans certains chargeurs (ncnn/simplevk)
    env.push_back({"VK_DRIVER_FILES", kUnset});
    env.push_back({"VK_ICD_FILENAMES", kUnset});
  }
  if (!o.no_preload) {
    std::string pre = root + "/lib/gpuemu/libgpuemu_preload.so";
    std::string cur = env_str("LD_PRELOAD");
    if (cur.find("libgpuemu_preload.so") == std::string::npos) env.push_back({"LD_PRELOAD", cur.empty() ? pre : pre + ":" + cur});
  }
  return true;
}

void apply_env(const std::vector<std::pair<std::string, std::string>>& env) {
  for (auto& kv : env) {
    if (kv.second == kUnset) unsetenv(kv.first.c_str());
    else setenv(kv.first.c_str(), kv.second.c_str(), 1);
  }
  // Pré-génère le faux arbre sysfs (sinon chaque processus le fait à la demande)
  std::string dir, err;
  if (!fakefs::ensure_tree(&dir, &err) && !err.empty()) GE_DEBUG("cli", "arbre sysfs : %s", err.c_str());
}

void print_banner(const std::string& spec) {
  std::vector<const GpuProfile*> profs;
  parse_gpu_spec(spec, profs, nullptr);
  fprintf(stderr, "%s[gpuemu]%s GPU émulé(s) :", G(), N());
  for (size_t i = 0; i < profs.size(); i++) fprintf(stderr, "%s %s", i ? "," : "", profs[i]->name.c_str());
  fprintf(stderr, "\n");
}

int cmd_run(int argc, char** argv) {
  EnvOpts o;
  int i = parse_env_opts(argc, argv, o, true);
  if (i < 0) return 2;
  if (i >= argc) {
    fprintf(stderr, "usage : gpuemu run [--gpu SPEC] [--threads N] [--toolkit] [--] commande [args...]\n");
    return 2;
  }
  std::vector<std::pair<std::string, std::string>> env;
  if (!build_env(o, env)) return 1;
  apply_env(env);
  if (env_long("GPUEMU_QUIET", 0) == 0 && is_tty()) print_banner(env_str("GPUEMU_GPUS"));
  execvp(argv[i], argv + i);
  fprintf(stderr, "gpuemu : impossible d'exécuter « %s » : %s\n", argv[i], strerror(errno));
  return 127;
}

int cmd_shell(int argc, char** argv) {
  EnvOpts o;
  int i = parse_env_opts(argc, argv, o, false);
  if (i < 0) return 2;
  std::vector<std::pair<std::string, std::string>> env;
  if (!build_env(o, env)) return 1;
  apply_env(env);
  print_banner(env_str("GPUEMU_GPUS"));
  fprintf(stderr, "%s[gpuemu]%s shell émulé : tapez « exit » pour revenir au système réel.\n", G(), N());
  std::string sh = env_str("SHELL", "/bin/bash");
  std::string base = sh.substr(sh.rfind('/') + 1);
  if (base == "bash") {
    // Invite modifiée : on passe par un fichier rc temporaire qui charge ~/.bashrc
    std::string rc = format("%s/gpuemu-bashrc-%d", env_str("XDG_RUNTIME_DIR", "/tmp").c_str(), (int)getpid());
    std::string body = "[ -f ~/.bashrc ] && . ~/.bashrc\nPS1=\"(gpuemu) $PS1\"\nrm -f '" + rc + "'\n";
    write_file(rc, body);
    execlp(sh.c_str(), sh.c_str(), "--rcfile", rc.c_str(), "-i", (char*)nullptr);
  }
  setenv("GPUEMU_PROMPT", "(gpuemu) ", 1);
  execlp(sh.c_str(), sh.c_str(), (char*)nullptr);
  fprintf(stderr, "gpuemu : impossible de lancer %s : %s\n", sh.c_str(), strerror(errno));
  return 127;
}

std::string shell_quote(const std::string& s) {
  std::string r = "'";
  for (char c : s) {
    if (c == '\'') r += "'\\''";
    else r += c;
  }
  return r + "'";
}

int cmd_env(int argc, char** argv) {
  EnvOpts o;
  std::string style = "sh";
  std::vector<char*> rest;
  for (int i = 0; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--fish") style = "fish";
    else if (a == "--unset") style = "unset";
    else rest.push_back(argv[i]);
  }
  if (style == "unset") {
    for (const char* v : {"GPUEMU_GPUS", "GPUEMU_ROOT", "GPUEMU_ACTIVE", "GPUEMU_THREADS", "VK_ADD_DRIVER_FILES",
                          "VK_LOADER_DRIVERS_SELECT", "VK_ADD_IMPLICIT_LAYER_PATH"})
      printf("unset %s;\n", v);
    printf("# Retirez aussi les chemins gpuemu de LD_LIBRARY_PATH, LD_PRELOAD, PYTHONPATH et PATH (ou ouvrez un nouveau shell).\n");
    return 0;
  }
  int i = parse_env_opts((int)rest.size(), rest.data(), o, false);
  if (i < 0) return 2;
  std::vector<std::pair<std::string, std::string>> env;
  if (!build_env(o, env)) return 1;
  for (auto& kv : env) {
    if (kv.second == kUnset) printf(style == "fish" ? "set -e %s;\n" : "unset %s;\n", kv.first.c_str());
    else if (style == "fish") printf("set -gx %s %s;\n", kv.first.c_str(), shell_quote(kv.second).c_str());
    else printf("export %s=%s;\n", kv.first.c_str(), shell_quote(kv.second).c_str());
  }
  return 0;
}

int cmd_enable(int argc, char** argv) {
  std::string spec;
  bool bashrc = false;
  for (int i = 0; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--bashrc") bashrc = true;
    else if (a == "--gpu" && i + 1 < argc) spec = argv[++i];
    else spec = a;
  }
  if (spec.empty()) {
    fprintf(stderr, "usage : gpuemu enable <SPEC> [--bashrc]   (ex. gpuemu enable rtx4090:2)\n");
    return 2;
  }
  std::vector<const GpuProfile*> profs;
  std::string err;
  if (!parse_gpu_spec(spec, profs, &err)) {
    fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  std::string dir = config_dir();
  std::string cmd = "mkdir -p '" + dir + "'";
  if (system(cmd.c_str()) != 0) return 1;
  std::string txt, out;
  read_file(dir + "/config", txt);
  bool replaced = false;
  size_t pos = 0;
  while (pos < txt.size()) {
    size_t e = txt.find('\n', pos);
    if (e == std::string::npos) e = txt.size();
    std::string line = txt.substr(pos, e - pos);
    pos = e + 1;
    std::string t = str_trim(line);
    if (t.rfind("gpus", 0) == 0 && t.find('=') != std::string::npos && str_trim(t.substr(0, t.find('='))) == "gpus") {
      out += "gpus=" + spec + "\n";
      replaced = true;
    } else {
      out += line + "\n";
    }
  }
  if (!replaced) out += "gpus=" + spec + "\n";
  if (!write_file(dir + "/config", out)) {
    fprintf(stderr, "écriture impossible : %s/config\n", dir.c_str());
    return 1;
  }
  printf("Émulation par défaut : %s (enregistré dans %s/config)\n", spec.c_str(), dir.c_str());
  std::string root = root_dir();
  std::string line = "[ -x '" + root + "/bin/gpuemu' ] && eval \"$('" + root + "/bin/gpuemu' env 2>/dev/null)\"  # gpuemu";
  if (bashrc) {
    std::string rcpath = home_dir() + "/.bashrc", rc;
    read_file(rcpath, rc);
    if (rc.find("# gpuemu") == std::string::npos) {
      rc += "\n" + line + "\n";
      write_file(rcpath, rc);
      printf("Ligne d'activation ajoutée à %s : chaque nouveau shell sera en mode émulé.\n", rcpath.c_str());
    } else {
      printf("%s contient déjà la ligne d'activation gpuemu.\n", rcpath.c_str());
    }
  } else {
    printf("\nPour activer dans le shell courant :   eval \"$(gpuemu env)\"\n");
    printf("Pour tous les nouveaux shells, ajoutez à ~/.bashrc (ou relancez avec --bashrc) :\n  %s\n", line.c_str());
    printf("Ou ponctuellement :                    gpuemu run <commande>   /   gpuemu shell\n");
  }
  return 0;
}

int cmd_disable(int argc, char** argv) {
  std::string path = config_dir() + "/config", txt, out;
  if (read_file(path, txt)) {
    size_t pos = 0;
    while (pos < txt.size()) {
      size_t e = txt.find('\n', pos);
      if (e == std::string::npos) e = txt.size();
      std::string line = txt.substr(pos, e - pos);
      pos = e + 1;
      std::string t = str_trim(line);
      if (t.find('=') != std::string::npos && str_trim(t.substr(0, t.find('='))) == "gpus") continue;
      out += line + "\n";
    }
    write_file(path, out);
  }
  std::string rcpath = home_dir() + "/.bashrc", rc;
  if (read_file(rcpath, rc) && rc.find("# gpuemu") != std::string::npos) {
    std::string nrc;
    size_t pos = 0;
    while (pos < rc.size()) {
      size_t e = rc.find('\n', pos);
      if (e == std::string::npos) e = rc.size();
      std::string line = rc.substr(pos, e - pos);
      pos = e + 1;
      if (line.find("# gpuemu") != std::string::npos) continue;
      nrc += line + "\n";
    }
    write_file(rcpath, nrc);
    printf("Ligne d'activation retirée de %s.\n", rcpath.c_str());
  }
  printf("Émulation par défaut désactivée. Les shells déjà ouverts restent émulés jusqu'à leur fermeture.\n");
  return 0;
}

int cmd_status(int argc, char** argv) {
  print_profile_errors();
  const EmuConfig& c = emu_config();
  bool active = env_long("GPUEMU_ACTIVE", 0) != 0;
  printf("%sgpuemu %s%s  (racine : %s)\n", B(), kVersion, N(), root_dir().c_str());
  printf("Shell courant        : %s\n", active ? "en mode émulé" : "système réel (non émulé)");
  printf("Configuration        : %s\n", c.gpus_spec.empty() ? "(aucune)" : c.gpus_spec.c_str());
  std::string cfg = config_value("gpus");
  printf("Défaut persistant    : %s\n", cfg.empty() ? "(aucun — voir « gpuemu enable »)" : cfg.c_str());
  printf("Pilotes émulés       : NVIDIA %s (CUDA %d.%d), ROCm %s, Intel %s\n", c.nvidia_driver_version.c_str(),
         c.cuda_driver_version / 1000, (c.cuda_driver_version % 1000) / 10, c.rocm_version.c_str(), c.intel_driver_version.c_str());
  printf("Threads CPU          : %s\n", c.worker_threads > 0 ? std::to_string(c.worker_threads).c_str()
                                                            : format("automatique (%ld)", sysconf(_SC_NPROCESSORS_ONLN)).c_str());
  for (auto& e : c.errors) printf("%sErreur%s               : %s\n", Y(), N(), e.c_str());
  auto& devs = emu_devices();
  if (!devs.empty()) {
    printf("\n%s%-4s %-36s %-14s %-42s%s\n", B(), "#", "GPU", "PCI", "UUID", N());
    for (auto& d : devs)
      printf("%-4d %-36s %-14s %-42s\n", d.index, d.profile->name.c_str(), d.pci_bus_id.c_str(), d.uuid_str.c_str());
    std::string dir, err;
    if (fakefs::ensure_tree(&dir, &err)) printf("\nArbre sysfs émulé   : %s\n", dir.c_str());
  }
  auto procs = shm::list_processes();
  if (!procs.empty()) {
    printf("\n%sProcessus utilisant des GPU émulés%s\n", B(), N());
    for (auto& p : procs)
      printf("  pid %-8d GPU %-3d %8.1f Mio  %s\n", p.pid, p.device, p.mem_used / 1048576.0, p.name.c_str());
  }
  return 0;
}

void usage() {
  printf("%sgpuemu %s%s — émulateur de GPU NVIDIA / AMD / Intel (calcul exécuté sur le CPU)\n\n", B(), kVersion, N());
  printf("Usage :\n");
  printf("  gpuemu list [--vendor nvidia|amd|intel]   liste des modèles disponibles\n");
  printf("  gpuemu info <modèle>                      caractéristiques détaillées\n");
  printf("  gpuemu run [--gpu SPEC] -- <cmd> [args]   lance une commande avec les GPU émulés\n");
  printf("  gpuemu shell [--gpu SPEC]                 ouvre un shell en mode émulé\n");
  printf("  gpuemu env [--gpu SPEC] [--fish]          variables à évaluer : eval \"$(gpuemu env --gpu rtx4090)\"\n");
  printf("  gpuemu enable <SPEC> [--bashrc]           active l'émulation par défaut\n");
  printf("  gpuemu disable                            désactive l'émulation par défaut\n");
  printf("  gpuemu status                             état, appareils et processus\n\n");
  printf("SPEC : un ou plusieurs modèles séparés par des virgules, « :N » pour N exemplaires.\n");
  printf("       ex. rtx4090    a100-80gb:8    rtx4090,mi300x,arc-a770\n\n");
  printf("Options de run/shell/env :\n");
  printf("  --threads N    nombre de threads CPU utilisés pour exécuter les noyaux\n");
  printf("  --toolkit      expose aussi la boîte à outils CUDA de gpuemu (nvcc, CUDA_HOME)\n");
  printf("  --no-sysfs     n'injecte pas la bibliothèque de simulation sysfs/procfs (LD_PRELOAD)\n");
  printf("  --show-host-gpus  laisse visibles les vrais GPU (nœuds /dev/dri/renderD*, fiches PCI) ;\n");
  printf("                 par défaut seuls les GPU émulés apparaissent (les nœuds d'affichage cardN restent)\n");
  printf("  --log NIVEAU   journalisation : error, warn, info, debug, trace\n\n");
  printf("Compilation : gpuemu-cc (CUDA, compatible nvcc), gpuemu-hipcc (HIP). OpenCL : à l'exécution.\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    usage();
    return 0;
  }
  std::string cmd = argv[1];
  int n = argc - 2;
  char** rest = argv + 2;
  if (cmd == "list" || cmd == "ls") return cmd_list(n, rest);
  if (cmd == "info" || cmd == "show") return cmd_info(n, rest);
  if (cmd == "run" || cmd == "exec") return cmd_run(n, rest);
  if (cmd == "shell" || cmd == "sh") return cmd_shell(n, rest);
  if (cmd == "env") return cmd_env(n, rest);
  if (cmd == "enable" || cmd == "activate") return cmd_enable(n, rest);
  if (cmd == "disable" || cmd == "deactivate") return cmd_disable(n, rest);
  if (cmd == "status") return cmd_status(n, rest);
  if (cmd == "version" || cmd == "--version") {
    printf("gpuemu %s\n", kVersion);
    return 0;
  }
  if (cmd == "help" || cmd == "-h" || cmd == "--help") {
    usage();
    return 0;
  }
  fprintf(stderr, "commande inconnue : %s (gpuemu help)\n", cmd.c_str());
  return 2;
}
