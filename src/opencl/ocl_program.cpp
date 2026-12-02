// gpuemu — OpenCL : programmes (compilation OpenCL C -> PTX avec clang)
//
// Chaîne de compilation (par appareil) :
//   1. clang -x cl ... -emit-llvm -S  : OpenCL C -> IR LLVM (métadonnées des noyaux)
//   2. [llvm-link]                     : édition de liens (clLinkProgram)
//   3. clang -S (cible nvptx64)        : IR -> PTX
//   4. gpuemu::ptx::load_ptx           : chargement dans le moteur
//
// Les binaires renvoyés (CL_PROGRAM_BINARIES) sont le PTX annoté (exécutable)
// ou l'IR LLVM précédé d'un en-tête gpuemu (objet compilé / bibliothèque).
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <sstream>

#include "ocl_internal.h"

extern char** environ;

using namespace gpuemu;
using namespace gpuemu::ocl;

namespace gpuemu::ocl {

namespace {

const char* kObjMagic = "\x7fGPUEMU-OCL-IR\n";

// ---------------------------------------------------------------------------
// Chaîne d'outils
// ---------------------------------------------------------------------------
struct Toolchain {
  std::string clang;
  std::string llvm_link;
  std::string header_dir;  // contient gpuemu_opencl.h
  std::string error;
};

bool is_exec(const std::string& p) { return !p.empty() && access(p.c_str(), X_OK) == 0; }
bool is_file(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string find_in_path(const std::string& name) {
  if (name.find('/') != std::string::npos) return is_exec(name) ? name : "";
  std::string path = env_str("PATH", "/usr/local/bin:/usr/bin:/bin");
  size_t pos = 0;
  while (pos <= path.size()) {
    size_t e = path.find(':', pos);
    if (e == std::string::npos) e = path.size();
    std::string dir = path.substr(pos, e - pos);
    if (dir.empty()) dir = ".";
    std::string cand = dir + "/" + name;
    if (is_exec(cand)) return cand;
    pos = e + 1;
  }
  return "";
}

std::string dir_of(const std::string& p) {
  size_t s = p.rfind('/');
  return s == std::string::npos ? "." : p.substr(0, s);
}

std::string real_path(const std::string& p) {
  char buf[PATH_MAX];
  if (realpath(p.c_str(), buf)) return buf;
  return p;
}

Toolchain* detect_toolchain() {
  auto* t = new Toolchain();
  std::string c = env_str("GPUEMU_CLANG");
  if (!c.empty()) {
    t->clang = find_in_path(c);
    if (t->clang.empty()) t->error = "GPUEMU_CLANG=" + c + " : exécutable introuvable";
  } else {
    for (const char* n : {"clang-22", "clang++-22", "clang"}) {
      t->clang = find_in_path(n);
      if (!t->clang.empty()) break;
    }
    if (t->clang.empty() && is_exec("/usr/lib/llvm-22/bin/clang")) t->clang = "/usr/lib/llvm-22/bin/clang";
    if (t->clang.empty())
      t->error = "compilateur OpenCL C introuvable : installez clang-22 (cibles nvptx) ou définissez GPUEMU_CLANG";
  }
  if (!t->clang.empty()) {
    std::string d = dir_of(real_path(t->clang));
    if (is_exec(d + "/llvm-link")) t->llvm_link = d + "/llvm-link";
  }
  if (t->llvm_link.empty())
    for (const char* n : {"llvm-link-22", "llvm-link"}) {
      t->llvm_link = find_in_path(n);
      if (!t->llvm_link.empty()) break;
    }

  // En-tête des fonctions intégrées
  std::vector<std::string> cands;
  std::string e = env_str("GPUEMU_OPENCL_INCLUDE");
  if (!e.empty()) cands.push_back(e);
  Dl_info info;
  if (dladdr((void*)&detect_toolchain, &info) && info.dli_fname) {
    std::string lib = real_path(info.dli_fname);
    cands.push_back(dir_of(lib) + "/../../../share/gpuemu/opencl");
  }
  std::string root = env_str("GPUEMU_ROOT");
  if (!root.empty()) cands.push_back(root + "/share/gpuemu/opencl");
#ifdef GPUEMU_OPENCL_SOURCE_HEADER_DIR
  cands.push_back(GPUEMU_OPENCL_SOURCE_HEADER_DIR);
#endif
  for (auto& d : cands)
    if (is_file(d + "/gpuemu_opencl.h")) {
      t->header_dir = real_path(d);
      break;
    }
  if (t->header_dir.empty() && t->error.empty())
    t->error = "en-tête gpuemu_opencl.h introuvable (share/gpuemu/opencl) : définissez GPUEMU_ROOT";
  return t;
}

const Toolchain& toolchain() {
  static Toolchain* t = detect_toolchain();
  return *t;
}

// ---------------------------------------------------------------------------
// Exécution d'un processus (sortie standard + erreur capturées)
// ---------------------------------------------------------------------------
int run_process(const std::vector<std::string>& args, const std::string& cwd, std::string& out) {
  int fds[2];
  if (pipe2(fds, O_CLOEXEC) != 0) {
    out += "gpuemu: pipe() a échoué\n";
    return -1;
  }
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
  posix_spawn_file_actions_adddup2(&fa, fds[1], 2);
  if (!cwd.empty()) posix_spawn_file_actions_addchdir_np(&fa, cwd.c_str());
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back((char*)a.c_str());
  argv.push_back(nullptr);
  // Environnement : sans LD_PRELOAD (bibliothèque d'interception de gpuemu)
  std::vector<char*> envp;
  for (char** e = environ; e && *e; e++)
    if (strncmp(*e, "LD_PRELOAD=", 11) != 0) envp.push_back(*e);
  envp.push_back(nullptr);
  pid_t pid;
  int rc = posix_spawn(&pid, args[0].c_str(), &fa, nullptr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&fa);
  close(fds[1]);
  if (rc != 0) {
    close(fds[0]);
    out += "gpuemu: impossible de lancer " + args[0] + " : " + strerror(rc) + "\n";
    return -1;
  }
  char buf[4096];
  while (true) {
    ssize_t n = read(fds[0], buf, sizeof buf);
    if (n > 0) out.append(buf, (size_t)n);
    else if (n < 0 && errno == EINTR) continue;
    else break;
  }
  close(fds[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) return 0;  // SIGCHLD ignoré : on se fie aux fichiers produits
  }
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  return 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
}

struct TempDir {
  std::string path;
  TempDir() {
    std::string base = env_str("TMPDIR", "/tmp");
    std::string tmpl = base + "/gpuemu-ocl-XXXXXX";
    std::vector<char> b(tmpl.begin(), tmpl.end());
    b.push_back(0);
    if (mkdtemp(b.data())) path = b.data();
  }
  ~TempDir() {
    if (path.empty() || env_long("GPUEMU_OCL_KEEP_TEMPS", 0)) return;
    remove_tree(path);
  }
  static void remove_tree(const std::string& p) {
    std::vector<std::string> stack = {p};
    // Arborescence peu profonde : fichiers + sous-dossiers d'en-têtes éventuels
    std::vector<std::string> dirs;
    while (!stack.empty()) {
      std::string d = stack.back();
      stack.pop_back();
      dirs.push_back(d);
      if (DIR* dh = opendir(d.c_str())) {
        while (dirent* de = readdir(dh)) {
          std::string n = de->d_name;
          if (n == "." || n == "..") continue;
          std::string full = d + "/" + n;
          struct stat st;
          if (lstat(full.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) stack.push_back(full);
          else unlink(full.c_str());
        }
        closedir(dh);
      }
    }
    for (auto it = dirs.rbegin(); it != dirs.rend(); ++it) rmdir(it->c_str());
  }
};

bool write_text(const std::string& path, const std::string& data) { return write_file(path, data); }

// ---------------------------------------------------------------------------
// Options de compilation
// ---------------------------------------------------------------------------
struct BuildOpts {
  std::vector<std::string> user_args;  // options de langage transmises à clang (-cl-*, -W*)
  std::vector<std::string> pp_args;    // options du préprocesseur (-D, -U, -I)
  std::string cl_std = "CL1.2";
  int cl_std_num = 120;
  bool cxx = false;
  std::string opt = "-O2";
  bool kernel_arg_info = false;
  bool uniform_wg = false;
  bool fast_math = false;
  bool create_library = false;
  bool debug = false;
  std::string notes;  // avertissements à ajouter au journal
};

bool tokenize(const std::string& s, std::vector<std::string>& out) {
  std::string cur;
  bool in = false, has = false;
  char q = 0;
  for (size_t i = 0; i < s.size(); i++) {
    char c = s[i];
    if (q) {
      if (c == q) q = 0;
      else if (c == '\\' && q == '"' && i + 1 < s.size() && (s[i + 1] == '"' || s[i + 1] == '\\')) cur += s[++i];
      else cur += c;
      continue;
    }
    if (c == '"' || c == '\'') {
      q = c;
      in = has = true;
      continue;
    }
    if (c == '\\' && i + 1 < s.size()) {
      cur += s[++i];
      in = has = true;
      continue;
    }
    if (isspace((unsigned char)c)) {
      if (in) out.push_back(cur);
      cur.clear();
      in = has = false;
      continue;
    }
    cur += c;
    in = true;
  }
  if (q) return false;
  if (in || has) out.push_back(cur);
  return true;
}

cl_int parse_options(const char* options, BuildOpts& o, bool link) {
  std::vector<std::string> t;
  if (options && !tokenize(options, t)) return CL_INVALID_BUILD_OPTIONS;
  for (size_t i = 0; i < t.size(); i++) {
    const std::string& a = t[i];
    auto need_arg = [&](std::string& v) -> bool {
      if (i + 1 >= t.size()) return false;
      v = t[++i];
      return true;
    };
    if (a == "-D" || a == "-I" || a == "-U") {
      std::string v;
      if (!need_arg(v)) return CL_INVALID_BUILD_OPTIONS;
      if (a == "-I" && !v.empty() && v[0] != '/') {
        char cwd[PATH_MAX];
        if (getcwd(cwd, sizeof cwd)) v = std::string(cwd) + "/" + v;
      }
      o.pp_args.push_back(a + v);
    } else if (a.rfind("-D", 0) == 0 || a.rfind("-U", 0) == 0) {
      o.pp_args.push_back(a);
    } else if (a.rfind("-I", 0) == 0) {
      std::string v = a.substr(2);
      if (!v.empty() && v[0] != '/') {
        char cwd[PATH_MAX];
        if (getcwd(cwd, sizeof cwd)) v = std::string(cwd) + "/" + v;
      }
      o.pp_args.push_back("-I" + v);
    } else if (a.rfind("-cl-std=", 0) == 0) {
      std::string v = str_lower(a.substr(8));
      if (v == "cl1.0") o.cl_std_num = 100;
      else if (v == "cl1.1") o.cl_std_num = 110;
      else if (v == "cl1.2") o.cl_std_num = 120;
      else if (v == "cl2.0") o.cl_std_num = 200;
      else if (v == "cl3.0") o.cl_std_num = 300;
      else if (v == "clc++" || v == "clc++1.0") {
        o.cl_std_num = 200;
        o.cxx = true;
      } else if (v == "clc++2021") {
        o.cl_std_num = 300;
        o.cxx = true;
      } else
        return CL_INVALID_BUILD_OPTIONS;
      o.cl_std = a.substr(8);
    } else if (a == "-cl-opt-disable") {
      o.opt = "-O0";
    } else if (a == "-O0" || a == "-O1" || a == "-O2" || a == "-O3" || a == "-Os" || a == "-O") {
      o.opt = a == "-O" ? "-O2" : a;
    } else if (a == "-cl-kernel-arg-info") {
      o.kernel_arg_info = true;
    } else if (a == "-cl-uniform-work-group-size") {
      o.uniform_wg = true;
      o.user_args.push_back(a);
    } else if (a == "-cl-fast-relaxed-math") {
      o.fast_math = true;
      o.user_args.push_back(a);
    } else if (a == "-cl-single-precision-constant" || a == "-cl-denorms-are-zero" ||
               a == "-cl-fp32-correctly-rounded-divide-sqrt" || a == "-cl-mad-enable" || a == "-cl-no-signed-zeros" ||
               a == "-cl-unsafe-math-optimizations" || a == "-cl-finite-math-only" || a == "-cl-no-subgroup-ifp" ||
               a == "-cl-strict-aliasing") {
      if (a != "-cl-strict-aliasing") o.user_args.push_back(a);
    } else if (a == "-w" || a == "-Werror" || (a.rfind("-W", 0) == 0 && a.size() > 2)) {
      o.user_args.push_back(a);
    } else if (a == "-g" || (a.rfind("-g", 0) == 0 && a.size() <= 4)) {
      o.debug = true;  // informations de débogage ignorées (PTX sans DWARF)
    } else if (a == "-create-library") {
      if (!link) return CL_INVALID_BUILD_OPTIONS;
      o.create_library = true;
    } else if (a == "-enable-link-options") {
      if (!link) return CL_INVALID_BUILD_OPTIONS;
    } else if (a.rfind("-cl-nv-", 0) == 0 || a.rfind("-nv-", 0) == 0 || a.rfind("-cl-intel-", 0) == 0 ||
               a.rfind("-fbin-", 0) == 0 || a.rfind("-fno-bin-", 0) == 0 || a.rfind("-cl-amd-", 0) == 0 ||
               a == "-cl-no-signed-zeros" || a.rfind("-ze-", 0) == 0 || a == "-save-temps" ||
               a.rfind("-save-temps=", 0) == 0 || a == "-cl-ext=+all" || a.rfind("-cl-ext=", 0) == 0) {
      o.notes += "gpuemu: option « " + a + " » ignorée\n";
      if ((a == "-cl-nv-maxrregcount" || a == "-cl-nv-arch" || a == "-cl-nv-opt-level") && i + 1 < t.size()) i++;
    } else if (a == "-mllvm") {
      std::string v;
      if (!need_arg(v)) return CL_INVALID_BUILD_OPTIONS;
      o.notes += "gpuemu: option « -mllvm " + v + " » ignorée\n";
    } else if (a.rfind("-cl-", 0) == 0) {
      return CL_INVALID_BUILD_OPTIONS;  // option standard inconnue
    } else if (a == "-x") {
      std::string v;
      if (!need_arg(v)) return CL_INVALID_BUILD_OPTIONS;
      if (v == "clc++") o.cxx = true;
      else if (v != "cl") return CL_INVALID_BUILD_OPTIONS;
    } else if (!a.empty()) {
      o.notes += "gpuemu: option « " + a + " » inconnue, ignorée\n";
    }
  }
  return CL_SUCCESS;
}

// Extensions connues de clang (transmises via -cl-ext)
const char* const kClangExts[] = {
    "cl_khr_byte_addressable_store",   "cl_khr_fp16",
    "cl_khr_global_int32_base_atomics", "cl_khr_global_int32_extended_atomics",
    "cl_khr_local_int32_base_atomics", "cl_khr_local_int32_extended_atomics",
    "cl_khr_int64_base_atomics",       "cl_khr_int64_extended_atomics",
    "cl_khr_subgroups",                "cl_intel_subgroups",
    "cl_intel_subgroups_short",        "cl_khr_subgroup_shuffle",
    "cl_khr_subgroup_shuffle_relative", "cl_khr_subgroup_ballot",
    "cl_khr_subgroup_non_uniform_vote", "cl_khr_subgroup_extended_types",
    "cl_ext_float_atomics",
};

// Arguments « de base » : tout ce qui détermine le contenu de l'en-tête des
// fonctions intégrées (cible, version, extensions, macros de l'appareil,
// options de langage). Sert aussi de clé à l'en-tête précompilé.
std::vector<std::string> device_base_args(cl_device_id d, const BuildOpts& o, bool object) {
  const Toolchain& tc = toolchain();
  std::vector<std::string> a;
  a.push_back(o.cxx ? "-xclcpp" : "-xcl");
  a.push_back("-cl-std=" + o.cl_std);
  a.push_back("-target");
  a.push_back("nvptx64-nvidia-cuda");
  a.push_back("-march=" + d->ptx_arch);
  a.push_back("-Xclang");
  a.push_back("-target-feature");
  a.push_back("-Xclang");
  a.push_back("+ptx" + std::to_string(d->ptx_isa));
  a.push_back("-cl-no-stdinc");
  a.push_back("-fno-color-diagnostics");
  a.push_back("-I" + tc.header_dir);
  if (!o.fast_math) a.push_back("-cl-fp32-correctly-rounded-divide-sqrt");
  // Extensions : celles de l'appareil connues de clang + fp64 toujours actif
  // (promotion float->double des arguments de printf ; masqué par l'en-tête
  // si l'appareil ne l'annonce pas).
  std::string ext = "-cl-ext=-all,+cl_khr_fp64,+__opencl_c_fp64,+__opencl_c_int64,+cl_clang_storage_class_specifiers";
  for (auto& e : d->ext_list)
    for (const char* k : kClangExts)
      if (e == k) ext += ",+" + e;
  if (o.cl_std_num >= 300)
    for (auto& f : d->c_features) ext += ",+" + f;
  a.push_back("-Xclang");
  a.push_back(ext);
  a.push_back("-D__GPUEMU__=1");
  a.push_back("-D__OPENCL_VERSION__=" + std::to_string(device_c_version(d) >= 200 && d->vendor == Vendor::AMD ? 200 : 300));
  switch (d->vendor) {
    case Vendor::NVIDIA: a.push_back("-D__GPUEMU_VENDOR_NVIDIA__=1"); break;
    case Vendor::AMD:
      a.push_back("-D__GPUEMU_VENDOR_AMD__=1");
      a.push_back("-D__AMD__=1");
      a.push_back("-D__AMD=1");
      a.push_back("-D__GPU__=1");
      break;
    case Vendor::INTEL: a.push_back("-D__GPUEMU_VENDOR_INTEL__=1"); break;
  }
  if (!d->fp64) a.push_back("-D__GPUEMU_NO_FP64=1");
  a.push_back("-D__GPUEMU_SG_SIZE=" + std::to_string(d->sub_group_size));
  if (object) a.push_back("-D__GPUEMU_OBJECT=1");
  a.push_back(o.opt);
  if (o.kernel_arg_info) a.push_back("-cl-kernel-arg-info");
  for (auto& u : o.user_args) a.push_back(u);
  return a;
}

uint64_t fnv64(const std::string& s, uint64_t h = 1469598103934665603ull) {
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

std::string cache_dir() {
  std::string d = env_str("GPUEMU_OCL_CACHE_DIR");
  if (!d.empty()) return d;
  std::string x = env_str("XDG_CACHE_HOME");
  if (x.empty()) x = home_dir() + "/.cache";
  return x + "/gpuemu/opencl";
}

void mkdir_p(const std::string& path) {
  for (size_t p = 1; p <= path.size(); p++)
    if (p == path.size() || path[p] == '/') mkdir(path.substr(0, p).c_str(), 0755);
}

// En-tête précompilé (PCH) des fonctions intégrées, mis en cache sur disque :
// l'analyse de gpuemu_opencl.h coûte ~200 ms, la lecture du PCH ~20 ms.
// Renvoie "" si désactivé (GPUEMU_OCL_NO_PCH=1) ou en cas d'échec.
std::string get_pch(const std::vector<std::string>& base) {
  if (env_long("GPUEMU_OCL_NO_PCH", 0)) return "";
  const Toolchain& tc = toolchain();
  static std::mutex mtx;
  static std::map<uint64_t, std::string>* known = new std::map<uint64_t, std::string>();
  static std::string header_text;
  static std::string clang_id;
  std::lock_guard<std::mutex> lk(mtx);
  if (header_text.empty()) {
    read_file(tc.header_dir + "/gpuemu_opencl.h", header_text);
    struct stat st;
    std::string rc = real_path(tc.clang);
    if (stat(rc.c_str(), &st) == 0) clang_id = rc + format("|%lld|%lld", (long long)st.st_size, (long long)st.st_mtime);
  }
  std::string keytext = clang_id + "\n" + header_text + "\n";
  for (auto& a : base) keytext += a + "\x1f";
  uint64_t key = fnv64(keytext);
  auto it = known->find(key);
  if (it != known->end()) return it->second;
  std::string dir = cache_dir();
  std::string path = dir + format("/pch-%016llx.pch", (unsigned long long)key);
  if (is_file(path)) return (*known)[key] = path;
  mkdir_p(dir);
  std::string tmp = path + format(".tmp.%d", (int)getpid());
  std::vector<std::string> args = {tc.clang};
  for (auto& a : base) args.push_back(a);
  for (const char* x : {"-Wno-pragma-system-header-outside-header", "-w", "-S", "-Xclang", "-emit-pch", "-o"})
    args.push_back(x);
  args.push_back(tmp);
  args.push_back(tc.header_dir + "/gpuemu_opencl.h");
  std::string out;
  int rc = run_process(args, dir, out);
  if (rc != 0 || rename(tmp.c_str(), path.c_str()) != 0) {
    unlink(tmp.c_str());
    GE_DEBUG(OCL_COMP, "en-tête précompilé indisponible (%d) : %s", rc, out.c_str());
    return (*known)[key] = "";
  }
  return (*known)[key] = path;
}

std::vector<std::string> codegen_args(cl_device_id d, const std::string& opt) {
  return {"-target", "nvptx64-nvidia-cuda", "-march=" + d->ptx_arch, "-Xclang", "-target-feature", "-Xclang",
          "+ptx" + std::to_string(d->ptx_isa), "-fno-color-diagnostics", opt == "-O0" ? "-O0" : "-O2", "-S",
          "-Wno-override-module"};
}

// ---------------------------------------------------------------------------
// Analyse des métadonnées de l'IR (noyaux, arguments, attributs)
// ---------------------------------------------------------------------------
struct IrInfo {
  std::vector<KernelInfo> kernels;
  int cl_std = 120;
  bool uniform = false;
};

std::string ir_unescape(const std::string& s) {
  std::string r;
  for (size_t i = 0; i < s.size(); i++) {
    if (s[i] == '\\' && i + 2 < s.size() && isxdigit((unsigned char)s[i + 1]) && isxdigit((unsigned char)s[i + 2])) {
      r += (char)strtol(s.substr(i + 1, 2).c_str(), nullptr, 16);
      i += 2;
    } else if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\\') {
      r += '\\';
      i++;
    } else {
      r += s[i];
    }
  }
  return r;
}

// Éléments d'un nœud de métadonnées « !{...} »
std::vector<std::string> md_items(const std::string& body) {
  std::vector<std::string> items;
  int depth = 0;
  bool instr = false;
  std::string cur;
  for (size_t i = 0; i < body.size(); i++) {
    char c = body[i];
    if (instr) {
      cur += c;
      if (c == '"') instr = false;
      continue;
    }
    if (c == '"') {
      instr = true;
      cur += c;
      continue;
    }
    if (c == '<' || c == '{' || c == '(' || c == '[') depth++;
    if (c == '>' || c == '}' || c == ')' || c == ']') depth--;
    if (c == ',' && depth == 0) {
      items.push_back(str_trim(cur));
      cur.clear();
      continue;
    }
    cur += c;
  }
  if (!str_trim(cur).empty()) items.push_back(str_trim(cur));
  return items;
}

std::string md_str(const std::string& it) {
  if (it.size() >= 3 && it[0] == '!' && it[1] == '"') return ir_unescape(it.substr(2, it.size() - 3));
  return "";
}

long md_int(const std::string& it) {
  size_t sp = it.rfind(' ');
  return strtol(sp == std::string::npos ? it.c_str() : it.c_str() + sp + 1, nullptr, 10);
}

std::string llvm_type_to_cl(const std::string& t, bool is_signed) {
  std::string s = str_trim(t);
  int n = 1;
  if (!s.empty() && s[0] == '<') {
    n = atoi(s.c_str() + 1);
    size_t x = s.find(" x ");
    size_t end = s.rfind('>');
    if (x != std::string::npos && end != std::string::npos) s = str_trim(s.substr(x + 3, end - x - 3));
  }
  std::string base;
  if (s == "i8") base = is_signed ? "char" : "uchar";
  else if (s == "i16") base = is_signed ? "short" : "ushort";
  else if (s == "i32") base = is_signed ? "int" : "uint";
  else if (s == "i64") base = is_signed ? "long" : "ulong";
  else if (s == "half") base = "half";
  else if (s == "float") base = "float";
  else if (s == "double") base = "double";
  else base = s;
  return n > 1 ? base + std::to_string(n) : base;
}

IrInfo parse_ir(const std::string& ll) {
  IrInfo info;
  std::map<long, std::string> md;
  std::vector<std::string> defines;
  std::istringstream is(ll);
  std::string line;
  while (std::getline(is, line)) {
    if (line.rfind("define ", 0) == 0) {
      defines.push_back(line);
    } else if (line.size() > 2 && line[0] == '!' && isdigit((unsigned char)line[1])) {
      long id = strtol(line.c_str() + 1, nullptr, 10);
      size_t b = line.find("!{");
      size_t e = line.rfind('}');
      if (b != std::string::npos && e != std::string::npos && e > b) md[id] = line.substr(b + 2, e - b - 2);
    } else if (line.rfind("!opencl.ocl.version", 0) == 0) {
      // !opencl.ocl.version = !{!2} ; résolu plus bas
    }
    if (line.find("\"uniform-work-group-size\"=\"true\"") != std::string::npos) info.uniform = true;
  }
  // Version OpenCL C
  {
    size_t p = ll.find("!opencl.ocl.version = !{");
    if (p != std::string::npos) {
      size_t e = ll.find('}', p);
      std::string refs = ll.substr(p + 24, e - p - 24);
      int best = 0;
      for (auto& r : md_items(refs)) {
        if (r.size() < 2 || r[0] != '!') continue;
        auto it = md.find(strtol(r.c_str() + 1, nullptr, 10));
        if (it == md.end()) continue;
        auto v = md_items(it->second);
        if (v.size() >= 2) best = std::max(best, (int)(md_int(v[0]) * 100 + md_int(v[1]) * 10));
      }
      if (best) info.cl_std = best;
    }
  }
  for (auto& d : defines) {
    bool kernel = d.find(" ptx_kernel ") != std::string::npos || d.find("!kernel_arg_addr_space") != std::string::npos;
    if (!kernel) continue;
    size_t at = d.find('@');
    if (at == std::string::npos) continue;
    std::string name;
    if (d[at + 1] == '"') {
      size_t e = d.find('"', at + 2);
      name = ir_unescape(d.substr(at + 2, e - at - 2));
    } else {
      size_t e = at + 1;
      while (e < d.size() && (isalnum((unsigned char)d[e]) || d[e] == '_' || d[e] == '.' || d[e] == '$')) e++;
      name = d.substr(at + 1, e - at - 1);
    }
    if (name.rfind("__clang_ocl_kern_imp_", 0) == 0) continue;
    if (d.find(" ptx_kernel ") == std::string::npos) continue;
    KernelInfo k;
    k.name = name;
    auto attach = [&](const char* key) -> std::vector<std::string> {
      std::string pat = std::string("!") + key + " !";
      size_t p = d.find(pat);
      if (p == std::string::npos) return {};
      long id = strtol(d.c_str() + p + pat.size(), nullptr, 10);
      auto it = md.find(id);
      if (it == md.end()) return {};
      return md_items(it->second);
    };
    auto as = attach("kernel_arg_addr_space");
    auto acc = attach("kernel_arg_access_qual");
    auto ty = attach("kernel_arg_type");
    auto tq = attach("kernel_arg_type_qual");
    auto nm = attach("kernel_arg_name");
    k.has_arg_info = d.find("!kernel_arg_addr_space") != std::string::npos;
    k.has_arg_names = !nm.empty();
    k.args.resize(as.size());
    for (size_t i = 0; i < as.size(); i++) {
      ArgInfo& a = k.args[i];
      switch (md_int(as[i])) {
        case 1: a.addr = CL_KERNEL_ARG_ADDRESS_GLOBAL; break;
        case 2: a.addr = CL_KERNEL_ARG_ADDRESS_CONSTANT; break;
        case 3: a.addr = CL_KERNEL_ARG_ADDRESS_LOCAL; break;
        default: a.addr = CL_KERNEL_ARG_ADDRESS_PRIVATE; break;
      }
      std::string ac = i < acc.size() ? md_str(acc[i]) : "none";
      a.access = ac == "read_only"    ? CL_KERNEL_ARG_ACCESS_READ_ONLY
                 : ac == "write_only" ? CL_KERNEL_ARG_ACCESS_WRITE_ONLY
                 : ac == "read_write" ? CL_KERNEL_ARG_ACCESS_READ_WRITE
                                      : CL_KERNEL_ARG_ACCESS_NONE;
      if (i < ty.size()) a.type_name = md_str(ty[i]);
      std::string q = i < tq.size() ? md_str(tq[i]) : "";
      a.type_qual = 0;
      if (q.find("const") != std::string::npos) a.type_qual |= CL_KERNEL_ARG_TYPE_CONST;
      if (q.find("restrict") != std::string::npos) a.type_qual |= CL_KERNEL_ARG_TYPE_RESTRICT;
      if (q.find("volatile") != std::string::npos) a.type_qual |= CL_KERNEL_ARG_TYPE_VOLATILE;
      if (q.find("pipe") != std::string::npos) a.type_qual |= CL_KERNEL_ARG_TYPE_PIPE;
      if (i < nm.size()) a.name = md_str(nm[i]);
    }
    auto r = attach("reqd_work_group_size");
    for (size_t i = 0; i < 3 && i < r.size(); i++) k.reqd_wg[i] = (size_t)md_int(r[i]);
    auto h = attach("work_group_size_hint");
    for (size_t i = 0; i < 3 && i < h.size(); i++) k.wg_hint[i] = (size_t)md_int(h[i]);
    auto v = attach("vec_type_hint");
    if (v.size() >= 2) {
      std::string t = v[0];
      size_t sp = t.rfind(' ');
      if (sp != std::string::npos) t = t.substr(0, sp);  // « <4 x float> poison » -> « <4 x float> »
      k.vec_type_hint = llvm_type_to_cl(t, md_int(v[1]) != 0);
    }
    auto sg = attach("intel_reqd_sub_group_size");
    if (!sg.empty()) k.reqd_sg_size = (cl_uint)md_int(sg[0]);
    info.kernels.push_back(std::move(k));
  }
  return info;
}

// ---------------------------------------------------------------------------
// Annotations du PTX (permettent de recharger un binaire sans perte d'informations)
// ---------------------------------------------------------------------------
std::string annotate(const IrInfo& ir, const std::string& ptx) {
  std::ostringstream os;
  os << "//\n// gpuemu OpenCL : PTX généré par clang (OpenCL C " << ir.cl_std / 100 << "." << (ir.cl_std / 10) % 10
     << ")\n";
  os << "// gpuemu-opencl: cl_std=" << ir.cl_std << " uniform_wg=" << (ir.uniform ? 1 : 0) << "\n";
  for (auto& k : ir.kernels) {
    os << "// gpuemu-kernel: " << k.name << " reqd=" << k.reqd_wg[0] << "," << k.reqd_wg[1] << "," << k.reqd_wg[2]
       << " hint=" << k.wg_hint[0] << "," << k.wg_hint[1] << "," << k.wg_hint[2] << " sg=" << k.reqd_sg_size
       << " names=" << (k.has_arg_names ? 1 : 0) << " vth=" << (k.vec_type_hint.empty() ? "-" : k.vec_type_hint)
       << "\n";
    for (size_t i = 0; i < k.args.size(); i++) {
      auto& a = k.args[i];
      os << "// gpuemu-arg: " << k.name << " " << i << " " << a.addr << " " << a.access << " " << a.type_qual << " "
         << (a.name.empty() ? "-" : a.name) << " " << a.type_name << "\n";
    }
  }
  os << "//\n";
  return os.str() + ptx;
}

void parse_annotations(const std::string& ptx, DeviceBuild& b) {
  std::istringstream is(ptx);
  std::string line;
  int n = 0;
  while (std::getline(is, line) && n++ < 100000) {
    if (line.rfind("//", 0) != 0) {
      if (line.find(".version") != std::string::npos) break;
      continue;
    }
    if (line.rfind("// gpuemu-opencl:", 0) == 0) {
      int s = 120, u = 0;
      size_t p = line.find("cl_std=");
      if (p != std::string::npos) s = atoi(line.c_str() + p + 7);
      p = line.find("uniform_wg=");
      if (p != std::string::npos) u = atoi(line.c_str() + p + 11);
      b.cl_std = s;
      b.uniform_wg = s < 200 || u;
    } else if (line.rfind("// gpuemu-kernel: ", 0) == 0) {
      std::istringstream ls(line.substr(18));
      KernelInfo k;
      ls >> k.name;
      std::string tok;
      while (ls >> tok) {
        if (tok.rfind("reqd=", 0) == 0)
          sscanf(tok.c_str() + 5, "%zu,%zu,%zu", &k.reqd_wg[0], &k.reqd_wg[1], &k.reqd_wg[2]);
        else if (tok.rfind("hint=", 0) == 0)
          sscanf(tok.c_str() + 5, "%zu,%zu,%zu", &k.wg_hint[0], &k.wg_hint[1], &k.wg_hint[2]);
        else if (tok.rfind("sg=", 0) == 0)
          k.reqd_sg_size = (cl_uint)atoi(tok.c_str() + 3);
        else if (tok.rfind("names=", 0) == 0)
          k.has_arg_names = tok[6] == '1';
        else if (tok.rfind("vth=", 0) == 0 && tok != "vth=-")
          k.vec_type_hint = tok.substr(4);
      }
      k.has_arg_info = true;
      b.kernel_names.push_back(k.name);
      b.kinfo[k.name] = k;
    } else if (line.rfind("// gpuemu-arg: ", 0) == 0) {
      std::istringstream ls(line.substr(15));
      std::string kn, name;
      size_t idx;
      unsigned addr, acc;
      unsigned long long tq;
      if (!(ls >> kn >> idx >> addr >> acc >> tq >> name)) continue;
      std::string tn;
      std::getline(ls, tn);
      auto it = b.kinfo.find(kn);
      if (it == b.kinfo.end() || idx > 4096) continue;
      auto& args = it->second.args;
      if (args.size() <= idx) args.resize(idx + 1);
      args[idx].addr = addr;
      args[idx].access = acc;
      args[idx].type_qual = tq;
      args[idx].name = name == "-" ? "" : name;
      args[idx].type_name = str_trim(tn);
    }
  }
}

// printf d'OpenCL : clang produit un appel « printf(fmt, tampon d'arguments) »
// avec la convention de vprintf (CUDA) ; on le redirige vers vprintf, fourni
// nativement par le moteur.
std::string fix_printf(const std::string& ptx) {
  std::string out;
  out.reserve(ptx.size());
  size_t i = 0;
  auto is_id = [](char c) { return isalnum((unsigned char)c) || c == '_' || c == '$' || c == '.'; };
  while (i < ptx.size()) {
    size_t p = ptx.find("printf", i);
    if (p == std::string::npos) {
      out.append(ptx, i, std::string::npos);
      break;
    }
    bool left = p == 0 || !is_id(ptx[p - 1]);
    bool right = p + 6 >= ptx.size() || !is_id(ptx[p + 6]);
    out.append(ptx, i, p - i);
    if (left && right) out += "vprintf";
    else out += "printf";
    i = p + 6;
  }
  return out;
}

size_t ptx_global_bytes(const std::string& ptx) {
  size_t total = 0;
  std::istringstream is(ptx);
  std::string line;
  int depth = 0;
  while (std::getline(is, line)) {
    for (char c : line) {
      if (c == '{') depth++;
      if (c == '}') depth--;
    }
    if (depth != 0) continue;
    std::string l = str_trim(line);
    if (l.rfind(".visible .global", 0) != 0 && l.rfind(".global", 0) != 0) continue;
    // .global .align 4 .b8 nom[16] ;  /  .global .u32 nom;
    size_t elem = 4;
    for (auto [k, s] : std::initializer_list<std::pair<const char*, size_t>>{
             {".b8", 1}, {".u8", 1}, {".s8", 1}, {".b16", 2}, {".u16", 2}, {".s16", 2}, {".f16", 2},
             {".b32", 4}, {".u32", 4}, {".s32", 4}, {".f32", 4}, {".b64", 8}, {".u64", 8}, {".s64", 8}, {".f64", 8}})
      if (l.find(std::string(k) + " ") != std::string::npos) elem = s;
    size_t lb = l.find('['), rb = l.find(']');
    size_t cnt = 1;
    if (lb != std::string::npos && rb != std::string::npos && rb > lb + 1) cnt = strtoull(l.c_str() + lb + 1, nullptr, 10);
    total += elem * cnt;
  }
  return total;
}

// ---------------------------------------------------------------------------
// Compilation proprement dite
// ---------------------------------------------------------------------------
struct CompileResult {
  bool ok = false;
  std::string log;
  std::string ir;   // texte IR
};

// OpenCL C -> IR (dans `dir`). `headers` : (nom d'inclusion, source) pour clCompileProgram.
CompileResult compile_to_ir(cl_device_id d, const BuildOpts& o, const std::string& source, bool object,
                            const std::vector<std::pair<std::string, std::string>>& headers) {
  CompileResult r;
  const Toolchain& tc = toolchain();
  if (!tc.error.empty()) {
    r.log = "gpuemu: " + tc.error + "\n";
    return r;
  }
  TempDir tmp;
  if (tmp.path.empty()) {
    r.log = "gpuemu: impossible de créer un dossier temporaire\n";
    return r;
  }
  for (auto& h : headers) {
    std::string p = tmp.path + "/inc/" + h.first;
    // création des sous-dossiers
    for (size_t s = tmp.path.size() + 1; (s = p.find('/', s + 1)) != std::string::npos;) mkdir(p.substr(0, s).c_str(), 0700);
    write_text(p, h.second);
  }
  std::string src = "<kernel>";
  write_text(tmp.path + "/" + src, source);
  std::vector<std::string> base = device_base_args(d, o, object);
  std::string pch = get_pch(base);
  auto make_args = [&](bool use_pch) {
    std::vector<std::string> args = {tc.clang};
    for (auto& a : base) args.push_back(a);
    if (use_pch) {
      args.push_back("-include-pch");
      args.push_back(pch);
    } else {
      args.push_back("-include");
      args.push_back(tc.header_dir + "/gpuemu_opencl.h");
    }
    for (auto& a : o.pp_args) args.push_back(a);
    if (!headers.empty()) args.push_back("-I" + tmp.path + "/inc");
    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof cwd)) args.push_back(std::string("-I") + cwd);
    args.push_back("-emit-llvm");
    args.push_back("-S");
    args.push_back("-o");
    args.push_back(tmp.path + "/out.ll");
    args.push_back(src);
    return args;
  };
  std::vector<std::string> args = make_args(!pch.empty());
  std::string out;
  int rc = run_process(args, tmp.path, out);
  if (rc != 0 && !pch.empty() && (out.find("precompiled") != std::string::npos || out.find("PCH") != std::string::npos)) {
    // PCH incompatible avec les options de l'utilisateur (-U, etc.) : sans PCH
    out.clear();
    args = make_args(false);
    rc = run_process(args, tmp.path, out);
  }
  r.log = o.notes + out;
  if (rc != 0 || !read_file(tmp.path + "/out.ll", r.ir)) {
    if (r.log.empty()) r.log = "gpuemu: échec de clang (code " + std::to_string(rc) + ")\n";
    if (env_long("GPUEMU_OCL_VERBOSE", 0)) {
      std::string cmd;
      for (auto& a : args) cmd += a + " ";
      r.log += "commande : " + cmd + "\n";
    }
    return r;
  }
  r.ok = true;
  return r;
}

// IR (une ou plusieurs unités) -> PTX
bool ir_to_ptx(cl_device_id d, const std::vector<std::string>& irs, const std::string& opt, bool link_runtime,
               int cl_std, std::string& ptx, std::string& linked_ir, std::string& log) {
  const Toolchain& tc = toolchain();
  if (!tc.error.empty()) {
    log += "gpuemu: " + tc.error + "\n";
    return false;
  }
  TempDir tmp;
  if (tmp.path.empty()) {
    log += "gpuemu: impossible de créer un dossier temporaire\n";
    return false;
  }
  std::vector<std::string> inputs;
  for (size_t i = 0; i < irs.size(); i++) {
    std::string p = tmp.path + "/in" + std::to_string(i) + ".ll";
    write_text(p, irs[i]);
    inputs.push_back(p);
  }
  if (link_runtime) {
    // Unité « runtime » : variable __gpuemu_ndr + déclarations PTX globales
    BuildOpts ro;
    ro.cl_std = cl_std >= 300 ? "CL3.0" : cl_std >= 200 ? "CL2.0" : "CL1.2";
    ro.cl_std_num = cl_std;
    CompileResult rt = compile_to_ir(d, ro, "/* gpuemu runtime */\n", false, {});
    if (!rt.ok) {
      log += rt.log;
      return false;
    }
    std::string p = tmp.path + "/runtime.ll";
    write_text(p, rt.ir);
    inputs.push_back(p);
  }
  std::string input = inputs[0];
  if (inputs.size() > 1) {
    if (tc.llvm_link.empty()) {
      log += "gpuemu: llvm-link introuvable : édition de liens impossible\n";
      return false;
    }
    std::vector<std::string> args = {tc.llvm_link, "-S", "-o", tmp.path + "/linked.ll"};
    for (auto& i : inputs) args.push_back(i);
    std::string out;
    int rc = run_process(args, tmp.path, out);
    log += out;
    if (rc != 0) return false;
    input = tmp.path + "/linked.ll";
  }
  read_file(input, linked_ir);
  std::vector<std::string> args = {tc.clang};
  for (auto& a : codegen_args(d, opt)) args.push_back(a);
  args.push_back("-o");
  args.push_back(tmp.path + "/out.ptx");
  args.push_back(input);
  std::string out;
  int rc = run_process(args, tmp.path, out);
  log += out;
  if (rc != 0 || !read_file(tmp.path + "/out.ptx", ptx)) return false;
  ptx = fix_printf(ptx);
  return true;
}

// Charge le PTX dans le moteur et remplit la construction.
bool load_module(cl_device_id d, DeviceBuild& b) {
  std::string err;
  auto mod = ptx::load_ptx(b.ptx, &err);
  if (!mod) {
    b.log += "gpuemu: le moteur PTX a refusé le module : " + err + "\n";
    return false;
  }
  b.module = mod;
  // Noyaux absents des annotations (PTX externe) : informations déduites de la signature
  for (auto& n : ptx::module_kernel_names(*mod)) {
    if (b.kinfo.count(n)) continue;
    KernelInfo k;
    k.name = n;
    if (const ptx::Kernel* kk = ptx::module_get_kernel(*mod, n)) {
      for (auto& p : ptx::kernel_desc(*kk).params) {
        ArgInfo a;
        switch (p.ptr_space) {
          case ptx::StateSpace::Global: a.addr = CL_KERNEL_ARG_ADDRESS_GLOBAL; break;
          case ptx::StateSpace::Shared: a.addr = CL_KERNEL_ARG_ADDRESS_LOCAL; break;
          case ptx::StateSpace::Const: a.addr = CL_KERNEL_ARG_ADDRESS_CONSTANT; break;
          default: a.addr = p.is_pointer ? CL_KERNEL_ARG_ADDRESS_GLOBAL : CL_KERNEL_ARG_ADDRESS_PRIVATE; break;
        }
        k.args.push_back(a);
      }
    }
    b.kernel_names.push_back(n);
    b.kinfo[n] = k;
  }
  // Noyaux annotés mais absents du module : retirés
  std::vector<std::string> names;
  for (auto& n : b.kernel_names)
    if (ptx::module_get_kernel(*mod, n)) names.push_back(n);
  b.kernel_names = names;
  void* p = nullptr;
  size_t sz = 0;
  if (ptx::module_get_global(*mod, "__gpuemu_ndr", &p, &sz)) {
    b.ndr = p;
    b.ndr_size = sz;
  }
  size_t cnt = 0;
  for (size_t pos = 0; (pos = b.ptx.find("__gpuemu_dynsmem", pos)) != std::string::npos; pos++) cnt++;
  b.uses_wg_scratch = cnt > 1;
  b.global_var_bytes = ptx_global_bytes(b.ptx);
  b.bin_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
  b.status = CL_BUILD_SUCCESS;
  return true;
}

void finish_executable(cl_device_id d, DeviceBuild& b, const IrInfo& ir, const std::string& ptx) {
  b.ptx = annotate(ir, ptx);
  b.cl_std = ir.cl_std;
  b.uniform_wg = ir.cl_std < 200 || ir.uniform;
  b.kinfo.clear();
  b.kernel_names.clear();
  for (auto& k : ir.kernels) {
    b.kernel_names.push_back(k.name);
    b.kinfo[k.name] = k;
  }
}

// Construction complète depuis la source
void build_from_source(cl_program prog, cl_device_id d, const BuildOpts& o, const char* options, DeviceBuild& b) {
  b = DeviceBuild();
  b.options = options ? options : "";
  b.status = CL_BUILD_IN_PROGRESS;
  CompileResult cr = compile_to_ir(d, o, prog->source, false, {});
  b.log = cr.log;
  if (!cr.ok) {
    b.status = CL_BUILD_ERROR;
    return;
  }
  IrInfo ir = parse_ir(cr.ir);
  if (o.uniform_wg) ir.uniform = true;
  std::string ptx, linked;
  if (!ir_to_ptx(d, {cr.ir}, o.opt, false, ir.cl_std, ptx, linked, b.log)) {
    b.status = CL_BUILD_ERROR;
    return;
  }
  finish_executable(d, b, ir, ptx);
  if (!load_module(d, b)) {
    b.status = CL_BUILD_ERROR;
    b.module.reset();
    return;
  }
  if (env_long("GPUEMU_OCL_DUMP_PTX", 0)) fprintf(stderr, "%s\n", b.ptx.c_str());
}

std::string make_object_blob(const DeviceBuild& b) {
  return std::string(kObjMagic) + "type=" + std::to_string(b.bin_type) + "\n" + b.ir;
}

bool is_object_blob(const std::string& s) { return s.rfind(kObjMagic, 0) == 0; }

bool parse_object_blob(const std::string& s, cl_program_binary_type& type, std::string& ir) {
  if (!is_object_blob(s)) return false;
  size_t p = strlen(kObjMagic);
  size_t nl = s.find('\n', p);
  if (nl == std::string::npos) return false;
  std::string hdr = s.substr(p, nl - p);
  if (hdr.rfind("type=", 0) != 0) return false;
  type = (cl_program_binary_type)atoi(hdr.c_str() + 5);
  if (type != CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT && type != CL_PROGRAM_BINARY_TYPE_LIBRARY) return false;
  ir = s.substr(nl + 1);
  return true;
}

bool looks_like_ptx(const std::string& s) {
  return s.find(".version") != std::string::npos && s.find(".target") != std::string::npos &&
         (s.find(".entry") != std::string::npos || s.find(".func") != std::string::npos ||
          s.find(".address_size") != std::string::npos);
}

void destroy_program(cl_program p) {
  cl_context ctx = p->ctx;
  p->magic = MAGIC_DEAD;
  delete p;
  release_context_int(ctx);
}

cl_int check_device_list(cl_program p, cl_uint n, const cl_device_id* list, std::vector<cl_device_id>& out) {
  if ((n == 0) != (list == nullptr)) return CL_INVALID_VALUE;
  out.clear();
  if (!list) {
    out = p->devices;
    return CL_SUCCESS;
  }
  for (cl_uint i = 0; i < n; i++) {
    if (!valid_device(list[i]) || std::find(p->devices.begin(), p->devices.end(), list[i]) == p->devices.end())
      return CL_INVALID_DEVICE;
    out.push_back(list[i]);
  }
  return CL_SUCCESS;
}

}  // namespace

std::string KernelInfo::attributes() const {
  std::vector<std::string> a;
  if (reqd_wg[0]) a.push_back(format("reqd_work_group_size(%zu,%zu,%zu)", reqd_wg[0], reqd_wg[1], reqd_wg[2]));
  if (wg_hint[0]) a.push_back(format("work_group_size_hint(%zu,%zu,%zu)", wg_hint[0], wg_hint[1], wg_hint[2]));
  if (!vec_type_hint.empty()) a.push_back("vec_type_hint(" + vec_type_hint + ")");
  if (reqd_sg_size) a.push_back(format("intel_reqd_sub_group_size(%u)", reqd_sg_size));
  return join(a, " ");
}

bool valid_program(cl_program p) { return valid_obj(p, MAGIC_PROGRAM); }

void release_program_int(cl_program p) {
  if (release_int(p)) destroy_program(p);
}

int device_c_version(cl_device_id d) {
  int best = 120;
  for (cl_version v : d->c_all_versions) best = std::max(best, (int)(CL_VERSION_MAJOR(v) * 100 + CL_VERSION_MINOR(v) * 10));
  return best;
}

}  // namespace gpuemu::ocl

// ===========================================================================
// API : création de programmes
// ===========================================================================
GPUEMU_EXPORT cl_program clCreateProgramWithSource(cl_context context, cl_uint count, const char** strings,
                                                   const size_t* lengths, cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_program>(errcode_ret, CL_INVALID_CONTEXT);
  if (count == 0 || !strings) return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
  std::string src;
  for (cl_uint i = 0; i < count; i++) {
    if (!strings[i]) return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
    if (lengths && lengths[i]) src.append(strings[i], lengths[i]);
    else src.append(strings[i]);
  }
  auto* p = new _cl_program();
  p->ctx = context;
  retain_int(context);
  p->devices = context->devices;
  p->source = src;
  p->from_source = true;
  return set_err(errcode_ret, CL_SUCCESS, p);
}

GPUEMU_EXPORT cl_program clCreateProgramWithBinary(cl_context context, cl_uint num_devices,
                                                   const cl_device_id* device_list, const size_t* lengths,
                                                   const unsigned char** binaries, cl_int* binary_status,
                                                   cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_program>(errcode_ret, CL_INVALID_CONTEXT);
  if (num_devices == 0 || !device_list || !lengths || !binaries)
    return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
  for (cl_uint i = 0; i < num_devices; i++)
    if (!valid_device(device_list[i]) || !context->has_device(device_list[i]))
      return set_err<_cl_program>(errcode_ret, CL_INVALID_DEVICE);
  auto* p = new _cl_program();
  p->ctx = context;
  p->from_binary = true;
  bool bad = false;
  for (cl_uint i = 0; i < num_devices; i++) {
    cl_device_id d = device_list[i];
    p->devices.push_back(d);
    if (!lengths[i] || !binaries[i]) {
      delete p;
      if (binary_status)
        for (cl_uint j = 0; j < num_devices; j++) binary_status[j] = (j == i) ? CL_INVALID_VALUE : CL_SUCCESS;
      return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
    }
    std::string blob((const char*)binaries[i], lengths[i]);
    while (!blob.empty() && blob.back() == '\0') blob.pop_back();
    DeviceBuild b;
    cl_int st = CL_SUCCESS;
    cl_program_binary_type t;
    std::string ir;
    if (parse_object_blob(blob, t, ir)) {
      b.bin_type = t;
      b.ir = ir;
      b.status = CL_BUILD_NONE;
    } else if (looks_like_ptx(blob)) {
      b.ptx = blob;
      b.bin_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
      b.status = CL_BUILD_NONE;
      parse_annotations(blob, b);
    } else {
      st = CL_INVALID_BINARY;
      bad = true;
    }
    if (binary_status) binary_status[i] = st;
    p->builds[d] = std::move(b);
  }
  if (bad) {
    delete p;
    return set_err<_cl_program>(errcode_ret, CL_INVALID_BINARY);
  }
  retain_int(context);
  return set_err(errcode_ret, CL_SUCCESS, p);
}

GPUEMU_EXPORT cl_program clCreateProgramWithBuiltInKernels(cl_context context, cl_uint num_devices,
                                                           const cl_device_id* device_list, const char* kernel_names,
                                                           cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_program>(errcode_ret, CL_INVALID_CONTEXT);
  if (num_devices == 0 || !device_list || !kernel_names) return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
  for (cl_uint i = 0; i < num_devices; i++)
    if (!valid_device(device_list[i]) || !context->has_device(device_list[i]))
      return set_err<_cl_program>(errcode_ret, CL_INVALID_DEVICE);
  return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);  // aucun noyau intégré
}

GPUEMU_EXPORT cl_program clCreateProgramWithIL(cl_context context, const void* il, size_t length,
                                               cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_program>(errcode_ret, CL_INVALID_CONTEXT);
  if (!il || !length) return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
  // SPIR-V non pris en charge (CL_DEVICE_IL_VERSION = "")
  return set_err<_cl_program>(errcode_ret, CL_INVALID_OPERATION);
}

GPUEMU_EXPORT cl_int clRetainProgram(cl_program p) {
  if (!valid_program(p) || p->ext_refs() == 0) return CL_INVALID_PROGRAM;
  retain_ext(p);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clReleaseProgram(cl_program p) {
  if (!valid_program(p) || p->ext_refs() == 0) return CL_INVALID_PROGRAM;
  if (release_ext(p)) destroy_program(p);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clSetProgramReleaseCallback(cl_program p, cl_prog_notify_fn, void*) {
  if (!valid_program(p)) return CL_INVALID_PROGRAM;
  return CL_INVALID_OPERATION;
}

GPUEMU_EXPORT cl_int clSetProgramSpecializationConstant(cl_program p, cl_uint, size_t, const void*) {
  if (!valid_program(p)) return CL_INVALID_PROGRAM;
  return CL_INVALID_OPERATION;  // programmes IL non pris en charge
}

// ===========================================================================
// API : construction
// ===========================================================================
GPUEMU_EXPORT cl_int clBuildProgram(cl_program program, cl_uint num_devices, const cl_device_id* device_list,
                                    const char* options, cl_prog_notify_fn pfn_notify, void* user_data) {
  if (!valid_program(program)) return CL_INVALID_PROGRAM;
  if (!pfn_notify && user_data) return CL_INVALID_VALUE;
  std::vector<cl_device_id> devs;
  cl_int err = check_device_list(program, num_devices, device_list, devs);
  if (err != CL_SUCCESS) return err;
  if (program->kernels_attached.load() > 0) return CL_INVALID_OPERATION;
  BuildOpts o;
  err = parse_options(options, o, false);
  if (err != CL_SUCCESS) return err;
  bool expected = false;
  if (!program->building.compare_exchange_strong(expected, true)) return CL_INVALID_OPERATION;

  bool ok = true;
  for (auto d : devs) {
    DeviceBuild b;
    if (program->from_source) {
      // Plusieurs appareils identiques : on réutilise la construction
      bool reused = false;
      for (auto d2 : devs) {
        if (d2 == d) break;
        if (d2->ptx_arch == d->ptx_arch && d2->ext_list == d->ext_list && d2->c_features == d->c_features &&
            d2->fp64 == d->fp64 && d2->vendor == d->vendor) {
          std::lock_guard<std::mutex> lk(program->mtx);
          auto it = program->builds.find(d2);
          if (it != program->builds.end() && it->second.status == CL_BUILD_SUCCESS) {
            b = it->second;
            reused = true;
          }
          break;
        }
      }
      if (!reused) build_from_source(program, d, o, options, b);
    } else {
      {
        std::lock_guard<std::mutex> lk(program->mtx);
        auto it = program->builds.find(d);
        if (it != program->builds.end()) b = it->second;
      }
      b.options = options ? options : "";
      if (b.bin_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE) {
        if (!b.module) {
          b.log = o.notes;
          if (!load_module(d, b)) b.status = CL_BUILD_ERROR;
        } else {
          b.status = CL_BUILD_SUCCESS;
        }
      } else if (b.bin_type == CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT || b.bin_type == CL_PROGRAM_BINARY_TYPE_LIBRARY) {
        b.log = o.notes;
        IrInfo ir = parse_ir(b.ir);
        std::string ptx, linked;
        if (!ir_to_ptx(d, {b.ir}, o.opt, true, ir.cl_std, ptx, linked, b.log)) {
          b.status = CL_BUILD_ERROR;
        } else {
          finish_executable(d, b, ir, ptx);
          if (!load_module(d, b)) b.status = CL_BUILD_ERROR;
        }
      } else {
        b.status = CL_BUILD_ERROR;
        b.log = "gpuemu: aucun binaire pour cet appareil\n";
      }
    }
    if (b.status != CL_BUILD_SUCCESS) {
      b.status = CL_BUILD_ERROR;
      ok = false;
      GE_DEBUG(OCL_COMP, "échec de construction (%s) :\n%s", d->name.c_str(), b.log.c_str());
    }
    std::lock_guard<std::mutex> lk(program->mtx);
    program->builds[d] = std::move(b);
  }
  program->building.store(false);
  if (pfn_notify) pfn_notify(program, user_data);
  return ok ? CL_SUCCESS : CL_BUILD_PROGRAM_FAILURE;
}

GPUEMU_EXPORT cl_int clCompileProgram(cl_program program, cl_uint num_devices, const cl_device_id* device_list,
                                      const char* options, cl_uint num_input_headers, const cl_program* input_headers,
                                      const char** header_include_names, cl_prog_notify_fn pfn_notify,
                                      void* user_data) {
  if (!valid_program(program)) return CL_INVALID_PROGRAM;
  if (!pfn_notify && user_data) return CL_INVALID_VALUE;
  if ((num_input_headers == 0) != (input_headers == nullptr)) return CL_INVALID_VALUE;
  if (num_input_headers && !header_include_names) return CL_INVALID_VALUE;
  std::vector<cl_device_id> devs;
  cl_int err = check_device_list(program, num_devices, device_list, devs);
  if (err != CL_SUCCESS) return err;
  if (!program->from_source) return CL_INVALID_OPERATION;
  if (program->kernels_attached.load() > 0) return CL_INVALID_OPERATION;
  std::vector<std::pair<std::string, std::string>> headers;
  for (cl_uint i = 0; i < num_input_headers; i++) {
    if (!valid_program(input_headers[i])) return CL_INVALID_PROGRAM;
    if (!header_include_names[i]) return CL_INVALID_VALUE;
    headers.emplace_back(header_include_names[i], input_headers[i]->source);
  }
  BuildOpts o;
  err = parse_options(options, o, false);
  if (err != CL_SUCCESS) return CL_INVALID_COMPILER_OPTIONS;
  bool ok = true;
  for (auto d : devs) {
    DeviceBuild b;
    b.options = options ? options : "";
    CompileResult cr = compile_to_ir(d, o, program->source, true, headers);
    b.log = cr.log;
    if (cr.ok) {
      b.ir = cr.ir;
      b.bin_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
      b.status = CL_BUILD_SUCCESS;
      IrInfo ir = parse_ir(cr.ir);
      b.cl_std = ir.cl_std;
    } else {
      b.status = CL_BUILD_ERROR;
      ok = false;
    }
    std::lock_guard<std::mutex> lk(program->mtx);
    program->builds[d] = std::move(b);
  }
  if (pfn_notify) pfn_notify(program, user_data);
  return ok ? CL_SUCCESS : CL_COMPILE_PROGRAM_FAILURE;
}

GPUEMU_EXPORT cl_program clLinkProgram(cl_context context, cl_uint num_devices, const cl_device_id* device_list,
                                       const char* options, cl_uint num_input_programs,
                                       const cl_program* input_programs, cl_prog_notify_fn pfn_notify,
                                       void* user_data, cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_program>(errcode_ret, CL_INVALID_CONTEXT);
  if ((num_devices == 0) != (device_list == nullptr)) return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
  if (num_input_programs == 0 || !input_programs) return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
  if (!pfn_notify && user_data) return set_err<_cl_program>(errcode_ret, CL_INVALID_VALUE);
  std::vector<cl_device_id> devs;
  if (device_list) {
    for (cl_uint i = 0; i < num_devices; i++) {
      if (!valid_device(device_list[i]) || !context->has_device(device_list[i]))
        return set_err<_cl_program>(errcode_ret, CL_INVALID_DEVICE);
      devs.push_back(device_list[i]);
    }
  } else {
    devs = context->devices;
  }
  for (cl_uint i = 0; i < num_input_programs; i++)
    if (!valid_program(input_programs[i])) return set_err<_cl_program>(errcode_ret, CL_INVALID_PROGRAM);
  BuildOpts o;
  if (parse_options(options, o, true) != CL_SUCCESS) return set_err<_cl_program>(errcode_ret, CL_INVALID_LINKER_OPTIONS);

  auto* p = new _cl_program();
  p->ctx = context;
  retain_int(context);
  p->devices = devs;
  bool ok = true;
  for (auto d : devs) {
    DeviceBuild b;
    b.options = options ? options : "";
    std::vector<std::string> irs;
    bool missing = false;
    for (cl_uint i = 0; i < num_input_programs; i++) {
      cl_program in = input_programs[i];
      std::lock_guard<std::mutex> lk(in->mtx);
      auto it = in->builds.find(d);
      if (it == in->builds.end() || it->second.ir.empty() ||
          (it->second.bin_type != CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT &&
           it->second.bin_type != CL_PROGRAM_BINARY_TYPE_LIBRARY)) {
        missing = true;
        break;
      }
      irs.push_back(it->second.ir);
    }
    if (missing) {
      // Programmes d'entrée sans objet pour cet appareil : ignoré
      b.status = CL_BUILD_NONE;
      p->builds[d] = std::move(b);
      continue;
    }
    int cl_std = 120;
    for (auto& s : irs) cl_std = std::max(cl_std, parse_ir(s).cl_std);
    b.log = o.notes;
    if (o.create_library) {
      // Bibliothèque : IR lié, sans le module runtime
      std::string ptx, linked;
      const Toolchain& tc = toolchain();
      if (irs.size() == 1) {
        linked = irs[0];
      } else if (tc.llvm_link.empty()) {
        b.log += "gpuemu: llvm-link introuvable\n";
        ok = false;
      } else {
        TempDir tmp;
        std::vector<std::string> args = {tc.llvm_link, "-S", "-o", tmp.path + "/lib.ll"};
        for (size_t i = 0; i < irs.size(); i++) {
          std::string f = tmp.path + "/in" + std::to_string(i) + ".ll";
          write_file(f, irs[i]);
          args.push_back(f);
        }
        std::string out;
        if (run_process(args, tmp.path, out) != 0 || !read_file(tmp.path + "/lib.ll", linked)) ok = false;
        b.log += out;
      }
      if (ok) {
        b.ir = linked;
        b.bin_type = CL_PROGRAM_BINARY_TYPE_LIBRARY;
        b.status = CL_BUILD_SUCCESS;
        b.cl_std = cl_std;
      } else {
        b.status = CL_BUILD_ERROR;
      }
    } else {
      std::string ptx, linked;
      if (!ir_to_ptx(d, irs, o.opt, true, cl_std, ptx, linked, b.log)) {
        b.status = CL_BUILD_ERROR;
        ok = false;
      } else {
        IrInfo ir = parse_ir(linked);
        ir.cl_std = std::max(ir.cl_std, cl_std);
        if (o.uniform_wg) ir.uniform = true;
        finish_executable(d, b, ir, ptx);
        if (!load_module(d, b)) {
          b.status = CL_BUILD_ERROR;
          ok = false;
        }
      }
    }
    p->builds[d] = std::move(b);
  }
  if (pfn_notify) pfn_notify(p, user_data);
  return set_err(errcode_ret, ok ? CL_SUCCESS : CL_LINK_PROGRAM_FAILURE, p);
}

// ===========================================================================
// API : informations
// ===========================================================================
static std::string binary_of(const DeviceBuild& b) {
  if (b.bin_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE) return b.ptx + std::string(1, '\0');
  if (b.bin_type == CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT || b.bin_type == CL_PROGRAM_BINARY_TYPE_LIBRARY)
    return make_object_blob(b);
  return "";
}

GPUEMU_EXPORT cl_int clGetProgramInfo(cl_program p, cl_program_info param_name, size_t sz, void* val, size_t* ret) {
  if (!valid_program(p)) return CL_INVALID_PROGRAM;
  std::lock_guard<std::mutex> lk(p->mtx);
  auto executable = [&](const DeviceBuild*& first) -> bool {
    first = nullptr;
    for (auto d : p->devices) {
      auto it = p->builds.find(d);
      if (it != p->builds.end() && it->second.status == CL_BUILD_SUCCESS &&
          it->second.bin_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE) {
        first = &it->second;
        return true;
      }
    }
    return false;
  };
  switch (param_name) {
    case CL_PROGRAM_REFERENCE_COUNT: return ret_val(sz, val, ret, (cl_uint)p->ext_refs());
    case CL_PROGRAM_CONTEXT: return ret_val(sz, val, ret, p->ctx);
    case CL_PROGRAM_NUM_DEVICES: return ret_val(sz, val, ret, (cl_uint)p->devices.size());
    case CL_PROGRAM_DEVICES: return ret_vec(sz, val, ret, p->devices);
    case CL_PROGRAM_SOURCE: return ret_str(sz, val, ret, p->from_source ? p->source : std::string());
    case CL_PROGRAM_IL: return ret_info(sz, val, ret, nullptr, 0);
    case CL_PROGRAM_BINARY_SIZES: {
      std::vector<size_t> sizes;
      for (auto d : p->devices) {
        auto it = p->builds.find(d);
        sizes.push_back(it == p->builds.end() ? 0 : binary_of(it->second).size());
      }
      return ret_vec(sz, val, ret, sizes);
    }
    case CL_PROGRAM_BINARIES: {
      size_t need = p->devices.size() * sizeof(unsigned char*);
      if (ret) *ret = need;
      if (!val) return CL_SUCCESS;
      if (sz < need) return CL_INVALID_VALUE;
      auto** outs = (unsigned char**)val;
      for (size_t i = 0; i < p->devices.size(); i++) {
        if (!outs[i]) continue;
        auto it = p->builds.find(p->devices[i]);
        if (it == p->builds.end()) continue;
        std::string bin = binary_of(it->second);
        memcpy(outs[i], bin.data(), bin.size());
      }
      return CL_SUCCESS;
    }
    case CL_PROGRAM_NUM_KERNELS: {
      const DeviceBuild* b;
      if (!executable(b)) return CL_INVALID_PROGRAM_EXECUTABLE;
      return ret_val(sz, val, ret, (size_t)b->kernel_names.size());
    }
    case CL_PROGRAM_KERNEL_NAMES: {
      const DeviceBuild* b;
      if (!executable(b)) return CL_INVALID_PROGRAM_EXECUTABLE;
      return ret_str(sz, val, ret, join(b->kernel_names, ";"));
    }
    case CL_PROGRAM_SCOPE_GLOBAL_CTORS_PRESENT:
    case CL_PROGRAM_SCOPE_GLOBAL_DTORS_PRESENT: return ret_val(sz, val, ret, (cl_bool)CL_FALSE);
    default: return CL_INVALID_VALUE;
  }
}

GPUEMU_EXPORT cl_int clGetProgramBuildInfo(cl_program p, cl_device_id device, cl_program_build_info param_name,
                                           size_t sz, void* val, size_t* ret) {
  if (!valid_program(p)) return CL_INVALID_PROGRAM;
  if (!valid_device(device) || std::find(p->devices.begin(), p->devices.end(), device) == p->devices.end())
    return CL_INVALID_DEVICE;
  std::lock_guard<std::mutex> lk(p->mtx);
  DeviceBuild empty;
  auto it = p->builds.find(device);
  const DeviceBuild& b = it == p->builds.end() ? empty : it->second;
  switch (param_name) {
    case CL_PROGRAM_BUILD_STATUS: return ret_val(sz, val, ret, (cl_build_status)b.status);
    case CL_PROGRAM_BUILD_OPTIONS: return ret_str(sz, val, ret, b.options);
    case CL_PROGRAM_BUILD_LOG: return ret_str(sz, val, ret, b.log);
    case CL_PROGRAM_BINARY_TYPE: return ret_val(sz, val, ret, (cl_program_binary_type)b.bin_type);
    case CL_PROGRAM_BUILD_GLOBAL_VARIABLE_TOTAL_SIZE: return ret_val(sz, val, ret, b.global_var_bytes);
    default: return CL_INVALID_VALUE;
  }
}
