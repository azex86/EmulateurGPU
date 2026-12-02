// gpuemu — espace de noms virtuel de la bibliothèque LD_PRELOAD (voir vfs.h)
#include "vfs.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "rawio.h"
#include "real.h"

namespace gpuemu {

// ===========================================================================
// Fonctions réelles
// ===========================================================================
namespace real {

#define GPUEMU_DEFINE_SYM(n) Sym n##_{#n, {nullptr}};
GPUEMU_REAL_SYMBOLS(GPUEMU_DEFINE_SYM)
#undef GPUEMU_DEFINE_SYM

void* resolve(const char* name) { return dlsym(RTLD_NEXT, name); }

void resolve_all() {
#define GPUEMU_RESOLVE_SYM(n) n##_.get();
  GPUEMU_REAL_SYMBOLS(GPUEMU_RESOLVE_SYM)
#undef GPUEMU_RESOLVE_SYM
}

}  // namespace real

namespace vfs {

__thread int t_guard __attribute__((tls_model("initial-exec"))) = 0;
std::atomic<int> g_state{ST_UNINIT};
Index* g_idx = nullptr;

namespace {

uint64_t hash_bytes(const char* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) {
    h ^= (unsigned char)p[i];
    h *= 1099511628211ull;
  }
  return h;
}

// ===========================================================================
// Construction de l'index
// ===========================================================================
void index_insert(Index& ix, int idx) {
  const VNode& v = ix.nodes[(size_t)idx];
  size_t h = hash_bytes(v.path, v.len) & ix.mask;
  while (ix.table[h] != 0) h = (h + 1) & ix.mask;
  ix.table[h] = idx + 1;
}

bool build_index(Index& ix) {
  const auto& tn = ix.tree.nodes;
  size_t cap = 16;
  while (cap < (tn.size() + 1) * 2) cap <<= 1;
  ix.table.assign(cap, 0);
  ix.mask = cap - 1;
  ix.nodes.clear();
  ix.nodes.reserve(tn.size() + 1);

  VNode root;
  root.merge = true;
  ix.nodes.push_back(root);
  index_insert(ix, 0);

  for (const auto& n : tn) {
    VNode v;
    v.n = &n;
    v.path = n.path.c_str();
    v.len = (uint32_t)n.path.size();
    size_t slash = n.path.rfind('/');
    v.name = v.path + slash + 1;
    v.parent = ix.find(v.path, slash);  // slash == 0 -> racine
    if (v.parent < 0) {
      GE_ERROR("preload", "index : parent manquant pour %s", v.path);
      return false;
    }
    v.ino = (hash_bytes(v.path, v.len) | 1) & 0x7fffffffffffffffull;
    const int idx = (int)ix.nodes.size();
    VNode& par = ix.nodes[(size_t)v.parent];
    v.next_sibling = par.first_child;
    par.first_child = idx;
    if (n.type == fakefs::NodeType::CharDev) par.has_dev_child = true;
    if (n.type == fakefs::NodeType::Hidden) par.has_hidden_child = true;
    // Un dossier est « fusionné » si son parent l'est, qu'il existe réellement
    // comme dossier (pas un lien) et qu'il n'est pas marqué « remplacer ».
    if (n.type == fakefs::NodeType::Dir && par.merge && !n.replace) v.merge = rawio::is_dir(v.path, /*follow=*/false);
    if (n.dyn != fakefs::Dynamic::None &&
        std::find(ix.dyn_names.begin(), ix.dyn_names.end(), std::string(v.name)) == ix.dyn_names.end())
      ix.dyn_names.emplace_back(v.name);
    ix.nodes.push_back(v);
    index_insert(ix, idx);
  }

  // Inodes réels des faux périphériques (pour corriger fstat() sur un fd ouvert).
  struct stat st;
  if (!rawio::stat_path(ix.root.c_str(), &st, true)) return false;
  ix.fake_dev = st.st_dev;
  for (size_t i = 1; i < ix.nodes.size(); i++) {
    VNode& v = ix.nodes[i];
    if (v.type() != fakefs::NodeType::CharDev) continue;
    std::string fp = ix.root + v.path;
    if (rawio::stat_path(fp.c_str(), &st, false)) {
      v.ino = st.st_ino;
      ix.devnodes.push_back((int)i);
    }
  }
  return true;
}

bool do_init() {
  const auto& devs = emu_devices();
  if (devs.empty()) return false;
  auto* ix = new Index();
  std::string err;
  if (!fakefs::build_tree(ix->tree, &err)) {
    GE_WARN("preload", "génération de l'arbre émulé impossible : %s", err.c_str());
    delete ix;
    return false;
  }
  if (!fakefs::materialize(ix->tree, &ix->root, &err)) {
    GE_WARN("preload", "arbre émulé indisponible : %s", err.c_str());
    delete ix;
    return false;
  }
  ix->hidden_root = ix->root + "/.gpuemu-hidden";  // jamais créé
  if (!build_index(*ix)) {
    delete ix;
    return false;
  }
  g_idx = ix;
  GE_DEBUG("preload", "arbre émulé : %s (%zu nœuds, %zu GPU)", ix->root.c_str(), ix->nodes.size(), devs.size());
  return true;
}

// ===========================================================================
// Suivi des descripteurs de répertoires fusionnés
// ===========================================================================
constexpr int kMaxTrackedFd = 4096;
struct FdTrack {
  std::atomic<int> node1;  // index du nœud + 1 (0 = non suivi)
  dev_t dev;
  ino_t ino;
};
FdTrack g_fds[kMaxTrackedFd];

// ===========================================================================
// Répertoire courant
// ===========================================================================
enum CwdState : int { CWD_UNKNOWN = 0, CWD_PASS = 1, CWD_COMPOSE = 2 };
std::atomic<int> g_cwd_state{CWD_UNKNOWN};
char g_cwd[PATH_MAX];

int compute_cwd_state() {
  char buf[PATH_MAX];
  long n = syscall(SYS_getcwd, buf, sizeof buf);
  int st = CWD_PASS;
  if (n > 0 && buf[0] == '/' && fakefs::path_maybe_concerned(buf) && ensure_ready()) {
    Guard g;
    Xlat x;
    if (classify_abs(buf, x) != C_PASS) {
      memcpy(g_cwd, buf, strlen(buf) + 1);
      st = CWD_COMPOSE;
    }
  }
  g_cwd_state.store(st, std::memory_order_release);
  return st;
}

bool join_path(const char* dir, const char* rel, char* out, size_t cap) {
  size_t a = strlen(dir), b = strlen(rel);
  if (a + 1 + b + 1 > cap) return false;
  memcpy(out, dir, a);
  size_t o = a;
  if (o == 0 || out[o - 1] != '/') out[o++] = '/';
  memcpy(out + o, rel, b + 1);
  return true;
}

}  // namespace

// ===========================================================================
// API
// ===========================================================================
int Index::find(const char* p, size_t n) const {
  if (n == 0) return 0;
  size_t h = hash_bytes(p, n) & mask;
  while (true) {
    int e = table[h];
    if (e == 0) return -1;
    const VNode& v = nodes[(size_t)(e - 1)];
    if (v.len == n && memcmp(v.path, p, n) == 0) return e - 1;
    h = (h + 1) & mask;
  }
}

bool ensure_ready() {
  int s = g_state.load(std::memory_order_acquire);
  if (__builtin_expect(s == ST_READY, 1)) return true;
  if (s == ST_OFF) return false;
  if (s == ST_UNINIT && g_state.compare_exchange_strong(s, ST_INIT, std::memory_order_acq_rel)) {
    bool ok = false;
    {
      Guard g;
      int saved = errno;
      try {
        ok = do_init();
      } catch (...) {
        ok = false;
      }
      errno = saved;
    }
    g_state.store(ok ? ST_READY : ST_OFF, std::memory_order_release);
    return ok;
  }
  // Un autre thread initialise : attente bornée (~5 s), puis abandon (appel réel).
  for (int i = 0; i < 60000; i++) {
    s = g_state.load(std::memory_order_acquire);
    if (s != ST_INIT && s != ST_UNINIT) return s == ST_READY;
    if (s == ST_UNINIT) return ensure_ready();  // remis à zéro après fork
    if (i < 1000) {
      sched_yield();
    } else {
      struct timespec ts = {0, 100000};
      nanosleep(&ts, nullptr);
    }
  }
  return false;
}

Cls classify_abs(const char* abs, Xlat& x) {
  const Index& ix = *g_idx;
  char cur[PATH_MAX];
  size_t cl = 0;
  int node = 0;
  const char* p = abs;
  for (;;) {
    while (*p == '/') p++;
    if (!*p) break;
    const char* s = p;
    while (*p && *p != '/') p++;
    const size_t n = (size_t)(p - s);
    if (n == 1 && s[0] == '.') continue;
    if (n == 2 && s[0] == '.' && s[1] == '.') {
      // Tous les composants précédents sont de vrais dossiers fusionnés : ".." lexical exact.
      if (node != 0) {
        node = ix.nodes[(size_t)node].parent;
        cl = ix.nodes[(size_t)node].len;
      }
      continue;
    }
    if (cl + 1 + n >= sizeof cur) return x.cls = C_PASS;
    cur[cl] = '/';
    memcpy(cur + cl + 1, s, n);
    const size_t nl = cl + 1 + n;
    const int idx = ix.find(cur, nl);
    if (idx < 0) return x.cls = C_PASS;
    const VNode& v = ix.nodes[(size_t)idx];
    if (v.merge) {
      node = idx;
      cl = nl;
      continue;
    }
    // Premier composant émulé : le reste est résolu par le noyau dans l'arbre factice.
    // Entrée masquée : chemin sous un dossier inexistant de l'arbre factice, donc
    // ENOENT pour toute opération (y compris création de fichier ou de dossier).
    const std::string& base = v.type() == fakefs::NodeType::Hidden ? ix.hidden_root : ix.root;
    const char* tail = p;
    bool tail_empty = true;
    for (const char* t = tail; *t; t++)
      if (*t != '/') {
        tail_empty = false;
        break;
      }
    const size_t tl = strlen(tail);
    if (base.size() + nl + tl + 1 > sizeof x.buf) return x.cls = C_PASS;
    memcpy(x.buf, base.data(), base.size());
    memcpy(x.buf + base.size(), cur, nl);
    memcpy(x.buf + base.size() + nl, tail, tl + 1);
    x.cls = C_FAKE;
    x.node = idx;
    x.tail_empty = tail_empty;
    x.path = x.buf;
    return C_FAKE;
  }
  x.cls = C_MERGE;
  x.node = node;
  x.tail_empty = true;
  x.path = abs;
  return C_MERGE;
}

bool cwd_compose(const char* rel, char* out, size_t cap) {
  int cs = g_cwd_state.load(std::memory_order_acquire);
  if (cs == CWD_UNKNOWN) cs = compute_cwd_state();
  if (cs != CWD_COMPOSE) return false;
  return join_path(g_cwd, rel, out, cap);
}

void cwd_changed() { g_cwd_state.store(CWD_UNKNOWN, std::memory_order_release); }

bool translate(int dirfd, const char* path, Xlat& x) {
  if (__builtin_expect(path == nullptr || t_guard != 0, 0)) return false;
  const int st = g_state.load(std::memory_order_acquire);  // publie g_idx
  if (st == ST_OFF) return false;
  const char* abs = path;
  if (path[0] != '/') {
    if (path[0] == '\0') return false;
    if (dirfd == AT_FDCWD) {
      if (!cwd_compose(path, x.vbuf, sizeof x.vbuf)) return false;
    } else {
      if (st != ST_READY) return false;  // aucun descripteur suivi avant l'initialisation
      int node = tracked_node(dirfd);
      if (node < 0) return false;
      if (!join_path(node == 0 ? "/" : g_idx->nodes[(size_t)node].path, path, x.vbuf, sizeof x.vbuf)) return false;
    }
    abs = x.vbuf;
  }
  if (!fakefs::path_maybe_concerned(abs)) return false;
  if (!ensure_ready()) return false;
  Guard g;
  return classify_abs(abs, x) != C_PASS;
}

void track_fd(int fd, int node) {
  if (fd < 0 || fd >= kMaxTrackedFd || node < 0) return;
  struct stat st;
  if (syscall(SYS_fstat, fd, &st) != 0) return;
  FdTrack& t = g_fds[fd];
  t.node1.store(0, std::memory_order_relaxed);
  t.dev = st.st_dev;
  t.ino = st.st_ino;
  t.node1.store(node + 1, std::memory_order_release);
}

void untrack_fd(int fd) {
  if (fd >= 0 && fd < kMaxTrackedFd) g_fds[fd].node1.store(0, std::memory_order_relaxed);
}

int tracked_node(int fd) {
  if (fd < 0 || fd >= kMaxTrackedFd) return -1;
  FdTrack& t = g_fds[fd];
  int n1 = t.node1.load(std::memory_order_acquire);
  if (n1 == 0) return -1;
  // Le descripteur a pu être fermé (close() n'est pas intercepté) puis réutilisé.
  struct stat st;
  int saved = errno;
  bool ok = syscall(SYS_fstat, fd, &st) == 0 && st.st_dev == t.dev && st.st_ino == t.ino;
  errno = saved;
  if (!ok) {
    t.node1.store(0, std::memory_order_relaxed);
    return -1;
  }
  return n1 - 1;
}

// ---------------------------------------------------------------------------
// Corrections de stat
// ---------------------------------------------------------------------------
namespace {
const VNode* devnode_for(dev_t dev, ino_t ino) {
  if (g_state.load(std::memory_order_acquire) != ST_READY) return nullptr;
  const Index& ix = *g_idx;
  if (dev != ix.fake_dev || ix.devnodes.empty()) return nullptr;
  for (int i : ix.devnodes)
    if (ix.nodes[(size_t)i].ino == ino) return &ix.nodes[(size_t)i];
  return nullptr;
}
}  // namespace

void patch_stat(struct stat* st) {
  if (__builtin_expect(g_state.load(std::memory_order_relaxed) != ST_READY, 1)) return;
  const VNode* v = devnode_for(st->st_dev, st->st_ino);
  if (!v) return;
  st->st_mode = S_IFCHR | (v->n->mode & 07777);
  st->st_rdev = makedev(v->n->dev_major, v->n->dev_minor);
  st->st_uid = 0;
  st->st_gid = 0;
  st->st_size = 0;
  st->st_blocks = 0;
}

void patch_statx(struct statx* st) {
  if (__builtin_expect(g_state.load(std::memory_order_relaxed) != ST_READY, 1)) return;
  const VNode* v = devnode_for(makedev(st->stx_dev_major, st->stx_dev_minor), st->stx_ino);
  if (!v) return;
  st->stx_mode = (uint16_t)(S_IFCHR | (v->n->mode & 07777));
  st->stx_rdev_major = v->n->dev_major;
  st->stx_rdev_minor = v->n->dev_minor;
  st->stx_uid = 0;
  st->stx_gid = 0;
  st->stx_size = 0;
  st->stx_blocks = 0;
}

size_t unmap_path(char* buf, size_t n) {
  int st = g_state.load(std::memory_order_acquire);
  if (st != ST_READY) {
    // Processus pas encore initialisé (ex. répertoire courant hérité dans l'arbre) :
    // on n'initialise que si le chemin ressemble à un chemin fakefs.
    if (st == ST_OFF || t_guard || !memmem(buf, n, "/fakefs-", 8) || !ensure_ready()) return n;
  }
  const std::string& r = g_idx->root;
  if (n < r.size() || memcmp(buf, r.data(), r.size()) != 0) return n;
  if (n > r.size() && buf[r.size()] != '/') return n;
  if (n == r.size()) {
    buf[0] = '/';
    return 1;
  }
  memmove(buf, buf + r.size(), n - r.size());
  return n - r.size();
}

// ---------------------------------------------------------------------------
// Contenu dynamique (memfd)
// ---------------------------------------------------------------------------
int open_dynamic(const Xlat& x, int flags) {
  if (x.cls != C_FAKE) return -1;
  const Index& ix = *g_idx;
  if (ix.dyn_names.empty()) return -1;
  const VNode* v = nullptr;
  if (x.tail_empty) {
    v = &ix.nodes[(size_t)x.node];
  } else {
    // Chemin passant par un lien émulé : on ne canonicalise que si le nom final
    // correspond à un fichier dynamique.
    const char* base = strrchr(x.path, '/');
    base = base ? base + 1 : x.path;
    if (std::find(ix.dyn_names.begin(), ix.dyn_names.end(), std::string(base)) == ix.dyn_names.end()) return -1;
    char canon[PATH_MAX];
    if (!REAL(realpath)(x.path, canon)) return -1;
    size_t cl = strlen(canon);
    if (cl <= ix.root.size() || memcmp(canon, ix.root.data(), ix.root.size()) != 0) return -1;
    int idx = ix.find(canon + ix.root.size(), cl - ix.root.size());
    if (idx < 0) return -1;
    v = &ix.nodes[(size_t)idx];
  }
  if (!v->n || v->n->dyn == fakefs::Dynamic::None) return -1;
  std::string content;
  try {
    content = fakefs::dynamic_content(*v->n);
  } catch (...) {
    return -1;
  }
  int fd = memfd_create("gpuemu-sysfs", (flags & O_CLOEXEC) ? MFD_CLOEXEC : 0);
  if (fd < 0) return -1;
  if (!rawio::write_all(fd, content.data(), content.size()) || lseek(fd, 0, SEEK_SET) != 0) {
    rawio::close(fd);
    return -1;
  }
  return fd;
}

// ---------------------------------------------------------------------------
// realpath virtuel
// ---------------------------------------------------------------------------
namespace {
int vlstat(const char* vpath, struct stat* st) {
  Xlat x;
  const char* p = vpath;
  if (classify_abs(vpath, x) == C_FAKE) p = x.path;
  return (int)syscall(SYS_newfstatat, AT_FDCWD, p, st, AT_SYMLINK_NOFOLLOW) == 0 ? 0 : -1;
}
long vreadlink(const char* vpath, char* buf, size_t cap) {
  Xlat x;
  const char* p = vpath;
  if (classify_abs(vpath, x) == C_FAKE) p = x.path;
  return syscall(SYS_readlinkat, AT_FDCWD, p, buf, cap);
}
}  // namespace

bool virtual_realpath(const char* abs, char* out, size_t cap) {
  // `rest` : composants restant à résoudre ; `res` : préfixe déjà résolu ("" = "/").
  std::string rest = abs, res;
  size_t pos = 0;
  int links = 0;
  while (pos < rest.size()) {
    while (pos < rest.size() && rest[pos] == '/') pos++;
    if (pos >= rest.size()) break;
    size_t e = rest.find('/', pos);
    if (e == std::string::npos) e = rest.size();
    std::string comp = rest.substr(pos, e - pos);
    pos = e;
    if (comp == ".") continue;
    if (comp == "..") {
      size_t s = res.rfind('/');
      res.resize(s == std::string::npos ? 0 : s);
      continue;
    }
    std::string cand = res + "/" + comp;
    struct stat st;
    if (vlstat(cand.c_str(), &st) != 0) return false;  // errno positionné
    if (S_ISLNK(st.st_mode)) {
      if (++links > 40) {
        errno = ELOOP;
        return false;
      }
      char tgt[PATH_MAX];
      long n = vreadlink(cand.c_str(), tgt, sizeof tgt - 1);
      if (n < 0) return false;
      tgt[n] = 0;
      if (tgt[0] == '/') res.clear();
      rest = std::string(tgt) + rest.substr(pos);
      pos = 0;
      continue;
    }
    bool more = rest.find_first_not_of('/', pos) != std::string::npos;
    if (more && !S_ISDIR(st.st_mode)) {
      errno = ENOTDIR;
      return false;
    }
    res = cand;
  }
  if (res.empty()) res = "/";
  if (res.size() + 1 > cap) {
    errno = ENAMETOOLONG;
    return false;
  }
  memcpy(out, res.c_str(), res.size() + 1);
  return true;
}

// Après fork() : un thread du parent pouvait être en pleine initialisation.
void atfork_child() {
  int s = ST_INIT;
  g_state.compare_exchange_strong(s, ST_UNINIT);
}

}  // namespace vfs
}  // namespace gpuemu
