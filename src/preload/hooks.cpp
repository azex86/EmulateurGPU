// gpuemu — fonctions libc interceptées par libgpuemu_preload.so
//
// Principe : chaque fonction prenant un chemin appelle vfs::translate(). Pour
// l'immense majorité des chemins (non concernés) le coût se limite à quelques
// comparaisons de caractères puis à l'appel de la vraie fonction. Les chemins
// émulés sont redirigés vers l'arbre fakefs ; les répertoires réels qui
// reçoivent des entrées émulées (/dev, /sys/bus/pci/devices, /sys/class/drm...)
// sont fusionnés à la lecture (readdir = entrées réelles + entrées émulées).
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <pthread.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>

#include "gpuemu/common.h"
#include "real.h"
#include "vfs.h"

using namespace gpuemu;
using vfs::Guard;
using vfs::Xlat;

// readdir/readdir64 et stat/stat64 partagent la même implémentation : les
// structures doivent être identiques (vrai sur Linux 64 bits).
static_assert(sizeof(struct dirent) == sizeof(struct dirent64) &&
                  offsetof(struct dirent, d_name) == offsetof(struct dirent64, d_name),
              "struct dirent != struct dirent64");
static_assert(sizeof(struct stat) == sizeof(struct stat64), "struct stat != struct stat64");

namespace {

// ===========================================================================
// Répertoires fusionnés : DIR* -> état de lecture
// ===========================================================================
struct MergeDir {
  DIR* dir;
  int node;            // nœud de l'index
  int extras[256];     // nœuds émulés à ajouter après les entrées réelles
  int nextras;
  int pos;
  bool real_done;
  bool patch_dev;      // dossier émulé contenant des CharDev : d_type corrigé
  bool skip_hidden;    // dossier réel contenant des entrées masquées (vrais GPU)
  struct dirent64 ent;
};

constexpr int kMergeSlots = 512;
DIR* const kTomb = reinterpret_cast<DIR*>(uintptr_t(1));
std::atomic<DIR*> g_mkeys[kMergeSlots];
MergeDir* g_mvals[kMergeSlots];
std::atomic<int> g_mcount{0};
std::atomic_flag g_mlock = ATOMIC_FLAG_INIT;

struct SpinLock {
  SpinLock() {
    while (g_mlock.test_and_set(std::memory_order_acquire)) sched_yield();
  }
  ~SpinLock() { g_mlock.clear(std::memory_order_release); }
};

size_t slot_of(DIR* d) { return (size_t)(((uintptr_t)d >> 4) * 0x9E3779B97F4A7C15ull >> 55) & (kMergeSlots - 1); }

MergeDir* mdir_find(DIR* d) {
  if (g_mcount.load(std::memory_order_acquire) == 0) return nullptr;
  size_t h = slot_of(d);
  for (int i = 0; i < kMergeSlots; i++) {
    DIR* k = g_mkeys[h].load(std::memory_order_acquire);
    if (k == d) return g_mvals[h];
    if (k == nullptr) return nullptr;
    h = (h + 1) & (kMergeSlots - 1);
  }
  return nullptr;
}

bool mdir_insert(MergeDir* m) {
  SpinLock lk;
  if (g_mcount.load(std::memory_order_relaxed) >= kMergeSlots / 2) return false;
  size_t h = slot_of(m->dir);
  for (int i = 0; i < kMergeSlots; i++) {
    DIR* k = g_mkeys[h].load(std::memory_order_relaxed);
    if (k == nullptr || k == kTomb || k == m->dir) {
      g_mvals[h] = m;
      g_mkeys[h].store(m->dir, std::memory_order_release);
      g_mcount.fetch_add(1, std::memory_order_release);
      return true;
    }
    h = (h + 1) & (kMergeSlots - 1);
  }
  return false;
}

MergeDir* mdir_remove(DIR* d) {
  if (g_mcount.load(std::memory_order_acquire) == 0) return nullptr;
  SpinLock lk;
  size_t h = slot_of(d);
  for (int i = 0; i < kMergeSlots; i++) {
    DIR* k = g_mkeys[h].load(std::memory_order_relaxed);
    if (k == nullptr) return nullptr;
    if (k == d) {
      MergeDir* m = g_mvals[h];
      g_mkeys[h].store(kTomb, std::memory_order_release);
      if (g_mcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        // Plus aucune entrée vivante : on purge les pierres tombales.
        for (auto& key : g_mkeys) key.store(nullptr, std::memory_order_relaxed);
      }
      return m;
    }
    h = (h + 1) & (kMergeSlots - 1);
  }
  return nullptr;
}

unsigned char dtype_of(const vfs::VNode& v) {
  switch (v.type()) {
    case fakefs::NodeType::Dir: return DT_DIR;
    case fakefs::NodeType::File: return DT_REG;
    case fakefs::NodeType::Symlink: return DT_LNK;
    case fakefs::NodeType::CharDev: return DT_CHR;
    case fakefs::NodeType::Hidden: return DT_UNKNOWN;
  }
  return DT_UNKNOWN;
}

// Prépare la lecture fusionnée d'un répertoire ouvert (appelé sous Guard).
void setup_dir(DIR* d, vfs::Cls cls, int node) {
  const vfs::Index& ix = *vfs::g_idx;
  const vfs::VNode& vn = ix.nodes[(size_t)node];
  const int dfd = dirfd(d);
  if (cls == vfs::C_MERGE) {
    vfs::track_fd(dfd, node);
    MergeDir tmp;
    tmp.nextras = 0;
    for (int c = vn.first_child; c >= 0 && tmp.nextras < 256; c = ix.nodes[(size_t)c].next_sibling) {
      if (ix.nodes[(size_t)c].type() == fakefs::NodeType::Hidden) continue;
      struct stat st;
      // N'ajoute que les entrées absentes du vrai répertoire.
      if (syscall(SYS_newfstatat, dfd, ix.nodes[(size_t)c].name, &st, AT_SYMLINK_NOFOLLOW) != 0 && errno == ENOENT)
        tmp.extras[tmp.nextras++] = c;
    }
    if (tmp.nextras == 0 && !vn.has_hidden_child) return;
    auto* m = (MergeDir*)malloc(sizeof(MergeDir));
    if (!m) return;
    memcpy(m->extras, tmp.extras, sizeof(int) * (size_t)tmp.nextras);
    m->nextras = tmp.nextras;
    m->dir = d;
    m->node = node;
    m->pos = 0;
    m->real_done = false;
    m->patch_dev = false;
    m->skip_hidden = vn.has_hidden_child;
    if (!mdir_insert(m)) free(m);
  } else if (cls == vfs::C_FAKE && vn.has_dev_child) {
    auto* m = (MergeDir*)malloc(sizeof(MergeDir));
    if (!m) return;
    m->dir = d;
    m->node = node;
    m->nextras = 0;
    m->pos = 0;
    m->real_done = false;
    m->patch_dev = true;
    m->skip_hidden = false;
    if (!mdir_insert(m)) free(m);
  }
}

// Entrée réelle masquée (vrai GPU) parmi les enfants du nœud ?
bool is_hidden_child(int node, const char* name) {
  const vfs::Index& ix = *vfs::g_idx;
  for (int c = ix.nodes[(size_t)node].first_child; c >= 0; c = ix.nodes[(size_t)c].next_sibling)
    if (ix.nodes[(size_t)c].type() == fakefs::NodeType::Hidden && strcmp(ix.nodes[(size_t)c].name, name) == 0)
      return true;
  return false;
}

struct dirent64* merged_next(MergeDir* m) {
  const vfs::Index& ix = *vfs::g_idx;
  if (!m->real_done) {
    int saved = errno;
    errno = 0;
    struct dirent64* r = REAL(readdir64)(m->dir);
    while (r && m->skip_hidden && is_hidden_child(m->node, r->d_name)) r = REAL(readdir64)(m->dir);
    if (r) {
      errno = saved;
      if (m->patch_dev && r->d_type == DT_REG) {
        const vfs::VNode& vn = ix.nodes[(size_t)m->node];
        for (int c = vn.first_child; c >= 0; c = ix.nodes[(size_t)c].next_sibling)
          if (strcmp(ix.nodes[(size_t)c].name, r->d_name) == 0) {
            r->d_type = dtype_of(ix.nodes[(size_t)c]);
            break;
          }
      }
      return r;
    }
    if (errno != 0) return nullptr;  // vraie erreur de lecture
    errno = saved;
    m->real_done = true;
  }
  if (m->pos >= m->nextras) return nullptr;
  const vfs::VNode& v = ix.nodes[(size_t)m->extras[m->pos++]];
  memset(&m->ent, 0, offsetof(struct dirent64, d_name));
  m->ent.d_ino = v.ino;
  m->ent.d_off = (off64_t)(0x7fff0000 + m->pos);
  m->ent.d_reclen = sizeof(struct dirent64);
  m->ent.d_type = dtype_of(v);
  size_t nl = strlen(v.name);
  if (nl > sizeof m->ent.d_name - 1) nl = sizeof m->ent.d_name - 1;
  memcpy(m->ent.d_name, v.name, nl);
  m->ent.d_name[nl] = 0;
  return &m->ent;
}

// ===========================================================================
// Aides communes
// ===========================================================================
int open_common(int dirfd, const char* path, int flags, mode_t mode, bool* handled) {
  Xlat x;
  *handled = false;
  if (!vfs::translate(dirfd, path, x)) return -1;
  *handled = true;
  Guard g;
  if (x.cls == vfs::C_FAKE && (flags & O_ACCMODE) == O_RDONLY && !(flags & (O_DIRECTORY | O_PATH))) {
    int fd = vfs::open_dynamic(x, flags);
    if (fd >= 0) return fd;
  }
  int fd = REAL(openat)(AT_FDCWD, x.path, flags, mode);
  if (fd >= 0 && x.cls == vfs::C_MERGE) {
    int saved = errno;
    vfs::track_fd(fd, x.node);
    errno = saved;
  }
  return fd;
}

inline bool wants_mode(int flags) { return (flags & O_CREAT) || ((flags & O_TMPFILE) == O_TMPFILE); }

FILE* fopen_common(const char* path, const char* mode, FILE* (*real_fn)(const char*, const char*)) {
  Xlat x;
  if (!vfs::translate(AT_FDCWD, path, x)) return real_fn(path, mode);
  Guard g;
  if (x.cls == vfs::C_FAKE && mode && mode[0] == 'r' && !strchr(mode, '+')) {
    int fd = vfs::open_dynamic(x, strchr(mode, 'e') ? O_CLOEXEC : 0);
    if (fd >= 0) {
      FILE* f = fdopen(fd, mode);
      if (f) return f;
      close(fd);
    }
  }
  return real_fn(x.path, mode);
}

template <typename StatT>
int fstatat_common(int dirfd, const char* path, StatT* st, int flags) {
  Xlat x;
  int r;
  if (vfs::translate(dirfd, path, x)) {
    Guard g;
    r = REAL(fstatat)(AT_FDCWD, x.path, (struct stat*)st, flags);
  } else {
    r = REAL(fstatat)(dirfd, path, (struct stat*)st, flags);
  }
  if (r == 0) vfs::patch_stat((struct stat*)st);
  return r;
}

int access_common(int dirfd, const char* path, int mode, int flags) {
  Xlat x;
  if (vfs::translate(dirfd, path, x)) {
    Guard g;
    return REAL(faccessat)(AT_FDCWD, x.path, mode, flags);
  }
  return REAL(faccessat)(dirfd, path, mode, flags);
}

// Point de montage virtuel d'un chemin émulé (pour statfs).
const char* mount_of(const char* vpath) {
  if (strncmp(vpath, "/dev", 4) == 0) return "/dev";
  if (strncmp(vpath, "/proc", 5) == 0) return "/proc";
  return "/sys";
}

const char* statfs_target(const char* path, Xlat& x) {
  if (!vfs::translate(AT_FDCWD, path, x)) return path;
  if (x.cls != vfs::C_FAKE) return path;
  return mount_of(path[0] == '/' ? path : x.vbuf);
}

// Préfixe littéral d'un motif glob (jusqu'au dernier '/' avant le premier joker).
bool glob_concerned(const char* pattern) {
  if (!pattern || pattern[0] != '/') return false;
  char buf[PATH_MAX];
  size_t n = strcspn(pattern, "*?[\\");
  if (n >= sizeof buf) return false;
  memcpy(buf, pattern, n);
  buf[n] = 0;
  if (pattern[n] != 0) {
    char* s = strrchr(buf, '/');
    if (!s) return false;
    if (s == buf) s[1] = 0;
    else *s = 0;
  }
  return fakefs::path_maybe_concerned(buf);
}

}  // namespace

// ===========================================================================
// Fonctions exportées
// ===========================================================================
extern "C" {

// --- open ---------------------------------------------------------------------
GPUEMU_EXPORT int open(const char* path, int flags, ...) {
  mode_t mode = 0;
  if (wants_mode(flags)) {
    va_list ap;
    va_start(ap, flags);
    mode = (mode_t)va_arg(ap, int);
    va_end(ap);
  }
  bool h;
  int r = open_common(AT_FDCWD, path, flags, mode, &h);
  return h ? r : REAL(open)(path, flags, mode);
}

GPUEMU_EXPORT int open64(const char* path, int flags, ...) {
  mode_t mode = 0;
  if (wants_mode(flags)) {
    va_list ap;
    va_start(ap, flags);
    mode = (mode_t)va_arg(ap, int);
    va_end(ap);
  }
  bool h;
  int r = open_common(AT_FDCWD, path, flags, mode, &h);
  return h ? r : REAL(open64)(path, flags, mode);
}

GPUEMU_EXPORT int openat(int dirfd, const char* path, int flags, ...) {
  mode_t mode = 0;
  if (wants_mode(flags)) {
    va_list ap;
    va_start(ap, flags);
    mode = (mode_t)va_arg(ap, int);
    va_end(ap);
  }
  bool h;
  int r = open_common(dirfd, path, flags, mode, &h);
  return h ? r : REAL(openat)(dirfd, path, flags, mode);
}

GPUEMU_EXPORT int openat64(int dirfd, const char* path, int flags, ...) {
  mode_t mode = 0;
  if (wants_mode(flags)) {
    va_list ap;
    va_start(ap, flags);
    mode = (mode_t)va_arg(ap, int);
    va_end(ap);
  }
  bool h;
  int r = open_common(dirfd, path, flags, mode, &h);
  return h ? r : REAL(openat64)(dirfd, path, flags, mode);
}

GPUEMU_EXPORT int __open_2(const char* path, int flags) {
  bool h;
  int r = open_common(AT_FDCWD, path, flags, 0, &h);
  return h ? r : REAL(__open_2)(path, flags);
}

GPUEMU_EXPORT int __open64_2(const char* path, int flags) {
  bool h;
  int r = open_common(AT_FDCWD, path, flags, 0, &h);
  return h ? r : REAL(__open64_2)(path, flags);
}

GPUEMU_EXPORT int __openat_2(int dirfd, const char* path, int flags) {
  bool h;
  int r = open_common(dirfd, path, flags, 0, &h);
  return h ? r : REAL(__openat_2)(dirfd, path, flags);
}

GPUEMU_EXPORT int __openat64_2(int dirfd, const char* path, int flags) {
  bool h;
  int r = open_common(dirfd, path, flags, 0, &h);
  return h ? r : REAL(__openat64_2)(dirfd, path, flags);
}

// --- fopen ----------------------------------------------------------------------
GPUEMU_EXPORT FILE* fopen(const char* path, const char* mode) { return fopen_common(path, mode, REAL(fopen)); }
GPUEMU_EXPORT FILE* fopen64(const char* path, const char* mode) { return fopen_common(path, mode, REAL(fopen64)); }

GPUEMU_EXPORT FILE* freopen(const char* path, const char* mode, FILE* f) {
  Xlat x;
  if (!vfs::translate(AT_FDCWD, path, x)) return REAL(freopen)(path, mode, f);
  Guard g;
  return REAL(freopen)(x.path, mode, f);
}

GPUEMU_EXPORT FILE* freopen64(const char* path, const char* mode, FILE* f) {
  Xlat x;
  if (!vfs::translate(AT_FDCWD, path, x)) return REAL(freopen64)(path, mode, f);
  Guard g;
  return REAL(freopen64)(x.path, mode, f);
}

// --- stat -------------------------------------------------------------------------
GPUEMU_EXPORT int stat(const char* path, struct stat* st) noexcept { return fstatat_common(AT_FDCWD, path, st, 0); }
GPUEMU_EXPORT int stat64(const char* path, struct stat64* st) noexcept { return fstatat_common(AT_FDCWD, path, st, 0); }
GPUEMU_EXPORT int lstat(const char* path, struct stat* st) noexcept {
  return fstatat_common(AT_FDCWD, path, st, AT_SYMLINK_NOFOLLOW);
}
GPUEMU_EXPORT int lstat64(const char* path, struct stat64* st) noexcept {
  return fstatat_common(AT_FDCWD, path, st, AT_SYMLINK_NOFOLLOW);
}
GPUEMU_EXPORT int fstatat(int dirfd, const char* path, struct stat* st, int flags) noexcept {
  return fstatat_common(dirfd, path, st, flags);
}
GPUEMU_EXPORT int fstatat64(int dirfd, const char* path, struct stat64* st, int flags) noexcept {
  return fstatat_common(dirfd, path, st, flags);
}
GPUEMU_EXPORT int fstat(int fd, struct stat* st) noexcept {
  int r = REAL(fstat)(fd, st);
  if (r == 0) vfs::patch_stat(st);
  return r;
}
GPUEMU_EXPORT int fstat64(int fd, struct stat64* st) noexcept {
  int r = REAL(fstat64)(fd, st);
  if (r == 0) vfs::patch_stat((struct stat*)st);
  return r;
}

GPUEMU_EXPORT int statx(int dirfd, const char* path, int flags, unsigned int mask, struct statx* stx) noexcept {
  auto fn = REAL(statx);
  Xlat x;
  int r;
  if (path && path[0] && vfs::translate(dirfd, path, x)) {
    Guard g;
    r = fn ? fn(AT_FDCWD, x.path, flags, mask, stx) : (int)syscall(SYS_statx, AT_FDCWD, x.path, flags, mask, stx);
  } else {
    r = fn ? fn(dirfd, path, flags, mask, stx) : (int)syscall(SYS_statx, dirfd, path, flags, mask, stx);
  }
  if (r == 0) vfs::patch_statx(stx);
  return r;
}

// Anciennes interfaces (binaires liés contre glibc < 2.33). Sur x86_64,
// struct stat == struct stat64 == structure du noyau.
GPUEMU_EXPORT int __xstat(int, const char* path, struct stat* st) noexcept { return fstatat_common(AT_FDCWD, path, st, 0); }
GPUEMU_EXPORT int __xstat64(int, const char* path, struct stat64* st) noexcept {
  return fstatat_common(AT_FDCWD, path, st, 0);
}
GPUEMU_EXPORT int __lxstat(int, const char* path, struct stat* st) noexcept {
  return fstatat_common(AT_FDCWD, path, st, AT_SYMLINK_NOFOLLOW);
}
GPUEMU_EXPORT int __lxstat64(int, const char* path, struct stat64* st) noexcept {
  return fstatat_common(AT_FDCWD, path, st, AT_SYMLINK_NOFOLLOW);
}
GPUEMU_EXPORT int __fxstat(int, int fd, struct stat* st) noexcept { return fstat(fd, st); }
GPUEMU_EXPORT int __fxstat64(int, int fd, struct stat64* st) noexcept { return fstat64(fd, st); }
GPUEMU_EXPORT int __fxstatat(int, int dirfd, const char* path, struct stat* st, int flags) noexcept {
  return fstatat_common(dirfd, path, st, flags);
}
GPUEMU_EXPORT int __fxstatat64(int, int dirfd, const char* path, struct stat64* st, int flags) noexcept {
  return fstatat_common(dirfd, path, st, flags);
}

// --- access -------------------------------------------------------------------------
GPUEMU_EXPORT int access(const char* path, int mode) noexcept {
  Xlat x;
  if (vfs::translate(AT_FDCWD, path, x)) {
    Guard g;
    return REAL(access)(x.path, mode);
  }
  return REAL(access)(path, mode);
}
GPUEMU_EXPORT int faccessat(int dirfd, const char* path, int mode, int flags) noexcept {
  return access_common(dirfd, path, mode, flags);
}
GPUEMU_EXPORT int eaccess(const char* path, int mode) noexcept {
  Xlat x;
  if (vfs::translate(AT_FDCWD, path, x)) {
    Guard g;
    return REAL(eaccess)(x.path, mode);
  }
  return REAL(eaccess)(path, mode);
}
GPUEMU_EXPORT int euidaccess(const char* path, int mode) noexcept {
  Xlat x;
  if (vfs::translate(AT_FDCWD, path, x)) {
    Guard g;
    return REAL(euidaccess)(x.path, mode);
  }
  return REAL(euidaccess)(path, mode);
}

// --- readlink -----------------------------------------------------------------------
// Les résultats pointant dans l'arbre factice (ex. /proc/self/fd/N) sont
// retraduits en chemins virtuels.
GPUEMU_EXPORT ssize_t readlink(const char* path, char* buf, size_t len) noexcept {
  Xlat x;
  if (vfs::translate(AT_FDCWD, path, x)) {
    Guard g;
    return REAL(readlink)(x.path, buf, len);
  }
  ssize_t r = REAL(readlink)(path, buf, len);
  if (r > 0 && path && strncmp(path, "/proc/", 6) == 0) r = (ssize_t)vfs::unmap_path(buf, (size_t)r);
  return r;
}

GPUEMU_EXPORT ssize_t readlinkat(int dirfd, const char* path, char* buf, size_t len) noexcept {
  Xlat x;
  if (vfs::translate(dirfd, path, x)) {
    Guard g;
    return REAL(readlinkat)(AT_FDCWD, x.path, buf, len);
  }
  ssize_t r = REAL(readlinkat)(dirfd, path, buf, len);
  if (r > 0 && path && strncmp(path, "/proc/", 6) == 0) r = (ssize_t)vfs::unmap_path(buf, (size_t)r);
  return r;
}

GPUEMU_EXPORT ssize_t __readlink_chk(const char* path, char* buf, size_t len, size_t buflen) noexcept {
  Xlat x;
  if (vfs::translate(AT_FDCWD, path, x)) {
    Guard g;
    return REAL(__readlink_chk)(x.path, buf, len, buflen);
  }
  ssize_t r = REAL(__readlink_chk)(path, buf, len, buflen);
  if (r > 0 && path && strncmp(path, "/proc/", 6) == 0) r = (ssize_t)vfs::unmap_path(buf, (size_t)r);
  return r;
}

GPUEMU_EXPORT ssize_t __readlinkat_chk(int dirfd, const char* path, char* buf, size_t len, size_t buflen) noexcept {
  Xlat x;
  if (vfs::translate(dirfd, path, x)) {
    Guard g;
    return REAL(__readlinkat_chk)(AT_FDCWD, x.path, buf, len, buflen);
  }
  ssize_t r = REAL(__readlinkat_chk)(dirfd, path, buf, len, buflen);
  if (r > 0 && path && strncmp(path, "/proc/", 6) == 0) r = (ssize_t)vfs::unmap_path(buf, (size_t)r);
  return r;
}

// --- realpath -----------------------------------------------------------------------
// La realpath() de la glibc utilise des appels internes (non interceptables) :
// on refait la résolution nous-mêmes pour les chemins concernés.
GPUEMU_EXPORT char* realpath(const char* path, char* resolved) noexcept {
  if (!path || vfs::t_guard || vfs::g_state.load(std::memory_order_relaxed) == vfs::ST_OFF)
    return REAL(realpath)(path, resolved);
  char absbuf[PATH_MAX];
  const char* abs = path;
  if (path[0] != '/') {
    if (!path[0] || !vfs::cwd_compose(path, absbuf, sizeof absbuf)) {
      char* r = REAL(realpath)(path, resolved);
      if (r) {
        size_t n = vfs::unmap_path(r, strlen(r));
        r[n] = 0;
      }
      return r;
    }
    abs = absbuf;
  }
  if (!fakefs::path_maybe_concerned(abs) || !vfs::ensure_ready()) return REAL(realpath)(path, resolved);
  Guard g;
  char out[PATH_MAX];
  try {
    if (!vfs::virtual_realpath(abs, out, sizeof out)) return nullptr;
  } catch (...) {
    errno = ENOMEM;
    return nullptr;
  }
  if (resolved) {
    memcpy(resolved, out, strlen(out) + 1);
    return resolved;
  }
  return strdup(out);
}

GPUEMU_EXPORT char* __realpath_chk(const char* path, char* resolved, size_t resolvedlen) noexcept {
  if (resolved && resolvedlen < PATH_MAX) return REAL(__realpath_chk)(path, resolved, resolvedlen);  // __chk_fail
  return realpath(path, resolved);
}

GPUEMU_EXPORT char* canonicalize_file_name(const char* path) noexcept { return realpath(path, nullptr); }

// --- répertoires --------------------------------------------------------------------
GPUEMU_EXPORT DIR* opendir(const char* name) {
  Xlat x;
  if (!vfs::translate(AT_FDCWD, name, x)) return REAL(opendir)(name);
  Guard g;
  DIR* d = REAL(opendir)(x.path);
  if (d) {
    int saved = errno;
    setup_dir(d, x.cls, x.node);
    errno = saved;
  }
  return d;
}

GPUEMU_EXPORT DIR* fdopendir(int fd) {
  DIR* d = REAL(fdopendir)(fd);
  if (!d || vfs::t_guard || vfs::g_state.load(std::memory_order_acquire) != vfs::ST_READY) return d;
  int node = vfs::tracked_node(fd);
  if (node >= 0) {
    Guard g;
    int saved = errno;
    setup_dir(d, vfs::C_MERGE, node);
    errno = saved;
  }
  return d;
}

GPUEMU_EXPORT struct dirent* readdir(DIR* d) {
  MergeDir* m = mdir_find(d);
  if (__builtin_expect(m == nullptr, 1)) return REAL(readdir)(d);
  return (struct dirent*)merged_next(m);
}

GPUEMU_EXPORT struct dirent64* readdir64(DIR* d) {
  MergeDir* m = mdir_find(d);
  if (__builtin_expect(m == nullptr, 1)) return REAL(readdir64)(d);
  return merged_next(m);
}

GPUEMU_EXPORT int readdir_r(DIR* d, struct dirent* entry, struct dirent** result) {
  MergeDir* m = mdir_find(d);
  if (m == nullptr) return REAL(readdir_r)(d, entry, result);
  int saved = errno;
  errno = 0;
  struct dirent64* e = merged_next(m);
  int err = errno;
  errno = saved;
  if (!e) {
    *result = nullptr;
    return err;
  }
  memcpy(entry, e, offsetof(struct dirent64, d_name) + strlen(e->d_name) + 1);
  *result = entry;
  return 0;
}

GPUEMU_EXPORT int readdir64_r(DIR* d, struct dirent64* entry, struct dirent64** result) {
  return readdir_r(d, (struct dirent*)entry, (struct dirent**)result);
}

GPUEMU_EXPORT int closedir(DIR* d) {
  if (d && vfs::g_state.load(std::memory_order_relaxed) == vfs::ST_READY) {
    if (MergeDir* m = mdir_remove(d)) free(m);
    vfs::untrack_fd(dirfd(d));
  }
  return REAL(closedir)(d);
}

GPUEMU_EXPORT void rewinddir(DIR* d) noexcept {
  REAL(rewinddir)(d);
  if (MergeDir* m = mdir_find(d)) {
    m->real_done = false;
    m->pos = 0;
  }
}

// scandir : la version glibc utilise opendir/readdir internes (non interceptés).
namespace {
using filter_fn = int (*)(const struct dirent*);
using compar_fn = int (*)(const struct dirent**, const struct dirent**);

int scandir_impl(const char* dir, struct dirent*** namelist, filter_fn filter, compar_fn compar) {
  DIR* d = opendir(dir);
  if (!d) return -1;
  size_t n = 0, cap = 0;
  struct dirent** list = nullptr;
  int saved = errno;
  struct dirent* e;
  while ((e = readdir(d)) != nullptr) {
    if (filter && !filter(e)) continue;
    if (n == cap) {
      cap = cap ? cap * 2 : 32;
      auto* nl = (struct dirent**)realloc(list, cap * sizeof *list);
      if (!nl) goto fail;
      list = nl;
    }
    {
      auto* c = (struct dirent*)malloc(sizeof(struct dirent));
      if (!c) goto fail;
      memcpy(c, e, offsetof(struct dirent, d_name) + strlen(e->d_name) + 1);
      c->d_reclen = sizeof(struct dirent);
      list[n++] = c;
    }
  }
  closedir(d);
  if (compar && n > 1) qsort(list, n, sizeof *list, (int (*)(const void*, const void*))compar);
  errno = saved;
  *namelist = list;
  return (int)n;
fail:
  for (size_t i = 0; i < n; i++) free(list[i]);
  free(list);
  closedir(d);
  errno = ENOMEM;
  return -1;
}
}  // namespace

GPUEMU_EXPORT int scandir(const char* dir, struct dirent*** namelist, filter_fn filter, compar_fn compar) {
  Xlat x;
  if (!vfs::translate(AT_FDCWD, dir, x)) return REAL(scandir)(dir, namelist, filter, compar);
  return scandir_impl(dir, namelist, filter, compar);
}

GPUEMU_EXPORT int scandir64(const char* dir, struct dirent64*** namelist, int (*filter)(const struct dirent64*),
                            int (*compar)(const struct dirent64**, const struct dirent64**)) {
  Xlat x;
  if (!vfs::translate(AT_FDCWD, dir, x)) return REAL(scandir64)(dir, namelist, filter, compar);
  return scandir_impl(dir, (struct dirent***)namelist, (filter_fn)filter, (compar_fn)compar);
}

// glob : la version glibc lit les répertoires en interne ; pour les motifs
// concernés on lui fournit nos fonctions via GLOB_ALTDIRFUNC.
namespace {
void* glob_opendir(const char* p) { return opendir(p); }
struct dirent* glob_readdir(void* d) { return readdir((DIR*)d); }
struct dirent64* glob_readdir64(void* d) { return readdir64((DIR*)d); }
void glob_closedir(void* d) { closedir((DIR*)d); }
}  // namespace

GPUEMU_EXPORT int glob(const char* pattern, int flags, int (*errfunc)(const char*, int), glob_t* pglob) noexcept {
  if (!vfs::t_guard && !(flags & GLOB_ALTDIRFUNC) && glob_concerned(pattern) && vfs::ensure_ready()) {
    pglob->gl_opendir = &glob_opendir;
    pglob->gl_readdir = &glob_readdir;
    pglob->gl_closedir = &glob_closedir;
    pglob->gl_stat = &stat;
    pglob->gl_lstat = &lstat;
    flags |= GLOB_ALTDIRFUNC;
  }
  return REAL(glob)(pattern, flags, errfunc, pglob);
}

GPUEMU_EXPORT int glob64(const char* pattern, int flags, int (*errfunc)(const char*, int), glob64_t* pglob) noexcept {
  if (!vfs::t_guard && !(flags & GLOB_ALTDIRFUNC) && glob_concerned(pattern) && vfs::ensure_ready()) {
    pglob->gl_opendir = &glob_opendir;
    pglob->gl_readdir = &glob_readdir64;
    pglob->gl_closedir = &glob_closedir;
    pglob->gl_stat = &stat64;
    pglob->gl_lstat = &lstat64;
    flags |= GLOB_ALTDIRFUNC;
  }
  return REAL(glob64)(pattern, flags, errfunc, pglob);
}

// --- répertoire courant ---------------------------------------------------------------
GPUEMU_EXPORT int chdir(const char* path) noexcept {
  Xlat x;
  int r;
  if (vfs::translate(AT_FDCWD, path, x) && x.cls == vfs::C_FAKE) {
    Guard g;
    r = REAL(chdir)(x.path);
  } else {
    r = REAL(chdir)(path);
  }
  if (r == 0) vfs::cwd_changed();
  return r;
}

GPUEMU_EXPORT int fchdir(int fd) noexcept {
  int r = REAL(fchdir)(fd);
  if (r == 0) vfs::cwd_changed();
  return r;
}

GPUEMU_EXPORT char* getcwd(char* buf, size_t size) noexcept {
  char* r = REAL(getcwd)(buf, size);
  if (r) {
    size_t n = vfs::unmap_path(r, strlen(r));
    r[n] = 0;
  }
  return r;
}

GPUEMU_EXPORT char* __getcwd_chk(char* buf, size_t size, size_t buflen) noexcept {
  char* r = REAL(__getcwd_chk)(buf, size, buflen);
  if (r) {
    size_t n = vfs::unmap_path(r, strlen(r));
    r[n] = 0;
  }
  return r;
}

// --- statfs / statvfs : un chemin émulé rapporte le système de fichiers virtuel -----------
GPUEMU_EXPORT int statfs(const char* path, struct statfs* buf) noexcept {
  Xlat x;
  const char* p = statfs_target(path, x);
  return REAL(statfs)(p, buf);
}
GPUEMU_EXPORT int statfs64(const char* path, struct statfs64* buf) noexcept {
  Xlat x;
  const char* p = statfs_target(path, x);
  return REAL(statfs64)(p, buf);
}
GPUEMU_EXPORT int statvfs(const char* path, struct statvfs* buf) noexcept {
  Xlat x;
  const char* p = statfs_target(path, x);
  return REAL(statvfs)(p, buf);
}
GPUEMU_EXPORT int statvfs64(const char* path, struct statvfs64* buf) noexcept {
  Xlat x;
  const char* p = statfs_target(path, x);
  return REAL(statvfs64)(p, buf);
}

}  // extern "C"

// ===========================================================================
// Constructeur : résolution anticipée des symboles réels + gestion de fork()
// ===========================================================================
namespace {
void atfork_child_all() {
  vfs::atfork_child();
  g_mlock.clear(std::memory_order_release);
}

__attribute__((constructor)) void gpuemu_preload_ctor() {
  real::resolve_all();
  pthread_atfork(nullptr, nullptr, &atfork_child_all);
}
}  // namespace
