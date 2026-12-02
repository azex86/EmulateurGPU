// gpuemu — accès aux « vraies » fonctions libc (dlsym RTLD_NEXT, résolution paresseuse)
//
// Chaque symbole est un pointeur atomique initialisé statiquement à nullptr
// (aucun constructeur global) : utilisable même si un autre constructeur de
// bibliothèque appelle une fonction interceptée avant le nôtre.
#pragma once
#include <sys/stat.h>
#include <sys/types.h>

#include <atomic>

// Variantes « fortifiées » et anciennes interfaces stat de la glibc : non
// déclarées par les en-têtes lorsque _FORTIFY_SOURCE est désactivé (c'est le
// cas pour cette bibliothèque, qui définit elle-même open, readlink...).
extern "C" {
int __open_2(const char* path, int flags);
int __open64_2(const char* path, int flags);
int __openat_2(int dirfd, const char* path, int flags);
int __openat64_2(int dirfd, const char* path, int flags);
ssize_t __readlink_chk(const char* path, char* buf, size_t len, size_t buflen) noexcept;
ssize_t __readlinkat_chk(int dirfd, const char* path, char* buf, size_t len, size_t buflen) noexcept;
char* __realpath_chk(const char* path, char* resolved, size_t resolvedlen) noexcept;
char* __getcwd_chk(char* buf, size_t size, size_t buflen) noexcept;
int __xstat(int ver, const char* path, struct stat* st) noexcept;
int __xstat64(int ver, const char* path, struct stat64* st) noexcept;
int __lxstat(int ver, const char* path, struct stat* st) noexcept;
int __lxstat64(int ver, const char* path, struct stat64* st) noexcept;
int __fxstat(int ver, int fd, struct stat* st) noexcept;
int __fxstat64(int ver, int fd, struct stat64* st) noexcept;
int __fxstatat(int ver, int dirfd, const char* path, struct stat* st, int flags) noexcept;
int __fxstatat64(int ver, int dirfd, const char* path, struct stat64* st, int flags) noexcept;
}

namespace gpuemu::real {

void* resolve(const char* name);

struct Sym {
  const char* name;
  std::atomic<void*> p;
  void* get() {
    void* v = p.load(std::memory_order_acquire);
    if (__builtin_expect(v == nullptr, 0)) {
      v = resolve(name);
      p.store(v, std::memory_order_release);
    }
    return v;
  }
};

// Liste des symboles interceptés dont on peut avoir besoin de la version réelle.
#define GPUEMU_REAL_SYMBOLS(X)                                                                          \
  X(open) X(open64) X(openat) X(openat64) X(__open_2) X(__open64_2) X(__openat_2) X(__openat64_2)       \
  X(fopen) X(fopen64) X(freopen) X(freopen64)                                                           \
  X(stat) X(stat64) X(lstat) X(lstat64) X(fstat) X(fstat64) X(fstatat) X(fstatat64) X(statx)            \
  X(access) X(faccessat) X(eaccess) X(euidaccess)                                                       \
  X(readlink) X(readlinkat) X(__readlink_chk) X(__readlinkat_chk)                                       \
  X(realpath) X(__realpath_chk) X(canonicalize_file_name)                                               \
  X(opendir) X(fdopendir) X(readdir) X(readdir64) X(readdir_r) X(readdir64_r) X(closedir) X(rewinddir)  \
  X(scandir) X(scandir64) X(glob) X(glob64)                                                             \
  X(chdir) X(fchdir) X(getcwd) X(__getcwd_chk)                                                          \
  X(statfs) X(statfs64) X(statvfs) X(statvfs64)

#define GPUEMU_DECLARE_SYM(n) extern Sym n##_;
GPUEMU_REAL_SYMBOLS(GPUEMU_DECLARE_SYM)
#undef GPUEMU_DECLARE_SYM

// Résout tous les symboles d'un coup (appelé depuis le constructeur de la bibliothèque).
void resolve_all();

}  // namespace gpuemu::real

// REAL(open)(...) : appelle la vraie fonction `open`.
#define REAL(n) ((decltype(&::n))::gpuemu::real::n##_.get())
