// gpuemu — petites entrées/sorties par appels système bruts
//
// Utilisées par le générateur d'arbre et par la bibliothèque LD_PRELOAD :
// elles ne passent JAMAIS par les fonctions libc interceptées (open, stat,
// opendir...), ce qui évite toute récursion et rend le comportement identique
// avec ou sans préchargement.
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdint>
#include <string>
#include <vector>

namespace gpuemu::rawio {

inline int open_at(int dirfd, const char* path, int flags, int mode = 0) {
  return (int)syscall(SYS_openat, dirfd, path, flags | O_CLOEXEC, mode);
}
inline int open(const char* path, int flags, int mode = 0) { return open_at(AT_FDCWD, path, flags, mode); }
inline int close(int fd) { return (int)syscall(SYS_close, fd); }
inline long read(int fd, void* buf, size_t n) { return syscall(SYS_read, fd, buf, n); }
inline long write(int fd, const void* buf, size_t n) { return syscall(SYS_write, fd, buf, n); }

// lstat (follow=false) ou stat (follow=true)
inline bool stat_path(const char* path, struct stat* st, bool follow) {
  return syscall(SYS_newfstatat, AT_FDCWD, path, st, follow ? 0 : AT_SYMLINK_NOFOLLOW) == 0;
}
inline bool exists(const char* path, bool follow = false) {
  struct stat st;
  return stat_path(path, &st, follow);
}
inline bool is_dir(const char* path, bool follow) {
  struct stat st;
  return stat_path(path, &st, follow) && S_ISDIR(st.st_mode);
}

// Lit un fichier entier (limite de taille raisonnable pour sysfs/procfs).
bool read_file(const char* path, std::string& out, size_t max = 1 << 20);
// Écrit tout le tampon ; false en cas d'erreur.
bool write_all(int fd, const void* data, size_t n);
// Liste un répertoire (sans "." ni "..").
std::vector<std::string> list_dir(const char* path);
// Supprime récursivement un dossier (ne suit pas les liens).
void remove_tree(const std::string& path);
// mkdir -p (mode appliqué aux dossiers créés).
bool mkdirs(const std::string& path, int mode);
// getcwd brut ("" en cas d'échec).
std::string getcwd();

}  // namespace gpuemu::rawio
