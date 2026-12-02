// gpuemu — faux arbre sysfs : entrées/sorties brutes, filtre de chemins,
// matérialisation atomique sur disque et contenu dynamique.
#include <errno.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "fakefs.h"
#include "gpuemu/common.h"
#include "gpuemu/devices.h"
#include "gpuemu/shared_state.h"
#include "rawio.h"

namespace gpuemu {

// ===========================================================================
// rawio
// ===========================================================================
namespace rawio {

bool read_file(const char* path, std::string& out, size_t max) {
  out.clear();
  int fd = open(path, O_RDONLY);
  if (fd < 0) return false;
  char buf[8192];
  while (out.size() < max) {
    long n = read(fd, buf, sizeof buf);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    out.append(buf, (size_t)n);
  }
  close(fd);
  return true;
}

bool write_all(int fd, const void* data, size_t n) {
  const char* p = (const char*)data;
  while (n > 0) {
    long w = write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return false;
    p += w;
    n -= (size_t)w;
  }
  return true;
}

namespace {
struct linux_dirent64 {
  uint64_t d_ino;
  int64_t d_off;
  unsigned short d_reclen;
  unsigned char d_type;
  char d_name[];
};
}  // namespace

std::vector<std::string> list_dir(const char* path) {
  std::vector<std::string> out;
  int fd = open(path, O_RDONLY | O_DIRECTORY);
  if (fd < 0) return out;
  alignas(8) char buf[16384];
  while (true) {
    long n = syscall(SYS_getdents64, fd, buf, sizeof buf);
    if (n <= 0) break;
    for (long off = 0; off < n;) {
      auto* d = (linux_dirent64*)(buf + off);
      if (strcmp(d->d_name, ".") && strcmp(d->d_name, "..")) out.emplace_back(d->d_name);
      off += d->d_reclen;
    }
  }
  close(fd);
  return out;
}

void remove_tree(const std::string& path) {
  struct stat st;
  if (!stat_path(path.c_str(), &st, false)) return;
  if (S_ISDIR(st.st_mode)) {
    // Les dossiers de l'arbre sont en 0755 ; on s'assure quand même de pouvoir y écrire.
    syscall(SYS_fchmodat, AT_FDCWD, path.c_str(), 0700);
    for (auto& n : list_dir(path.c_str())) remove_tree(path + "/" + n);
    syscall(SYS_unlinkat, AT_FDCWD, path.c_str(), AT_REMOVEDIR);
  } else {
    syscall(SYS_unlinkat, AT_FDCWD, path.c_str(), 0);
  }
}

bool mkdirs(const std::string& path, int mode) {
  if (path.empty()) return false;
  for (size_t i = 1; i <= path.size(); i++) {
    if (i == path.size() || path[i] == '/') {
      std::string p = path.substr(0, i);
      if (syscall(SYS_mkdirat, AT_FDCWD, p.c_str(), mode) != 0 && errno != EEXIST) return false;
    }
  }
  return is_dir(path.c_str(), true);
}

std::string getcwd() {
  char buf[4096];
  long n = syscall(SYS_getcwd, buf, sizeof buf);
  if (n <= 0) return "";
  return std::string(buf);
}

}  // namespace rawio

namespace fakefs {

// ===========================================================================
// Filtre textuel des chemins
// ===========================================================================
namespace {

// Sous-arbres pouvant contenir des entrées émulées (préfixe suivi de '/' ou fin).
const char* const kRoots[] = {
    "/sys/bus/pci/devices", "/sys/bus/pci/drivers", "/sys/devices/pci0000:00", "/sys/devices/virtual/kfd",
    "/sys/class/drm",       "/sys/class/kfd",       "/sys/class/hwmon",        "/sys/dev/char",
    "/sys/kernel/iommu_groups", "/sys/module/amdgpu", "/sys/module/i915",      "/sys/module/xe",
    "/dev/dri",             "/dev/kfd",             "/proc/driver",            "/proc/modules",
};
// Préfixes sans contrainte de frontière (nvidia0, nvidiactl, nvidia-uvm, nvidia_drm...).
const char* const kLoose[] = {"/dev/nvidia", "/sys/module/nvidia"};
// Ancêtres des sous-arbres (égalité stricte) : utiles pour la fusion de
// répertoires et la résolution relative à un descripteur de dossier.
const char* const kAncestors[] = {"/sys",        "/sys/bus",   "/sys/bus/pci", "/sys/devices", "/sys/devices/virtual",
                                  "/sys/class",  "/sys/dev",   "/sys/kernel",  "/sys/module",  "/dev"};

inline bool starts_with_bounded(const char* p, const char* pfx) {
  size_t n = strlen(pfx);
  return strncmp(p, pfx, n) == 0 && (p[n] == '\0' || p[n] == '/');
}

// Égalité au '/' final près ("/dev" == "/dev/" == "/dev//").
inline bool equals_dir(const char* p, const char* d) {
  size_t n = strlen(d);
  if (strncmp(p, d, n) != 0) return false;
  for (p += n; *p; p++)
    if (*p != '/') return false;
  return true;
}

}  // namespace

bool path_maybe_concerned(const char* p) {
  if (!p || p[0] != '/') return false;
  // Rejet immédiat de l'immense majorité des chemins (/usr, /home, /etc, /tmp...).
  char c = p[1];
  if (c == 's') {
    if (strncmp(p, "/sys", 4) != 0 || (p[4] != '/' && p[4] != '\0')) return false;
  } else if (c == 'd') {
    if (strncmp(p, "/dev", 4) != 0 || (p[4] != '/' && p[4] != '\0')) return false;
    if (p[4] == '/' && (p[5] == 's' || p[5] == 'p' || p[5] == 'f' || p[5] == 't' || p[5] == 'u' || p[5] == 'z'))
      return false;  // /dev/shm, /dev/pts, /dev/fd, /dev/tty*, /dev/urandom, /dev/zero... (jamais émulés)
  } else if (c == 'p') {
    if (strncmp(p, "/proc/", 6) != 0) return false;
  } else {
    return false;
  }
  for (const char* r : kRoots)
    if (starts_with_bounded(p, r)) return true;
  for (const char* r : kLoose)
    if (strncmp(p, r, strlen(r)) == 0) return true;
  for (const char* r : kAncestors)
    if (equals_dir(p, r)) return true;
  return false;
}

// ===========================================================================
// Dossier de base
// ===========================================================================
bool base_dir(std::string* dir, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  uid_t uid = getuid();
  const char* o = getenv("GPUEMU_FAKEFS_DIR");
  if (o && *o) {
    if (!rawio::mkdirs(o, 0700)) return fail(std::string("impossible de créer ") + o);
    *dir = o;
    return true;
  }
  const char* x = getenv("XDG_RUNTIME_DIR");
  if (x && *x && x[0] == '/') {
    struct stat st;
    if (rawio::stat_path(x, &st, true) && S_ISDIR(st.st_mode) && st.st_uid == uid &&
        syscall(SYS_faccessat, AT_FDCWD, x, W_OK) == 0) {
      std::string b = std::string(x) + "/gpuemu";
      if (rawio::mkdirs(b, 0700)) {
        *dir = b;
        return true;
      }
    }
  }
  // Repli dans /tmp : dossier privé, on vérifie qu'il nous appartient
  // (protection contre un lien symbolique ou un dossier préparé par un tiers).
  std::string b = "/tmp/gpuemu-" + std::to_string(uid);
  syscall(SYS_mkdirat, AT_FDCWD, b.c_str(), 0700);
  struct stat st;
  if (!rawio::stat_path(b.c_str(), &st, false)) return fail("impossible de créer " + b);
  if (!S_ISDIR(st.st_mode) || st.st_uid != uid || (st.st_mode & 077) != 0)
    return fail(b + " n'est pas un dossier privé appartenant à l'utilisateur");
  *dir = b;
  return true;
}

// ===========================================================================
// Matérialisation
// ===========================================================================
namespace {

bool write_node(const std::string& root, const Node& n, std::string* err) {
  std::string full = root + n.path;
  switch (n.type) {
    case NodeType::Hidden:
      return true;  // rien sur disque : le preload répond ENOENT
    case NodeType::Dir:
      if (syscall(SYS_mkdirat, AT_FDCWD, full.c_str(), 0755) != 0 && errno != EEXIST) {
        if (err) *err = "mkdir " + full + " : " + strerror(errno);
        return false;
      }
      return true;
    case NodeType::Symlink:
      if (syscall(SYS_symlinkat, n.data.c_str(), AT_FDCWD, full.c_str()) != 0) {
        if (err) *err = "symlink " + full + " : " + strerror(errno);
        return false;
      }
      return true;
    case NodeType::File:
    case NodeType::CharDev: {
      int fd = rawio::open(full.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
      if (fd < 0) {
        if (err) *err = "création de " + full + " : " + strerror(errno);
        return false;
      }
      // Les attributs sysfs réels appartiennent à root : un utilisateur ne peut
      // pas y écrire. On retire donc les droits d'écriture des fichiers
      // ordinaires (ce qui protège aussi l'arbre partagé). Les faux
      // périphériques gardent leurs droits (access(W_OK), open(O_RDWR)).
      const unsigned mode = n.type == NodeType::CharDev ? (n.mode & 07777u) : (n.mode & 07555u);
      bool ok = rawio::write_all(fd, n.data.data(), n.data.size());
      ok = ok && syscall(SYS_fchmod, fd, mode) == 0;
      rawio::close(fd);
      if (!ok && err) *err = "écriture de " + full + " : " + strerror(errno);
      return ok;
    }
  }
  return false;
}

bool write_tree(const Tree& t, const std::string& root, std::string* err) {
  if (syscall(SYS_mkdirat, AT_FDCWD, root.c_str(), 0755) != 0) {
    if (err) *err = "mkdir " + root + " : " + strerror(errno);
    return false;
  }
  for (const Node& n : t.nodes)
    if (!write_node(root, n, err)) return false;
  // Marqueur de complétude (hors de l'espace virtuel : la racine "/" n'est
  // jamais redirigée) + petit résumé pour le diagnostic.
  std::string summary = "gpuemu fakefs " + t.hash + "\n";
  for (auto& d : emu_devices())
    summary += format("%d %s %s card%d renderD%d\n", d.index, d.profile->id.c_str(), d.pci_bus_id.c_str(), d.drm_card,
                      d.drm_render);
  std::string marker = root + "/.gpuemu-complete";
  int fd = rawio::open(marker.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0444);
  if (fd < 0) {
    if (err) *err = "création du marqueur : " + std::string(strerror(errno));
    return false;
  }
  bool ok = rawio::write_all(fd, summary.data(), summary.size());
  rawio::close(fd);
  return ok;
}

// Met à jour la date du marqueur (= « arbre utilisé récemment »). Sert aussi
// de test d'existence : un seul appel système sur le chemin rapide.
bool touch_marker(const std::string& marker) {
  return syscall(SYS_utimensat, AT_FDCWD, marker.c_str(), nullptr, 0) == 0 || rawio::exists(marker.c_str());
}

// Ramasse-miettes prudent, exécuté seulement quand un nouvel arbre est créé :
// supprime les arbres d'autres configurations inutilisés depuis 3 jours et les
// dossiers temporaires abandonnés (processus tué pendant la génération).
void collect_old_trees(const std::string& base, const std::string& keep) {
  struct timespec now;
  clock_gettime(CLOCK_REALTIME, &now);
  for (auto& n : rawio::list_dir(base.c_str())) {
    const std::string p = base + "/" + n;
    if (p == keep) continue;
    struct stat st;
    if (n.rfind("fakefs-", 0) == 0) {
      if (rawio::stat_path((p + "/.gpuemu-complete").c_str(), &st, false)) {
        if (now.tv_sec - st.st_mtim.tv_sec > 3 * 24 * 3600) rawio::remove_tree(p);
      } else if (rawio::stat_path(p.c_str(), &st, false) && now.tv_sec - st.st_mtim.tv_sec > 3600) {
        rawio::remove_tree(p);
      }
    } else if (n.rfind(".tmp-", 0) == 0) {
      if (rawio::stat_path(p.c_str(), &st, false) && now.tv_sec - st.st_mtim.tv_sec > 3600) rawio::remove_tree(p);
    }
  }
}

}  // namespace

bool materialize(const Tree& t, std::string* dir, std::string* err) {
  std::string base;
  if (!base_dir(&base, err)) return false;
  const std::string final_dir = base + "/fakefs-" + t.hash;
  const std::string marker = final_dir + "/.gpuemu-complete";
  if (touch_marker(marker)) {
    if (dir) *dir = final_dir;
    return true;
  }

  // Verrou consultatif : évite que 32 processus lancés en parallèle génèrent
  // tous l'arbre. La correction ne dépend pas du verrou (rename atomique).
  std::string lock = base + "/.lock";
  int lfd = rawio::open(lock.c_str(), O_RDWR | O_CREAT, 0600);
  if (lfd >= 0) flock(lfd, LOCK_EX);

  bool ok = true, created = false;
  if (!rawio::exists(marker.c_str())) {
    // Dossier final présent mais sans marqueur : reste d'une ancienne version, on le retire.
    if (rawio::exists(final_dir.c_str())) rawio::remove_tree(final_dir);
    std::string tmp = format("%s/.tmp-%s-%d-%ld", base.c_str(), t.hash.c_str(), (int)getpid(), (long)syscall(SYS_gettid));
    rawio::remove_tree(tmp);
    ok = write_tree(t, tmp, err);
    if (ok) {
      created = true;
      if (syscall(SYS_renameat, AT_FDCWD, tmp.c_str(), AT_FDCWD, final_dir.c_str()) != 0) {
        created = false;
        int e = errno;
        rawio::remove_tree(tmp);
        ok = rawio::exists(marker.c_str());  // un autre processus a gagné la course
        if (!ok && err) *err = "rename " + tmp + " : " + strerror(e);
      }
    } else {
      rawio::remove_tree(tmp);
    }
  }

  if (created) collect_old_trees(base, final_dir);
  if (lfd >= 0) {
    flock(lfd, LOCK_UN);
    rawio::close(lfd);
  }
  if (ok && dir) *dir = final_dir;
  return ok;
}

bool ensure_tree(std::string* dir, std::string* err) {
  Tree t;
  if (!build_tree(t, err)) return false;
  return materialize(t, dir, err);
}

// ===========================================================================
// Contenu dynamique
// ===========================================================================
std::string dynamic_content(const Node& n) {
  const auto& devs = emu_devices();
  const EmuDevice* d = (n.dyn_device >= 0 && n.dyn_device < (int)devs.size()) ? &devs[(size_t)n.dyn_device] : nullptr;
  switch (n.dyn) {
    case Dynamic::None:
      return n.data;
    case Dynamic::VramUsed:
      if (!d) return n.data;
      return format("%llu\n", (unsigned long long)std::min<uint64_t>(shm::device_activity(d->index).mem_used,
                                                                       d->vram_bytes));
    case Dynamic::BusyPercent:
      if (!d) return n.data;
      return format("%d\n", std::clamp(shm::device_activity(d->index).utilization_pct, 0, 100));
    case Dynamic::MemBusyPercent:
      if (!d) return n.data;
      return format("%d\n", std::clamp(shm::device_activity(d->index).utilization_pct / 3, 0, 100));
    case Dynamic::HwmonPower: {
      if (!d) return n.data;
      int util = std::clamp(shm::device_activity(d->index).utilization_pct, 0, 100);
      double tdp = d->profile->tdp_watts > 0 ? d->profile->tdp_watts : 200;
      double idle = std::max(8.0, tdp * 0.06);
      return format("%llu\n", (unsigned long long)((idle + (tdp - idle) * util / 100.0) * 1e6));
    }
    case Dynamic::HwmonTemp: {
      if (!d) return n.data;
      int util = std::clamp(shm::device_activity(d->index).utilization_pct, 0, 100);
      return format("%d\n", 34000 + util * 420);
    }
    case Dynamic::ProcModules: {
      // /proc/modules réel, complété par les modules émulés absents.
      std::string real;
      rawio::read_file("/proc/modules", real);
      std::string out = real;
      size_t pos = 0;
      while (pos < n.data.size()) {
        size_t e = n.data.find('\n', pos);
        if (e == std::string::npos) e = n.data.size();
        std::string line = n.data.substr(pos, e - pos);
        pos = e + 1;
        if (line.empty()) continue;
        std::string name = line.substr(0, line.find(' ')) + " ";
        if (real.compare(0, name.size(), name) != 0 && real.find("\n" + name) == std::string::npos) out += line + "\n";
      }
      return out;
    }
  }
  return n.data;
}

}  // namespace fakefs
}  // namespace gpuemu
