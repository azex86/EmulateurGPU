// gpuemu — espace de noms virtuel de la bibliothèque LD_PRELOAD
//
// Index en mémoire du faux arbre (fakefs) et classification des chemins :
//   C_PASS  : chemin réel, non concerné -> appel libc inchangé
//   C_MERGE : répertoire réel enrichi d'entrées émulées (lecture = réel + émulé)
//   C_FAKE  : chemin appartenant à l'arbre émulé -> redirigé vers le dossier fakefs
//
// Aucune fonction de ce fichier n'appelle de fonction libc interceptée : seuls
// des appels système bruts ou les pointeurs « réels » (dlsym RTLD_NEXT) sont
// utilisés.
#pragma once
#include <dirent.h>
#include <limits.h>
#include <sys/stat.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "fakefs.h"

namespace gpuemu::vfs {

// --- Garde anti-récursion (TLS statique : utilisable très tôt, sans allocation) ---
extern __thread int t_guard __attribute__((tls_model("initial-exec")));
struct Guard {
  Guard() { ++t_guard; }
  ~Guard() { --t_guard; }
  Guard(const Guard&) = delete;
  Guard& operator=(const Guard&) = delete;
};

enum State : int { ST_UNINIT = 0, ST_INIT = 1, ST_READY = 2, ST_OFF = 3 };
extern std::atomic<int> g_state;

struct VNode {
  const fakefs::Node* n = nullptr;  // nullptr pour la racine
  const char* path = "";            // chemin virtuel ("" pour la racine)
  uint32_t len = 0;
  const char* name = "";            // dernier composant
  int parent = -1, first_child = -1, next_sibling = -1;
  bool merge = false;               // répertoire réel fusionné
  bool has_dev_child = false;       // contient un CharDev (correction de d_type)
  bool has_hidden_child = false;    // contient une entrée réelle masquée (sautée par readdir)
  uint64_t ino = 0;                 // inode du fichier dans l'arbre factice (CharDev) ou pseudo-inode
  fakefs::NodeType type() const { return n ? n->type : fakefs::NodeType::Dir; }
};

struct Index {
  fakefs::Tree tree;
  std::string root;                 // racine de l'arbre sur disque
  std::string hidden_root;          // root + "/.gpuemu-hidden" (inexistant) : cible des entrées masquées
  std::vector<VNode> nodes;         // nodes[0] = racine "/"
  std::vector<int> table;           // adressage ouvert : index+1 (0 = vide)
  size_t mask = 0;
  dev_t fake_dev = 0;
  std::vector<int> devnodes;        // indices des CharDev
  std::vector<std::string> dyn_names;
  int find(const char* p, size_t n) const;
};
extern Index* g_idx;

enum Cls { C_PASS = 0, C_MERGE = 1, C_FAKE = 2 };

struct Xlat {
  Cls cls = C_PASS;
  int node = -1;            // C_MERGE : nœud du dossier ; C_FAKE : premier nœud émulé du chemin
  bool tail_empty = true;   // C_FAKE : le chemin s'arrête exactement sur `node`
  const char* path = nullptr;  // chemin à transmettre à la vraie fonction (avec AT_FDCWD)
  char buf[PATH_MAX + 512];    // chemin réécrit dans l'arbre factice
  char vbuf[PATH_MAX];         // chemin virtuel absolu reconstitué (chemins relatifs)
};

// Initialisation paresseuse (thread-safe). false si l'émulation est inactive.
bool ensure_ready();
// Classe un chemin virtuel absolu (index prêt).
Cls classify_abs(const char* abs, Xlat& x);
// Traduit (dirfd, path) ; false = appel inchangé. true : utiliser (AT_FDCWD, x.path).
bool translate(int dirfd, const char* path, Xlat& x);

// Descripteurs de répertoires fusionnés (pour openat/fstatat relatifs).
void track_fd(int fd, int node);
void untrack_fd(int fd);
int tracked_node(int fd);  // -1 si non suivi (ou descripteur réutilisé)

// Répertoire de travail : à invalider après chdir/fchdir.
void cwd_changed();

// stat : corrige les nœuds de périphériques (S_IFCHR, st_rdev...).
void patch_stat(struct stat* st);
void patch_statx(struct statx* st);
// Remplace un préfixe <racine fakefs> par le chemin virtuel ; renvoie la nouvelle longueur.
size_t unmap_path(char* buf, size_t n);

// Contenu dynamique : renvoie un fd memfd, ou -1 si le nœud n'est pas dynamique.
int open_dynamic(const Xlat& x, int flags);

// realpath() virtuel ; false + errno en cas d'échec.
bool virtual_realpath(const char* abs, char* out, size_t cap);

// Chemin absolu d'un chemin relatif au répertoire courant, si celui-ci est concerné.
bool cwd_compose(const char* rel, char* out, size_t cap);

// Gestionnaire pthread_atfork (enfant).
void atfork_child();

}  // namespace gpuemu::vfs
