// gpuemu — générateur du faux arbre sysfs / procfs / dev
//
// Les GPU émulés (gpuemu::emu_devices()) sont décrits par un arbre de fichiers
// « virtuels » (chemins absolus tels que les voient les programmes, ex.
// /sys/bus/pci/devices/0000:04:00.0/vendor). Cet arbre est matérialisé sur
// disque dans un dossier privé :
//
//     $GPUEMU_FAKEFS_DIR/fakefs-<empreinte>/      (si la variable est définie)
//     $XDG_RUNTIME_DIR/gpuemu/fakefs-<empreinte>/ (sinon)
//     /tmp/gpuemu-<uid>/fakefs-<empreinte>/       (repli)
//
// où <empreinte> est un hachage du contenu complet de l'arbre : deux
// configurations différentes ne partagent jamais le même dossier, et un même
// dossier n'est jamais réécrit (génération dans un dossier temporaire puis
// rename() atomique, sous verrou flock).
//
// La bibliothèque LD_PRELOAD (libgpuemu_preload.so) redirige ensuite les
// chemins concernés vers ce dossier et fusionne les répertoires réels avec les
// entrées émulées. L'outil CLI peut appeler ensure_tree() pour pré-générer
// l'arbre et afficher un diagnostic.
//
// Toutes les lectures du « vrai » système faites ici passent par des appels
// système bruts : ce code s'exécute aussi à l'intérieur de la bibliothèque
// LD_PRELOAD, qui intercepte open/opendir/stat...
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace gpuemu::fakefs {

enum class NodeType : uint8_t {
  Dir,      // répertoire
  File,     // fichier ordinaire (attribut sysfs, fichier procfs...)
  Symlink,  // lien symbolique (cible relative, résolue DANS l'arbre factice)
  CharDev,  // périphérique caractère : fichier vide sur disque, stat() corrigé par le preload
  Hidden,   // entrée réelle masquée (vrai GPU) : rien sur disque, ENOENT, absente des listes
};

// Contenu recalculé à chaque ouverture (servi via memfd par le preload).
// Le fichier sur disque contient une valeur de repli statique.
enum class Dynamic : uint8_t {
  None,
  VramUsed,        // mem_info_vram_used / mem_info_vis_vram_used (octets alloués, état partagé)
  BusyPercent,     // gpu_busy_percent (activité des noyaux, état partagé)
  MemBusyPercent,  // mem_busy_percent
  HwmonPower,      // power1_average / power1_input (µW, fonction de l'activité)
  HwmonTemp,       // temp1_input (m°C, fonction de l'activité)
  ProcModules,     // /proc/modules réel + modules émulés absents (data = lignes à ajouter)
};

struct Node {
  std::string path;                 // chemin virtuel absolu, sans '/' final
  NodeType type = NodeType::File;
  std::string data;                 // contenu (File/CharDev) ou cible (Symlink)
  uint16_t mode = 0444;             // permissions (st_mode & 07777)
  uint32_t dev_major = 0;           // CharDev
  uint32_t dev_minor = 0;
  bool replace = false;             // Dir : masque le répertoire réel au lieu de le fusionner
  Dynamic dyn = Dynamic::None;
  int16_t dyn_device = -1;          // index global (emu_devices()) pour le contenu dynamique
};

struct Tree {
  std::vector<Node> nodes;          // triés par chemin : un parent précède toujours ses enfants
  std::string hash;                 // empreinte hexadécimale (16 caractères)
};

// Indique si un chemin absolu (déjà sans "//" ni "/./") peut être concerné par
// l'arbre émulé : sous-arbre émulé ou ancêtre direct d'un tel sous-arbre.
// Test purement textuel, très rapide ; ne dépend pas des appareils configurés.
bool path_maybe_concerned(const char* abs_path);

// Construit la description de l'arbre pour les appareils actifs, sans toucher
// au disque. Renvoie false (et remplit err) si aucun GPU n'est émulé.
bool build_tree(Tree& out, std::string* err);

// Dossier de base (créé si besoin) : voir l'en-tête du fichier.
bool base_dir(std::string* dir, std::string* err);

// Matérialise l'arbre sur disque si ce n'est pas déjà fait (opération
// atomique et sûre en cas d'accès concurrents). dir reçoit la racine.
bool materialize(const Tree& t, std::string* dir, std::string* err);

// Raccourci : build_tree() + materialize(). C'est l'API utilisée par l'outil CLI.
bool ensure_tree(std::string* dir, std::string* err);

// Contenu courant d'un nœud dynamique (repli : n.data).
std::string dynamic_content(const Node& n);

// Nom du pilote noyau émulé pour l'appareil d'index global `device_index` :
// "nvidia", "amdgpu", "i915" ou "xe" ("" si l'index est invalide).
const char* driver_name_for(int device_index);

}  // namespace gpuemu::fakefs
