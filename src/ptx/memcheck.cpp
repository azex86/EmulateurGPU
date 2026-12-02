// gpuemu — registre des zones mémoire accessibles aux noyaux (GPUEMU_MEMCHECK)
//
// Les runtimes (CUDA, HIP, OpenCL) et le moteur (variables de module, malloc device)
// enregistrent ici les zones qu'un noyau a le droit de lire ou d'écrire. En mode
// vérification, l'exécuteur valide chaque accès global/générique contre ce registre ;
// les zones libérées récemment sont conservées pour diagnostiquer les utilisations
// après libération.
#include <algorithm>
#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <shared_mutex>

#include "gpuemu/common.h"
#include "gpuemu/engine.h"

namespace gpuemu::ptx {
namespace {

struct Region {
  uintptr_t start = 0;
  size_t size = 0;
  MemKind kind = MemKind::Device;
};

struct Registry {
  std::shared_mutex mu;
  std::map<uintptr_t, Region> live;
  std::deque<Region> freed;  // plus récentes en tête
  std::atomic<uint64_t> gen{1};
};

// Jamais détruit : des noyaux peuvent encore s'exécuter pendant la sortie du processus
Registry& reg() {
  static Registry* r = new Registry();
  return *r;
}

constexpr size_t kFreedKept = 4096;

// Cache par thread de la dernière zone trouvée (invalidé à chaque libération)
struct Cache {
  uintptr_t s = 0, e = 0;
  uint64_t gen = 0;
};
thread_local Cache t_cache;

const char* kind_name(MemKind k) {
  switch (k) {
    case MemKind::Device: return "mémoire device";
    case MemKind::Host: return "mémoire hôte épinglée";
    case MemKind::Managed: return "mémoire unifiée (managed)";
    case MemKind::Registered: return "mémoire hôte enregistrée";
    case MemKind::Mapped: return "mémoire virtuelle (cuMemMap)";
    case MemKind::Module: return "variable __device__/__constant__";
    case MemKind::Heap: return "tas device (malloc)";
    case MemKind::Ipc: return "mémoire IPC";
  }
  return "mémoire";
}

}  // namespace

bool memcheck_enabled() {
  static const bool on = [] {
    std::string v = env_str("GPUEMU_MEMCHECK");
    return !v.empty() && v != "0";
  }();
  return on;
}

bool racecheck_enabled() {
  static const bool on = [] {
    std::string v = env_str("GPUEMU_RACECHECK");
    return !v.empty() && v != "0";
  }();
  return on;
}

void mem_register(const void* p, size_t n, MemKind kind) {
  if (!p || !memcheck_enabled()) return;
  Registry& r = reg();
  std::unique_lock<std::shared_mutex> lk(r.mu);
  r.live[(uintptr_t)p] = Region{(uintptr_t)p, std::max<size_t>(n, 1), kind};
  // Une zone réutilisée ne doit plus apparaître comme libérée
  auto& f = r.freed;
  f.erase(std::remove_if(f.begin(), f.end(), [&](const Region& z) { return z.start < (uintptr_t)p + n && (uintptr_t)p < z.start + z.size; }),
          f.end());
}

void mem_unregister(const void* p) {
  if (!p || !memcheck_enabled()) return;
  Registry& r = reg();
  std::unique_lock<std::shared_mutex> lk(r.mu);
  auto it = r.live.find((uintptr_t)p);
  if (it == r.live.end()) return;
  r.freed.push_front(it->second);
  if (r.freed.size() > kFreedKept) r.freed.pop_back();
  r.live.erase(it);
  r.gen.fetch_add(1, std::memory_order_release);
}

bool mem_check(uintptr_t a, size_t n) {
  Registry& r = reg();
  uint64_t g = r.gen.load(std::memory_order_acquire);
  Cache& c = t_cache;
  if (c.gen == g && a >= c.s && a + n <= c.e) return true;
  std::shared_lock<std::shared_mutex> lk(r.mu);
  auto it = r.live.upper_bound(a);
  if (it == r.live.begin()) return false;
  --it;
  const Region& z = it->second;
  if (a < z.start || a + n > z.start + z.size) return false;
  c = Cache{z.start, z.start + z.size, g};
  return true;
}

std::string mem_describe(uintptr_t a, size_t n) {
  Registry& r = reg();
  std::shared_lock<std::shared_mutex> lk(r.mu);
  auto zone = [](const Region& z) {
    return format("%s de %zu octets à 0x%llx", kind_name(z.kind), z.size, (unsigned long long)z.start);
  };
  // Débordement d'une zone vivante
  auto it = r.live.upper_bound(a);
  const Region* before = nullptr;
  const Region* after = it != r.live.end() ? &it->second : nullptr;
  if (it != r.live.begin()) before = &std::prev(it)->second;
  if (before && a >= before->start && a < before->start + before->size)
    return format("l'accès déborde de %llu octet(s) au-delà de la fin de la zone (%s)",
                  (unsigned long long)(a + n - (before->start + before->size)), zone(*before).c_str());
  // Utilisation après libération
  for (const Region& z : r.freed)
    if (a < z.start + z.size && a + n > z.start)
      return format("l'adresse est dans une zone déjà libérée (%s, décalage %lld) : utilisation après libération", zone(z).c_str(),
                    (long long)(a - z.start));
  if (a < 65536) return "pointeur nul ou quasi nul (pointeur non initialisé ? indice négatif ?)";
  // Zone vivante la plus proche
  uint64_t db = before ? a - (before->start + before->size) : UINT64_MAX;
  uint64_t da = after ? after->start - a : UINT64_MAX;
  const uint64_t near = 64ull << 20;
  if (db == 0 && before)
    return format("immédiatement après la fin de la zone (%s) : débordement d'indice ?", zone(*before).c_str());
  if (db <= da && db < near)
    return format("%llu octet(s) après la fin de la zone la plus proche (%s)", (unsigned long long)db + 0, zone(*before).c_str());
  if (da < db && da < near)
    return format("%llu octet(s) avant le début de la zone la plus proche (%s)", (unsigned long long)da, zone(*after).c_str());
  return "l'adresse n'appartient à aucune allocation device connue (pointeur hôte passé au noyau ?)";
}

}  // namespace gpuemu::ptx
