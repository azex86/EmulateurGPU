// gpuemu — utilitaires communs (export de symboles, journalisation)
#pragma once
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <string>

#define GPUEMU_EXPORT extern "C" __attribute__((visibility("default")))
#define GPUEMU_EXPORT_CPP __attribute__((visibility("default")))

namespace gpuemu {

enum class LogLevel : int { Error = 0, Warn = 1, Info = 2, Debug = 3, Trace = 4 };

// Niveau contrôlé par GPUEMU_LOG (error|warn|info|debug|trace ou 0..4). Défaut : warn.
LogLevel log_level();
void log_msg(LogLevel lvl, const char* component, const char* fmt, ...) __attribute__((format(printf, 3, 4)));

#define GPUEMU_LOG(lvl, comp, ...)                                                   \
  do {                                                                               \
    if ((int)(lvl) <= (int)::gpuemu::log_level()) ::gpuemu::log_msg(lvl, comp, __VA_ARGS__); \
  } while (0)
#define GE_ERROR(comp, ...) GPUEMU_LOG(::gpuemu::LogLevel::Error, comp, __VA_ARGS__)
#define GE_WARN(comp, ...) GPUEMU_LOG(::gpuemu::LogLevel::Warn, comp, __VA_ARGS__)
#define GE_INFO(comp, ...) GPUEMU_LOG(::gpuemu::LogLevel::Info, comp, __VA_ARGS__)
#define GE_DEBUG(comp, ...) GPUEMU_LOG(::gpuemu::LogLevel::Debug, comp, __VA_ARGS__)
#define GE_TRACE(comp, ...) GPUEMU_LOG(::gpuemu::LogLevel::Trace, comp, __VA_ARGS__)

// Petites aides chaînes
std::string str_lower(std::string s);
std::string str_trim(const std::string& s);
// Normalise un identifiant de GPU : minuscules, sans espaces / tirets / underscores.
std::string normalize_id(const std::string& s);
std::string env_str(const char* name, const std::string& def = "");
long env_long(const char* name, long def);
std::string format(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
bool read_file(const std::string& path, std::string& out);
bool write_file(const std::string& path, const std::string& data);
std::string home_dir();
std::string config_dir();  // $XDG_CONFIG_HOME/gpuemu ou ~/.config/gpuemu

// Copie bornée d'une chaîne C (toujours terminée par 0)
void copy_cstr(char* dst, size_t cap, const std::string& src);

// Objet par thread SANS destructeur. Les objets thread_local ordinaires sont détruits à la
// sortie du processus AVANT les destructeurs globaux des bibliothèques (PyTorch...) qui
// peuvent encore appeler l'API (cudaDeviceSynchronize...) : ils utiliseraient alors de la
// mémoire libérée. L'objet est alloué au premier usage et jamais libéré (quelques octets par thread).
template <class T>
struct TlsBox {
  T* p;
  T& get() {
    if (!p) p = new T();
    return *p;
  }
};

}  // namespace gpuemu
