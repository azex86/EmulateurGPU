#include "gpuemu/common.h"

#include <pwd.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>

namespace gpuemu {

static int parse_level() {
  const char* e = getenv("GPUEMU_LOG");
  if (!e || !*e) return (int)LogLevel::Warn;
  std::string s = str_lower(e);
  if (s == "error" || s == "0") return 0;
  if (s == "warn" || s == "warning" || s == "1") return 1;
  if (s == "info" || s == "2") return 2;
  if (s == "debug" || s == "3") return 3;
  if (s == "trace" || s == "4") return 4;
  return 1;
}

LogLevel log_level() {
  static int lvl = parse_level();
  return (LogLevel)lvl;
}

void log_msg(LogLevel lvl, const char* component, const char* fmt, ...) {
  static std::mutex mu;
  static const char* names[] = {"ERREUR", "attention", "info", "debug", "trace"};
  char buf[4096];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  std::lock_guard<std::mutex> lk(mu);
  fprintf(stderr, "[gpuemu:%s] %s: %s\n", component, names[(int)lvl], buf);
}

std::string str_lower(std::string s) {
  for (auto& c : s) c = (char)std::tolower((unsigned char)c);
  return s;
}

std::string str_trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) a++;
  while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
  return s.substr(a, b - a);
}

std::string normalize_id(const std::string& s) {
  std::string r;
  for (char c : s) {
    if (c == ' ' || c == '-' || c == '_' || c == '(' || c == ')' || c == '.') continue;
    r += (char)std::tolower((unsigned char)c);
  }
  // Préfixes de marque ignorés pour la recherche
  for (const char* pfx : {"nvidia", "geforce", "amd", "radeon", "intelr", "intel", "arctm"}) {
    size_t n = strlen(pfx);
    while (r.size() > n && r.compare(0, n, pfx) == 0) r = r.substr(n);
  }
  return r;
}

std::string env_str(const char* name, const std::string& def) {
  const char* e = getenv(name);
  return (e && *e) ? std::string(e) : def;
}

long env_long(const char* name, long def) {
  const char* e = getenv(name);
  if (!e || !*e) return def;
  char* end = nullptr;
  long v = strtol(e, &end, 0);
  return (end && end != e) ? v : def;
}

std::string format(const char* fmt, ...) {
  va_list ap, ap2;
  va_start(ap, fmt);
  va_copy(ap2, ap);
  int n = vsnprintf(nullptr, 0, fmt, ap);
  va_end(ap);
  std::string s;
  if (n > 0) {
    s.resize((size_t)n + 1);
    vsnprintf(s.data(), s.size(), fmt, ap2);
    s.resize((size_t)n);
  }
  va_end(ap2);
  return s;
}

bool read_file(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

bool write_file(const std::string& path, const std::string& data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) return false;
  f.write(data.data(), (std::streamsize)data.size());
  return (bool)f;
}

std::string home_dir() {
  const char* h = getenv("HOME");
  if (h && *h) return h;
  struct passwd* pw = getpwuid(getuid());
  return pw ? pw->pw_dir : "/tmp";
}

std::string config_dir() {
  const char* x = getenv("XDG_CONFIG_HOME");
  std::string base = (x && *x) ? std::string(x) : home_dir() + "/.config";
  return base + "/gpuemu";
}

void copy_cstr(char* dst, size_t cap, const std::string& src) {
  if (!dst || cap == 0) return;
  size_t n = std::min(cap - 1, src.size());
  memcpy(dst, src.data(), n);
  dst[n] = 0;
}

}  // namespace gpuemu
