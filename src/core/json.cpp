#include "gpuemu/json.h"

#include <cstdlib>
#include <cstring>

namespace gpuemu::json {

const Value* Value::get(const std::string& key) const {
  if (type != Object) return nullptr;
  for (auto& kv : obj)
    if (kv.first == key) return &kv.second;
  return nullptr;
}

std::string Value::as_string(const std::string& def) const {
  if (type == String) return str;
  if (type == Number) {
    char b[64];
    snprintf(b, sizeof b, "%.15g", num);
    return b;
  }
  if (type == Bool) return b ? "true" : "false";
  return def;
}

double Value::as_number(double def) const {
  if (type == Number) return num;
  if (type == Bool) return b ? 1 : 0;
  if (type == String) {
    const char* s = str.c_str();
    char* end = nullptr;
    double v;
    if (strncmp(s, "0x", 2) == 0 || strncmp(s, "0X", 2) == 0)
      v = (double)strtoull(s, &end, 16);
    else
      v = strtod(s, &end);
    if (end && end != s) return v;
  }
  return def;
}

int64_t Value::as_int(int64_t def) const {
  if (type == String) {
    const char* s = str.c_str();
    char* end = nullptr;
    long long v = strtoll(s, &end, 0);
    if (end && end != s) return v;
    return def;
  }
  return (int64_t)as_number((double)def);
}

bool Value::as_bool(bool def) const {
  if (type == Bool) return b;
  if (type == Number) return num != 0;
  if (type == String) return str == "true" || str == "1" || str == "yes";
  return def;
}

namespace {
struct Parser {
  const char* p;
  const char* end;
  std::string err;
  int line = 1;

  void ws() {
    while (p < end) {
      if (*p == '\n') {
        line++;
        p++;
      } else if (*p == ' ' || *p == '\t' || *p == '\r') {
        p++;
      } else if (*p == '/' && p + 1 < end && p[1] == '/') {  // extension : commentaires //
        while (p < end && *p != '\n') p++;
      } else {
        break;
      }
    }
  }
  bool fail(const char* m) {
    if (err.empty()) err = std::string(m) + " (ligne " + std::to_string(line) + ")";
    return false;
  }
  bool lit(const char* s) {
    size_t n = strlen(s);
    if ((size_t)(end - p) >= n && memcmp(p, s, n) == 0) {
      p += n;
      return true;
    }
    return false;
  }
  static void utf8(std::string& o, unsigned cp) {
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) { o += (char)(0xC0 | (cp >> 6)); o += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += (char)(0xE0 | (cp >> 12)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
    else { o += (char)(0xF0 | (cp >> 18)); o += (char)(0x80 | ((cp >> 12) & 0x3F)); o += (char)(0x80 | ((cp >> 6) & 0x3F)); o += (char)(0x80 | (cp & 0x3F)); }
  }
  bool string(std::string& o) {
    if (*p != '"') return fail("chaîne attendue");
    p++;
    while (p < end && *p != '"') {
      if (*p == '\\') {
        p++;
        if (p >= end) return fail("échappement tronqué");
        char c = *p++;
        switch (c) {
          case 'n': o += '\n'; break;
          case 't': o += '\t'; break;
          case 'r': o += '\r'; break;
          case 'b': o += '\b'; break;
          case 'f': o += '\f'; break;
          case 'u': {
            if (end - p < 4) return fail("\\u tronqué");
            unsigned cp = (unsigned)strtoul(std::string(p, 4).c_str(), nullptr, 16);
            p += 4;
            utf8(o, cp);
            break;
          }
          default: o += c;
        }
      } else {
        if (*p == '\n') line++;
        o += *p++;
      }
    }
    if (p >= end) return fail("chaîne non terminée");
    p++;
    return true;
  }
  bool value(Value& v) {
    ws();
    if (p >= end) return fail("valeur attendue");
    char c = *p;
    if (c == '{') {
      v.type = Value::Object;
      p++;
      ws();
      if (p < end && *p == '}') { p++; return true; }
      while (true) {
        ws();
        std::string k;
        if (!string(k)) return false;
        ws();
        if (p >= end || *p != ':') return fail("':' attendu");
        p++;
        Value child;
        if (!value(child)) return false;
        v.obj.emplace_back(std::move(k), std::move(child));
        ws();
        if (p < end && *p == ',') { p++; ws(); if (p < end && *p == '}') { p++; return true; } continue; }
        if (p < end && *p == '}') { p++; return true; }
        return fail("',' ou '}' attendu");
      }
    }
    if (c == '[') {
      v.type = Value::Array;
      p++;
      ws();
      if (p < end && *p == ']') { p++; return true; }
      while (true) {
        Value child;
        if (!value(child)) return false;
        v.arr.push_back(std::move(child));
        ws();
        if (p < end && *p == ',') { p++; ws(); if (p < end && *p == ']') { p++; return true; } continue; }
        if (p < end && *p == ']') { p++; return true; }
        return fail("',' ou ']' attendu");
      }
    }
    if (c == '"') {
      v.type = Value::String;
      return string(v.str);
    }
    if (lit("true")) { v.type = Value::Bool; v.b = true; return true; }
    if (lit("false")) { v.type = Value::Bool; v.b = false; return true; }
    if (lit("null")) { v.type = Value::Null; return true; }
    char* e = nullptr;
    double d = strtod(p, &e);
    if (e == p) return fail("caractère inattendu");
    v.type = Value::Number;
    v.num = d;
    p = e;
    return true;
  }
};
}  // namespace

bool parse(const std::string& text, Value& out, std::string* err) {
  Parser ps{text.data(), text.data() + text.size(), {}};
  out = Value{};
  bool ok = ps.value(out);
  if (ok) {
    ps.ws();
    if (ps.p != ps.end) ok = ps.fail("données en trop après la valeur");
  }
  if (!ok && err) *err = ps.err;
  return ok;
}

}  // namespace gpuemu::json
