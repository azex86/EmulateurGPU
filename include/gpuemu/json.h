// gpuemu — mini parseur JSON (suffisant pour la base de profils)
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace gpuemu::json {

struct Value {
  enum Type { Null, Bool, Number, String, Array, Object } type = Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Value> arr;
  std::vector<std::pair<std::string, Value>> obj;

  bool is_null() const { return type == Null; }
  bool is_object() const { return type == Object; }
  bool is_array() const { return type == Array; }
  bool is_string() const { return type == String; }
  bool is_number() const { return type == Number; }
  const Value* get(const std::string& key) const;
  bool has(const std::string& key) const { return get(key) != nullptr; }

  // Conversions tolérantes : une chaîne "0x10de" est acceptée comme nombre.
  std::string as_string(const std::string& def = "") const;
  double as_number(double def = 0) const;
  int64_t as_int(int64_t def = 0) const;
  bool as_bool(bool def = false) const;
};

bool parse(const std::string& text, Value& out, std::string* err = nullptr);

}  // namespace gpuemu::json
