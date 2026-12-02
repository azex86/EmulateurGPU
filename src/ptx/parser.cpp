// gpuemu — analyseur PTX : texte -> IR (lexer, parseur, décodage, édition de liens)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#include "gpuemu/common.h"
#include "half.h"
#include "ir.h"

namespace gpuemu::ptx {

// ===========================================================================
// Types
// ===========================================================================
Ty parse_type(const std::string& s0) {
  const char* s = s0.c_str();
  if (*s == '.') s++;
  static const std::unordered_map<std::string, Ty> m = {
      {"b8", Ty::B8},     {"b16", Ty::B16},   {"b32", Ty::B32},       {"b64", Ty::B64},     {"b128", Ty::B128},
      {"u8", Ty::U8},     {"u16", Ty::U16},   {"u32", Ty::U32},       {"u64", Ty::U64},     {"s8", Ty::S8},
      {"s16", Ty::S16},   {"s32", Ty::S32},   {"s64", Ty::S64},       {"f16", Ty::F16},     {"f16x2", Ty::F16X2},
      {"bf16", Ty::BF16}, {"bf16x2", Ty::BF16X2}, {"f32", Ty::F32},   {"f64", Ty::F64},     {"pred", Ty::Pred},
      {"tf32", Ty::TF32},
  };
  auto it = m.find(s);
  return it == m.end() ? Ty::None : it->second;
}

const char* type_name(Ty t) {
  switch (t) {
    case Ty::B8: return "b8"; case Ty::B16: return "b16"; case Ty::B32: return "b32"; case Ty::B64: return "b64";
    case Ty::B128: return "b128"; case Ty::U8: return "u8"; case Ty::U16: return "u16"; case Ty::U32: return "u32";
    case Ty::U64: return "u64"; case Ty::S8: return "s8"; case Ty::S16: return "s16"; case Ty::S32: return "s32";
    case Ty::S64: return "s64"; case Ty::F16: return "f16"; case Ty::F16X2: return "f16x2"; case Ty::BF16: return "bf16";
    case Ty::BF16X2: return "bf16x2"; case Ty::F32: return "f32"; case Ty::F64: return "f64"; case Ty::Pred: return "pred";
    case Ty::TF32: return "tf32"; default: return "?";
  }
}

Module::~Module() {
  for (void* p : allocations) {
    mem_unregister(p);
    free(p);
  }
}

namespace {
// En-têtes du compilateur / des bibliothèques : la ligne utile est plutôt celle du code appelant
bool is_system_file(const std::string& f) {
  for (const char* k : {"/lib/clang/", "/share/gpuemu/", "/usr/include/", "/usr/local/cuda", "/cccl/", "/include/thrust/",
                        "/include/cub/", "/include/cuda/", "/triton/"})
    if (f.find(k) != std::string::npos) return true;
  return false;
}

std::string short_path(const std::string& f) {
  static const std::string cwd = [] {
    char b[4096];
    return getcwd(b, sizeof b) ? std::string(b) + "/" : std::string();
  }();
  if (!cwd.empty() && f.compare(0, cwd.size(), cwd) == 0) return f.substr(cwd.size());
  return f;
}

std::string file_of(const Module& m, uint32_t idx) {
  auto it = m.files.find(idx);
  return it == m.files.end() ? "?" : it->second;
}
}  // namespace

std::string source_location(const Module& m, const Instr& in) {
  if (!in.src_line) return "";
  return short_path(file_of(m, in.src_file)) + ":" + std::to_string(in.src_line);
}

std::string instr_where(const Module& m, const Instr& in) {
  std::string s = source_location(m, in);
  std::string ptx = "ligne PTX " + std::to_string(in.line);
  if (s.empty()) return ptx;
  // Code inliné depuis un en-tête système : remonter jusqu'à la dernière ligne du code utilisateur
  if (is_system_file(file_of(m, in.src_file))) {
    for (const auto& f : m.funcs) {
      const auto& code = f->code;
      if (code.empty() || &in < code.data() || &in >= code.data() + code.size()) continue;
      for (const Instr* p = &in; p >= code.data(); p--)
        if (p->src_line && !is_system_file(file_of(m, p->src_file)))
          return "à " + source_location(m, *p) + " (via " + s + ", " + ptx + ")";
      break;
    }
  }
  return "à " + s + " (" + ptx + ")";
}

namespace {

// ===========================================================================
// Lexer
// ===========================================================================
enum class TK : uint8_t { End, Word, Num, Str, Punct };
struct Token {
  TK k;
  char p = 0;  // ponctuation
  uint32_t line = 0;
  uint32_t sline = 0, sfile = 0;  // position source d'origine (dernière directive .loc)
  std::string s;
};

bool is_word_start(char c) { return std::isalpha((unsigned char)c) || c == '_' || c == '$' || c == '%' || c == '.'; }
bool is_word_char(char c) { return std::isalnum((unsigned char)c) || c == '_' || c == '$' || c == '%' || c == '.'; }

// Directive « .file N "chemin" ["nom"] » ou « .loc F L C ... » (sans point-virgule)
void lex_debug_directive(const char* p, const char* e, std::unordered_map<uint32_t, std::string>* files, uint32_t& sfile,
                         uint32_t& sline) {
  bool is_file = p[1] == 'f';
  p += is_file ? 5 : 4;
  auto skip_ws = [&] { while (p < e && (*p == ' ' || *p == '\t')) p++; };
  auto num = [&](uint32_t& v) {
    skip_ws();
    if (p >= e || !std::isdigit((unsigned char)*p)) return false;
    v = 0;
    while (p < e && std::isdigit((unsigned char)*p)) v = v * 10 + (uint32_t)(*p++ - '0');
    return true;
  };
  auto str = [&](std::string& s) {
    skip_ws();
    if (p >= e || *p != '"') return false;
    p++;
    while (p < e && *p != '"' && *p != '\n') s += *p++;
    if (p < e && *p == '"') p++;
    return true;
  };
  uint32_t a = 0, b = 0;
  if (is_file) {
    std::string path, name;
    if (!num(a) || !str(path)) return;
    if (str(name) && !name.empty()) path = (path.empty() || name[0] == '/') ? name : path + "/" + name;
    if (files) (*files)[a] = path;
  } else if (num(a) && num(b)) {
    sfile = a;
    sline = b;
  }
}

std::vector<Token> lex(const std::string& src, std::unordered_map<uint32_t, std::string>* files = nullptr) {
  std::vector<Token> out;
  out.reserve(src.size() / 4);
  const char* p = src.data();
  const char* e = p + src.size();
  uint32_t line = 1;
  uint32_t sline = 0, sfile = 0;
  bool in_asm = false;
  bool line_start = true;
  while (p < e) {
    char c = *p;
    if (c == '\n') { line++; p++; line_start = true; continue; }
    if (c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v') { p++; continue; }
    if (c == '/' && p + 1 < e && p[1] == '/') {
      // Les .loc émis par LLVM à l'intérieur de l'asm inline sont relatifs au texte de l'asm : ignorés
      auto is = [&](const char* w) { size_t n = strlen(w); return (size_t)(e - p) >= n && memcmp(p, w, n) == 0; };
      if (is("// begin inline asm")) in_asm = true;
      else if (is("// end inline asm")) in_asm = false;
      while (p < e && *p != '\n') p++;
      continue;
    }
    if (c == '/' && p + 1 < e && p[1] == '*') {
      p += 2;
      while (p + 1 < e && !(p[0] == '*' && p[1] == '/')) { if (*p == '\n') line++; p++; }
      p += 2;
      continue;
    }
    // Lignes de débogage sans point-virgule : .loc, .file, @@DWARF
    if (line_start && (c == '.' || c == '@')) {
      auto starts = [&](const char* w) { size_t n = strlen(w); return (size_t)(e - p) >= n && memcmp(p, w, n) == 0 && (p + n == e || !is_word_char(p[n])); };
      if (starts(".loc") || starts(".file") || starts("@@DWARF")) {
        if (*p == '.' && !(in_asm && p[1] == 'l')) lex_debug_directive(p, e, files, sfile, sline);
        while (p < e && *p != '\n') p++;
        continue;
      }
    }
    line_start = false;
    Token t;
    t.line = line;
    t.sline = sline;
    t.sfile = sfile;
    if (c == '"') {
      t.k = TK::Str;
      p++;
      while (p < e && *p != '"') {
        if (*p == '\\' && p + 1 < e) { t.s += p[1]; p += 2; continue; }
        t.s += *p++;
      }
      p++;
    } else if (std::isdigit((unsigned char)c)) {
      t.k = TK::Num;
      const char* b = p;
      if (c == '0' && p + 1 < e && (p[1] == 'x' || p[1] == 'X' || p[1] == 'f' || p[1] == 'F' || p[1] == 'd' || p[1] == 'D')) {
        p += 2;
        while (p < e && std::isxdigit((unsigned char)*p)) p++;
      } else {
        while (p < e && (std::isdigit((unsigned char)*p) || *p == '.')) p++;
        if (p < e && (*p == 'e' || *p == 'E')) {
          p++;
          if (p < e && (*p == '+' || *p == '-')) p++;
          while (p < e && std::isdigit((unsigned char)*p)) p++;
        }
      }
      if (p < e && (*p == 'U' || *p == 'u')) p++;
      t.s.assign(b, p);
    } else if (is_word_start(c)) {
      t.k = TK::Word;
      const char* b = p;
      while (p < e) {
        if (is_word_char(*p)) { p++; continue; }
        if (*p == ':' && p + 1 < e && p[1] == ':') { p += 2; continue; }  // ex. shared::cta
        break;
      }
      t.s.assign(b, p);
    } else {
      t.k = TK::Punct;
      t.p = c;
      p++;
    }
    out.push_back(std::move(t));
  }
  Token end;
  end.k = TK::End;
  end.line = line;
  out.push_back(end);
  return out;
}

// ===========================================================================
// Opérandes bruts
// ===========================================================================
struct ROp {
  enum K : uint8_t { Name, Num, Mem, Vec, Paren, Sink, Dual } k = Name;
  std::string name, name2;  // Name / Dual (a|b)
  bool neg = false;         // !%p
  std::string num;          // Num
  bool num_neg = false;
  // Mem : [base + off] ; base vide => absolu
  std::string base;
  int64_t off = 0;
  bool base_is_num = false;
  bool generic_fn = false;  // generic(sym)
  std::vector<ROp> elems;   // Vec / Paren
};

struct Name {
  enum K : uint8_t { Reg, Sym } k;
  uint32_t id;
  uint8_t width;
  Ty ty;
};

struct Mods {
  std::string base;
  std::vector<std::string> m;
  std::vector<Ty> types;
  bool has(const char* s) const {
    for (auto& x : m)
      if (x == s) return true;
    return false;
  }
};

uint64_t parse_int_lit(const std::string& s, bool& ok) {
  ok = true;
  std::string t = s;
  if (!t.empty() && (t.back() == 'U' || t.back() == 'u')) t.pop_back();
  const char* c = t.c_str();
  char* end = nullptr;
  uint64_t v;
  if (t.size() > 1 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X')) v = strtoull(c + 2, &end, 16);
  else if (t.size() > 1 && t[0] == '0' && std::isdigit((unsigned char)t[1])) v = strtoull(c, &end, 8);
  else v = strtoull(c, &end, 10);
  if (!end || *end) ok = false;
  return v;
}

class Parser {
 public:
  Parser(const std::string& text, Module& m) : M(m) { toks = lex(text, &m.files); }
  bool run(std::string* err);

 private:
  std::vector<Token> toks;
  size_t i = 0;
  Module& M;
  std::string err_;

  // État de la fonction courante
  Function* F = nullptr;
  uint32_t Fidx = 0;
  std::vector<std::unordered_map<std::string, Name>> scopes;
  std::unordered_map<std::string, uint32_t> labels;
  struct LabelFix { uint32_t instr; int which; std::string label; uint32_t line; };
  std::vector<LabelFix> label_fixes;
  struct InitFix { uint8_t* dst; uint32_t size; std::string sym; int64_t add; uint32_t line; };
  std::vector<InitFix> init_fixes;
  std::vector<std::pair<uint32_t, uint32_t>> extern_shared_aligns;
  uint32_t dyn_shared_align = 16;

  // ---- utilitaires de tokens ----
  const Token& cur() const { return toks[i]; }
  const Token& peek(size_t k = 1) const { return toks[std::min(i + k, toks.size() - 1)]; }
  bool is_p(char c) const { return cur().k == TK::Punct && cur().p == c; }
  bool is_w(const char* w) const { return cur().k == TK::Word && cur().s == w; }
  bool fail(const std::string& m) {
    if (err_.empty()) err_ = format("ligne %u : %s", cur().line, m.c_str());
    return false;
  }
  bool expect_p(char c) {
    if (!is_p(c)) return fail(format("'%c' attendu, trouvé « %s »", c, tok_str(cur()).c_str()));
    i++;
    return true;
  }
  static std::string tok_str(const Token& t) {
    if (t.k == TK::Punct) return std::string(1, t.p);
    if (t.k == TK::End) return "<fin>";
    return t.s;
  }
  void skip_statement() {
    while (cur().k != TK::End && !is_p(';')) i++;
    if (is_p(';')) i++;
  }
  void skip_braces() {
    int depth = 0;
    while (cur().k != TK::End) {
      if (is_p('{')) depth++;
      else if (is_p('}')) {
        depth--;
        if (depth == 0) { i++; return; }
      }
      i++;
    }
  }

  // ---- portées ----
  Name* lookup(const std::string& n) {
    for (size_t s = scopes.size(); s-- > 0;) {
      auto it = scopes[s].find(n);
      if (it != scopes[s].end()) return &it->second;
    }
    return nullptr;
  }
  uint32_t add_sym(Symbol s, bool module_scope) {
    uint32_t id = (uint32_t)M.syms.size();
    std::string n = s.name;
    M.syms.push_back(std::move(s));
    if (module_scope) {
      M.global_syms[n] = id;
      if (!scopes.empty()) scopes.front()[n] = Name{Name::Sym, id, 64, Ty::B64};
    } else {
      scopes.back()[n] = Name{Name::Sym, id, 64, Ty::B64};
    }
    return id;
  }

  // ---- analyse ----
  bool top_level();
  bool parse_var_decl(bool in_function, bool is_extern, bool is_visible);
  bool parse_initializer(uint8_t* data, uint32_t elem_size, Ty ty, uint32_t total, uint32_t& pos);
  bool parse_function(bool is_entry, bool is_extern);
  bool parse_params(std::vector<ParamDecl>& out, bool kernel);
  bool parse_body();
  bool parse_statement();
  bool parse_reg_decl();
  bool parse_instruction();
  uint32_t src_line_ = 0, src_file_ = 0;  // position source de l'instruction en cours
  bool parse_operand(ROp& o);
  bool parse_mem(ROp& o);

  // ---- décodage ----
  bool decode(const std::string& opword, std::vector<ROp>& ops, int guard, bool guard_neg, uint32_t line);
  bool conv(const ROp& r, Ty imm_ty, Operand& out, bool is_branch_target = false);
  uint64_t imm_bits(const ROp& r, Ty ty, bool& ok);
  bool link(std::string* err);
  bool resolve_operand(Operand& o, const Function& fn);
};

// ---------------------------------------------------------------------------
bool Parser::run(std::string* err) {
  scopes.emplace_back();  // portée module
  while (cur().k != TK::End) {
    if (!top_level()) break;
  }
  if (err_.empty()) link(nullptr);
  if (!err_.empty()) {
    if (err) *err = err_;
    return false;
  }
  return true;
}

bool Parser::top_level() {
  const Token& t = cur();
  if (t.k == TK::Punct && t.p == ';') { i++; return true; }
  if (t.k != TK::Word) return fail("directive attendue, trouvé « " + tok_str(t) + " »");
  const std::string& w = t.s;
  if (w == ".version") {
    i++;
    if (cur().k == TK::Num) {
      std::string v = cur().s;
      M.version_major = atoi(v.c_str());
      size_t d = v.find('.');
      M.version_minor = d == std::string::npos ? 0 : atoi(v.c_str() + d + 1);
      i++;
    }
    return true;
  }
  if (w == ".target") {
    i++;
    M.target = cur().s;
    i++;
    while (is_p(',')) { i++; i++; }
    return true;
  }
  if (w == ".address_size") {
    i++;
    if (cur().s != "64") return fail("seul .address_size 64 est supporté");
    i++;
    return true;
  }
  if (w == ".section") { i++; i++; skip_braces(); return true; }
  if (w == ".pragma") { skip_statement(); return true; }
  if (w == ".alias") { skip_statement(); return true; }
  bool is_extern = false, is_visible = false;
  while (cur().k == TK::Word && (cur().s == ".extern" || cur().s == ".visible" || cur().s == ".weak" || cur().s == ".common")) {
    if (cur().s == ".extern") is_extern = true;
    if (cur().s == ".visible") is_visible = true;
    i++;
  }
  if (is_w(".entry")) { i++; return parse_function(true, is_extern); }
  if (is_w(".func")) { i++; return parse_function(false, is_extern); }
  if (is_w(".global") || is_w(".const") || is_w(".shared") || is_w(".local") || is_w(".tex") || is_w(".surfref") || is_w(".texref") || is_w(".samplerref"))
    return parse_var_decl(false, is_extern, is_visible);
  return fail("directive inattendue « " + w + " »");
}

// ---------------------------------------------------------------------------
// Déclarations de variables
// ---------------------------------------------------------------------------
bool Parser::parse_var_decl(bool in_function, bool is_extern, bool is_visible) {
  std::string space = cur().s;
  i++;
  if (space == ".tex" || space == ".texref" || space == ".surfref" || space == ".samplerref") {
    GE_WARN("ptx", "références de texture/surface non supportées (ignorées)");
    skip_statement();
    return true;
  }
  uint32_t align = 0;
  int vec = 1;
  Ty ty = Ty::None;
  while (cur().k == TK::Word) {
    const std::string& w = cur().s;
    if (w == ".align") { i++; align = (uint32_t)atoi(cur().s.c_str()); i++; continue; }
    if (w == ".attribute") {  // .attribute(.managed)
      i++;
      if (is_p('(')) { while (!is_p(')') && cur().k != TK::End) i++; i++; }
      continue;
    }
    if (w == ".v2") { vec = 2; i++; continue; }
    if (w == ".v4") { vec = 4; i++; continue; }
    if (w == ".v8") { vec = 8; i++; continue; }
    if (w == ".ptr") { i++; continue; }
    Ty t2 = parse_type(w);
    if (t2 != Ty::None) { ty = t2; i++; break; }
    break;
  }
  if (ty == Ty::None) return fail("type de variable attendu");
  uint32_t esize = (uint32_t)ty_bytes(ty) * (uint32_t)vec;
  if (ty == Ty::Pred) esize = 1;
  if (!align) align = esize ? esize : 1;
  while (true) {
    if (cur().k != TK::Word) return fail("nom de variable attendu");
    std::string name = cur().s;
    i++;
    uint64_t count = 1;
    bool unsized = false;
    while (is_p('[')) {
      i++;
      if (is_p(']')) { unsized = true; i++; continue; }
      bool ok;
      uint64_t n = parse_int_lit(cur().s, ok);
      if (!ok) return fail("taille de tableau invalide");
      i++;
      if (!expect_p(']')) return false;
      count *= n;
    }
    // Les variables .reg ne passent pas par ici
    uint64_t size = count * esize;
    Symbol s;
    s.name = name;
    s.size = (uint32_t)size;
    s.align = align;
    s.owner = in_function ? (int)Fidx : -1;
    bool has_init = is_p('=');
    if (space == ".global" || space == ".const") {
      s.kind = space == ".global" ? SymKind::GlobalVar : SymKind::ConstVar;
      if (is_extern && !has_init && size == 0) GE_WARN("ptx", "variable externe « %s » sans définition", name.c_str());
      size_t alloc = std::max<uint64_t>(size, 16);
      size_t al = std::max<uint32_t>(align, 16);
      void* mem = aligned_alloc(al, (alloc + al - 1) / al * al);
      memset(mem, 0, alloc);
      M.allocations.push_back(mem);
      mem_register(mem, alloc, MemKind::Module);
      s.host = (uint8_t*)mem;
      if (has_init) {
        i++;
        uint32_t pos = 0;
        if (!parse_initializer(s.host, esize / (uint32_t)vec, ty, (uint32_t)size, pos)) return false;
      }
    } else if (space == ".shared") {
      if (is_extern || unsized) {
        s.kind = SymKind::ExternShared;
        dyn_shared_align = std::max(dyn_shared_align, align);
      } else if (in_function && F->is_entry) {
        s.kind = SymKind::SharedVar;
        s.entry_local = true;
        F->entry_shared = (F->entry_shared + align - 1) / align * align;
        s.offset = F->entry_shared;
        F->entry_shared += (uint32_t)size;
      } else {
        s.kind = SymKind::SharedVar;
        M.shared_region = (M.shared_region + align - 1) / align * align;
        s.offset = M.shared_region;
        M.shared_region += (uint32_t)size;
      }
      if (has_init) return fail("initialisation de variable .shared interdite");
    } else if (space == ".local") {
      if (!in_function) {
        // .local de portée module : traité comme local à chaque fonction (rare)
        return fail(".local de portée module non supporté");
      }
      s.kind = SymKind::LocalVar;
      F->local_size = (F->local_size + align - 1) / align * align;
      F->local_align = std::max(F->local_align, align);
      s.offset = F->local_size;
      F->local_size += (uint32_t)size;
      if (has_init) return fail("initialisation de variable .local interdite");
    } else {
      return fail("espace d'état inconnu " + space);
    }
    (void)is_visible;
    add_sym(std::move(s), !in_function);
    if (is_p(',')) { i++; continue; }
    break;
  }
  if (!expect_p(';')) return false;
  return true;
}

static void store_scalar(uint8_t* dst, uint32_t size, uint64_t bits) { memcpy(dst, &bits, size); }

bool Parser::parse_initializer(uint8_t* data, uint32_t esize, Ty ty, uint32_t total, uint32_t& pos) {
  if (is_p('{')) {
    i++;
    while (!is_p('}')) {
      if (!parse_initializer(data, esize, ty, total, pos)) return false;
      if (is_p(',')) i++;
      else if (!is_p('}')) return fail("',' ou '}' attendu dans l'initialisation");
    }
    i++;
    return true;
  }
  if (pos + esize > total) return fail("trop de valeurs d'initialisation");
  bool neg = false;
  if (is_p('-')) { neg = true; i++; }
  if (cur().k == TK::Num) {
    ROp r;
    r.k = ROp::Num;
    r.num = cur().s;
    r.num_neg = neg;
    i++;
    bool ok;
    uint64_t b = imm_bits(r, ty, ok);
    if (!ok) return fail("littéral invalide");
    store_scalar(data + pos, esize, b);
    pos += esize;
    return true;
  }
  if (cur().k == TK::Word) {
    std::string sym = cur().s;
    i++;
    if (sym == "generic" || sym == "global" || sym == "const") {  // generic(sym)
      if (!expect_p('(')) return false;
      sym = cur().s;
      i++;
      if (!expect_p(')')) return false;
    }
    int64_t add = 0;
    if (is_p('+') || is_p('-')) {
      bool m = is_p('-');
      i++;
      bool ok;
      add = (int64_t)parse_int_lit(cur().s, ok);
      if (m) add = -add;
      i++;
    }
    init_fixes.push_back({data + pos, esize, sym, add, cur().line});
    pos += esize;
    return true;
  }
  return fail("valeur d'initialisation invalide");
}

// ---------------------------------------------------------------------------
// Fonctions
// ---------------------------------------------------------------------------
static StateSpace space_of(const std::string& w) {
  std::string s = w[0] == '.' ? w.substr(1) : w;
  if (s.rfind("global", 0) == 0) return StateSpace::Global;
  if (s.rfind("shared", 0) == 0) return StateSpace::Shared;
  if (s.rfind("local", 0) == 0) return StateSpace::Local;
  if (s.rfind("const", 0) == 0) return StateSpace::Const;
  if (s.rfind("param", 0) == 0) return StateSpace::Param;
  return StateSpace::Generic;
}

bool Parser::parse_params(std::vector<ParamDecl>& out, bool kernel) {
  if (!expect_p('(')) return false;
  while (!is_p(')')) {
    if (cur().k == TK::End) return fail("liste de paramètres non terminée");
    ParamDecl p;
    bool is_reg = false;
    if (is_w(".param")) i++;
    else if (is_w(".reg")) { is_reg = true; i++; }
    else return fail("« .param » attendu");
    uint32_t align = 0;
    while (cur().k == TK::Word && cur().s[0] == '.') {
      const std::string& w = cur().s;
      if (w == ".align") { i++; align = (uint32_t)atoi(cur().s.c_str()); i++; continue; }
      if (w == ".ptr") {
        p.is_ptr = true;
        i++;
        if (cur().k == TK::Word && (cur().s == ".global" || cur().s == ".shared" || cur().s == ".const" || cur().s == ".local")) {
          p.ptr_space = space_of(cur().s);
          i++;
        }
        continue;
      }
      Ty t = parse_type(w);
      if (t != Ty::None) { p.ty = t; i++; continue; }
      break;
    }
    if (cur().k != TK::Word) return fail("nom de paramètre attendu");
    p.name = cur().s;
    i++;
    uint32_t count = 1;
    if (is_p('[')) {
      i++;
      bool ok;
      count = (uint32_t)parse_int_lit(cur().s, ok);
      i++;
      if (!expect_p(']')) return false;
    }
    uint32_t es = p.ty == Ty::Pred ? 4 : (uint32_t)ty_bytes(p.ty);
    p.size = es * count;
    p.align = align ? align : std::max<uint32_t>(es, 1);
    (void)is_reg;
    (void)kernel;
    out.push_back(p);
    if (is_p(',')) i++;
  }
  i++;
  return true;
}

bool Parser::parse_function(bool is_entry, bool is_extern) {
  std::vector<ParamDecl> rets, params;
  if (!is_entry && is_p('(')) {
    if (!parse_params(rets, false)) return false;
  }
  if (cur().k != TK::Word) return fail("nom de fonction attendu");
  std::string name = cur().s;
  i++;
  if (is_p('(')) {
    if (!parse_params(params, is_entry)) return false;
  }
  // Fonction déjà déclarée (prototype) ?
  uint32_t idx;
  auto it = M.func_index.find(name);
  if (it != M.func_index.end()) {
    idx = it->second;
  } else {
    idx = (uint32_t)M.funcs.size();
    auto fn = std::make_unique<Function>();
    fn->name = name;
    M.funcs.push_back(std::move(fn));
    M.func_index[name] = idx;
    Symbol s;
    s.name = name;
    s.kind = SymKind::Function;
    s.func = idx;
    add_sym(std::move(s), true);
  }
  Function* fn = M.funcs[idx].get();
  fn->is_entry = is_entry;
  (void)is_extern;
  // Directives de performance
  while (cur().k == TK::Word && cur().s[0] == '.') {
    const std::string& w = cur().s;
    if (w == ".maxntid" || w == ".reqntid") {
      uint32_t* dst = w == ".maxntid" ? fn->maxntid : fn->reqntid;
      i++;
      for (int d = 0; d < 3; d++) {
        bool ok;
        dst[d] = (uint32_t)parse_int_lit(cur().s, ok);
        i++;
        if (!is_p(',')) break;
        i++;
      }
      continue;
    }
    if (w == ".minnctapersm" || w == ".maxnreg" || w == ".maxnctapersm" || w == ".maxclusterrank") { i += 2; continue; }
    if (w == ".reqnctapercluster") { i++; while (cur().k == TK::Num || is_p(',')) i++; continue; }
    if (w == ".noreturn" || w == ".explicitcluster" || w == ".abi_preserve" || w == ".abi_preserve_control") { i++; if (cur().k == TK::Num) i++; continue; }
    if (w == ".pragma") { i++; i++; if (is_p(';')) i++; continue; }
    break;
  }
  if (is_p(';')) {  // simple déclaration
    i++;
    if (fn->params.empty() && fn->rets.empty() && !fn->has_body) {
      fn->params = params;
      fn->rets = rets;
    }
    return true;
  }
  if (!is_p('{')) return fail("corps de fonction attendu pour " + name);
  if (fn->has_body) return fail("fonction définie deux fois : " + name);

  F = fn;
  Fidx = idx;
  fn->has_body = true;
  fn->params = params;
  fn->rets = rets;
  labels.clear();
  label_fixes.clear();
  scopes.emplace_back();  // portée des paramètres

  // Disposition des paramètres
  if (is_entry) {
    uint32_t off = 0;
    for (auto& p : fn->params) {
      off = (off + p.align - 1) / p.align * p.align;
      p.offset = off;
      off += p.size;
      Symbol s;
      s.name = p.name;
      s.kind = SymKind::KernelParam;
      s.offset = p.offset;
      s.size = p.size;
      s.owner = (int)idx;
      add_sym(std::move(s), false);
    }
    fn->kparam_size = off;
  } else {
    uint32_t off = 0;
    for (auto* lst : {&fn->params, &fn->rets}) {
      for (auto& p : *lst) {
        off = (off + p.align - 1) / p.align * p.align;
        p.offset = off;
        off += p.size;
        Symbol s;
        s.name = p.name;
        s.kind = SymKind::FuncParam;
        s.offset = p.offset;
        s.size = p.size;
        s.owner = (int)idx;
        add_sym(std::move(s), false);
      }
    }
    fn->pmem_size = off;
  }

  if (!parse_body()) return false;
  scopes.pop_back();

  // Résolution des étiquettes
  for (auto& lf : label_fixes) {
    auto li = labels.find(lf.label);
    if (li == labels.end()) {
      err_ = format("ligne %u : étiquette inconnue « %s »", lf.line, lf.label.c_str());
      return false;
    }
    Instr& in = fn->code[lf.instr];
    if (lf.which < 0) in.target = li->second;
    else fn->vecpool[(size_t)lf.which].imm = li->second;
  }
  // Garde-fou : un « ret » implicite en fin de fonction
  Instr r;
  r.op = Op::Ret;
  fn->code.push_back(r);
  fn->pmem_size = (fn->pmem_size + 15) / 16 * 16;
  F = nullptr;
  return true;
}

bool Parser::parse_body() {
  if (!expect_p('{')) return false;
  scopes.emplace_back();
  while (!is_p('}')) {
    if (cur().k == TK::End) return fail("corps de fonction non terminé");
    if (!parse_statement()) return false;
  }
  i++;
  scopes.pop_back();
  return true;
}

bool Parser::parse_reg_decl() {
  i++;  // .reg
  Ty ty = Ty::None;
  int vec = 1;
  while (cur().k == TK::Word && cur().s[0] == '.') {
    if (cur().s == ".v2") vec = 2;
    else if (cur().s == ".v4") vec = 4;
    else if (cur().s == ".align") { i++; }
    else {
      Ty t = parse_type(cur().s);
      if (t != Ty::None) ty = t;
    }
    i++;
  }
  if (ty == Ty::None) return fail("type de registre attendu");
  if (vec != 1) return fail("registres vectoriels non supportés");
  uint8_t width = ty == Ty::Pred ? 1 : (uint8_t)std::min(ty_bits(ty), 64);
  while (true) {
    if (cur().k != TK::Word) return fail("nom de registre attendu");
    std::string base = cur().s;
    i++;
    if (is_p('<')) {
      i++;
      bool ok;
      uint32_t n = (uint32_t)parse_int_lit(cur().s, ok);
      i++;
      if (!expect_p('>')) return false;
      for (uint32_t k = 0; k < n; k++)
        scopes.back()[base + std::to_string(k)] = Name{Name::Reg, F->nregs++, width, ty};
    } else {
      scopes.back()[base] = Name{Name::Reg, F->nregs++, width, ty};
    }
    if (is_p(',')) { i++; continue; }
    break;
  }
  return expect_p(';');
}

bool Parser::parse_statement() {
  const Token& t = cur();
  if (t.k == TK::Punct) {
    if (t.p == '{') return parse_body();
    if (t.p == ';') { i++; return true; }
    if (t.p == '@') return parse_instruction();
    return fail("symbole inattendu « " + tok_str(t) + " »");
  }
  if (t.k != TK::Word) return fail("instruction attendue");
  // Étiquette
  if (peek().k == TK::Punct && peek().p == ':') {
    std::string lab = t.s;
    i += 2;
    if (is_w(".callprototype")) { skip_statement(); return true; }
    labels[lab] = (uint32_t)F->code.size();
    return true;
  }
  const std::string& w = t.s;
  if (w == ".reg") return parse_reg_decl();
  if (w == ".param") {
    // paramètre de site d'appel
    i++;
    ParamDecl p;
    uint32_t align = 0;
    while (cur().k == TK::Word && cur().s[0] == '.') {
      if (cur().s == ".align") { i++; align = (uint32_t)atoi(cur().s.c_str()); i++; continue; }
      Ty ty = parse_type(cur().s);
      if (ty != Ty::None) p.ty = ty;
      i++;
    }
    while (true) {
      if (cur().k != TK::Word) return fail("nom de paramètre attendu");
      std::string name = cur().s;
      i++;
      uint32_t count = 1;
      if (is_p('[')) {
        i++;
        bool ok;
        count = (uint32_t)parse_int_lit(cur().s, ok);
        i++;
        if (!expect_p(']')) return false;
      }
      uint32_t es = p.ty == Ty::Pred ? 4 : (uint32_t)ty_bytes(p.ty);
      uint32_t al = align ? align : std::max<uint32_t>(es, 1);
      uint32_t size = es * count;
      F->pmem_size = (F->pmem_size + al - 1) / al * al;
      Symbol s;
      s.name = name;
      s.kind = SymKind::FuncParam;
      s.offset = F->pmem_size;
      s.size = size;
      s.owner = (int)Fidx;
      F->pmem_size += size;
      add_sym(std::move(s), false);
      if (is_p(',')) { i++; continue; }
      break;
    }
    return expect_p(';');
  }
  if (w == ".local" || w == ".shared" || w == ".global" || w == ".const") return parse_var_decl(true, false, false);
  if (w == ".pragma") { skip_statement(); return true; }
  if (w[0] == '.') { skip_statement(); return true; }  // directive inconnue dans un corps : ignorée
  return parse_instruction();
}

bool Parser::parse_mem(ROp& o) {
  o.k = ROp::Mem;
  i++;  // [
  bool neg = false;
  bool have_base = false;
  while (!is_p(']')) {
    if (cur().k == TK::End) return fail("']' attendu");
    if (is_p('+')) { neg = false; i++; continue; }
    if (is_p('-')) { neg = !neg; i++; continue; }
    if (cur().k == TK::Num) {
      bool ok;
      int64_t v = (int64_t)parse_int_lit(cur().s, ok);
      if (!ok) return fail("décalage invalide " + cur().s);
      o.off += neg ? -v : v;
      neg = false;
      i++;
      continue;
    }
    if (cur().k == TK::Word) {
      if (have_base) return fail("adresse avec plusieurs bases");
      std::string w = cur().s;
      i++;
      if ((w == "generic" || w == "global" || w == "shared") && is_p('(')) {
        i++;
        w = cur().s;
        i++;
        if (!expect_p(')')) return false;
      }
      o.base = w;
      have_base = true;
      continue;
    }
    return fail("adresse invalide");
  }
  i++;
  return true;
}

bool Parser::parse_operand(ROp& o) {
  if (is_p('[')) return parse_mem(o);
  if (is_p('{')) {
    o.k = ROp::Vec;
    i++;
    while (!is_p('}')) {
      ROp e;
      if (!parse_operand(e)) return false;
      o.elems.push_back(std::move(e));
      if (is_p(',')) i++;
      else if (!is_p('}')) return fail("',' ou '}' attendu");
    }
    i++;
    return true;
  }
  if (is_p('(')) {
    o.k = ROp::Paren;
    i++;
    while (!is_p(')')) {
      ROp e;
      if (!parse_operand(e)) return false;
      o.elems.push_back(std::move(e));
      if (is_p(',')) i++;
      else if (!is_p(')')) return fail("',' ou ')' attendu");
    }
    i++;
    return true;
  }
  if (is_p('!')) {
    i++;
    if (!parse_operand(o)) return false;
    o.neg = true;
    return true;
  }
  if (is_p('-') || is_p('+')) {
    bool neg = is_p('-');
    i++;
    if (cur().k != TK::Num) return fail("nombre attendu après le signe");
    o.k = ROp::Num;
    o.num = cur().s;
    o.num_neg = neg;
    i++;
    return true;
  }
  if (cur().k == TK::Num) {
    o.k = ROp::Num;
    o.num = cur().s;
    i++;
    return true;
  }
  if (cur().k == TK::Word) {
    o.k = ROp::Name;
    o.name = cur().s;
    i++;
    if (o.name == "_") o.k = ROp::Sink;
    if (is_p('|')) {  // destination double « %p|%q »
      i++;
      o.k = ROp::Dual;
      o.name2 = cur().s;
      i++;
    } else if (is_p('+') && peek().k == TK::Num) {  // sym+off
      i++;
      bool ok;
      o.off = (int64_t)parse_int_lit(cur().s, ok);
      i++;
    }
    return true;
  }
  return fail("opérande invalide « " + tok_str(cur()) + " »");
}

bool Parser::parse_instruction() {
  int guard = -1;
  bool gneg = false;
  uint32_t line = cur().line;
  src_line_ = cur().sline;
  src_file_ = cur().sfile;
  if (is_p('@')) {
    i++;
    if (is_p('!')) { gneg = true; i++; }
    Name* n = lookup(cur().s);
    if (!n || n->k != Name::Reg) return fail("prédicat de garde inconnu « " + cur().s + " »");
    guard = (int)n->id;
    i++;
  }
  if (cur().k != TK::Word) return fail("opcode attendu");
  std::string opword = cur().s;
  i++;
  std::vector<ROp> ops;
  while (!is_p(';')) {
    if (cur().k == TK::End) return fail("';' attendu");
    ROp o;
    if (!parse_operand(o)) return false;
    ops.push_back(std::move(o));
    if (is_p(',')) i++;
    else if (!is_p(';')) return fail("',' ou ';' attendu après un opérande (« " + tok_str(cur()) + " »)");
  }
  i++;
  return decode(opword, ops, guard, gneg, line);
}

// ---------------------------------------------------------------------------
// Conversion des opérandes
// ---------------------------------------------------------------------------
uint64_t Parser::imm_bits(const ROp& r, Ty ty, bool& ok) {
  ok = true;
  const std::string& s = r.num;
  bool is_f32hex = s.size() > 2 && s[0] == '0' && (s[1] == 'f' || s[1] == 'F');
  bool is_f64hex = s.size() > 2 && s[0] == '0' && (s[1] == 'd' || s[1] == 'D');
  bool is_dec_float = !is_f32hex && !is_f64hex && !(s.size() > 1 && (s[1] == 'x' || s[1] == 'X')) &&
                      (s.find('.') != std::string::npos || s.find('e') != std::string::npos || s.find('E') != std::string::npos);
  auto to_type = [&](double d) -> uint64_t {
    switch (ty) {
      case Ty::F32: case Ty::TF32: { float f = (float)d; uint32_t b; memcpy(&b, &f, 4); return b; }
      case Ty::F64: { uint64_t b; memcpy(&b, &d, 8); return b; }
      case Ty::F16: return float_to_half((float)d);
      case Ty::BF16: return float_to_bf16((float)d);
      case Ty::F16X2: { uint32_t h = float_to_half((float)d); return h | (h << 16); }
      case Ty::BF16X2: { uint32_t h = float_to_bf16((float)d); return h | (h << 16); }
      default: return (uint64_t)(int64_t)d;
    }
  };
  if (is_f32hex) {
    uint32_t b = (uint32_t)strtoull(s.c_str() + 2, nullptr, 16);
    float f;
    memcpy(&f, &b, 4);
    if (r.num_neg) f = -f;
    if (ty == Ty::F64) return to_type((double)f);
    if (ty == Ty::F16 || ty == Ty::BF16 || ty == Ty::F16X2 || ty == Ty::BF16X2) return to_type((double)f);
    memcpy(&b, &f, 4);
    return b;
  }
  if (is_f64hex) {
    uint64_t b = strtoull(s.c_str() + 2, nullptr, 16);
    double d;
    memcpy(&d, &b, 8);
    if (r.num_neg) d = -d;
    return to_type(d);
  }
  if (is_dec_float) {
    double d = strtod(s.c_str(), nullptr);
    if (r.num_neg) d = -d;
    return to_type(d);
  }
  uint64_t v = parse_int_lit(s, ok);
  if (!ok) return 0;
  if (r.num_neg) v = (uint64_t)(-(int64_t)v);
  if (ty_float(ty)) return to_type((double)(int64_t)v);
  return v;
}

static const std::unordered_map<std::string, uint32_t>& sreg_map() {
  static const std::unordered_map<std::string, uint32_t> m = [] {
    std::unordered_map<std::string, uint32_t> r = {
        {"%tid.x", SR_TID_X}, {"%tid.y", SR_TID_Y}, {"%tid.z", SR_TID_Z},
        {"%ntid.x", SR_NTID_X}, {"%ntid.y", SR_NTID_Y}, {"%ntid.z", SR_NTID_Z},
        {"%ctaid.x", SR_CTAID_X}, {"%ctaid.y", SR_CTAID_Y}, {"%ctaid.z", SR_CTAID_Z},
        {"%nctaid.x", SR_NCTAID_X}, {"%nctaid.y", SR_NCTAID_Y}, {"%nctaid.z", SR_NCTAID_Z},
        {"%laneid", SR_LANEID}, {"%warpid", SR_WARPID}, {"%nwarpid", SR_NWARPID},
        {"%smid", SR_SMID}, {"%nsmid", SR_NSMID}, {"%gridid", SR_GRIDID},
        {"%lanemask_eq", SR_LANEMASK_EQ}, {"%lanemask_le", SR_LANEMASK_LE}, {"%lanemask_lt", SR_LANEMASK_LT},
        {"%lanemask_ge", SR_LANEMASK_GE}, {"%lanemask_gt", SR_LANEMASK_GT},
        {"%clock", SR_CLOCK}, {"%clock_hi", SR_CLOCK_HI}, {"%clock64", SR_CLOCK64},
        {"%globaltimer", SR_GLOBALTIMER}, {"%globaltimer_lo", SR_GLOBALTIMER_LO}, {"%globaltimer_hi", SR_GLOBALTIMER_HI},
        {"%dynamic_shared_mem_size", SR_DYN_SMEM}, {"%total_smem_size", SR_TOTAL_SMEM}, {"%aggr_smem_size", SR_AGGR_SMEM},
        {"%clusterid.x", SR_CTAID_X}, {"%clusterid.y", SR_CTAID_Y}, {"%clusterid.z", SR_CTAID_Z},
        {"%nclusterid.x", SR_NCTAID_X}, {"%nclusterid.y", SR_NCTAID_Y}, {"%nclusterid.z", SR_NCTAID_Z},
        {"%cluster_ctaid.x", SR_ZERO}, {"%cluster_ctaid.y", SR_ZERO}, {"%cluster_ctaid.z", SR_ZERO},
        {"%cluster_nctaid.x", SR_ONE}, {"%cluster_nctaid.y", SR_ONE}, {"%cluster_nctaid.z", SR_ONE},
        {"%cluster_ctarank", SR_ZERO}, {"%cluster_nctarank", SR_ONE}, {"%is_explicit_cluster", SR_ZERO},
        {"%current_graph_exec", SR_ZERO},
    };
    for (int k = 0; k < 32; k++) r["%envreg" + std::to_string(k)] = SR_ZERO;
    for (int k = 0; k < 8; k++) {
      r["%pm" + std::to_string(k)] = SR_ZERO;
      r["%pm" + std::to_string(k) + "_64"] = SR_ZERO;
    }
    return r;
  }();
  return m;
}

bool Parser::conv(const ROp& r, Ty imm_ty, Operand& out, bool is_branch_target) {
  out = Operand{};
  switch (r.k) {
    case ROp::Sink: out.kind = OK::Sink; return true;
    case ROp::Num: {
      bool ok;
      out.kind = OK::Imm;
      out.imm = (int64_t)imm_bits(r, imm_ty, ok);
      if (!ok) return fail("littéral invalide « " + r.num + " »");
      return true;
    }
    case ROp::Name: {
      if (r.name == "WARP_SZ") { out.kind = OK::Imm; out.imm = 32; return true; }
      if (is_branch_target) {
        out.kind = OK::Label;
        return true;
      }
      if (Name* n = lookup(r.name)) {
        if (n->k == Name::Reg) {
          out.kind = OK::Reg;
          out.reg = n->id;
          out.width = n->width;
          out.neg = r.neg;
        } else {
          out.kind = OK::Sym;
          out.sym = n->id;
          out.imm = r.off;
        }
        return true;
      }
      auto& sm = sreg_map();
      auto it = sm.find(r.name);
      if (it != sm.end()) {
        out.kind = OK::SReg;
        out.reg = it->second;
        return true;
      }
      // Fonction pas encore déclarée (référence en avant)
      auto fi = M.func_index.find(r.name);
      if (fi != M.func_index.end()) {
        out.kind = OK::Func;
        out.reg = fi->second;
        return true;
      }
      return fail("identifiant inconnu « " + r.name + " »");
    }
    case ROp::Mem: {
      out.kind = OK::Mem;
      out.imm = r.off;
      if (r.base.empty()) {
        out.mbase = MBase::Abs;
        return true;
      }
      if (Name* n = lookup(r.base)) {
        if (n->k == Name::Reg) {
          out.mbase = MBase::Reg;
          out.reg = n->id;
        } else {
          out.mbase = MBase::Abs;  // résolu à l'édition de liens
          out.sym = n->id + 1;     // +1 : 0 = pas de symbole
        }
        return true;
      }
      return fail("base d'adresse inconnue « " + r.base + " »");
    }
    case ROp::Vec: {
      out.kind = OK::Vec;
      out.reg = (uint32_t)F->vecpool.size();
      out.count = (uint32_t)r.elems.size();
      std::vector<Operand> el(r.elems.size());
      for (size_t k = 0; k < r.elems.size(); k++)
        if (!conv(r.elems[k], imm_ty, el[k])) return false;
      for (auto& e : el) F->vecpool.push_back(e);
      return true;
    }
    default:
      return fail("forme d'opérande inattendue");
  }
}

// ---------------------------------------------------------------------------
// Décodage d'une instruction
// ---------------------------------------------------------------------------
static uint8_t parse_rnd(const std::string& s) {
  static const std::unordered_map<std::string, uint8_t> m = {
      {"rn", RN}, {"rz", RZ}, {"rm", RM}, {"rp", RP}, {"rni", RNI}, {"rzi", RZI}, {"rmi", RMI}, {"rpi", RPI}, {"rna", RNA}, {"rs", RS}};
  auto it = m.find(s);
  return it == m.end() ? RND_NONE : it->second;
}
static uint8_t parse_cmp(const std::string& s) {
  static const std::unordered_map<std::string, uint8_t> m = {
      {"eq", EQ}, {"ne", NE}, {"lt", LT}, {"le", LE}, {"gt", GT}, {"ge", GE}, {"lo", LO}, {"ls", LS}, {"hi", HI},
      {"hs", HS}, {"equ", EQU}, {"neu", NEU}, {"ltu", LTU}, {"leu", LEU}, {"gtu", GTU}, {"geu", GEU}, {"num", NUM}, {"nan", NAN_}};
  auto it = m.find(s);
  return it == m.end() ? CMP_NONE : it->second;
}

bool Parser::decode(const std::string& opword, std::vector<ROp>& ops, int guard, bool guard_neg, uint32_t line) {
  Mods md;
  {
    size_t p = opword.find('.');
    md.base = opword.substr(0, p);
    while (p != std::string::npos) {
      size_t q = opword.find('.', p + 1);
      std::string m = opword.substr(p + 1, q == std::string::npos ? std::string::npos : q - p - 1);
      md.m.push_back(m);
      Ty t = parse_type(m);
      if (t != Ty::None) md.types.push_back(t);
      p = q;
    }
  }
  Instr in;
  in.guard = guard;
  in.guard_neg = guard_neg;
  in.line = line;
  in.src_line = src_line_;
  in.src_file = src_file_;
  in.t = md.types.empty() ? Ty::None : md.types[0];
  in.t2 = md.types.size() > 1 ? md.types[1] : Ty::None;
  for (auto& m : md.m) {
    uint8_t r = parse_rnd(m);
    if (r != RND_NONE) in.rnd = r;
    if (m == "ftz") in.flags |= F_FTZ;
    else if (m == "sat" || m == "satfinite") in.flags |= F_SAT;
    else if (m == "approx") in.flags |= F_APPROX;
    else if (m == "full") in.flags |= F_APPROX;
    else if (m == "cc") in.flags |= F_CC_OUT;
    else if (m == "v2") in.vec = 2;
    else if (m == "v4") in.vec = 4;
    else if (m == "v8") in.vec = 8;
    else if (m == "volatile") in.flags |= F_VOLATILE;
    else if (m == "acquire") in.flags |= F_ACQUIRE;
    else if (m == "release" || m == "acq_rel") in.flags |= F_RELEASE | F_ACQUIRE;
    else if (m == "uni") in.flags |= F_UNI;
    else if (m == "relu") in.flags |= F_RELU;
    else if (m == "NaN") in.flags |= F_NAN;
    else if (m == "sync") in.flags |= F_SYNC;
    else if (m == "aligned") in.flags |= F_ALIGNED;
  }
  auto space_mod = [&]() {
    for (auto& m : md.m) {
      if (m.rfind("global", 0) == 0) return StateSpace::Global;
      if (m.rfind("shared", 0) == 0) return StateSpace::Shared;
      if (m.rfind("local", 0) == 0) return StateSpace::Local;
      if (m.rfind("const", 0) == 0) return StateSpace::Const;
      if (m.rfind("param", 0) == 0) return StateSpace::Param;
    }
    return StateSpace::Generic;
  };
  auto CV = [&](size_t k, Ty t, bool branch = false) -> bool {
    if (k >= ops.size()) return fail("opérande manquant pour " + opword);
    return conv(ops[k], t, in.ops[in.nops++], branch);
  };
  auto CVn = [&](size_t n, Ty t) -> bool {
    if (ops.size() < n) return fail(format("%s : %zu opérandes attendus", opword.c_str(), n));
    for (size_t k = 0; k < n; k++)
      if (!conv(ops[k], t, in.ops[in.nops++])) return false;
    return true;
  };
  const std::string& b = md.base;
  Ty t = in.t;

  auto emit = [&]() {
    F->code.push_back(in);
    return true;
  };
  auto unsupported = [&]() {
    in.op = Op::Unsupported;
    if (F->unsupported.empty()) F->unsupported = opword;
    in.target = (uint32_t)M.strings.size();  // nom de l'instruction pour le diagnostic
    M.strings.push_back(opword);
    in.nops = 0;
    return emit();
  };

  // --- Mouvements et mémoire ---
  if (b == "mov") {
    in.op = Op::Mov;
    if (!CVn(2, t)) return false;
    return emit();
  }
  if (b == "ld" || b == "ldu") {
    in.op = Op::Ld;
    in.space = space_mod();
    // Le type peut être absent du premier rang si un modificateur de cache précède : on prend le dernier type
    if (!md.types.empty()) in.t = md.types.back();
    if (!CVn(2, in.t)) return false;
    return emit();
  }
  if (b == "st") {
    in.op = Op::St;
    in.space = space_mod();
    if (!md.types.empty()) in.t = md.types.back();
    if (!CVn(2, in.t)) return false;
    return emit();
  }
  if (b == "prefetch" || b == "prefetchu" || b == "applypriority" || b == "discard" || b == "griddepcontrol" ||
      b == "setmaxnreg" || b == "pmevent") {
    in.op = Op::Nop;
    return emit();
  }
  if (b == "createpolicy") {
    in.op = Op::Mov;
    in.t = Ty::B64;
    if (!CV(0, Ty::B64)) return false;
    in.ops[1].kind = OK::Imm;
    in.ops[1].imm = 0;
    in.nops = 2;
    return emit();
  }
  if (b == "cvta") {
    in.op = md.has("to") ? Op::CvtaTo : Op::Cvta;
    in.space = space_mod();
    if (!CVn(2, Ty::U64)) return false;
    return emit();
  }
  if (b == "isspacep") {
    in.op = Op::Isspacep;
    in.space = space_mod();
    if (!CVn(2, Ty::U64)) return false;
    return emit();
  }
  if (b == "cvt") {
    in.op = Op::Cvt;
    if (md.types.size() < 2) return fail("cvt : deux types attendus");
    if (!CV(0, in.t)) return false;
    for (size_t k = 1; k < ops.size(); k++)
      if (!CV(k, in.t2)) return false;
    return emit();
  }
  // --- Arithmétique ---
  if (b == "add" || b == "sub" || b == "addc" || b == "subc") {
    in.op = b == "add" ? Op::Add : b == "sub" ? Op::Sub : b == "addc" ? Op::Addc : Op::Subc;
    if (!CVn(3, t)) return false;
    return emit();
  }
  if (b == "mul" || b == "mad" || b == "madc" || b == "mul24" || b == "mad24") {
    in.op = b == "mul" ? Op::Mul : b == "mad" ? Op::Mad : b == "madc" ? Op::Madc : b == "mul24" ? Op::Mul24 : Op::Mad24;
    if (md.has("lo")) in.sub = MUL_LO;
    else if (md.has("hi")) in.sub = MUL_HI;
    else if (md.has("wide")) in.sub = MUL_WIDE;
    size_t n = (in.op == Op::Mul || in.op == Op::Mul24) ? 3 : 4;
    if (!CV(0, t)) return false;
    if (!CV(1, t)) return false;
    if (!CV(2, t)) return false;
    if (n == 4) {
      Ty ct = t;
      if (in.sub == MUL_WIDE) {
        switch (t) {
          case Ty::S16: ct = Ty::S32; break; case Ty::U16: ct = Ty::U32; break;
          case Ty::S32: ct = Ty::S64; break; case Ty::U32: ct = Ty::U64; break;
          default: break;
        }
      }
      if (!CV(3, ct)) return false;
    }
    return emit();
  }
  if (b == "div" || b == "rem" || b == "min" || b == "max" || b == "copysign") {
    in.op = b == "div" ? Op::Div : b == "rem" ? Op::Rem : b == "min" ? Op::Min : b == "max" ? Op::Max : Op::Copysign;
    if (md.has("abs")) in.flags |= F_ABS;
    if (!CVn(3, t)) return false;
    return emit();
  }
  if (b == "abs" || b == "neg" || b == "not" || b == "cnot" || b == "popc" || b == "clz" || b == "brev" ||
      b == "rcp" || b == "sqrt" || b == "rsqrt" || b == "sin" || b == "cos" || b == "lg2" || b == "ex2" || b == "tanh") {
    static const std::unordered_map<std::string, Op> m = {
        {"abs", Op::Abs}, {"neg", Op::Neg}, {"not", Op::Not}, {"cnot", Op::Cnot}, {"popc", Op::Popc}, {"clz", Op::Clz},
        {"brev", Op::Brev}, {"rcp", Op::Rcp}, {"sqrt", Op::Sqrt}, {"rsqrt", Op::Rsqrt}, {"sin", Op::Sin}, {"cos", Op::Cos},
        {"lg2", Op::Lg2}, {"ex2", Op::Ex2}, {"tanh", Op::Tanh}};
    in.op = m.at(b);
    Ty dt = (in.op == Op::Popc || in.op == Op::Clz) ? Ty::U32 : t;
    if (!CV(0, dt)) return false;
    if (!CV(1, t)) return false;
    return emit();
  }
  if (b == "bfind") {
    in.op = Op::Bfind;
    if (md.has("shiftamt")) in.flags |= F_SHIFTAMT;
    if (!CV(0, Ty::U32) || !CV(1, t)) return false;
    return emit();
  }
  if (b == "fma") {
    in.op = Op::Fma;
    if (!CVn(4, t)) return false;
    return emit();
  }
  if (b == "sad") {
    in.op = Op::Sad;
    if (!CVn(4, t)) return false;
    return emit();
  }
  if (b == "and" || b == "or" || b == "xor") {
    in.op = b == "and" ? Op::And : b == "or" ? Op::Or : Op::Xor;
    if (!CVn(3, t)) return false;
    return emit();
  }
  if (b == "shl" || b == "shr") {
    in.op = b == "shl" ? Op::Shl : Op::Shr;
    if (!CV(0, t) || !CV(1, t) || !CV(2, Ty::U32)) return false;
    return emit();
  }
  if (b == "shf") {
    in.op = Op::Shf;
    if (md.has("l")) in.flags |= F_LEFT;
    if (md.has("clamp")) in.flags |= F_CLAMP;
    if (!CV(0, Ty::B32) || !CV(1, Ty::B32) || !CV(2, Ty::B32) || !CV(3, Ty::U32)) return false;
    return emit();
  }
  if (b == "bfe") {
    in.op = Op::Bfe;
    if (!CV(0, t) || !CV(1, t) || !CV(2, Ty::U32) || !CV(3, Ty::U32)) return false;
    return emit();
  }
  if (b == "bfi") {
    in.op = Op::Bfi;
    if (!CV(0, t) || !CV(1, t) || !CV(2, t) || !CV(3, Ty::U32) || !CV(4, Ty::U32)) return false;
    return emit();
  }
  if (b == "prmt") {
    in.op = Op::Prmt;
    in.sub = md.has("f4e") ? PRMT_F4E : md.has("b4e") ? PRMT_B4E : md.has("rc8") ? PRMT_RC8 : md.has("ecl") ? PRMT_ECL
             : md.has("ecr") ? PRMT_ECR : md.has("rc16") ? PRMT_RC16 : PRMT_DEFAULT;
    if (!CVn(4, Ty::B32)) return false;
    return emit();
  }
  if (b == "lop3") {
    in.op = Op::Lop3;
    if (!CVn(5, t)) return false;
    return emit();
  }
  if (b == "dp4a" || b == "dp2a") {
    in.op = b == "dp4a" ? Op::Dp4a : Op::Dp2a;
    if (md.has("hi")) in.flags |= F_HI;
    if (!CV(0, Ty::U32) || !CV(1, Ty::U32) || !CV(2, Ty::U32) || !CV(3, Ty::U32)) return false;
    return emit();
  }
  if (b == "testp") {
    in.op = Op::Testp;
    in.sub = md.has("finite") ? TP_FINITE : md.has("infinite") ? TP_INFINITE : md.has("number") ? TP_NUMBER
             : md.has("notanumber") ? TP_NAN : md.has("normal") ? TP_NORMAL : TP_SUBNORMAL;
    if (!CV(0, Ty::Pred) || !CV(1, t)) return false;
    return emit();
  }
  // --- Comparaisons / sélections ---
  if (b == "setp" || b == "set") {
    in.op = b == "setp" ? Op::Setp : Op::Set;
    if (md.m.empty()) return fail("setp : opérateur attendu");
    in.cmp = parse_cmp(md.m[0]);
    if (md.m.size() > 1) {
      if (md.m[1] == "and") in.bop = BAND;
      else if (md.m[1] == "or") in.bop = BOR;
      else if (md.m[1] == "xor") in.bop = BXOR;
    }
    Ty st = in.op == Op::Setp ? in.t : (md.types.size() > 1 ? md.types[1] : in.t);
    if (in.op == Op::Set) in.t2 = st;
    // destination (éventuellement double)
    Operand d;
    if (ops.empty()) return fail("setp : opérandes manquants");
    if (ops[0].k == ROp::Dual) {
      ROp a = ops[0], c = ops[0];
      a.k = c.k = ROp::Name;
      c.name = ops[0].name2;
      if (!conv(a, Ty::Pred, in.ops[0]) || !conv(c, Ty::Pred, in.ops[5])) return false;
      in.flags |= F_PRED_OUT;
    } else if (!conv(ops[0], in.op == Op::Setp ? Ty::Pred : in.t, in.ops[0])) {
      return false;
    }
    in.nops = 1;
    if (!CV(1, st) || !CV(2, st)) return false;
    if (ops.size() > 3 && !CV(3, Ty::Pred)) return false;
    return emit();
  }
  if (b == "selp") {
    in.op = Op::Selp;
    if (!CV(0, t) || !CV(1, t) || !CV(2, t) || !CV(3, Ty::Pred)) return false;
    return emit();
  }
  if (b == "slct") {
    in.op = Op::Slct;
    if (!CV(0, t) || !CV(1, t) || !CV(2, t) || !CV(3, in.t2)) return false;
    return emit();
  }
  // --- Contrôle de flot ---
  if (b == "bra") {
    in.op = Op::Bra;
    if (ops.empty() || ops[0].k != ROp::Name) return fail("bra : étiquette attendue");
    label_fixes.push_back({(uint32_t)F->code.size(), -1, ops[0].name, line});
    return emit();
  }
  if (b == "brx") {
    // brx.idx index, table ; la table est une étiquette vers une liste .branchtargets : non supporté
    return unsupported();
  }
  if (b == "ret") { in.op = Op::Ret; return emit(); }
  if (b == "exit") { in.op = Op::Exit; return emit(); }
  if (b == "trap") { in.op = Op::Trap; return emit(); }
  if (b == "brkpt") { in.op = Op::Nop; return emit(); }
  if (b == "call") {
    in.op = Op::Call;
    size_t k = 0;
    std::vector<Operand> rets, args;
    if (k < ops.size() && ops[k].k == ROp::Paren) {
      for (auto& e : ops[k].elems) {
        Operand o;
        if (!conv(e, Ty::B64, o)) return false;
        rets.push_back(o);
      }
      k++;
    }
    if (k >= ops.size()) return fail("call : cible attendue");
    // cible
    if (ops[k].k != ROp::Name) return fail("call : cible invalide");
    {
      const std::string& tn = ops[k].name;
      Name* n = lookup(tn);
      if (n && n->k == Name::Reg) {
        in.ops[0].kind = OK::Reg;
        in.ops[0].reg = n->id;
        in.ops[0].width = 64;
      } else {
        auto fi = M.func_index.find(tn);
        if (fi == M.func_index.end()) return fail("call : fonction inconnue « " + tn + " »");
        in.ops[0].kind = OK::Func;
        in.ops[0].reg = fi->second;
      }
      in.nops = 1;
    }
    k++;
    if (k < ops.size() && ops[k].k == ROp::Paren) {
      for (auto& e : ops[k].elems) {
        Operand o;
        if (!conv(e, Ty::B64, o)) return false;
        args.push_back(o);
      }
      k++;
    }
    in.call_rets = (uint32_t)F->vecpool.size();
    in.call_nrets = (uint32_t)rets.size();
    for (auto& o : rets) F->vecpool.push_back(o);
    in.call_args = (uint32_t)F->vecpool.size();
    in.call_nargs = (uint32_t)args.size();
    for (auto& o : args) F->vecpool.push_back(o);
    return emit();
  }
  // --- Synchronisation ---
  if (b == "bar" || b == "barrier") {
    bool warp = md.has("warp");
    if (warp) {
      in.op = Op::BarWarp;
      if (!CV(0, Ty::U32)) return false;
      return emit();
    }
    in.op = Op::Bar;
    in.sub = BAR_SYNC;
    if (md.has("arrive")) in.sub = BAR_ARRIVE;
    if (md.has("red")) {
      in.sub = md.has("popc") ? BAR_RED_POPC : md.has("and") ? BAR_RED_AND : BAR_RED_OR;
      // bar.red.op.type d, a{, b}, {!}c
      if (!CV(0, md.has("popc") ? Ty::U32 : Ty::Pred)) return false;
      if (!CV(1, Ty::U32)) return false;
      if (ops.size() == 4) {
        if (!CV(2, Ty::U32)) return false;
        if (!CV(3, Ty::Pred)) return false;
      } else {
        in.flags |= F_NOCOUNT;
        in.ops[in.nops++] = Operand{};  // pas de compte
        if (!CV(2, Ty::Pred)) return false;
      }
      return emit();
    }
    if (ops.empty()) {  // barrier.sync sans opérande (PTX 8) => id 0
      in.ops[0].kind = OK::Imm;
      in.ops[0].imm = 0;
      in.nops = 1;
      in.flags |= F_NOCOUNT;
      return emit();
    }
    if (!CV(0, Ty::U32)) return false;
    if (ops.size() > 1) {
      if (!CV(1, Ty::U32)) return false;
    } else {
      in.flags |= F_NOCOUNT;
    }
    return emit();
  }
  if (b == "membar" || b == "fence") {
    in.op = (md.has("proxy") || md.has("mbarrier_init")) ? Op::Nop : Op::Membar;
    return emit();
  }
  if (b == "atom" || b == "red") {
    in.op = b == "atom" ? Op::Atom : Op::Red;
    in.space = space_mod();
    static const std::unordered_map<std::string, uint8_t> am = {
        {"add", AT_ADD}, {"inc", AT_INC}, {"dec", AT_DEC}, {"min", AT_MIN}, {"max", AT_MAX}, {"and", AT_AND},
        {"or", AT_OR}, {"xor", AT_XOR}, {"exch", AT_EXCH}, {"cas", AT_CAS}};
    bool found = false;
    for (auto& m : md.m) {
      auto it = am.find(m);
      if (it != am.end()) { in.sub = it->second; found = true; }
    }
    if (!found) return fail("atom : opération attendue");
    if (!md.types.empty()) in.t = md.types.back();
    if (in.vec != 1) return unsupported();
    size_t expect = in.op == Op::Atom ? (in.sub == AT_CAS ? 4u : 3u) : 2u;  // + politique de cache éventuelle
    if (ops.size() < expect) return fail(opword + " : opérandes manquants");
    for (size_t k = 0; k < expect; k++)
      if (!CV(k, in.t)) return false;
    return emit();
  }
  if (b == "shfl") {
    in.op = Op::Shfl;
    in.sub = md.has("up") ? SH_UP : md.has("down") ? SH_DOWN : md.has("bfly") ? SH_BFLY : SH_IDX;
    if (ops.empty()) return fail("shfl : opérandes manquants");
    if (ops[0].k == ROp::Dual) {
      ROp a = ops[0], c = ops[0];
      a.k = c.k = ROp::Name;
      c.name = ops[0].name2;
      if (!conv(a, Ty::B32, in.ops[0]) || !conv(c, Ty::Pred, in.ops[5])) return false;
      in.flags |= F_PRED_OUT;
    } else if (!conv(ops[0], Ty::B32, in.ops[0])) {
      return false;
    }
    in.nops = 1;
    for (size_t k = 1; k < ops.size(); k++)
      if (!CV(k, Ty::B32)) return false;
    return emit();
  }
  if (b == "vote") {
    in.op = Op::Vote;
    in.sub = md.has("all") ? VO_ALL : md.has("any") ? VO_ANY : md.has("uni") ? VO_UNI : VO_BALLOT;
    if (!CV(0, in.sub == VO_BALLOT ? Ty::B32 : Ty::Pred)) return false;
    if (!CV(1, Ty::Pred)) return false;
    if (ops.size() > 2 && !CV(2, Ty::B32)) return false;
    return emit();
  }
  if (b == "match") {
    in.op = Op::Match;
    in.sub = md.has("all") ? 1 : 0;
    if (ops.empty()) return fail("match : opérandes manquants");
    if (ops[0].k == ROp::Dual) {
      ROp a = ops[0], c = ops[0];
      a.k = c.k = ROp::Name;
      c.name = ops[0].name2;
      if (!conv(a, Ty::B32, in.ops[0]) || !conv(c, Ty::Pred, in.ops[5])) return false;
      in.flags |= F_PRED_OUT;
    } else if (!conv(ops[0], Ty::B32, in.ops[0])) {
      return false;
    }
    in.nops = 1;
    if (!CV(1, in.t) || !CV(2, Ty::B32)) return false;
    return emit();
  }
  if (b == "redux") {
    in.op = Op::Redux;
    static const std::unordered_map<std::string, uint8_t> am = {
        {"add", AT_ADD}, {"min", AT_MIN}, {"max", AT_MAX}, {"and", AT_AND}, {"or", AT_OR}, {"xor", AT_XOR}};
    for (auto& m : md.m) {
      auto it = am.find(m);
      if (it != am.end()) in.sub = it->second;
    }
    if (!CVn(3, t)) return false;
    return emit();
  }
  if (b == "activemask") {
    in.op = Op::Activemask;
    if (!CV(0, Ty::B32)) return false;
    return emit();
  }
  if (b == "elect") {
    in.op = Op::Elect;
    if (ops.empty()) return fail("elect : opérandes manquants");
    if (ops[0].k == ROp::Dual) {
      ROp a = ops[0], c = ops[0];
      a.k = c.k = ROp::Name;
      c.name = ops[0].name2;
      if (!conv(a, Ty::B32, in.ops[0]) || !conv(c, Ty::Pred, in.ops[5])) return false;
      in.flags |= F_PRED_OUT;
    } else if (!conv(ops[0], Ty::B32, in.ops[0])) {
      return false;
    }
    in.nops = 1;
    if (!CV(1, Ty::B32)) return false;
    return emit();
  }
  if (b == "nanosleep") { in.op = Op::Nanosleep; return emit(); }
  if (b == "cp") {
    // cp.async.ca.shared.global [dst], [src], cp-size{, src-size}
    if (md.has("async") && !md.has("bulk")) {
      if (md.has("commit_group")) { in.op = Op::CpAsyncCommit; return emit(); }
      if (md.has("wait_group") || md.has("wait_all")) { in.op = Op::CpAsyncWait; return emit(); }
      if (md.has("mbarrier")) return unsupported();
      in.op = Op::CpAsync;
      for (size_t k = 0; k < ops.size() && k < 4; k++)
        if (!CV(k, Ty::U32)) return false;
      return emit();
    }
    return unsupported();
  }
  if (b == "ldmatrix") {
    // ldmatrix.sync.aligned.m8n8.x{1,2,4}{.trans}.shared.b16 d, [a]
    if (!md.has("m8n8") || !md.has("b16")) return unsupported();
    in.op = Op::Ldmatrix;
    in.sub = md.has("x4") ? 4 : md.has("x2") ? 2 : 1;
    if (md.has("trans")) in.flags |= F_LEFT;  // drapeau réutilisé : transposition
    in.space = StateSpace::Shared;
    if (!CVn(2, Ty::B32)) return false;
    return emit();
  }
  if (b == "mma") {
    // mma.sync.aligned.mMnNkK.row.col.dtype.atype.btype.ctype d, a, b, c
    in.op = Op::Mma;
    uint32_t m = 0, n = 0, k = 0;
    for (auto& x : md.m)
      if (x.size() > 3 && x[0] == 'm' && sscanf(x.c_str(), "m%un%uk%u", &m, &n, &k) == 3) break;
    if (!m || md.types.size() < 4 || !md.has("row") || !md.has("col")) return unsupported();
    in.target = (m << 16) | (n << 8) | k;
    in.t = md.types[0];
    in.t2 = md.types[1];
    in.t3 = md.types[2];
    in.t4 = md.types[3];
    if (md.has("satfinite")) in.flags |= F_SAT;
    if (!CVn(4, Ty::B32)) return false;
    return emit();
  }
  if (b == "stacksave" || b == "stackrestore" || b == "alloca") return unsupported();
  if (b == "tex" || b == "tld4" || b == "txq" || b == "suld" || b == "sust" || b == "suq" || b == "sured") {
    F->uses_texture = true;
    return unsupported();
  }
  // mma, wmma, ldmatrix, mbarrier, wgmma, tcgen05, ... : non supportés (erreur à l'exécution seulement)
  return unsupported();
}

// ---------------------------------------------------------------------------
// Édition de liens : résolution des symboles
// ---------------------------------------------------------------------------
bool Parser::resolve_operand(Operand& o, const Function& fn) {
  if (o.kind == OK::Sym) {
    Symbol& s = M.syms[o.sym];
    switch (s.kind) {
      case SymKind::GlobalVar:
      case SymKind::ConstVar:
        o.kind = OK::Imm;
        o.imm = (int64_t)(intptr_t)s.host + o.imm;
        return true;
      case SymKind::SharedVar:
        o.kind = OK::Imm;
        o.imm += s.offset + (s.entry_local ? (int64_t)((M.shared_region + 15) / 16 * 16) : 0);
        return true;
      case SymKind::ExternShared:
        o.kind = OK::DynShared;
        return true;
      case SymKind::LocalVar:
        o.kind = OK::LocalAddr;
        o.imm += s.offset;
        return true;
      case SymKind::KernelParam:
        o.kind = OK::KParamAddr;
        o.imm += s.offset;
        return true;
      case SymKind::FuncParam:
        o.kind = OK::FParamAddr;
        o.imm += s.offset;
        return true;
      case SymKind::Function:
        o.kind = OK::Func;
        o.reg = s.func;
        return true;
    }
  }
  if (o.kind == OK::Mem && o.sym) {
    Symbol& s = M.syms[o.sym - 1];
    o.sym = 0;
    switch (s.kind) {
      case SymKind::GlobalVar:
      case SymKind::ConstVar:
        o.mbase = MBase::Abs;
        o.imm += (int64_t)(intptr_t)s.host;
        return true;
      case SymKind::SharedVar:
        o.mbase = MBase::Abs;
        o.imm += s.offset + (s.entry_local ? (int64_t)((M.shared_region + 15) / 16 * 16) : 0);
        return true;
      case SymKind::ExternShared:
        o.mbase = MBase::DynShared;
        return true;
      case SymKind::LocalVar:
        o.mbase = MBase::Local;
        o.imm += s.offset;
        return true;
      case SymKind::KernelParam:
        o.mbase = MBase::KParam;
        o.imm += s.offset;
        return true;
      case SymKind::FuncParam:
        o.mbase = MBase::FParam;
        o.imm += s.offset;
        return true;
      case SymKind::Function:
        return fail("adresse mémoire sur une fonction");
    }
  }
  (void)fn;
  return true;
}

bool Parser::link(std::string*) {
  // Fonctions sans corps => natives
  for (auto& f : M.funcs) {
    if (!f->has_body) {
      f->native = native_lookup(f->name);
      if (f->native < 0) {
        f->native = -2;
        GE_DEBUG("ptx", "fonction externe non résolue « %s » (erreur si elle est appelée)", f->name.c_str());
      }
    }
  }
  for (auto& f : M.funcs) {
    for (auto& in : f->code)
      for (int k = 0; k < 6; k++)
        if (!resolve_operand(in.ops[k], *f)) return false;
    for (auto& o : f->vecpool)
      if (!resolve_operand(o, *f)) return false;
  }
  // Initialisations faisant référence à des symboles
  for (auto& fx : init_fixes) {
    uint64_t addr = 0;
    auto it = M.global_syms.find(fx.sym);
    if (it == M.global_syms.end()) {
      err_ = format("ligne %u : symbole inconnu « %s » dans une initialisation", fx.line, fx.sym.c_str());
      return false;
    }
    Symbol& s = M.syms[it->second];
    if (s.kind == SymKind::GlobalVar || s.kind == SymKind::ConstVar) addr = (uint64_t)(intptr_t)s.host;
    else if (s.kind == SymKind::Function) addr = (uint64_t)(intptr_t)M.funcs[s.func].get();
    else if (s.kind == SymKind::SharedVar) addr = s.offset;
    addr += (uint64_t)fx.add;
    memcpy(fx.dst, &addr, std::min<uint32_t>(fx.size, 8));
  }
  // Taille maximale des locaux de fonctions appelables
  uint32_t sum = 0;
  for (auto& f : M.funcs)
    if (!f->is_entry && f->has_body) sum += (f->local_size + 15) / 16 * 16;
  M.max_func_local = sum;
  // Noyaux
  uint32_t region = (M.shared_region + 15) / 16 * 16;
  for (auto& f : M.funcs) {
    if (!f->is_entry || !f->has_body) continue;
    auto k = std::make_unique<Kernel>();
    k->mod = &M;
    k->fn = f.get();
    KernelDesc& d = k->desc;
    d.name = f->name;
    for (auto& p : f->params) {
      ParamDesc pd;
      pd.name = p.name;
      pd.offset = p.offset;
      pd.size = p.size;
      pd.align = p.align;
      pd.is_pointer = p.is_ptr;
      pd.ptr_space = p.ptr_space;
      d.params.push_back(pd);
    }
    d.param_bytes = f->kparam_size;
    uint32_t st = f->entry_shared ? region + f->entry_shared : M.shared_region;
    d.static_shared_bytes = st;
    d.dynamic_shared_offset = (st + dyn_shared_align - 1) / dyn_shared_align * dyn_shared_align;
    d.local_bytes = f->local_size;
    d.num_regs = std::min<uint32_t>(std::max<uint32_t>(f->nregs, 8), 255);
    d.max_threads = f->reqntid[0] ? f->reqntid[0] * std::max(1u, f->reqntid[1]) * std::max(1u, f->reqntid[2])
                    : f->maxntid[0] ? f->maxntid[0] * std::max(1u, f->maxntid[1]) * std::max(1u, f->maxntid[2]) : 0;
    d.reqntid = Dim3{f->reqntid[0], f->reqntid[1], f->reqntid[2]};
    k->local_stack = (f->local_size + 15) / 16 * 16 + std::max<uint32_t>(M.max_func_local, 0) + 64;
    M.kernel_map[f->name] = k.get();
    M.kernels.push_back(std::move(k));
  }
  return true;
}

}  // namespace

std::shared_ptr<Module> parse_module(const std::string& text, std::string* err) {
  auto m = std::make_shared<Module>();
  Parser p(text, *m);
  if (!p.run(err)) return nullptr;
  return m;
}

}  // namespace gpuemu::ptx
