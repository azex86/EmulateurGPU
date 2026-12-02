// gpuemu — représentation interne (IR) du PTX décodé
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpuemu/engine.h"

namespace gpuemu::ptx {

// ---------------------------------------------------------------------------
// Types PTX
// ---------------------------------------------------------------------------
enum class Ty : uint8_t {
  None, B8, B16, B32, B64, B128, U8, U16, U32, U64, S8, S16, S32, S64,
  F16, F16X2, BF16, BF16X2, F32, F64, Pred, TF32,
};

inline int ty_bits(Ty t) {
  switch (t) {
    case Ty::B8: case Ty::U8: case Ty::S8: return 8;
    case Ty::B16: case Ty::U16: case Ty::S16: case Ty::F16: case Ty::BF16: return 16;
    case Ty::B32: case Ty::U32: case Ty::S32: case Ty::F32: case Ty::F16X2: case Ty::BF16X2: case Ty::TF32: return 32;
    case Ty::B64: case Ty::U64: case Ty::S64: case Ty::F64: return 64;
    case Ty::B128: return 128;
    case Ty::Pred: return 1;
    default: return 0;
  }
}
inline int ty_bytes(Ty t) { int b = ty_bits(t); return b <= 8 ? (b ? 1 : 0) : b / 8; }
inline bool ty_signed(Ty t) { return t == Ty::S8 || t == Ty::S16 || t == Ty::S32 || t == Ty::S64; }
inline bool ty_float(Ty t) {
  return t == Ty::F16 || t == Ty::F16X2 || t == Ty::BF16 || t == Ty::BF16X2 || t == Ty::F32 || t == Ty::F64 || t == Ty::TF32;
}
Ty parse_type(const std::string& s);  // ".f32" ou "f32" -> Ty (None si inconnu)
const char* type_name(Ty t);

// ---------------------------------------------------------------------------
// Opérations
// ---------------------------------------------------------------------------
enum class Op : uint8_t {
  Nop,
  Mov, Ld, St, Cvt, Cvta, CvtaTo, Isspacep, Prefetch,
  Add, Sub, Mul, Mad, Mul24, Mad24, Div, Rem, Abs, Neg, Min, Max, Fma, Sad,
  Popc, Clz, Bfind, Brev, Bfe, Bfi, Prmt, Shl, Shr, Shf, And, Or, Xor, Not, Cnot, Lop3,
  Setp, Set, Selp, Slct, Rcp, Sqrt, Rsqrt, Sin, Cos, Lg2, Ex2, Tanh, Copysign, Testp,
  Addc, Subc, Madc, Dp4a, Dp2a,
  Bra, Brx, Call, Ret, Exit, Trap, Brkpt,
  Bar, BarWarp, Membar, Atom, Red, Shfl, Vote, Match, Redux, Activemask, Elect,
  Nanosleep, CpAsync, CpAsyncCommit, CpAsyncWait, Alloca, StackSave, StackRestore,
  Ldmatrix, Mma,
  Unsupported,
};

// Modes d'arrondi
enum Rnd : uint8_t { RND_NONE, RN, RZ, RM, RP, RNI, RZI, RMI, RPI, RNA, RS };
// Opérateurs de comparaison (setp/set/slct)
enum Cmp : uint8_t {
  CMP_NONE, EQ, NE, LT, LE, GT, GE, LO, LS, HI, HS, EQU, NEU, LTU, LEU, GTU, GEU, NUM, NAN_,
};
enum BoolOp : uint8_t { BOP_NONE, BAND, BOR, BXOR };
enum MulMode : uint8_t { MUL_DEFAULT, MUL_LO, MUL_HI, MUL_WIDE };
enum AtomOp : uint8_t { AT_ADD, AT_INC, AT_DEC, AT_MIN, AT_MAX, AT_AND, AT_OR, AT_XOR, AT_EXCH, AT_CAS };
enum ShflMode : uint8_t { SH_UP, SH_DOWN, SH_BFLY, SH_IDX };
enum VoteMode : uint8_t { VO_ALL, VO_ANY, VO_UNI, VO_BALLOT };
enum BarMode : uint8_t { BAR_SYNC, BAR_ARRIVE, BAR_RED_POPC, BAR_RED_AND, BAR_RED_OR };
enum TestpMode : uint8_t { TP_FINITE, TP_INFINITE, TP_NUMBER, TP_NAN, TP_NORMAL, TP_SUBNORMAL };
enum PrmtMode : uint8_t { PRMT_DEFAULT, PRMT_F4E, PRMT_B4E, PRMT_RC8, PRMT_ECL, PRMT_ECR, PRMT_RC16 };

// Drapeaux d'instruction
enum : uint32_t {
  F_FTZ = 1u << 0,
  F_SAT = 1u << 1,
  F_APPROX = 1u << 2,
  F_CC_OUT = 1u << 3,   // .cc : écrit la retenue
  F_SHIFTAMT = 1u << 4, // bfind.shiftamt
  F_SYNC = 1u << 5,     // shfl.sync / vote.sync / ...
  F_LEFT = 1u << 6,     // shf.l
  F_CLAMP = 1u << 7,    // shf.clamp / shfl.clamp
  F_NAN = 1u << 8,      // min/max .NaN
  F_UNI = 1u << 9,
  F_VOLATILE = 1u << 10,
  F_ACQUIRE = 1u << 11,
  F_RELEASE = 1u << 12,
  F_RELU = 1u << 13,
  F_ABS = 1u << 14,
  F_TO = 1u << 15,      // cvta.to
  F_PRED_OUT = 1u << 16,// shfl avec prédicat de sortie
  F_WIDE_DP = 1u << 17,
  F_HI = 1u << 18,      // dp2a.hi
  F_NOCOUNT = 1u << 19, // bar sans compte explicite
  F_ALIGNED = 1u << 20,
};

// ---------------------------------------------------------------------------
// Opérandes
// ---------------------------------------------------------------------------
enum class OK : uint8_t {
  None,
  Reg,        // registre : reg = slot
  Imm,        // immédiat : imm = bits bruts
  ImmF64,     // littéral flottant décimal (double) à convertir selon le type
  SReg,       // registre spécial : reg = SRegId
  Mem,        // adresse mémoire : base selon mbase
  Vec,        // vecteur : reg = indice dans vecpool, count = taille
  Sym,        // symbole non résolu (avant édition de liens) : sym = id, imm = décalage
  Label,      // cible de branchement (pc)
  Func,       // fonction (index dans Module::funcs)
  Sink,       // « _ »
  // Formes résolues dynamiques
  KParamAddr, // adresse hôte du tampon de paramètres du noyau + imm
  FParamAddr, // adresse hôte de la zone .param de la trame (par lane) + imm
  LocalAddr,  // adresse fenêtre locale = base locale de la trame + imm
  DynShared,  // adresse fenêtre partagée de la mémoire dynamique + imm
};

enum class MBase : uint8_t { Abs, Reg, KParam, FParam, Local, DynShared };

enum SRegId : uint32_t {
  SR_TID_X, SR_TID_Y, SR_TID_Z, SR_NTID_X, SR_NTID_Y, SR_NTID_Z,
  SR_CTAID_X, SR_CTAID_Y, SR_CTAID_Z, SR_NCTAID_X, SR_NCTAID_Y, SR_NCTAID_Z,
  SR_LANEID, SR_WARPID, SR_NWARPID, SR_SMID, SR_NSMID, SR_GRIDID,
  SR_LANEMASK_EQ, SR_LANEMASK_LE, SR_LANEMASK_LT, SR_LANEMASK_GE, SR_LANEMASK_GT,
  SR_CLOCK, SR_CLOCK_HI, SR_CLOCK64, SR_GLOBALTIMER, SR_GLOBALTIMER_LO, SR_GLOBALTIMER_HI,
  SR_DYN_SMEM, SR_TOTAL_SMEM, SR_AGGR_SMEM, SR_ZERO, SR_ONE,
  SR_CLUSTER_CTAID_X, SR_CLUSTER_CTAID_Y, SR_CLUSTER_CTAID_Z,
  SR_NCLUSTERID_X, SR_NCLUSTERID_Y, SR_NCLUSTERID_Z,
};

struct Operand {
  OK kind = OK::None;
  MBase mbase = MBase::Abs;  // pour Mem
  uint8_t width = 64;        // largeur du registre (bits) pour les écritures
  bool neg = false;          // !%p
  uint32_t reg = 0;          // slot / id / indice
  uint32_t count = 0;        // taille de vecteur
  int64_t imm = 0;           // immédiat / décalage
  uint32_t sym = 0;          // symbole (avant résolution)
};

struct Instr {
  Op op = Op::Nop;
  Ty t = Ty::None;           // type principal (destination pour cvt)
  Ty t2 = Ty::None;          // type secondaire (source pour cvt, set, slct...)
  Ty t3 = Ty::None, t4 = Ty::None;  // mma : types de B et de C
  uint8_t rnd = RND_NONE;
  uint8_t cmp = CMP_NONE;
  uint8_t bop = BOP_NONE;
  uint8_t sub = 0;           // mode spécifique (MulMode, AtomOp, ShflMode, VoteMode, BarMode...)
  StateSpace space = StateSpace::Generic;
  uint8_t vec = 1;           // largeur vectorielle (1, 2, 4, 8)
  uint8_t nops = 0;
  bool guard_neg = false;
  int32_t guard = -1;        // slot du prédicat de garde (-1 = aucun)
  uint32_t flags = 0;
  uint32_t target = 0;       // pc de branchement / index de fonction
  Operand ops[6];
  uint32_t line = 0;         // ligne PTX (diagnostics)
  uint32_t src_line = 0;     // ligne du code source d'origine (directive .loc), 0 = inconnue
  uint32_t src_file = 0;     // indice de fichier .file
  // call : ops[0] = cible (Func ou Reg), args/rets dans vecpool
  uint32_t call_args = 0, call_nargs = 0, call_rets = 0, call_nrets = 0;
};

// ---------------------------------------------------------------------------
// Symboles, fonctions, module
// ---------------------------------------------------------------------------
enum class SymKind : uint8_t {
  GlobalVar, ConstVar, SharedVar, ExternShared, LocalVar, KernelParam, FuncParam, Function,
};

struct Symbol {
  std::string name;
  SymKind kind;
  uint32_t size = 0;
  uint32_t align = 1;
  uint8_t* host = nullptr;   // GlobalVar / ConstVar
  uint32_t offset = 0;       // SharedVar (fenêtre), LocalVar (trame), *Param (zone)
  int owner = -1;            // fonction propriétaire (-1 = module)
  bool entry_local = false;  // .shared déclaré dans le corps d'un .entry
  uint32_t func = 0;         // SymKind::Function
};

struct ParamDecl {
  std::string name;
  Ty ty = Ty::B8;
  uint32_t size = 0, align = 1, offset = 0;
  bool is_ptr = false;
  StateSpace ptr_space = StateSpace::Generic;
};

struct Function {
  std::string name;
  bool is_entry = false;
  bool has_body = false;
  int native = -1;            // indice de fonction native (builtins) si sans corps
  std::vector<Instr> code;
  std::vector<Operand> vecpool;
  uint32_t nregs = 0;
  std::vector<ParamDecl> params;   // paramètres d'entrée
  std::vector<ParamDecl> rets;     // valeurs de retour (.func)
  uint32_t pmem_size = 0;          // taille par lane de la zone .param de la trame (args + rets + sites d'appel)
  uint32_t kparam_size = 0;        // .entry : taille du tampon de paramètres du noyau
  uint32_t local_size = 0;         // mémoire locale de la trame
  uint32_t local_align = 8;
  uint32_t entry_shared = 0;       // .shared déclarés dans le corps (entrée)
  uint32_t maxntid[3] = {0, 0, 0};
  uint32_t reqntid[3] = {0, 0, 0};
  bool uses_texture = false;
  std::string unsupported;         // première instruction non supportée rencontrée
};

class Kernel {
 public:
  const Module* mod = nullptr;
  const Function* fn = nullptr;
  KernelDesc desc;
  uint32_t local_stack = 0;  // taille de pile locale par thread (entrée + appels)
};

class Module {
 public:
  ~Module();
  std::vector<std::unique_ptr<Function>> funcs;
  std::unordered_map<std::string, uint32_t> func_index;
  std::vector<Symbol> syms;
  std::unordered_map<std::string, uint32_t> global_syms;  // portée module
  std::vector<std::unique_ptr<Kernel>> kernels;
  std::unordered_map<std::string, Kernel*> kernel_map;
  std::vector<void*> allocations;
  std::vector<std::string> strings;  // noms d'instructions non supportées (diagnostics)
  std::unordered_map<uint32_t, std::string> files;  // directives .file (indice -> chemin)
  uint32_t shared_region = 0;  // .shared de portée module + .func (offsets fixes)
  uint32_t max_func_local = 0;
  int version_major = 0, version_minor = 0;
  std::string target;
};

// Position d'une instruction pour les diagnostics : « fichier.cu:42 » (vide si inconnue)
std::string source_location(const Module& m, const Instr& in);
// « à fichier.cu:42 (ligne PTX 123) » ou « ligne PTX 123 »
std::string instr_where(const Module& m, const Instr& in);

// Analyse + édition de liens (implémentés dans parser.cpp)
std::shared_ptr<Module> parse_module(const std::string& text, std::string* err);

// Fonctions natives (builtins.cpp)
struct NativeCtx {
  uint32_t tid[3], ctaid[3], ntid[3], nctaid[3];
  int lane;
  std::string* trap_msg;  // si non nul après l'appel : trap
  bool assert_failed = false;
};
using NativeFn = void (*)(uint8_t* const* args, uint8_t* ret, NativeCtx& ctx);
int native_lookup(const std::string& name);  // -1 si inconnue
NativeFn native_fn(int id);

}  // namespace gpuemu::ptx
