// gpuemu — exécuteur SIMT du PTX sur CPU
//
// Principe :
//  * un bloc (CTA) est exécuté par un thread CPU ; ses threads sont groupés en
//    warps de 32 lanes. Les registres sont stockés en « structure de tableaux »
//    (R[slot*32 + lane]) et chaque instruction est appliquée à toutes les lanes
//    actives d'un coup (vraie exécution SIMT, y compris pour le code
//    « warp-synchrone » historique).
//  * divergence : chaque lane a son propre pc ; à chaque pas on exécute le groupe
//    de lanes de pc minimal (heuristique « min-PC », qui reconverge
//    naturellement sur le code structuré produit par les compilateurs).
//  * barrières de bloc (bar.sync/arrive/red), opérations de warp (shfl, vote,
//    match, redux, bar.warp.sync) avec attente des lanes du membermask.
//  * appels de fonctions avec pile de trames ; fonctions natives (maths, printf).
//  * les blocs sont répartis sur un pool de threads CPU.
#include <fenv.h>
#include <setjmp.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>
#include <cxxabi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>

#include "gpuemu/common.h"
#include "gpuemu/engine.h"
#include "half.h"
#include "ir.h"

namespace gpuemu::ptx {

namespace {

// ===========================================================================
// Utilitaires
// ===========================================================================
template <class T> inline T as(uint64_t v) { T x; memcpy(&x, &v, sizeof(T)); return x; }
template <class T> inline uint64_t bits(T x) { uint64_t v = 0; memcpy(&v, &x, sizeof(T)); return v; }
inline uint64_t wmask(int w) { return w >= 64 ? ~0ull : ((1ull << w) - 1); }

#define FOR_LANES(mask, l) for (uint32_t _m = (mask), l = 0; _m && ((l = (uint32_t)__builtin_ctz(_m)), true); _m &= _m - 1)

inline float ftz32(float x) { return std::fpclassify(x) == FP_SUBNORMAL ? std::copysign(0.0f, x) : x; }
inline double sat01(double x) { return std::isnan(x) ? 0.0 : std::min(std::max(x, 0.0), 1.0); }

struct RndScope {
  int old = -1;
  explicit RndScope(uint8_t r) {
    int m;
    switch (r) {
      case RZ: case RZI: m = FE_TOWARDZERO; break;
      case RM: case RMI: m = FE_DOWNWARD; break;
      case RP: case RPI: m = FE_UPWARD; break;
      default: return;
    }
    old = fegetround();
    fesetround(m);
  }
  ~RndScope() { if (old >= 0) fesetround(old); }
};

inline bool is_half(Ty t) { return t == Ty::F16 || t == Ty::BF16 || t == Ty::F16X2 || t == Ty::BF16X2; }
inline bool is_bf(Ty t) { return t == Ty::BF16 || t == Ty::BF16X2; }
inline bool is_x2(Ty t) { return t == Ty::F16X2 || t == Ty::BF16X2; }
inline float h2f(uint16_t h, bool bf) { return bf ? bf16_to_float(h) : half_to_float(h); }
inline uint16_t f2h(float f, bool bf, int mode = 0) { return bf ? float_to_bf16(f, mode) : float_to_half(f, mode); }

inline int rnd_mode(uint8_t r) {
  switch (r) { case RZ: return 1; case RM: return 2; case RP: return 3; default: return 0; }
}

uint64_t now_ns_real() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

// ===========================================================================
// Structures d'exécution
// ===========================================================================
struct Frame {
  const Function* fn = nullptr;
  uint32_t lanes = 0;
  uint32_t pc[32];
  uint64_t* R = nullptr;
  uint8_t* P = nullptr;
  uint32_t local_base = 0;
  const Instr* call_in = nullptr;   // instruction d'appel dans la trame appelante
  bool uniform = true;
  uint32_t upc = 0;
  std::vector<uint64_t> regs_store;
  std::vector<uint8_t> pmem_store;
};

struct Warp {
  uint32_t id = 0;
  uint32_t exist = 0;
  uint32_t exit_m = 0, bar_m = 0, ww_m = 0, ret_m = 0;
  uint32_t carry = 0;
  bool finished = false;
  uint32_t tid[3][32];
  uint8_t* lmem[32];
  uint8_t bar_id[32];
  uint8_t bar_pred[32];
  int32_t bar_dst[32];
  uint32_t bar_cnt[32];
  std::vector<Frame> frames;
  std::vector<uint64_t> entry_regs;
  std::vector<uint8_t> entry_pmem;
};

struct LaunchState {
  const Kernel* k = nullptr;
  const LaunchConfig* cfg = nullptr;
  uint64_t nblocks = 0;
  std::atomic<uint64_t> next{0};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  LaunchStatus status = LaunchStatus::Ok;
  std::string msg;
  std::atomic<uint64_t> winstr{0}, tinstr{0};
  uint32_t shared_total = 0;
  uint32_t dyn_off = 0;
  uint32_t local_stack = 0;
  uint64_t t0_clock = 0;
  std::atomic<int> mc_reports{0};
  std::atomic<int> race_hazards{0};
  std::mutex race_mu;
  std::vector<std::pair<const Instr*, const Instr*>> race_seen;  // paires déjà signalées
  const Instr* mc_last = nullptr;  // dernière instruction ayant fait l'objet d'un rapport détaillé

  void fail(LaunchStatus s, const std::string& m) {
    std::lock_guard<std::mutex> lk(err_mu);
    if (!failed.load()) {
      status = s;
      msg = m;
      failed.store(true);
    }
  }
};

// Ombre d'un octet de mémoire partagée (GPUEMU_RACECHECK)
struct RaceCell {
  uint32_t wep = 0, rep = 0;  // époque (intervalle entre barrières) de la dernière écriture / lecture
  uint16_t wtid = 0, rtid = 0;  // thread (indice linéaire dans le bloc)
  bool rmulti = false;          // lu par plusieurs warps pendant l'époque
  const Instr* win = nullptr;
  const Instr* rin = nullptr;
};

struct WorkerCtx {
  std::vector<Warp> warps;
  std::vector<uint8_t> smem;
  std::vector<uint8_t> lmem;
  std::vector<RaceCell> race;
  uint32_t race_ep = 0;
};

// Nom de noyau lisible (_Z... -> nom C++)
std::string demangle(const std::string& n) {
  if (n.size() < 2 || n[0] != '_' || n[1] != 'Z') return n;
  int st = 0;
  char* d = abi::__cxa_demangle(n.c_str(), nullptr, nullptr, &st);
  std::string r = (st == 0 && d) ? d : n;
  free(d);
  return r;
}

thread_local sigjmp_buf* t_jmp = nullptr;
thread_local volatile int t_in_kernel = 0;

// ===========================================================================
// Exécution d'un bloc
// ===========================================================================
enum WarpResult { W_DONE, W_BLOCKED, W_YIELD, W_ERROR };

class BlockExec {
 public:
  LaunchState& LSt;
  const Kernel& K;
  const Module& M;
  const LaunchConfig& C;
  WorkerCtx& WC;
  int worker;
  uint32_t ctaid[3];
  uint8_t* smem = nullptr;
  uint32_t smem_size = 0;
  uint32_t nthreads = 0, nwarps = 0;
  uint32_t live = 0;
  uint32_t bar_arrive[16] = {};
  bool err = false;
  const Instr* cur = nullptr;  // instruction en cours (diagnostics)
  uint32_t cur_lane = 0;       // lane du dernier accès mémoire (diagnostics)
  const bool mc = memcheck_enabled();
  const bool rc = racecheck_enabled();
  uint32_t ep = 0;  // époque courante (racecheck)
  uint64_t icount = 0, tcount = 0;
  const uint8_t* params;

  // contexte de l'instruction courante
  Warp* W = nullptr;
  Frame* F = nullptr;
  uint64_t* R = nullptr;

  BlockExec(LaunchState& ls, WorkerCtx& wc, int w)
      : LSt(ls), K(*ls.k), M(*ls.k->mod), C(*ls.cfg), WC(wc), worker(w), params((const uint8_t*)ls.cfg->params) {}

  void fail(LaunchStatus s, const std::string& m) {
    err = true;
    std::string where = cur ? ", " + instr_where(M, *cur) : "";
    LSt.fail(s, m + format(" (noyau %s, bloc [%u,%u,%u]%s)", demangle(K.fn->name).c_str(), ctaid[0], ctaid[1], ctaid[2], where.c_str()));
  }
  std::string thread_str(uint32_t l) const { return format("thread [%u,%u,%u]", W->tid[0][l], W->tid[1][l], W->tid[2][l]); }

  // Accès invalide détecté : rapport détaillé sur stderr (GPUEMU_MEMCHECK) puis échec du lancement
  uint8_t* bad_access(LaunchStatus st, const std::string& what, const std::string& why, uint32_t l) {
    static uint8_t dummy[64];
    static const int max_reports = (int)env_long("GPUEMU_MEMCHECK_MAX", 10);
    int n = LSt.mc_reports.fetch_add(1);
    if (mc && n < max_reports) {
      static std::mutex mu;
      std::lock_guard<std::mutex> lk(mu);
      // Un seul rapport détaillé par instruction fautive (les autres threads sont comptés)
      if (LSt.mc_last == cur) return dummy;
      LSt.mc_last = cur;
      std::string loc = cur ? instr_where(M, *cur) : "";
      fprintf(stderr,
              "========= gpuemu memcheck : %s\n"
              "=========     noyau %s, %s\n"
              "=========     %s du bloc [%u,%u,%u]\n"
              "=========     %s\n",
              what.c_str(), demangle(K.fn->name).c_str(), loc.c_str(), thread_str(l).c_str(), ctaid[0], ctaid[1], ctaid[2], why.c_str());
    }
    if (!err) fail(st, what + " par le " + thread_str(l) + " : " + why);
    return dummy;
  }

  // ---------------------------------------------------------------------
  // Racecheck : accès à la mémoire partagée par des warps différents dans la même époque
  // (aucune barrière entre les deux), dont au moins une écriture. Les accès d'un même warp
  // ne sont pas signalés (programmation « warp-synchrone »).
  // ---------------------------------------------------------------------
  uint32_t linear_tid(uint32_t l) const { return W->tid[0][l] + C.block.x * (W->tid[1][l] + C.block.y * W->tid[2][l]); }

  void race(uint32_t off, uint32_t size, bool write, uint32_t l) {
    if (off + size > WC.race.size()) return;
    uint32_t me = linear_tid(l), wid = me / 32;
    for (uint32_t b = off; b < off + size; b++) {
      RaceCell& c = WC.race[b];
      const char* kind = nullptr;
      const Instr* other = nullptr;
      uint32_t otid = 0;
      bool owrite = true;
      if (write) {
        if (c.wep == ep && c.wtid / 32 != wid) { kind = "écriture après écriture (WAW)"; other = c.win; otid = c.wtid; }
        else if (c.rep == ep && (c.rtid / 32 != wid || c.rmulti)) {
          kind = "écriture après lecture (WAR)"; other = c.rin; otid = c.rtid; owrite = false;
        }
        c.wep = ep; c.wtid = (uint16_t)me; c.win = cur;
      } else {
        if (c.wep == ep && c.wtid / 32 != wid) { kind = "lecture après écriture (RAW)"; other = c.win; otid = c.wtid; }
        if (c.rep != ep) { c.rep = ep; c.rtid = (uint16_t)me; c.rin = cur; c.rmulti = false; }
        else if (c.rtid / 32 != wid) c.rmulti = true;
      }
      if (kind) {
        race_report(kind, b, write, me, other, otid, owrite);
        return;  // un seul rapport par accès
      }
    }
  }

  void race_report(const char* kind, uint32_t off, bool write, uint32_t me, const Instr* other, uint32_t otid, bool owrite) {
    LSt.race_hazards++;
    {
      std::lock_guard<std::mutex> lk(LSt.race_mu);
      for (auto& pr : LSt.race_seen)
        if (pr.first == cur && pr.second == other) return;
      LSt.race_seen.push_back({cur, other});
    }
    auto tstr = [&](uint32_t t) {
      uint32_t bx = C.block.x, by = C.block.y;
      return format("thread [%u,%u,%u] (warp %u)", t % bx, (t / bx) % by, t / (bx * by), t / 32);
    };
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    fprintf(stderr,
            "========= gpuemu racecheck : conflit %s en mémoire partagée, offset %u\n"
            "=========     %s par le %s %s\n"
            "=========     accès précédent (%s) par le %s %s\n"
            "=========     sans barrière (__syncthreads) entre les deux ; noyau %s, bloc [%u,%u,%u]\n",
            kind, off, write ? "écriture" : "lecture", tstr(me).c_str(), cur ? instr_where(M, *cur).c_str() : "?",
            owrite ? "écriture" : "lecture",
            tstr(otid).c_str(), other ? instr_where(M, *other).c_str() : "?", demangle(K.fn->name).c_str(), ctaid[0], ctaid[1], ctaid[2]);
  }

  // Validation d'un accès global/générique (mode GPUEMU_MEMCHECK)
  uint8_t* check_access(uint64_t a, uint32_t l, StateSpace sp, uint32_t size, int acc) {
    static const char* acc_name[] = {"lecture", "écriture", "opération atomique"};
    const char* sp_name = sp == StateSpace::Global ? "globale" : sp == StateSpace::Const ? "constante" : "générique";
    auto what = [&](const char* extra) {
      return format("%s %s invalide de %u octet(s)%s", acc_name[acc], sp_name, size, extra);
    };
    if (size == 0) return (uint8_t*)(uintptr_t)a;
    uint32_t al = (size & (size - 1)) ? 1 : std::min<uint32_t>(size, 16);
    if (a & (al - 1))
      return bad_access(LaunchStatus::MisalignedAddress, what(" (mal aligné)"),
                        format("adresse 0x%llx non multiple de %u", (unsigned long long)a, al), l);
    if (sp == StateSpace::Generic) {
      uint64_t sb = (uint64_t)(uintptr_t)smem, lb = (uint64_t)(uintptr_t)W->lmem[l];
      if (a >= sb && a < sb + smem_size) {
        if (a + size <= sb + smem_size) return (uint8_t*)(uintptr_t)a;
        return bad_access(LaunchStatus::IllegalAddress, what(""),
                          format("débordement de la mémoire partagée (offset %llu, %u octets alloués au bloc)", (unsigned long long)(a - sb),
                                 smem_size), l);
      }
      if (a >= lb && a + size <= lb + LSt.local_stack) return (uint8_t*)(uintptr_t)a;
      // tampons de paramètres (adressage générique de .param)
      uint64_t pb = (uint64_t)(uintptr_t)params;
      if (a >= pb && a + size <= pb + K.desc.param_bytes) return (uint8_t*)(uintptr_t)a;
      uint64_t fb = (uint64_t)(uintptr_t)F->P;
      if (F->P && a >= fb && a + size <= fb + 32ull * F->fn->pmem_size) return (uint8_t*)(uintptr_t)a;
    }
    if (mem_check((uintptr_t)a, size)) return (uint8_t*)(uintptr_t)a;
    return bad_access(LaunchStatus::IllegalAddress, what(""),
                      format("adresse 0x%llx : %s", (unsigned long long)a, mem_describe((uintptr_t)a, size).c_str()), l);
  }

  // ---------------------------------------------------------------------
  // Registres spéciaux et opérandes
  // ---------------------------------------------------------------------
  uint64_t sreg(uint32_t id, uint32_t l) {
    switch (id) {
      case SR_TID_X: return W->tid[0][l];
      case SR_TID_Y: return W->tid[1][l];
      case SR_TID_Z: return W->tid[2][l];
      case SR_NTID_X: return C.block.x;
      case SR_NTID_Y: return C.block.y;
      case SR_NTID_Z: return C.block.z;
      case SR_CTAID_X: return ctaid[0];
      case SR_CTAID_Y: return ctaid[1];
      case SR_CTAID_Z: return ctaid[2];
      case SR_NCTAID_X: return C.grid.x;
      case SR_NCTAID_Y: return C.grid.y;
      case SR_NCTAID_Z: return C.grid.z;
      case SR_LANEID: return l;
      case SR_WARPID: return W->id;
      case SR_NWARPID: return 64;
      case SR_SMID: return C.sm_count > 0 ? (uint32_t)worker % (uint32_t)C.sm_count : 0;
      case SR_NSMID: return (uint64_t)std::max(1, C.sm_count);
      case SR_GRIDID: return C.gridid;
      case SR_LANEMASK_EQ: return 1u << l;
      case SR_LANEMASK_LE: return (uint32_t)((2ull << l) - 1);
      case SR_LANEMASK_LT: return (1u << l) - 1;
      case SR_LANEMASK_GE: return ~((1u << l) - 1);
      case SR_LANEMASK_GT: return (uint32_t)~((2ull << l) - 1);
      case SR_CLOCK: return (uint32_t)(__rdtsc() - LSt.t0_clock);
      case SR_CLOCK_HI: return (uint32_t)((__rdtsc() - LSt.t0_clock) >> 32);
      case SR_CLOCK64: return __rdtsc() - LSt.t0_clock;
      case SR_GLOBALTIMER: return now_ns_real();
      case SR_GLOBALTIMER_LO: return (uint32_t)now_ns_real();
      case SR_GLOBALTIMER_HI: return (uint32_t)(now_ns_real() >> 32);
      case SR_DYN_SMEM: return C.dynamic_shared_bytes;
      case SR_TOTAL_SMEM: case SR_AGGR_SMEM: return smem_size;
      case SR_ONE: return 1;
      default: return 0;
    }
  }

  inline uint64_t val(const Operand& o, uint32_t l) {
    switch (o.kind) {
      case OK::Reg: return R[o.reg * 32 + l];
      case OK::Imm: return (uint64_t)o.imm;
      case OK::SReg: return sreg(o.reg, l);
      case OK::KParamAddr: return (uint64_t)(uintptr_t)(params + o.imm);
      case OK::FParamAddr: return (uint64_t)(uintptr_t)(F->P + (size_t)l * F->fn->pmem_size + o.imm);
      case OK::LocalAddr: return F->local_base + (uint64_t)o.imm;
      case OK::DynShared: return LSt.dyn_off + (uint64_t)o.imm;
      case OK::Func: return (uint64_t)(uintptr_t)M.funcs[o.reg].get();
      default: return 0;
    }
  }
  inline bool pval(const Operand& o, uint32_t l) {
    bool v = val(o, l) != 0;
    return o.neg ? !v : v;
  }
  inline void setr(const Operand& o, uint32_t l, uint64_t v) {
    if (o.kind == OK::Reg) R[o.reg * 32 + l] = v & wmask(o.width);
  }

  // acc : 0 lecture, 1 écriture, 2 atomique
  uint8_t* addr(const Operand& o, uint32_t l, StateSpace sp, uint32_t size, int acc = 0) {
    cur_lane = l;
    uint64_t a;
    switch (o.mbase) {
      case MBase::Abs: a = (uint64_t)o.imm; break;
      case MBase::Reg: a = R[o.reg * 32 + l] + (uint64_t)o.imm; break;
      case MBase::KParam: return (uint8_t*)params + o.imm;
      case MBase::FParam: return F->P + (size_t)l * F->fn->pmem_size + o.imm;
      case MBase::Local: a = F->local_base + (uint64_t)o.imm; break;
      case MBase::DynShared: a = LSt.dyn_off + (uint64_t)o.imm; break;
      default: a = 0;
    }
    if (sp == StateSpace::Shared) {
      if (a + size > smem_size)
        return bad_access(LaunchStatus::IllegalAddress, format("accès invalide de %u octet(s) en mémoire partagée", size),
                          format("offset %llu hors de la mémoire partagée du bloc (%u octets)", (unsigned long long)a, smem_size), l);
      if (mc && (a & ((size & (size - 1)) ? 0 : std::min<uint32_t>(size, 16) - 1)))
        return bad_access(LaunchStatus::MisalignedAddress, format("accès mal aligné de %u octet(s) en mémoire partagée", size),
                          format("offset %llu", (unsigned long long)a), l);
      if (rc && acc != 2) [[unlikely]] race((uint32_t)a, size, acc == 1, l);
      return smem + a;
    }
    if (sp == StateSpace::Local) {
      if (a + size > LSt.local_stack)
        return bad_access(LaunchStatus::IllegalAddress, format("accès invalide de %u octet(s) en mémoire locale", size),
                          format("offset %llu hors de la pile locale (%u octets)", (unsigned long long)a, LSt.local_stack), l);
      return W->lmem[l] + a;
    }
    if (rc && acc != 2 && sp == StateSpace::Generic) [[unlikely]] {
      uint64_t sb = (uint64_t)(uintptr_t)smem;
      if (a >= sb && a + size <= sb + smem_size) race((uint32_t)(a - sb), size, acc == 1, l);
    }
    if (mc) [[unlikely]] return check_access(a, l, sp, size, acc);
    return (uint8_t*)(uintptr_t)a;
  }

  // Valeur chargée depuis la mémoire, étendue selon le type
  static uint64_t load_ext(const uint8_t* p, Ty t) {
    switch (ty_bytes(t)) {
      case 1: { uint8_t v; memcpy(&v, p, 1); return ty_signed(t) ? (uint64_t)(int64_t)(int8_t)v : v; }
      case 2: { uint16_t v; memcpy(&v, p, 2); return ty_signed(t) ? (uint64_t)(int64_t)(int16_t)v : v; }
      case 4: { uint32_t v; memcpy(&v, p, 4); return ty_signed(t) ? (uint64_t)(int64_t)(int32_t)v : v; }
      default: { uint64_t v; memcpy(&v, p, 8); return v; }
    }
  }

  void unif_off(Frame& f, uint32_t run) {
    if (!f.uniform) return;
    FOR_LANES(run, l) f.pc[l] = f.upc;
    f.uniform = false;
  }

  // ---------------------------------------------------------------------
  // Instructions arithmétiques génériques
  // ---------------------------------------------------------------------
  template <class Fn>
  void by_int(Ty t, Fn&& fn) {
    switch (t) {
      case Ty::B8: case Ty::U8: fn((uint8_t)0); break;
      case Ty::S8: fn((int8_t)0); break;
      case Ty::B16: case Ty::U16: fn((uint16_t)0); break;
      case Ty::S16: fn((int16_t)0); break;
      case Ty::B32: case Ty::U32: case Ty::Pred: fn((uint32_t)0); break;
      case Ty::S32: fn((int32_t)0); break;
      case Ty::B64: case Ty::U64: fn((uint64_t)0); break;
      case Ty::S64: fn((int64_t)0); break;
      default: fn((uint32_t)0); break;
    }
  }

  // op flottante binaire f32/f64 avec ftz/sat/arrondi
  template <class Fn>
  void fbin(const Instr& in, uint32_t m, Fn&& f) {
    const Operand &d = in.ops[0], &a = in.ops[1], &b = in.ops[2];
    RndScope rs(in.rnd);
    if (in.t == Ty::F64) {
      FOR_LANES(m, l) {
        double r = f(as<double>(val(a, l)), as<double>(val(b, l)));
        if (in.flags & F_SAT) r = sat01(r);
        setr(d, l, bits(r));
      }
    } else {
      bool fz = in.flags & F_FTZ;
      FOR_LANES(m, l) {
        float x = as<float>(val(a, l)), y = as<float>(val(b, l));
        if (fz) { x = ftz32(x); y = ftz32(y); }
        float r = f(x, y);
        if (fz) r = ftz32(r);
        if (in.flags & F_SAT) r = (float)sat01(r);
        setr(d, l, bits(r));
      }
    }
  }

  template <class Fn>
  void fun(const Instr& in, uint32_t m, Fn&& f) {
    const Operand &d = in.ops[0], &a = in.ops[1];
    RndScope rs(in.rnd);
    if (in.t == Ty::F64) {
      FOR_LANES(m, l) setr(d, l, bits((double)f(as<double>(val(a, l)))));
    } else if (is_half(in.t)) {
      bool bf = is_bf(in.t);
      FOR_LANES(m, l) {
        uint64_t v = val(a, l);
        uint64_t r = f2h((float)f((double)h2f((uint16_t)v, bf)), bf);
        if (is_x2(in.t)) r |= (uint64_t)f2h((float)f((double)h2f((uint16_t)(v >> 16), bf)), bf) << 16;
        setr(d, l, r);
      }
    } else {
      bool fz = in.flags & F_FTZ;
      FOR_LANES(m, l) {
        float x = as<float>(val(a, l));
        if (fz) x = ftz32(x);
        float r = (float)f((double)x);
        if (fz) r = ftz32(r);
        if (in.flags & F_SAT) r = (float)sat01(r);
        setr(d, l, bits(r));
      }
    }
  }

  // op demi-précision (f16, bf16, f16x2, bf16x2) : n opérandes sources
  template <class Fn>
  void hop(const Instr& in, uint32_t m, int nsrc, Fn&& f) {
    bool bf = is_bf(in.t), x2 = is_x2(in.t);
    int mode = rnd_mode(in.rnd);
    FOR_LANES(m, l) {
      uint64_t s[3] = {0, 0, 0};
      for (int k = 0; k < nsrc; k++) s[k] = val(in.ops[1 + k], l);
      uint64_t r = 0;
      for (int h = 0; h < (x2 ? 2 : 1); h++) {
        float x[3];
        for (int k = 0; k < nsrc; k++) x[k] = h2f((uint16_t)(s[k] >> (16 * h)), bf);
        float y = f(x[0], x[1], x[2]);
        if (in.flags & F_SAT) y = (float)sat01(y);
        if ((in.flags & F_RELU) && !(y >= 0.0f)) y = std::isnan(y) ? y : 0.0f;
        r |= (uint64_t)f2h(y, bf, mode) << (16 * h);
      }
      setr(in.ops[0], l, r);
    }
  }

  // ---------------------------------------------------------------------
  // Comparaisons
  // ---------------------------------------------------------------------
  template <class T>
  static bool cmp_i(uint8_t c, T a, T b) {
    switch (c) {
      case EQ: return a == b;
      case NE: return a != b;
      case LT: case LO: return a < b;
      case LE: case LS: return a <= b;
      case GT: case HI: return a > b;
      case GE: case HS: return a >= b;
      default: return false;
    }
  }
  static bool cmp_f(uint8_t c, double a, double b) {
    bool un = std::isnan(a) || std::isnan(b);
    switch (c) {
      case EQ: return !un && a == b;
      case NE: return !un && a != b;
      case LT: return !un && a < b;
      case LE: return !un && a <= b;
      case GT: return !un && a > b;
      case GE: return !un && a >= b;
      case EQU: return un || a == b;
      case NEU: return un || a != b;
      case LTU: return un || a < b;
      case LEU: return un || a <= b;
      case GTU: return un || a > b;
      case GEU: return un || a >= b;
      case NUM: return !un;
      case NAN_: return un;
      default: return false;
    }
  }
  bool compare(const Instr& in, Ty t, uint64_t a, uint64_t b, int half = 0) {
    switch (t) {
      case Ty::F32: {
        float x = as<float>(a), y = as<float>(b);
        if (in.flags & F_FTZ) { x = ftz32(x); y = ftz32(y); }
        return cmp_f(in.cmp, x, y);
      }
      case Ty::F64: return cmp_f(in.cmp, as<double>(a), as<double>(b));
      case Ty::F16: case Ty::BF16: case Ty::F16X2: case Ty::BF16X2: {
        bool bf = is_bf(t);
        return cmp_f(in.cmp, h2f((uint16_t)(a >> (16 * half)), bf), h2f((uint16_t)(b >> (16 * half)), bf));
      }
      default: {
        bool r = false;
        by_int(t, [&](auto z) {
          using T = decltype(z);
          r = cmp_i<T>(in.cmp, as<T>(a), as<T>(b));
        });
        return r;
      }
    }
  }
  static bool combine(uint8_t bop, bool r, bool c) {
    switch (bop) {
      case BAND: return r && c;
      case BOR: return r || c;
      case BXOR: return r != c;
      default: return r;
    }
  }

  // ---------------------------------------------------------------------
  // Conversion (cvt)
  // ---------------------------------------------------------------------
  static double round_int(double x, uint8_t r) {
    switch (r) {
      case RZI: case RZ: return std::trunc(x);
      case RMI: case RM: return std::floor(x);
      case RPI: case RP: return std::ceil(x);
      default: return std::nearbyint(x);
    }
  }

  uint64_t cvt_one(const Instr& in, uint64_t raw) {
    Ty dt = in.t, st = in.t2;
    bool fz = in.flags & F_FTZ;
    if (ty_float(st)) {
      double x;
      switch (st) {
        case Ty::F16: x = half_to_float((uint16_t)raw); break;
        case Ty::BF16: x = bf16_to_float((uint16_t)raw); break;
        case Ty::F32: case Ty::TF32: { float f = as<float>(raw); if (fz) f = ftz32(f); x = f; break; }
        default: x = as<double>(raw);
      }
      if (ty_float(dt)) {
        bool irnd = in.rnd == RNI || in.rnd == RZI || in.rnd == RMI || in.rnd == RPI;
        if (irnd) x = round_int(x, in.rnd);
        if (in.flags & F_SAT) x = sat01(x);
        if ((in.flags & F_RELU) && x < 0) x = 0;
        switch (dt) {
          case Ty::F16: return float_to_half((float)x, rnd_mode(in.rnd));
          case Ty::BF16: return float_to_bf16((float)x, rnd_mode(in.rnd));
          case Ty::TF32: return float_to_tf32((float)x);
          case Ty::F32: {
            float f;
            if (st == Ty::F64 && !irnd) {
              RndScope rs(in.rnd);
              f = (float)x;
            } else {
              f = (float)x;
            }
            if (fz) f = ftz32(f);
            return bits(f);
          }
          default: return bits(x);
        }
      }
      // flottant -> entier : arrondi puis saturation, NaN -> 0
      if (std::isnan(x)) return 0;
      x = round_int(x, in.rnd == RND_NONE ? RZI : in.rnd);
      uint64_t r = 0;
      by_int(dt, [&](auto z) {
        using T = decltype(z);
        double lo = (double)std::numeric_limits<T>::min(), hi = (double)std::numeric_limits<T>::max();
        T v;
        if (x <= lo) v = std::numeric_limits<T>::min();
        else if (x >= hi) v = std::numeric_limits<T>::max();
        else v = (T)x;
        r = std::is_signed_v<T> ? (uint64_t)(int64_t)v : (uint64_t)v;
      });
      return r;
    }
    // source entière
    int64_t sv = 0;
    uint64_t uv = 0;
    bool ssigned = ty_signed(st);
    by_int(st, [&](auto z) {
      using T = decltype(z);
      T v = as<T>(raw);
      sv = (int64_t)v;
      uv = (uint64_t)v;
    });
    if (ty_float(dt)) {
      RndScope rs(in.rnd);
      double x;
      if (ssigned) x = (double)sv;
      else x = (double)uv;
      switch (dt) {
        case Ty::F16: return float_to_half(ssigned ? (float)sv : (float)uv, rnd_mode(in.rnd));
        case Ty::BF16: return float_to_bf16(ssigned ? (float)sv : (float)uv, rnd_mode(in.rnd));
        case Ty::F32: { float f = ssigned ? (float)sv : (float)uv; return bits(f); }
        default: return bits(x);
      }
    }
    uint64_t r = 0;
    by_int(dt, [&](auto z) {
      using T = decltype(z);
      T v;
      if (in.flags & F_SAT) {
        if (ssigned) {
          int64_t lo = (int64_t)std::numeric_limits<T>::min();
          uint64_t hi = (uint64_t)std::numeric_limits<T>::max();
          if (sv < lo) v = std::numeric_limits<T>::min();
          else if (sv > 0 && (uint64_t)sv > hi) v = std::numeric_limits<T>::max();
          else v = (T)sv;
        } else {
          uint64_t hi = (uint64_t)std::numeric_limits<T>::max();
          v = uv > hi ? std::numeric_limits<T>::max() : (T)uv;
        }
      } else {
        v = (T)(ssigned ? (uint64_t)sv : uv);
      }
      r = std::is_signed_v<T> ? (uint64_t)(int64_t)v : (uint64_t)v;
    });
    return r;
  }

  // ---------------------------------------------------------------------
  // Atomiques
  // ---------------------------------------------------------------------
  template <class T, class Fn>
  static T cas_loop(T* p, Fn&& f) {
    T old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (true) {
      T nv = f(old);
      if (__atomic_compare_exchange_n(p, &old, nv, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) return old;
    }
  }

  uint64_t atom_one(const Instr& in, uint8_t* p, uint64_t b, uint64_t c) {
    Ty t = in.t;
    uint8_t op = in.sub;
    int sz = ty_bytes(t);
    if (t == Ty::F32) {
      auto* q = (uint32_t*)p;
      float fb = as<float>(b);
      switch (op) {
        case AT_ADD: return cas_loop<uint32_t>(q, [&](uint32_t o) { return (uint32_t)bits(as<float>(o) + fb); });
        case AT_MIN: return cas_loop<uint32_t>(q, [&](uint32_t o) { return (uint32_t)bits(std::fmin(as<float>(o), fb)); });
        case AT_MAX: return cas_loop<uint32_t>(q, [&](uint32_t o) { return (uint32_t)bits(std::fmax(as<float>(o), fb)); });
        case AT_EXCH: return __atomic_exchange_n(q, (uint32_t)b, __ATOMIC_SEQ_CST);
        default: break;
      }
    } else if (t == Ty::F64) {
      auto* q = (uint64_t*)p;
      double fb = as<double>(b);
      switch (op) {
        case AT_ADD: return cas_loop<uint64_t>(q, [&](uint64_t o) { return bits(as<double>(o) + fb); });
        case AT_MIN: return cas_loop<uint64_t>(q, [&](uint64_t o) { return bits(std::fmin(as<double>(o), fb)); });
        case AT_MAX: return cas_loop<uint64_t>(q, [&](uint64_t o) { return bits(std::fmax(as<double>(o), fb)); });
        case AT_EXCH: return __atomic_exchange_n(q, b, __ATOMIC_SEQ_CST);
        default: break;
      }
    } else if (is_half(t)) {
      bool bf = is_bf(t), x2 = is_x2(t);
      auto hop2 = [&](uint32_t o) {
        uint32_t r = 0;
        for (int h = 0; h < (x2 ? 2 : 1); h++) {
          float x = h2f((uint16_t)(o >> (16 * h)), bf), y = h2f((uint16_t)(b >> (16 * h)), bf);
          float z = op == AT_ADD ? x + y : op == AT_MIN ? std::fmin(x, y) : op == AT_MAX ? std::fmax(x, y) : y;
          r |= (uint32_t)f2h(z, bf) << (16 * h);
        }
        return r;
      };
      if (x2) return cas_loop<uint32_t>((uint32_t*)p, hop2);
      return cas_loop<uint16_t>((uint16_t*)p, [&](uint16_t o) { return (uint16_t)hop2(o); });
    }
    if (sz == 2) {  // atom.cas.b16 / exch.b16
      auto* q = (uint16_t*)p;
      if (op == AT_CAS) {
        uint16_t exp = (uint16_t)b;
        __atomic_compare_exchange_n(q, &exp, (uint16_t)c, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
        return exp;
      }
      return __atomic_exchange_n(q, (uint16_t)b, __ATOMIC_SEQ_CST);
    }
    uint64_t res = 0;
    by_int(t, [&](auto z) {
      using T = decltype(z);
      using U = std::make_unsigned_t<T>;
      U* q = (U*)p;
      U ub = (U)b, uc = (U)c;
      switch (op) {
        case AT_ADD: res = __atomic_fetch_add(q, ub, __ATOMIC_SEQ_CST); break;
        case AT_AND: res = __atomic_fetch_and(q, ub, __ATOMIC_SEQ_CST); break;
        case AT_OR: res = __atomic_fetch_or(q, ub, __ATOMIC_SEQ_CST); break;
        case AT_XOR: res = __atomic_fetch_xor(q, ub, __ATOMIC_SEQ_CST); break;
        case AT_EXCH: res = __atomic_exchange_n(q, ub, __ATOMIC_SEQ_CST); break;
        case AT_CAS: {
          U exp = ub;
          __atomic_compare_exchange_n(q, &exp, uc, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
          res = exp;
          break;
        }
        case AT_MIN: res = cas_loop<U>(q, [&](U o) { return (U)std::min<T>((T)o, (T)ub); }); break;
        case AT_MAX: res = cas_loop<U>(q, [&](U o) { return (U)std::max<T>((T)o, (T)ub); }); break;
        case AT_INC: res = cas_loop<U>(q, [&](U o) { return (U)(o >= ub ? 0 : o + 1); }); break;
        case AT_DEC: res = cas_loop<U>(q, [&](U o) { return (U)((o == 0 || o > ub) ? ub : o - 1); }); break;
      }
    });
    return res;
  }

  // ---------------------------------------------------------------------
  // Opérations de warp
  // ---------------------------------------------------------------------
  const Instr& lane_instr(const Instr& in, uint32_t m, uint32_t l) {
    return ((m >> l) & 1) ? in : F->fn->code[F->pc[l]];
  }

  // Exécute (ou met en attente) une opération collective de warp.
  void collective(const Instr& in, uint32_t grp, uint32_t m, uint32_t pc, bool unif, bool force = false) {
    cur = &in;
    uint32_t run = F->lanes & ~(W->exit_m | W->bar_m | W->ww_m | W->ret_m);
    uint32_t alive = W->exist & ~W->exit_m;
    // masque requis
    uint32_t need = 0;
    bool whole_warp = in.op == Op::Ldmatrix || in.op == Op::Mma;
    bool has_mask = ((in.flags & F_SYNC) || in.op == Op::BarWarp) && !whole_warp;
    int mask_op = in.op == Op::Shfl ? 4 : in.op == Op::Vote ? 2 : in.op == Op::Match ? 2 : in.op == Op::Redux ? 2
                  : in.op == Op::Elect ? 1 : 0;
    if (whole_warp) {
      need = 0xffffffffu;
    } else if (has_mask) {
      FOR_LANES(m, l) need |= (uint32_t)val(in.ops[mask_op], l);
    } else {
      need = m;
    }
    need &= alive & F->lanes;
    uint32_t waiting = W->ww_m & F->lanes;
    uint32_t avail = m | waiting;
    if (!force && (need & ~avail)) {
      // Attente des autres lanes du membermask
      unif_off(*F, run);
      FOR_LANES(m, l) F->pc[l] = pc;
      FOR_LANES(grp & ~m, l) F->pc[l] = pc + 1;
      W->ww_m |= m;
      return;
    }
    // Ensemble participant : lanes courantes + lanes en attente sur la même opération
    uint32_t S = m;
    FOR_LANES(waiting, l) {
      const Instr& wi = F->fn->code[F->pc[l]];
      if (wi.op == in.op) S |= 1u << l;
    }
    uint32_t released = S & ~m;
    if (released || !unif) unif_off(*F, run);
    switch (in.op) {
      case Op::Shfl: {
        uint32_t src[32];
        FOR_LANES(S, l) src[l] = (uint32_t)val(lane_instr(in, m, l).ops[1], l);
        uint32_t outv[32];
        bool outp[32];
        FOR_LANES(S, l) {
          const Instr& li = lane_instr(in, m, l);
          int lane = (int)l;
          int bval = (int)(val(li.ops[2], l) & 31);
          uint32_t c = (uint32_t)val(li.ops[3], l);
          int cval = (int)(c & 31);
          int segmask = (int)((c >> 8) & 31);
          int maxLane = (lane & segmask) | (cval & ~segmask);
          int minLane = lane & segmask;
          int j;
          bool p;
          switch (li.sub) {
            case SH_UP: j = lane - bval; p = j >= maxLane; break;
            case SH_DOWN: j = lane + bval; p = j <= maxLane; break;
            case SH_BFLY: j = lane ^ bval; p = j <= maxLane; break;
            default: j = minLane | (bval & ~segmask); p = j <= maxLane; break;
          }
          if (!p || j < 0 || j > 31) j = lane;
          outv[l] = ((S >> j) & 1) ? src[j] : src[l];
          outp[l] = p;
        }
        FOR_LANES(S, l) {
          const Instr& li = lane_instr(in, m, l);
          setr(li.ops[0], l, outv[l]);
          if (li.flags & F_PRED_OUT) setr(li.ops[5], l, outp[l] ? 1 : 0);
        }
        break;
      }
      case Op::Vote: {
        uint32_t ballot = 0;
        FOR_LANES(S, l) if (pval(lane_instr(in, m, l).ops[1], l)) ballot |= 1u << l;
        FOR_LANES(S, l) {
          const Instr& li = lane_instr(in, m, l);
          uint32_t mk = (li.flags & F_SYNC) ? (uint32_t)val(li.ops[2], l) & S : S;
          uint32_t b = ballot & mk;
          uint64_t r;
          switch (li.sub) {
            case VO_ALL: r = b == mk; break;
            case VO_ANY: r = b != 0; break;
            case VO_UNI: r = b == 0 || b == mk; break;
            default: r = b; break;
          }
          setr(li.ops[0], l, r);
        }
        break;
      }
      case Op::Match: {
        uint64_t v[32];
        FOR_LANES(S, l) v[l] = val(lane_instr(in, m, l).ops[1], l) & wmask(ty_bits(in.t) >= 64 ? 64 : 32);
        FOR_LANES(S, l) {
          const Instr& li = lane_instr(in, m, l);
          uint32_t mk = (uint32_t)val(li.ops[2], l) & S;
          uint32_t same = 0;
          FOR_LANES(mk, k) if (v[k] == v[l]) same |= 1u << k;
          if (li.sub == 1) {  // all
            bool all = same == mk;
            setr(li.ops[0], l, all ? mk : 0);
            if (li.flags & F_PRED_OUT) setr(li.ops[5], l, all ? 1 : 0);
          } else {
            setr(li.ops[0], l, same);
          }
        }
        break;
      }
      case Op::Redux: {
        uint64_t v[32];
        FOR_LANES(S, l) v[l] = val(lane_instr(in, m, l).ops[1], l);
        FOR_LANES(S, l) {
          const Instr& li = lane_instr(in, m, l);
          uint32_t mk = (uint32_t)val(li.ops[2], l) & S;
          bool sg = ty_signed(li.t);
          uint64_t acc = 0;
          bool first = true;
          FOR_LANES(mk, k) {
            uint32_t x = (uint32_t)v[k];
            if (first) { acc = x; first = false; continue; }
            switch (li.sub) {
              case AT_ADD: acc = (uint32_t)(acc + x); break;
              case AT_AND: acc &= x; break;
              case AT_OR: acc |= x; break;
              case AT_XOR: acc ^= x; break;
              case AT_MIN: acc = sg ? (uint32_t)std::min((int32_t)acc, (int32_t)x) : std::min((uint32_t)acc, x); break;
              case AT_MAX: acc = sg ? (uint32_t)std::max((int32_t)acc, (int32_t)x) : std::max((uint32_t)acc, x); break;
            }
          }
          setr(li.ops[0], l, acc);
        }
        break;
      }
      case Op::Elect: {
        FOR_LANES(S, l) {
          const Instr& li = lane_instr(in, m, l);
          uint32_t mk = (uint32_t)val(li.ops[1], l) & S;
          uint32_t leader = mk ? (uint32_t)__builtin_ctz(mk) : l;
          setr(li.ops[0], l, leader);
          if (li.flags & F_PRED_OUT) setr(li.ops[5], l, leader == l ? 1 : 0);
        }
        break;
      }
      case Op::Ldmatrix:
        if (!exec_ldmatrix(in, S)) return;
        break;
      case Op::Mma:
        if (!exec_mma(in, S)) return;
        break;
      default:  // BarWarp : synchronisation pure
        break;
    }
    // Avancement : lanes courantes et lanes libérées
    W->ww_m &= ~S;
    FOR_LANES(released, l) F->pc[l] = F->pc[l] + 1;
    if (unif && !released) {
      F->upc = pc + 1;
    } else {
      FOR_LANES(grp, l) F->pc[l] = pc + 1;
      F->uniform = false;
    }
  }

  // -------------------------------------------------------------------
  // Opérations matricielles de warp (« tensor cores »)
  // -------------------------------------------------------------------
  bool exec_ldmatrix(const Instr& in, uint32_t S) {
    int nm = in.sub;
    bool trans = in.flags & F_LEFT;
    uint16_t rows[4][8][8];
    for (int i = 0; i < nm; i++)
      for (int r = 0; r < 8; r++) {
        uint32_t src = (uint32_t)(i * 8 + r);
        if (!((S >> src) & 1)) {
          fail(LaunchStatus::IllegalInstruction, "ldmatrix exécuté par un warp incomplet");
          return false;
        }
        const uint8_t* p = addr(in.ops[1], src, StateSpace::Shared, 16);
        if (err) return false;
        memcpy(rows[i][r], p, 16);
      }
    const Operand& d = in.ops[0];
    FOR_LANES(S, l) {
      int r = (int)(l >> 2), c = (int)(l & 3) * 2;
      for (int i = 0; i < nm; i++) {
        uint32_t lo = trans ? rows[i][c][r] : rows[i][r][c];
        uint32_t hi = trans ? rows[i][c + 1][r] : rows[i][r][c + 1];
        const Operand& e = d.kind == OK::Vec ? F->fn->vecpool[d.reg + (uint32_t)i] : d;
        setr(e, l, lo | (hi << 16));
      }
    }
    return true;
  }

  // Lecture d'un élément de fragment : registre `reg` (indice dans le vecteur), sous-élément `sub`
  double frag_get(const Operand& v, uint32_t l, int idx, Ty t) {
    int per = (t == Ty::F16 || t == Ty::BF16) ? 2 : (t == Ty::S8 || t == Ty::U8) ? 4 : 1;
    int reg = idx / per, sub = idx % per;
    const Operand& e = v.kind == OK::Vec ? F->fn->vecpool[v.reg + (uint32_t)reg] : v;
    uint64_t x = val(e, l);
    switch (t) {
      case Ty::F16: return half_to_float((uint16_t)(x >> (16 * sub)));
      case Ty::BF16: return bf16_to_float((uint16_t)(x >> (16 * sub)));
      case Ty::TF32: return as<float>(x & 0xffffe000u);
      case Ty::F32: return as<float>(x);
      case Ty::F64: return as<double>(x);
      case Ty::S8: return (double)(int8_t)(x >> (8 * sub));
      case Ty::U8: return (double)(uint8_t)(x >> (8 * sub));
      case Ty::S32: return (double)(int32_t)x;
      default: return as<float>(x);
    }
  }

  bool exec_mma(const Instr& in, uint32_t S) {
    if (S != 0xffffffffu) {
      fail(LaunchStatus::IllegalInstruction, "mma.sync exécuté par un warp incomplet");
      return false;
    }
    uint32_t M = in.target >> 16, N = (in.target >> 8) & 0xff, K = in.target & 0xff;
    Ty dt = in.t, at = in.t2, bt = in.t3, ct = in.t4;
    bool isint = at == Ty::S8 || at == Ty::U8;
    // Fonctions de disposition (PTX ISA, « Matrix fragments for mma.m16n8k* »)
    auto A_rc = [&](uint32_t g, uint32_t t, int i, uint32_t& r, uint32_t& c) -> bool {
      if (M == 16 && N == 8 && K == 16 && (at == Ty::F16 || at == Ty::BF16)) { r = g + 8 * ((i >> 1) & 1); c = t * 2 + (i & 1) + 8 * (i >> 2); return true; }
      if (M == 16 && N == 8 && K == 8 && (at == Ty::F16 || at == Ty::BF16)) { r = g + 8 * (i >> 1); c = t * 2 + (i & 1); return true; }
      if (M == 16 && N == 8 && K == 8 && at == Ty::TF32) { r = g + 8 * (i & 1); c = t + 4 * (i >> 1); return true; }
      if (M == 16 && N == 8 && K == 4 && at == Ty::TF32) { r = g + 8 * i; c = t; return true; }
      if (M == 16 && N == 8 && K == 32 && isint) { r = g + 8 * ((i >> 2) & 1); c = t * 4 + (i & 3) + 16 * (i >> 3); return true; }
      if (M == 16 && N == 8 && K == 16 && isint) { r = g + 8 * (i >> 2); c = t * 4 + (i & 3); return true; }
      if (M == 8 && N == 8 && K == 16 && isint) { r = g; c = t * 4 + i; return true; }
      if (M == 8 && N == 8 && K == 4 && at == Ty::F64) { r = g; c = t; return true; }
      return false;
    };
    auto B_rc = [&](uint32_t g, uint32_t t, int i, uint32_t& r, uint32_t& c) -> bool {
      if (M == 16 && N == 8 && K == 16 && (at == Ty::F16 || at == Ty::BF16)) { r = t * 2 + (i & 1) + 8 * (i >> 1); c = g; return true; }
      if (M == 16 && N == 8 && K == 8 && (at == Ty::F16 || at == Ty::BF16)) { r = t * 2 + (i & 1); c = g; return true; }
      if (M == 16 && N == 8 && K == 8 && at == Ty::TF32) { r = t + 4 * i; c = g; return true; }
      if (M == 16 && N == 8 && K == 4 && at == Ty::TF32) { r = t; c = g; return true; }
      if (M == 16 && N == 8 && K == 32 && isint) { r = t * 4 + (i & 3) + 16 * (i >> 2); c = g; return true; }
      if (M == 16 && N == 8 && K == 16 && isint) { r = t * 4 + (i & 3); c = g; return true; }
      if (M == 8 && N == 8 && K == 16 && isint) { r = t * 4 + i; c = g; return true; }
      if (M == 8 && N == 8 && K == 4 && at == Ty::F64) { r = t; c = g; return true; }
      return false;
    };
    auto C_rc = [&](uint32_t g, uint32_t t, int i, uint32_t& r, uint32_t& c) {
      if (M == 16) { r = g + 8 * (i >> 1); c = t * 2 + (i & 1); }
      else { r = g; c = t * 2 + i; }
    };
    int na = (int)(M * K / 32), nb = (int)(K * N / 32), nc = (int)(M * N / 32);
    uint32_t r0, c0;
    if (!A_rc(0, 0, 0, r0, c0) || !B_rc(0, 0, 0, r0, c0) || (bt != at && !(isint && (bt == Ty::S8 || bt == Ty::U8)))) {
      fail(LaunchStatus::Unsupported, format("forme mma non supportée : m%un%uk%u .%s.%s.%s.%s", M, N, K, type_name(dt),
                                             type_name(at), type_name(bt), type_name(ct)));
      return false;
    }
    double A[16][32], Bm[32][8], C[16][8];
    for (uint32_t l = 0; l < 32; l++) {
      uint32_t g = l >> 2, t = l & 3, r, c;
      for (int i = 0; i < na; i++) { A_rc(g, t, i, r, c); A[r][c] = frag_get(in.ops[1], l, i, at); }
      for (int i = 0; i < nb; i++) { B_rc(g, t, i, r, c); Bm[r][c] = frag_get(in.ops[2], l, i, bt); }
      for (int i = 0; i < nc; i++) { C_rc(g, t, i, r, c); C[r][c] = frag_get(in.ops[3], l, i, ct); }
    }
    double D[16][8];
    for (uint32_t r = 0; r < M; r++)
      for (uint32_t c = 0; c < N; c++) {
        if (dt == Ty::F32 && !isint) {  // accumulation en simple précision
          float acc = (float)C[r][c];
          for (uint32_t k = 0; k < K; k++) acc = std::fma((float)A[r][k], (float)Bm[k][c], acc);
          D[r][c] = acc;
        } else {
          double acc = C[r][c];
          for (uint32_t k = 0; k < K; k++) acc += A[r][k] * Bm[k][c];
          D[r][c] = acc;
        }
      }
    const Operand& dv = in.ops[0];
    for (uint32_t l = 0; l < 32; l++) {
      uint32_t g = l >> 2, t = l & 3, r, c;
      if (dt == Ty::F16 || dt == Ty::BF16) {
        for (int reg = 0; reg < nc / 2; reg++) {
          uint32_t v = 0;
          for (int h = 0; h < 2; h++) {
            C_rc(g, t, reg * 2 + h, r, c);
            v |= (uint32_t)f2h((float)D[r][c], dt == Ty::BF16) << (16 * h);
          }
          setr(F->fn->vecpool[dv.reg + (uint32_t)reg], l, v);
        }
        continue;
      }
      for (int i = 0; i < nc; i++) {
        C_rc(g, t, i, r, c);
        uint64_t out;
        if (dt == Ty::F64) out = bits(D[r][c]);
        else if (dt == Ty::S32) {
          double v = D[r][c];
          if (in.flags & F_SAT) v = std::min(std::max(v, -2147483648.0), 2147483647.0);
          out = (uint32_t)(int32_t)(int64_t)v;
        } else out = bits((float)D[r][c]);
        setr(F->fn->vecpool[dv.reg + (uint32_t)i], l, out);
      }
    }
    return true;
  }

  // Force l'exécution des opérations de warp en attente (évite un interblocage)
  bool force_collectives() {
    bool any = false;
    for (uint32_t w = 0; w < nwarps; w++) {
      Warp& wp = WC.warps[w];
      if (wp.finished || !wp.ww_m) continue;
      W = &wp;
      F = &wp.frames.back();
      R = F->R;
      uint32_t lanes = wp.ww_m & F->lanes;
      if (!lanes) continue;
      uint32_t l0 = (uint32_t)__builtin_ctz(lanes);
      uint32_t pc = F->pc[l0];
      uint32_t grp = 0;
      FOR_LANES(lanes, l) if (F->pc[l] == pc) grp |= 1u << l;
      wp.ww_m &= ~grp;
      const Instr& in = F->fn->code[pc];
      GE_DEBUG("ptx", "opération de warp forcée (lanes manquantes) : ligne %u", in.line);
      collective(in, grp, grp, pc, false, true);
      any = true;
    }
    return any;
  }

  // ---------------------------------------------------------------------
  // Appels
  // ---------------------------------------------------------------------
  void do_call(const Instr& in, uint32_t grp, uint32_t m, uint32_t pc, bool unif) {
    uint32_t run = F->lanes & ~(W->exit_m | W->bar_m | W->ww_m | W->ret_m);
    const Function* fn = nullptr;
    uint32_t sub = m;
    if (in.ops[0].kind == OK::Func) {
      fn = M.funcs[in.ops[0].reg].get();
    } else if (m) {
      uint32_t l0 = (uint32_t)__builtin_ctz(m);
      uint64_t target = val(in.ops[0], l0);
      fn = (const Function*)(uintptr_t)target;
      sub = 0;
      FOR_LANES(m, l) if (val(in.ops[0], l) == target) sub |= 1u << l;
      bool ok = false;
      for (auto& f : M.funcs)
        if (f.get() == fn) ok = true;
      if (!ok) {
        fail(LaunchStatus::IllegalInstruction, "appel indirect vers une adresse invalide");
        return;
      }
    }
    if (!m) {  // aucune lane n'appelle
      if (unif) F->upc = pc + 1;
      else FOR_LANES(grp, l) F->pc[l] = pc + 1;
      return;
    }
    if (!fn->has_body) {
      if (fn->native < 0) {
        fail(LaunchStatus::Unsupported, "appel de la fonction externe non résolue « " + fn->name + " »");
        return;
      }
      NativeFn nf = native_fn(fn->native);
      uint8_t tmp_args[8][16];
      uint8_t* argp[8];
      uint8_t tmp_ret[16];
      FOR_LANES(sub, l) {
        for (uint32_t k = 0; k < in.call_nargs && k < 8; k++) {
          const Operand& ao = F->fn->vecpool[in.call_args + k];
          if (ao.kind == OK::FParamAddr) {
            argp[k] = F->P + (size_t)l * F->fn->pmem_size + ao.imm;
          } else {
            uint64_t v = val(ao, l);
            memcpy(tmp_args[k], &v, 8);
            argp[k] = tmp_args[k];
          }
        }
        uint8_t* retp = nullptr;
        const Operand* ro = in.call_nrets ? &F->fn->vecpool[in.call_rets] : nullptr;
        if (ro) retp = ro->kind == OK::FParamAddr ? F->P + (size_t)l * F->fn->pmem_size + ro->imm : tmp_ret;
        NativeCtx nc;
        nc.tid[0] = W->tid[0][l]; nc.tid[1] = W->tid[1][l]; nc.tid[2] = W->tid[2][l];
        nc.ctaid[0] = ctaid[0]; nc.ctaid[1] = ctaid[1]; nc.ctaid[2] = ctaid[2];
        nc.ntid[0] = C.block.x; nc.ntid[1] = C.block.y; nc.ntid[2] = C.block.z;
        nc.nctaid[0] = C.grid.x; nc.nctaid[1] = C.grid.y; nc.nctaid[2] = C.grid.z;
        nc.lane = (int)l;
        std::string trap;
        nc.trap_msg = &trap;
        nf(argp, retp, nc);
        if (ro && ro->kind == OK::Reg) {
          uint64_t v = 0;
          memcpy(&v, tmp_ret, 8);
          setr(*ro, l, v);
        }
        if (nc.assert_failed || !trap.empty()) {
          fail(nc.assert_failed ? LaunchStatus::AssertFailed : LaunchStatus::Trap, trap);
          return;
        }
      }
      // les lanes d'un autre groupe d'appel indirect restent sur l'instruction
      if (sub != m) {
        unif_off(*F, run);
        FOR_LANES(grp & ~(m & ~sub), l) F->pc[l] = pc + 1;
        F->uniform = false;
      } else if (unif) {
        F->upc = pc + 1;
      } else {
        FOR_LANES(grp, l) F->pc[l] = pc + 1;
      }
      return;
    }
    // Appel d'une fonction PTX : nouvelle trame
    if (W->frames.size() >= 200) {
      fail(LaunchStatus::OutOfResources, "profondeur d'appel maximale dépassée (récursion ?)");
      return;
    }
    unif_off(*F, run);
    FOR_LANES(grp & ~(m & ~sub), l) F->pc[l] = pc + 1;
    F->uniform = false;
    uint32_t lb = F->local_base + (F->fn->local_size + 15) / 16 * 16;
    if (lb + fn->local_size > LSt.local_stack) {
      fail(LaunchStatus::OutOfResources, "dépassement de la pile locale (récursion trop profonde ?)");
      return;
    }
    Frame nf;
    nf.fn = fn;
    nf.lanes = sub;
    nf.local_base = lb;
    nf.call_in = &in;
    nf.uniform = true;
    nf.upc = 0;
    nf.regs_store.assign((size_t)std::max<uint32_t>(fn->nregs, 1) * 32, 0);
    nf.pmem_store.assign((size_t)std::max<uint32_t>(fn->pmem_size, 16) * 32, 0);
    nf.R = nf.regs_store.data();
    nf.P = nf.pmem_store.data();
    for (uint32_t k = 0; k < in.call_nargs && k < fn->params.size(); k++) {
      const Operand& ao = F->fn->vecpool[in.call_args + k];
      const ParamDecl& pd = fn->params[k];
      FOR_LANES(sub, l) {
        uint8_t* dst = nf.P + (size_t)l * fn->pmem_size + pd.offset;
        if (ao.kind == OK::FParamAddr) {
          memcpy(dst, F->P + (size_t)l * F->fn->pmem_size + ao.imm, pd.size);
        } else {
          uint64_t v = val(ao, l);
          memcpy(dst, &v, std::min<uint32_t>(pd.size, 8));
        }
      }
    }
    W->frames.push_back(std::move(nf));
    F = &W->frames.back();
    R = F->R;
  }

  void pop_frame() {
    Frame& Cf = W->frames.back();
    Frame& Pf = W->frames[W->frames.size() - 2];
    uint32_t returned = Cf.lanes & W->ret_m & ~W->exit_m;
    const Instr& ci = *Cf.call_in;
    for (uint32_t k = 0; k < ci.call_nrets && k < Cf.fn->rets.size(); k++) {
      const Operand& ro = Pf.fn->vecpool[ci.call_rets + k];
      const ParamDecl& rd = Cf.fn->rets[k];
      FOR_LANES(returned, l) {
        uint8_t* src = Cf.P + (size_t)l * Cf.fn->pmem_size + rd.offset;
        if (ro.kind == OK::FParamAddr) {
          memcpy(Pf.P + (size_t)l * Pf.fn->pmem_size + ro.imm, src, rd.size);
        } else if (ro.kind == OK::Reg) {
          uint64_t v = 0;
          memcpy(&v, src, std::min<uint32_t>(rd.size, 8));
          Pf.R[ro.reg * 32 + l] = v & wmask(ro.width);
        }
      }
    }
    W->ret_m &= ~Cf.lanes;
    W->frames.pop_back();
    F = &W->frames.back();
    R = F->R;
    F->uniform = false;
  }

  // ---------------------------------------------------------------------
  // Pas d'exécution : instruction `pc` pour le groupe de lanes `grp`
  // ---------------------------------------------------------------------
  void step(uint32_t grp, uint32_t pc, bool unif);

  // ---------------------------------------------------------------------
  // Boucle d'un warp
  // ---------------------------------------------------------------------
  WarpResult run_warp(Warp& wp, int budget) {
    W = &wp;
    while (budget-- > 0) {
      F = &W->frames.back();
      R = F->R;
      uint32_t run = F->lanes & ~(W->exit_m | W->bar_m | W->ww_m | W->ret_m);
      if (!run) {
        uint32_t done = F->lanes & (W->exit_m | W->ret_m);
        if (done == F->lanes) {
          if (W->frames.size() == 1) {
            W->finished = true;
            return W_DONE;
          }
          pop_frame();
          continue;
        }
        return W_BLOCKED;
      }
      uint32_t pc, grp;
      bool unif = F->uniform;
      if (unif) {
        pc = F->upc;
        grp = run;
      } else {
        pc = UINT32_MAX;
        FOR_LANES(run, l) pc = std::min(pc, F->pc[l]);
        grp = 0;
        FOR_LANES(run, l) if (F->pc[l] == pc) grp |= 1u << l;
        if (grp == run) {
          F->uniform = true;
          F->upc = pc;
          unif = true;
        }
      }
      icount++;
      tcount += (uint64_t)__builtin_popcount(grp);
      step(grp, pc, unif);
      if (err) return W_ERROR;
    }
    return W_YIELD;
  }

  // ---------------------------------------------------------------------
  // Barrières de bloc
  // ---------------------------------------------------------------------
  bool resolve_barriers() {
    uint32_t waiting[16] = {};
    uint32_t expect[16] = {};
    for (uint32_t w = 0; w < nwarps; w++) {
      Warp& wp = WC.warps[w];
      FOR_LANES(wp.bar_m, l) {
        uint8_t id = wp.bar_id[l];
        waiting[id]++;
        if (wp.bar_cnt[l]) expect[id] = wp.bar_cnt[l];
      }
    }
    bool any = false;
    for (int id = 0; id < 16; id++) {
      if (!waiting[id]) continue;
      uint32_t need = expect[id] ? expect[id] : live;
      if (waiting[id] + bar_arrive[id] < need && !(expect[id] == 0 && waiting[id] >= live)) continue;
      // Réduction éventuelle (bar.red)
      uint32_t popc = 0;
      bool all = true, anyp = false;
      for (uint32_t w = 0; w < nwarps; w++) {
        Warp& wp = WC.warps[w];
        FOR_LANES(wp.bar_m, l) if (wp.bar_id[l] == id) {
          if (wp.bar_pred[l]) { popc++; anyp = true; } else all = false;
        }
      }
      for (uint32_t w = 0; w < nwarps; w++) {
        Warp& wp = WC.warps[w];
        uint32_t rel = 0;
        FOR_LANES(wp.bar_m, l) if (wp.bar_id[l] == id) rel |= 1u << l;
        if (!rel) continue;
        Frame& fr = wp.frames.back();
        FOR_LANES(rel, l) {
          if (wp.bar_dst[l] >= 0) {
            uint32_t slot = (uint32_t)wp.bar_dst[l] & 0xffffff;
            uint32_t mode = (uint32_t)wp.bar_dst[l] >> 24;
            uint64_t v = mode == BAR_RED_POPC ? popc : mode == BAR_RED_AND ? (all ? 1 : 0) : (anyp ? 1 : 0);
            fr.R[slot * 32 + l] = v;
          }
        }
        wp.bar_m &= ~rel;
        fr.uniform = false;
      }
      bar_arrive[id] = 0;
      any = true;
    }
    if (any && rc) ep = ++WC.race_ep;
    return any;
  }

  // ---------------------------------------------------------------------
  // Exécution complète du bloc
  // ---------------------------------------------------------------------
  void run(uint64_t linear_block) {
    const Function* fn = K.fn;
    uint64_t gx = C.grid.x, gy = C.grid.y;
    ctaid[0] = (uint32_t)(linear_block % gx);
    ctaid[1] = (uint32_t)((linear_block / gx) % gy);
    ctaid[2] = (uint32_t)(linear_block / (gx * gy));
    nthreads = C.block.x * C.block.y * C.block.z;
    nwarps = (nthreads + 31) / 32;
    live = nthreads;
    smem_size = LSt.shared_total;
    if (WC.smem.size() < smem_size + 64) WC.smem.resize(smem_size + 64);
    if (rc) {
      if (WC.race.size() < smem_size) WC.race.resize(smem_size);
      ep = ++WC.race_ep;
    }
    smem = WC.smem.data();
    memset(smem, 0, smem_size);
    size_t lneed = (size_t)nthreads * LSt.local_stack;
    if (WC.lmem.size() < lneed) WC.lmem.resize(lneed);
    if (WC.warps.size() < nwarps) WC.warps.resize(nwarps);
    size_t nregs = (size_t)std::max<uint32_t>(fn->nregs, 1) * 32;
    size_t npmem = (size_t)std::max<uint32_t>(fn->pmem_size, 16) * 32;
    for (uint32_t w = 0; w < nwarps; w++) {
      Warp& wp = WC.warps[w];
      wp.id = w;
      uint32_t first = w * 32;
      uint32_t cnt = std::min<uint32_t>(32, nthreads - first);
      wp.exist = cnt == 32 ? 0xffffffffu : ((1u << cnt) - 1);
      wp.exit_m = wp.bar_m = wp.ww_m = wp.ret_m = 0;
      wp.carry = 0;
      wp.finished = false;
      for (uint32_t l = 0; l < 32; l++) {
        uint32_t t = first + l;
        wp.tid[0][l] = t % C.block.x;
        wp.tid[1][l] = (t / C.block.x) % C.block.y;
        wp.tid[2][l] = t / (C.block.x * C.block.y);
        wp.lmem[l] = WC.lmem.data() + (size_t)std::min(t, nthreads - 1) * LSt.local_stack;
        wp.bar_dst[l] = -1;
      }
      if (wp.entry_regs.size() < nregs) wp.entry_regs.resize(nregs);
      std::fill(wp.entry_regs.begin(), wp.entry_regs.begin() + (long)nregs, 0);
      if (wp.entry_pmem.size() < npmem) wp.entry_pmem.resize(npmem);
      wp.frames.clear();
      wp.frames.reserve(16);
      Frame f;
      f.fn = fn;
      f.lanes = wp.exist;
      f.R = wp.entry_regs.data();
      f.P = wp.entry_pmem.data();
      f.local_base = 0;
      f.uniform = true;
      f.upc = 0;
      wp.frames.push_back(std::move(f));
    }
    const int kBudget = 4096;
    while (true) {
      bool runnable = false, all_done = true;
      for (uint32_t w = 0; w < nwarps; w++) {
        Warp& wp = WC.warps[w];
        if (wp.finished) continue;
        WarpResult r = run_warp(wp, kBudget);
        if (r == W_ERROR) return;
        if (r == W_DONE) continue;
        all_done = false;
        if (r == W_YIELD) runnable = true;
        if (LSt.failed.load(std::memory_order_relaxed)) return;
      }
      if (all_done) break;
      if (runnable) continue;
      if (resolve_barriers()) continue;
      if (force_collectives()) continue;
      // Interblocage : diagnostic
      std::string where;
      for (uint32_t w = 0; w < nwarps && where.size() < 200; w++) {
        Warp& wp = WC.warps[w];
        if (wp.finished) continue;
        Frame& fr = wp.frames.back();
        if (wp.bar_m) {
          uint32_t l = (uint32_t)__builtin_ctz(wp.bar_m);
          where += format(" warp %u en barrière %u (ligne PTX %u)", w, wp.bar_id[l], fr.fn->code[std::max(1u, fr.pc[l]) - 1].line);
        }
      }
      fail(LaunchStatus::Deadlock, "interblocage : barrière jamais atteinte par tous les threads du bloc" + where);
      return;
    }
  }
};

// ===========================================================================
// Pas d'exécution
// ===========================================================================
void BlockExec::step(uint32_t grp, uint32_t pc, bool unif) {
  const Instr& in = F->fn->code[pc];
  cur = &in;
  uint32_t m = grp;
  if (in.guard >= 0) {
    const uint64_t* pr = R + (size_t)in.guard * 32;
    uint32_t gm = 0;
    FOR_LANES(grp, l) if ((pr[l] != 0) != in.guard_neg) gm |= 1u << l;
    m = gm;
  }
  const Operand &d = in.ops[0], &a = in.ops[1], &b = in.ops[2], &c = in.ops[3];
  Ty t = in.t;

  switch (in.op) {
    case Op::Nop:
    case Op::CpAsyncCommit:
    case Op::CpAsyncWait:
    case Op::Nanosleep:
      break;

    case Op::Mov: {
      if (a.kind == OK::Vec) {
        uint32_t n = a.count;
        int eb = ty_bits(t) / (int)n;
        FOR_LANES(m, l) {
          uint64_t v = 0;
          for (uint32_t e = 0; e < n; e++) v |= (val(F->fn->vecpool[a.reg + e], l) & wmask(eb)) << (e * eb);
          setr(d, l, v);
        }
      } else if (d.kind == OK::Vec) {
        uint32_t n = d.count;
        int eb = ty_bits(t) / (int)n;
        FOR_LANES(m, l) {
          uint64_t v = val(a, l);
          for (uint32_t e = 0; e < n; e++) setr(F->fn->vecpool[d.reg + e], l, (v >> (e * eb)) & wmask(eb));
        }
      } else if (t == Ty::Pred) {
        FOR_LANES(m, l) setr(d, l, pval(a, l) ? 1 : 0);
      } else {
        FOR_LANES(m, l) setr(d, l, val(a, l));
      }
      break;
    }

    case Op::Ld: {
      int es = ty_bytes(t);
      if (es == 0 || es > 8) { fail(LaunchStatus::Unsupported, format("ld.%s non supporté", type_name(t))); return; }
      bool acq = in.flags & (F_ACQUIRE | F_VOLATILE);
      if (d.kind == OK::Vec) {
        FOR_LANES(m, l) {
          uint8_t* p = addr(a, l, in.space, (uint32_t)(es * d.count));
          for (uint32_t e = 0; e < d.count; e++) setr(F->fn->vecpool[d.reg + e], l, load_ext(p + e * es, t));
        }
      } else {
        FOR_LANES(m, l) setr(d, l, load_ext(addr(a, l, in.space, (uint32_t)es), t));
      }
      if (acq) std::atomic_thread_fence(std::memory_order_acquire);
      break;
    }

    case Op::St: {
      int es = ty_bytes(t);
      if (es == 0 || es > 8) { fail(LaunchStatus::Unsupported, format("st.%s non supporté", type_name(t))); return; }
      if (in.flags & (F_RELEASE | F_VOLATILE)) std::atomic_thread_fence(std::memory_order_release);
      const Operand& s = in.ops[1];
      const Operand& mo = in.ops[0];
      if (s.kind == OK::Vec) {
        FOR_LANES(m, l) {
          uint8_t* p = addr(mo, l, in.space, (uint32_t)(es * s.count), 1);
          for (uint32_t e = 0; e < s.count; e++) {
            uint64_t v = val(F->fn->vecpool[s.reg + e], l);
            memcpy(p + e * es, &v, (size_t)es);
          }
        }
      } else {
        FOR_LANES(m, l) {
          uint64_t v = val(s, l);
          memcpy(addr(mo, l, in.space, (uint32_t)es, 1), &v, (size_t)es);
        }
      }
      break;
    }

    case Op::Cvta:
    case Op::CvtaTo: {
      bool to = in.op == Op::CvtaTo;
      FOR_LANES(m, l) {
        uint64_t v = val(a, l);
        if (in.space == StateSpace::Shared) v = to ? v - (uint64_t)(uintptr_t)smem : (uint64_t)(uintptr_t)smem + v;
        else if (in.space == StateSpace::Local) v = to ? v - (uint64_t)(uintptr_t)W->lmem[l] : (uint64_t)(uintptr_t)W->lmem[l] + v;
        setr(d, l, v);
      }
      break;
    }

    case Op::Isspacep: {
      FOR_LANES(m, l) {
        uint64_t v = val(a, l);
        bool in_sh = v >= (uint64_t)(uintptr_t)smem && v < (uint64_t)(uintptr_t)smem + smem_size;
        bool in_lo = v >= (uint64_t)(uintptr_t)W->lmem[l] && v < (uint64_t)(uintptr_t)W->lmem[l] + LSt.local_stack;
        bool r;
        switch (in.space) {
          case StateSpace::Shared: r = in_sh; break;
          case StateSpace::Local: r = in_lo; break;
          case StateSpace::Global: r = !in_sh && !in_lo; break;
          default: r = false;
        }
        setr(d, l, r ? 1 : 0);
      }
      break;
    }

    case Op::Cvt: {
      if ((t == Ty::F16X2 || t == Ty::BF16X2) && in.nops >= 3) {
        bool bf = t == Ty::BF16X2;
        int mode = rnd_mode(in.rnd);
        FOR_LANES(m, l) {
          float hi = as<float>(val(a, l)), lo = as<float>(val(b, l));
          if (in.flags & F_RELU) { hi = hi < 0 ? 0 : hi; lo = lo < 0 ? 0 : lo; }
          setr(d, l, ((uint64_t)f2h(hi, bf, mode) << 16) | f2h(lo, bf, mode));
        }
        break;
      }
      FOR_LANES(m, l) setr(d, l, cvt_one(in, val(a, l)));
      break;
    }

    // ------------------------------------------------------------------
    case Op::Add:
    case Op::Sub: {
      bool sub = in.op == Op::Sub;
      if (t == Ty::F32 || t == Ty::F64) {
        if (sub) fbin(in, m, [](auto x, auto y) { return x - y; });
        else fbin(in, m, [](auto x, auto y) { return x + y; });
      } else if (is_half(t)) {
        if (sub) hop(in, m, 2, [](float x, float y, float) { return x - y; });
        else hop(in, m, 2, [](float x, float y, float) { return x + y; });
      } else {
        bool cc = in.flags & F_CC_OUT;
        bool sat = (in.flags & F_SAT) && t == Ty::S32;
        by_int(t, [&](auto z) {
          using T = decltype(z);
          using U = std::make_unsigned_t<T>;
          FOR_LANES(m, l) {
            U x = (U)as<T>(val(a, l)), y = (U)as<T>(val(b, l));
            U r = sub ? (U)(x - y) : (U)(x + y);
            if (cc) {
              bool carry = sub ? (x < y) : (r < x);
              if (carry) W->carry |= 1u << l; else W->carry &= ~(1u << l);
            }
            if (sat) {
              int64_t wide = sub ? (int64_t)(int32_t)x - (int64_t)(int32_t)y : (int64_t)(int32_t)x + (int64_t)(int32_t)y;
              wide = std::min<int64_t>(std::max<int64_t>(wide, INT32_MIN), INT32_MAX);
              r = (U)(uint32_t)(int32_t)wide;
            }
            setr(d, l, (uint64_t)r);
          }
        });
      }
      break;
    }
    case Op::Addc:
    case Op::Subc: {
      bool sub = in.op == Op::Subc;
      bool cc = in.flags & F_CC_OUT;
      by_int(t, [&](auto z) {
        using T = decltype(z);
        using U = std::make_unsigned_t<T>;
        FOR_LANES(m, l) {
          U x = (U)as<T>(val(a, l)), y = (U)as<T>(val(b, l));
          U ci = (W->carry >> l) & 1u;
          U r;
          bool co;
          if (!sub) {
            r = (U)(x + y + ci);
            co = ci ? (r <= x) : (r < x);
          } else {
            r = (U)(x - y - ci);
            co = ci ? (x <= y) : (x < y);
          }
          if (cc) { if (co) W->carry |= 1u << l; else W->carry &= ~(1u << l); }
          setr(d, l, (uint64_t)r);
        }
      });
      break;
    }

    case Op::Mul:
    case Op::Mad:
    case Op::Madc: {
      bool mad = in.op != Op::Mul;
      if (t == Ty::F32 || t == Ty::F64) {
        if (!mad) {
          fbin(in, m, [](auto x, auto y) { return x * y; });
        } else {
          RndScope rs(in.rnd);
          bool fz = in.flags & F_FTZ;
          FOR_LANES(m, l) {
            if (t == Ty::F64) {
              double r = std::fma(as<double>(val(a, l)), as<double>(val(b, l)), as<double>(val(c, l)));
              if (in.flags & F_SAT) r = sat01(r);
              setr(d, l, bits(r));
            } else {
              float x = as<float>(val(a, l)), y = as<float>(val(b, l)), w = as<float>(val(c, l));
              if (fz) { x = ftz32(x); y = ftz32(y); w = ftz32(w); }
              float r = std::fma(x, y, w);
              if (fz) r = ftz32(r);
              if (in.flags & F_SAT) r = (float)sat01(r);
              setr(d, l, bits(r));
            }
          }
        }
        break;
      }
      if (is_half(t)) {
        if (mad) hop(in, m, 3, [](float x, float y, float w) { return std::fma(x, y, w); });
        else hop(in, m, 2, [](float x, float y, float) { return x * y; });
        break;
      }
      bool cc = in.flags & F_CC_OUT;
      bool use_carry = in.op == Op::Madc;
      uint8_t mode = in.sub;
      by_int(t, [&](auto z) {
        using T = decltype(z);
        using U = std::make_unsigned_t<T>;
        constexpr int NB = sizeof(T) * 8;
        FOR_LANES(m, l) {
          T x = as<T>(val(a, l)), y = as<T>(val(b, l));
          uint64_t r;
          if (mode == MUL_WIDE) {
            if constexpr (NB <= 32) {
              int64_t p = std::is_signed_v<T> ? (int64_t)x * (int64_t)y : (int64_t)((uint64_t)(U)x * (uint64_t)(U)y);
              r = (uint64_t)p;
              if (mad) r += val(c, l);
              r &= wmask(2 * NB);
            } else {
              r = 0;
            }
          } else if (mode == MUL_HI) {
            if constexpr (NB == 64) {
              if (std::is_signed_v<T>) r = (uint64_t)(((__int128)(int64_t)x * (__int128)(int64_t)y) >> 64);
              else r = (uint64_t)(((unsigned __int128)(uint64_t)x * (unsigned __int128)(uint64_t)y) >> 64);
            } else {
              int64_t p = std::is_signed_v<T> ? (int64_t)x * (int64_t)y : (int64_t)((uint64_t)(U)x * (uint64_t)(U)y);
              r = (uint64_t)(p >> NB) & wmask(NB);
            }
          } else {
            r = (uint64_t)(U)((U)x * (U)y);
          }
          if (mad && mode != MUL_WIDE) {
            U base = (U)r, add = (U)as<T>(val(c, l));
            U ci = use_carry ? (U)((W->carry >> l) & 1u) : 0;
            U s = (U)(base + add + ci);
            if (cc) {
              bool co = ci ? (s <= base) : (s < base);
              if (co) W->carry |= 1u << l; else W->carry &= ~(1u << l);
            }
            r = (uint64_t)s;
          }
          setr(d, l, r);
        }
      });
      break;
    }
    case Op::Mul24:
    case Op::Mad24: {
      bool sg = ty_signed(t);
      FOR_LANES(m, l) {
        int64_t x, y;
        if (sg) { x = ((int32_t)((uint32_t)val(a, l) << 8)) >> 8; y = ((int32_t)((uint32_t)val(b, l) << 8)) >> 8; }
        else { x = (int64_t)(val(a, l) & 0xffffff); y = (int64_t)(val(b, l) & 0xffffff); }
        int64_t p = x * y;
        uint32_t r = in.sub == MUL_HI ? (uint32_t)((uint64_t)p >> 16) : (uint32_t)p;
        if (in.op == Op::Mad24) r += (uint32_t)val(c, l);
        setr(d, l, r);
      }
      break;
    }
    case Op::Div:
    case Op::Rem: {
      if (t == Ty::F32 || t == Ty::F64) {
        fbin(in, m, [](auto x, auto y) { return x / y; });
        break;
      }
      bool rem = in.op == Op::Rem;
      by_int(t, [&](auto z) {
        using T = decltype(z);
        FOR_LANES(m, l) {
          T x = as<T>(val(a, l)), y = as<T>(val(b, l));
          T r;
          if (y == 0) r = rem ? x : (T)~(T)0;
          else if (std::is_signed_v<T> && y == (T)-1) r = rem ? (T)0 : (T)(0 - (std::make_unsigned_t<T>)x);
          else r = rem ? (T)(x % y) : (T)(x / y);
          setr(d, l, (uint64_t)(std::make_unsigned_t<T>)r);
        }
      });
      break;
    }
    case Op::Abs:
    case Op::Neg: {
      bool ng = in.op == Op::Neg;
      if (t == Ty::F32 || t == Ty::F64 || is_half(t)) {
        uint64_t sb = t == Ty::F64 ? (1ull << 63) : t == Ty::F32 ? (1ull << 31) : is_x2(t) ? 0x80008000ull : 0x8000ull;
        FOR_LANES(m, l) {
          uint64_t v = val(a, l);
          if (t == Ty::F32 && (in.flags & F_FTZ)) v = bits(ftz32(as<float>(v)));
          setr(d, l, ng ? v ^ sb : v & ~sb);
        }
        break;
      }
      by_int(t, [&](auto z) {
        using T = decltype(z);
        using U = std::make_unsigned_t<T>;
        FOR_LANES(m, l) {
          T x = as<T>(val(a, l));
          U r = ng ? (U)(0 - (U)x) : (x < 0 ? (U)(0 - (U)x) : (U)x);
          setr(d, l, (uint64_t)r);
        }
      });
      break;
    }
    case Op::Min:
    case Op::Max: {
      bool mx = in.op == Op::Max;
      bool nanp = in.flags & F_NAN;
      if (t == Ty::F32 || t == Ty::F64) {
        fbin(in, m, [&](auto x, auto y) {
          using T = decltype(x);
          if (nanp && (std::isnan(x) || std::isnan(y))) return std::numeric_limits<T>::quiet_NaN();
          return mx ? std::fmax(x, y) : std::fmin(x, y);
        });
      } else if (is_half(t)) {
        hop(in, m, 2, [&](float x, float y, float) {
          if (nanp && (std::isnan(x) || std::isnan(y))) return NAN;
          return mx ? std::fmax(x, y) : std::fmin(x, y);
        });
      } else {
        by_int(t, [&](auto z) {
          using T = decltype(z);
          FOR_LANES(m, l) {
            T x = as<T>(val(a, l)), y = as<T>(val(b, l));
            setr(d, l, (uint64_t)(std::make_unsigned_t<T>)(mx ? std::max(x, y) : std::min(x, y)));
          }
        });
      }
      break;
    }
    case Op::Fma: {
      if (is_half(t)) {
        hop(in, m, 3, [](float x, float y, float w) { return std::fma(x, y, w); });
        break;
      }
      RndScope rs(in.rnd);
      bool fz = in.flags & F_FTZ;
      FOR_LANES(m, l) {
        if (t == Ty::F64) {
          double r = std::fma(as<double>(val(a, l)), as<double>(val(b, l)), as<double>(val(c, l)));
          if (in.flags & F_SAT) r = sat01(r);
          setr(d, l, bits(r));
        } else {
          float x = as<float>(val(a, l)), y = as<float>(val(b, l)), w = as<float>(val(c, l));
          if (fz) { x = ftz32(x); y = ftz32(y); w = ftz32(w); }
          float r = std::fma(x, y, w);
          if (fz) r = ftz32(r);
          if (in.flags & F_SAT) r = (float)sat01(r);
          setr(d, l, bits(r));
        }
      }
      break;
    }
    case Op::Sad: {
      by_int(t, [&](auto z) {
        using T = decltype(z);
        using U = std::make_unsigned_t<T>;
        FOR_LANES(m, l) {
          T x = as<T>(val(a, l)), y = as<T>(val(b, l));
          U diff = x > y ? (U)((U)x - (U)y) : (U)((U)y - (U)x);
          setr(d, l, (uint64_t)(U)(diff + (U)as<T>(val(c, l))));
        }
      });
      break;
    }
    case Op::Popc:
      FOR_LANES(m, l) setr(d, l, (uint64_t)__builtin_popcountll(val(a, l) & wmask(ty_bits(t))));
      break;
    case Op::Clz: {
      int nb = ty_bits(t);
      FOR_LANES(m, l) {
        uint64_t v = val(a, l) & wmask(nb);
        setr(d, l, v ? (uint64_t)(__builtin_clzll(v) - (64 - nb)) : (uint64_t)nb);
      }
      break;
    }
    case Op::Bfind: {
      int nb = ty_bits(t);
      bool sg = ty_signed(t);
      FOR_LANES(m, l) {
        uint64_t v = val(a, l) & wmask(nb);
        if (sg && ((v >> (nb - 1)) & 1)) v = ~v & wmask(nb);
        uint32_t r = v ? (uint32_t)(63 - __builtin_clzll(v)) : 0xffffffffu;
        if ((in.flags & F_SHIFTAMT) && r != 0xffffffffu) r = (uint32_t)(nb - 1) - r;
        setr(d, l, r);
      }
      break;
    }
    case Op::Brev: {
      int nb = ty_bits(t);
      FOR_LANES(m, l) {
        uint64_t v = val(a, l), r = 0;
        for (int k = 0; k < nb; k++) r |= ((v >> k) & 1ull) << (nb - 1 - k);
        setr(d, l, r);
      }
      break;
    }
    case Op::Bfe: {
      int nb = ty_bits(t);
      bool sg = ty_signed(t);
      FOR_LANES(m, l) {
        uint64_t v = val(a, l) & wmask(nb);
        uint32_t pos = (uint32_t)val(b, l) & 0xff, len = (uint32_t)val(c, l) & 0xff;
        int msb = nb - 1;
        uint64_t sbit = 0;
        if (sg && len != 0) sbit = (v >> std::min<uint32_t>(pos + len - 1, (uint32_t)msb)) & 1;
        uint64_t r = 0;
        for (int i = 0; i <= msb; i++) {
          uint64_t bit = ((uint32_t)i < len && pos + (uint32_t)i <= (uint32_t)msb) ? (v >> (pos + i)) & 1 : sbit;
          r |= bit << i;
        }
        setr(d, l, r);
      }
      break;
    }
    case Op::Bfi: {
      int nb = ty_bits(t);
      const Operand& e = in.ops[4];
      FOR_LANES(m, l) {
        uint64_t x = val(a, l), y = val(b, l) & wmask(nb);
        uint32_t pos = (uint32_t)val(c, l) & 0xff, len = (uint32_t)val(e, l) & 0xff;
        uint64_t r = y;
        for (uint32_t i = 0; i < len && pos + i < (uint32_t)nb; i++) {
          r &= ~(1ull << (pos + i));
          r |= ((x >> i) & 1ull) << (pos + i);
        }
        setr(d, l, r);
      }
      break;
    }
    case Op::Prmt: {
      FOR_LANES(m, l) {
        uint64_t x = ((val(b, l) & 0xffffffffull) << 32) | (val(a, l) & 0xffffffffull);
        uint32_t s = (uint32_t)val(c, l);
        uint32_t sel[4];
        switch (in.sub) {
          case PRMT_F4E: { uint32_t n = s & 3; for (int k = 0; k < 4; k++) sel[k] = (n + k) & 7; break; }
          case PRMT_B4E: { uint32_t n = s & 3; for (int k = 0; k < 4; k++) sel[k] = (n - k + 8) & 7; break; }
          case PRMT_RC8: { uint32_t n = s & 3; for (int k = 0; k < 4; k++) sel[k] = n; break; }
          case PRMT_ECL: { uint32_t n = s & 3; for (int k = 0; k < 4; k++) sel[k] = (uint32_t)k < n ? n : (uint32_t)k; break; }
          case PRMT_ECR: { uint32_t n = s & 3; for (int k = 0; k < 4; k++) sel[k] = (uint32_t)k > n ? n : (uint32_t)k; break; }
          case PRMT_RC16: { uint32_t n = s & 1; sel[0] = 2 * n; sel[1] = 2 * n + 1; sel[2] = 2 * n; sel[3] = 2 * n + 1; break; }
          default: for (int k = 0; k < 4; k++) sel[k] = (s >> (4 * k)) & 0xf; break;
        }
        uint32_t r = 0;
        for (int k = 0; k < 4; k++) {
          uint32_t byte = (uint32_t)(x >> ((sel[k] & 7) * 8)) & 0xff;
          if (in.sub == PRMT_DEFAULT && (sel[k] & 8)) byte = (byte & 0x80) ? 0xff : 0;
          r |= byte << (8 * k);
        }
        setr(d, l, r);
      }
      break;
    }
    case Op::Shl:
    case Op::Shr: {
      int nb = ty_bits(t);
      bool left = in.op == Op::Shl;
      bool sg = ty_signed(t) && !left;
      FOR_LANES(m, l) {
        uint64_t v = val(a, l) & wmask(nb);
        uint32_t n = (uint32_t)val(b, l);
        uint64_t r;
        if (left) r = n >= (uint32_t)nb ? 0 : (v << n);
        else if (sg) {
          int64_t sv = (int64_t)(v << (64 - nb)) >> (64 - nb);
          r = (uint64_t)(sv >> std::min<uint32_t>(n, 63));
        } else r = n >= (uint32_t)nb ? 0 : (v >> n);
        setr(d, l, r & wmask(nb));
      }
      break;
    }
    case Op::Shf: {
      bool left = in.flags & F_LEFT, clampm = in.flags & F_CLAMP;
      FOR_LANES(m, l) {
        uint64_t lo = val(a, l) & 0xffffffffull, hi = val(b, l) & 0xffffffffull;
        uint32_t n = (uint32_t)val(c, l);
        n = clampm ? std::min<uint32_t>(n, 32) : (n & 31);
        uint64_t x = (hi << 32) | lo;
        uint32_t r = left ? (uint32_t)((x << n) >> 32) : (uint32_t)(x >> n);
        setr(d, l, r);
      }
      break;
    }
    case Op::And:
    case Op::Or:
    case Op::Xor: {
      Op o = in.op;
      if (t == Ty::Pred) {
        FOR_LANES(m, l) {
          bool x = pval(a, l), y = pval(b, l);
          setr(d, l, o == Op::And ? (x && y) : o == Op::Or ? (x || y) : (x != y));
        }
      } else {
        FOR_LANES(m, l) {
          uint64_t x = val(a, l), y = val(b, l);
          setr(d, l, o == Op::And ? (x & y) : o == Op::Or ? (x | y) : (x ^ y));
        }
      }
      break;
    }
    case Op::Not:
      if (t == Ty::Pred) FOR_LANES(m, l) setr(d, l, pval(a, l) ? 0 : 1);
      else FOR_LANES(m, l) setr(d, l, ~val(a, l));
      break;
    case Op::Cnot:
      FOR_LANES(m, l) setr(d, l, (val(a, l) & wmask(ty_bits(t))) == 0 ? 1 : 0);
      break;
    case Op::Lop3: {
      const Operand& lut = in.ops[4];
      FOR_LANES(m, l) {
        uint64_t x = val(a, l), y = val(b, l), w = val(c, l);
        uint32_t lt = (uint32_t)val(lut, l) & 0xff;
        uint64_t r = 0;
        for (int i = 0; i < 8; i++)
          if ((lt >> i) & 1) r |= ((i & 4) ? x : ~x) & ((i & 2) ? y : ~y) & ((i & 1) ? w : ~w);
        setr(d, l, r);
      }
      break;
    }

    // ------------------------------------------------------------------
    case Op::Setp: {
      bool has_c = in.nops > 3 && in.ops[3].kind != OK::None;
      if (is_x2(t)) {  // setp.f16x2 p|q : une comparaison par moitié
        FOR_LANES(m, l) {
          uint64_t x = val(a, l), y = val(b, l);
          bool cv = has_c ? pval(c, l) : false;
          bool r0 = compare(in, t, x, y, 0), r1 = compare(in, t, x, y, 1);
          setr(d, l, has_c ? combine(in.bop, r0, cv) : r0);
          if (in.flags & F_PRED_OUT) setr(in.ops[5], l, has_c ? combine(in.bop, r1, cv) : r1);
        }
        break;
      }
      FOR_LANES(m, l) {
        bool r = compare(in, t, val(a, l), val(b, l));
        bool cv = has_c ? pval(c, l) : false;
        setr(d, l, has_c ? combine(in.bop, r, cv) : r);
        if (in.flags & F_PRED_OUT) setr(in.ops[5], l, has_c ? combine(in.bop, !r, cv) : !r);
      }
      break;
    }
    case Op::Set: {
      bool has_c = in.nops > 3 && in.ops[3].kind != OK::None;
      FOR_LANES(m, l) {
        bool r = compare(in, in.t2, val(a, l), val(b, l));
        if (has_c) r = combine(in.bop, r, pval(c, l));
        uint64_t out;
        if (t == Ty::F32) out = bits(r ? 1.0f : 0.0f);
        else out = r ? ~0ull : 0;
        setr(d, l, out);
      }
      break;
    }
    case Op::Selp:
      FOR_LANES(m, l) setr(d, l, pval(c, l) ? val(a, l) : val(b, l));
      break;
    case Op::Slct:
      FOR_LANES(m, l) {
        uint64_t cv = val(c, l);
        bool ge = in.t2 == Ty::F32 ? (as<float>(cv) >= 0.0f) : ((int32_t)cv >= 0);
        setr(d, l, ge ? val(a, l) : val(b, l));
      }
      break;

    case Op::Rcp: fun(in, m, [](double x) { return 1.0 / x; }); break;
    case Op::Sqrt: fun(in, m, [](double x) { return std::sqrt(x); }); break;
    case Op::Rsqrt: fun(in, m, [](double x) { return 1.0 / std::sqrt(x); }); break;
    case Op::Sin: fun(in, m, [](double x) { return std::sin(x); }); break;
    case Op::Cos: fun(in, m, [](double x) { return std::cos(x); }); break;
    case Op::Lg2: fun(in, m, [](double x) { return std::log2(x); }); break;
    case Op::Ex2: fun(in, m, [](double x) { return std::exp2(x); }); break;
    case Op::Tanh: fun(in, m, [](double x) { return std::tanh(x); }); break;
    case Op::Copysign:
      if (t == Ty::F64) FOR_LANES(m, l) setr(d, l, bits(std::copysign(as<double>(val(b, l)), as<double>(val(a, l)))));
      else FOR_LANES(m, l) setr(d, l, bits(std::copysign(as<float>(val(b, l)), as<float>(val(a, l)))));
      break;
    case Op::Testp:
      FOR_LANES(m, l) {
        double x = t == Ty::F64 ? as<double>(val(a, l)) : (double)as<float>(val(a, l));
        int cls = t == Ty::F64 ? std::fpclassify(x) : std::fpclassify(as<float>(val(a, l)));
        bool r;
        switch (in.sub) {
          case TP_FINITE: r = std::isfinite(x); break;
          case TP_INFINITE: r = std::isinf(x); break;
          case TP_NUMBER: r = !std::isnan(x); break;
          case TP_NAN: r = std::isnan(x); break;
          case TP_NORMAL: r = cls == FP_NORMAL; break;
          default: r = cls == FP_SUBNORMAL; break;
        }
        setr(d, l, r ? 1 : 0);
      }
      break;
    case Op::Dp4a:
    case Op::Dp2a: {
      bool as_ = ty_signed(in.t), bs_ = ty_signed(in.t2);
      FOR_LANES(m, l) {
        uint32_t x = (uint32_t)val(a, l), y = (uint32_t)val(b, l);
        int64_t acc = (int64_t)(int32_t)(uint32_t)val(c, l);
        if (!as_ && !bs_) acc = (int64_t)(uint32_t)val(c, l);
        if (in.op == Op::Dp4a) {
          for (int k = 0; k < 4; k++) {
            int64_t xa = as_ ? (int8_t)(x >> (8 * k)) : (uint8_t)(x >> (8 * k));
            int64_t yb = bs_ ? (int8_t)(y >> (8 * k)) : (uint8_t)(y >> (8 * k));
            acc += xa * yb;
          }
        } else {
          int base = (in.flags & F_HI) ? 2 : 0;
          for (int k = 0; k < 2; k++) {
            int64_t xa = as_ ? (int16_t)(x >> (16 * k)) : (uint16_t)(x >> (16 * k));
            int64_t yb = bs_ ? (int8_t)(y >> (8 * (base + k))) : (uint8_t)(y >> (8 * (base + k)));
            acc += xa * yb;
          }
        }
        setr(d, l, (uint32_t)acc);
      }
      break;
    }

    // ------------------------------------------------------------------
    case Op::Atom:
    case Op::Red: {
      bool ret = in.op == Op::Atom;
      const Operand& mo = ret ? a : d;
      const Operand& bo = ret ? b : a;
      const Operand& co = ret ? c : b;
      int es = std::max(ty_bytes(t), 2);
      FOR_LANES(m, l) {
        uint8_t* p = addr(mo, l, in.space, (uint32_t)es, 2);
        if (err) return;
        uint64_t old = atom_one(in, p, val(bo, l), in.sub == AT_CAS ? val(co, l) : 0);
        if (ret) setr(d, l, old);
      }
      break;
    }
    case Op::Membar:
      std::atomic_thread_fence(std::memory_order_seq_cst);
      break;
    case Op::CpAsync: {
      // cp.async [dst], [src], cp-size{, src-size}
      FOR_LANES(m, l) {
        uint32_t n = (uint32_t)val(b, l);
        uint32_t srcn = (in.nops > 3 && c.kind != OK::None) ? (uint32_t)val(c, l) : n;
        uint8_t* dst = addr(d, l, StateSpace::Shared, n, 1);
        // src-size nul (chargement masqué) : aucune lecture en mémoire globale
        uint8_t* src = srcn ? addr(a, l, StateSpace::Global, std::min(n, srcn)) : nullptr;
        if (err) return;
        if (src) memcpy(dst, src, std::min(n, srcn));
        if (srcn < n) memset(dst + srcn, 0, n - srcn);
      }
      break;
    }

    case Op::Shfl:
    case Op::Vote:
    case Op::Match:
    case Op::Redux:
    case Op::Elect:
    case Op::BarWarp:
    case Op::Ldmatrix:
    case Op::Mma:
      collective(in, grp, m, pc, unif);
      return;
    case Op::Activemask:
      FOR_LANES(m, l) setr(d, l, grp);
      break;

    // ------------------------------------------------------------------
    case Op::Bar: {
      if (in.sub == BAR_ARRIVE) {
        uint32_t id = m ? (uint32_t)val(a, (uint32_t)__builtin_ctz(m)) & 15 : 0;
        bar_arrive[id] += (uint32_t)__builtin_popcount(m);
        break;
      }
      if (!m) break;
      uint32_t run = F->lanes & ~(W->exit_m | W->bar_m | W->ww_m | W->ret_m);
      bool red = in.sub == BAR_RED_POPC || in.sub == BAR_RED_AND || in.sub == BAR_RED_OR;
      const Operand& ido = red ? a : d;
      const Operand& cnto = red ? b : a;
      FOR_LANES(m, l) {
        W->bar_id[l] = (uint8_t)(val(ido, l) & 15);
        W->bar_cnt[l] = (in.flags & F_NOCOUNT) || cnto.kind == OK::None ? 0 : (uint32_t)val(cnto, l);
        W->bar_pred[l] = red ? (pval(c, l) ? 1 : 0) : 0;
        W->bar_dst[l] = red && d.kind == OK::Reg ? (int32_t)(d.reg | ((uint32_t)in.sub << 24)) : -1;
        F->pc[l] = pc + 1;
      }
      W->bar_m |= m;
      if (unif) {
        if (m == run) F->upc = pc + 1;
        else { FOR_LANES(run & ~m, l) F->pc[l] = pc + 1; F->uniform = false; }
      } else {
        FOR_LANES(grp & ~m, l) F->pc[l] = pc + 1;
      }
      return;
    }

    case Op::Bra: {
      uint32_t taken = m, nt = grp & ~m;
      if (unif) {
        if (!nt) { F->upc = in.target; return; }
        if (!taken) { F->upc = pc + 1; return; }
        FOR_LANES(taken, l) F->pc[l] = in.target;
        FOR_LANES(nt, l) F->pc[l] = pc + 1;
        F->uniform = false;
      } else {
        FOR_LANES(taken, l) F->pc[l] = in.target;
        FOR_LANES(nt, l) F->pc[l] = pc + 1;
      }
      return;
    }
    case Op::Call:
      do_call(in, grp, m, pc, unif);
      return;
    case Op::Ret:
    case Op::Exit: {
      if (in.op == Op::Exit || W->frames.size() == 1) {
        W->exit_m |= m;
        live -= (uint32_t)__builtin_popcount(m);
      } else {
        W->ret_m |= m;
      }
      FOR_LANES(m, l) F->pc[l] = pc;
      if (grp & ~m) {
        if (unif) F->upc = pc + 1;
        else FOR_LANES(grp & ~m, l) F->pc[l] = pc + 1;
      }
      return;
    }
    case Op::Trap:
      if (m) {
        fail(LaunchStatus::Trap, "instruction trap exécutée par le " + thread_str((uint32_t)__builtin_ctz(m)));
        return;
      }
      break;
    case Op::Unsupported:
      if (m) {
        fail(LaunchStatus::Unsupported, format("instruction PTX non supportée par gpuemu : %s",
                                               in.target < M.strings.size() ? M.strings[in.target].c_str() : "?"));
        return;
      }
      break;
    default:
      if (m) {
        fail(LaunchStatus::Unsupported, "opération interne non gérée");
        return;
      }
  }
  // Avancement par défaut
  if (unif) F->upc = pc + 1;
  else FOR_LANES(grp, l) F->pc[l] = pc + 1;
}

// ===========================================================================
// Pool de threads
// ===========================================================================
class Pool {
 public:
  static Pool& get() {
    static Pool* p = new Pool();
    return *p;
  }
  int size() {
    ensure();
    return (int)threads_.size() + 1;
  }
  void set_size(int n) {
    std::lock_guard<std::mutex> lk(mu_);
    if (threads_.empty()) want_ = n;
  }
  // Exécute fn(id) sur tous les threads (id 0 = thread appelant) et attend.
  void run(int nthreads, const std::function<void(int)>& fn) {
    ensure();
    int helpers = std::min<int>(nthreads - 1, (int)threads_.size());
    if (helpers <= 0) {
      fn(0);
      return;
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      job_ = &fn;
      job_helpers_ = helpers;
      active_ = helpers;
      gen_++;
    }
    cv_.notify_all();
    fn(0);
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return active_ == 0; });
    job_ = nullptr;
  }

 private:
  void ensure() {
    std::lock_guard<std::mutex> lk(mu_);
    if (started_) return;
    started_ = true;
    int n = want_;
    if (n <= 0) n = (int)std::thread::hardware_concurrency();
    if (n <= 0) n = 4;
    for (int k = 1; k < n; k++) threads_.emplace_back([this, k] { loop(k); });
    for (auto& t : threads_) t.detach();
  }
  void loop(int id) {
    uint64_t seen = 0;
    while (true) {
      const std::function<void(int)>* job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        if (id > job_helpers_) continue;
        job = job_;
      }
      (*job)(id);
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--active_ == 0) done_cv_.notify_all();
      }
    }
  }
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  std::vector<std::thread> threads_;
  const std::function<void(int)>* job_ = nullptr;
  int job_helpers_ = 0;
  int active_ = 0;
  uint64_t gen_ = 0;
  bool started_ = false;
  int want_ = 0;
};

// ===========================================================================
// Gestion des fautes mémoire pendant l'exécution d'un noyau
// ===========================================================================
struct sigaction g_old_segv, g_old_bus;

// Contexte de la faute, copié dans le gestionnaire de signal (données simples uniquement)
struct FaultInfo {
  const Instr* in = nullptr;
  uintptr_t addr = 0;
  uint32_t ctaid[3] = {0, 0, 0}, tid[3] = {0, 0, 0};
  bool have_tid = false;
};
thread_local BlockExec* t_be = nullptr;
thread_local FaultInfo t_fault;

void fault_handler(int sig, siginfo_t* si, void* uc) {
  if (t_jmp && t_in_kernel) {
    FaultInfo& f = t_fault;
    f = FaultInfo();
    f.addr = (uintptr_t)si->si_addr;
    if (BlockExec* be = t_be) {
      f.in = be->cur;
      for (int k = 0; k < 3; k++) f.ctaid[k] = be->ctaid[k];
      if (be->W && be->cur_lane < 32) {
        for (int k = 0; k < 3; k++) f.tid[k] = be->W->tid[k][be->cur_lane];
        f.have_tid = true;
      }
    }
    siglongjmp(*t_jmp, sig);
  }
  struct sigaction& old = sig == SIGSEGV ? g_old_segv : g_old_bus;
  if (old.sa_flags & SA_SIGINFO) {
    if (old.sa_sigaction) { old.sa_sigaction(sig, si, uc); return; }
  } else if (old.sa_handler != SIG_DFL && old.sa_handler != SIG_IGN && old.sa_handler) {
    old.sa_handler(sig);
    return;
  }
  // Comportement par défaut : restaure et laisse l'instruction fautive se réexécuter
  sigaction(sig, &old, nullptr);
}

void install_fault_handler() {
  static std::once_flag once;
  std::call_once(once, [] {
    if (env_long("GPUEMU_NO_SEGV_HANDLER", 0)) return;
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = fault_handler;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &g_old_segv);
    sigaction(SIGBUS, &sa, &g_old_bus);
  });
}

std::atomic<uint64_t> g_kernels{0}, g_winstr{0}, g_tinstr{0};
std::mutex g_launch_mu;

void worker_body(LaunchState& ls, int id) {
  static thread_local WorkerCtx* wc = new WorkerCtx();
  sigjmp_buf jb;
  t_jmp = &jb;
  volatile uint64_t wi = 0, ti = 0;
  while (!ls.failed.load(std::memory_order_relaxed)) {
    uint64_t blk = ls.next.fetch_add(1);
    if (blk >= ls.nblocks) break;
    if (sigsetjmp(jb, 0) != 0) {
      t_in_kernel = 0;
      t_be = nullptr;
      const FaultInfo& f = t_fault;
      std::string thr = f.have_tid ? format(", thread [%u,%u,%u]", f.tid[0], f.tid[1], f.tid[2]) : "";
      std::string where = f.in ? ", " + instr_where(*ls.k->mod, *f.in) : "";
      ls.fail(LaunchStatus::IllegalAddress,
              format("accès mémoire illégal à l'adresse 0x%llx (noyau %s, bloc [%u,%u,%u]%s%s)%s", (unsigned long long)f.addr,
                     demangle(ls.k->fn->name).c_str(), f.ctaid[0], f.ctaid[1], f.ctaid[2], thr.c_str(), where.c_str(),
                     memcheck_enabled() ? "" : " ; relancez avec GPUEMU_MEMCHECK=1 pour un diagnostic détaillé"));
      // Le contexte du thread est peut-être incohérent : on repart d'un contexte neuf
      wc = new WorkerCtx();
      break;
    }
    BlockExec be(ls, *wc, id);
    t_be = &be;
    t_in_kernel = 1;
    be.run(blk);
    t_in_kernel = 0;
    t_be = nullptr;
    wi = wi + be.icount;
    ti = ti + be.tcount;
  }
  t_jmp = nullptr;
  ls.winstr += wi;
  ls.tinstr += ti;
}

}  // namespace

// ===========================================================================
// API publique
// ===========================================================================
std::shared_ptr<Module> load_ptx(const std::string& ptx_text, std::string* err) {
  std::string dump = env_str("GPUEMU_PTX_DUMP");
  if (!dump.empty()) {
    static std::atomic<int> n{0};
    std::string path = format("%s/gpuemu_%d_%d.ptx", dump.c_str(), (int)getpid(), n++);
    write_file(path, ptx_text);
  }
  std::string e;
  auto m = parse_module(ptx_text, &e);
  if (!m) {
    if (err) *err = "PTX invalide : " + e;
    return nullptr;
  }
  GE_DEBUG("ptx", "module chargé : %zu fonctions, %zu noyaux (PTX %d.%d, %s)", m->funcs.size(), m->kernels.size(),
           m->version_major, m->version_minor, m->target.c_str());
  return m;
}

const Kernel* module_get_kernel(const Module& m, const std::string& name) {
  auto it = m.kernel_map.find(name);
  return it == m.kernel_map.end() ? nullptr : it->second;
}

std::vector<std::string> module_kernel_names(const Module& m) {
  std::vector<std::string> r;
  for (auto& k : m.kernels) r.push_back(k->desc.name);
  return r;
}

bool module_get_global(const Module& m, const std::string& name, void** ptr, size_t* size) {
  auto it = m.global_syms.find(name);
  if (it == m.global_syms.end()) return false;
  const Symbol& s = m.syms[it->second];
  if (s.kind != SymKind::GlobalVar && s.kind != SymKind::ConstVar) return false;
  if (ptr) *ptr = s.host;
  if (size) *size = s.size;
  return true;
}

const KernelDesc& kernel_desc(const Kernel& k) { return k.desc; }
const Module& kernel_module(const Kernel& k) { return *k.mod; }

std::vector<uint8_t> pack_params(const KernelDesc& d, void* const* args) {
  std::vector<uint8_t> buf(std::max<uint32_t>(d.param_bytes, 1), 0);
  for (size_t i = 0; i < d.params.size(); i++) {
    const ParamDesc& p = d.params[i];
    if (args && args[i]) memcpy(buf.data() + p.offset, args[i], p.size);
  }
  return buf;
}

void set_worker_threads(int n) { Pool::get().set_size(n); }
int worker_threads() { return Pool::get().size(); }

EngineStats stats() {
  EngineStats s;
  s.kernels = g_kernels.load();
  s.warp_instructions = g_winstr.load();
  s.thread_instructions = g_tinstr.load();
  return s;
}

LaunchResult launch(const Kernel& k, const LaunchConfig& cfg) {
  LaunchResult res;
  uint64_t nthreads = (uint64_t)cfg.block.x * cfg.block.y * cfg.block.z;
  uint64_t nblocks = (uint64_t)cfg.grid.x * cfg.grid.y * cfg.grid.z;
  if (nthreads == 0 || nblocks == 0) {
    res.status = LaunchStatus::InvalidConfig;
    res.message = "dimensions de grille ou de bloc nulles";
    return res;
  }
  if (nthreads > 1024) {
    res.status = LaunchStatus::InvalidConfig;
    res.message = format("trop de threads par bloc (%llu > 1024)", (unsigned long long)nthreads);
    return res;
  }
  if (k.desc.max_threads && nthreads > k.desc.max_threads) {
    res.status = LaunchStatus::InvalidConfig;
    res.message = format("le noyau limite les blocs à %u threads (.maxntid/.reqntid)", k.desc.max_threads);
    return res;
  }
  if (k.desc.param_bytes && !cfg.params) {
    res.status = LaunchStatus::InvalidConfig;
    res.message = "paramètres du noyau manquants";
    return res;
  }
  install_fault_handler();
  {
    static std::once_flag once;
    std::call_once(once, [] {
      long n = env_long("GPUEMU_THREADS", 0);
      if (n > 0) set_worker_threads((int)n);
    });
  }

  std::lock_guard<std::mutex> lk(g_launch_mu);
  LaunchState ls;
  ls.k = &k;
  ls.cfg = &cfg;
  ls.nblocks = nblocks;
  ls.dyn_off = k.desc.dynamic_shared_offset;
  ls.shared_total = k.desc.dynamic_shared_offset + cfg.dynamic_shared_bytes;
  if (cfg.dynamic_shared_bytes == 0) ls.shared_total = std::max(k.desc.static_shared_bytes, k.desc.dynamic_shared_offset);
  ls.local_stack = std::max<uint32_t>(16, (k.local_stack + 15) / 16 * 16);
  ls.t0_clock = __rdtsc();

  int nt = (int)std::min<uint64_t>((uint64_t)Pool::get().size(), nblocks);
  Pool::get().run(nt, [&](int id) { worker_body(ls, id); });

  g_kernels++;
  g_winstr += ls.winstr.load();
  g_tinstr += ls.tinstr.load();
  if (int n = ls.race_hazards.load(); n > 0)
    fprintf(stderr, "========= gpuemu racecheck : %d accès en conflit (%zu paire(s) d'instructions) dans le noyau %s\n", n,
            ls.race_seen.size(), demangle(k.fn->name).c_str());
  if (int n = ls.mc_reports.load(); n > 0 && memcheck_enabled())
    fprintf(stderr, "========= gpuemu memcheck : %d accès invalide(s) détecté(s) dans le noyau %s ; lancement interrompu\n", n,
            demangle(k.fn->name).c_str());
  if (ls.failed.load()) {
    res.status = ls.status;
    res.message = ls.msg;
    GE_DEBUG("ptx", "échec du noyau : %s", ls.msg.c_str());
  }
  return res;
}

}  // namespace gpuemu::ptx
