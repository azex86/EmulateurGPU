// gpuemu — exécution des opérateurs PyTorch « cuda » avec les noyaux CPU.
//
// Les wheels PyTorch ne contiennent que du code machine NVIDIA (SASS), que
// gpuemu ne sait pas exécuter. Comme la mémoire « device » émulée est de la
// mémoire hôte, on peut exécuter chaque opérateur ATen destiné au dispatch CUDA
// avec son implémentation CPU, directement sur les mêmes octets :
//   1. les tenseurs CUDA arguments sont réinterprétés en tenseurs CPU (alias
//      sans copie de la même mémoire) ;
//   2. l'opérateur est rappelé sur la clé de dispatch CPU ;
//   3. les résultats sont rendus sous forme de tenseurs CUDA (alias des entrées
//      pour les opérations en place, sinon nouvelle allocation via l'allocateur
//      CUDA — donc cudaMalloc émulé — et copie).
// Tout le reste reste réellement CUDA : contextes, flux, événements, allocateur,
// mémoire visible dans nvidia-smi, noyaux personnalisés (PTX) exécutés par le
// moteur gpuemu.
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/op_registration/op_registration.h>
#include <c10/core/CPUAllocator.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/library.h>

#include <dlfcn.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

std::atomic<uint64_t> g_calls{0};
bool g_verbose = false;
std::mutex g_mu;
std::unordered_map<std::string, uint64_t> g_stats;

// --- Alias CPU d'un tenseur CUDA (même mémoire, pas de copie) ----------------
struct Alias {
  at::Tensor cuda;  // tenseur d'origine
  at::Tensor cpu;   // alias CPU
};

at::Tensor cpu_alias(const at::Tensor& t) {
  const at::Storage& st = t.storage();
  // Le contexte garde le stockage CUDA vivant tant que l'alias existe
  auto* keep = new c10::Storage(st);
  void* base = const_cast<void*>(st.data());
  at::DataPtr dp(base, keep, [](void* ctx) { delete static_cast<c10::Storage*>(ctx); }, at::Device(at::kCPU));
  // Stockage redimensionnable : un noyau CPU peut redimensionner une sortie « out= » ;
  // la réallocation se fait alors en mémoire CPU et est recopiée vers le tenseur CUDA après l'appel.
  c10::Storage cst(c10::Storage::use_byte_size_t(), st.nbytes(), std::move(dp), c10::GetCPUAllocator(), true);
  auto opts = at::TensorOptions().dtype(t.dtype()).device(at::kCPU);
  at::Tensor r = at::empty({0}, opts);
  r.set_(cst, t.storage_offset(), t.sizes(), t.strides());
  return r;
}

bool is_cuda_tensor(const c10::IValue& v) { return v.isTensor() && v.toTensor().defined() && v.toTensor().is_cuda(); }

// Générateurs CPU associés aux générateurs CUDA. Le générateur CUDA n'étant jamais
// utilisé directement, on fait avancer son offset Philox à chaque tirage : une
// réinitialisation (manual_seed) le remet à zéro, ce qui permet de la détecter.
struct GenMap {
  at::Generator cpu;
  uint64_t seed = 0;
  uint64_t offset = 0;
};
std::unordered_map<const void*, GenMap> g_gens;

at::Generator cpu_gen_for(at::Generator g) {
  std::lock_guard<std::mutex> lk(g_mu);
  std::lock_guard<std::mutex> glk(g.mutex());
  const void* key = g.unsafeGetGeneratorImpl();
  uint64_t seed = g.current_seed();
  uint64_t off = 0;
  try { off = g.get_offset(); } catch (...) {}
  GenMap& m = g_gens[key];
  if (!m.cpu.defined() || m.seed != seed || off < m.offset) {
    m.cpu = at::make_generator<at::CPUGeneratorImpl>(seed);
    m.seed = seed;
  }
  m.offset = off + 4;
  try { g.set_offset(m.offset); } catch (...) {}
  return m.cpu;
}

// Opérateur aléatoire sans argument générateur (ex. native_dropout) : le noyau CPU tire dans le
// générateur CPU par défaut. On y place temporairement l'état du générateur CPU associé au
// générateur CUDA par défaut, pour que torch.cuda.manual_seed rende ces tirages reproductibles.
struct DefaultCpuGenSwap {
  at::Generator mapped;
  at::Tensor saved;
  void begin(at::Generator m) {
    mapped = std::move(m);
    at::Generator def = at::detail::getDefaultCPUGenerator();
    std::lock_guard<std::mutex> lk(def.mutex());
    std::lock_guard<std::mutex> lk2(mapped.mutex());
    saved = def.get_state();
    def.set_state(mapped.get_state());
  }
  ~DefaultCpuGenSwap() {
    if (!mapped.defined()) return;
    at::Generator def = at::detail::getDefaultCPUGenerator();
    std::lock_guard<std::mutex> lk(def.mutex());
    std::lock_guard<std::mutex> lk2(mapped.mutex());
    mapped.set_state(def.get_state());
    def.set_state(saved);
  }
};

bool is_generator_arg(const c10::Argument& a) {
  auto t = a.type();
  if (t->kind() == c10::TypeKind::OptionalType) t = t->castRaw<c10::OptionalType>()->getElementType();
  return t->kind() == c10::TypeKind::GeneratorType;
}

struct Converter {
  std::vector<Alias> aliases;
  std::vector<const void*> cpu_inputs;  // tenseurs CPU passés tels quels (ne pas convertir au retour)
  c10::Device dev = c10::Device(c10::kCUDA, 0);
  bool have_dev = false;

  void note_dev(const at::Tensor& t) {
    if (!have_dev) {
      dev = t.device();
      have_dev = true;
    }
  }

  at::Tensor to_cpu(const at::Tensor& t) {
    if (t.defined() && t.device().is_cpu()) cpu_inputs.push_back(t.unsafeGetTensorImpl());
    if (!t.defined() || !t.is_cuda()) return t;
    note_dev(t);
    for (auto& a : aliases)
      if (a.cuda.unsafeGetTensorImpl() == t.unsafeGetTensorImpl()) return a.cpu;
    Alias a{t, cpu_alias(t)};
    aliases.push_back(a);
    return a.cpu;
  }

  c10::IValue arg_to_cpu(const c10::IValue& v) {
    if (v.isTensor()) return to_cpu(v.toTensor());
    if (v.isTensorList()) {
      auto l = v.toTensorList();
      c10::List<at::Tensor> out;
      out.reserve(l.size());
      for (const at::Tensor& t : l) out.push_back(to_cpu(t));
      return out;
    }
    if (v.isList()) {
      auto l = v.toList();
      bool any = false;
      for (const c10::IValue& e : l)
        if (e.isTensor() || e.isNone()) any = any || e.isTensor();
      if (!any) return v;
      // Liste de tenseurs optionnels (indexation)
      c10::List<std::optional<at::Tensor>> out;
      for (const c10::IValue& e : l) out.push_back(e.isTensor() ? std::optional<at::Tensor>(to_cpu(e.toTensor())) : std::nullopt);
      return out;
    }
    if (v.isDevice() && v.toDevice().is_cuda()) {
      if (!have_dev) {
        dev = v.toDevice();
        have_dev = true;
      }
      return c10::Device(c10::kCPU);
    }
    if (v.isGenerator()) {
      at::Generator g = v.toGenerator();
      if (g.defined() && g.device().is_cuda()) {
        if (!have_dev) { dev = g.device(); have_dev = true; }
        return cpu_gen_for(g);
      }
    }
    return v;
  }

  // Répercute sur les tenseurs CUDA d'origine les redimensionnements faits par le noyau CPU
  void sync_back() {
    for (auto& a : aliases) {
      const at::Tensor& c = a.cpu;
      at::Tensor& g = a.cuda;
      bool realloc = c.storage().data() != g.storage().data();
      bool meta = c.sizes() != g.sizes() || c.strides() != g.strides() || c.storage_offset() != g.storage_offset();
      if (!realloc && !meta) continue;
      if (realloc) {
        // Nouvelle mémoire CPU : on agrandit le stockage CUDA puis on recopie
        size_t need = c.storage().nbytes();
        at::Tensor flat = at::empty({(int64_t)need}, g.options().dtype(at::kByte));
        g.set_(flat.storage(), c.storage_offset(), c.sizes(), c.strides());
        if (need) std::memcpy(g.storage().mutable_data(), c.storage().data(), need);
        a.cpu = cpu_alias(g);
      } else {
        g.as_strided_(c.sizes(), c.strides(), c.storage_offset());
      }
    }
  }

  // Résultat CPU -> tenseur CUDA
  at::Tensor to_cuda(const at::Tensor& r) {
    if (!r.defined() || r.is_cuda() || !r.device().is_cpu()) return r;
    for (const void* p : cpu_inputs)
      if (p == r.unsafeGetTensorImpl()) return r;
    for (auto& a : aliases)
      if (a.cpu.unsafeGetTensorImpl() == r.unsafeGetTensorImpl()) return a.cuda;  // en place
    // Vue d'une entrée (même stockage) : vue CUDA équivalente
    for (auto& a : aliases) {
      if (r.storage().data() == a.cpu.storage().data() && r.storage().nbytes() == a.cpu.storage().nbytes()) {
        at::Tensor v = at::empty({0}, a.cuda.options().dtype(r.dtype()));
        v.set_(a.cuda.storage(), r.storage_offset(), r.sizes(), r.strides());
        return v;
      }
    }
    at::Tensor out = at::empty_strided(r.sizes(), r.strides(), r.options().device(dev));
    if (r.numel() > 0) {
      if (r.is_non_overlapping_and_dense()) {
        size_t n = r.storage().nbytes() - (size_t)r.storage_offset() * r.element_size();
        size_t need = (size_t)r.numel() * r.element_size();
        (void)n;
        std::memcpy(out.data_ptr(), r.data_ptr(), need);
      } else {
        cpu_alias(out).copy_(r);
      }
    }
    return out;
  }

  c10::IValue ret_to_cuda(const c10::IValue& v) {
    if (v.isTensor()) return to_cuda(v.toTensor());
    if (v.isTensorList()) {
      c10::List<at::Tensor> out;
      for (const at::Tensor& t : v.toTensorList()) out.push_back(to_cuda(t));
      return out;
    }
    if (v.isTuple()) {
      auto tup = v.toTuple();
      std::vector<c10::IValue> el;
      for (const auto& e : tup->elements()) el.push_back(ret_to_cuda(e));
      return c10::ivalue::Tuple::create(std::move(el));
    }
    return v;
  }
};

// --- Opérateurs sans implémentation CPU dans ATen : versions CPU de gpuemu ------
// Cellule LSTM fusionnée. workspace = portes activées [i, f, g, o] (N x 4H).
std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_cell_cpu(const at::Tensor& ig, const at::Tensor& hg,
                                                             const at::Tensor& cx, const std::optional<at::Tensor>& ib,
                                                             const std::optional<at::Tensor>& hb) {
  at::Tensor gates = ig + hg;
  if (ib && ib->defined()) gates = gates + *ib;
  if (hb && hb->defined()) gates = gates + *hb;
  auto ch = gates.chunk(4, 1);
  at::Tensor i = ch[0].sigmoid(), f = ch[1].sigmoid(), g = ch[2].tanh(), o = ch[3].sigmoid();
  at::Tensor cy = f * cx + i * g;
  at::Tensor hy = o * cy.tanh();
  return {hy, cy, at::cat({i, f, g, o}, 1)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_cell_bwd_cpu(const std::optional<at::Tensor>& ghy,
                                                                 const std::optional<at::Tensor>& gcy, const at::Tensor& cx,
                                                                 const at::Tensor& cy, const at::Tensor& ws, bool has_bias) {
  auto ch = ws.chunk(4, 1);
  at::Tensor i = ch[0], f = ch[1], g = ch[2], o = ch[3];
  at::Tensor tcy = cy.tanh();
  at::Tensor gh = ghy && ghy->defined() ? *ghy : at::zeros_like(cy);
  at::Tensor gc = gcy && gcy->defined() ? *gcy : at::zeros_like(cy);
  at::Tensor dcy = gc + gh * o * (1 - tcy * tcy);
  at::Tensor di = dcy * g * i * (1 - i);
  at::Tensor df = dcy * cx * f * (1 - f);
  at::Tensor dg = dcy * i * (1 - g * g);
  at::Tensor dob = gh * tcy * o * (1 - o);
  at::Tensor dgates = at::cat({di, df, dg, dob}, 1);
  at::Tensor dcx = dcy * f;
  at::Tensor db = has_bias ? dgates.sum(0) : at::Tensor();
  return {dgates, dcx, db};
}

// Cellule GRU fusionnée. workspace = [r, z, n, hx, h_n] (N x 5H).
std::tuple<at::Tensor, at::Tensor> gru_cell_cpu(const at::Tensor& ig, const at::Tensor& hg, const at::Tensor& hx,
                                                const std::optional<at::Tensor>& ib, const std::optional<at::Tensor>& hb) {
  at::Tensor a = ig, b = hg;
  if (ib && ib->defined()) a = a + *ib;
  if (hb && hb->defined()) b = b + *hb;
  auto ia = a.chunk(3, 1), hb3 = b.chunk(3, 1);
  at::Tensor r = (ia[0] + hb3[0]).sigmoid(), z = (ia[1] + hb3[1]).sigmoid();
  at::Tensor n = (ia[2] + r * hb3[2]).tanh();
  at::Tensor hy = n + z * (hx - n);
  return {hy, at::cat({r, z, n, hx, hb3[2]}, 1)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gru_cell_bwd_cpu(const at::Tensor& ghy,
                                                                                       const at::Tensor& ws, bool has_bias) {
  auto ch = ws.chunk(5, 1);
  at::Tensor r = ch[0], z = ch[1], n = ch[2], hx = ch[3], hn = ch[4];
  at::Tensor dhx = ghy * z;
  at::Tensor dn = ghy * (1 - z) * (1 - n * n);
  at::Tensor dz = ghy * (hx - n) * z * (1 - z);
  at::Tensor dr = dn * hn * r * (1 - r);
  at::Tensor dig = at::cat({dr, dz, dn}, 1);
  at::Tensor dhg = at::cat({dr, dz, dn * r}, 1);
  at::Tensor dib = has_bias ? dig.sum(0) : at::Tensor();
  at::Tensor dhb = has_bias ? dhg.sum(0) : at::Tensor();
  return {dig, dhg, dhx, dib, dhb};
}

// Exécute un opérateur sans noyau CPU dans ATen (pile déjà convertie). Renvoie false si inconnu.
bool run_custom_cpu(const std::string& name, torch::jit::Stack* stack, size_t nargs) {
  auto a = [&](size_t k) -> c10::IValue& { return *(stack->end() - (long)nargs + (long)k); };
  auto opt = [&](size_t k) -> std::optional<at::Tensor> { return a(k).isNone() ? std::nullopt : std::optional<at::Tensor>(a(k).toTensor()); };
  if (name == "aten::_thnn_fused_lstm_cell") {
    auto r = lstm_cell_cpu(a(0).toTensor(), a(1).toTensor(), a(2).toTensor(), opt(3), opt(4));
    torch::jit::drop(*stack, nargs);
    stack->emplace_back(std::get<0>(r)); stack->emplace_back(std::get<1>(r)); stack->emplace_back(std::get<2>(r));
    return true;
  }
  if (name == "aten::_thnn_fused_lstm_cell_backward_impl") {
    auto r = lstm_cell_bwd_cpu(opt(0), opt(1), a(2).toTensor(), a(3).toTensor(), a(4).toTensor(), a(5).toBool());
    torch::jit::drop(*stack, nargs);
    stack->emplace_back(std::get<0>(r)); stack->emplace_back(std::get<1>(r)); stack->emplace_back(std::get<2>(r));
    return true;
  }
  if (name == "aten::_thnn_fused_gru_cell") {
    auto r = gru_cell_cpu(a(0).toTensor(), a(1).toTensor(), a(2).toTensor(), opt(3), opt(4));
    torch::jit::drop(*stack, nargs);
    stack->emplace_back(std::get<0>(r)); stack->emplace_back(std::get<1>(r));
    return true;
  }
  if (name == "aten::_thnn_fused_gru_cell_backward") {
    auto r = gru_cell_bwd_cpu(a(0).toTensor(), a(1).toTensor(), a(2).toBool());
    torch::jit::drop(*stack, nargs);
    stack->emplace_back(std::get<0>(r)); stack->emplace_back(std::get<1>(r)); stack->emplace_back(std::get<2>(r));
    stack->emplace_back(std::get<3>(r)); stack->emplace_back(std::get<4>(r));
    return true;
  }
  return false;
}

// Résultat CPU déjà écrit dans un argument (opération en place, out=, vue d'une entrée) ?
bool is_input_alias(const Converter& cv, const at::Tensor& r) {
  for (const void* p : cv.cpu_inputs)
    if (p == r.unsafeGetTensorImpl()) return true;
  for (const auto& a : cv.aliases)
    if (a.cpu.unsafeGetTensorImpl() == r.unsafeGetTensorImpl() || (r.defined() && r.storage().data() == a.cpu.storage().data()))
      return true;
  return false;
}

// Rejeu d'un graphe : recopie d'un résultat CPU dans le tenseur CUDA obtenu pendant la capture
void copy_result(const c10::OperatorHandle& op, const Converter& cv, const c10::IValue& r, const c10::IValue& o) {
  if (r.isTensor() && o.isTensor()) {
    const at::Tensor& rt = r.toTensor();
    const at::Tensor& ot = o.toTensor();
    if (!rt.defined() || !ot.defined() || is_input_alias(cv, rt)) return;
    TORCH_CHECK(rt.sizes() == ot.sizes(), "gpuemu : rejeu d'un graphe CUDA : la forme du résultat de ", op.schema().name(),
                " a changé (", rt.sizes(), " au lieu de ", ot.sizes(), ")");
    if (ot.numel()) cpu_alias(ot).copy_(rt);
  } else if (r.isTensorList() && o.isTensorList()) {
    auto rl = r.toTensorList();
    auto ol = o.toTensorList();
    for (size_t i = 0; i < rl.size() && i < ol.size(); i++) copy_result(op, cv, rl.get(i), ol.get(i));
  } else if (r.isTuple() && o.isTuple()) {
    const auto& re = r.toTupleRef().elements();
    const auto& oe = o.toTupleRef().elements();
    for (size_t i = 0; i < re.size() && i < oe.size(); i++) copy_result(op, cv, re[i], oe[i]);
  }
}

// Exécute l'opérateur avec son noyau CPU sur la mémoire des tenseurs CUDA de la pile.
// outs != nullptr (rejeu d'un graphe CUDA) : les résultats sont recopiés dans ces tenseurs.
void execute_cpu(const c10::OperatorHandle& op, torch::jit::Stack* stack, const std::vector<c10::IValue>* outs) {
  const auto& schema = op.schema();
  size_t nargs = schema.arguments().size();
  Converter cv;
  auto args_begin = stack->end() - (long)nargs;
  for (auto it = args_begin; it != stack->end(); ++it) *it = cv.arg_to_cpu(*it);
  // Tirage aléatoire sans générateur explicite : générateur CUDA par défaut de l'appareil
  bool has_gen = false;
  for (size_t i = 0; i < nargs; i++) {
    if (!is_generator_arg(schema.arguments()[i])) continue;
    has_gen = true;
    c10::IValue& v = *(args_begin + (long)i);
    if (v.isNone()) v = cpu_gen_for(at::globalContext().defaultGenerator(cv.dev));
  }
  DefaultCpuGenSwap gen_swap;
  if (!has_gen && op.hasTag(at::Tag::nondeterministic_seeded))
    gen_swap.begin(cpu_gen_for(at::globalContext().defaultGenerator(cv.dev)));
  if (g_verbose) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_stats[schema.operator_name().name + (schema.overload_name().empty() ? "" : "." + schema.overload_name())]++;
  }
  try {
    if (!op.hasKernelForDispatchKey(c10::DispatchKey::CPU) && !op.hasKernelForDispatchKey(c10::DispatchKey::CompositeExplicitAutograd) &&
        run_custom_cpu(schema.operator_name().name, stack, nargs)) {
      // implémentation gpuemu
    } else {
      op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::CPU), stack);
    }
  } catch (const c10::Error& e) {
    std::string msg = e.what_without_backtrace();
    if (msg.find("CPU") != std::string::npos && msg.find("not") != std::string::npos)
      TORCH_CHECK(false, "gpuemu : l'opérateur ", schema.operator_name().name,
                  " n'a pas d'implémentation CPU utilisable pour l'émulation CUDA : ", msg);
    throw;
  }
  cv.sync_back();
  size_t nret = schema.returns().size();
  if (outs) {
    for (size_t i = 0; i < nret && i < outs->size(); i++) copy_result(op, cv, *(stack->end() - (long)nret + (long)i), (*outs)[i]);
    torch::jit::drop(*stack, nret);
    return;
  }
  for (auto it = stack->end() - (long)nret; it != stack->end(); ++it) *it = cv.ret_to_cuda(*it);
}

// ---------------------------------------------------------------------------
// Capture de graphes CUDA (torch.cuda.graph, torch.compile mode="reduce-overhead")
//
// Pendant une capture, l'opérateur n'est pas exécuté (comme sur un vrai GPU, où la capture
// n'exécute rien) : la forme des résultats est obtenue avec la clé Meta, les résultats
// sont alloués dans le pool du graphe, et un nœud hôte est enregistré dans le graphe :
// à chaque rejeu, il exécute le noyau CPU et écrit les résultats dans ces tenseurs.
// ---------------------------------------------------------------------------
struct DriverHooks {
  int (*active)() = nullptr;
  int (*is_capturing)(void*, int*) = nullptr;
  int (*enqueue)(void*, void (*)(void*), void*, void (*)(void*)) = nullptr;
};
const DriverHooks& hooks() {
  static const DriverHooks h = [] {
    DriverHooks d;
    d.active = (int (*)())dlsym(RTLD_DEFAULT, "gpuemu_capture_active");
    d.is_capturing = (int (*)(void*, int*))dlsym(RTLD_DEFAULT, "cuStreamIsCapturing");
    d.enqueue = (int (*)(void*, void (*)(void*), void*, void (*)(void*)))dlsym(RTLD_DEFAULT, "gpuemu_enqueue");
    if (!d.active || !d.is_capturing || !d.enqueue) d = DriverHooks();
    return d;
  }();
  return h;
}

// Flux courant s'il est en cours de capture (nullptr sinon)
void* capturing_stream(const torch::jit::Stack* stack, size_t nargs) {
  const DriverHooks& h = hooks();
  if (!h.active || h.active() == 0) return nullptr;
  std::optional<c10::Device> dev;
  for (auto it = stack->end() - (long)nargs; it != stack->end() && !dev; ++it) {
    if (is_cuda_tensor(*it)) dev = it->toTensor().device();
    else if (it->isTensorList())
      for (const at::Tensor& t : it->toTensorList())
        if (t.defined() && t.is_cuda()) { dev = t.device(); break; }
  }
  c10::impl::VirtualGuardImpl impl(c10::DeviceType::CUDA);
  if (!dev) dev = impl.getDevice();
  void* s = impl.getStream(*dev).native_handle();
  int st = 0;
  return (h.is_capturing(s, &st) == 0 && st == 1) ? s : nullptr;
}

c10::IValue to_meta(const c10::IValue& v, std::vector<std::pair<at::Tensor, at::Tensor>>& map) {
  auto conv = [&](const at::Tensor& t) -> at::Tensor {
    if (!t.defined()) return t;
    for (auto& m : map)
      if (m.first.unsafeGetTensorImpl() == t.unsafeGetTensorImpl()) return m.second;
    at::Tensor mt = at::empty_strided(t.sizes(), t.strides(), t.options().device(at::kMeta));
    map.push_back({t, mt});
    return mt;
  };
  if (v.isTensor()) return conv(v.toTensor());
  if (v.isTensorList()) {
    c10::List<at::Tensor> out;
    for (const at::Tensor& t : v.toTensorList()) out.push_back(conv(t));
    return out;
  }
  if (v.isList()) {
    auto l = v.toList();
    bool any = false;
    for (const c10::IValue& e : l) any = any || e.isTensor();
    if (!any) return v;
    c10::List<std::optional<at::Tensor>> out;
    for (const c10::IValue& e : l) out.push_back(e.isTensor() ? std::optional<at::Tensor>(conv(e.toTensor())) : std::nullopt);
    return out;
  }
  if (v.isDevice() && v.toDevice().is_cuda()) return c10::Device(at::kMeta);
  return v;
}

c10::IValue meta_to_cuda(const c10::IValue& v, const std::vector<std::pair<at::Tensor, at::Tensor>>& map, c10::Device dev) {
  if (v.isTensor()) {
    const at::Tensor& m = v.toTensor();
    if (!m.defined()) return v;
    for (auto& p : map) {
      if (p.second.unsafeGetTensorImpl() != m.unsafeGetTensorImpl()) continue;
      at::Tensor orig = p.first;  // en place / out= : l'argument lui-même (redimensionné si besoin)
      if (orig.sizes() != m.sizes()) orig.resize_(m.sizes());
      return orig;
    }
    return at::empty_strided(m.sizes(), m.strides(), m.options().device(dev));
  }
  if (v.isTensorList()) {
    c10::List<at::Tensor> out;
    for (const at::Tensor& t : v.toTensorList()) out.push_back(meta_to_cuda(t, map, dev).toTensor());
    return out;
  }
  if (v.isTuple()) {
    std::vector<c10::IValue> el;
    for (const auto& e : v.toTupleRef().elements()) el.push_back(meta_to_cuda(e, map, dev));
    return c10::ivalue::Tuple::create(std::move(el));
  }
  return v;
}

// Référence non propriétaire à la mémoire d'un tenseur CUDA : comme un nœud noyau d'un vrai
// graphe, l'enregistrement ne garde que l'adresse (la mémoire appartient au pool du graphe).
// Garder le tenseur lui-même maintiendrait vivants les intermédiaires de la capture.
c10::IValue weak(const c10::IValue& v) {
  auto wt = [](const at::Tensor& t) -> at::Tensor {
    if (!t.defined() || !t.is_cuda() || t.numel() == 0) return t;
    return at::for_blob(t.data_ptr(), t.sizes()).strides(t.strides()).options(t.options()).target_device(t.device()).make_tensor();
  };
  if (v.isTensor()) return wt(v.toTensor());
  if (v.isTensorList()) {
    c10::List<at::Tensor> out;
    for (const at::Tensor& t : v.toTensorList()) out.push_back(wt(t));
    return out;
  }
  if (v.isList()) {
    auto l = v.toList();
    bool any = false;
    for (const c10::IValue& e : l) any = any || e.isTensor();
    if (!any) return v;
    c10::List<std::optional<at::Tensor>> out;
    for (const c10::IValue& e : l) out.push_back(e.isTensor() ? std::optional<at::Tensor>(wt(e.toTensor())) : std::nullopt);
    return out;
  }
  if (v.isTuple()) {
    std::vector<c10::IValue> el;
    for (const auto& e : v.toTupleRef().elements()) el.push_back(weak(e));
    return c10::ivalue::Tuple::create(std::move(el));
  }
  return v;
}

struct ReplayOp {
  c10::OperatorHandle op;
  std::vector<c10::IValue> args;  // arguments (tenseurs CUDA) tels qu'à la capture
  std::vector<c10::IValue> outs;  // résultats CUDA rendus pendant la capture
};

void replay_op(void* p) {
  auto* r = (ReplayOp*)p;
  torch::jit::Stack stack(r->args.begin(), r->args.end());
  execute_cpu(r->op, &stack, &r->outs);
}

void capture_op(const c10::OperatorHandle& op, torch::jit::Stack* stack, void* stream) {
  const auto& schema = op.schema();
  size_t nargs = schema.arguments().size(), nret = schema.returns().size();
  auto* rec = new ReplayOp{op, std::vector<c10::IValue>(stack->end() - (long)nargs, stack->end()), {}};
  c10::Device dev(c10::kCUDA, 0);
  {
    c10::impl::VirtualGuardImpl impl(c10::DeviceType::CUDA);
    dev = impl.getDevice();
  }
  for (auto& a : rec->args)
    if (is_cuda_tensor(a)) { dev = a.toTensor().device(); break; }
  bool done = false;
  try {
    // Forme des résultats sans exécution (clé Meta)
    std::vector<std::pair<at::Tensor, at::Tensor>> map;
    torch::jit::Stack ms;
    for (auto& a : rec->args) ms.push_back(to_meta(a, map));
    op.redispatchBoxed(c10::DispatchKeySet(c10::DispatchKey::Meta), &ms);
    torch::jit::drop(*stack, nargs);
    for (auto it = ms.end() - (long)nret; it != ms.end(); ++it) stack->push_back(meta_to_cuda(*it, map, dev));
    done = true;
  } catch (const std::exception& e) {
    static std::mutex mu;
    static std::set<std::string> warned;
    std::lock_guard<std::mutex> lk(mu);
    if (warned.insert(schema.name()).second)
      TORCH_WARN("gpuemu : pas de noyau Meta pour ", schema.name(), " : exécuté pendant la capture du graphe CUDA");
  }
  if (!done) execute_cpu(op, stack, nullptr);  // la pile contient encore les arguments
  for (auto& a : rec->args) a = weak(a);
  for (auto it = stack->end() - (long)nret; it != stack->end(); ++it) rec->outs.push_back(weak(*it));
  hooks().enqueue(stream, replay_op, rec, [](void* p) { delete (ReplayOp*)p; });
}

void redirect_kernel(const c10::OperatorHandle& op, c10::DispatchKeySet ks, torch::jit::Stack* stack) {
  g_calls++;
  if (void* s = capturing_stream(stack, op.schema().arguments().size())) {
    capture_op(op, stack, s);
    return;
  }
  execute_cpu(op, stack, nullptr);
}

// Opérateurs sans calcul GPU (allocation, vues, métadonnées) : implémentation CUDA native conservée
const std::unordered_set<std::string>& keep_native() {
  static const std::unordered_set<std::string> s = {
      "aten::empty", "aten::empty_strided", "aten::_empty_affine_quantized", "aten::_empty_per_channel_affine_quantized",
      "aten::as_strided", "aten::as_strided_", "aten::view", "aten::_reshape_alias", "aten::set_", "aten::resize_",
      "aten::_resize_output_", "aten::record_stream", "aten::is_pinned", "aten::_pin_memory",
      "aten::_local_scalar_dense", "aten::is_set_to", "aten::unfold", "aten::view_as_real", "aten::view_as_complex",
      "aten::_neg_view", "aten::_conj", "aten::lift_fresh", "aten::_has_compatible_shallow_copy_type",
      "aten::_cudnn_init_dropout_state", "aten::_cudnn_rnn_flatten_weight", "aten::_cufft_get_plan_cache_size",
      "aten::_cufft_get_plan_cache_max_size", "aten::_cufft_set_plan_cache_max_size", "aten::_cufft_clear_plan_cache",
      "aten::_nested_tensor_from_mask", "aten::_use_cudnn_ctc_loss", "aten::_use_cudnn_rnn_flatten_weight",
      "aten::is_coalesced", "aten::sparse_dim", "aten::dense_dim", "aten::_dimI", "aten::_dimV", "aten::_nnz",
  };
  return s;
}

// Opérateurs « composites explicites » dont le choix d'implémentation dépend du périphérique
const std::vector<std::string>& extra_ops() {
  static const std::vector<std::string> v = {"aten::convolution", "aten::_convolution", "aten::convolution_backward",
                                             "aten::convolution_overrideable", "aten::copy_"};
  return v;
}

bool is_view_op(const c10::FunctionSchema& s) {
  for (const auto& r : s.returns()) {
    const auto* ai = r.alias_info();
    if (ai && !ai->isWrite()) return true;
  }
  return false;
}

std::vector<std::unique_ptr<torch::Library>> g_libs;
int64_t g_installed = 0;

int64_t install() {
  if (g_installed) return g_installed;
  g_verbose = getenv("GPUEMU_TORCH_STATS") != nullptr;
  auto& d = c10::Dispatcher::singleton();
  std::unordered_map<std::string, std::vector<c10::OperatorName>> by_ns;
  std::set<std::string> extra(extra_ops().begin(), extra_ops().end());
  for (const c10::OperatorName& name : d.getAllOpNames()) {
    auto h = d.findOp(name);
    if (!h) continue;
    const std::string& n = name.name;
    if (keep_native().count(n)) continue;
    bool has_cuda = h->hasKernelForDispatchKey(c10::DispatchKey::CUDA);
    if (!has_cuda && !extra.count(n)) continue;
    if (!h->hasSchema()) continue;
    if (is_view_op(h->schema())) continue;
    size_t colon = n.find("::");
    if (colon == std::string::npos) continue;
    // Communications (ProcessGroup NCCL...) : leurs noyaux « CUDA » appellent le backend du
    // groupe de processus (NCCL émulé par gpuemu), ils ne calculent rien eux-mêmes
    static const std::set<std::string> comm_ns = {"c10d", "_c10d_functional", "_c10d_functional_autograd", "_dtensor",
                                                  "symm_mem"};
    if (comm_ns.count(n.substr(0, colon))) continue;
    by_ns[n.substr(0, colon)].push_back(name);
  }
  int64_t count = 0;
  for (auto& [ns, names] : by_ns) {
    auto lib = std::make_unique<torch::Library>(torch::Library::IMPL, ns, c10::make_optional(c10::DispatchKey::CUDA),
                                                "gpuemu", 0);
    for (const auto& name : names) {
      std::string full = name.name.substr(ns.size() + 2);
      if (!name.overload_name.empty()) full += "." + name.overload_name;
      lib->impl(full.c_str(), torch::CppFunction::makeFromBoxedFunction<&redirect_kernel>());
      count++;
    }
    g_libs.push_back(std::move(lib));
  }
  g_installed = count;
  return count;
}

int64_t calls() { return (int64_t)g_calls.load(); }

std::vector<std::string> stats() {
  std::lock_guard<std::mutex> lk(g_mu);
  std::vector<std::pair<uint64_t, std::string>> v;
  for (auto& kv : g_stats) v.push_back({kv.second, kv.first});
  std::sort(v.rbegin(), v.rend());
  std::vector<std::string> out;
  for (auto& p : v) out.push_back(p.second + " " + std::to_string(p.first));
  return out;
}

}  // namespace

TORCH_LIBRARY(gpuemu, m) {
  m.def("install() -> int", &install);
  m.def("calls() -> int", &calls);
  m.def("stats() -> str[]", &stats);
}
