// gpuemu — OpenCL : contextes, files de commandes, événements, ordonnanceur
//
// Modèle d'exécution : les commandes s'exécutent de façon synchrone dans le
// thread qui les soumet dès que leurs dépendances sont satisfaites (cas
// normal). Une commande dont une dépendance n'est pas terminée (événement
// utilisateur, commande précédente en attente...) est placée dans une liste
// globale ; elle est exécutée par le thread qui termine sa dernière
// dépendance (clSetUserEventStatus, fin d'une autre commande).
#include <algorithm>
#include <list>

#include "gpuemu/shared_state.h"
#include "ocl_internal.h"

using namespace gpuemu;
using namespace gpuemu::ocl;

namespace gpuemu::ocl {

namespace {

struct Command {
  cl_command_queue q = nullptr;
  cl_event ev = nullptr;
  std::vector<cl_event> deps_explicit;  // erreurs propagées
  std::vector<cl_event> deps_implicit;  // ordre seulement
  std::function<cl_int()> fn;
  std::vector<cl_mem> mems;
};

std::mutex g_sched_mtx;
std::list<Command*> g_pending;
std::atomic<int> g_pending_count{0};

std::mutex g_wait_mtx;
std::condition_variable g_wait_cv;

thread_local bool tl_in_kick = false;
thread_local bool tl_kick_again = false;

bool deps_done(const Command* c) {
  for (auto e : c->deps_explicit)
    if (!e->done()) return false;
  for (auto e : c->deps_implicit)
    if (!e->done()) return false;
  return true;
}

void kick();

void run_command(Command* c) {
  cl_event ev = c->ev;
  bool dep_failed = false;
  for (auto e : c->deps_explicit)
    if (e->status.load() < 0) dep_failed = true;
  if (dep_failed) {
    event_set_status(ev, CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST);
  } else {
    event_set_status(ev, CL_SUBMITTED);
    event_set_status(ev, CL_RUNNING);
    cl_int r = CL_SUCCESS;
    try {
      r = c->fn ? c->fn() : CL_SUCCESS;
    } catch (const std::bad_alloc&) {
      r = CL_OUT_OF_HOST_MEMORY;
    } catch (...) {
      r = CL_OUT_OF_RESOURCES;
    }
    if (r > 0) r = CL_SUCCESS;
    event_set_status(ev, r == CL_SUCCESS ? CL_COMPLETE : r);
  }
  for (auto e : c->deps_explicit) release_event_int(e);
  for (auto e : c->deps_implicit) release_event_int(e);
  for (auto m : c->mems) release_mem_int(m);
  cl_command_queue q = c->q;
  release_event_int(ev);
  delete c;
  release_queue_int(q);
  kick();
}

// Exécute les commandes en attente devenues prêtes.
void kick() {
  if (g_pending_count.load() == 0) return;
  if (tl_in_kick) {
    tl_kick_again = true;
    return;
  }
  tl_in_kick = true;
  do {
    tl_kick_again = false;
    std::vector<Command*> ready;
    {
      std::lock_guard<std::mutex> lk(g_sched_mtx);
      for (auto it = g_pending.begin(); it != g_pending.end();) {
        if (deps_done(*it)) {
          ready.push_back(*it);
          it = g_pending.erase(it);
          g_pending_count--;
        } else {
          ++it;
        }
      }
    }
    for (auto* c : ready) {
      run_command(c);
      tl_kick_again = true;
    }
  } while (tl_kick_again);
  tl_in_kick = false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Événements
// ---------------------------------------------------------------------------
cl_event new_event(cl_context ctx, cl_command_queue q, cl_command_type type) {
  auto* e = new _cl_event();
  e->ctx = ctx;
  retain_int(ctx);
  e->queue = q;
  if (q) {
    retain_int(q);
    e->profiling = (q->props & CL_QUEUE_PROFILING_ENABLE) != 0;
  }
  e->type = type;
  e->t_queued = now_ns();
  return e;
}

void destroy_event(cl_event e) {
  cl_context ctx = e->ctx;
  cl_command_queue q = e->queue;
  e->magic = MAGIC_DEAD;
  delete e;
  if (q) release_queue_int(q);
  release_context_int(ctx);
}

void release_event_int(cl_event e) {
  if (release_int(e)) destroy_event(e);
}

void event_set_status(cl_event e, cl_int status) {
  std::vector<_cl_event::Cb> fire;
  {
    std::lock_guard<std::mutex> lk(e->mtx);
    uint64_t t = now_ns();
    if (status == CL_SUBMITTED) e->t_submit = t;
    if (status == CL_RUNNING) {
      if (!e->t_submit) e->t_submit = t;
      e->t_start = t;
    }
    if (status <= 0) {
      if (!e->t_submit) e->t_submit = t;
      if (!e->t_start) e->t_start = t;
      e->t_end = t;
    }
    e->status.store(status);
    for (auto& cb : e->callbacks) {
      if (cb.fired) continue;
      if (status < 0 || status <= cb.when) {
        cb.fired = true;
        fire.push_back(cb);
      }
    }
  }
  if (status <= 0) {
    { std::lock_guard<std::mutex> lk(g_wait_mtx); }
    g_wait_cv.notify_all();
  }
  for (auto& cb : fire) cb.fn(e, status < 0 ? status : cb.when, cb.data);
}

void event_wait(cl_event e) {
  if (e->done()) return;
  kick();
  std::unique_lock<std::mutex> lk(g_wait_mtx);
  g_wait_cv.wait(lk, [&] { return e->done(); });
}

cl_int check_wait_list(cl_context ctx, cl_uint n, const cl_event* list) {
  if ((n == 0) != (list == nullptr)) return CL_INVALID_EVENT_WAIT_LIST;
  for (cl_uint i = 0; i < n; i++) {
    if (!valid_obj(list[i], MAGIC_EVENT)) return CL_INVALID_EVENT_WAIT_LIST;
    if (ctx && list[i]->ctx != ctx) return CL_INVALID_CONTEXT;
  }
  return CL_SUCCESS;
}

void context_notify(cl_context ctx, const std::string& msg) {
  if (ctx && ctx->notify) ctx->notify(msg.c_str(), nullptr, 0, ctx->notify_data);
}

// ---------------------------------------------------------------------------
// Soumission
// ---------------------------------------------------------------------------
cl_int enqueue(cl_command_queue q, cl_command_type type, cl_uint nwait, const cl_event* wait, cl_event* out_event,
               bool blocking, std::function<cl_int()> fn, std::vector<cl_mem> mems, bool barrier) {
  cl_event ev = new_event(q->ctx, q, type);
  auto* c = new Command();
  c->q = q;
  retain_int(q);
  c->ev = ev;
  retain_int(ev);  // référence de la commande
  c->fn = std::move(fn);
  for (auto m : mems) {
    if (!m) continue;
    retain_int(m);
    c->mems.push_back(m);
  }
  for (cl_uint i = 0; i < nwait; i++) {
    if (wait[i]->done() && wait[i]->status.load() == CL_COMPLETE) continue;
    retain_int(wait[i]);
    c->deps_explicit.push_back(wait[i]);
  }
  {
    std::lock_guard<std::mutex> lk(q->mtx);
    // Purge des événements terminés
    auto& out = q->outstanding;
    for (size_t i = 0; i < out.size();) {
      if (out[i]->done()) {
        release_event_int(out[i]);
        out[i] = out.back();
        out.pop_back();
      } else {
        i++;
      }
    }
    if (q->in_order()) {
      if (q->last && !q->last->done()) {
        retain_int(q->last);
        c->deps_implicit.push_back(q->last);
      }
    } else {
      if (q->last_barrier && !q->last_barrier->done()) {
        retain_int(q->last_barrier);
        c->deps_implicit.push_back(q->last_barrier);
      }
      if (barrier || ((type == CL_COMMAND_MARKER || type == CL_COMMAND_BARRIER) && nwait == 0)) {
        for (auto e : out) {
          retain_int(e);
          c->deps_implicit.push_back(e);
        }
      }
      if (barrier) {
        if (q->last_barrier) release_event_int(q->last_barrier);
        q->last_barrier = ev;
        retain_int(ev);
      }
    }
    if (q->last) release_event_int(q->last);
    q->last = ev;
    retain_int(ev);
    out.push_back(ev);
    retain_int(ev);
  }

  bool run_now;
  {
    std::lock_guard<std::mutex> lk(g_sched_mtx);
    run_now = deps_done(c);
    if (!run_now) {
      g_pending.push_back(c);
      g_pending_count++;
    }
  }
  if (run_now) run_command(c);
  else kick();  // une dépendance a pu se terminer entre-temps

  cl_int result = CL_SUCCESS;
  if (blocking) {
    event_wait(ev);
    if (ev->status.load() < 0) result = CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
    cl_int se = q->sticky_error.exchange(CL_SUCCESS);
    if (result == CL_SUCCESS && se != CL_SUCCESS) result = se;
  }
  if (out_event) *out_event = ev;
  else if (release_ext(ev)) destroy_event(ev);
  return result;
}

// ---------------------------------------------------------------------------
// Destruction des contextes / files
// ---------------------------------------------------------------------------
static void destroy_context(cl_context c) {
  std::vector<std::pair<cl_ctx_destructor_fn, void*>> cbs;
  {
    std::lock_guard<std::mutex> lk(c->mtx);
    cbs = c->dtor_cbs;
  }
  // Rappels dans l'ordre inverse de leur enregistrement
  for (auto it = cbs.rbegin(); it != cbs.rend(); ++it) it->first(c, it->second);
  c->magic = MAGIC_DEAD;
  delete c;
}

void release_context_int(cl_context c) {
  if (release_int(c)) destroy_context(c);
}

static void destroy_queue(cl_command_queue q) {
  cl_context ctx = q->ctx;
  if (q->last) release_event_int(q->last);
  if (q->last_barrier) release_event_int(q->last_barrier);
  for (auto e : q->outstanding) release_event_int(e);
  q->magic = MAGIC_DEAD;
  delete q;
  release_context_int(ctx);
}

void release_queue_int(cl_command_queue q) {
  if (release_int(q)) destroy_queue(q);
}

}  // namespace gpuemu::ocl

// ===========================================================================
// API : contextes
// ===========================================================================
static cl_int parse_context_props(const cl_context_properties* props, cl_platform_id* plat,
                                  std::vector<cl_context_properties>& out) {
  out.clear();
  if (!props) return CL_SUCCESS;
  bool seen_platform = false, seen_sync = false;
  for (size_t i = 0; props[i] != 0; i += 2) {
    cl_context_properties k = props[i], v = props[i + 1];
    switch (k) {
      case CL_CONTEXT_PLATFORM:
        if (seen_platform) return CL_INVALID_PROPERTY;
        seen_platform = true;
        if (!valid_platform((cl_platform_id)v)) return CL_INVALID_PLATFORM;
        *plat = (cl_platform_id)v;
        break;
      case CL_CONTEXT_INTEROP_USER_SYNC:
        if (seen_sync) return CL_INVALID_PROPERTY;
        seen_sync = true;
        break;
      default: return CL_INVALID_PROPERTY;
    }
    out.push_back(k);
    out.push_back(v);
  }
  out.push_back(0);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_context clCreateContext(const cl_context_properties* properties, cl_uint num_devices,
                                         const cl_device_id* devices, cl_ctx_notify_fn pfn_notify, void* user_data,
                                         cl_int* errcode_ret) {
  if (!devices || num_devices == 0) return set_err<_cl_context>(errcode_ret, CL_INVALID_VALUE);
  if (!pfn_notify && user_data) return set_err<_cl_context>(errcode_ret, CL_INVALID_VALUE);
  cl_platform_id plat = nullptr;
  std::vector<cl_context_properties> props;
  cl_int err = parse_context_props(properties, &plat, props);
  if (err != CL_SUCCESS) return set_err<_cl_context>(errcode_ret, err);
  std::vector<cl_device_id> devs;
  for (cl_uint i = 0; i < num_devices; i++) {
    if (!valid_device(devices[i])) return set_err<_cl_context>(errcode_ret, CL_INVALID_DEVICE);
    if (plat && devices[i]->platform != plat) return set_err<_cl_context>(errcode_ret, CL_INVALID_DEVICE);
    if (!devs.empty() && devices[i]->platform != devs[0]->platform)
      return set_err<_cl_context>(errcode_ret, CL_INVALID_DEVICE);
    if (std::find(devs.begin(), devs.end(), devices[i]) == devs.end()) devs.push_back(devices[i]);
  }
  auto* c = new _cl_context();
  c->platform = devs[0]->platform;
  c->devices = devs;
  c->props = props;
  c->notify = pfn_notify;
  c->notify_data = user_data;
  return set_err(errcode_ret, CL_SUCCESS, c);
}

GPUEMU_EXPORT cl_context clCreateContextFromType(const cl_context_properties* properties, cl_device_type device_type,
                                                 cl_ctx_notify_fn pfn_notify, void* user_data, cl_int* errcode_ret) {
  if (!pfn_notify && user_data) return set_err<_cl_context>(errcode_ret, CL_INVALID_VALUE);
  cl_platform_id plat = nullptr;
  std::vector<cl_context_properties> props;
  cl_int err = parse_context_props(properties, &plat, props);
  if (err != CL_SUCCESS) return set_err<_cl_context>(errcode_ret, err);
  if (!plat) {
    if (platforms().empty()) return set_err<_cl_context>(errcode_ret, CL_INVALID_PLATFORM);
    plat = platforms()[0];
  }
  cl_uint n = 0;
  err = clGetDeviceIDs(plat, device_type, 0, nullptr, &n);
  if (err != CL_SUCCESS) return set_err<_cl_context>(errcode_ret, err);
  std::vector<cl_device_id> devs(n);
  clGetDeviceIDs(plat, device_type, n, devs.data(), nullptr);
  auto* c = new _cl_context();
  c->platform = plat;
  c->devices = devs;
  c->props = props;
  c->notify = pfn_notify;
  c->notify_data = user_data;
  return set_err(errcode_ret, CL_SUCCESS, c);
}

GPUEMU_EXPORT cl_int clRetainContext(cl_context context) {
  if (!valid_obj(context, MAGIC_CONTEXT) || context->ext_refs() == 0) return CL_INVALID_CONTEXT;
  retain_ext(context);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clReleaseContext(cl_context context) {
  if (!valid_obj(context, MAGIC_CONTEXT) || context->ext_refs() == 0) return CL_INVALID_CONTEXT;
  if (release_ext(context)) destroy_context(context);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetContextInfo(cl_context context, cl_context_info param_name, size_t sz, void* val,
                                      size_t* ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return CL_INVALID_CONTEXT;
  switch (param_name) {
    case CL_CONTEXT_REFERENCE_COUNT: return ret_val(sz, val, ret, (cl_uint)context->ext_refs());
    case CL_CONTEXT_NUM_DEVICES: return ret_val(sz, val, ret, (cl_uint)context->devices.size());
    case CL_CONTEXT_DEVICES: return ret_vec(sz, val, ret, context->devices);
    case CL_CONTEXT_PROPERTIES: return ret_vec(sz, val, ret, context->props);
    default: return CL_INVALID_VALUE;
  }
}

GPUEMU_EXPORT cl_int clSetContextDestructorCallback(cl_context context, cl_ctx_destructor_fn pfn_notify,
                                                    void* user_data) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return CL_INVALID_CONTEXT;
  if (!pfn_notify) return CL_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(context->mtx);
  context->dtor_cbs.emplace_back(pfn_notify, user_data);
  return CL_SUCCESS;
}

// ===========================================================================
// API : files de commandes
// ===========================================================================
static cl_command_queue create_queue(cl_context context, cl_device_id device, cl_command_queue_properties props,
                                     const cl_queue_properties* prop_array, cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_command_queue>(errcode_ret, CL_INVALID_CONTEXT);
  if (!valid_device(device) || !context->has_device(device))
    return set_err<_cl_command_queue>(errcode_ret, CL_INVALID_DEVICE);
  const cl_command_queue_properties known = CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE |
                                            CL_QUEUE_ON_DEVICE | CL_QUEUE_ON_DEVICE_DEFAULT;
  if (props & ~known) return set_err<_cl_command_queue>(errcode_ret, CL_INVALID_VALUE);
  if (props & (CL_QUEUE_ON_DEVICE | CL_QUEUE_ON_DEVICE_DEFAULT))
    return set_err<_cl_command_queue>(errcode_ret, CL_INVALID_QUEUE_PROPERTIES);
  auto* q = new _cl_command_queue();
  q->ctx = context;
  retain_int(context);
  q->dev = device;
  q->props = props;
  if (prop_array)
    for (size_t i = 0;; i += 2) {
      q->prop_array.push_back(prop_array[i]);
      if (prop_array[i] == 0) break;
      q->prop_array.push_back(prop_array[i + 1]);
    }
  return set_err(errcode_ret, CL_SUCCESS, q);
}

GPUEMU_EXPORT cl_command_queue clCreateCommandQueue(cl_context context, cl_device_id device,
                                                    cl_command_queue_properties properties, cl_int* errcode_ret) {
  return create_queue(context, device, properties, nullptr, errcode_ret);
}

GPUEMU_EXPORT cl_command_queue clCreateCommandQueueWithProperties(cl_context context, cl_device_id device,
                                                                  const cl_queue_properties* properties,
                                                                  cl_int* errcode_ret) {
  cl_command_queue_properties props = 0;
  if (properties) {
    for (size_t i = 0; properties[i] != 0; i += 2) {
      switch (properties[i]) {
        case CL_QUEUE_PROPERTIES: props = properties[i + 1]; break;
        case CL_QUEUE_SIZE:
          // Valide uniquement pour les files sur l'appareil (non prises en charge)
          return set_err<_cl_command_queue>(errcode_ret, CL_INVALID_QUEUE_PROPERTIES);
        case CL_QUEUE_PRIORITY_KHR:
        case CL_QUEUE_THROTTLE_KHR:
        case 0x418C:  // CL_QUEUE_FAMILY_INTEL
        case 0x418D:  // CL_QUEUE_INDEX_INTEL
          break;      // acceptées et ignorées
        default: return set_err<_cl_command_queue>(errcode_ret, CL_INVALID_VALUE);
      }
    }
  }
  return create_queue(context, device, props, properties, errcode_ret);
}

GPUEMU_EXPORT cl_command_queue clCreateCommandQueueWithPropertiesKHR(cl_context context, cl_device_id device,
                                                                     const cl_queue_properties* properties,
                                                                     cl_int* errcode_ret) {
  return clCreateCommandQueueWithProperties(context, device, properties, errcode_ret);
}

GPUEMU_EXPORT cl_int clRetainCommandQueue(cl_command_queue q) {
  if (!valid_obj(q, MAGIC_QUEUE) || q->ext_refs() == 0) return CL_INVALID_COMMAND_QUEUE;
  retain_ext(q);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clReleaseCommandQueue(cl_command_queue q) {
  if (!valid_obj(q, MAGIC_QUEUE) || q->ext_refs() == 0) return CL_INVALID_COMMAND_QUEUE;
  if (q->ext_refs() == 1) clFlush(q);
  if (release_ext(q)) destroy_queue(q);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info param_name, size_t sz, void* val,
                                           size_t* ret) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  switch (param_name) {
    case CL_QUEUE_CONTEXT: return ret_val(sz, val, ret, q->ctx);
    case CL_QUEUE_DEVICE: return ret_val(sz, val, ret, q->dev);
    case CL_QUEUE_REFERENCE_COUNT: return ret_val(sz, val, ret, (cl_uint)q->ext_refs());
    case CL_QUEUE_PROPERTIES: return ret_val(sz, val, ret, q->props);
    case CL_QUEUE_PROPERTIES_ARRAY: return ret_vec(sz, val, ret, q->prop_array);
    case CL_QUEUE_SIZE: return CL_INVALID_COMMAND_QUEUE;
    case CL_QUEUE_DEVICE_DEFAULT: return ret_val(sz, val, ret, (cl_command_queue) nullptr);
    default: return CL_INVALID_VALUE;
  }
}

GPUEMU_EXPORT cl_int clSetCommandQueueProperty(cl_command_queue q, cl_command_queue_properties properties,
                                               cl_bool enable, cl_command_queue_properties* old_properties) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (properties & ~(cl_command_queue_properties)(CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE))
    return CL_INVALID_VALUE;
  clFinish(q);
  std::lock_guard<std::mutex> lk(q->mtx);
  if (old_properties) *old_properties = q->props;
  if (enable) q->props |= properties;
  else q->props &= ~properties;
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clSetDefaultDeviceCommandQueue(cl_context context, cl_device_id device,
                                                    cl_command_queue command_queue) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return CL_INVALID_CONTEXT;
  if (!valid_device(device)) return CL_INVALID_DEVICE;
  return CL_INVALID_OPERATION;  // pas de files sur l'appareil
}

GPUEMU_EXPORT cl_int clFlush(cl_command_queue q) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  kick();
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clFinish(cl_command_queue q) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  std::vector<cl_event> evs;
  {
    std::lock_guard<std::mutex> lk(q->mtx);
    for (auto e : q->outstanding) {
      retain_int(e);
      evs.push_back(e);
    }
  }
  for (auto e : evs) {
    event_wait(e);
    release_event_int(e);
  }
  return q->sticky_error.exchange(CL_SUCCESS);
}

// ===========================================================================
// API : événements
// ===========================================================================
GPUEMU_EXPORT cl_int clWaitForEvents(cl_uint num_events, const cl_event* event_list) {
  if (num_events == 0 || !event_list) return CL_INVALID_VALUE;
  cl_context ctx = nullptr;
  for (cl_uint i = 0; i < num_events; i++) {
    if (!valid_obj(event_list[i], MAGIC_EVENT)) return CL_INVALID_EVENT;
    if (ctx && event_list[i]->ctx != ctx) return CL_INVALID_CONTEXT;
    ctx = event_list[i]->ctx;
  }
  bool failed = false;
  for (cl_uint i = 0; i < num_events; i++) {
    event_wait(event_list[i]);
    if (event_list[i]->status.load() < 0) failed = true;
  }
  return failed ? CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST : CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetEventInfo(cl_event e, cl_event_info param_name, size_t sz, void* val, size_t* ret) {
  if (!valid_obj(e, MAGIC_EVENT)) return CL_INVALID_EVENT;
  switch (param_name) {
    case CL_EVENT_COMMAND_QUEUE: return ret_val(sz, val, ret, e->queue);
    case CL_EVENT_CONTEXT: return ret_val(sz, val, ret, e->ctx);
    case CL_EVENT_COMMAND_TYPE: return ret_val(sz, val, ret, e->type);
    case CL_EVENT_REFERENCE_COUNT: return ret_val(sz, val, ret, (cl_uint)e->ext_refs());
    case CL_EVENT_COMMAND_EXECUTION_STATUS: {
      if (!e->done()) kick();
      return ret_val(sz, val, ret, (cl_int)e->status.load());
    }
    default: return CL_INVALID_VALUE;
  }
}

GPUEMU_EXPORT cl_event clCreateUserEvent(cl_context context, cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_event>(errcode_ret, CL_INVALID_CONTEXT);
  cl_event e = new_event(context, nullptr, CL_COMMAND_USER);
  e->user = true;
  e->status.store(CL_SUBMITTED);
  return set_err(errcode_ret, CL_SUCCESS, e);
}

GPUEMU_EXPORT cl_int clRetainEvent(cl_event e) {
  if (!valid_obj(e, MAGIC_EVENT) || e->ext_refs() == 0) return CL_INVALID_EVENT;
  retain_ext(e);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clReleaseEvent(cl_event e) {
  if (!valid_obj(e, MAGIC_EVENT) || e->ext_refs() == 0) return CL_INVALID_EVENT;
  if (release_ext(e)) destroy_event(e);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clSetUserEventStatus(cl_event e, cl_int execution_status) {
  if (!valid_obj(e, MAGIC_EVENT) || !e->user) return CL_INVALID_EVENT;
  if (execution_status > 0) return CL_INVALID_VALUE;
  {
    std::lock_guard<std::mutex> lk(e->mtx);
    if (e->user_set) return CL_INVALID_OPERATION;
    e->user_set = true;
  }
  event_set_status(e, execution_status);
  kick();
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clSetEventCallback(cl_event e, cl_int type, cl_event_notify_fn pfn_notify, void* user_data) {
  if (!valid_obj(e, MAGIC_EVENT)) return CL_INVALID_EVENT;
  if (!pfn_notify || (type != CL_SUBMITTED && type != CL_RUNNING && type != CL_COMPLETE)) return CL_INVALID_VALUE;
  bool fire_now = false;
  cl_int st;
  {
    std::lock_guard<std::mutex> lk(e->mtx);
    st = e->status.load();
    if (st < 0 || st <= type) fire_now = true;
    else e->callbacks.push_back({type, pfn_notify, user_data, false});
  }
  if (fire_now) pfn_notify(e, st < 0 ? st : type, user_data);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetEventProfilingInfo(cl_event e, cl_profiling_info param_name, size_t sz, void* val,
                                             size_t* ret) {
  if (!valid_obj(e, MAGIC_EVENT)) return CL_INVALID_EVENT;
  if (e->user || !e->profiling || e->status.load() != CL_COMPLETE) return CL_PROFILING_INFO_NOT_AVAILABLE;
  cl_ulong v;
  switch (param_name) {
    case CL_PROFILING_COMMAND_QUEUED: v = e->t_queued; break;
    case CL_PROFILING_COMMAND_SUBMIT: v = e->t_submit; break;
    case CL_PROFILING_COMMAND_START: v = e->t_start; break;
    case CL_PROFILING_COMMAND_END:
    case CL_PROFILING_COMMAND_COMPLETE: v = e->t_end; break;
    default: return CL_INVALID_VALUE;
  }
  return ret_val(sz, val, ret, v);
}

// ===========================================================================
// API : marqueurs et barrières
// ===========================================================================
static cl_int check_queue_wait(cl_command_queue q, cl_uint n, const cl_event* w) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  return check_wait_list(q->ctx, n, w);
}

GPUEMU_EXPORT cl_int clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint n, const cl_event* w, cl_event* event) {
  cl_int err = check_queue_wait(q, n, w);
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_MARKER, n, w, event, false, nullptr);
}

GPUEMU_EXPORT cl_int clEnqueueBarrierWithWaitList(cl_command_queue q, cl_uint n, const cl_event* w,
                                                  cl_event* event) {
  cl_int err = check_queue_wait(q, n, w);
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_BARRIER, n, w, event, false, nullptr, {}, true);
}

GPUEMU_EXPORT cl_int clEnqueueMarker(cl_command_queue q, cl_event* event) {
  if (!event) return valid_obj(q, MAGIC_QUEUE) ? CL_INVALID_VALUE : CL_INVALID_COMMAND_QUEUE;
  return clEnqueueMarkerWithWaitList(q, 0, nullptr, event);
}

GPUEMU_EXPORT cl_int clEnqueueBarrier(cl_command_queue q) { return clEnqueueBarrierWithWaitList(q, 0, nullptr, nullptr); }

GPUEMU_EXPORT cl_int clEnqueueWaitForEvents(cl_command_queue q, cl_uint num_events, const cl_event* event_list) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (num_events == 0 || !event_list) return CL_INVALID_VALUE;
  cl_int err = check_wait_list(q->ctx, num_events, event_list);
  if (err == CL_INVALID_EVENT_WAIT_LIST) return CL_INVALID_EVENT;
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_BARRIER, num_events, event_list, nullptr, false, nullptr, {}, true);
}
