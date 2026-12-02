// gpuemu — OpenCL : objets mémoire (tampons, sous-tampons, SVM) et commandes
// de transfert. La mémoire « device » est de la mémoire hôte alignée : une
// adresse de tampon est directement utilisable par le moteur PTX.
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cstdlib>

#include "gpuemu/shared_state.h"
#include "ocl_internal.h"

using namespace gpuemu;
using namespace gpuemu::ocl;

namespace gpuemu::ocl {
extern std::atomic<int64_t> g_dev_alloc[shm::kMaxDevices];

namespace {
constexpr size_t kMmapThreshold = 1u << 20;  // au-delà : mmap (pages nulles paresseuses)
constexpr size_t kAlign = 4096;

char* alloc_storage(size_t size, bool* mmapped, size_t* alloc_bytes) {
  size_t n = (size + kAlign - 1) & ~(kAlign - 1);
  if (n == 0) n = kAlign;
  *alloc_bytes = n;
  if (n >= kMmapThreshold) {
    void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    *mmapped = true;
    return (char*)p;
  }
  void* p = nullptr;
  if (posix_memalign(&p, kAlign, n) != 0) return nullptr;
  memset(p, 0, n);
  *mmapped = false;
  return (char*)p;
}

void free_storage(char* p, bool mmapped, size_t alloc_bytes) {
  if (!p) return;
  if (mmapped) munmap(p, alloc_bytes);
  else free(p);
}

void account(int dev, int64_t delta) {
  if (dev < 0) return;
  if (dev < shm::kMaxDevices) g_dev_alloc[dev] += delta;
  shm::add_mem(dev, delta);
}

void destroy_mem(cl_mem m) {
  std::vector<std::pair<cl_mem_notify_fn, void*>> cbs;
  {
    std::lock_guard<std::mutex> lk(m->mtx);
    cbs = m->dtor_cbs;
  }
  for (auto it = cbs.rbegin(); it != cbs.rend(); ++it) it->first(m, it->second);
  cl_context ctx = m->ctx;
  cl_mem parent = m->parent;
  if (!parent && !m->uses_svm) ptx::mem_unregister(m->data);
  if (m->owns) {
    free_storage(m->data, m->mmapped, m->alloc_bytes);
    account(m->acct_device, -(int64_t)m->size);
  } else if (!parent && m->acct_device >= 0) {
    account(m->acct_device, -(int64_t)m->size);
  }
  m->magic = MAGIC_DEAD;
  delete m;
  if (parent) release_mem_int(parent);
  release_context_int(ctx);
}

cl_int check_mem_flags(cl_mem_flags flags) {
  const cl_mem_flags known = CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR |
                             CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR | CL_MEM_HOST_WRITE_ONLY |
                             CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS | CL_MEM_KERNEL_READ_AND_WRITE;
  if (flags & ~known) return CL_INVALID_VALUE;
  int acc = !!(flags & CL_MEM_READ_WRITE) + !!(flags & CL_MEM_WRITE_ONLY) + !!(flags & CL_MEM_READ_ONLY);
  if (acc > 1) return CL_INVALID_VALUE;
  int hacc = !!(flags & CL_MEM_HOST_WRITE_ONLY) + !!(flags & CL_MEM_HOST_READ_ONLY) + !!(flags & CL_MEM_HOST_NO_ACCESS);
  if (hacc > 1) return CL_INVALID_VALUE;
  if ((flags & CL_MEM_USE_HOST_PTR) && (flags & (CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR))) return CL_INVALID_VALUE;
  return CL_SUCCESS;
}

cl_mem create_buffer(cl_context ctx, const cl_mem_properties* properties, cl_mem_flags flags, size_t size,
                     void* host_ptr, cl_int* errcode_ret) {
  if (!valid_obj(ctx, MAGIC_CONTEXT)) return set_err<_cl_mem>(errcode_ret, CL_INVALID_CONTEXT);
  std::vector<cl_mem_properties> props;
  if (properties) {
    if (properties[0] != 0) return set_err<_cl_mem>(errcode_ret, CL_INVALID_PROPERTY);
    props.push_back(0);
  }
  cl_int err = check_mem_flags(flags);
  if (err != CL_SUCCESS) return set_err<_cl_mem>(errcode_ret, err);
  if (size == 0) return set_err<_cl_mem>(errcode_ret, CL_INVALID_BUFFER_SIZE);
  cl_ulong max_alloc = 0;
  for (auto d : ctx->devices) max_alloc = std::max(max_alloc, d->max_alloc);
  if (size > max_alloc) return set_err<_cl_mem>(errcode_ret, CL_INVALID_BUFFER_SIZE);
  bool need_ptr = flags & (CL_MEM_USE_HOST_PTR | CL_MEM_COPY_HOST_PTR);
  if (need_ptr != (host_ptr != nullptr)) return set_err<_cl_mem>(errcode_ret, CL_INVALID_HOST_PTR);
  if (!(flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY))) flags |= CL_MEM_READ_WRITE;

  auto* m = new _cl_mem();
  m->ctx = ctx;
  m->flags = flags;
  m->size = size;
  m->props = props;
  m->acct_device = ctx->devices.empty() ? -1 : ctx->devices[0]->emu->index;
  if (flags & CL_MEM_USE_HOST_PTR) {
    m->data = (char*)host_ptr;
    m->host_ptr = host_ptr;
    m->owns = false;
    m->uses_svm = svm_lookup(ctx, host_ptr) != 0;
    account(m->acct_device, (int64_t)size);
  } else {
    m->data = alloc_storage(size, &m->mmapped, &m->alloc_bytes);
    if (!m->data) {
      delete m;
      return set_err<_cl_mem>(errcode_ret, CL_MEM_OBJECT_ALLOCATION_FAILURE);
    }
    m->owns = true;
    if (flags & CL_MEM_COPY_HOST_PTR) memcpy(m->data, host_ptr, size);
    account(m->acct_device, (int64_t)size);
  }
  if (!m->uses_svm) ptx::mem_register(m->data, size, m->owns ? ptx::MemKind::Device : ptx::MemKind::Registered);
  retain_int(ctx);
  return set_err(errcode_ret, CL_SUCCESS, m);
}

}  // namespace

bool valid_mem(cl_mem m) { return valid_obj(m, MAGIC_MEM); }

void release_mem_int(cl_mem m) {
  if (release_int(m)) destroy_mem(m);
}

size_t svm_lookup(cl_context ctx, const void* ptr, uintptr_t* base) {
  if (!ctx || !ptr) return 0;
  std::lock_guard<std::mutex> lk(ctx->mtx);
  uintptr_t p = (uintptr_t)ptr;
  auto it = ctx->svm.upper_bound(p);
  if (it == ctx->svm.begin()) return 0;
  --it;
  if (p >= it->first && p < it->first + it->second) {
    if (base) *base = it->first;
    return it->second;
  }
  return 0;
}

}  // namespace gpuemu::ocl

// ===========================================================================
// Tampons
// ===========================================================================
GPUEMU_EXPORT cl_mem clCreateBuffer(cl_context context, cl_mem_flags flags, size_t size, void* host_ptr,
                                    cl_int* errcode_ret) {
  return create_buffer(context, nullptr, flags, size, host_ptr, errcode_ret);
}

GPUEMU_EXPORT cl_mem clCreateBufferWithProperties(cl_context context, const cl_mem_properties* properties,
                                                  cl_mem_flags flags, size_t size, void* host_ptr,
                                                  cl_int* errcode_ret) {
  return create_buffer(context, properties, flags, size, host_ptr, errcode_ret);
}

GPUEMU_EXPORT cl_mem clCreateSubBuffer(cl_mem buffer, cl_mem_flags flags, cl_buffer_create_type type,
                                       const void* info, cl_int* errcode_ret) {
  if (!valid_mem(buffer) || buffer->type != CL_MEM_OBJECT_BUFFER || buffer->parent)
    return set_err<_cl_mem>(errcode_ret, CL_INVALID_MEM_OBJECT);
  cl_int err = check_mem_flags(flags);
  if (err != CL_SUCCESS || (flags & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR)))
    return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  if (type != CL_BUFFER_CREATE_TYPE_REGION || !info) return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  // Héritage / compatibilité des drapeaux d'accès
  const cl_mem_flags acc_mask = CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY;
  const cl_mem_flags host_mask = CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS;
  cl_mem_flags pf = buffer->flags;
  if ((pf & CL_MEM_WRITE_ONLY) && (flags & (CL_MEM_READ_WRITE | CL_MEM_READ_ONLY)))
    return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  if ((pf & CL_MEM_READ_ONLY) && (flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY)))
    return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  if ((pf & CL_MEM_HOST_WRITE_ONLY) && (flags & CL_MEM_HOST_READ_ONLY)) return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  if ((pf & CL_MEM_HOST_READ_ONLY) && (flags & CL_MEM_HOST_WRITE_ONLY)) return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  if ((pf & CL_MEM_HOST_NO_ACCESS) && (flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_WRITE_ONLY)))
    return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  if (!(flags & acc_mask)) flags |= pf & acc_mask;
  if (!(flags & host_mask)) flags |= pf & host_mask;
  flags |= pf & (CL_MEM_USE_HOST_PTR | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR);

  auto* r = (const cl_buffer_region*)info;
  if (r->size == 0) return set_err<_cl_mem>(errcode_ret, CL_INVALID_BUFFER_SIZE);
  if (r->origin > buffer->size || r->size > buffer->size - r->origin) return set_err<_cl_mem>(errcode_ret, CL_INVALID_VALUE);
  bool aligned = false;
  for (auto d : buffer->ctx->devices)
    if (r->origin % (d->mem_base_align_bits / 8) == 0) aligned = true;
  if (!aligned) return set_err<_cl_mem>(errcode_ret, CL_MISALIGNED_SUB_BUFFER_OFFSET);

  auto* m = new _cl_mem();
  m->ctx = buffer->ctx;
  retain_int(m->ctx);
  m->flags = flags;
  m->size = r->size;
  m->data = buffer->data + r->origin;
  m->host_ptr = buffer->host_ptr ? (char*)buffer->host_ptr + r->origin : nullptr;
  m->parent = buffer;
  retain_int(buffer);
  m->offset = r->origin;
  m->uses_svm = buffer->uses_svm;
  m->acct_device = -1;
  return set_err(errcode_ret, CL_SUCCESS, m);
}

GPUEMU_EXPORT cl_int clRetainMemObject(cl_mem m) {
  if (!valid_mem(m) || m->ext_refs() == 0) return CL_INVALID_MEM_OBJECT;
  retain_ext(m);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clReleaseMemObject(cl_mem m) {
  if (!valid_mem(m) || m->ext_refs() == 0) return CL_INVALID_MEM_OBJECT;
  if (release_ext(m)) destroy_mem(m);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clSetMemObjectDestructorCallback(cl_mem m, cl_mem_notify_fn pfn_notify, void* user_data) {
  if (!valid_mem(m)) return CL_INVALID_MEM_OBJECT;
  if (!pfn_notify) return CL_INVALID_VALUE;
  std::lock_guard<std::mutex> lk(m->mtx);
  m->dtor_cbs.emplace_back(pfn_notify, user_data);
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetMemObjectInfo(cl_mem m, cl_mem_info param_name, size_t sz, void* val, size_t* ret) {
  if (!valid_mem(m)) return CL_INVALID_MEM_OBJECT;
  switch (param_name) {
    case CL_MEM_TYPE: return ret_val(sz, val, ret, m->type);
    case CL_MEM_FLAGS: return ret_val(sz, val, ret, m->flags);
    case CL_MEM_SIZE: return ret_val(sz, val, ret, m->size);
    case CL_MEM_HOST_PTR: return ret_val(sz, val, ret, (m->flags & CL_MEM_USE_HOST_PTR) ? m->host_ptr : nullptr);
    case CL_MEM_MAP_COUNT: return ret_val(sz, val, ret, (cl_uint)m->map_count.load());
    case CL_MEM_REFERENCE_COUNT: return ret_val(sz, val, ret, (cl_uint)m->ext_refs());
    case CL_MEM_CONTEXT: return ret_val(sz, val, ret, m->ctx);
    case CL_MEM_ASSOCIATED_MEMOBJECT: return ret_val(sz, val, ret, m->parent);
    case CL_MEM_OFFSET: return ret_val(sz, val, ret, m->offset);
    case CL_MEM_USES_SVM_POINTER: return ret_val(sz, val, ret, (cl_bool)(m->uses_svm ? CL_TRUE : CL_FALSE));
    case CL_MEM_PROPERTIES: return ret_vec(sz, val, ret, m->props);
    default: return CL_INVALID_VALUE;
  }
}

// ===========================================================================
// Images, échantillonneurs et tubes : non pris en charge
// (CL_DEVICE_IMAGE_SUPPORT = CL_FALSE, CL_DEVICE_PIPE_SUPPORT = CL_FALSE)
// ===========================================================================
GPUEMU_EXPORT cl_mem clCreateImage(cl_context context, cl_mem_flags flags, const cl_image_format* image_format,
                                   const cl_image_desc* image_desc, void* host_ptr, cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_mem>(errcode_ret, CL_INVALID_CONTEXT);
  return set_err<_cl_mem>(errcode_ret, CL_INVALID_OPERATION);
}

GPUEMU_EXPORT cl_mem clCreateImageWithProperties(cl_context context, const cl_mem_properties* properties,
                                                 cl_mem_flags flags, const cl_image_format* image_format,
                                                 const cl_image_desc* image_desc, void* host_ptr,
                                                 cl_int* errcode_ret) {
  return clCreateImage(context, flags, image_format, image_desc, host_ptr, errcode_ret);
}

GPUEMU_EXPORT cl_mem clCreateImage2D(cl_context context, cl_mem_flags flags, const cl_image_format* image_format,
                                     size_t w, size_t h, size_t row_pitch, void* host_ptr, cl_int* errcode_ret) {
  return clCreateImage(context, flags, image_format, nullptr, host_ptr, errcode_ret);
}

GPUEMU_EXPORT cl_mem clCreateImage3D(cl_context context, cl_mem_flags flags, const cl_image_format* image_format,
                                     size_t w, size_t h, size_t d, size_t rp, size_t sp, void* host_ptr,
                                     cl_int* errcode_ret) {
  return clCreateImage(context, flags, image_format, nullptr, host_ptr, errcode_ret);
}

GPUEMU_EXPORT cl_int clGetSupportedImageFormats(cl_context context, cl_mem_flags flags, cl_mem_object_type image_type,
                                                cl_uint num_entries, cl_image_format* image_formats,
                                                cl_uint* num_image_formats) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return CL_INVALID_CONTEXT;
  if (num_entries == 0 && image_formats) return CL_INVALID_VALUE;
  if (num_image_formats) *num_image_formats = 0;
  return CL_SUCCESS;
}

GPUEMU_EXPORT cl_int clGetImageInfo(cl_mem image, cl_image_info param_name, size_t sz, void* val, size_t* ret) {
  return CL_INVALID_MEM_OBJECT;
}

GPUEMU_EXPORT cl_mem clCreatePipe(cl_context context, cl_mem_flags flags, cl_uint pipe_packet_size,
                                  cl_uint pipe_max_packets, const cl_pipe_properties* properties,
                                  cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_mem>(errcode_ret, CL_INVALID_CONTEXT);
  return set_err<_cl_mem>(errcode_ret, CL_INVALID_OPERATION);
}

GPUEMU_EXPORT cl_int clGetPipeInfo(cl_mem pipe, cl_pipe_info param_name, size_t sz, void* val, size_t* ret) {
  return CL_INVALID_MEM_OBJECT;
}

GPUEMU_EXPORT cl_sampler clCreateSampler(cl_context context, cl_bool normalized_coords, cl_addressing_mode am,
                                         cl_filter_mode fm, cl_int* errcode_ret) {
  if (!valid_obj(context, MAGIC_CONTEXT)) return set_err<_cl_sampler>(errcode_ret, CL_INVALID_CONTEXT);
  return set_err<_cl_sampler>(errcode_ret, CL_INVALID_OPERATION);
}

GPUEMU_EXPORT cl_sampler clCreateSamplerWithProperties(cl_context context, const cl_sampler_properties* props,
                                                       cl_int* errcode_ret) {
  return clCreateSampler(context, CL_FALSE, 0, 0, errcode_ret);
}

GPUEMU_EXPORT cl_int clRetainSampler(cl_sampler) { return CL_INVALID_SAMPLER; }
GPUEMU_EXPORT cl_int clReleaseSampler(cl_sampler) { return CL_INVALID_SAMPLER; }
GPUEMU_EXPORT cl_int clGetSamplerInfo(cl_sampler, cl_sampler_info, size_t, void*, size_t*) {
  return CL_INVALID_SAMPLER;
}

static cl_int image_cmd(cl_command_queue q) {
  return valid_obj(q, MAGIC_QUEUE) ? CL_INVALID_MEM_OBJECT : CL_INVALID_COMMAND_QUEUE;
}

GPUEMU_EXPORT cl_int clEnqueueReadImage(cl_command_queue q, cl_mem, cl_bool, const size_t*, const size_t*, size_t,
                                        size_t, void*, cl_uint, const cl_event*, cl_event*) {
  return image_cmd(q);
}
GPUEMU_EXPORT cl_int clEnqueueWriteImage(cl_command_queue q, cl_mem, cl_bool, const size_t*, const size_t*, size_t,
                                         size_t, const void*, cl_uint, const cl_event*, cl_event*) {
  return image_cmd(q);
}
GPUEMU_EXPORT cl_int clEnqueueFillImage(cl_command_queue q, cl_mem, const void*, const size_t*, const size_t*,
                                        cl_uint, const cl_event*, cl_event*) {
  return image_cmd(q);
}
GPUEMU_EXPORT cl_int clEnqueueCopyImage(cl_command_queue q, cl_mem, cl_mem, const size_t*, const size_t*,
                                        const size_t*, cl_uint, const cl_event*, cl_event*) {
  return image_cmd(q);
}
GPUEMU_EXPORT cl_int clEnqueueCopyImageToBuffer(cl_command_queue q, cl_mem, cl_mem, const size_t*, const size_t*,
                                                size_t, cl_uint, const cl_event*, cl_event*) {
  return image_cmd(q);
}
GPUEMU_EXPORT cl_int clEnqueueCopyBufferToImage(cl_command_queue q, cl_mem, cl_mem, size_t, const size_t*,
                                                const size_t*, cl_uint, const cl_event*, cl_event*) {
  return image_cmd(q);
}
GPUEMU_EXPORT void* clEnqueueMapImage(cl_command_queue q, cl_mem, cl_bool, cl_map_flags, const size_t*,
                                      const size_t*, size_t*, size_t*, cl_uint, const cl_event*, cl_event*,
                                      cl_int* errcode_ret) {
  return set_err<void>(errcode_ret, image_cmd(q));
}

// ===========================================================================
// Transferts
// ===========================================================================
static cl_int check_buf_cmd(cl_command_queue q, cl_mem m, cl_uint nwait, const cl_event* wait) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (!valid_mem(m) || m->type != CL_MEM_OBJECT_BUFFER) return CL_INVALID_MEM_OBJECT;
  if (m->ctx != q->ctx) return CL_INVALID_CONTEXT;
  if (m->parent && m->offset % (q->dev->mem_base_align_bits / 8)) return CL_MISALIGNED_SUB_BUFFER_OFFSET;
  return check_wait_list(q->ctx, nwait, wait);
}

static bool in_range(size_t off, size_t sz, size_t total) { return off <= total && sz <= total - off; }

GPUEMU_EXPORT cl_int clEnqueueReadBuffer(cl_command_queue q, cl_mem m, cl_bool blocking, size_t offset, size_t size,
                                         void* ptr, cl_uint nwait, const cl_event* wait, cl_event* event) {
  cl_int err = check_buf_cmd(q, m, nwait, wait);
  if (err != CL_SUCCESS) return err;
  if (!ptr || size == 0 || !in_range(offset, size, m->size)) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS)) return CL_INVALID_OPERATION;
  char* src = m->data + offset;
  return enqueue(q, CL_COMMAND_READ_BUFFER, nwait, wait, event, blocking, [=] {
    if (src != ptr) memmove(ptr, src, size);
    return CL_SUCCESS;
  }, {m});
}

GPUEMU_EXPORT cl_int clEnqueueWriteBuffer(cl_command_queue q, cl_mem m, cl_bool blocking, size_t offset, size_t size,
                                          const void* ptr, cl_uint nwait, const cl_event* wait, cl_event* event) {
  cl_int err = check_buf_cmd(q, m, nwait, wait);
  if (err != CL_SUCCESS) return err;
  if (!ptr || size == 0 || !in_range(offset, size, m->size)) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS)) return CL_INVALID_OPERATION;
  char* dst = m->data + offset;
  // Écriture non bloquante : le contenu de ptr est lu à l'exécution (comme les vrais pilotes).
  return enqueue(q, CL_COMMAND_WRITE_BUFFER, nwait, wait, event, blocking, [=] {
    if (dst != ptr) memmove(dst, ptr, size);
    return CL_SUCCESS;
  }, {m});
}

GPUEMU_EXPORT cl_int clEnqueueCopyBuffer(cl_command_queue q, cl_mem src, cl_mem dst, size_t src_offset,
                                         size_t dst_offset, size_t size, cl_uint nwait, const cl_event* wait,
                                         cl_event* event) {
  cl_int err = check_buf_cmd(q, src, nwait, wait);
  if (err != CL_SUCCESS) return err;
  err = check_buf_cmd(q, dst, 0, nullptr);
  if (err != CL_SUCCESS) return err;
  if (size == 0 || !in_range(src_offset, size, src->size) || !in_range(dst_offset, size, dst->size))
    return CL_INVALID_VALUE;
  char* s = src->data + src_offset;
  char* d = dst->data + dst_offset;
  if (s < d + size && d < s + size) return CL_MEM_COPY_OVERLAP;
  return enqueue(q, CL_COMMAND_COPY_BUFFER, nwait, wait, event, false, [=] {
    memmove(d, s, size);
    return CL_SUCCESS;
  }, {src, dst});
}

GPUEMU_EXPORT cl_int clEnqueueFillBuffer(cl_command_queue q, cl_mem m, const void* pattern, size_t pattern_size,
                                         size_t offset, size_t size, cl_uint nwait, const cl_event* wait,
                                         cl_event* event) {
  cl_int err = check_buf_cmd(q, m, nwait, wait);
  if (err != CL_SUCCESS) return err;
  if (!pattern || pattern_size == 0 || pattern_size > 128 || (pattern_size & (pattern_size - 1)))
    return CL_INVALID_VALUE;
  if (offset % pattern_size || size % pattern_size || !in_range(offset, size, m->size)) return CL_INVALID_VALUE;
  std::vector<uint8_t> pat((const uint8_t*)pattern, (const uint8_t*)pattern + pattern_size);
  char* dst = m->data + offset;
  return enqueue(q, CL_COMMAND_FILL_BUFFER, nwait, wait, event, false, [=] {
    if (pattern_size == 1) {
      memset(dst, pat[0], size);
    } else {
      for (size_t i = 0; i < size; i += pattern_size) memcpy(dst + i, pat.data(), pattern_size);
    }
    return CL_SUCCESS;
  }, {m});
}

// --- Rectangles ------------------------------------------------------------
struct Rect {
  size_t origin[3], region[3], row_pitch, slice_pitch;
};

static cl_int rect_normalize(const size_t* origin, const size_t* region, size_t& rp, size_t& sp) {
  if (!origin || !region || !region[0] || !region[1] || !region[2]) return CL_INVALID_VALUE;
  if (rp == 0) rp = region[0];
  else if (rp < region[0]) return CL_INVALID_VALUE;
  if (sp == 0) sp = region[1] * rp;
  else if (sp < region[1] * rp || sp % rp) return CL_INVALID_VALUE;
  return CL_SUCCESS;
}

static size_t rect_extent(const size_t* origin, const size_t* region, size_t rp, size_t sp) {
  return (origin[2] + region[2] - 1) * sp + (origin[1] + region[1] - 1) * rp + origin[0] + region[0];
}

static void rect_copy(char* dst, const size_t* dorg, size_t drp, size_t dsp, const char* src, const size_t* sorg,
                      size_t srp, size_t ssp, const size_t* region) {
  for (size_t z = 0; z < region[2]; z++)
    for (size_t y = 0; y < region[1]; y++) {
      char* d = dst + (dorg[2] + z) * dsp + (dorg[1] + y) * drp + dorg[0];
      const char* s = src + (sorg[2] + z) * ssp + (sorg[1] + y) * srp + sorg[0];
      memmove(d, s, region[0]);
    }
}

GPUEMU_EXPORT cl_int clEnqueueReadBufferRect(cl_command_queue q, cl_mem m, cl_bool blocking, const size_t* buffer_origin,
                                             const size_t* host_origin, const size_t* region, size_t brp, size_t bsp,
                                             size_t hrp, size_t hsp, void* ptr, cl_uint nwait, const cl_event* wait,
                                             cl_event* event) {
  cl_int err = check_buf_cmd(q, m, nwait, wait);
  if (err != CL_SUCCESS) return err;
  if (!ptr) return CL_INVALID_VALUE;
  if ((err = rect_normalize(buffer_origin, region, brp, bsp)) != CL_SUCCESS) return err;
  if ((err = rect_normalize(host_origin, region, hrp, hsp)) != CL_SUCCESS) return err;
  if (rect_extent(buffer_origin, region, brp, bsp) > m->size) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS)) return CL_INVALID_OPERATION;
  std::array<size_t, 3> bo{buffer_origin[0], buffer_origin[1], buffer_origin[2]};
  std::array<size_t, 3> ho{host_origin[0], host_origin[1], host_origin[2]};
  std::array<size_t, 3> rg{region[0], region[1], region[2]};
  char* base = m->data;
  return enqueue(q, CL_COMMAND_READ_BUFFER_RECT, nwait, wait, event, blocking, [=] {
    rect_copy((char*)ptr, ho.data(), hrp, hsp, base, bo.data(), brp, bsp, rg.data());
    return CL_SUCCESS;
  }, {m});
}

GPUEMU_EXPORT cl_int clEnqueueWriteBufferRect(cl_command_queue q, cl_mem m, cl_bool blocking,
                                              const size_t* buffer_origin, const size_t* host_origin,
                                              const size_t* region, size_t brp, size_t bsp, size_t hrp, size_t hsp,
                                              const void* ptr, cl_uint nwait, const cl_event* wait, cl_event* event) {
  cl_int err = check_buf_cmd(q, m, nwait, wait);
  if (err != CL_SUCCESS) return err;
  if (!ptr) return CL_INVALID_VALUE;
  if ((err = rect_normalize(buffer_origin, region, brp, bsp)) != CL_SUCCESS) return err;
  if ((err = rect_normalize(host_origin, region, hrp, hsp)) != CL_SUCCESS) return err;
  if (rect_extent(buffer_origin, region, brp, bsp) > m->size) return CL_INVALID_VALUE;
  if (m->flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS)) return CL_INVALID_OPERATION;
  std::array<size_t, 3> bo{buffer_origin[0], buffer_origin[1], buffer_origin[2]};
  std::array<size_t, 3> ho{host_origin[0], host_origin[1], host_origin[2]};
  std::array<size_t, 3> rg{region[0], region[1], region[2]};
  char* base = m->data;
  return enqueue(q, CL_COMMAND_WRITE_BUFFER_RECT, nwait, wait, event, blocking, [=] {
    rect_copy(base, bo.data(), brp, bsp, (const char*)ptr, ho.data(), hrp, hsp, rg.data());
    return CL_SUCCESS;
  }, {m});
}

GPUEMU_EXPORT cl_int clEnqueueCopyBufferRect(cl_command_queue q, cl_mem src, cl_mem dst, const size_t* src_origin,
                                             const size_t* dst_origin, const size_t* region, size_t srp, size_t ssp,
                                             size_t drp, size_t dsp, cl_uint nwait, const cl_event* wait,
                                             cl_event* event) {
  cl_int err = check_buf_cmd(q, src, nwait, wait);
  if (err != CL_SUCCESS) return err;
  if ((err = check_buf_cmd(q, dst, 0, nullptr)) != CL_SUCCESS) return err;
  if ((err = rect_normalize(src_origin, region, srp, ssp)) != CL_SUCCESS) return err;
  if ((err = rect_normalize(dst_origin, region, drp, dsp)) != CL_SUCCESS) return err;
  if (rect_extent(src_origin, region, srp, ssp) > src->size || rect_extent(dst_origin, region, drp, dsp) > dst->size)
    return CL_INVALID_VALUE;
  if (src == dst && srp == drp && ssp == dsp) {
    // Chevauchement (test simplifié sur les étendues linéaires)
    size_t s0 = src_origin[2] * ssp + src_origin[1] * srp + src_origin[0];
    size_t d0 = dst_origin[2] * dsp + dst_origin[1] * drp + dst_origin[0];
    size_t s1 = rect_extent(src_origin, region, srp, ssp), d1 = rect_extent(dst_origin, region, drp, dsp);
    if (s0 < d1 && d0 < s1) return CL_MEM_COPY_OVERLAP;
  }
  std::array<size_t, 3> so{src_origin[0], src_origin[1], src_origin[2]};
  std::array<size_t, 3> dor{dst_origin[0], dst_origin[1], dst_origin[2]};
  std::array<size_t, 3> rg{region[0], region[1], region[2]};
  char* sb = src->data;
  char* db = dst->data;
  return enqueue(q, CL_COMMAND_COPY_BUFFER_RECT, nwait, wait, event, false, [=] {
    rect_copy(db, dor.data(), drp, dsp, sb, so.data(), srp, ssp, rg.data());
    return CL_SUCCESS;
  }, {src, dst});
}

// --- Projection (map/unmap) -----------------------------------------------
GPUEMU_EXPORT void* clEnqueueMapBuffer(cl_command_queue q, cl_mem m, cl_bool blocking, cl_map_flags map_flags,
                                       size_t offset, size_t size, cl_uint nwait, const cl_event* wait,
                                       cl_event* event, cl_int* errcode_ret) {
  cl_int err = check_buf_cmd(q, m, nwait, wait);
  if (err != CL_SUCCESS) return set_err<void>(errcode_ret, err);
  if (size == 0 || !in_range(offset, size, m->size)) return set_err<void>(errcode_ret, CL_INVALID_VALUE);
  if (map_flags & ~(cl_map_flags)(CL_MAP_READ | CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION))
    return set_err<void>(errcode_ret, CL_INVALID_VALUE);
  if ((map_flags & CL_MAP_WRITE_INVALIDATE_REGION) && (map_flags & (CL_MAP_READ | CL_MAP_WRITE)))
    return set_err<void>(errcode_ret, CL_INVALID_VALUE);
  if ((map_flags & CL_MAP_READ) && (m->flags & (CL_MEM_HOST_WRITE_ONLY | CL_MEM_HOST_NO_ACCESS)))
    return set_err<void>(errcode_ret, CL_INVALID_OPERATION);
  if ((map_flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) &&
      (m->flags & (CL_MEM_HOST_READ_ONLY | CL_MEM_HOST_NO_ACCESS)))
    return set_err<void>(errcode_ret, CL_INVALID_OPERATION);
  void* p = m->data + offset;
  m->map_count++;
  err = enqueue(q, CL_COMMAND_MAP_BUFFER, nwait, wait, event, blocking, nullptr, {m});
  if (err != CL_SUCCESS) {
    m->map_count--;
    return set_err<void>(errcode_ret, err);
  }
  return set_err(errcode_ret, CL_SUCCESS, p);
}

GPUEMU_EXPORT cl_int clEnqueueUnmapMemObject(cl_command_queue q, cl_mem m, void* mapped_ptr, cl_uint nwait,
                                             const cl_event* wait, cl_event* event) {
  cl_int err = check_buf_cmd(q, m, nwait, wait);
  if (err != CL_SUCCESS) return err;
  if (!mapped_ptr || (char*)mapped_ptr < m->data || (char*)mapped_ptr >= m->data + m->size) return CL_INVALID_VALUE;
  if (m->map_count.load() <= 0) return CL_INVALID_VALUE;
  m->map_count--;
  return enqueue(q, CL_COMMAND_UNMAP_MEM_OBJECT, nwait, wait, event, false, nullptr, {m});
}

GPUEMU_EXPORT cl_int clEnqueueMigrateMemObjects(cl_command_queue q, cl_uint num_mem_objects, const cl_mem* mem_objects,
                                                cl_mem_migration_flags flags, cl_uint nwait, const cl_event* wait,
                                                cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (num_mem_objects == 0 || !mem_objects) return CL_INVALID_VALUE;
  if (flags & ~(cl_mem_migration_flags)(CL_MIGRATE_MEM_OBJECT_HOST | CL_MIGRATE_MEM_OBJECT_CONTENT_UNDEFINED))
    return CL_INVALID_VALUE;
  std::vector<cl_mem> mems;
  for (cl_uint i = 0; i < num_mem_objects; i++) {
    if (!valid_mem(mem_objects[i])) return CL_INVALID_MEM_OBJECT;
    if (mem_objects[i]->ctx != q->ctx) return CL_INVALID_CONTEXT;
    mems.push_back(mem_objects[i]);
  }
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_MIGRATE_MEM_OBJECTS, nwait, wait, event, false, nullptr, mems);
}

// ===========================================================================
// SVM (mémoire virtuelle partagée) : la mémoire hôte est directement partagée
// ===========================================================================
GPUEMU_EXPORT void* clSVMAlloc(cl_context context, cl_svm_mem_flags flags, size_t size, cl_uint alignment) {
  if (!valid_obj(context, MAGIC_CONTEXT) || size == 0) return nullptr;
  const cl_svm_mem_flags known = CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY |
                                 CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_SVM_ATOMICS;
  if (flags & ~known) return nullptr;
  if ((flags & CL_MEM_SVM_ATOMICS) && !(flags & CL_MEM_SVM_FINE_GRAIN_BUFFER)) return nullptr;
  cl_device_svm_capabilities caps = ~(cl_device_svm_capabilities)0;
  cl_ulong max_alloc = 0;
  for (auto d : context->devices) {
    caps &= d->svm_caps;
    max_alloc = std::max(max_alloc, d->max_alloc);
  }
  if (!(caps & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER)) return nullptr;
  if ((flags & CL_MEM_SVM_FINE_GRAIN_BUFFER) && !(caps & CL_DEVICE_SVM_FINE_GRAIN_BUFFER)) return nullptr;
  if ((flags & CL_MEM_SVM_ATOMICS) && !(caps & CL_DEVICE_SVM_ATOMICS)) return nullptr;
  if (size > max_alloc) return nullptr;
  if (alignment & (alignment - 1)) return nullptr;
  if (alignment > 4096) return nullptr;
  bool mm = false;
  size_t ab = 0;
  char* p = alloc_storage(size, &mm, &ab);
  if (!p) return nullptr;
  {
    std::lock_guard<std::mutex> lk(context->mtx);
    context->svm[(uintptr_t)p] = size;
  }
  ptx::mem_register(p, size, ptx::MemKind::Host);
  int dev = context->devices[0]->emu->index;
  if (dev < shm::kMaxDevices) g_dev_alloc[dev] += (int64_t)size;
  shm::add_mem(dev, (int64_t)size);
  return p;
}

GPUEMU_EXPORT void clSVMFree(cl_context context, void* svm_pointer) {
  if (!valid_obj(context, MAGIC_CONTEXT) || !svm_pointer) return;
  size_t size = 0;
  {
    std::lock_guard<std::mutex> lk(context->mtx);
    auto it = context->svm.find((uintptr_t)svm_pointer);
    if (it == context->svm.end()) return;
    size = it->second;
    context->svm.erase(it);
  }
  ptx::mem_unregister(svm_pointer);
  size_t n = (size + 4095) & ~(size_t)4095;
  free_storage((char*)svm_pointer, n >= (1u << 20), n);
  int dev = context->devices[0]->emu->index;
  if (dev < shm::kMaxDevices) g_dev_alloc[dev] -= (int64_t)size;
  shm::add_mem(dev, -(int64_t)size);
}

GPUEMU_EXPORT cl_int clEnqueueSVMFree(cl_command_queue q, cl_uint num_svm_pointers, void* svm_pointers[],
                                      cl_svm_free_fn pfn_free_func, void* user_data, cl_uint nwait,
                                      const cl_event* wait, cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if ((num_svm_pointers == 0) != (svm_pointers == nullptr)) return CL_INVALID_VALUE;
  for (cl_uint i = 0; i < num_svm_pointers; i++)
    if (!svm_pointers[i]) return CL_INVALID_VALUE;
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;
  std::vector<void*> ptrs(svm_pointers, svm_pointers + num_svm_pointers);
  cl_context ctx = q->ctx;
  return enqueue(q, CL_COMMAND_SVM_FREE, nwait, wait, event, false, [=]() mutable {
    if (pfn_free_func) pfn_free_func(q, (cl_uint)ptrs.size(), ptrs.data(), user_data);
    else
      for (void* p : ptrs) clSVMFree(ctx, p);
    return CL_SUCCESS;
  });
}

GPUEMU_EXPORT cl_int clEnqueueSVMMemcpy(cl_command_queue q, cl_bool blocking, void* dst_ptr, const void* src_ptr,
                                        size_t size, cl_uint nwait, const cl_event* wait, cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (!dst_ptr || !src_ptr) return CL_INVALID_VALUE;
  const char* s = (const char*)src_ptr;
  char* d = (char*)dst_ptr;
  if (s < d + size && d < s + size && size) return CL_MEM_COPY_OVERLAP;
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_SVM_MEMCPY, nwait, wait, event, blocking, [=] {
    memcpy(d, s, size);
    return CL_SUCCESS;
  });
}

GPUEMU_EXPORT cl_int clEnqueueSVMMemFill(cl_command_queue q, void* svm_ptr, const void* pattern, size_t pattern_size,
                                         size_t size, cl_uint nwait, const cl_event* wait, cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (!svm_ptr || !pattern || pattern_size == 0 || pattern_size > 128 || (pattern_size & (pattern_size - 1)))
    return CL_INVALID_VALUE;
  if ((uintptr_t)svm_ptr % pattern_size || size % pattern_size) return CL_INVALID_VALUE;
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;
  std::vector<uint8_t> pat((const uint8_t*)pattern, (const uint8_t*)pattern + pattern_size);
  char* dst = (char*)svm_ptr;
  return enqueue(q, CL_COMMAND_SVM_MEMFILL, nwait, wait, event, false, [=] {
    for (size_t i = 0; i < size; i += pattern_size) memcpy(dst + i, pat.data(), pattern_size);
    return CL_SUCCESS;
  });
}

GPUEMU_EXPORT cl_int clEnqueueSVMMap(cl_command_queue q, cl_bool blocking, cl_map_flags flags, void* svm_ptr,
                                     size_t size, cl_uint nwait, const cl_event* wait, cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (!svm_ptr || size == 0) return CL_INVALID_VALUE;
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_SVM_MAP, nwait, wait, event, blocking, nullptr);
}

GPUEMU_EXPORT cl_int clEnqueueSVMUnmap(cl_command_queue q, void* svm_ptr, cl_uint nwait, const cl_event* wait,
                                       cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (!svm_ptr) return CL_INVALID_VALUE;
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_SVM_UNMAP, nwait, wait, event, false, nullptr);
}

GPUEMU_EXPORT cl_int clEnqueueSVMMigrateMem(cl_command_queue q, cl_uint num_svm_pointers, const void** svm_pointers,
                                            const size_t* sizes, cl_mem_migration_flags flags, cl_uint nwait,
                                            const cl_event* wait, cl_event* event) {
  if (!valid_obj(q, MAGIC_QUEUE)) return CL_INVALID_COMMAND_QUEUE;
  if (num_svm_pointers == 0 || !svm_pointers) return CL_INVALID_VALUE;
  cl_int err = check_wait_list(q->ctx, nwait, wait);
  if (err != CL_SUCCESS) return err;
  return enqueue(q, CL_COMMAND_SVM_MIGRATE_MEM, nwait, wait, event, false, nullptr);
}
