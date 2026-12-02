// gpuemu — OpenCL : table de répartition ICD, fonctions d'interopérabilité
// (GL/EGL : non prises en charge) et clGetExtensionFunctionAddress.
//
// L'ordre des entrées reproduit exactement struct _cl_icd_dispatch
// (CL/cl_icd.h, Khronos) : un chargeur ICD appelle obj->dispatch->clXxx(...).
#include <string_view>

#include "ocl_internal.h"

using namespace gpuemu;
using namespace gpuemu::ocl;

typedef unsigned int cl_GLuint_;
typedef int cl_GLint_;
typedef unsigned int cl_GLenum_;
typedef void* cl_GLsync_;

// ---------------------------------------------------------------------------
// Interopérabilité GL / EGL (cl_gl.h, cl_egl.h) : exportées par le chargeur
// ocl-icd, donc exportées ici aussi pour que les programmes se lient ; elles
// échouent proprement (aucun appareil ne gère cl_khr_gl_sharing).
// ---------------------------------------------------------------------------
extern "C" {
GPUEMU_EXPORT cl_mem clCreateFromGLBuffer(cl_context, cl_mem_flags, cl_GLuint_, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
GPUEMU_EXPORT cl_mem clCreateFromGLTexture(cl_context, cl_mem_flags, cl_GLenum_, cl_GLint_, cl_GLuint_, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
GPUEMU_EXPORT cl_mem clCreateFromGLTexture2D(cl_context, cl_mem_flags, cl_GLenum_, cl_GLint_, cl_GLuint_, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
GPUEMU_EXPORT cl_mem clCreateFromGLTexture3D(cl_context, cl_mem_flags, cl_GLenum_, cl_GLint_, cl_GLuint_, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
GPUEMU_EXPORT cl_mem clCreateFromGLRenderbuffer(cl_context, cl_mem_flags, cl_GLuint_, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
GPUEMU_EXPORT cl_int clGetGLObjectInfo(cl_mem, cl_uint*, cl_GLuint_*) { return CL_INVALID_MEM_OBJECT; }
GPUEMU_EXPORT cl_int clGetGLTextureInfo(cl_mem, cl_uint, size_t, void*, size_t*) { return CL_INVALID_MEM_OBJECT; }
GPUEMU_EXPORT cl_int clEnqueueAcquireGLObjects(cl_command_queue, cl_uint, const cl_mem*, cl_uint, const cl_event*,
                                               cl_event*) {
  return CL_INVALID_CONTEXT;
}
GPUEMU_EXPORT cl_int clEnqueueReleaseGLObjects(cl_command_queue, cl_uint, const cl_mem*, cl_uint, const cl_event*,
                                               cl_event*) {
  return CL_INVALID_CONTEXT;
}
GPUEMU_EXPORT cl_int clGetGLContextInfoKHR(const cl_context_properties*, cl_uint, size_t, void*, size_t* ret) {
  if (ret) *ret = 0;
  return CL_INVALID_OPERATION;
}
GPUEMU_EXPORT cl_event clCreateEventFromGLsyncKHR(cl_context, cl_GLsync_, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
GPUEMU_EXPORT cl_mem clCreateFromEGLImageKHR(cl_context, void*, void*, cl_mem_flags, const intptr_t*, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
GPUEMU_EXPORT cl_int clEnqueueAcquireEGLObjectsKHR(cl_command_queue, cl_uint, const cl_mem*, cl_uint,
                                                   const cl_event*, cl_event*) {
  return CL_INVALID_CONTEXT;
}
GPUEMU_EXPORT cl_int clEnqueueReleaseEGLObjectsKHR(cl_command_queue, cl_uint, const cl_mem*, cl_uint,
                                                   const cl_event*, cl_event*) {
  return CL_INVALID_CONTEXT;
}
GPUEMU_EXPORT cl_event clCreateEventFromEGLSyncKHR(cl_context, void*, void*, cl_int* err) {
  if (err) *err = CL_INVALID_CONTEXT;
  return nullptr;
}
// cl_ext_device_fission (OpenCL 1.1)
GPUEMU_EXPORT cl_int clCreateSubDevicesEXT(cl_device_id dev, const cl_ulong*, cl_uint, cl_device_id*, cl_uint*) {
  return valid_device(dev) ? CL_INVALID_VALUE : CL_INVALID_DEVICE;
}
GPUEMU_EXPORT cl_int clRetainDeviceEXT(cl_device_id dev) { return valid_device(dev) ? CL_SUCCESS : CL_INVALID_DEVICE; }
GPUEMU_EXPORT cl_int clReleaseDeviceEXT(cl_device_id dev) { return valid_device(dev) ? CL_SUCCESS : CL_INVALID_DEVICE; }
}

// Entrées D3D / DX9 (Windows) : jamais appelées sous Linux
static cl_int icd_unsupported() { return CL_INVALID_OPERATION; }
static void* icd_unsupported_ptr() { return nullptr; }

#define E(f) (void*)&f
#define U (void*)&icd_unsupported
#define UP (void*)&icd_unsupported_ptr

static void* const kDispatch[] = {
    /* OpenCL 1.0 */
    E(clGetPlatformIDs), E(clGetPlatformInfo), E(clGetDeviceIDs), E(clGetDeviceInfo), E(clCreateContext),
    E(clCreateContextFromType), E(clRetainContext), E(clReleaseContext), E(clGetContextInfo),
    E(clCreateCommandQueue), E(clRetainCommandQueue), E(clReleaseCommandQueue), E(clGetCommandQueueInfo),
    E(clSetCommandQueueProperty), E(clCreateBuffer), E(clCreateImage2D), E(clCreateImage3D), E(clRetainMemObject),
    E(clReleaseMemObject), E(clGetSupportedImageFormats), E(clGetMemObjectInfo), E(clGetImageInfo),
    E(clCreateSampler), E(clRetainSampler), E(clReleaseSampler), E(clGetSamplerInfo),
    E(clCreateProgramWithSource), E(clCreateProgramWithBinary), E(clRetainProgram), E(clReleaseProgram),
    E(clBuildProgram), E(clUnloadCompiler), E(clGetProgramInfo), E(clGetProgramBuildInfo), E(clCreateKernel),
    E(clCreateKernelsInProgram), E(clRetainKernel), E(clReleaseKernel), E(clSetKernelArg), E(clGetKernelInfo),
    E(clGetKernelWorkGroupInfo), E(clWaitForEvents), E(clGetEventInfo), E(clRetainEvent), E(clReleaseEvent),
    E(clGetEventProfilingInfo), E(clFlush), E(clFinish), E(clEnqueueReadBuffer), E(clEnqueueWriteBuffer),
    E(clEnqueueCopyBuffer), E(clEnqueueReadImage), E(clEnqueueWriteImage), E(clEnqueueCopyImage),
    E(clEnqueueCopyImageToBuffer), E(clEnqueueCopyBufferToImage), E(clEnqueueMapBuffer), E(clEnqueueMapImage),
    E(clEnqueueUnmapMemObject), E(clEnqueueNDRangeKernel), E(clEnqueueTask), E(clEnqueueNativeKernel),
    E(clEnqueueMarker), E(clEnqueueWaitForEvents), E(clEnqueueBarrier), E(clGetExtensionFunctionAddress),
    E(clCreateFromGLBuffer), E(clCreateFromGLTexture2D), E(clCreateFromGLTexture3D), E(clCreateFromGLRenderbuffer),
    E(clGetGLObjectInfo), E(clGetGLTextureInfo), E(clEnqueueAcquireGLObjects), E(clEnqueueReleaseGLObjects),
    E(clGetGLContextInfoKHR),
    /* cl_khr_d3d10_sharing */
    U, UP, UP, UP, U, U,
    /* OpenCL 1.1 */
    E(clSetEventCallback), E(clCreateSubBuffer), E(clSetMemObjectDestructorCallback), E(clCreateUserEvent),
    E(clSetUserEventStatus), E(clEnqueueReadBufferRect), E(clEnqueueWriteBufferRect), E(clEnqueueCopyBufferRect),
    /* cl_ext_device_fission */
    E(clCreateSubDevicesEXT), E(clRetainDeviceEXT), E(clReleaseDeviceEXT),
    /* cl_khr_gl_event */
    E(clCreateEventFromGLsyncKHR),
    /* OpenCL 1.2 */
    E(clCreateSubDevices), E(clRetainDevice), E(clReleaseDevice), E(clCreateImage),
    E(clCreateProgramWithBuiltInKernels), E(clCompileProgram), E(clLinkProgram), E(clUnloadPlatformCompiler),
    E(clGetKernelArgInfo), E(clEnqueueFillBuffer), E(clEnqueueFillImage), E(clEnqueueMigrateMemObjects),
    E(clEnqueueMarkerWithWaitList), E(clEnqueueBarrierWithWaitList), E(clGetExtensionFunctionAddressForPlatform),
    E(clCreateFromGLTexture),
    /* cl_khr_d3d11_sharing */
    U, UP, UP, UP, UP, U, U,
    /* cl_khr_dx9_media_sharing */
    U, U, U,
    /* cl_khr_egl_image */
    E(clCreateFromEGLImageKHR), E(clEnqueueAcquireEGLObjectsKHR), E(clEnqueueReleaseEGLObjectsKHR),
    /* cl_khr_egl_event */
    E(clCreateEventFromEGLSyncKHR),
    /* OpenCL 2.0 */
    E(clCreateCommandQueueWithProperties), E(clCreatePipe), E(clGetPipeInfo), E(clSVMAlloc), E(clSVMFree),
    E(clEnqueueSVMFree), E(clEnqueueSVMMemcpy), E(clEnqueueSVMMemFill), E(clEnqueueSVMMap), E(clEnqueueSVMUnmap),
    E(clCreateSamplerWithProperties), E(clSetKernelArgSVMPointer), E(clSetKernelExecInfo),
    /* cl_khr_sub_groups */
    E(clGetKernelSubGroupInfoKHR),
    /* OpenCL 2.1 */
    E(clCloneKernel), E(clCreateProgramWithIL), E(clEnqueueSVMMigrateMem), E(clGetDeviceAndHostTimer),
    E(clGetHostTimer), E(clGetKernelSubGroupInfo), E(clSetDefaultDeviceCommandQueue),
    /* OpenCL 2.2 */
    E(clSetProgramReleaseCallback), E(clSetProgramSpecializationConstant),
    /* OpenCL 3.0 */
    E(clCreateBufferWithProperties), E(clCreateImageWithProperties), E(clSetContextDestructorCallback),
};
// 66 (1.0) + 9 (GL) + 6 + 8 + 3 + 1 + 16 + 7 + 3 + 3 + 1 + 13 + 1 + 7 + 2 + 3
static_assert(sizeof(kDispatch) / sizeof(kDispatch[0]) == 149, "table ICD incomplète");

const void* gpuemu::ocl::icd_dispatch_table() { return kDispatch; }

// ---------------------------------------------------------------------------
// Fonctions d'extension
// ---------------------------------------------------------------------------
static void* ext_function(const char* name) {
  if (!name) return nullptr;
  struct Ent {
    const char* n;
    void* f;
  };
  static const Ent tab[] = {
      {"clIcdGetPlatformIDsKHR", E(clIcdGetPlatformIDsKHR)},
      {"clGetKernelSuggestedLocalWorkSizeKHR", E(clGetKernelSuggestedLocalWorkSizeKHR)},
      {"clCreateCommandQueueWithPropertiesKHR", E(clCreateCommandQueueWithPropertiesKHR)},
      {"clGetKernelSubGroupInfoKHR", E(clGetKernelSubGroupInfoKHR)},
      {"clCreateSubDevicesEXT", E(clCreateSubDevicesEXT)},
      {"clRetainDeviceEXT", E(clRetainDeviceEXT)},
      {"clReleaseDeviceEXT", E(clReleaseDeviceEXT)},
  };
  for (auto& e : tab)
    if (std::string_view(e.n) == name) return e.f;
  return nullptr;
}

GPUEMU_EXPORT void* clGetExtensionFunctionAddressForPlatform(cl_platform_id platform, const char* func_name) {
  if (platform && !valid_platform(platform)) return nullptr;
  return ext_function(func_name);
}

GPUEMU_EXPORT void* clGetExtensionFunctionAddress(const char* func_name) { return ext_function(func_name); }
