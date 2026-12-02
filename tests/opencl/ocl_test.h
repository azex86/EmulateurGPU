/* gpuemu — aides communes aux tests OpenCL (C99) */
#ifndef GPUEMU_OCL_TEST_H
#define GPUEMU_OCL_TEST_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cl_types.h"

static inline const char* cl_err_name(cl_int e) {
  switch (e) {
#define C(x) \
  case x: return #x;
    C(CL_SUCCESS) C(CL_DEVICE_NOT_FOUND) C(CL_COMPILER_NOT_AVAILABLE) C(CL_MEM_OBJECT_ALLOCATION_FAILURE)
    C(CL_OUT_OF_RESOURCES) C(CL_OUT_OF_HOST_MEMORY) C(CL_PROFILING_INFO_NOT_AVAILABLE) C(CL_BUILD_PROGRAM_FAILURE)
    C(CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST) C(CL_INVALID_VALUE) C(CL_INVALID_PLATFORM) C(CL_INVALID_DEVICE)
    C(CL_INVALID_CONTEXT) C(CL_INVALID_COMMAND_QUEUE) C(CL_INVALID_MEM_OBJECT) C(CL_INVALID_BINARY)
    C(CL_INVALID_BUILD_OPTIONS) C(CL_INVALID_PROGRAM) C(CL_INVALID_PROGRAM_EXECUTABLE) C(CL_INVALID_KERNEL_NAME)
    C(CL_INVALID_KERNEL) C(CL_INVALID_ARG_INDEX) C(CL_INVALID_ARG_VALUE) C(CL_INVALID_ARG_SIZE)
    C(CL_INVALID_KERNEL_ARGS) C(CL_INVALID_WORK_DIMENSION) C(CL_INVALID_WORK_GROUP_SIZE)
    C(CL_INVALID_WORK_ITEM_SIZE) C(CL_INVALID_GLOBAL_OFFSET) C(CL_INVALID_EVENT_WAIT_LIST) C(CL_INVALID_EVENT)
    C(CL_INVALID_OPERATION) C(CL_INVALID_BUFFER_SIZE) C(CL_INVALID_GLOBAL_WORK_SIZE) C(CL_PLATFORM_NOT_FOUND_KHR)
    C(CL_KERNEL_ARG_INFO_NOT_AVAILABLE) C(CL_LINK_PROGRAM_FAILURE) C(CL_COMPILE_PROGRAM_FAILURE)
#undef C
    default: return "?";
  }
}

#define CHECK(x)                                                                                    \
  do {                                                                                              \
    cl_int _e = (x);                                                                                \
    if (_e != CL_SUCCESS) {                                                                         \
      fprintf(stderr, "%s:%d: %s -> %d (%s)\n", __FILE__, __LINE__, #x, _e, cl_err_name(_e));       \
      exit(1);                                                                                      \
    }                                                                                               \
  } while (0)

#define CHECK_ERR(e, what)                                                                          \
  do {                                                                                              \
    if ((e) != CL_SUCCESS) {                                                                        \
      fprintf(stderr, "%s:%d: %s -> %d (%s)\n", __FILE__, __LINE__, what, (int)(e), cl_err_name(e)); \
      exit(1);                                                                                      \
    }                                                                                               \
  } while (0)

/* Contexte minimal : première plateforme (ou celle dont le nom contient
 * $OCL_PLATFORM), premier appareil. */
typedef struct {
  cl_platform_id plat;
  cl_device_id dev;
  cl_context ctx;
  cl_command_queue q;
  char name[256];
} ocl_env;

static inline void ocl_init(ocl_env* e, cl_command_queue_properties qprops) {
  cl_uint np = 0;
  cl_int err = clGetPlatformIDs(0, NULL, &np);
  if (err != CL_SUCCESS || np == 0) {
    fprintf(stderr, "aucune plateforme OpenCL (%s) : définissez GPUEMU_GPUS\n", cl_err_name(err));
    exit(77);
  }
  cl_platform_id ps[16];
  if (np > 16) np = 16;
  CHECK(clGetPlatformIDs(np, ps, NULL));
  const char* want = getenv("OCL_PLATFORM");
  e->plat = ps[0];
  for (cl_uint i = 0; want && i < np; i++) {
    char n[256];
    clGetPlatformInfo(ps[i], CL_PLATFORM_NAME, sizeof n, n, NULL);
    if (strstr(n, want)) e->plat = ps[i];
  }
  CHECK(clGetDeviceIDs(e->plat, CL_DEVICE_TYPE_GPU, 1, &e->dev, NULL));
  clGetDeviceInfo(e->dev, CL_DEVICE_NAME, sizeof e->name, e->name, NULL);
  e->ctx = clCreateContext(NULL, 1, &e->dev, NULL, NULL, &err);
  CHECK_ERR(err, "clCreateContext");
  cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, qprops, 0};
  e->q = clCreateCommandQueueWithProperties(e->ctx, e->dev, props, &err);
  CHECK_ERR(err, "clCreateCommandQueueWithProperties");
}

static inline void ocl_release(ocl_env* e) {
  clReleaseCommandQueue(e->q);
  clReleaseContext(e->ctx);
}

/* Construit un programme ; affiche le journal en cas d'échec. */
static inline cl_program ocl_build(ocl_env* e, const char* src, const char* opts) {
  cl_int err;
  cl_program p = clCreateProgramWithSource(e->ctx, 1, &src, NULL, &err);
  CHECK_ERR(err, "clCreateProgramWithSource");
  err = clBuildProgram(p, 1, &e->dev, opts, NULL, NULL);
  size_t n = 0;
  clGetProgramBuildInfo(p, e->dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
  char* log = (char*)malloc(n + 1);
  clGetProgramBuildInfo(p, e->dev, CL_PROGRAM_BUILD_LOG, n, log, NULL);
  log[n] = 0;
  if (err != CL_SUCCESS) {
    fprintf(stderr, "échec de construction (%s) :\n%s\n", cl_err_name(err), log);
    exit(1);
  }
  if (getenv("OCL_SHOW_LOG") && n > 1) fprintf(stderr, "journal :\n%s\n", log);
  free(log);
  return p;
}

static int g_failures __attribute__((unused)) = 0;

/* Exécute fn(env) pour chaque appareil de chaque plateforme (ou seulement
 * ceux dont la plateforme contient $OCL_PLATFORM). Renvoie le code de sortie. */
typedef void (*ocl_test_fn)(ocl_env* e);
static inline int ocl_run_all(const char* test, ocl_test_fn fn, cl_command_queue_properties qprops) {
  cl_uint np = 0;
  if (clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) {
    fprintf(stderr, "%s : aucune plateforme OpenCL (définissez GPUEMU_GPUS)\n", test);
    return 77;
  }
  cl_platform_id ps[16];
  if (np > 16) np = 16;
  clGetPlatformIDs(np, ps, NULL);
  const char* want = getenv("OCL_PLATFORM");
  int ran = 0;
  for (cl_uint i = 0; i < np; i++) {
    char pn[256];
    clGetPlatformInfo(ps[i], CL_PLATFORM_NAME, sizeof pn, pn, NULL);
    if (want && !strstr(pn, want)) continue;
    cl_uint nd = 0;
    clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_ALL, 0, NULL, &nd);
    cl_device_id ds[16];
    if (nd > 16) nd = 16;
    clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_ALL, nd, ds, NULL);
    for (cl_uint j = 0; j < nd; j++) {
      ocl_env e;
      cl_int err;
      e.plat = ps[i];
      e.dev = ds[j];
      clGetDeviceInfo(e.dev, CL_DEVICE_NAME, sizeof e.name, e.name, NULL);
      e.ctx = clCreateContext(NULL, 1, &e.dev, NULL, NULL, &err);
      CHECK_ERR(err, "clCreateContext");
      cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, qprops, 0};
      e.q = clCreateCommandQueueWithProperties(e.ctx, e.dev, props, &err);
      CHECK_ERR(err, "clCreateCommandQueueWithProperties");
      int before = g_failures;
      fn(&e);
      printf("[%s] %-34s %s\n", test, e.name, g_failures == before ? "OK" : "ÉCHEC");
      fflush(stdout);
      ocl_release(&e);
      ran++;
    }
  }
  return g_failures ? 1 : (ran ? 0 : 77);
}
#define EXPECT(cond, ...)                         \
  do {                                            \
    if (!(cond)) {                                \
      fprintf(stderr, "ÉCHEC %s:%d : ", __FILE__, __LINE__); \
      fprintf(stderr, __VA_ARGS__);               \
      fprintf(stderr, "\n");                      \
      g_failures++;                               \
    }                                             \
  } while (0)

#endif
