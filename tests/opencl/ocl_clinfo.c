/* gpuemu — mini « clinfo » : plateformes, appareils et leurs propriétés */
#include "ocl_test.h"

static void pstr(cl_device_id d, cl_device_info p, const char* label) {
  size_t n = 0;
  if (clGetDeviceInfo(d, p, 0, NULL, &n) != CL_SUCCESS) {
    printf("    %-38s (non disponible)\n", label);
    return;
  }
  char* s = (char*)malloc(n + 1);
  clGetDeviceInfo(d, p, n, s, NULL);
  s[n] = 0;
  printf("    %-38s %s\n", label, s);
  free(s);
}
#define PU(p, label)                                       \
  do {                                                     \
    cl_uint v = 0;                                         \
    if (clGetDeviceInfo(d, p, sizeof v, &v, NULL) == 0)    \
      printf("    %-38s %u\n", label, v);                  \
  } while (0)
#define PUL(p, label)                                      \
  do {                                                     \
    cl_ulong v = 0;                                        \
    if (clGetDeviceInfo(d, p, sizeof v, &v, NULL) == 0)    \
      printf("    %-38s %llu (%.1f MiB)\n", label, (unsigned long long)v, v / 1048576.0); \
  } while (0)
#define PSZ(p, label)                                      \
  do {                                                     \
    size_t v = 0;                                          \
    if (clGetDeviceInfo(d, p, sizeof v, &v, NULL) == 0)    \
      printf("    %-38s %zu\n", label, v);                 \
  } while (0)
#define PB(p, label)                                       \
  do {                                                     \
    cl_bool v = 0;                                         \
    if (clGetDeviceInfo(d, p, sizeof v, &v, NULL) == 0)    \
      printf("    %-38s %s\n", label, v ? "Yes" : "No");   \
  } while (0)
#define PX(p, label)                                       \
  do {                                                     \
    cl_ulong v = 0;                                        \
    if (clGetDeviceInfo(d, p, sizeof v, &v, NULL) == 0)    \
      printf("    %-38s 0x%llx\n", label, (unsigned long long)v); \
  } while (0)

int main(void) {
  cl_uint np = 0;
  cl_int err = clGetPlatformIDs(0, NULL, &np);
  printf("Number of platforms                       %u\n", np);
  if (err != CL_SUCCESS) {
    printf("clGetPlatformIDs -> %s\n", cl_err_name(err));
    return np ? 1 : 0;
  }
  cl_platform_id ps[16];
  clGetPlatformIDs(np > 16 ? 16 : np, ps, NULL);
  for (cl_uint i = 0; i < np && i < 16; i++) {
    char s[1024];
    printf("\nPlatform #%u\n", i);
    const cl_platform_info pi[] = {CL_PLATFORM_NAME, CL_PLATFORM_VENDOR, CL_PLATFORM_VERSION, CL_PLATFORM_PROFILE,
                                   CL_PLATFORM_EXTENSIONS, CL_PLATFORM_ICD_SUFFIX_KHR};
    const char* pn[] = {"Name", "Vendor", "Version", "Profile", "Extensions", "ICD suffix"};
    for (int k = 0; k < 6; k++) {
      clGetPlatformInfo(ps[i], pi[k], sizeof s, s, NULL);
      printf("  %-40s %s\n", pn[k], s);
    }
    cl_version nv = 0;
    clGetPlatformInfo(ps[i], CL_PLATFORM_NUMERIC_VERSION, sizeof nv, &nv, NULL);
    printf("  %-40s %u.%u.%u\n", "Numeric version", CL_VERSION_MAJOR(nv), CL_VERSION_MINOR(nv), CL_VERSION_PATCH(nv));

    cl_uint nd = 0;
    clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_ALL, 0, NULL, &nd);
    cl_device_id ds[64];
    clGetDeviceIDs(ps[i], CL_DEVICE_TYPE_ALL, nd > 64 ? 64 : nd, ds, NULL);
    printf("  %-40s %u\n", "Number of devices", nd);
    for (cl_uint j = 0; j < nd && j < 64; j++) {
      cl_device_id d = ds[j];
      printf("\n  Device #%u\n", j);
      pstr(d, CL_DEVICE_NAME, "Device Name");
      pstr(d, CL_DEVICE_VENDOR, "Device Vendor");
      PX(CL_DEVICE_VENDOR_ID, "Device Vendor ID");
      pstr(d, CL_DEVICE_VERSION, "Device Version");
      pstr(d, CL_DRIVER_VERSION, "Driver Version");
      pstr(d, CL_DEVICE_OPENCL_C_VERSION, "Device OpenCL C Version");
      PU(CL_DEVICE_MAX_COMPUTE_UNITS, "Max compute units");
      PU(CL_DEVICE_MAX_CLOCK_FREQUENCY, "Max clock frequency (MHz)");
      PSZ(CL_DEVICE_MAX_WORK_GROUP_SIZE, "Max work group size");
      {
        size_t w[3];
        clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof w, w, NULL);
        printf("    %-38s %zux%zux%zu\n", "Max work item sizes", w[0], w[1], w[2]);
      }
      PSZ(CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, "Preferred work group size multiple");
      PUL(CL_DEVICE_GLOBAL_MEM_SIZE, "Global memory size");
      PUL(CL_DEVICE_MAX_MEM_ALLOC_SIZE, "Max memory allocation");
      PUL(CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, "Global memory cache size");
      PU(CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE, "Global memory cache line");
      PUL(CL_DEVICE_LOCAL_MEM_SIZE, "Local memory size");
      PUL(CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE, "Max constant buffer size");
      PU(CL_DEVICE_MAX_CONSTANT_ARGS, "Max constant args");
      PSZ(CL_DEVICE_MAX_PARAMETER_SIZE, "Max parameter size");
      PU(CL_DEVICE_MEM_BASE_ADDR_ALIGN, "Mem base addr align (bits)");
      PB(CL_DEVICE_IMAGE_SUPPORT, "Image support");
      PB(CL_DEVICE_ERROR_CORRECTION_SUPPORT, "ECC");
      PX(CL_DEVICE_SINGLE_FP_CONFIG, "Single FP config");
      PX(CL_DEVICE_DOUBLE_FP_CONFIG, "Double FP config");
      PX(CL_DEVICE_SVM_CAPABILITIES, "SVM capabilities");
      PSZ(CL_DEVICE_PROFILING_TIMER_RESOLUTION, "Profiling timer resolution (ns)");
      PU(CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT, "Preferred vector width float");
      PU(CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF, "Native vector width half");
      PB(CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT, "Non-uniform work groups");
      PU(CL_DEVICE_MAX_NUM_SUB_GROUPS, "Max sub-groups");
      pstr(d, CL_DEVICE_EXTENSIONS, "Extensions");
      {
        size_t n = 0;
        if (clGetDeviceInfo(d, CL_DEVICE_OPENCL_C_FEATURES, 0, NULL, &n) == CL_SUCCESS && n) {
          cl_name_version* f = (cl_name_version*)malloc(n);
          clGetDeviceInfo(d, CL_DEVICE_OPENCL_C_FEATURES, n, f, NULL);
          printf("    %-38s", "OpenCL C features");
          for (size_t k = 0; k < n / sizeof(cl_name_version); k++) printf(" %s", f[k].name);
          printf("\n");
          free(f);
        }
      }
      {
        cl_uchar u[16];
        if (clGetDeviceInfo(d, CL_DEVICE_UUID_KHR, 16, u, NULL) == CL_SUCCESS) {
          printf("    %-38s ", "Device UUID");
          for (int k = 0; k < 16; k++) printf("%02x%s", u[k], (k == 3 || k == 5 || k == 7 || k == 9) ? "-" : "");
          printf("\n");
        }
      }
      {
        cl_device_pci_bus_info_khr b;
        if (clGetDeviceInfo(d, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof b, &b, NULL) == CL_SUCCESS)
          printf("    %-38s PCI-E, %04x:%02x:%02x.%u\n", "Device topology (KHR)", b.pci_domain, b.pci_bus,
                 b.pci_device, b.pci_function);
      }
      /* Extensions spécifiques aux fabricants */
      cl_uint ccmaj = 0, ccmin = 0;
      if (clGetDeviceInfo(d, CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV, sizeof ccmaj, &ccmaj, NULL) == CL_SUCCESS) {
        clGetDeviceInfo(d, CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV, sizeof ccmin, &ccmin, NULL);
        printf("    %-38s %u.%u\n", "Compute capability (NV)", ccmaj, ccmin);
        PU(CL_DEVICE_WARP_SIZE_NV, "Warp size (NV)");
        PU(CL_DEVICE_REGISTERS_PER_BLOCK_NV, "Registers per block (NV)");
        PU(CL_DEVICE_PCI_BUS_ID_NV, "PCI bus (NV)");
        PU(CL_DEVICE_PCI_SLOT_ID_NV, "PCI slot (NV)");
        PB(CL_DEVICE_KERNEL_EXEC_TIMEOUT_NV, "Kernel exec timeout (NV)");
      }
      {
        char bn[256];
        if (clGetDeviceInfo(d, CL_DEVICE_BOARD_NAME_AMD, sizeof bn, bn, NULL) == CL_SUCCESS) {
          printf("    %-38s %s\n", "Board name (AMD)", bn);
          cl_device_topology_amd t;
          clGetDeviceInfo(d, CL_DEVICE_TOPOLOGY_AMD, sizeof t, &t, NULL);
          printf("    %-38s PCI-E, %02x:%02x.%u\n", "Device topology (AMD)", (unsigned char)t.pcie.bus,
                 (unsigned char)t.pcie.device, (unsigned char)t.pcie.function);
          PU(CL_DEVICE_WAVEFRONT_WIDTH_AMD, "Wavefront width (AMD)");
          PU(CL_DEVICE_SIMD_PER_COMPUTE_UNIT_AMD, "SIMD per CU (AMD)");
          PU(CL_DEVICE_GFXIP_MAJOR_AMD, "GFXIP major (AMD)");
          PU(CL_DEVICE_GFXIP_MINOR_AMD, "GFXIP minor (AMD)");
          size_t fm[2];
          if (clGetDeviceInfo(d, CL_DEVICE_GLOBAL_FREE_MEMORY_AMD, sizeof fm, fm, NULL) == CL_SUCCESS)
            printf("    %-38s %zu KiB\n", "Global free memory (AMD)", fm[0]);
        }
      }
      {
        size_t sgs[8];
        size_t n = 0;
        if (clGetDeviceInfo(d, CL_DEVICE_SUB_GROUP_SIZES_INTEL, sizeof sgs, sgs, &n) == CL_SUCCESS) {
          printf("    %-38s", "Sub-group sizes (Intel)");
          for (size_t k = 0; k < n / sizeof(size_t); k++) printf(" %zu", sgs[k]);
          printf("\n");
          cl_uint ip = 0;
          clGetDeviceInfo(d, CL_DEVICE_IP_VERSION_INTEL, sizeof ip, &ip, NULL);
          printf("    %-38s 0x%08x\n", "IP version (Intel)", ip);
          PU(CL_DEVICE_NUM_SLICES_INTEL, "Slices (Intel)");
          PU(CL_DEVICE_NUM_EUS_PER_SUB_SLICE_INTEL, "EUs per sub-slice (Intel)");
        }
      }
    }
  }
  return 0;
}
