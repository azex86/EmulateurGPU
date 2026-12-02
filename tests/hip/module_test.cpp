// gpuemu — test de l'API module HIP : hipModuleLoad (fichier PTX), hipModuleLoadData
// (PTX brut, bundle clang « __CLANG_OFFLOAD_BUNDLE__ »), hipModuleGetFunction,
// hipModuleLaunchKernel (kernelParams et extra), hipModuleGetGlobal, et rejet d'un
// code objet AMDGPU (hipErrorNoBinaryForGpu).
//
// Usage : module_test <fichier.ptx>
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(expr)                                                                        \
  do {                                                                                     \
    hipError_t _e = (expr);                                                                \
    if (_e != hipSuccess) {                                                                \
      printf("ÉCHEC %s:%d %s -> %s\n", __FILE__, __LINE__, #expr, hipGetErrorName(_e));    \
      g_fail++;                                                                            \
    }                                                                                      \
  } while (0)

// Construit un bundle clang contenant une entrée hôte vide et une entrée PTX.
static std::vector<char> make_bundle(const std::string& ptx) {
  std::vector<std::string> triples = {"host-x86_64-unknown-linux-gnu-", "hip-nvptx64-nvidia-cuda--sm_80"};
  std::vector<std::string> payloads = {"", ptx};
  std::vector<char> out(24 + 8);
  memcpy(out.data(), "__CLANG_OFFLOAD_BUNDLE__", 24);
  uint64_t n = 2;
  memcpy(out.data() + 24, &n, 8);
  size_t header = 32;
  for (auto& t : triples) header += 24 + t.size();
  size_t off = header;
  for (size_t i = 0; i < 2; i++) {
    uint64_t o = off, s = payloads[i].size(), ts = triples[i].size();
    out.insert(out.end(), (char*)&o, (char*)&o + 8);
    out.insert(out.end(), (char*)&s, (char*)&s + 8);
    out.insert(out.end(), (char*)&ts, (char*)&ts + 8);
    out.insert(out.end(), triples[i].begin(), triples[i].end());
    off += s;
  }
  for (auto& p : payloads) out.insert(out.end(), p.begin(), p.end());
  return out;
}

// Construit un fatbin NVIDIA (magic 0xBA55ED50) avec une entrée PTX non compressée
// (disposition : en-tête 16 octets, puis entrée de 64 octets + charge utile).
static std::vector<char> make_nv_fatbin(const std::string& ptx) {
  std::string payload = ptx;
  payload.push_back('\0');
  while (payload.size() % 8) payload.push_back('\0');
  std::vector<char> e(64, 0);
  uint16_t kind = 1, ver = 0x0101;
  uint32_t hsize = 64, arch = 80;
  uint64_t size = payload.size(), flags = 0x11;  // 64 bits, non compressé
  memcpy(&e[0], &kind, 2);
  memcpy(&e[2], &ver, 2);
  memcpy(&e[4], &hsize, 4);
  memcpy(&e[8], &size, 8);
  memcpy(&e[28], &arch, 4);
  memcpy(&e[40], &flags, 8);
  std::vector<char> out(16, 0);
  uint32_t magic = 0xBA55ED50;
  uint16_t fver = 1, fh = 16;
  uint64_t fsize = e.size() + payload.size();
  memcpy(&out[0], &magic, 4);
  memcpy(&out[4], &fver, 2);
  memcpy(&out[6], &fh, 2);
  memcpy(&out[8], &fsize, 8);
  out.insert(out.end(), e.begin(), e.end());
  out.insert(out.end(), payload.begin(), payload.end());
  return out;
}

static int run_module(hipModule_t mod, const char* what) {
  hipFunction_t scale, fill;
  CHECK(hipModuleGetFunction(&scale, mod, "scale_add"));
  CHECK(hipModuleGetFunction(&fill, mod, "fill_index"));
  hipFunction_t none;
  if (hipModuleGetFunction(&none, mod, "inexistant") != hipErrorNotFound) g_fail++;
  unsigned cnt = 0;
  CHECK(hipModuleGetFunctionCount(&cnt, mod));
  hipDeviceptr_t gptr = nullptr;
  size_t gsize = 0;
  CHECK(hipModuleGetGlobal(&gptr, &gsize, mod, "module_scale"));
  float s = 2.0f;
  CHECK(hipMemcpyHtoD(gptr, &s, sizeof s));

  const int n = 1000;
  float *in, *out;
  int* idx;
  CHECK(hipMalloc(&in, n * sizeof(float)));
  CHECK(hipMalloc(&out, n * sizeof(float)));
  CHECK(hipMalloc(&idx, n * sizeof(int)));
  std::vector<float> h(n);
  for (int i = 0; i < n; i++) h[i] = (float)i;
  CHECK(hipMemcpy(in, h.data(), n * sizeof(float), hipMemcpyHostToDevice));

  // kernelParams
  float bias = 1.0f;
  int nn = n;
  void* params[] = {&out, &in, &bias, &nn};
  CHECK(hipModuleLaunchKernel(scale, (n + 127) / 128, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr));
  CHECK(hipMemcpy(h.data(), out, n * sizeof(float), hipMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; i++)
    if (h[i] != i * 2.0f + 1.0f) bad++;

  // extra : tampon d'arguments empaqueté (int* à 0, int à 8)
  struct {
    int* p;
    int n;
  } args{idx, n};
  size_t asz = sizeof args;
  void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &asz, HIP_LAUNCH_PARAM_END};
  CHECK(hipModuleLaunchKernel(fill, (n + 63) / 64, 1, 1, 64, 1, 1, 0, nullptr, nullptr, extra));
  std::vector<int> hi(n);
  CHECK(hipMemcpy(hi.data(), idx, n * sizeof(int), hipMemcpyDeviceToHost));
  for (int i = 0; i < n; i++)
    if (hi[i] != 2 * i) bad++;

  // hipExtModuleLaunchKernel : tailles globales
  CHECK(hipMemset(idx, 0, n * sizeof(int)));
  CHECK(hipExtModuleLaunchKernel(fill, n, 1, 1, 100, 1, 1, 0, nullptr, nullptr, extra, nullptr, nullptr, 0));
  CHECK(hipMemcpy(hi.data(), idx, n * sizeof(int), hipMemcpyDeviceToHost));
  for (int i = 0; i < n; i++)
    if (hi[i] != 2 * i) bad++;

  int regs = -1;
  CHECK(hipFuncGetAttribute(&regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, scale));
  int bs = 0, gs = 0;
  CHECK(hipModuleOccupancyMaxPotentialBlockSize(&gs, &bs, scale, 0, 256));
  printf("%s : %u noyau(x), variable module_scale %zu octets, regs=%d, occupation %dx%d, %d erreur(s)\n", what, cnt,
         gsize, regs, gs, bs, bad);
  g_fail += bad;
  CHECK(hipFree(in));
  CHECK(hipFree(out));
  CHECK(hipFree(idx));
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage : module_test <fichier.ptx>\n");
    return 2;
  }
  std::ifstream f(argv[1]);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string ptx = ss.str();

  hipModule_t m1, m2, m3;
  CHECK(hipModuleLoad(&m1, argv[1]));
  if (!g_fail) run_module(m1, "hipModuleLoad(fichier)");
  CHECK(hipModuleLoadData(&m2, ptx.c_str()));
  if (!g_fail) run_module(m2, "hipModuleLoadData(PTX)");
  std::vector<char> bundle = make_bundle(ptx);
  CHECK(hipModuleLoadData(&m3, bundle.data()));
  if (!g_fail) run_module(m3, "hipModuleLoadData(bundle clang)");
  hipModule_t m5;
  std::vector<char> fatbin = make_nv_fatbin(ptx);
  CHECK(hipModuleLoadData(&m5, fatbin.data()));
  if (!g_fail) run_module(m5, "hipModuleLoadData(fatbin NVIDIA)");
  CHECK(hipModuleUnload(m1));
  CHECK(hipModuleUnload(m2));
  CHECK(hipModuleUnload(m3));
  CHECK(hipModuleUnload(m5));

  // Code objet AMDGPU (ELF e_machine = EM_AMDGPU) : doit être refusé explicitement
  unsigned char elf[64] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 64};
  elf[18] = 224;
  hipModule_t m4;
  hipError_t e = hipModuleLoadData(&m4, elf);
  printf("code objet AMDGPU : %s\n", hipGetErrorName(e));
  if (e != hipErrorNoBinaryForGpu) g_fail++;
  (void)hipGetLastError();

  printf(g_fail ? "module_test : %d échec(s)\n" : "module_test : OK\n", g_fail);
  return g_fail ? 1 : 0;
}
