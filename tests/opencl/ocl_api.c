/* gpuemu — test OpenCL : comportements de l'API (erreurs de construction,
 * binaires, compilation séparée + édition de liens, informations sur les
 * arguments, événements utilisateur et rappels, files hors ordre, transferts
 * rectangulaires, remplissage, SVM, variables globales OpenCL 2.0) */
#include "ocl_test.h"

static const char* kSrc =
    "typedef struct { float a; int b; } Pair;\n"
    "__kernel void scale(__global float* restrict out, __constant float* k, const Pair p, __local int* tmp, float4 v) {\n"
    "  size_t i = get_global_id(0);\n"
    "  tmp[get_local_id(0)] = p.b;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  out[i] = out[i] * k[0] + p.a + (float)tmp[0] + v.w;\n"
    "}\n"
    "__kernel void inc(__global int* x) { x[get_global_id(0)] += 1; }\n";

static const char* kLibSrc = "int helper(int x) { return x * 3 + 1; }\n";
static const char* kMainSrc =
    "int helper(int x);\n"
    "__kernel void use_helper(__global int* x) { size_t i = get_global_id(0); x[i] = helper(x[i]); }\n";

static const char* kGlobalsSrc =
    "__global int counter = 5;\n"
    "__global float table[4] = {1.0f, 2.0f, 3.0f, 4.0f};\n"
    "__kernel void g(__global int* out) {\n"
    "  int i = get_global_id(0);\n"
    "  out[i] = (int)table[i & 3] + counter;\n"
    "  if (i == 0) counter = 7;\n"
    "}\n"
    "__kernel void tg(__global int* g, __local int* l, int sel) {\n"
    "  int* p = sel ? (int*)g : (int*)l;\n"
    "  l[0] = 0;\n"
    "  g[4] = to_global(p) != 0; g[5] = to_local(p) != 0; g[6] = get_fence(p) == CLK_LOCAL_MEM_FENCE;\n"
    "}\n";

static int g_cb_count;
static void CL_CALLBACK on_event(cl_event ev, cl_int st, void* data) {
  (void)ev;
  (void)data;
  if (st == CL_COMPLETE) g_cb_count++;
}
static void CL_CALLBACK on_mem_free(cl_mem m, void* data) { (*(int*)data)++; }

static void run(ocl_env* e) {
  cl_int err;
  /* --- Erreur de construction et journal --------------------------------- */
  const char* bad = "__kernel void k(__global int* x) { x[0] = undefined_symbol; }";
  cl_program pb = clCreateProgramWithSource(e->ctx, 1, &bad, NULL, &err);
  err = clBuildProgram(pb, 1, &e->dev, NULL, NULL, NULL);
  EXPECT(err == CL_BUILD_PROGRAM_FAILURE, "construction invalide : %d", err);
  char log[4096] = {0};
  clGetProgramBuildInfo(pb, e->dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
  EXPECT(strstr(log, "undefined_symbol") != NULL, "journal de construction sans l'erreur : %s", log);
  cl_build_status bs;
  clGetProgramBuildInfo(pb, e->dev, CL_PROGRAM_BUILD_STATUS, sizeof bs, &bs, NULL);
  EXPECT(bs == CL_BUILD_ERROR, "statut de construction %d", bs);
  EXPECT(clCreateKernel(pb, "k", &err) == NULL && err == CL_INVALID_PROGRAM_EXECUTABLE, "noyau d'un programme non construit");
  clReleaseProgram(pb);
  EXPECT(clBuildProgram(pb, 0, NULL, NULL, NULL, NULL) == CL_INVALID_PROGRAM, "programme libéré accepté");
  cl_program po = clCreateProgramWithSource(e->ctx, 1, &bad, NULL, &err);
  EXPECT(clBuildProgram(po, 0, NULL, "-cl-unknown-option", NULL, NULL) == CL_INVALID_BUILD_OPTIONS, "option inconnue acceptée");
  clReleaseProgram(po);

  /* --- Programme, noyaux, informations ----------------------------------- */
  cl_program p = ocl_build(e, kSrc, "-cl-kernel-arg-info -DUNUSED=1");
  size_t nk = 0;
  char names[256];
  CHECK(clGetProgramInfo(p, CL_PROGRAM_NUM_KERNELS, sizeof nk, &nk, NULL));
  CHECK(clGetProgramInfo(p, CL_PROGRAM_KERNEL_NAMES, sizeof names, names, NULL));
  EXPECT(nk == 2 && !strcmp(names, "scale;inc"), "noyaux : %zu « %s »", nk, names);
  cl_kernel ks[4];
  cl_uint nks;
  CHECK(clCreateKernelsInProgram(p, 4, ks, &nks));
  EXPECT(nks == 2, "clCreateKernelsInProgram : %u", nks);
  for (cl_uint i = 0; i < nks; i++) clReleaseKernel(ks[i]);
  EXPECT(clCreateKernel(p, "nope", &err) == NULL && err == CL_INVALID_KERNEL_NAME, "nom de noyau invalide accepté");
  cl_kernel k = clCreateKernel(p, "scale", &err);
  CHECK_ERR(err, "clCreateKernel scale");
  cl_uint na;
  CHECK(clGetKernelInfo(k, CL_KERNEL_NUM_ARGS, sizeof na, &na, NULL));
  EXPECT(na == 5, "nombre d'arguments %u", na);
  char an[64], tn[64];
  cl_kernel_arg_address_qualifier aq;
  cl_kernel_arg_type_qualifier tq;
  CHECK(clGetKernelArgInfo(k, 0, CL_KERNEL_ARG_NAME, sizeof an, an, NULL));
  CHECK(clGetKernelArgInfo(k, 0, CL_KERNEL_ARG_TYPE_NAME, sizeof tn, tn, NULL));
  CHECK(clGetKernelArgInfo(k, 0, CL_KERNEL_ARG_TYPE_QUALIFIER, sizeof tq, &tq, NULL));
  EXPECT(!strcmp(an, "out") && !strcmp(tn, "float*") && (tq & CL_KERNEL_ARG_TYPE_RESTRICT), "arg 0 : %s %s %llx", an,
         tn, (unsigned long long)tq);
  CHECK(clGetKernelArgInfo(k, 1, CL_KERNEL_ARG_ADDRESS_QUALIFIER, sizeof aq, &aq, NULL));
  EXPECT(aq == CL_KERNEL_ARG_ADDRESS_CONSTANT, "arg 1 : qualificatif %x", aq);
  CHECK(clGetKernelArgInfo(k, 3, CL_KERNEL_ARG_ADDRESS_QUALIFIER, sizeof aq, &aq, NULL));
  EXPECT(aq == CL_KERNEL_ARG_ADDRESS_LOCAL, "arg 3 : qualificatif %x", aq);
  CHECK(clGetKernelArgInfo(k, 2, CL_KERNEL_ARG_TYPE_NAME, sizeof tn, tn, NULL));
  EXPECT(!strcmp(tn, "Pair"), "arg 2 : type %s", tn);
  size_t wg;
  CHECK(clGetKernelWorkGroupInfo(k, e->dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL));
  EXPECT(wg >= 64, "CL_KERNEL_WORK_GROUP_SIZE = %zu", wg);

  /* Exécution avec structure par valeur, __constant, __local, float4 */
  float host[64];
  for (int i = 0; i < 64; i++) host[i] = (float)i;
  float kval = 2.0f;
  struct {
    float a;
    int b;
  } pair = {0.5f, 10};
  cl_float4 v4 = {{0, 0, 0, 100.0f}};
  cl_mem dout = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof host, host, &err);
  cl_mem dk = clCreateBuffer(e->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof kval, &kval, &err);
  CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &dout));
  CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &dk));
  CHECK(clSetKernelArg(k, 2, sizeof pair, &pair));
  size_t G = 64, L = 16;
  EXPECT(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &G, &L, 0, NULL, NULL) == CL_INVALID_KERNEL_ARGS,
         "arguments manquants acceptés");
  CHECK(clSetKernelArg(k, 3, 16 * sizeof(int), NULL));
  CHECK(clSetKernelArg(k, 4, sizeof v4, &v4));
  EXPECT(clEnqueueNDRangeKernel(e->q, k, 0, NULL, &G, &L, 0, NULL, NULL) == CL_INVALID_WORK_DIMENSION, "dimension 0");
  CHECK(clEnqueueNDRangeKernel(e->q, k, 1, NULL, &G, &L, 0, NULL, NULL));
  float res[64];
  CHECK(clEnqueueReadBuffer(e->q, dout, CL_TRUE, 0, sizeof res, res, 0, NULL, NULL));
  EXPECT(res[3] == 3 * 2.0f + 0.5f + 10 + 100, "structure/constant/local/float4 : %g", res[3]);

  /* clCloneKernel conserve les arguments */
  cl_kernel kc = clCloneKernel(k, &err);
  CHECK_ERR(err, "clCloneKernel");
  CHECK(clEnqueueNDRangeKernel(e->q, kc, 1, NULL, &G, &L, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dout, CL_TRUE, 0, sizeof res, res, 0, NULL, NULL));
  EXPECT(res[3] == (3 * 2.0f + 110.5f) * 2.0f + 110.5f, "clone : %g", res[3]);
  clReleaseKernel(kc);

  /* --- Binaire (PTX) : aller-retour --------------------------------------- */
  size_t bsz = 0;
  CHECK(clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof bsz, &bsz, NULL));
  unsigned char* bin = (unsigned char*)malloc(bsz);
  CHECK(clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof bin, &bin, NULL));
  EXPECT(strstr((char*)bin, ".entry scale") != NULL, "binaire sans PTX");
  cl_int bst;
  cl_program pbin = clCreateProgramWithBinary(e->ctx, 1, &e->dev, &bsz, (const unsigned char**)&bin, &bst, &err);
  CHECK_ERR(err, "clCreateProgramWithBinary");
  CHECK(clBuildProgram(pbin, 1, &e->dev, NULL, NULL, NULL));
  cl_kernel kb = clCreateKernel(pbin, "inc", &err);
  CHECK_ERR(err, "clCreateKernel (binaire)");
  CHECK(clGetKernelArgInfo(kb, 0, CL_KERNEL_ARG_NAME, sizeof an, an, NULL));
  EXPECT(!strcmp(an, "x"), "informations d'arguments perdues dans le binaire : %s", an);
  int iv[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  cl_mem di = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof iv, iv, &err);
  CHECK(clSetKernelArg(kb, 0, sizeof(cl_mem), &di));
  G = 8;
  CHECK(clEnqueueNDRangeKernel(e->q, kb, 1, NULL, &G, NULL, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, di, CL_TRUE, 0, sizeof iv, iv, 0, NULL, NULL));
  EXPECT(iv[7] == 8, "noyau depuis binaire : %d", iv[7]);
  unsigned char junk[16] = "not a binary";
  size_t jl = sizeof junk;
  const unsigned char* jp = junk;
  EXPECT(clCreateProgramWithBinary(e->ctx, 1, &e->dev, &jl, &jp, &bst, &err) == NULL && err == CL_INVALID_BINARY,
         "binaire invalide accepté");
  clReleaseKernel(kb);
  clReleaseProgram(pbin);
  free(bin);

  /* --- Compilation séparée + édition de liens ----------------------------- */
  cl_program pl = clCreateProgramWithSource(e->ctx, 1, &kLibSrc, NULL, &err);
  cl_program pm = clCreateProgramWithSource(e->ctx, 1, &kMainSrc, NULL, &err);
  CHECK(clCompileProgram(pl, 1, &e->dev, NULL, 0, NULL, NULL, NULL, NULL));
  CHECK(clCompileProgram(pm, 1, &e->dev, NULL, 0, NULL, NULL, NULL, NULL));
  cl_program_binary_type bt;
  CHECK(clGetProgramBuildInfo(pm, e->dev, CL_PROGRAM_BINARY_TYPE, sizeof bt, &bt, NULL));
  EXPECT(bt == CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT, "type binaire %u", bt);
  cl_program ins[2] = {pm, pl};
  cl_program plink = clLinkProgram(e->ctx, 1, &e->dev, NULL, 2, ins, NULL, NULL, &err);
  if (err != CL_SUCCESS) {
    clGetProgramBuildInfo(plink, e->dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    EXPECT(0, "clLinkProgram : %s\n%s", cl_err_name(err), log);
  } else {
    cl_kernel kh = clCreateKernel(plink, "use_helper", &err);
    CHECK_ERR(err, "clCreateKernel use_helper");
    CHECK(clSetKernelArg(kh, 0, sizeof(cl_mem), &di));
    CHECK(clEnqueueNDRangeKernel(e->q, kh, 1, NULL, &G, NULL, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, di, CL_TRUE, 0, sizeof iv, iv, 0, NULL, NULL));
    EXPECT(iv[7] == 8 * 3 + 1, "compilation séparée : %d", iv[7]);
    clReleaseKernel(kh);
    clReleaseProgram(plink);
  }
  clReleaseProgram(pl);
  clReleaseProgram(pm);

  /* --- Événement utilisateur : exécution différée + rappels -------------- */
  cl_kernel ki = clCreateKernel(p, "inc", &err);
  CHECK(clSetKernelArg(ki, 0, sizeof(cl_mem), &di));
  cl_event user = clCreateUserEvent(e->ctx, &err);
  CHECK_ERR(err, "clCreateUserEvent");
  cl_event ekern, eread;
  int before[8];
  CHECK(clEnqueueReadBuffer(e->q, di, CL_TRUE, 0, sizeof before, before, 0, NULL, NULL));
  CHECK(clEnqueueNDRangeKernel(e->q, ki, 1, NULL, &G, NULL, 1, &user, &ekern));
  g_cb_count = 0;
  CHECK(clSetEventCallback(ekern, CL_COMPLETE, on_event, NULL));
  CHECK(clEnqueueReadBuffer(e->q, di, CL_FALSE, 0, sizeof iv, iv, 0, NULL, &eread));
  cl_int st;
  CHECK(clGetEventInfo(ekern, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof st, &st, NULL));
  EXPECT(st > CL_COMPLETE, "commande exécutée avant l'événement utilisateur (statut %d)", st);
  EXPECT(g_cb_count == 0, "rappel prématuré");
  CHECK(clSetUserEventStatus(user, CL_COMPLETE));
  EXPECT(clSetUserEventStatus(user, CL_COMPLETE) == CL_INVALID_OPERATION, "double clSetUserEventStatus accepté");
  CHECK(clWaitForEvents(1, &eread));
  EXPECT(iv[0] == before[0] + 1 && g_cb_count == 1, "exécution différée : %d (avant %d), rappels %d", iv[0], before[0],
         g_cb_count);
  clReleaseEvent(ekern);
  clReleaseEvent(eread);
  clReleaseEvent(user);
  /* Événement utilisateur en erreur : propagation */
  user = clCreateUserEvent(e->ctx, &err);
  CHECK(clEnqueueNDRangeKernel(e->q, ki, 1, NULL, &G, NULL, 1, &user, &ekern));
  CHECK(clSetUserEventStatus(user, -1234));
  EXPECT(clWaitForEvents(1, &ekern) == CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST, "erreur non propagée");
  clReleaseEvent(ekern);
  clReleaseEvent(user);

  /* --- File hors ordre, marqueur, barrière -------------------------------- */
  cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE, 0};
  cl_command_queue oq = clCreateCommandQueueWithProperties(e->ctx, e->dev, props, &err);
  CHECK_ERR(err, "file hors ordre");
  int zero = 0;
  CHECK(clEnqueueFillBuffer(oq, di, &zero, sizeof zero, 0, sizeof iv, 0, NULL, NULL));
  CHECK(clEnqueueBarrierWithWaitList(oq, 0, NULL, NULL));
  for (int r = 0; r < 3; r++) CHECK(clEnqueueNDRangeKernel(oq, ki, 1, NULL, &G, NULL, 0, NULL, NULL));
  cl_event mk;
  CHECK(clEnqueueMarkerWithWaitList(oq, 0, NULL, &mk));
  CHECK(clWaitForEvents(1, &mk));
  CHECK(clEnqueueReadBuffer(oq, di, CL_TRUE, 0, sizeof iv, iv, 0, NULL, NULL));
  EXPECT(iv[5] == 3, "file hors ordre : %d", iv[5]);
  clReleaseEvent(mk);
  CHECK(clFinish(oq));
  clReleaseCommandQueue(oq);

  /* --- Transferts rectangulaires et copies -------------------------------- */
  int grid[8 * 8], sub[3 * 2], back[8 * 8];
  for (int i = 0; i < 64; i++) grid[i] = i;
  cl_int mem_freed = 0;
  cl_mem dg = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof grid, grid, &err);
  CHECK(clSetMemObjectDestructorCallback(dg, on_mem_free, &mem_freed));
  size_t bo[3] = {2 * sizeof(int), 3, 0}, ho[3] = {0, 0, 0}, rg[3] = {3 * sizeof(int), 2, 1};
  CHECK(clEnqueueReadBufferRect(e->q, dg, CL_TRUE, bo, ho, rg, 8 * sizeof(int), 0, 3 * sizeof(int), 0, sub, 0, NULL,
                                NULL));
  EXPECT(sub[0] == 26 && sub[2] == 28 && sub[3] == 34 && sub[5] == 36, "lecture rectangulaire : %d %d %d %d", sub[0],
         sub[2], sub[3], sub[5]);
  cl_mem dg2 = clCreateBuffer(e->ctx, CL_MEM_READ_WRITE, sizeof grid, NULL, &err);
  int m1 = -1;
  CHECK(clEnqueueFillBuffer(e->q, dg2, &m1, sizeof m1, 0, sizeof grid, 0, NULL, NULL));
  size_t so[3] = {0, 0, 0}, dor[3] = {4 * sizeof(int), 4, 0}, rg2[3] = {2 * sizeof(int), 2, 1};
  CHECK(clEnqueueCopyBufferRect(e->q, dg, dg2, so, dor, rg2, 8 * sizeof(int), 0, 8 * sizeof(int), 0, 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dg2, CL_TRUE, 0, sizeof back, back, 0, NULL, NULL));
  EXPECT(back[4 * 8 + 4] == 0 && back[5 * 8 + 5] == 9 && back[0] == -1, "copie rectangulaire : %d %d %d", back[36],
         back[45], back[0]);
  CHECK(clEnqueueCopyBuffer(e->q, dg, dg2, 8 * sizeof(int), 0, 8 * sizeof(int), 0, NULL, NULL));
  CHECK(clEnqueueReadBuffer(e->q, dg2, CL_TRUE, 0, sizeof back, back, 0, NULL, NULL));
  EXPECT(back[0] == 8 && back[7] == 15, "copie : %d %d", back[0], back[7]);
  EXPECT(clEnqueueCopyBuffer(e->q, dg, dg, 0, 4, 16, 0, NULL, NULL) == CL_MEM_COPY_OVERLAP, "chevauchement accepté");
  clReleaseMemObject(dg);
  clReleaseMemObject(dg2);
  EXPECT(mem_freed == 1, "rappel de destruction mémoire : %d", mem_freed);

  /* --- SVM ------------------------------------------------------------------ */
  cl_device_svm_capabilities svm = 0;
  clGetDeviceInfo(e->dev, CL_DEVICE_SVM_CAPABILITIES, sizeof svm, &svm, NULL);
  if (svm & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER) {
    int* sp = (int*)clSVMAlloc(e->ctx, CL_MEM_READ_WRITE, 64 * sizeof(int), 0);
    EXPECT(sp != NULL, "clSVMAlloc");
    if (sp) {
      CHECK(clEnqueueSVMMap(e->q, CL_TRUE, CL_MAP_WRITE, sp, 64 * sizeof(int), 0, NULL, NULL));
      for (int i = 0; i < 64; i++) sp[i] = i * 10;
      CHECK(clEnqueueSVMUnmap(e->q, sp, 0, NULL, NULL));
      CHECK(clSetKernelArgSVMPointer(ki, 0, sp));
      G = 64;
      CHECK(clEnqueueNDRangeKernel(e->q, ki, 1, NULL, &G, NULL, 0, NULL, NULL));
      int out[64];
      CHECK(clEnqueueSVMMemcpy(e->q, CL_TRUE, out, sp, sizeof out, 0, NULL, NULL));
      EXPECT(out[63] == 631, "SVM : %d", out[63]);
      clSVMFree(e->ctx, sp);
    }
  }

  /* --- Variables globales de programme (OpenCL C 2.0 / 3.0) --------------- */
  char ver[64] = {0};
  clGetDeviceInfo(e->dev, CL_DEVICE_OPENCL_C_VERSION, sizeof ver, ver, NULL);
  cl_bool generic = CL_FALSE;
  clGetDeviceInfo(e->dev, CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT, sizeof generic, &generic, NULL);
  if (generic) {
    cl_program pg = ocl_build(e, kGlobalsSrc, strstr(ver, "2.0") ? "-cl-std=CL2.0" : "-cl-std=CL3.0");
    size_t gsz = 0;
    CHECK(clGetProgramBuildInfo(pg, e->dev, CL_PROGRAM_BUILD_GLOBAL_VARIABLE_TOTAL_SIZE, sizeof gsz, &gsz, NULL));
    EXPECT(gsz >= 20, "taille des variables globales : %zu", gsz);
    cl_kernel kg = clCreateKernel(pg, "g", &err);
    CHECK(clSetKernelArg(kg, 0, sizeof(cl_mem), &di));
    G = 1;
    CHECK(clEnqueueNDRangeKernel(e->q, kg, 1, NULL, &G, NULL, 0, NULL, NULL));
    G = 4;
    CHECK(clEnqueueNDRangeKernel(e->q, kg, 1, NULL, &G, NULL, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, di, CL_TRUE, 0, 4 * sizeof(int), iv, 0, NULL, NULL));
    EXPECT(iv[0] == 1 + 7 && iv[3] == 4 + 7, "variables globales : %d %d", iv[0], iv[3]);
    clReleaseKernel(kg);
    cl_kernel kt = clCreateKernel(pg, "tg", &err);
    CHECK_ERR(err, "clCreateKernel tg");
    int sel = 0;
    CHECK(clSetKernelArg(kt, 0, sizeof(cl_mem), &di));
    CHECK(clSetKernelArg(kt, 1, 64, NULL));
    CHECK(clSetKernelArg(kt, 2, sizeof sel, &sel));
    G = 1;
    CHECK(clEnqueueNDRangeKernel(e->q, kt, 1, NULL, &G, NULL, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, di, CL_TRUE, 4 * sizeof(int), 3 * sizeof(int), iv, 0, NULL, NULL));
    EXPECT(iv[0] == 0 && iv[1] == 1 && iv[2] == 1, "to_global/to_local (local) : %d %d %d", iv[0], iv[1], iv[2]);
    sel = 1;
    CHECK(clSetKernelArg(kt, 2, sizeof sel, &sel));
    CHECK(clEnqueueNDRangeKernel(e->q, kt, 1, NULL, &G, NULL, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(e->q, di, CL_TRUE, 4 * sizeof(int), 3 * sizeof(int), iv, 0, NULL, NULL));
    EXPECT(iv[0] == 1 && iv[1] == 0 && iv[2] == 0, "to_global/to_local (global) : %d %d %d", iv[0], iv[1], iv[2]);
    clReleaseKernel(kt);
    clReleaseProgram(pg);
  }

  /* --- Divers ----------------------------------------------------------------- */
  cl_uint rc;
  CHECK(clGetContextInfo(e->ctx, CL_CONTEXT_REFERENCE_COUNT, sizeof rc, &rc, NULL));
  EXPECT(rc == 1, "CL_CONTEXT_REFERENCE_COUNT = %u", rc);
  EXPECT(clGetExtensionFunctionAddressForPlatform(e->plat, "clIcdGetPlatformIDsKHR") != NULL, "extension ICD");
  cl_ulong dt, ht;
  CHECK(clGetDeviceAndHostTimer(e->dev, &dt, &ht));
  EXPECT(dt > 0 && ht > 0, "minuteries");
  EXPECT(clCreateBuffer(e->ctx, 0, 0, NULL, &err) == NULL && err == CL_INVALID_BUFFER_SIZE, "tampon de taille 0");
  EXPECT(clCreateBuffer(e->ctx, CL_MEM_USE_HOST_PTR, 16, NULL, &err) == NULL && err == CL_INVALID_HOST_PTR, "USE_HOST_PTR sans pointeur");

  clReleaseKernel(ki);
  clReleaseMemObject(di);
  clReleaseMemObject(dout);
  clReleaseMemObject(dk);
  clReleaseKernel(k);
  clReleaseProgram(p);
}

int main(void) { return ocl_run_all("api", run, 0); }
