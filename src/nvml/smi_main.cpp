// gpuemu — nvidia-smi émulé : analyse de la ligne de commande et boucle principale.
//
// Reproduit la sortie de nvidia-smi R580 : tableau par défaut, -L, -q (-d ...),
// -q -x, --query-gpu / --query-compute-apps (CSV), -i, -l / -lms, topo -m, dmon,
// et les principales commandes de modification (-pm, -pl, -c) qui, comme le vrai
// outil, échouent sans les droits root.
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>

#include "smi.h"

using namespace smi;

namespace {

const char* kDriverFail =
    "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA "
    "driver is installed and running.\n\n";

void sleep_ms(int ms) {
  timespec ts{ms / 1000, (long)(ms % 1000) * 1000000L};
  while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
  }
}

void usage(const std::string& version) {
  printf(
      "NVIDIA System Management Interface -- v%s\n\n"
      "NVSMI provides monitoring information for Tesla and select Quadro devices.\n"
      "The data is presented in either a plain text or an XML format, via stdout or a file.\n"
      "NVSMI also provides several management operations for changing the device state.\n\n"
      "Note that the functionality of NVSMI is exposed through the NVML C-based\n"
      "library. See the NVIDIA developer website for more information about NVML.\n"
      "Python wrappers to NVML are also available.  The output of NVSMI is\n"
      "not guaranteed to be backwards compatible; NVML and the bindings are backwards\n"
      "compatible.\n\n"
      "nvidia-smi [OPTION1 [ARG1]] [OPTION2 [ARG2]] ...\n\n"
      "    -h,   --help                Print usage information and exit.\n\n"
      "  LIST OPTIONS:\n\n"
      "    -L,   --list-gpus           Display a list of GPUs connected to the system.\n\n"
      "  SUMMARY OPTIONS:\n\n"
      "    <no arguments>              Show a summary of GPUs connected to the system.\n\n"
      "    [plus any of]\n\n"
      "    -i,   --id=                 Target a specific GPU.\n"
      "    -f,   --filename=           Log to a specified file, rather than to stdout.\n"
      "    -l,   --loop=               Probe until Ctrl+C at specified second interval.\n\n"
      "  QUERY OPTIONS:\n\n"
      "    -q,   --query               Display GPU or Unit info.\n\n"
      "    [plus any of]\n\n"
      "    -i,   --id=                 Target a specific GPU or Unit.\n"
      "    -f,   --filename=           Log to a specified file, rather than to stdout.\n"
      "    -x,   --xml-format          Produce XML output.\n"
      "    -d,   --display=            Display only selected information: MEMORY,\n"
      "                                    UTILIZATION, ECC, TEMPERATURE, POWER, CLOCK,\n"
      "                                    COMPUTE, PIDS, PERFORMANCE, SUPPORTED_CLOCKS,\n"
      "                                    PAGE_RETIREMENT, ACCOUNTING, ENCODER_STATS,\n"
      "                                    SUPPORTED_GPU_TARGET_TEMP, VOLTAGE, FBC_STATS,\n"
      "                                    ROW_REMAPPER, RESET_STATUS, GSP_FIRMWARE_VERSION\n"
      "                                Flags can be combined with comma e.g. ECC,POWER.\n"
      "                                Sampling data with max/min/avg is also returned \n"
      "                                for POWER, UTILIZATION and CLOCK display types.\n"
      "                                Doesn't work with -u or -x flags.\n"
      "    -l,   --loop=               Probe until Ctrl+C at specified second interval.\n\n"
      "    -lms, --loop-ms=            Probe until Ctrl+C at specified millisecond interval.\n\n"
      "  SELECTIVE QUERY OPTIONS:\n\n"
      "    Allows the caller to pass an explicit list of properties to query.\n\n"
      "    [one of]\n\n"
      "    --query-gpu                 Information about GPU.\n"
      "                                Call --help-query-gpu for more info.\n"
      "    --query-compute-apps        List of currently active compute processes.\n"
      "                                Call --help-query-compute-apps for more info.\n\n"
      "    [mandatory]\n\n"
      "    --format=                   Comma separated list of format options:\n"
      "                                  csv - comma separated values (MANDATORY)\n"
      "                                  noheader - skip the first line with column headers\n"
      "                                  nounits - don't print units for numerical\n"
      "                                             values\n\n"
      "    [plus any of]\n\n"
      "    -i,   --id=                 Target a specific GPU or Unit.\n"
      "    -f,   --filename=           Log to a specified file, rather than to stdout.\n"
      "    -l,   --loop=               Probe until Ctrl+C at specified second interval.\n"
      "    -lms, --loop-ms=            Probe until Ctrl+C at specified millisecond interval.\n\n"
      "  DEVICE MODIFICATION OPTIONS:\n\n"
      "    [any one of]\n\n"
      "    -pm,  --persistence-mode=   Set persistence mode: 0/DISABLED, 1/ENABLED\n"
      "    -c,   --compute-mode=       Set MODE for compute applications:\n"
      "                                0/DEFAULT, 2/PROHIBITED, 3/EXCLUSIVE_PROCESS\n"
      "    -pl,  --power-limit=        Specifies maximum power management limit in watts.\n"
      "    -r    --gpu-reset           Trigger reset of the GPU.\n\n"
      "    topo                        Displays device/system topology. \"nvidia-smi topo -h\" for more information.\n"
      "    dmon                        Displays device stats in scrolling format.\n"
      "                                \"nvidia-smi dmon -h\" for more information.\n\n"
      "Please see the nvidia-smi documentation for more detailed information.\n",
      version.c_str());
}

int invalid_args() {
  printf("Invalid combination of input arguments. Please run 'nvidia-smi -h' for help.\n\n");
  return 2;
}

// Initialise NVML ; affiche le message du vrai outil en cas d'échec.
bool init_nvml(int& rc) {
  nvmlReturn_t r = nvmlInit_v2();
  if (r == NVML_SUCCESS) return true;
  if (r == NVML_ERROR_DRIVER_NOT_LOADED) printf("%s", kDriverFail);
  else printf("Failed to initialize NVML: %s\n", nvmlErrorString(r));
  rc = (int)r;
  return false;
}

std::vector<GpuSnap> snapshots(const std::vector<nvmlDevice_t>& devs) {
  std::vector<GpuSnap> v;
  v.reserve(devs.size());
  for (auto h : devs) v.push_back(snapshot(h));
  return v;
}

// Exécute une commande de modification (-pm, -pl, -c) sur chaque GPU sélectionné.
int modify(const std::vector<nvmlDevice_t>& devs, const std::string& what, const std::string& arg) {
  int rc = 0;
  for (auto h : devs) {
    GpuSnap g = snapshot(h);
    nvmlReturn_t r = NVML_ERROR_INVALID_ARGUMENT;
    std::string ok, fail;
    if (what == "pm") {
      std::string a = lower(arg);
      bool on = a == "1" || a == "enabled";
      if (!on && a != "0" && a != "disabled") return invalid_args();
      r = nvmlDeviceSetPersistenceMode(h, on ? NVML_FEATURE_ENABLED : NVML_FEATURE_DISABLED);
      ok = fmt("%s persistence mode for GPU %s.", on ? "Enabled" : "Disabled", g.bus_id.c_str());
      fail = fmt("Unable to set persistence mode for GPU %s", g.bus_id.c_str());
    } else if (what == "pl") {
      double w = atof(arg.c_str());
      if (w <= 0) return invalid_args();
      unsigned old = g.power_limit.ok() ? g.power_limit.v : 0;
      if (g.power_min.ok() && (w * 1000 < g.power_min.v || w * 1000 > g.power_max.v)) {
        printf("Provided power limit %.2f W is not a valid power limit which should be between %.2f W and %.2f W for "
               "GPU %s\nTerminating early due to previous errors.\n",
               w, g.power_min.v / 1000.0, g.power_max.v / 1000.0, g.bus_id.c_str());
        return 2;
      }
      r = nvmlDeviceSetPowerManagementLimit(h, (unsigned)(w * 1000));
      ok = fmt("Power limit for GPU %s was set to %.2f W from %.2f W.", g.bus_id.c_str(), w, old / 1000.0);
      fail = fmt("Failed to set power management limit for GPU %s", g.bus_id.c_str());
    } else if (what == "c") {
      std::string a = lower(arg);
      nvmlComputeMode_t m;
      const char* name;
      if (a == "0" || a == "default") m = NVML_COMPUTEMODE_DEFAULT, name = "DEFAULT";
      else if (a == "2" || a == "prohibited") m = NVML_COMPUTEMODE_PROHIBITED, name = "PROHIBITED";
      else if (a == "3" || a == "exclusive_process") m = NVML_COMPUTEMODE_EXCLUSIVE_PROCESS, name = "EXCLUSIVE_PROCESS";
      else return invalid_args();
      r = nvmlDeviceSetComputeMode(h, m);
      ok = fmt("Set compute mode to %s for GPU %s.", name, g.bus_id.c_str());
      fail = fmt("Unable to set the compute mode for GPU %s", g.bus_id.c_str());
    } else if (what == "r") {
      r = geteuid() == 0 ? NVML_ERROR_NOT_SUPPORTED : NVML_ERROR_NO_PERMISSION;
      fail = fmt("Unable to reset GPU %s", g.bus_id.c_str());
    }
    if (r == NVML_SUCCESS) {
      printf("%s\n", ok.c_str());
    } else {
      printf("%s: %s\nTerminating early due to previous errors.\n", fail.c_str(), nvmlErrorString(r));
      return (int)r;
    }
  }
  if (rc == 0) printf("All done.\n");
  return rc;
}

int run_dmon(int argc, char** argv) {
  int count = -1, delay = 1;
  std::vector<std::string> ids;
  for (int i = 0; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "-c" || a == "--count") count = atoi(next().c_str());
    else if (a == "-d" || a == "--delay") delay = std::max(1, atoi(next().c_str()));
    else if (a == "-i" || a == "--id") ids = split(next(), ',');
    else if (a == "-s" || a == "-o" || a == "--format" || a == "-f") next();  // options d'affichage ignorées
    else if (a == "-h" || a == "--help") {
      printf("\n    GPU statistics are displayed in scrolling format with one line\n"
             "    per sampling interval. Metrics to be monitored can be adjusted\n"
             "    based on the width of terminal window. Monitoring is limited to\n"
             "    a maximum of 16 devices.\n\n"
             "    Usage: nvidia-smi dmon [options]\n\n"
             "    -i, --id=       Comma separated Enumeration index, PCI bus ID or UUID\n"
             "    -d, --delay=    Collection delay/interval in seconds [default=1sec]\n"
             "    -c, --count=    Collect specified number of samples and exit\n\n");
      return 0;
    } else return invalid_args();
  }
  int rc = 0;
  if (!init_nvml(rc)) return rc;
  std::vector<nvmlDevice_t> devs;
  if (!select_devices(ids, devs) || devs.empty()) {
    printf("No devices were found\n");
    nvmlShutdown();
    return 6;
  }
  printf("# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk \n");
  printf("# Idx      W      C      C      %%      %%      %%      %%      %%      %%    MHz    MHz \n");
  fflush(stdout);
  for (int n = 0; count < 0 || n < count; n++) {
    if (n) sleep_ms(delay * 1000);
    for (auto h : devs) {
      GpuSnap g = snapshot(h);
      auto u = [](const Val<unsigned>& v) { return v.ok() ? std::to_string(v.v) : std::string("-"); };
      printf("%5u %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s %6s \n", g.index,
             g.power.ok() ? std::to_string((g.power.v + 500) / 1000).c_str() : "-", u(g.temp).c_str(),
             u(g.mem_temp).c_str(), g.util.ok() ? std::to_string(g.util.v.gpu).c_str() : "-",
             g.util.ok() ? std::to_string(g.util.v.memory).c_str() : "-", u(g.enc_util).c_str(),
             u(g.dec_util).c_str(), u(g.jpg_util).c_str(), u(g.ofa_util).c_str(), u(g.clk_mem).c_str(),
             u(g.clk_gr).c_str());
    }
    fflush(stdout);
  }
  nvmlShutdown();
  return 0;
}

int run_topo(int argc, char** argv) {
  bool matrix = false;
  for (int i = 0; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-m" || a == "--matrix") matrix = true;
  }
  if (!matrix) {
    printf("\n    topo -- Display topological information about the system.\n\n"
           "    Usage: nvidia-smi topo [options]\n\n"
           "    Options include:\n"
           "    [-m | --matrix]: Display the GPUDirect communication matrix for the system.\n\n");
    return argc ? 0 : 0;
  }
  int rc = 0;
  if (!init_nvml(rc)) return rc;
  print_topo(all_devices());
  nvmlShutdown();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc > 1 && std::string(argv[1]) == "dmon") return run_dmon(argc - 2, argv + 2);
  if (argc > 1 && std::string(argv[1]) == "topo") return run_topo(argc - 2, argv + 2);

  Options o;
  bool help = false, version = false, help_qg = false, help_qa = false;
  std::string modify_what, modify_arg;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    std::string val;
    bool has_val = false;
    // Formes « --opt=valeur » et « -o valeur »
    size_t eq = a.find('=');
    std::string key = a;
    if (eq != std::string::npos && a.rfind("-", 0) == 0) {
      key = a.substr(0, eq);
      val = a.substr(eq + 1);
      has_val = true;
    }
    auto need = [&]() -> bool {
      if (has_val) return true;
      if (i + 1 < argc) {
        val = argv[++i];
        return true;
      }
      return false;
    };
    if (key == "-h" || key == "--help") help = true;
    else if (key == "--version") version = true;
    else if (key == "-L" || key == "--list-gpus") o.list = true;
    else if (key == "-q" || key == "--query") o.query = true;
    else if (key == "-x" || key == "--xml-format") o.xml = true;
    else if (key == "-i" || key == "--id") {
      if (!need()) return invalid_args();
      for (auto& s : split(val, ',')) o.ids.push_back(s);
    } else if (key == "-d" || key == "--display") {
      if (!need()) return invalid_args();
      for (auto& s : split(val, ',')) {
        std::string u = s;
        for (auto& c : u) c = (char)toupper((unsigned char)c);
        o.display.insert(u);
      }
    } else if (key == "-f" || key == "--filename") {
      if (!need()) return invalid_args();
      o.filename = val;
    } else if (key == "-l" || key == "--loop") {
      int s = 5;
      if (has_val) s = atoi(val.c_str());
      else if (i + 1 < argc && argv[i + 1][0] != '-') s = atoi(argv[++i]);
      o.loop_ms = std::max(1, s) * 1000;
    } else if (key == "-lms" || key == "--loop-ms") {
      if (!need()) return invalid_args();
      o.loop_ms = std::max(1, atoi(val.c_str()));
    } else if (key == "--query-gpu") {
      if (!need()) return invalid_args();
      o.query_gpu = val;
    } else if (key == "--query-compute-apps") {
      if (!need()) return invalid_args();
      o.query_apps = val;
    } else if (key == "--query-accounted-apps" || key == "--query-retired-pages" || key == "--query-remapped-rows") {
      // Aucune donnée de comptabilité / retrait de pages : sortie vide.
      if (!need()) return invalid_args();
      o.query_apps = "__empty__";
    } else if (key == "--format") {
      if (!need()) return invalid_args();
      o.has_format = true;
      for (auto& f : split(lower(val), ',')) {
        if (f == "csv") o.csv = true;
        else if (f == "noheader") o.noheader = true;
        else if (f == "nounits") o.nounits = true;
        else return invalid_args();
      }
    } else if (key == "--help-query-gpu") help_qg = true;
    else if (key == "--help-query-compute-apps") help_qa = true;
    else if (key == "-pm" || key == "--persistence-mode") {
      if (!need()) return invalid_args();
      modify_what = "pm", modify_arg = val;
    } else if (key == "-pl" || key == "--power-limit") {
      if (!need()) return invalid_args();
      modify_what = "pl", modify_arg = val;
    } else if (key == "-c" || key == "--compute-mode") {
      if (!need()) return invalid_args();
      modify_what = "c", modify_arg = val;
    } else if (key == "-r" || key == "--gpu-reset") {
      modify_what = "r";
    } else {
      return invalid_args();
    }
  }

  if (help) {
    // Comme le vrai outil, l'aide ne nécessite pas le pilote : la version est
    // déduite de la version NVML (« 13.580.95.05 »), lisible sans nvmlInit.
    char v[NVML_SYSTEM_NVML_VERSION_BUFFER_SIZE] = {};
    std::string ver = nvmlSystemGetNVMLVersion(v, sizeof v) == NVML_SUCCESS ? v : "";
    if (ver.find('.') != std::string::npos) ver = ver.substr(ver.find('.') + 1);
    usage(ver);
    return 0;
  }
  if (help_qg) {
    help_query_gpu();
    return 0;
  }
  if (help_qa) {
    help_query_apps();
    return 0;
  }
  if ((!o.query_gpu.empty() || !o.query_apps.empty()) && (!o.has_format || !o.csv)) {
    printf("Please specify the output format with --format=csv[,noheader][,nounits].\n\n");
    return 2;
  }
  if (!o.query_gpu.empty() && !o.query_apps.empty()) return invalid_args();
  if (o.xml && !o.query) return invalid_args();

  if (!o.filename.empty()) {
    if (!freopen(o.filename.c_str(), "w", stdout)) {
      fprintf(stderr, "Failed to open file %s for writing.\n", o.filename.c_str());
      return 2;
    }
  }

  int rc = 0;
  if (!init_nvml(rc)) return rc;
  SysInfo sys = sys_info();

  if (version) {
    std::string nvml_short = sys.driver.substr(0, sys.driver.rfind('.'));
    printf("NVIDIA-SMI version  : %s\nNVML version        : %s\nDRIVER version      : %s\nCUDA Version        : %s\n",
           sys.driver.c_str(), nvml_short.c_str(), sys.driver.c_str(), sys.cuda.c_str());
    nvmlShutdown();
    return 0;
  }
  if (sys.count == 0) {
    printf("No devices were found\n");
    nvmlShutdown();
    return 6;
  }
  std::vector<nvmlDevice_t> devs;
  if (!select_devices(o.ids, devs) || devs.empty()) {
    printf("No devices were found\n");
    nvmlShutdown();
    return 6;
  }

  if (!modify_what.empty()) {
    rc = modify(devs, modify_what, modify_arg);
    nvmlShutdown();
    return rc;
  }

  for (int iter = 0;; iter++) {
    if (iter) sleep_ms(o.loop_ms);
    std::vector<GpuSnap> gpus = snapshots(devs);
    if (o.list) {
      print_list(gpus);
    } else if (!o.query_gpu.empty()) {
      rc = query_gpu(sys, gpus, o, iter == 0);
    } else if (o.query_apps == "__empty__") {
      rc = 0;
    } else if (!o.query_apps.empty()) {
      rc = query_apps(gpus, o, iter == 0);
    } else if (o.query && o.xml) {
      rc = print_xml(sys, gpus);
    } else if (o.query) {
      rc = print_details(sys, gpus, o);
    } else {
      print_table(sys, gpus);
    }
    fflush(stdout);
    if (rc != 0 || o.loop_ms <= 0 || o.list) break;
  }
  nvmlShutdown();
  return rc;
}
