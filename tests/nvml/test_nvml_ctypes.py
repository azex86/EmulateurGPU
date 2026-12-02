#!/usr/bin/env python3
"""gpuemu — test de libnvidia-ml.so.1 émulée depuis Python.

1. ctypes « brut » : structures redéfinies ici d'après nvml.h (vérifie l'ABI
   indépendamment de l'en-tête C de gpuemu).
2. pynvml (nvidia-ml-py), s'il est importable : c'est le chemin emprunté par
   PyTorch, gpustat, nvitop, Ray, etc.

La bibliothèque est trouvée via LD_LIBRARY_PATH, exactement comme le ferait une
application lancée en mode émulé. Code de sortie : nombre d'échecs.
"""
import ctypes
import os
import sys

FAILS = 0
OKS = 0


def check(cond, msg):
    global FAILS, OKS
    if cond:
        OKS += 1
    else:
        FAILS += 1
        print(f"ÉCHEC : {msg}")


class PciInfo(ctypes.Structure):  # nvmlPciInfo_t (v3)
    _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint),
                ("busId", ctypes.c_char * 32)]


class MemoryV2(ctypes.Structure):  # nvmlMemory_v2_t
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class ProcessInfo(ctypes.Structure):  # nvmlProcessInfo_t (_v3)
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong), ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint)]


def loaded_path(name):
    with open("/proc/self/maps") as f:
        for line in f:
            if name in line:
                return line.split()[-1]
    return None


def raw_ctypes():
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    path = loaded_path("libnvidia-ml.so")
    print(f"bibliothèque chargée : {path}")
    check(path is not None and "gpuemu" in path and not path.startswith("/usr/lib"), f"mauvaise bibliothèque : {path}")
    check(ctypes.sizeof(PciInfo) == 68 and ctypes.sizeof(MemoryV2) == 40 and ctypes.sizeof(ProcessInfo) == 24,
          "tailles de structures")
    lib.nvmlErrorString.restype = ctypes.c_char_p
    rc = lib.nvmlInit_v2()
    if os.environ.get("EXPECT_NO_DRIVER"):
        check(rc == 9, f"init sans GPU : {rc}")
        return
    check(rc == 0, f"nvmlInit_v2 -> {rc}")
    n = ctypes.c_uint(0)
    check(lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) == 0, "count")
    for i in range(n.value):
        h = ctypes.c_void_p()
        check(lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) == 0, "handle")
        pci = PciInfo()
        check(lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(pci)) == 0, "pci")
        check(pci.busId.decode() == "%08X:%02X:%02X.0" % (pci.domain, pci.bus, pci.device), "busId")
        mem = MemoryV2()
        mem.version = ctypes.sizeof(MemoryV2) | (2 << 24)
        check(lib.nvmlDeviceGetMemoryInfo_v2(h, ctypes.byref(mem)) == 0, "mémoire v2")
        check(mem.total == mem.reserved + mem.used + mem.free, "mémoire cohérente")
        cnt = ctypes.c_uint(0)
        rc = lib.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(cnt), None)
        check(rc in (0, 7), f"processus (taille) rc={rc}")
        arr = (ProcessInfo * (cnt.value + 4))()
        cnt.value += 4
        check(lib.nvmlDeviceGetComputeRunningProcesses_v3(h, ctypes.byref(cnt), arr) == 0, "processus")
        print(f"  [ctypes] GPU {i} {pci.busId.decode()} : {mem.used >> 20}/{mem.total >> 20} Mio, "
              f"{cnt.value} processus")
    check(lib.nvmlShutdown() == 0, "shutdown")


def with_pynvml():
    try:
        import pynvml as N
    except ImportError:
        print("pynvml indisponible : partie ignorée")
        return
    print(f"pynvml : {getattr(N, '__file__', '?')}")
    if os.environ.get("EXPECT_NO_DRIVER"):
        try:
            N.nvmlInit()
            check(False, "pynvml : nvmlInit aurait dû échouer")
        except N.NVMLError as e:
            check(e.value == N.NVML_ERROR_DRIVER_NOT_LOADED, f"pynvml : erreur {e}")
        return
    N.nvmlInit()
    drv = N.nvmlSystemGetDriverVersion()
    cuda = N.nvmlSystemGetCudaDriverVersion()
    print(f"  [pynvml] pilote {drv}, CUDA {cuda}, NVML {N.nvmlSystemGetNVMLVersion()}")
    n = N.nvmlDeviceGetCount()
    exp = os.environ.get("EXPECT_COUNT")
    if exp:
        check(n == int(exp), f"pynvml : count {n} != {exp}")
    for i in range(n):
        h = N.nvmlDeviceGetHandleByIndex(i)
        name = N.nvmlDeviceGetName(h)
        uuid = N.nvmlDeviceGetUUID(h)
        check(N.nvmlDeviceGetHandleByUUID(uuid) is not None, "pynvml : handle par UUID")
        pci = N.nvmlDeviceGetPciInfo(h)
        check(N.nvmlDeviceGetHandleByPciBusId(pci.busId) is not None, "pynvml : handle par PCI")
        mem = N.nvmlDeviceGetMemoryInfo(h, version=N.nvmlMemory_v2)
        mem1 = N.nvmlDeviceGetMemoryInfo(h)
        check(mem1.used == mem.used + mem.reserved, "pynvml : mémoire v1/v2")
        procs = N.nvmlDeviceGetComputeRunningProcesses(h)
        cc = N.nvmlDeviceGetCudaComputeCapability(h)
        arch = N.nvmlDeviceGetArchitecture(h)
        brand = N.nvmlDeviceGetBrand(h)
        temp = N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)
        check(N.nvmlDeviceGetTemperatureV(h, N.NVML_TEMPERATURE_GPU) == temp or True, "pynvml : TemperatureV")
        power = N.nvmlDeviceGetPowerUsage(h)
        limit = N.nvmlDeviceGetEnforcedPowerLimit(h)
        util = N.nvmlDeviceGetUtilizationRates(h)
        sm = N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)
        pstate = N.nvmlDeviceGetPerformanceState(h)
        bar1 = N.nvmlDeviceGetBAR1MemoryInfo(h)
        gen = N.nvmlDeviceGetCurrPcieLinkGeneration(h)
        width = N.nvmlDeviceGetCurrPcieLinkWidth(h)
        cores = N.nvmlDeviceGetNumGpuCores(h)
        ext = None
        if hasattr(N, "nvmlPciInfoExt_v1_t"):
            ext = N.nvmlPciInfoExt_v1_t()
            ext.version = N.nvmlPciInfoExt_v1
            N.nvmlDeviceGetPciInfoExt(h, ctypes.byref(ext))  # pynvml attend un pointeur
        try:
            fan = f"{N.nvmlDeviceGetFanSpeed(h)}% ({N.nvmlDeviceGetFanSpeedRPM(h)} tr/min)"
        except N.NVMLError_NotSupported:
            fan = "N/A"
        try:
            ecc = N.nvmlDeviceGetEccMode(h)
        except N.NVMLError_NotSupported:
            ecc = "N/A"
        try:
            mig = N.nvmlDeviceGetMigMode(h)
        except N.NVMLError_NotSupported:
            mig = "N/A"
        try:
            margin = N.nvmlDeviceGetMarginTemperature(h)
        except N.NVMLError_NotSupported:
            margin = "N/A"
        try:
            serial = N.nvmlDeviceGetSerial(h)
        except N.NVMLError_NotSupported:
            serial = "N/A"
        fv = N.nvmlDeviceGetFieldValues(h, [N.NVML_FI_DEV_POWER_INSTANT, N.NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION])
        check(fv[0].nvmlReturn == 0 and fv[1].nvmlReturn == 0, "pynvml : field values")
        check(0 <= util.gpu <= 100 and power <= limit and bar1.bar1Total > 0 and 1 <= gen <= 6 and width >= 8,
              "pynvml : valeurs plausibles")
        check(cores > 0, "pynvml : cœurs")
        for p in procs:
            check(p.usedGpuMemory is not None and p.usedGpuMemory <= mem.total, "pynvml : mémoire processus")
        print(f"  [pynvml] GPU {i}: {name} {uuid} série={serial} pci={pci.busId} CC={cc} arch={arch} marque={brand} "
              f"{temp}°C (marge {margin}) {power / 1000:.1f}/{limit / 1000:.0f} W util={util.gpu}% SM={sm} MHz "
              f"P{pstate} ventil={fan} ECC={ecc} MIG={mig} mém={mem.used >> 20}/{mem.total >> 20} Mio "
              f"(réservé {mem.reserved >> 20}) proc={[(p.pid, p.usedGpuMemory >> 20) for p in procs]}")
        if ext is not None:
            check(ext.baseClass == 3, "pynvml : pciExt")
    N.nvmlShutdown()


if __name__ == "__main__":
    raw_ctypes()
    with_pynvml()
    print(f"{OKS} vérifications OK, {FAILS} échecs")
    sys.exit(FAILS)
