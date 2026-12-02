#include "gpuemu/shared_state.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <mutex>

#include "gpuemu/common.h"
#include "gpuemu/devices.h"

namespace gpuemu::shm {

namespace {

constexpr uint32_t kMagic = 0x47454d55;  // "GEMU"
constexpr uint32_t kVersion = 1;

struct ProcSlot {
  std::atomic<int32_t> pid;
  std::atomic<int32_t> device;
  std::atomic<int64_t> mem;
  char name[96];
};

struct DevSlot {
  std::atomic<uint32_t> lock;
  uint32_t pad;
  uint64_t cur_sec;
  uint64_t cur_busy;
  uint64_t prev_busy;
  std::atomic<uint64_t> kernels;
};

struct Segment {
  std::atomic<uint32_t> magic;
  uint32_t version;
  ProcSlot procs[kMaxProcs];
  DevSlot devs[kMaxDevices];
};

Segment* seg() {
  static Segment* s = [] () -> Segment* {
    // Un segment par configuration (liste ordonnée des modèles émulés) : deux
    // sessions avec des GPUEMU_GPUS différents ne mélangent pas leurs compteurs.
    std::string key;
    for (auto& d : emu_devices()) key += d.profile->id + ",";
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : key) { h ^= c; h *= 1099511628211ull; }
    std::string path = format("/dev/shm/gpuemu-%u-%016llx.state", (unsigned)getuid(), (unsigned long long)h);
    int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) return nullptr;
    struct stat st;
    if (fstat(fd, &st) == 0 && (size_t)st.st_size < sizeof(Segment)) {
      if (ftruncate(fd, sizeof(Segment)) != 0) {
        close(fd);
        return nullptr;
      }
    }
    void* p = mmap(nullptr, sizeof(Segment), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return nullptr;
    auto* sg = (Segment*)p;
    uint32_t m = sg->magic.load();
    if (m != kMagic || sg->version != kVersion) {
      // Segment neuf (rempli de zéros) ou d'une version différente : on (ré)initialise.
      memset((void*)sg, 0, sizeof(Segment));
      sg->version = kVersion;
      sg->magic.store(kMagic);
    }
    return sg;
  }();
  return s;
}

bool pid_alive(int pid) {
  if (pid <= 0) return false;
  if (kill(pid, 0) == 0) return true;
  return errno != ESRCH;
}

std::string self_name() {
  char buf[512];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n <= 0) return "?";
  buf[n] = 0;
  return buf;
}

ProcSlot* my_slot(int device) {
  Segment* s = seg();
  if (!s) return nullptr;
  int me = getpid();
  for (auto& p : s->procs)
    if (p.pid.load() == me && p.device.load() == device) return &p;
  // Réclame un emplacement libre (ou celui d'un processus mort)
  for (auto& p : s->procs) {
    int cur = p.pid.load();
    if (cur != 0 && pid_alive(cur)) continue;
    if (p.pid.compare_exchange_strong(cur, me)) {
      p.device.store(device);
      p.mem.store(0);
      copy_cstr(p.name, sizeof p.name, self_name());
      return &p;
    }
  }
  return nullptr;
}

void lock(DevSlot& d) {
  uint32_t z = 0;
  int spins = 0;
  while (!d.lock.compare_exchange_weak(z, 1)) {
    z = 0;
    if (++spins > 1000) {
      usleep(10);
      if (spins > 200000) {  // verrou abandonné par un processus tué : on force
        d.lock.store(0);
        spins = 0;
      }
    }
  }
}
void unlock(DevSlot& d) { d.lock.store(0); }

}  // namespace

uint64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

void add_mem(int device, int64_t delta) {
  if (device < 0 || device >= kMaxDevices) return;
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (ProcSlot* p = my_slot(device)) {
    int64_t v = p->mem.fetch_add(delta) + delta;
    if (v < 0) p->mem.store(0);
  }
}

void report_kernel(int device, uint64_t start_ns, uint64_t end_ns) {
  Segment* s = seg();
  if (!s || device < 0 || device >= kMaxDevices) return;
  {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    my_slot(device);  // le processus apparaît dans la liste dès son premier noyau
  }
  DevSlot& d = s->devs[device];
  d.kernels.fetch_add(1);
  lock(d);
  uint64_t sec = end_ns / 1000000000ull;
  if (sec != d.cur_sec) {
    d.prev_busy = (sec == d.cur_sec + 1) ? d.cur_busy : 0;
    d.cur_sec = sec;
    d.cur_busy = 0;
  }
  uint64_t dur = end_ns > start_ns ? end_ns - start_ns : 0;
  d.cur_busy += dur;
  unlock(d);
}

std::vector<ProcInfo> list_processes() {
  std::vector<ProcInfo> r;
  Segment* s = seg();
  if (!s) return r;
  for (auto& p : s->procs) {
    int pid = p.pid.load();
    if (!pid_alive(pid)) continue;
    ProcInfo pi;
    pi.pid = pid;
    pi.device = p.device.load();
    int64_t m = p.mem.load();
    pi.mem_used = m > 0 ? (uint64_t)m : 0;
    pi.name = std::string(p.name, strnlen(p.name, sizeof p.name));
    r.push_back(pi);
  }
  return r;
}

DeviceActivity device_activity(int device) {
  DeviceActivity a;
  Segment* s = seg();
  if (!s || device < 0 || device >= kMaxDevices) return a;
  for (auto& pi : list_processes())
    if (pi.device == device) a.mem_used += pi.mem_used;
  DevSlot& d = s->devs[device];
  a.kernels_launched = d.kernels.load();
  lock(d);
  uint64_t sec = now_ns() / 1000000000ull;
  uint64_t busy = 0;
  if (sec == d.cur_sec) busy = std::max(d.prev_busy, d.cur_busy);
  else if (sec == d.cur_sec + 1) busy = d.cur_busy;
  unlock(d);
  // Les noyaux s'exécutent sur plusieurs threads CPU : le temps mesuré est un
  // temps « mur », on le rapporte directement à la seconde écoulée.
  int pct = (int)(busy / 10000000ull);
  a.utilization_pct = pct > 100 ? 100 : pct;
  return a;
}

}  // namespace gpuemu::shm
