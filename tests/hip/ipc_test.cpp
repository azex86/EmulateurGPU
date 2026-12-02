// gpuemu — test IPC mémoire HIP entre deux processus (hipIpcGetMemHandle /
// hipIpcOpenMemHandle) : le parent écrit, l'enfant lit et modifie, le parent vérifie.
#include <hip/hip_runtime_api.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <vector>

int main() {
  const size_t n = 1 << 20;  // 4 Mio d'entiers (allocation projetée, partageable)
  int* d = nullptr;
  if (hipMalloc(&d, n * sizeof(int)) != hipSuccess) return 1;
  std::vector<int> h(n);
  for (size_t i = 0; i < n; i++) h[i] = (int)i;
  hipMemcpy(d, h.data(), n * sizeof(int), hipMemcpyHostToDevice);
  hipIpcMemHandle_t handle;
  if (hipIpcGetMemHandle(&handle, d) != hipSuccess) {
    printf("hipIpcGetMemHandle a échoué\n");
    return 1;
  }
  int fd[2];
  if (pipe(fd) != 0) return 1;
  pid_t pid = fork();
  if (pid == 0) {
    close(fd[1]);
    hipIpcMemHandle_t hh;
    if (read(fd[0], &hh, sizeof hh) != (ssize_t)sizeof hh) _exit(3);
    int* p = nullptr;
    hipError_t e = hipIpcOpenMemHandle((void**)&p, hh, hipIpcMemLazyEnablePeerAccess);
    if (e != hipSuccess) {
      printf("enfant : hipIpcOpenMemHandle -> %s\n", hipGetErrorName(e));
      _exit(2);
    }
    int v[2];
    hipMemcpy(v, p + 12345, sizeof v, hipMemcpyDeviceToHost);
    int one = -1;
    hipMemcpy(p, &one, sizeof one, hipMemcpyHostToDevice);  // écriture visible du parent
    hipIpcCloseMemHandle(p);
    _exit(v[0] == 12345 && v[1] == 12346 ? 0 : 4);
  }
  close(fd[0]);
  if (write(fd[1], &handle, sizeof handle) != (ssize_t)sizeof handle) return 1;
  close(fd[1]);
  int st = 0;
  waitpid(pid, &st, 0);
  int first = 0;
  hipMemcpy(&first, d, sizeof first, hipMemcpyDeviceToHost);
  bool ok = WIFEXITED(st) && WEXITSTATUS(st) == 0 && first == -1;
  printf("IPC : enfant=%d, valeur écrite par l'enfant=%d -> %s\n", WEXITSTATUS(st), first, ok ? "OK" : "ÉCHEC");
  hipFree(d);
  return ok ? 0 : 1;
}
