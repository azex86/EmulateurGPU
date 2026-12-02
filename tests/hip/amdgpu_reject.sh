#!/usr/bin/env bash
# gpuemu — un programme HIP dont le binaire embarqué ne contient que du code objet
# AMDGPU (bundle clang « hipv4-amdgcn-amd-amdhsa--gfx942 ») doit échouer proprement :
# hipErrorNoBinaryForGpu + message « ISA AMDGPU non supportée par gpuemu ».
# Nécessite clang++-22, llc-22 et clang-offload-bundler-22 (sinon test ignoré).
# Usage : amdgpu_reject.sh <dossier_temporaire> <dossier_libamdhip64>
set -euo pipefail
OUT="$1"
LIB="$2"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for t in clang++-22 llc-22 clang-offload-bundler-22; do
  command -v "$t" >/dev/null || { echo "($t absent : test ignoré)"; exit 0; }
done
cd "$OUT"
clang++-22 -x hip --offload-arch=gfx942 -nogpulib -nogpuinc --cuda-device-only -fgpu-rdc -c "$HERE/amdgpu_kernel.hip" -o amd_dev.bc
llc-22 -march=amdgcn -mcpu=gfx942 -filetype=obj amd_dev.bc -o amd_isa.o
: >empty_host
clang-offload-bundler-22 -type=o -targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--gfx942 \
  -input=empty_host -input=amd_isa.o -output=amd.hipfb
clang++-22 -x hip --offload-host-only -nogpuinc -nogpulib --no-offload-new-driver \
  -Xclang -fcuda-include-gpubinary -Xclang amd.hipfb -c "$HERE/amdgpu_kernel.hip" -o amd_host.o
clang++-22 amd_host.o -L"$LIB" -lamdhip64 -Wl,-rpath,"$LIB" -o amdgpu_reject
./amdgpu_reject 2>amdgpu_reject.err
grep -q "ISA AMDGPU non supportée par gpuemu : recompilez avec gpuemu-hipcc" amdgpu_reject.err
cat amdgpu_reject.err
