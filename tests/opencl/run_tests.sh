#!/usr/bin/env bash
# Tests OpenCL (tests/opencl/ocl_*.c, construits par « ninja opencl_tests ») sous « gpuemu run ».
# Usage : tests/opencl/run_tests.sh [dossier_de_build]   (défaut : build)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
build="${1:-$here/../../build}"
stage="$(cd "$build/stage" && pwd)"
ninja -C "$build" opencl_tests >/dev/null || { echo "== construction des tests OpenCL impossible"; exit 1; }
export GPUEMU_QUIET=1
pass=0; fail=0
for spec in rtx4090,arc-a770 mi300x; do
  echo "== GPU : $spec"
  for t in "$build"/tests/opencl/ocl_*; do
    [[ -x $t ]] || continue
    name="$(basename "$t")"; log="$build/tests/opencl/$name.${spec//[,:]/_}.log"
    if timeout 300 "$stage/bin/gpuemu" run --gpu "$spec" -- "$t" >"$log" 2>&1; then
      pass=$((pass+1)); printf '  [ OK ] %s\n' "$name"
    else
      fail=$((fail+1)); printf '  [ÉCHEC] %s (voir %s)\n' "$name" "$log"; tail -5 "$log" | sed 's/^/        /'
    fi
  done
done
echo "== Résultat : $pass réussis, $fail échecs"
[[ $fail -eq 0 ]]
