#!/usr/bin/env bash
# Lance toutes les suites de tests de gpuemu et affiche un bilan.
# Usage : tests/run_all.sh [dossier_de_build] [suite ...]
#   suites : nvml cuda hip opencl preload vulkan torch (défaut : toutes)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
build="$(cd "${1:-$here/../build}" && pwd)"
shift || true
suites=("$@")
[[ ${#suites[@]} -eq 0 ]] && suites=(nvml cuda hip opencl preload vulkan torch)
ninja -C "$build" >/dev/null || { echo "La construction a échoué : ninja -C $build"; exit 1; }
declare -A res
for s in "${suites[@]}"; do
  echo; echo "########## $s"
  start=$(date +%s)
  args=("$build")
  [[ $s == preload ]] && args=("$build/stage/lib/gpuemu/libgpuemu_preload.so" "$build")
  if bash "$here/$s/run_tests.sh" "${args[@]}"; then res[$s]="OK"; else res[$s]="ÉCHEC"; fi
  res[$s]+=" ($(( $(date +%s) - start )) s)"
done
echo; echo "########## Bilan"
rc=0
for s in "${suites[@]}"; do printf '  %-8s %s\n' "$s" "${res[$s]}"; [[ ${res[$s]} == OK* ]] || rc=1; done
exit $rc
