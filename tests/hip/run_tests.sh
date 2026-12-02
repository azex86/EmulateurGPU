#!/usr/bin/env bash
# gpuemu — tests de la pile HIP émulée (libamdhip64, gpuemu-hipcc, rocm-smi, amd-smi)
#
# Usage : tests/hip/run_tests.sh [dossier_de_build] [test ...]
#   dossier_de_build : défaut « build-hip » (doit contenir stage/ construit :
#                      ninja -C build-hip gpuemu_hip rocm-smi amd-smi)
#   test             : abi_probe hip_query vecadd reduce_atomics printf_math fp16_warp
#                      multitu module_test ipc amdgpu_reject rocm_smi amd_smi (défaut : tous)
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="${1:-$ROOT/build-hip}"
[[ "$BUILD" = /* ]] || BUILD="$ROOT/$BUILD"
shift || true
STAGE="$BUILD/stage"
HIPCC="$STAGE/bin/gpuemu-hipcc"
LIBDIR="$STAGE/lib/gpuemu/amd"
TOOLS="$STAGE/lib/gpuemu/bin"
INC="$STAGE/share/gpuemu/hip/include"
OUT="$BUILD/test-hip"
mkdir -p "$OUT"

export GPUEMU_GPUS="${GPUEMU_GPUS:-mi300x:2,rx7900xtx}"
export LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GPUEMU_IGNORE_CONFIG=1

ALL=(abi_probe hip_query vecadd reduce_atomics printf_math fp16_warp multitu module_test ipc amdgpu_reject rocm_smi amd_smi)
TESTS=("$@")
[[ ${#TESTS[@]} -gt 0 ]] || TESTS=("${ALL[@]}")

pass=0
fail=0
failed=()

hipcc_build() {  # hipcc_build <sortie> <sources...>
  local out="$1"
  shift
  "$HIPCC" "$@" -o "$OUT/$out" >"$OUT/$out.build.log" 2>&1 || {
    cat "$OUT/$out.build.log"
    return 1
  }
}

run_one() {
  local t="$1"
  case "$t" in
    abi_probe)
      g++ -std=c++17 -O1 "$HERE/abi_probe.cpp" -o "$OUT/abi_probe" -ldl && "$OUT/abi_probe" "$LIBDIR/libamdhip64.so.7" ;;
    hip_query)
      g++ -std=c++17 -I"$INC" "$HERE/hip_query.cpp" -L"$LIBDIR" -lamdhip64 -Wl,-rpath,"$LIBDIR" -o "$OUT/hip_query" &&
        "$OUT/hip_query" && {
        # La bibliothèque chargée doit être celle de gpuemu, pas /usr/lib
        local dbg vis
        dbg="$(LD_DEBUG=libs "$OUT/hip_query" 2>&1 >/dev/null)"
        grep -q "calling init: $LIBDIR/libamdhip64.so.7" <<<"$dbg" || { echo "mauvaise libamdhip64 chargée"; return 1; }
        vis="$(HIP_VISIBLE_DEVICES=2 "$OUT/hip_query")"
        grep -q "^1 appareil" <<<"$vis" || { echo "HIP_VISIBLE_DEVICES ignoré"; return 1; }
      }
      ;;
    vecadd | reduce_atomics | printf_math | fp16_warp)
      hipcc_build "$t" "$HERE/$t.hip" && "$OUT/$t" ;;
    multitu)
      "$HIPCC" -c "$HERE/multitu_kernels.hip" -o "$OUT/mk.o" && "$HIPCC" -c "$HERE/multitu_main.hip" -o "$OUT/mm.o" &&
        "$HIPCC" "$OUT/mk.o" "$OUT/mm.o" -o "$OUT/multitu" && "$OUT/multitu" ;;
    module_test)
      "$HIPCC" --gpuemu-ptx "$HERE/module_kernels.hip" -o "$OUT/module_kernels.ptx" &&
        hipcc_build module_test "$HERE/module_test.cpp" && "$OUT/module_test" "$OUT/module_kernels.ptx" ;;
    ipc)
      g++ -std=c++17 -I"$INC" "$HERE/ipc_test.cpp" -L"$LIBDIR" -lamdhip64 -Wl,-rpath,"$LIBDIR" -o "$OUT/ipc_test" &&
        "$OUT/ipc_test" ;;
    amdgpu_reject)
      # Programme dont le binaire embarqué ne contient que de l'ISA AMDGPU (bundle clang réel)
      bash "$HERE/amdgpu_reject.sh" "$OUT" "$LIBDIR" ;;
    rocm_smi)
      grep -q "Concise Info" <<<"$("$TOOLS/rocm-smi")" &&
        grep -q "GFX Version:.*gfx942" <<<"$("$TOOLS/rocm-smi" --showproductname)" &&
        grep -q '"VRAM Total Memory (B)": "206141652992"' <<<"$("$TOOLS/rocm-smi" --showmeminfo vram --json)" &&
        "$TOOLS/rocm-smi" --showuse --showtemp --showpower --showbus --showuniqueid --showdriverversion -i --csv >/dev/null &&
        "$TOOLS/rocm-smi"
      ;;
    amd_smi)
      grep -q "KFD_ID" <<<"$("$TOOLS/amd-smi" list)" &&
        grep -q "TARGET_GRAPHICS_VERSION: gfx1100" <<<"$("$TOOLS/amd-smi" static -a)" &&
        grep -q '"gfx_activity"' <<<"$("$TOOLS/amd-smi" metric -u -m --json)" && "$TOOLS/amd-smi" version ;;
    *)
      echo "test inconnu : $t"
      return 1
      ;;
  esac
}

for t in "${TESTS[@]}"; do
  echo "=== $t"
  if run_one "$t"; then
    pass=$((pass + 1))
  else
    fail=$((fail + 1))
    failed+=("$t")
    echo "*** ÉCHEC : $t"
  fi
done
echo "=== Bilan HIP : $pass réussi(s), $fail échec(s) ${failed[*]:-}"
[[ $fail -eq 0 ]]
