#!/usr/bin/env bash
# gpuemu — tests de la couche Vulkan (libgpuemu_vulkan_layer.so au-dessus de lavapipe)
#
# Usage : tests/vulkan/run_tests.sh [dossier_de_build] [test ...]
#   dossier_de_build : défaut « build-vulkan » (stage construit : ninja -C build-vulkan)
#   test             : manifests identity_rtx4090 identity_mi300x identity_arc identity_multi
#                      uuid_pci memory real_caps compute compute_multi missing_icd disabled
#                      inactive gpuemu_run smi ncnn (défaut : tous)
# Dépendances : vulkaninfo (vulkan-tools), libvulkan-dev, lavapipe (mesa-vulkan-drivers), g++.
# Le test ncnn utilise $PYTHON (défaut <racine>/.venv/bin/python) ; ignoré si ncnn est absent.
#
# La fonction emu() ci-dessous positionne EXACTEMENT les variables que « gpuemu run » doit
# ajouter pour activer la couche (voir src/vulkan/CMakeLists.txt).
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="${1:-$ROOT/build-vulkan}"
[[ "$BUILD" = /* ]] || BUILD="$ROOT/$BUILD"
shift || true
STAGE="$BUILD/stage"
VKSHARE="$STAGE/share/gpuemu/vulkan"
LAYER="$STAGE/lib/gpuemu/libgpuemu_vulkan_layer.so"
SMI="$STAGE/lib/gpuemu/bin/nvidia-smi"
OUT="$BUILD/test-vulkan"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
mkdir -p "$OUT"

export GPUEMU_IGNORE_CONFIG=1 GPUEMU_QUIET=1
unset VK_DRIVER_FILES VK_ICD_FILENAMES VK_ADD_DRIVER_FILES VK_INSTANCE_LAYERS VK_LOADER_LAYERS_ENABLE \
  VK_LOADER_DRIVERS_SELECT GPUEMU_GPUS GPUEMU_ACTIVE GPUEMU_VULKAN_DISABLE GPUEMU_VULKAN_SHOW_REAL

ALL=(manifests identity_rtx4090 identity_mi300x identity_arc identity_multi uuid_pci memory real_caps
  compute compute_multi missing_icd disabled inactive gpuemu_run smi ncnn)
TESTS=("$@")
[[ ${#TESTS[@]} -gt 0 ]] || TESTS=("${ALL[@]}")

pass=0
fail=0
skip=0
failed=()

# Nombre de GPU d'une spécification « id[:n],... »
spec_count() {
  local n=0 it its
  IFS=',' read -ra its <<<"$1"
  for it in "${its[@]}"; do
    [[ -z "$it" ]] && continue
    if [[ "$it" == *:* ]]; then n=$((n + ${it##*:})); else n=$((n + 1)); fi
  done
  echo "$n"
}

# Liste des n premiers manifestes ICD lavapipe de gpuemu (séparés par « : »)
icd_list() {
  local i l=""
  for ((i = 0; i < $1; i++)); do l+="$(printf '%s/icd.d/gpuemu_lvp_%02d.json' "$VKSHARE" "$i"):"; done
  echo "${l%:}"
}

# emu <spec> <commande...> : environnement Vulkan émulé (celui que « gpuemu run » doit fournir)
emu() {
  local spec="$1"
  shift
  env GPUEMU_GPUS="$spec" GPUEMU_ACTIVE=1 \
    VK_ADD_IMPLICIT_LAYER_PATH="$VKSHARE/implicit_layer.d" \
    VK_ADD_DRIVER_FILES="$(icd_list "$(spec_count "$spec")")" \
    VK_LOADER_DRIVERS_SELECT='*gpuemu_lvp_*' \
    "$@"
}

expect_in() {  # expect_in <texte> <chaîne...>
  local txt="$1" m
  shift
  for m in "$@"; do
    grep -qF -- "$m" <<<"$txt" || {
      echo "  attendu : « $m »"
      return 1
    }
  done
}

expect_not_in() {  # expect_not_in <texte> <chaîne...>
  local txt="$1" m
  shift
  for m in "$@"; do
    if grep -qF -- "$m" <<<"$txt"; then
      echo "  inattendu : « $m »"
      return 1
    fi
  done
}

summary() { emu "$1" vulkaninfo --summary 2>/dev/null; }

# Valeur d'un champ de vulkaninfo --summary pour le GPU n : field <texte> <n> <champ>
field() { awk -v g="GPU$2:" -v f="$3" '$1 == g {on = 1; next} /^GPU[0-9]+:/ {on = 0} on && $1 == f {sub(/^[^=]*= /, ""); print; exit}' <<<"$1"; }

VK_COMPUTE="$OUT/vk_compute"
build_compute() {
  [[ -x "$VK_COMPUTE" && "$VK_COMPUTE" -nt "$HERE/vk_compute.cpp" ]] && return 0
  g++ -std=c++20 -O2 -Wall -Wno-missing-field-initializers -I"$HERE" "$HERE/vk_compute.cpp" -o "$VK_COMPUTE" -lvulkan
}

run_one() {
  local t="$1" s
  case "$t" in
    manifests)
      [[ -f "$LAYER" ]] || { echo "  $LAYER absent"; return 1; }
      [[ -f "$VKSHARE/implicit_layer.d/gpuemu_layer.json" && -f "$VKSHARE/icd.d/gpuemu_lvp_00.json" ]] || return 1
      # Chemin de bibliothèque relatif résolu depuis le manifeste
      python3 - "$VKSHARE/implicit_layer.d/gpuemu_layer.json" <<'EOF' || return 1
import json, os, sys
m = sys.argv[1]
lib = json.load(open(m))["layer"]["library_path"]
p = os.path.normpath(os.path.join(os.path.dirname(m), lib))
assert not os.path.isabs(lib), "chemin absolu"
assert os.path.isfile(p), p
print("  couche :", p)
EOF
      # Seuls les points d'entrée de la couche sont exportés
      s="$(nm -D --defined-only "$LAYER" | awk '{print $3}' | sort | tr '\n' ' ')"
      echo "  symboles exportés : $s"
      [[ "$s" == "vkGetDeviceProcAddr vkGetInstanceProcAddr vkNegotiateLoaderLayerInterfaceVersion " ]]
      ;;
    identity_rtx4090)
      s="$(summary rtx4090)"
      expect_in "$s" "deviceName         = NVIDIA GeForce RTX 4090" "vendorID           = 0x10de" \
        "deviceID           = 0x2684" "deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" \
        "driverVersion      = 580.95.5.0" "driverID           = DRIVER_ID_NVIDIA_PROPRIETARY" \
        "driverName         = NVIDIA" "driverInfo         = 580.95.05" &&
        expect_not_in "$s" "llvmpipe" "GPU1:" || return 1
      # Version de pilote configurable (GPUEMU_NVIDIA_DRIVER), encodage NVIDIA 10/8/8/6 bits
      s="$(GPUEMU_NVIDIA_DRIVER=575.64.03 summary rtx4090)"
      expect_in "$s" "driverVersion      = 575.64.3.0" "driverInfo         = 575.64.03"
      ;;
    identity_mi300x)
      s="$(summary mi300x)"
      expect_in "$s" "deviceName         = AMD Instinct MI300X (RADV GFX940)" "vendorID           = 0x1002" \
        "deviceID           = 0x74a1" "deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" \
        "driverID           = DRIVER_ID_MESA_RADV" "driverName         = radv" "driverInfo         = Mesa " &&
        expect_not_in "$s" "llvmpipe" "LLVM" "GPU1:" || return 1
      s="$(summary rx7900xtx)"
      expect_in "$s" "deviceName         = AMD Radeon RX 7900 XTX (RADV NAVI31)" "deviceID           = 0x744c"
      ;;
    identity_arc)
      s="$(summary arc-a770)"
      expect_in "$s" "deviceName         = Intel(R) Arc(tm) A770 Graphics (DG2)" "vendorID           = 0x8086" \
        "deviceID           = 0x56a0" "deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU" \
        "driverID           = DRIVER_ID_INTEL_OPEN_SOURCE_MESA" "driverName         = Intel open-source Mesa driver" &&
        expect_not_in "$s" "llvmpipe" "GPU1:"
      ;;
    identity_multi)
      s="$(summary rtx4090,mi300x,arc-a770)"
      [[ "$(field "$s" 0 deviceName)" == "NVIDIA GeForce RTX 4090" ]] &&
        [[ "$(field "$s" 1 deviceName)" == "AMD Instinct MI300X (RADV GFX940)" ]] &&
        [[ "$(field "$s" 2 deviceName)" == "Intel(R) Arc(tm) A770 Graphics (DG2)" ]] &&
        expect_not_in "$s" "GPU3:" "llvmpipe" "RAPHAEL" || {
        echo "$s" | grep -E "GPU[0-9]|deviceName"
        return 1
      }
      # Mêmes modèles répétés : UUID distincts
      s="$(summary rtx4090:2)"
      local u0 u1
      u0="$(field "$s" 0 deviceUUID)"
      u1="$(field "$s" 1 deviceUUID)"
      echo "  rtx4090:2 → $u0 / $u1"
      [[ -n "$u0" && -n "$u1" && "$u0" != "$u1" ]]
      ;;
    uuid_pci)
      # deviceUUID = UUID NVML / nvidia-smi ; bus PCI = celui de la simulation sysfs
      [[ -x "$SMI" ]] || {
        echo "  nvidia-smi gpuemu absent : construire tout le projet"
        return 2
      }
      local spec="rtx4090,h100-sxm" i v n b
      s="$(emu "$spec" vulkaninfo 2>/dev/null)"
      n="$(GPUEMU_GPUS="$spec" "$SMI" --query-gpu=uuid,pci.bus_id --format=csv,noheader)"
      for i in 0 1; do
        v="$(field "$(summary "$spec")" "$i" deviceUUID)"
        b="$(awk -v k="$((i + 1))" '/pciBus /{c++; if (c == k) {print $3; exit}}' <<<"$s")"
        echo "  GPU$i : vulkan $v bus $b | nvidia-smi $(sed -n "$((i + 1))p" <<<"$n")"
        sed -n "$((i + 1))p" <<<"$n" | grep -qi "GPU-$v" || return 1
        sed -n "$((i + 1))p" <<<"$n" | grep -qi "$(printf ':%02X:00.0' "$b")" || return 1
      done
      ;;
    memory)
      local raw_types
      s="$(emu rtx4090 vulkaninfo 2>/dev/null)"
      raw_types="$(GPUEMU_VULKAN_DISABLE=1 emu rtx4090 vulkaninfo 2>/dev/null | grep -m1 "memoryTypes: count")"
      expect_in "$s" "memoryHeaps: count = 2" "size   = 25757220864 (0x5ff400000) (23.99 GiB)" "$raw_types" || return 1
      grep -A6 "memoryHeaps\[0\]" <<<"$s" | grep -q MEMORY_HEAP_DEVICE_LOCAL_BIT || return 1
      s="$(emu mi300x vulkaninfo 2>/dev/null)"
      expect_in "$s" "size   = 206141652992"
      ;;
    real_caps)
      # Règle essentielle : seules les propriétés d'identité diffèrent de lavapipe
      local g
      for g in rtx4090 mi300x arc-a770; do
        GPUEMU_VULKAN_DISABLE=1 emu "$g" vulkaninfo --json=0 -o "$OUT/caps_raw.json" >/dev/null 2>&1 &&
          emu "$g" vulkaninfo --json=0 -o "$OUT/caps_$g.json" >/dev/null 2>&1 || return 1
        echo "  $g :"
        python3 "$HERE/compare_caps.py" "$OUT/caps_raw.json" "$OUT/caps_$g.json" | sed 's/^/  /' || return 1
        python3 "$HERE/compare_caps.py" "$OUT/caps_raw.json" "$OUT/caps_$g.json" >/dev/null || return 1
      done
      ;;
    compute)
      build_compute || return 1
      s="$(emu rtx4090 "$VK_COMPUTE" 2>&1)"
      local rc=$?
      echo "$s" | sed 's/^/  /'
      [[ $rc -eq 0 ]] && expect_in "$s" "1 appareil(s) Vulkan" "vecadd 1048576 éléments : exact" "RÉSULTAT : OK"
      ;;
    compute_multi)
      build_compute || return 1
      s="$(emu rtx4090:2,mi300x,arc-a770 "$VK_COMPUTE" 2>&1)"
      local rc=$?
      grep -E "appareil|nom=|vecadd|réduction|RÉSULTAT|ÉCHEC" <<<"$s" | sed 's/^/  /'
      [[ $rc -eq 0 ]] && expect_in "$s" "4 appareil(s) Vulkan" "GPU3 : vecadd 1048576 éléments : exact" "RÉSULTAT : OK"
      ;;
    missing_icd)
      # 2 GPU émulés mais un seul manifeste ICD : avertissement, 1 seul appareil visible
      s="$(env GPUEMU_GPUS=rtx4090:2 GPUEMU_ACTIVE=1 VK_ADD_IMPLICIT_LAYER_PATH="$VKSHARE/implicit_layer.d" \
        VK_ADD_DRIVER_FILES="$(icd_list 1)" VK_LOADER_DRIVERS_SELECT='*gpuemu_lvp_*' vulkaninfo --summary 2>&1)"
      expect_in "$s" "2 GPU émulé(s) mais 1 instance(s) lavapipe" "NVIDIA GeForce RTX 4090" && expect_not_in "$s" "GPU1:"
      ;;
    disabled)
      # GPUEMU_VULKAN_DISABLE=1 : couche désactivée, lavapipe brut
      s="$(GPUEMU_VULKAN_DISABLE=1 summary rtx4090)"
      expect_in "$s" "llvmpipe" && expect_not_in "$s" "RTX 4090"
      ;;
    inactive)
      # Sans GPUEMU_ACTIVE (couche implicite non activée) ou sans GPU configuré : transparent
      s="$(emu rtx4090 env -u GPUEMU_ACTIVE vulkaninfo --summary 2>/dev/null)"
      expect_in "$s" "llvmpipe" && expect_not_in "$s" "RTX 4090" || return 1
      s="$(emu rtx4090 env GPUEMU_GPUS= vulkaninfo --summary 2>/dev/null)"
      expect_in "$s" "llvmpipe" && expect_not_in "$s" "RTX 4090"
      ;;
    gpuemu_run)
      # Sous « gpuemu run » (LD_PRELOAD sysfs, bibliothèques CUDA/HIP/OpenCL émulées)
      [[ -x "$STAGE/bin/gpuemu" ]] || {
        echo "  gpuemu absent : construire tout le projet"
        return 2
      }
      build_compute || return 1
      s="$(emu rtx4090,mi300x "$STAGE/bin/gpuemu" run --gpu rtx4090,mi300x -- "$VK_COMPUTE" 2>&1)"
      local rc=$?
      grep -E "nom=|RÉSULTAT|ÉCHEC" <<<"$s" | sed 's/^/  /'
      [[ $rc -eq 0 ]] && expect_in "$s" "RÉSULTAT : OK" && grep -q "LD_PRELOAD" < <(emu rtx4090 "$STAGE/bin/gpuemu" run --gpu rtx4090 -- env)
      ;;
    smi)
      # La mémoire allouée en Vulkan apparaît dans nvidia-smi (état partagé gpuemu)
      [[ -x "$SMI" ]] || {
        echo "  nvidia-smi gpuemu absent : construire tout le projet"
        return 2
      }
      build_compute || return 1
      local pid q
      emu rtx4090 "$VK_COMPUTE" --hold 4 >"$OUT/hold.log" 2>&1 &
      pid=$!
      for _ in $(seq 50); do grep -q PRÊT "$OUT/hold.log" 2>/dev/null && break; sleep 0.1; done
      q="$(GPUEMU_GPUS=rtx4090 "$SMI" --query-compute-apps=pid,used_memory --format=csv,noheader)"
      echo "  nvidia-smi : $q"
      kill "$pid" 2>/dev/null
      wait "$pid" 2>/dev/null
      grep -q "^$pid, 256 MiB" <<<"$q"
      ;;
    ncnn)
      "$PYTHON" -c "import ncnn" 2>/dev/null || {
        echo "  module Python ncnn indisponible ($PYTHON)"
        return 2
      }
      s="$(emu rtx4090 "$PYTHON" "$HERE/ncnn_test.py" --expect-count 1 --expect-name "NVIDIA GeForce RTX 4090" --expect-vendor 0x10de 2>&1)"
      local rc=$?
      echo "$s" | sed 's/^/  /'
      [[ $rc -eq 0 ]] || return 1
      s="$(emu rtx4090,mi300x "$PYTHON" "$HERE/ncnn_test.py" --expect-count 2 --expect-name "RTX 4090" 2>&1)"
      rc=$?
      grep -E "GPU[0-9] |RÉSULTAT|ÉCHEC" <<<"$s" | sed 's/^/  /'
      [[ $rc -eq 0 ]]
      ;;
    *)
      echo "test inconnu : $t"
      return 1
      ;;
  esac
}

for t in "${TESTS[@]}"; do
  echo "=== $t"
  run_one "$t"
  rc=$?
  if [[ $rc -eq 0 ]]; then
    pass=$((pass + 1))
  elif [[ $rc -eq 2 ]]; then
    skip=$((skip + 1))
    echo "--- ignoré : $t"
  else
    fail=$((fail + 1))
    failed+=("$t")
    echo "*** ÉCHEC : $t"
  fi
done
echo "=== Bilan Vulkan : $pass réussi(s), $fail échec(s), $skip ignoré(s) ${failed[*]:-}"
[[ $fail -eq 0 ]]
