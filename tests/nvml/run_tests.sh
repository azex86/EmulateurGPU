#!/usr/bin/env bash
# gpuemu — suite de tests de la NVML émulée (libnvidia-ml.so.1) et de nvidia-smi.
#
# Usage : tests/nvml/run_tests.sh [dossier_de_build] [test_nvml_dlopen] [fake_workload]
#   dossier_de_build : par défaut build-nvml (doit contenir stage/lib/gpuemu/...)
#   Les deux binaires de test sont compilés à la volée s'ils ne sont pas fournis.
#   PYNVML_PATH=<dossier contenant pynvml.py> active la partie pynvml du test Python.
set -u

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="$(cd "${1:-$SRC_DIR/build-nvml}" && pwd)"
LIBDIR="$BUILD/stage/lib/gpuemu/nvidia"
SMI="$BUILD/stage/lib/gpuemu/bin/nvidia-smi"
WORK="$BUILD/tests_nvml"
mkdir -p "$WORK"

PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); echo "  [OK]    $*"; }
ko() { FAIL=$((FAIL + 1)); echo "  [ÉCHEC] $*"; }
expect() { if eval "$1"; then ok "$2"; else ko "$2"; fi; }

[[ -f "$LIBDIR/libnvidia-ml.so.1" && -x "$SMI" ]] || {
  echo "Cibles absentes : ninja -C $BUILD gpuemu_nvml nvidia-smi"
  exit 1
}

# --- Binaires de test ----------------------------------------------------------
DLTEST="${2:-}"
WORKLOAD="${3:-}"
if [[ -z "$DLTEST" ]]; then
  DLTEST="$WORK/test_nvml_dlopen"
  cc -std=c11 -O1 -Wall -I "$SRC_DIR/src/nvml" "$SRC_DIR/tests/nvml/test_nvml_dlopen.c" -ldl -o "$DLTEST" || exit 1
fi
if [[ -z "$WORKLOAD" ]]; then
  WORKLOAD="$WORK/fake_workload"
  CORE="$BUILD/src/core/libgpuemu_core.a"
  [[ -f "$CORE" ]] || ninja -C "$BUILD" gpuemu_core >/dev/null
  c++ -std=c++20 -O1 -I "$SRC_DIR/include" "$SRC_DIR/tests/nvml/fake_workload.cpp" "$CORE" -pthread -o "$WORKLOAD" || exit 1
fi

export LD_LIBRARY_PATH="$LIBDIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GPUEMU_IGNORE_CONFIG=1
[[ -n "${PYNVML_PATH:-}" ]] && export PYTHONPATH="$PYNVML_PATH${PYTHONPATH:+:$PYTHONPATH}"

# --- 1. Symboles exportés ---------------------------------------------------------
echo "== Symboles exportés"
REAL=/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
nm -D --defined-only "$LIBDIR/libnvidia-ml.so.1" | awk '{print $3}' | LC_ALL=C sort >"$WORK/ours.txt"
expect '! grep -qv "^nvml" "$WORK/ours.txt"' "seuls des symboles nvml* sont exportés ($(wc -l <"$WORK/ours.txt"))"
expect '[[ "$(objdump -p "$LIBDIR/libnvidia-ml.so.1" | awk "/SONAME/{print \$2}")" == libnvidia-ml.so.1 ]]' "SONAME libnvidia-ml.so.1"
if [[ -e "$REAL" ]]; then
  nm -D --defined-only "$REAL" | awk '{print $3}' | LC_ALL=C sort >"$WORK/real.txt"
  MISSING=$(LC_ALL=C comm -23 "$WORK/real.txt" "$WORK/ours.txt")
  expect '[[ -z "$MISSING" ]]' "tous les symboles du vrai pilote ($(wc -l <"$WORK/real.txt")) sont présents ${MISSING:+(manquent : $MISSING)}"
fi

# --- 2. Aucun GPU NVIDIA émulé --------------------------------------------------
echo "== Sans GPU NVIDIA émulé"
for spec in "" "mi300x" "arc-a770"; do
  OUT=$(GPUEMU_GPUS="$spec" "$SMI" 2>&1)
  RC=$?
  expect '[[ $RC -eq 9 && "$OUT" == "NVIDIA-SMI has failed because it couldn'"'"'t communicate with the NVIDIA driver."* ]]' \
    "nvidia-smi (GPUEMU_GPUS='$spec') : message du pilote absent, code 9"
done
GPUEMU_GPUS= EXPECT_NO_DRIVER=1 "$DLTEST" >"$WORK/nodrv.log" 2>&1
expect '[[ $? -eq 0 ]]' "dlopen : nvmlInit -> NVML_ERROR_DRIVER_NOT_LOADED"
GPUEMU_GPUS= EXPECT_NO_DRIVER=1 python3 "$SRC_DIR/tests/nvml/test_nvml_ctypes.py" >"$WORK/nodrv_py.log" 2>&1
expect '[[ $? -eq 0 ]]' "ctypes/pynvml sans GPU"

# --- 3. Configuration mixte, au repos ----------------------------------------------
echo "== GPUEMU_GPUS=rtx4090:2,a100-80gb,mi300x (au repos)"
export GPUEMU_GPUS="rtx4090:2,a100-80gb,mi300x"
"$DLTEST" >"$WORK/idle.log" 2>&1
expect '[[ $? -eq 0 ]] && grep -q "^3 GPU NVIDIA" "$WORK/idle.log"' "dlopen : 3 GPU NVIDIA, ABI et cohérence ($(tail -1 "$WORK/idle.log"))"
TABLE=$("$SMI")
expect '[[ $? -eq 0 ]]' "nvidia-smi : code 0"
BAD=$(echo "$TABLE" | tail -n +2 | awk 'length($0) != 91 && length($0) != 89' | wc -l)
expect '[[ $BAD -eq 0 ]]' "tableau : toutes les lignes font 91 colonnes"
expect 'echo "$TABLE" | grep -q "NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0"' "en-tête NVIDIA-SMI / Driver / CUDA"
expect '[[ $(echo "$TABLE" | grep -c "NVIDIA GeForce RTX 4090") -eq 2 && $(echo "$TABLE" | grep -c "A100-SXM4-80GB") -eq 1 ]]' "tableau : 2x RTX 4090 + A100, pas de MI300X"
expect '[[ $("$SMI" -L | grep -c "^GPU [0-9]: .* (UUID: GPU-") -eq 3 ]]' "-L"
CSV=$("$SMI" --query-gpu=index,name,uuid,serial,pci.bus_id,driver_version,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,clocks.max.sm,compute_cap,pstate,fan.speed,count --format=csv)
expect '[[ $(echo "$CSV" | wc -l) -eq 4 && "$(echo "$CSV" | head -1)" == "index, name, uuid, serial, pci.bus_id, driver_version, memory.total [MiB], memory.used [MiB], memory.free [MiB], utilization.gpu [%], utilization.memory [%], temperature.gpu, power.draw [W], power.limit [W], clocks.current.sm [MHz], clocks.current.memory [MHz], clocks.max.sm [MHz], compute_cap, pstate, fan.speed [%], count" ]]' "--query-gpu (en-têtes)"
expect 'echo "$CSV" | grep -q "^2, NVIDIA A100-SXM4-80GB, GPU-.*, 81920 MiB, .*, 8.0, P0, \[N/A\], 3$"' "--query-gpu (valeurs A100)"
NU=$("$SMI" --query-gpu=memory.total,power.limit --format=csv,noheader,nounits -i 0)
expect '[[ "$NU" == "24564, 450.00" ]]' "--format=csv,noheader,nounits -i 0 ($NU)"
"$SMI" --query-gpu=pas.un.champ --format=csv >/dev/null
expect '[[ $? -eq 2 ]]' "champ invalide : code 2"
UUID1=$("$SMI" --query-gpu=uuid --format=csv,noheader -i 1)
expect '[[ "$("$SMI" -i "$UUID1" --query-gpu=index --format=csv,noheader)" == 1 ]]' "-i <UUID>"
expect '[[ "$("$SMI" -i 5 -L; echo $?)" == *"No devices were found"*6 ]]' "-i inexistant : No devices were found, code 6"
expect '"$SMI" -q | grep -q "Product Architecture                  : Ada Lovelace"' "-q"
expect '[[ $("$SMI" -q -d MEMORY | grep -c "FB Memory Usage") -eq 3 && $("$SMI" -q -d MEMORY | grep -c "Product Name") -eq 0 ]]' "-q -d MEMORY"
expect '"$SMI" -q -x | grep -q "<product_name>NVIDIA A100-SXM4-80GB</product_name>"' "-q -x"
expect '[[ $(timeout 2.5 "$SMI" --query-gpu=index --format=csv,noheader -lms 500 | wc -l) -ge 9 ]]' "-lms (boucle)"
python3 "$SRC_DIR/tests/nvml/test_nvml_ctypes.py" >"$WORK/idle_py.log" 2>&1
expect '[[ $? -eq 0 ]]' "ctypes/pynvml au repos ($(tail -1 "$WORK/idle_py.log"))"

# --- 4. Avec une charge de travail (processus du segment partagé) -----------------
echo "== Avec charge de travail sur le GPU global 2 (A100)"
"$WORKLOAD" 2 3000 6 100 >"$WORK/wl.txt" &
WPID=$!
for _ in $(seq 50); do grep -q READY "$WORK/wl.txt" 2>/dev/null && break; sleep 0.1; done
sleep 1.5
EXPECT_PID=$WPID EXPECT_PID_GPU=2 EXPECT_PID_MIB=3000 EXPECT_BUSY_GPU=2 "$DLTEST" >"$WORK/busy.log" 2>&1
expect '[[ $? -eq 0 ]]' "dlopen : processus $WPID visible (3000 Mio) et GPU actif ($(tail -1 "$WORK/busy.log"))"
APPS=$("$SMI" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
expect 'echo "$APPS" | grep -q "^$WPID, .*fake_workload, 3000 MiB$"' "--query-compute-apps"
expect '"$SMI" | grep -Eq "^\|    2   N/A  N/A +$WPID +C   .*fake_workload +3000MiB \|$"' "tableau : section Processes"
LOAD=$("$SMI" -i 2 --query-gpu=utilization.gpu,pstate,memory.used --format=csv,noheader,nounits)
# (l'occupation est mesurée par fenêtres d'une seconde dans le segment partagé : 80-100 %)
expect '[[ "$LOAD" =~ ^([5-9][0-9]|100),\ P0,\ 3001$ ]]' "A100 chargé : utilisation, P0, mémoire ($LOAD)"
python3 "$SRC_DIR/tests/nvml/test_nvml_ctypes.py" >"$WORK/busy_py.log" 2>&1
expect '[[ $? -eq 0 ]]' "ctypes/pynvml en charge"
wait "$WPID"
sleep 0.2
expect '[[ -z "$("$SMI" --query-compute-apps=pid --format=csv,noheader | grep -w "$WPID")" ]]' "processus terminé : disparu de la liste"

echo
echo "Résultat : $PASS OK, $FAIL échec(s)"
[[ $FAIL -eq 0 ]]
