#!/usr/bin/env bash
# Tests CUDA de bout en bout : compilation avec gpuemu-cc, exécution avec « gpuemu run ».
# Usage : tests/cuda/run_tests.sh [dossier_de_build]   (défaut : build)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
build="${1:-$here/../../build}"
stage="$(cd "$build/stage" && pwd)"
out="$build/tests/cuda"
mkdir -p "$out"
cc="$stage/bin/gpuemu-cc"
run="$stage/bin/gpuemu run"
export GPUEMU_QUIET=1
pass=0; fail=0
t() {  # t <nom> <spec gpu> <binaire> [args] -- vérifie le code retour
  local name="$1" spec="$2"; shift 2
  local log="$out/$name.log"
  if env "${ENVV[@]}" $run --gpu "$spec" -- "$@" >"$log" 2>&1; then
    pass=$((pass+1)); printf '  [ OK ] %-28s %s\n' "$name" "$(grep -vE '^\s*$' "$log" | tail -2 | head -1 | cut -c1-90)"
  else
    fail=$((fail+1)); printf '  [ÉCHEC] %-27s (voir %s)\n' "$name" "$log"; tail -5 "$log" | sed 's/^/        /'
  fi
}
echo "== Compilation (gpuemu-cc)"
for f in device_query vecadd reduce matmul features errors driver_api multi_gpu memcheck racecheck graphs; do
  extra=""
  [[ $f == driver_api ]] && extra="-lcuda"
  if "$cc" -O2 -arch=sm_89 "$here/$f.cu" -o "$out/$f" $extra >"$out/$f.build.log" 2>&1; then
    printf '  [ OK ] %s\n' "$f.cu"
  else
    fail=$((fail+1)); printf '  [ÉCHEC] %s\n' "$f.cu"; tail -20 "$out/$f.build.log" | sed 's/^/        /'
  fi
done
echo "== Exécution"
ENVV=(EXPECT_NAME="NVIDIA GeForce RTX 4090" EXPECT_COUNT=1)
t device_query_rtx4090 rtx4090 "$out/device_query"
ENVV=(EXPECT_NAME="NVIDIA H100 80GB HBM3" EXPECT_COUNT=4)
t device_query_h100x4 h100-sxm:4 "$out/device_query"
ENVV=(EXPECT_NAME="Tesla T4" EXPECT_COUNT=1)
t device_query_t4_mixte "t4,mi300x" "$out/device_query"
ENVV=(X=1)
t vecadd rtx4090 "$out/vecadd"
t reduce a100-80gb "$out/reduce"
t matmul l4 "$out/matmul" 256
t features rtx4090 "$out/features"
t features_h100 h100-sxm "$out/features"
t errors rtx3060 "$out/errors"
t driver_api rtx5090 "$out/driver_api"
t multi_gpu "a100-80gb:2,rtx4090" "$out/multi_gpu"
t graphs rtx4090 "$out/graphs"
ENVV=(CUDA_VISIBLE_DEVICES=1 EXPECT_COUNT=1 EXPECT_NAME="NVIDIA GeForce RTX 4090")
t cuda_visible_devices "a100-80gb,rtx4090" "$out/device_query"
ENVV=(X=1)
# nvidia-smi doit voir les GPU émulés
if $run --gpu rtx4090:2 -- nvidia-smi -L 2>&1 | grep -q "GPU 1: NVIDIA GeForce RTX 4090"; then
  pass=$((pass+1)); echo "  [ OK ] nvidia-smi -L"
else fail=$((fail+1)); echo "  [ÉCHEC] nvidia-smi -L"; fi
# lspci doit voir les GPU émulés
if command -v lspci >/dev/null && $run --gpu rtx4090 -- lspci -nn 2>&1 | grep -q "10de:2684"; then
  pass=$((pass+1)); echo "  [ OK ] lspci (10de:2684)"
else fail=$((fail+1)); echo "  [ÉCHEC] lspci"; fi
# Diagnostics : GPUEMU_MEMCHECK et lignes source dans les erreurs
echo "== Diagnostics (GPUEMU_MEMCHECK)"
d() {  # d <cas> <memcheck 0|1> <motif attendu...> : le cas doit échouer (sauf « ok ») et afficher les motifs
  local cas="$1" mc="$2"; shift 2
  local log="$out/memcheck_${cas}_$mc.log" okrc=1
  GPUEMU_MEMCHECK=$mc $run --gpu rtx4090 -- "$out/memcheck" "$cas" >"$log" 2>&1
  local rc=$?
  if [[ $cas == ok ]]; then [[ $rc -eq 0 ]] && ! grep -q "memcheck :" "$log" || okrc=0; else [[ $rc -ne 0 ]] || okrc=0; fi
  local m
  for m in "$@"; do grep -qF -- "$m" "$log" || { okrc=0; echo "        motif absent : $m"; }; done
  if [[ $okrc -eq 1 ]]; then pass=$((pass+1)); printf '  [ OK ] memcheck %-10s (GPUEMU_MEMCHECK=%s)\n' "$cas" "$mc"
  else fail=$((fail+1)); printf '  [ÉCHEC] memcheck %-9s (voir %s)\n' "$cas" "$log"; fi
}
d ok 1 "compteur = 128"
d oob 1 "écriture globale invalide de 4 octet(s)" "memcheck.cu:37" "thread [100,0,0]" "immédiatement après la fin" "400 octets"
d uaf 1 "utilisation après libération" "memcheck.cu:40"
d misaligned 1 "mal aligné" "misaligned address"
d shared 1 "hors de la mémoire partagée" "memcheck.cu:51"
d hostptr 1 "aucune allocation device connue"
d null 1 "pointeur nul"
d null 0 "accès mémoire illégal à l'adresse 0x0" "memcheck.cu:40" "GPUEMU_MEMCHECK=1"
d trap 0 "trap exécutée par le thread [5,0,0]" "memcheck.cu:57"
echo "== Diagnostics (GPUEMU_RACECHECK)"
r() {  # r <cas> <motif attendu...> : « ok » ne doit produire aucun rapport, les autres au moins un
  local cas="$1"; shift
  local log="$out/racecheck_$cas.log" okrc=1
  GPUEMU_RACECHECK=1 $run --gpu rtx4090 -- "$out/racecheck" "$cas" >"$log" 2>&1 || okrc=0
  if [[ $cas == ok ]]; then grep -q "racecheck :" "$log" && okrc=0; else grep -q "racecheck :" "$log" || okrc=0; fi
  local m
  for m in "$@"; do grep -qF -- "$m" "$log" || { okrc=0; echo "        motif absent : $m"; }; done
  if [[ $okrc -eq 1 ]]; then pass=$((pass+1)); printf '  [ OK ] racecheck %s\n' "$cas"
  else fail=$((fail+1)); printf '  [ÉCHEC] racecheck %s (voir %s)\n' "$cas" "$log"; fi
}
r ok "somme bloc 0 = 256"
r raw "racecheck.cu:29" "racecheck.cu:31" "sans barrière"
r war "écriture après lecture (WAR)" "racecheck.cu:39" "racecheck.cu:41"
echo "== Résultat : $pass réussis, $fail échecs"
[[ $fail -eq 0 ]]
