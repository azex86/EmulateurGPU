#!/usr/bin/env bash
# Tests PyTorch sur GPU émulé (« gpuemu run ») : entraînement, Triton/torch.compile,
# extensions C++/CUDA, couverture des opérateurs.
# Usage : tests/torch/run_tests.sh [dossier_de_build] [test ...]   (défaut : build, tous les tests)
# Python : variable PYTHON, sinon .venv/bin/python du projet, sinon python3 (doit fournir torch).
set -u
here="$(cd "$(dirname "$0")" && pwd)"
proj="$(cd "$here/../.." && pwd)"
build="${1:-$proj/build}"
shift || true
stage="$(cd "$build/stage" && pwd)"
out="$build/tests/torch"
mkdir -p "$out"
py="${PYTHON:-}"
[[ -z "$py" && -x "$proj/.venv/bin/python" ]] && py="$proj/.venv/bin/python"
[[ -z "$py" ]] && py="$(command -v python3 || true)"
if [[ -z "$py" ]] || ! "$py" -c "import torch" >/dev/null 2>&1; then
  echo "== PyTorch introuvable (PYTHON=${py:-aucun}) : tests ignorés"
  exit 0
fi
export GPUEMU_QUIET=1
tests=("$@")
[[ ${#tests[@]} -eq 0 ]] && tests=(train_cnn op_coverage triton_kernels cpp_extension_test cuda_graphs distributed_nccl)
pass=0; fail=0; skip=0
echo "== PyTorch $("$py" -c 'import torch; print(torch.__version__)') ($py)"
for t in "${tests[@]}"; do
  log="$out/$t.log"
  if [[ $t == triton_kernels || $t == cuda_graphs ]] && ! "$py" -c "import triton" >/dev/null 2>&1; then
    skip=$((skip+1)); printf '  [IGNORÉ] %-22s triton absent\n' "$t"; continue
  fi
  start=$(date +%s.%N)
  spec="${GPUEMU_TEST_GPU:-rtx4090}"
  cmd=("$py" "$here/$t.py")
  # Entraînement distribué : 2 processus (torchrun), un GPU émulé chacun, backend NCCL de gpuemu
  if [[ $t == distributed_nccl ]]; then spec="rtx4090:2"; cmd=("$py" -m torch.distributed.run --nproc_per_node=2 "$here/$t.py"); fi
  if timeout 900 "$stage/bin/gpuemu" run --gpu "$spec" -- "${cmd[@]}" >"$log" 2>&1; then
    pass=$((pass+1))
    printf '  [ OK ] %-24s %5.1f s  %s\n' "$t" "$(echo "$(date +%s.%N) - $start" | bc)" "$(grep -vE '^\s*$|^PASS$' "$log" | tail -1 | cut -c1-70)"
  else
    fail=$((fail+1)); printf '  [ÉCHEC] %-23s (voir %s)\n' "$t" "$log"; tail -8 "$log" | sed 's/^/        /'
  fi
done
echo "== Résultat : $pass réussis, $fail échecs, $skip ignorés"
[[ $fail -eq 0 ]]
