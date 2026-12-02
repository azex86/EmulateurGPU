#!/usr/bin/env bash
# gpuemu — tests de la bibliothèque LD_PRELOAD (faux sysfs / procfs / dev)
#
# Usage : tests/preload/run_tests.sh [chemin/vers/libgpuemu_preload.so] [dossier_build]
#   par défaut : build-preload/stage/lib/gpuemu/libgpuemu_preload.so
#
# Aucun droit root requis ; l'arbre émulé est généré dans un dossier temporaire
# (GPUEMU_FAKEFS_DIR) supprimé à la fin.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="${2:-$ROOT/build-preload}"
LIB="${1:-$BUILD/stage/lib/gpuemu/libgpuemu_preload.so}"
[[ -f "$LIB" ]] || { echo "bibliothèque introuvable : $LIB" >&2; exit 2; }
LIB="$(readlink -f "$LIB")"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/gpuemu-preload-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
export GPUEMU_FAKEFS_DIR="$TMP/fakefs"
export GPUEMU_IGNORE_CONFIG=1
export GPUEMU_GPUS="rtx4090:2,mi300x,arc-a770"
unset GPUEMU_GPU GPUEMU_COUNT GPUEMU_DISABLE

PASS=0
FAIL=0
ok() { PASS=$((PASS + 1)); printf '  \e[32mOK\e[0m   %s\n' "$1"; }
ko() { FAIL=$((FAIL + 1)); printf '  \e[31mÉCHEC\e[0m %s\n' "$1"; [[ -n "${2:-}" ]] && printf '        %s\n' "${2:0:400}"; }
# run <cmd...> : exécute sous LD_PRELOAD
run() { LD_PRELOAD="$LIB" "$@" 2>&1; }
# expect <description> <motif egrep> <cmd...>
expect() {
  local d="$1" pat="$2"; shift 2
  local out; out="$(run "$@")"
  if grep -qE -- "$pat" <<<"$out"; then ok "$d"; else ko "$d" "$out"; fi
}
# expect_not <description> <motif egrep> <cmd...>
expect_not() {
  local d="$1" pat="$2"; shift 2
  local out; out="$(run "$@")"
  if grep -qE -- "$pat" <<<"$out"; then ko "$d" "$out"; else ok "$d"; fi
}
# expect_eq <description> <valeur attendue> <cmd...>
expect_eq() {
  local d="$1" want="$2"; shift 2
  local out; out="$(run "$@")"
  if [[ "$out" == "$want" ]]; then ok "$d"; else ko "$d" "attendu « $want », obtenu « $out »"; fi
}

echo "== PCI (lspci / libpci)"
NV=$(run lspci -D -d 10de: | awk '{print $1}')
NV0=$(head -1 <<<"$NV"); NV1=$(sed -n 2p <<<"$NV")
AMD=$(run lspci -D -d 1002:74a1 | awk '{print $1}')
INTEL=$(run lspci -D -d 8086:56a0 | awk '{print $1}')
[[ $(wc -l <<<"$NV") -eq 2 && -n "$AMD" && -n "$INTEL" ]] && ok "lspci voit 2 NVIDIA, 1 MI300X, 1 Arc A770 ($NV0 $NV1 $AMD $INTEL)" \
  || ko "lspci ne voit pas les GPU émulés" "$(run lspci -nn | grep -iE 'vga|display|3d')"
expect "lspci -nn : identifiants [10de:2684]" '\[10de:2684\]' lspci -nn -s "$NV0"
expect "lspci -k : pilote nvidia" 'Kernel driver in use: nvidia' lspci -k -s "$NV0"
expect "lspci -k : pilote amdgpu" 'Kernel driver in use: amdgpu' lspci -k -s "$AMD"
expect "lspci -k : pilote i915 (Xe-HPG)" 'Kernel driver in use: i915' lspci -k -s "$INTEL"
expect "lspci -v : BAR 64 bits préchargeable" 'Memory at [0-9a-f]+ \(64-bit, prefetchable\)' lspci -v -s "$NV0"
expect "lspci -v : groupe IOMMU ou IRQ" '(IOMMU group [0-9]+|IRQ [0-9]+)' lspci -v -s "$NV0"
expect "lspci -vv : capability PCI Express" 'Express \(v2\)' lspci -vv -s "$NV0"
expect "lspci -vv : vitesse de lien" 'LnkSta:.*Speed 16GT/s, Width x16' lspci -vv -s "$NV0"
expect "lspci -vv : Resizable BAR" 'Resizable BAR' lspci -vv -s "$NV0"
expect "lspci -vv : AtomicOps (AMD/ROCm)" 'AtomicOpsCap: 32bit\+ 64bit\+' lspci -vv -s "$AMD"
expect "lspci -t : arbre" '[0-9a-f]{2}\.[0-9]' lspci -t
expect "le vrai matériel reste visible" 'Host bridge' lspci

echo "== sysfs PCI"
expect_eq "vendor" "0x10de" cat "/sys/bus/pci/devices/$NV0/vendor"
expect_eq "class" "0x038000" cat "/sys/bus/pci/devices/$AMD/class"
expect "uevent PCI_SLOT_NAME" "PCI_SLOT_NAME=$NV0" cat "/sys/bus/pci/devices/$NV0/uevent"
expect "modalias" '^pci:v000010DEd00002684sv000010DEsd0000167Cbc03sc00i00$' cat "/sys/bus/pci/devices/$NV0/modalias"
expect_eq "readlink driver" "../../../bus/pci/drivers/nvidia" readlink "/sys/bus/pci/devices/$NV0/driver"
expect_eq "realpath (lien relatif)" "/sys/devices/pci0000:00/$NV0" realpath "/sys/bus/pci/devices/$NV0"
expect_eq "config : 4096 octets" "4096" sh -c "cat /sys/bus/pci/devices/$NV0/config | wc -c"
expect "python os.listdir fusionne réel + émulé" "'$NV0'.*|.*'$NV0'" python3 -c "import os; print(sorted(os.listdir('/sys/bus/pci/devices')))"
expect "python : vrai périphérique toujours listé" "'0000:00:00.0'" python3 -c "import os; print(sorted(os.listdir('/sys/bus/pci/devices')))"
expect "find (fts/openat/fdopendir)" "$AMD" find /sys/bus/pci/devices/ -maxdepth 1 -name "$AMD"
expect "glob glibc (python glob)" "$NV1" python3 -c "import glob; print(glob.glob('/sys/bus/pci/devices/*/vendor'))"

echo "== NVIDIA (/proc, /dev)"
expect "/proc/driver/nvidia/version" 'NVRM version: NVIDIA UNIX x86_64 Kernel Module  [0-9.]+' cat /proc/driver/nvidia/version
expect "information : Bus Location" "Bus Location: 	 $NV1" cat "/proc/driver/nvidia/gpus/$NV1/information"
expect "information : Device Minor 1" 'Device Minor: 	 1' cat "/proc/driver/nvidia/gpus/$NV1/information"
expect "ls -l /dev/nvidia* (glob bash + statx)" 'crw-rw-rw-.* 195, +0 .*/dev/nvidia0' bash -c 'ls -l /dev/nvidia*'
expect "/dev/nvidia-uvm" '/dev/nvidia-uvm' bash -c 'ls /dev/nvidia*'
expect "test -c /dev/nvidiactl" '^yes$' bash -c 'test -c /dev/nvidiactl && echo yes'
expect "python stat : S_ISCHR + rdev" 'True 195 1' python3 -c "import os,stat; s=os.stat('/dev/nvidia1'); print(stat.S_ISCHR(s.st_mode), os.major(s.st_rdev), os.minor(s.st_rdev))"
expect "fstat sur un fd ouvert" 'True 195 0' python3 -c "import os,stat; fd=os.open('/dev/nvidia0', os.O_RDWR); s=os.fstat(fd); print(stat.S_ISCHR(s.st_mode), os.major(s.st_rdev), os.minor(s.st_rdev))"
expect "lsmod : nvidia" '^nvidia ' lsmod
expect "/sys/module/nvidia/version" '^[0-9]+\.[0-9]+' cat /sys/module/nvidia/version

echo "== DRM"
expect "ls /dev/dri fusionné" 'renderD128' ls /dev/dri
expect "/dev/dri/by-path" "pci-$AMD-render" ls /dev/dri/by-path
expect "/sys/class/drm fusionné" 'card[0-9]+' ls /sys/class/drm
CARD_AMD=$(run bash -c "for c in /sys/class/drm/card*; do [[ \$(readlink -f \$c/device) == */$AMD ]] && basename \$c; done" | head -1)
[[ -n "$CARD_AMD" ]] && ok "carte DRM du MI300X : $CARD_AMD" || ko "carte DRM du MI300X introuvable"
expect_eq "mem_info_vram_total (MI300X)" "206141652992" cat "/sys/class/drm/$CARD_AMD/device/mem_info_vram_total"
expect "pp_dpm_sclk" '^0: [0-9]+Mhz' cat "/sys/class/drm/$CARD_AMD/device/pp_dpm_sclk"
expect_eq "hwmon name" "amdgpu" bash -c "cat /sys/class/drm/$CARD_AMD/device/hwmon/hwmon*/name"
expect "/sys/class/hwmon fusionné" 'hwmon' ls /sys/class/hwmon
expect "/sys/dev/char/226:N -> device" "$AMD" bash -c "realpath /sys/dev/char/\$(cat /sys/class/drm/$CARD_AMD/dev)/device"
expect "écriture sysfs refusée (comme un vrai sysfs)" 'Permission denied|Permission non accordée' bash -c "echo manual > /sys/class/drm/$CARD_AMD/device/power_dpm_force_performance_level"
expect "statfs -> sysfs" '^sysfs$' stat -f -c %T "/sys/class/drm/$CARD_AMD/device/vendor"
expect "chemins relatifs après cd" '^0x1002$' bash -c "cd /sys/class/drm && cat $CARD_AMD/device/vendor"
expect "getcwd dans l'arbre émulé" "^/sys/devices/pci0000:00/$AMD/drm/$CARD_AMD\$" bash -c "cd /sys/class/drm/$CARD_AMD && python3 -c 'import os; print(os.getcwd())'"
if [[ -f /usr/include/xf86drm.h ]] && command -v cc >/dev/null && pkg-config --exists libdrm 2>/dev/null; then
  cc -O2 -o "$TMP/drm_list" "$ROOT/tests/preload/drm_list.c" $(pkg-config --cflags --libs libdrm) 2>/dev/null \
    && expect "libdrm drmGetDevices2 voit le MI300X" "$AMD 1002:74a1" "$TMP/drm_list" \
    || ko "compilation de drm_list.c"
fi

echo "== vrais GPU masqués (GPUEMU_HOST_GPUS)"
# Vue réelle (sans preload) : contrôleurs d'affichage PCI et nœuds de rendu de la machine
REAL_VGA=$(for d in /sys/bus/pci/devices/*; do [[ $(cat "$d/class" 2>/dev/null) == 0x03* ]] && basename "$d"; done)
REAL_RENDER=$(ls /dev/dri 2>/dev/null | grep -c '^renderD')
expect_eq "nœuds de rendu : GPU émulés seuls, à partir de renderD128" "renderD128 renderD129 renderD130 renderD131" \
  bash -c 'echo $(ls /dev/dri | grep ^renderD)'
expect_eq "renderD128 = premier GPU émulé (NVIDIA)" "0x10de" cat /sys/class/drm/renderD128/device/vendor
expect_eq "lspci : seulement les 4 GPU émulés" "4" bash -c "lspci -n | grep -cE ' 03[0-9a-f]{2}: '"
expect_not "by-path : aucun nœud de rendu réel" "$(echo $REAL_VGA | sed 's/ /|/g;s/^$/^$/')-render" ls /dev/dri/by-path
if [[ -n "$REAL_VGA" ]]; then
  first=$(head -1 <<<"$REAL_VGA")
  expect "fiche PCI du vrai GPU masquée ($first)" 'No such file|Aucun fichier' ls "/sys/bus/pci/devices/$first"
  expect "création impossible sous une entrée masquée" 'No such file|Aucun fichier' touch "/sys/bus/pci/devices/$first/x"
  expect "GPUEMU_HOST_GPUS=show : vrai GPU visible" "$first" env GPUEMU_HOST_GPUS=show ls /sys/bus/pci/devices
  expect_eq "GPUEMU_HOST_GPUS=show : vrais nœuds de rendu en plus" "$((4 + REAL_RENDER))" \
    env GPUEMU_HOST_GPUS=show bash -c 'ls /dev/dri | grep -c ^renderD'
else
  echo "  (aucun vrai GPU sur cette machine : vérifications du masquage réel ignorées)"
fi

echo "== AMD KFD"
expect_eq "nœuds KFD (0 = CPU, 1 = MI300X)" "0 1" bash -c 'echo $(ls /sys/class/kfd/kfd/topology/nodes)'
expect "gfx_target_version 90402" '^gfx_target_version 90402$' cat /sys/class/kfd/kfd/topology/nodes/1/properties
RENDER_AMD=$(run bash -c "ls /sys/bus/pci/devices/$AMD/drm" | sed -n 's/^renderD//p')
expect "drm_render_minor = renderD$RENDER_AMD" "^drm_render_minor $RENDER_AMD\$" cat /sys/class/kfd/kfd/topology/nodes/1/properties
expect "location_id = bus<<8" "^location_id $(( 16#$(cut -d: -f2 <<<"$AMD") << 8 ))\$" cat /sys/class/kfd/kfd/topology/nodes/1/properties
expect "mem_banks/0 : taille VRAM" '^size_in_bytes 206141652992$' cat /sys/class/kfd/kfd/topology/nodes/1/mem_banks/0/properties
expect "nœud CPU : io_links_count 1" '^io_links_count 1$' cat /sys/class/kfd/kfd/topology/nodes/0/properties
expect "/dev/kfd" 'kfd' ls -l /dev/kfd

echo "== Intel xe (Xe2)"
expect "Arc B580 -> pilote xe" 'Kernel driver in use: xe' env GPUEMU_GPUS=arc-b580 lspci -k -d 8086:e20b

echo "== contenu dynamique (état partagé)"
if command -v g++ >/dev/null && [[ -f "$BUILD/src/core/libgpuemu_core.a" ]]; then
  if g++ -std=c++20 -O2 -I"$ROOT/include" "$ROOT/tests/preload/shm_activity.cpp" "$BUILD/src/core/libgpuemu_core.a" \
       -o "$TMP/shm_activity" -lpthread 2>/dev/null; then
    IDX=2  # index global du MI300X dans GPUEMU_GPUS
    "$TMP/shm_activity" $IDX 1073741824 4 &
    sleep 2.3  # l'activité est calculée par fenêtres d'environ 1 s
    expect_eq "mem_info_vram_used suit les allocations" "1073741824" cat "/sys/class/drm/$CARD_AMD/device/mem_info_vram_used"
    expect "gpu_busy_percent suit l'activité" '^([2-9][0-9]|100)$' cat "/sys/class/drm/$CARD_AMD/device/gpu_busy_percent"
    wait
  else
    ko "compilation de shm_activity.cpp"
  fi
fi

echo "== robustesse"
expect "programmes ordinaires : python" '^42$' python3 -c "print(6*7)"
expect "programmes ordinaires : gcc" '^ok$' bash -c "printf 'int main(){return 0;}' > '$TMP/a.c' && gcc -o '$TMP/a' '$TMP/a.c' && '$TMP/a' && echo ok"
expect "/dev/null, /dev/urandom intacts" '^4$' bash -c 'echo x >/dev/null; head -c4 /dev/urandom | wc -c'
expect "/dev/shm non redirigé" '^shm-ok$' bash -c "echo shm-ok > /dev/shm/gpuemu-preload-test.$$ && cat /dev/shm/gpuemu-preload-test.$$ && rm -f /dev/shm/gpuemu-preload-test.$$"
expect_not "GPUEMU_GPUS vide : rien d'émulé" '10de:2684' env GPUEMU_GPUS= lspci -nn
expect_not "GPUEMU_DISABLE=1 : rien d'émulé" '10de:2684' env GPUEMU_DISABLE=1 lspci -nn
rm -rf "$TMP/par"
out=$(for i in $(seq 24); do LD_PRELOAD="$LIB" GPUEMU_FAKEFS_DIR="$TMP/par" GPUEMU_GPUS=h100-sxm:4 sh -c 'ls /sys/bus/pci/devices | wc -l' & done; wait)
[[ $(sort -u <<<"$out" | wc -l) -eq 1 && $(ls "$TMP/par" | grep -c '^fakefs-') -eq 1 && -z "$(ls -A "$TMP/par" | grep '^\.tmp')" ]] \
  && ok "24 processus concurrents : un seul arbre, résultats identiques" || ko "génération concurrente" "$out $(ls -A "$TMP/par")"
expect "64 threads à froid" '^\[[0-9]+\] 64$' env GPUEMU_FAKEFS_DIR="$TMP/mt" python3 -c "
import os, threading
res = []
def f(): res.append(len(os.listdir('/sys/bus/pci/devices')))
ts = [threading.Thread(target=f) for _ in range(64)]
[t.start() for t in ts]; [t.join() for t in ts]
print(sorted(set(res)), len(res))"
SYMS=$(nm -D --defined-only "$LIB" | awk '{print $3}' | grep -vcE '^(open|open64|openat|openat64|__open_2|__open64_2|__openat_2|__openat64_2|fopen|fopen64|freopen|freopen64|stat|stat64|lstat|lstat64|fstat|fstat64|fstatat|fstatat64|statx|__xstat|__xstat64|__lxstat|__lxstat64|__fxstat|__fxstat64|__fxstatat|__fxstatat64|access|faccessat|eaccess|euidaccess|readlink|readlinkat|__readlink_chk|__readlinkat_chk|realpath|__realpath_chk|canonicalize_file_name|opendir|fdopendir|readdir|readdir64|readdir_r|readdir64_r|closedir|rewinddir|scandir|scandir64|glob|glob64|chdir|fchdir|getcwd|__getcwd_chk|statfs|statfs64|statvfs|statvfs64)$')
[[ "$SYMS" -eq 0 ]] && ok "seuls les symboles interceptés sont exportés" || ko "symboles exportés inattendus : $SYMS"

echo
echo "Résultat : $PASS réussis, $FAIL échecs"
[[ $FAIL -eq 0 ]]
