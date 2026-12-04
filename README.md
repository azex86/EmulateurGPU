# gpuemu — émulateur de GPU NVIDIA / AMD / Intel pour Linux

`gpuemu` fait croire aux programmes qu'ils tournent sur une machine équipée d'un ou
plusieurs GPU (RTX 4090, H100, A100, MI300X, Radeon RX 7900 XTX, Arc A770… 41 modèles
fournis). Les calculs GPU sont réellement exécutés, **sur le CPU** : c'est lent, mais exact.
Le but principal est de **développer et déboguer la partie GPU d'un programme sans GPU**,
y compris avec **PyTorch** (CUDA) et **ncnn** (Vulkan).

```bash
gpuemu list                                    # modèles disponibles
gpuemu run --gpu rtx4090 -- nvidia-smi         # une commande avec une RTX 4090 émulée
gpuemu run --gpu rtx4090 -- python train.py    # PyTorch : torch.cuda.is_available() == True
gpuemu run --gpu "h100-sxm:8" -- ./mon_prog    # 8 × H100
gpuemu shell --gpu mi300x                      # shell complet en mode émulé
gpuemu enable rtx4090 --bashrc                 # activation persistante (tous les nouveaux shells)
```

## Ce que voit le système en mode émulé

| Couche | Composant gpuemu | Ce qui fonctionne |
|---|---|---|
| Matériel | `libgpuemu_preload.so` (LD_PRELOAD) | `lspci -vv -k`, `/sys/bus/pci`, `/sys/class/drm` (+ hwmon), topologie KFD, `/dev/nvidia*`, `/dev/dri/*`, `/dev/kfd`, `/proc/driver/nvidia/*`, libdrm. Les vrais GPU sont masqués (voir ci-dessous). |
| NVIDIA | `libcuda.so.1`, `libcudart.so.12` et `.13`, `libnvidia-ml.so.1`, `nvidia-smi` | API driver et runtime CUDA 12 et 13 (ABI CUDA 13 : `cudaDeviceProp` 13, `__cudaGetKernel`, bibliothèques `cudaLibrary*`), mémoire, modules PTX/fatbin (LZ4, ZSTD), lancements, flux, événements, occupation, mémoire virtuelle, `CUDA_VISIBLE_DEVICES`. NVML complète (413 symboles), `nvidia-smi` (tableau, `-L`, `-q`, `--query-gpu`, `topo`, `dmon`…). |
| PyTorch | crochet Python (`sitecustomize`) + extension ATen | `torch.cuda.*` (propriétés exactes du modèle, mémoire, flux, événements, générateurs), entraînement, AMP, `torch.compile` (Inductor → Triton, y compris `mode="reduce-overhead"`), graphes CUDA (`torch.cuda.graph`), extensions C++/CUDA (`torch.utils.cpp_extension`), entraînement distribué (DDP, FSDP2) avec le backend NCCL. Voir ci-dessous. |
| NCCL | `libnccl.so.2` | Collectives entre processus (un par GPU émulé) via la mémoire partagée : all_reduce, broadcast, reduce, all_gather, reduce_scatter, all_to_all, gather, scatter, send/recv, groupes, `ncclCommSplit`. |
| Vulkan | couche implicite `VK_LAYER_GPUEMU_emulation` + lavapipe | Les GPU émulés apparaissent comme des GPU Vulkan discrets (nom, IDs PCI, UUID, VRAM, pilote NVIDIA/RADV/ANV) ; calcul par lavapipe (Mesa). `vulkaninfo`, ncnn. |
| AMD | `libamdhip64.so.7/.6`, `rocm-smi`, `amd-smi` | Runtime HIP compatible ABI ROCm 6/7 (520 symboles), `gcnArchName`, `HIP_VISIBLE_DEVICES`. |
| Intel (et tous) | `libOpenCL.so.1` | OpenCL 3.0 : une plateforme par fabricant avec les chaînes des vrais pilotes, compilation d'OpenCL C. |
| Supervision | état partagé `/dev/shm` | Mémoire utilisée, processus et taux d'activité (CUDA, HIP, OpenCL, Vulkan) visibles dans `nvidia-smi` / `rocm-smi`, températures/puissance/horloges qui suivent la charge. |

Chaque GPU émulé a une identité stable partagée par toutes les couches (UUID, numéro de
série, adresse PCI choisie pour ne pas entrer en conflit avec le vrai matériel) : le
même UUID est vu par `nvidia-smi -L`, `torch.cuda.get_device_properties()` et Vulkan.

**Vrais GPU de la machine.** Par défaut, seuls les GPU émulés sont visibles : CUDA,
NVML, OpenCL et Vulkan n'exposent qu'eux, et le faux sysfs masque les nœuds de rendu
DRM (`/dev/dri/renderD*`), leurs liens `by-path` et les fiches PCI des vrais GPU. Les
GPU émulés prennent leur place à partir de `renderD128`, comme sur une machine qui ne
posséderait qu'eux : une application qui cherche VA-API, EGL ou un nœud de rendu ne
tombe donc pas sur le vrai GPU. Les nœuds d'affichage réels (`/dev/dri/cardN`) restent
visibles, car le compositeur et les outils KMS (capture d'écran…) en ont besoin.
`gpuemu run --show-host-gpus` (ou `GPUEMU_HOST_GPUS=show`) garde les vrais GPU
visibles à côté des GPU émulés. Limite : une application X11/Wayland qui reçoit du
serveur graphique un descripteur déjà ouvert (DRI3) atteint toujours le vrai GPU.

## PyTorch

Rien à modifier dans le programme ni dans l'installation de PyTorch (wheels officielles
`cu12x`/`cu13x`) : il suffit de le lancer avec `gpuemu run`.

```bash
gpuemu run --gpu rtx4090 -- python train.py
gpuemu run --gpu "a100-80gb:2" -- python -m pdb train.py     # débogueur Python habituel
```

```python
import torch
torch.cuda.is_available(), torch.cuda.get_device_name(0)   # (True, 'NVIDIA GeForce RTX 4090')
model = Net().cuda()                                       # tout le code .cuda() / device="cuda" fonctionne
```

**Fonctionnement.** Les wheels PyTorch ne contiennent que du code machine NVIDIA (SASS),
pas de PTX : leurs noyaux ne peuvent pas être interprétés. gpuemu enregistre donc, pour
chaque opérateur ATen ayant un noyau CUDA, un noyau de remplacement qui exécute
l'implémentation **CPU** d'ATen directement sur la mémoire du tenseur CUDA (la mémoire
« GPU » émulée est de la mémoire hôte). Les tenseurs restent des tenseurs CUDA
(`x.device == cuda:0`), avec allocateur caching, `memory_allocated()`, limites de VRAM
du modèle, `OutOfMemoryError`, flux, événements et générateurs CUDA.
Le code GPU écrit par l'utilisateur est, lui, réellement exécuté par le moteur PTX :

- **Triton / `torch.compile`** : Inductor génère des noyaux Triton, compilés en PTX
  (le `ptxas` de substitution renvoie le PTX) puis exécutés, y compris `tl.dot` en fp16/bf16
  (instructions tensor core `mma.sync`/`ldmatrix`).
- **Extensions C++/CUDA** (`torch.utils.cpp_extension.load` / `CUDAExtension`) :
  `CUDA_HOME` pointe vers la boîte à outils de gpuemu (`nvcc` = `gpuemu-cc`, basé sur clang),
  Thrust/CUB/libcu++ sont pris dans la wheel `nvidia-cuda-cccl` fournie avec PyTorch.

**Graphes CUDA** (`torch.cuda.graph`, `torch.compile(mode="reduce-overhead")`) : comme
sur un vrai GPU, la capture n'exécute rien (la forme des résultats est obtenue par la clé
Meta d'ATen) ; chaque opérateur est enregistré dans le graphe comme un nœud hôte qui
exécute son noyau CPU à chaque rejeu, aux côtés des noyaux Triton et des copies. Un pas
d'entraînement complet capturé (avant, arrière, optimiseur) donne exactement les mêmes
résultats que l'exécution directe.

**Entraînement distribué** : `torchrun --nproc_per_node=N` avec le backend `nccl`
fonctionne sur N GPU émulés (`gpuemu run --gpu rtx4090:N`). Le `libnccl.so.2` de gpuemu
réalise les collectives par le CPU entre les processus (mémoire partagée POSIX) ; l'ordre
de réduction est fixe, donc tous les rangs obtiennent des résultats identiques au bit
près. DDP et FSDP2 donnent les mêmes paramètres qu'un entraînement non distribué sur le
lot complet. Pour le débogage, un rang qui se termine ou plante provoque une erreur
immédiate chez les autres (au lieu d'une attente jusqu'au délai de NCCL) ;
`NCCL_DEBUG=INFO|WARN` affiche les communicateurs créés et les erreurs détaillées,
`GPUEMU_NCCL_TIMEOUT=secondes` borne l'attente d'un rang.

```bash
gpuemu run --gpu rtx4090:2 -- torchrun --nproc_per_node=2 train_ddp.py
```

La première utilisation compile l'extension d'émulation (quelques secondes, mise en cache
dans `~/.cache/gpuemu/torch`). Pour le débogage, les résultats CUDA sont identiques au
calcul CPU (même code ATen) ; les tirages aléatoires utilisent les générateurs CUDA
(`torch.cuda.manual_seed` rend dropout & co. reproductibles, mais différents du CPU,
comme sur un vrai GPU). cuDNN, FlashAttention et l'attention « mem-efficient » sont
désactivés (l'attention passe par le chemin mathématique).

Variables : `GPUEMU_TORCH_DISABLE=1` (aucun crochet), `GPUEMU_TORCH_NATIVE=1` (pas de
redirection : seuls des noyaux PTX peuvent alors calculer), `GPUEMU_TORCH_STATS=1` puis
`torch.ops.gpuemu.stats()` (opérateurs redirigés et nombre d'appels), `GPUEMU_TORCH_CACHE`.

## Vulkan et ncnn

En mode émulé, le chargeur Vulkan charge lavapipe (le pilote Vulkan logiciel de Mesa)
une fois par GPU émulé, et la couche implicite gpuemu remplace l'identité de chaque
instance : `vulkaninfo`, ncnn, etc. voient « NVIDIA GeForce RTX 4090 » (vendor 0x10de,
discret, 24 Gio de VRAM, `VK_EXT_pci_bus_info` cohérent avec `nvidia-smi`). Les vrais
GPU et le llvmpipe brut sont masqués (`GPUEMU_VULKAN_SHOW_REAL=1` pour les garder).
Les capacités (limites, extensions, formats, sous-groupes) sont celles de lavapipe,
réellement disponibles. Prérequis : `mesa-vulkan-drivers` (lavapipe) et le chargeur Vulkan.

```bash
gpuemu run --gpu rtx4090,mi300x -- vulkaninfo --summary
gpuemu run --gpu rtx4090 -- python mon_inference_ncnn.py     # net.opt.use_vulkan_compute = True
```

## Déboguer la partie GPU

Les lancements sont synchrones : une erreur de noyau est signalée par l'appel fautif
lui-même (comme avec `CUDA_LAUNCH_BLOCKING=1`), et le moteur indique **le noyau, le bloc,
le thread et la ligne source** (directives `.loc` du PTX ; `gpuemu-cc` les produit par
défaut, Triton aussi, qui pointe sur la ligne Python du noyau) :

```
[gpuemu:cuda] attention: échec d'exécution du noyau : accès mémoire illégal à l'adresse 0x0
  (noyau read_kernel(float const*, float*), bloc [0,0,0], thread [0,0,0], à kernels.cu:40 (ligne PTX 283))
```

**Vérification des accès mémoire** (`GPUEMU_MEMCHECK=1`, équivalent de
`compute-sanitizer --tool memcheck`) : chaque accès global/générique des noyaux (CUDA,
HIP, OpenCL, Triton, extensions PyTorch) est comparé aux allocations vivantes. Débordements,
utilisations après `cudaFree`, pointeurs hôte ou nuls passés à un noyau, accès mal
alignés et débordements de mémoire partagée sont signalés, avec l'allocation la plus proche :

```bash
GPUEMU_MEMCHECK=1 gpuemu run --gpu rtx4090 -- python train.py
```
```
========= gpuemu memcheck : lecture globale invalide de 8 octet(s)
=========     noyau scale_kernel, à model/kernels.py:6 (ligne PTX 52)
=========     thread [116,0,0] du bloc [3,0,0]
=========     adresse 0x12095ea0 : immédiatement après la fin de la zone (mémoire device de 4000 octets à 0x12094f00) : débordement d'indice ?
```

Le surcoût est faible (quelques %). Avec PyTorch, le cache de l'allocateur est désactivé
dans ce mode (`PYTORCH_NO_CUDA_MEMORY_CACHING=1`) pour que chaque tenseur soit une
allocation distincte. Le calcul des opérateurs ATen eux-mêmes (exécutés sur CPU) n'est pas
vérifié : la vérification porte sur le code GPU écrit par l'utilisateur. `GPUEMU_MEMCHECK_MAX`
limite le nombre de rapports détaillés par lancement (10 par défaut).

**Accès concurrents en mémoire partagée** (`GPUEMU_RACECHECK=1`, équivalent de
`compute-sanitizer --tool racecheck`) : signale deux threads de warps différents qui
accèdent au même octet de mémoire partagée sans barrière entre les deux, dont au moins
une écriture (`__syncthreads()` manquant). C'est d'autant plus utile que l'émulateur
exécute les warps dans un ordre déterministe, qui peut masquer ce type de bogue :

```
========= gpuemu racecheck : conflit écriture après lecture (WAR) en mémoire partagée, offset 512
=========     écriture par le thread [128,0,0] (warp 4) à kernels.cu:41 (ligne PTX 232)
=========     accès précédent (lecture) par le thread [127,0,0] (warp 3) à kernels.cu:39 (ligne PTX 228)
=========     sans barrière (__syncthreads) entre les deux ; noyau reuse_war(float const*, float*), bloc [0,0,0]
```

Les accès d'un même warp (code « warp-synchrone ») et les atomiques ne sont pas signalés ;
les barrières nommées partielles sont traitées comme des barrières de bloc. Surcoût : ~40 %.

Autres aides : `printf` et `assert` dans les noyaux, `GPUEMU_PTX_DUMP=dossier` (PTX
chargé, y compris celui généré par Triton), `GPUEMU_LOG=debug`, et le débogueur hôte
habituel (gdb, pdb) puisque tout s'exécute dans le processus.

## Compiler et exécuter du code GPU

Le moteur exécute du **PTX**. Trois chaînes de compilation sont fournies (elles
utilisent clang ≥ 18, aucun SDK NVIDIA/ROCm n'est nécessaire) :

```bash
# CUDA : gpuemu-cc accepte la syntaxe nvcc (-arch, -gencode, -Xcompiler...)
gpuemu-cc -O2 -arch=sm_89 prog.cu -o prog
gpuemu run --gpu rtx4090 -- ./prog

# HIP : compilé vers PTX, exécuté par le runtime HIP émulé
gpuemu-hipcc -O2 prog.hip -o prog
gpuemu run --gpu mi300x -- ./prog

# OpenCL : rien à compiler à l'avance, clBuildProgram compile l'OpenCL C à l'exécution
gpuemu run --gpu arc-a770 -- ./mon_appli_opencl
```

`gpuemu-cc` ajoute par défaut les lignes source au PTX (`GPUEMU_CC_LINEINFO=0` pour
les retirer) ; `-G` produit les informations de débogage complètes.
`gpuemu run --toolkit` expose aussi la boîte à outils CUDA de substitution (`nvcc`,
`ptxas`, `fatbinary`, `CUDA_HOME`, en-têtes `cuda_fp16.h`, `cuda_bf16.h`, `cublas_v2.h`…)
pour les systèmes de build qui la cherchent.

Les binaires produits par le vrai `nvcc` fonctionnent s'ils contiennent du PTX
(c'est le cas par défaut avec `-arch=sm_XX`) **et** s'ils utilisent le runtime partagé :
compilez avec `-cudart shared` (le runtime statique de NVIDIA ne peut pas être intercepté).

## Installation

Dépendances : GCC ≥ 13, CMake ≥ 3.20, Ninja, clang-18 à 22 (pour compiler CUDA/HIP/OpenCL C).
Facultatif : `libzstd` (fatbins compressés en ZSTD, ceux de CUDA ≥ 12.8),
`mesa-vulkan-drivers` + `libvulkan1` (Vulkan), PyTorch.

```bash
cmake -S . -B build -G Ninja
ninja -C build
# utilisation directe depuis le build :
build/stage/bin/gpuemu list
# ou installation :
cmake --install build --prefix ~/.local/opt/gpuemu
export PATH=~/.local/opt/gpuemu/bin:$PATH
```

## Modèles de GPU et profils personnalisés

`gpuemu list` et `gpuemu info <modèle>` détaillent les 41 profils intégrés
(`profiles/gpus.json`) : compute capability / cible gfx / génération Xe, identifiants
PCI, nombre de SM/CU, horloges, mémoire et bande passante, caches, limites matérielles
(threads, registres, mémoire partagée), TDP… Pour créer un modèle, ajoutez un fichier
`~/.config/gpuemu/gpus.json` (ou `gpus.d/*.json`, ou `$GPUEMU_PROFILES`) :

```json
{ "gpus": [ { "id": "rtx4090-48g", "base": "rtx4090", "name": "NVIDIA GeForce RTX 4090 48GB", "vram_mib": 49140 } ] }
```

## Variables d'environnement

| Variable | Rôle |
|---|---|
| `GPUEMU_GPUS` | GPU émulés, ex. `rtx4090`, `a100-80gb:4`, `rtx4090,mi300x,arc-a770` |
| `GPUEMU_THREADS` | threads CPU utilisés pour exécuter les noyaux (défaut : tous les cœurs) |
| `GPUEMU_LOG` | `error`, `warn` (défaut), `info`, `debug`, `trace` |
| `GPUEMU_MEMCHECK` | `1` : vérification des accès mémoire des noyaux (voir « Déboguer ») |
| `GPUEMU_RACECHECK` | `1` : détection des accès concurrents en mémoire partagée |
| `GPUEMU_PTX_DUMP` | dossier où sauvegarder chaque PTX chargé |
| `GPUEMU_STRICT_ARCH` | `1` : refuser un PTX plus récent que l'architecture émulée (comme un vrai GPU) |
| `GPUEMU_NVIDIA_DRIVER`, `GPUEMU_CUDA_DRIVER_VERSION` | versions de pilote annoncées |
| `GPUEMU_TORCH_*` | voir la section PyTorch |
| `GPUEMU_VULKAN_DISABLE`, `GPUEMU_VULKAN_SHOW_REAL` | désactiver la couche Vulkan / garder les vrais GPU visibles |
| `GPUEMU_HOST_GPUS` | `hide` (défaut) : nœuds de rendu et fiches PCI des vrais GPU masqués ; `show` : visibles (`--show-host-gpus`) |
| `GPUEMU_DISABLE` | `1` : désactive toute émulation |

`gpuemu env --gpu SPEC` affiche les variables positionnées par `gpuemu run`
(`LD_LIBRARY_PATH`, `LD_PRELOAD`, `PYTHONPATH`, `VK_ADD_DRIVER_FILES`…).

## Architecture

```
src/core/     profils, configuration, identité des appareils, état partagé (bibliothèque statique)
src/ptx/      moteur : analyseur PTX → IR, exécuteur SIMT multi-thread, fonctions natives (libm, libdevice, printf)
src/cuda/     libcuda.so.1, libcudart.so.12/.13, lecture des fatbins (LZ4/ZSTD), outil fatbinary
src/nvml/     libnvidia-ml.so.1 et nvidia-smi
src/nccl/     libnccl.so.2 (collectives par mémoire partagée entre processus)
src/hip/      libamdhip64, gpuemu-hipcc, rocm-smi, amd-smi
src/opencl/   libOpenCL.so.1
src/vulkan/   couche Vulkan implicite (identité des GPU émulés au-dessus de lavapipe)
src/preload/  simulation sysfs/procfs/dev (LD_PRELOAD)
src/tools/    CLI gpuemu, gpuemu-cc
share/python/ crochet PyTorch (sitecustomize, redirection ATen)
share/        en-têtes CUDA/HIP/OpenCL, boîte à outils CUDA de substitution
tests/        suites de tests (CUDA, NVML, HIP, OpenCL, preload, Vulkan, PyTorch)
```

Le moteur exécute chaque bloc sur un thread CPU, les instructions étant appliquées à
toutes les lanes actives d'un warp (registres en « structure de tableaux »). La
divergence est gérée par ordonnancement « min-PC » (reconvergence naturelle), les
opérations de warp attendent les lanes de leur `membermask`, les accès mémoire invalides
sont convertis en `cudaErrorIllegalAddress` au lieu de planter le processus.
Instructions tensor core : `ldmatrix` et `mma.sync` (f16/bf16/tf32/int8/f64, formes
m16n8k8/k16, m16n8k4/k8 tf32, m16n8k16/k32 int8, m8n8k4 f64).
Débit mesuré : ~2,3 milliards d'instructions-thread/s sur 32 cœurs (≈1 GFLOPS en
produit matriciel), soit 4 à 5 ordres de grandeur sous un vrai GPU.

## Tests

```bash
tests/run_all.sh build                 # toutes les suites et un bilan (≈ 1 min)
tests/run_all.sh build cuda torch      # seulement certaines suites
```

| Suite | Contenu |
|---|---|
| `nvml` (31) | NVML par dlopen/ctypes, `nvidia-smi` |
| `cuda` (27) | programmes CUDA compilés avec gpuemu-cc : requêtes, noyaux, API driver, multi-GPU, graphes, erreurs, memcheck, racecheck |
| `hip` (12) | HIP, `rocm-smi` / `amd-smi` |
| `opencl` (16) | API, compilation, atomiques, printf, réductions, sur 3 fabricants |
| `preload` (75) | sysfs / procfs / dev / libdrm, masquage des vrais GPU |
| `vulkan` (16) | identité, capacités réelles de lavapipe, calcul, ncnn |
| `torch` (6) | entraînement CNN (identique au CPU), 25 groupes d'opérateurs, Triton/`torch.compile`, extension CUDA, graphes CUDA, distribué NCCL (collectives, DDP, FSDP2 sur 2 processus) |

Les tests PyTorch utilisent `PYTHON`, sinon `.venv/bin/python`, sinon `python3`, et
sont ignorés si torch est absent.

## Limites connues

- **Seul le PTX est exécutable.** Le code machine natif (SASS NVIDIA, ISA AMDGPU) ne
  l'est pas : les bibliothèques précompilées (cuBLAS, cuDNN, rocBLAS…) et les binaires
  HIP compilés pour un vrai GPU AMD ne peuvent pas calculer (ils détectent toutefois le GPU).
  Pour PyTorch, ce sont les noyaux CPU d'ATen qui calculent (voir plus haut) : un bogue
  propre à un noyau CUDA de PyTorch lui-même ne sera donc pas reproduit, et les
  performances relatives ne sont pas représentatives.
- Le runtime CUDA **statique** de NVIDIA (défaut de nvcc) n'est pas pris en charge :
  il dépend de tables privées du pilote non documentées.
- Graphes CUDA : capture de flux (avec fork/join entre flux par événements), construction
  explicite (nœuds noyau, copie, memset, hôte, vide, graphe enfant), instanciation et rejeu ;
  non gérés : mise à jour d'un exécutable (`cudaGraphExecUpdate` échoue, l'application
  ré-instancie), nœuds conditionnels, nœuds d'allocation mémoire.
- Non émulés : textures/surfaces, `wmma`/`wgmma`,
  `mbarrier`, synchronisation de grille coopérative, clusters (exécutés comme des blocs
  indépendants), mémoire `__managed__` accédée directement depuis l'hôte (utilisez
  `cudaMallocManaged`). Les flux sont synchrones.
- Vulkan : vitesse et limites de lavapipe (sous-groupes de 8, 32 Kio de mémoire partagée,
  une seule file) ; pas d'extensions propres à un fabricant (`VK_NV_*`, `VK_AMD_*`).
- AMD : `warpSize` vaut 32 dans le code device même pour les GPU CDNA (wave64).
  Intel : calcul via OpenCL C ou Vulkan (pas de Level Zero / SYCL / SPIR-V OpenCL).
- NCCL : un processus par GPU sur une seule machine ; plusieurs GPU pilotés par un même
  processus (`ncclCommInitAll`, `nn.DataParallel`) et la mémoire symétrique NCCL ne sont
  pas pris en charge.
- La simulation sysfs passe par LD_PRELOAD : les binaires statiques ou faisant
  leurs appels système eux-mêmes (Go…) ne la voient pas ; les ioctl des pilotes ne
  sont pas émulés (`nvtop` ne voit pas les GPU émulés).

## Pistes

Détection des lectures non initialisées (initcheck), `wmma`, interpréteur d'ISA AMDGPU (binaires
HIP natifs), SPIR-V / Level Zero pour Intel, compilation JIT du PTX vers le CPU (LLVM)
pour gagner un ou deux ordres de grandeur en vitesse.

## Licence

[MIT](LICENSE). NVIDIA, CUDA, AMD, ROCm, HIP, Intel, OpenCL et Vulkan sont des marques de
leurs propriétaires respectifs ; gpuemu n'est affilié à aucun d'eux. Les en-têtes de
`share/` sont des réécritures compatibles, pas des copies des SDK officiels.
