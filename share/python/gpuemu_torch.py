# gpuemu — intégration PyTorch.
import ctypes
import os
import sys


def _log(msg):
    if os.environ.get("GPUEMU_LOG", "warn") in ("info", "debug", "trace"):
        sys.stderr.write(f"[gpuemu:torch] {msg}\n")


def before_import(root):
    """Charge les bibliothèques CUDA émulées avant que torch ne charge les vraies."""
    nv = os.path.join(root, "lib", "gpuemu", "nvidia")
    # Le backward CUDA s'exécute dans un thread autograd dédié : sans attente passive,
    # les équipes OpenMP des deux threads se disputent les cœurs (x100 sur les petits noyaux).
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    # Vérification des accès (GPUEMU_MEMCHECK) : sans le cache de l'allocateur, chaque tenseur est
    # une allocation distincte et un débordement est détecté dès le premier octet (comme avec
    # compute-sanitizer). PYTORCH_NO_CUDA_MEMORY_CACHING=0 rétablit le cache.
    if os.environ.get("GPUEMU_MEMCHECK", "0") not in ("", "0"):
        os.environ.setdefault("PYTORCH_NO_CUDA_MEMORY_CACHING", "1")
    # Triton : ptxas de substitution (le « cubin » reste du PTX, exécuté par gpuemu) et libcuda émulée
    os.environ.setdefault("TRITON_PTXAS_PATH", os.path.join(root, "share", "gpuemu", "cuda", "bin", "ptxas"))
    os.environ.setdefault("TRITON_PTXAS_BLACKWELL_PATH", os.environ["TRITON_PTXAS_PATH"])
    os.environ.setdefault("TRITON_LIBCUDA_PATH", nv)
    # Extensions CUDA : sans boîte à outils CUDA réelle, utiliser celle de gpuemu (nvcc = gpuemu-cc)
    import shutil
    if not os.environ.get("CUDA_HOME") and not os.environ.get("CUDA_PATH") and not shutil.which("nvcc"):
        os.environ["CUDA_HOME"] = os.path.join(root, "share", "gpuemu", "cuda")
    for lib in ("libcuda.so.1", "libnvidia-ml.so.1", "libcudart.so.13", "libcudart.so.12", "libnccl.so.2"):
        p = os.path.join(nv, lib)
        if os.path.exists(p):
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            _log(f"préchargé {p}")


def _build_ext(torch):
    """Compile (une fois, avec mise en cache) l'extension C++ de redirection."""
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "gpuemu_torch_ext.cpp")
    h = hashlib.sha1(open(src, "rb").read() + torch.__version__.encode()).hexdigest()[:12]
    cache = os.environ.get("GPUEMU_TORCH_CACHE",
                           os.path.join(os.path.expanduser("~"), ".cache", "gpuemu", "torch", h))
    so = os.path.join(cache, "gpuemu_torch_ext.so")
    if not os.path.exists(so):
        os.makedirs(cache, exist_ok=True)
        sys.stderr.write("[gpuemu] première utilisation de PyTorch : compilation de l'extension "
                         "d'émulation (environ une minute, une seule fois)...\n")
        from torch.utils import cpp_extension
        cpp_extension.load(name="gpuemu_torch_ext", sources=[src], build_directory=cache,
                           extra_cflags=["-O2"], is_python_module=False, verbose=False)
    else:
        torch.ops.load_library(so)
    return so


def after_import(torch):
    """Installe l'exécution CPU des opérateurs « cuda » de PyTorch."""
    if os.environ.get("GPUEMU_TORCH_NATIVE"):
        _log("mode natif : les noyaux PyTorch seront lancés tels quels (nécessite du PTX)")
        return
    try:
        _build_ext(torch)
        n = torch.ops.gpuemu.install()
        _log(f"{n} opérateurs CUDA redirigés vers leurs implémentations CPU")
    except Exception as e:
        sys.stderr.write(f"[gpuemu] intégration PyTorch indisponible : {e}\n")
        return
    # Extensions CUDA (torch.utils.cpp_extension) : notre nvcc annonce la version CUDA de torch
    if torch.version.cuda:
        os.environ.setdefault("GPUEMU_NVCC_VERSION", torch.version.cuda)
    # En-têtes CCCL (thrust, cub, cuda/std) livrés avec les wheels NVIDIA
    try:
        import glob
        for d in sys.path:
            for c in glob.glob(os.path.join(d, "nvidia", "cu*", "include", "cccl")) + glob.glob(
                    os.path.join(d, "nvidia", "cuda_cccl", "include")):
                if os.path.isdir(os.path.join(c, "thrust")):
                    os.environ.setdefault("GPUEMU_CCCL_INCLUDE", c)
    except Exception:
        pass
    # Chemins réservés au matériel NVIDIA (cuDNN, attention fusionnée) : versions génériques
    try:
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
    except Exception:
        pass
