# gpuemu — crochet Python chargé automatiquement en mode émulé (PYTHONPATH).
#
# Les wheels PyTorch embarquent leurs propres bibliothèques CUDA et les trouvent via
# un RPATH prioritaire sur LD_LIBRARY_PATH. Avant l'import de torch, on charge donc
# les bibliothèques émulées de gpuemu en mode global : l'éditeur de liens dynamique
# les réutilise ensuite (même soname) à la place des vraies.
# Après l'import, gpuemu_torch installe l'exécution des opérateurs PyTorch.
import os
import sys


def _gpuemu_setup():
    if not os.environ.get("GPUEMU_ACTIVE") or os.environ.get("GPUEMU_TORCH_DISABLE"):
        return
    root = os.environ.get("GPUEMU_ROOT", "")
    if not root:
        return
    import importlib.abc
    import importlib.machinery

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name != "torch":
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return spec
            orig_exec = spec.loader.exec_module

            def exec_module(module):
                import gpuemu_torch
                gpuemu_torch.before_import(root)
                orig_exec(module)
                gpuemu_torch.after_import(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Finder())


try:
    _gpuemu_setup()
except Exception as _e:  # le crochet ne doit jamais empêcher Python de démarrer
    sys.stderr.write(f"[gpuemu] crochet Python désactivé : {_e}\n")

# Chaîne vers un éventuel sitecustomize de l'utilisateur placé plus loin dans sys.path
try:
    import importlib.util as _u
    _here = os.path.dirname(os.path.abspath(__file__))
    for _p in sys.path:
        if _p and os.path.abspath(_p) != _here:
            _f = os.path.join(_p, "sitecustomize.py")
            if os.path.isfile(_f):
                _s = _u.spec_from_file_location("_user_sitecustomize", _f)
                _m = _u.module_from_spec(_s)
                _s.loader.exec_module(_m)
                break
except Exception:
    pass
