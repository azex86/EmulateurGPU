#!/usr/bin/env python3
# gpuemu — test ncnn (backend Vulkan) au travers de la couche Vulkan gpuemu
#
# Usage (dans l'environnement émulé) :
#   python ncnn_test.py [--expect-count N] [--expect-name SOUS-CHAINE] [--expect-vendor 0x10de]
#
# Vérifie que ncnn voit les GPU émulés, puis exécute un petit réseau convolutif
# (conv 3x3, conv 3x3, depthwise, conv 1x1, pooling, couche dense, softmax) sur CPU et sur
# CHAQUE GPU Vulkan, et compare les sorties :
#   - fp32 partout (fp16/bf16 désactivés) : écart attendu ~1e-6 (ordre des sommes différent)
#   - options par défaut de ncnn sur GPU (stockage fp16) : écart attendu ~1e-3
import argparse
import sys

import numpy as np
import ncnn

PARAM = """7767517
8 8
Input                data   0 1 data 0=32 1=32 2=3
Convolution          conv1  1 1 data c1 0=32 1=3 3=1 4=1 5=1 6=864 9=1
Convolution          conv2  1 1 c1 c2 0=64 1=3 3=1 4=1 5=1 6=18432 9=1
ConvolutionDepthWise dw     1 1 c2 c3 0=64 1=3 3=1 4=1 5=1 6=576 7=64 9=1
Convolution          conv3  1 1 c3 c4 0=64 1=1 5=1 6=4096
Pooling              pool   1 1 c4 p 0=0 1=2 2=2
InnerProduct         fc     1 1 p fc 0=10 1=1 2=163840
Softmax              prob   1 1 fc prob 0=0
"""

# (nombre de poids, nombre de biais, entrées par sortie) dans l'ordre des couches
WEIGHTS = [(864, 32, 27), (18432, 64, 288), (576, 64, 9), (4096, 64, 64), (163840, 10, 16384)]


def make_model_bin(rng):
    parts = []
    for nw, nb, fan_in in WEIGHTS:
        w = (rng.standard_normal(nw) / np.sqrt(fan_in)).astype(np.float32)
        b = (rng.standard_normal(nb) * 0.1).astype(np.float32)
        parts.append(np.zeros(1, dtype=np.uint32).tobytes())  # balise 0 : poids float32 bruts
        parts.append(w.tobytes())
        parts.append(b.tobytes())  # biais : float32 bruts sans balise
    return b"".join(parts)


def run(model_bin, x, gpu, device=0, fp32=True):
    net = ncnn.Net()
    net.opt.use_vulkan_compute = gpu
    net.opt.num_threads = 4
    if fp32:
        for k in ("use_fp16_packed", "use_fp16_storage", "use_fp16_arithmetic", "use_bf16_storage", "use_bf16_packed"):
            setattr(net.opt, k, False)
    if gpu:
        net.set_vulkan_device(device)
    assert net.load_param_mem(PARAM) == 0, "load_param_mem"
    net.load_model_mem(model_bin)  # la liaison Python ne renvoie rien
    ex = net.create_extractor()
    ex.input("data", ncnn.Mat(x).clone())
    out = {}
    for name in ("c4", "fc", "prob"):
        ret, m = ex.extract(name)
        assert ret == 0, f"extract {name} -> {ret}"
        out[name] = np.array(m).copy()
    del ex
    net.clear()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-count", type=int)
    ap.add_argument("--expect-name")
    ap.add_argument("--expect-vendor")
    a = ap.parse_args()
    fails = 0

    n = ncnn.get_gpu_count()
    print(f"ncnn {ncnn.__version__} : {n} GPU Vulkan")
    for i in range(n):
        info = ncnn.get_gpu_info(i)
        print(f"  GPU{i} : {info.device_name()} vendor=0x{info.vendor_id():04x} device=0x{info.device_id():04x} "
              f"type={info.type()} (0=discret)")
    if a.expect_count is not None and n != a.expect_count:
        print(f"ÉCHEC : {n} GPU au lieu de {a.expect_count}")
        fails += 1
    if n == 0:
        return 1
    if a.expect_name and a.expect_name not in ncnn.get_gpu_info(0).device_name():
        print(f"ÉCHEC : GPU0 « {ncnn.get_gpu_info(0).device_name()} » ne contient pas « {a.expect_name} »")
        fails += 1
    if a.expect_vendor and ncnn.get_gpu_info(0).vendor_id() != int(a.expect_vendor, 16):
        print("ÉCHEC : vendorID inattendu")
        fails += 1
    if ncnn.get_gpu_info(0).type() != 0:
        print("ÉCHEC : GPU0 n'est pas vu comme un GPU discret")
        fails += 1

    rng = np.random.default_rng(1234)
    model_bin = make_model_bin(rng)
    x = rng.standard_normal((3, 32, 32)).astype(np.float32)

    cpu = run(model_bin, x, gpu=False)
    print(f"CPU   : prob argmax={int(cpu['prob'].argmax())} somme={cpu['prob'].sum():.6f}")
    for dev in range(n):
        for fp32, tol in ((True, 1e-4), (False, 5e-2)):
            gpu = run(model_bin, x, gpu=True, device=dev, fp32=fp32)
            mode = "fp32" if fp32 else "défaut(fp16)"
            worst = 0.0
            for k in ("c4", "fc", "prob"):
                ref = cpu[k]
                if gpu[k].shape != ref.shape:
                    print(f"ÉCHEC : forme {k} {gpu[k].shape} ≠ {ref.shape}")
                    fails += 1
                    continue
                rel = float(np.abs(gpu[k] - ref).max() / max(np.abs(ref).max(), 1e-12))
                worst = max(worst, rel)
            same_class = int(gpu["prob"].argmax()) == int(cpu["prob"].argmax())
            ok = worst < tol and same_class
            print(f"GPU{dev} {mode:13s}: écart relatif max {worst:.2e} (tolérance {tol:g}), "
                  f"argmax={int(gpu['prob'].argmax())} → {'OK' if ok else 'ÉCHEC'}")
            fails += 0 if ok else 1

    print("RÉSULTAT :", "OK" if fails == 0 else "ÉCHEC")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
