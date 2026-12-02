# Entraînement distribué sur GPU émulés avec le backend NCCL (libnccl de gpuemu).
# Lancement : torchrun --nproc_per_node=N distributed_nccl.py
#   1. chaque collective (valeurs attendues vérifiées, plusieurs types et tailles > tranche interne) ;
#   2. DistributedDataParallel : N rangs sur des moitiés de lot = un seul processus sur le lot complet ;
#   3. FSDP2 (fully_shard) : paramètres partagés entre les rangs = référence non partagée.
import copy
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

dist.init_process_group("nccl")
r, w = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(r)
dev = torch.device("cuda", r)


def check(name, got, exp):
    assert torch.equal(got, exp), f"{name} (rang {r}) : {got.flatten()[:8].tolist()} au lieu de {exp.flatten()[:8].tolist()}"


# --- 1. Collectives ---------------------------------------------------------------------
for dtype in (torch.float32, torch.int64, torch.bfloat16):
    x = torch.full((5,), r + 1, dtype=dtype, device=dev)
    dist.all_reduce(x)
    check(f"all_reduce {dtype}", x, torch.full((5,), w * (w + 1) // 2, dtype=dtype, device=dev))
x = torch.full((3,), float(r + 1), device=dev)
dist.all_reduce(x, op=dist.ReduceOp.MAX)
check("all_reduce max", x, torch.full((3,), float(w), device=dev))
x = torch.full((3,), float(r + 1), device=dev)
dist.all_reduce(x, op=dist.ReduceOp.AVG)
check("all_reduce avg", x, torch.full((3,), (w + 1) / 2, device=dev))
big = torch.arange(3_000_000, dtype=torch.float32, device=dev) * (r + 1)  # 12 Mo : plusieurs tranches
dist.all_reduce(big)
check("all_reduce 12 Mo", big, torch.arange(3_000_000, dtype=torch.float32, device=dev) * (w * (w + 1) // 2))
x = torch.arange(6, dtype=torch.float32, device=dev) + 10 * r
dist.broadcast(x, src=w - 1)
check("broadcast", x, torch.arange(6, dtype=torch.float32, device=dev) + 10 * (w - 1))
outs = [torch.empty(4, device=dev) for _ in range(w)]
dist.all_gather(outs, torch.full((4,), float(r), device=dev))
check("all_gather", torch.stack(outs), torch.arange(w, dtype=torch.float32, device=dev)[:, None].expand(w, 4))
out = torch.empty(w * 4, device=dev)
dist.all_gather_into_tensor(out, torch.full((4,), float(r), device=dev))
check("all_gather_into_tensor", out, torch.arange(w, dtype=torch.float32, device=dev).repeat_interleave(4))
inp = torch.arange(w * 4, dtype=torch.float32, device=dev)
out = torch.empty(4, device=dev)
dist.reduce_scatter_tensor(out, inp)
check("reduce_scatter_tensor", out, (torch.arange(4, dtype=torch.float32, device=dev) + 4 * r) * w)
inp = torch.arange(w, dtype=torch.float32, device=dev) + 100 * r
out = torch.empty(w, device=dev)
dist.all_to_all_single(out, inp)
check("all_to_all_single", out, torch.arange(w, dtype=torch.float32, device=dev) * 100 + r)
x = torch.full((3,), float(r + 1), device=dev)
dist.reduce(x, dst=0)
if r == 0:
    check("reduce", x, torch.full((3,), float(w * (w + 1) // 2), device=dev))
# Anneau send/recv (groupé : chaque rang envoie et reçoit simultanément)
send = torch.full((1000,), float(r), device=dev)
recv = torch.empty(1000, device=dev)
reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, send, (r + 1) % w), dist.P2POp(dist.irecv, recv, (r - 1) % w)])
for q in reqs:
    q.wait()
check("send/recv en anneau", recv, torch.full((1000,), float((r - 1) % w), device=dev))
obj = [None] * w
dist.all_gather_object(obj, {"rang": r})
assert [o["rang"] for o in obj] == list(range(w)), obj
dist.barrier()
if r == 0:
    print(f"collectives sur {w} rangs : OK", flush=True)

# --- 2. DDP = entraînement sur le lot complet ---------------------------------------------
torch.manual_seed(0)
base = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
X = torch.randn(8 * w, 10)
Y = torch.randint(0, 3, (8 * w,))
ddp = nn.parallel.DistributedDataParallel(copy.deepcopy(base).to(dev), device_ids=[r])
ref = copy.deepcopy(base).to(dev)
opt = torch.optim.SGD(ddp.parameters(), lr=0.1)
ref_opt = torch.optim.SGD(ref.parameters(), lr=0.1)
for step in range(3):
    xs, ys = X[r * 8:(r + 1) * 8].to(dev), Y[r * 8:(r + 1) * 8].to(dev)
    opt.zero_grad()
    F.cross_entropy(ddp(xs), ys).backward()
    opt.step()
    ref_opt.zero_grad()
    F.cross_entropy(ref(X.to(dev)), Y.to(dev)).backward()
    ref_opt.step()
for p, q in zip(ddp.module.parameters(), ref.parameters()):
    torch.testing.assert_close(p, q, atol=1e-5, rtol=1e-4)
dist.barrier()
if r == 0:
    print(f"DDP sur {w} rangs = entraînement sur le lot complet : OK", flush=True)
# --- 3. FSDP2 (fully_shard) : paramètres partagés entre rangs = référence non partagée ------
from torch.distributed.fsdp import fully_shard

torch.manual_seed(1)
base = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 4))
ref = copy.deepcopy(base).to(dev)
model = copy.deepcopy(base).to(dev)
for layer in model:
    if isinstance(layer, nn.Linear):
        fully_shard(layer)
fully_shard(model)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
ref_opt = torch.optim.Adam(ref.parameters(), lr=1e-2)
X = torch.randn(4 * w, 16, device=dev)
Y = torch.randn(4 * w, 4, device=dev)
for step in range(3):
    opt.zero_grad()
    F.mse_loss(model(X[4 * r:4 * r + 4]), Y[4 * r:4 * r + 4]).backward()
    opt.step()
    ref_opt.zero_grad()
    F.mse_loss(ref(X), Y).backward()
    ref_opt.step()
full = {k: v.full_tensor() for k, v in model.state_dict().items()}
for k, v in ref.state_dict().items():
    torch.testing.assert_close(full[k], v, atol=1e-5, rtol=1e-4)
dist.barrier()
if r == 0:
    print(f"FSDP2 sur {w} rangs = référence : OK", flush=True)
dist.destroy_process_group()
if r == 0:
    print("PASS", flush=True)
