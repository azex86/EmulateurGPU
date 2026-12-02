# Graphes CUDA avec PyTorch sur GPU émulé : torch.cuda.graph (inférence et pas
# d'entraînement complet, comparés à l'exécution directe) et torch.compile(mode="reduce-overhead").
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"


def warmup(fn, n=3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(n):
            fn()
    torch.cuda.current_stream().wait_stream(s)


# 1. La capture n'exécute rien ; chaque rejeu exécute tout
buf = torch.zeros(4, device=dev)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    buf.add_(1)
    out = buf * 2
assert buf.sum().item() == 0, "la capture a modifié la mémoire"
g.replay()
g.replay()
assert buf.tolist() == [2.0] * 4 and out.tolist() == [4.0] * 4, (buf, out)
print("capture sans effet de bord, 2 rejeux : OK")

# 2. Inférence : entrées statiques, rejeu avec de nouvelles données
m = nn.Sequential(nn.Linear(16, 32), nn.ReLU(inplace=True), nn.Linear(32, 8)).to(dev)
static_x = torch.randn(4, 16, device=dev)
warmup(lambda: m(static_x))
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_y = m(static_x)
for _ in range(3):
    x = torch.randn(4, 16, device=dev)
    static_x.copy_(x)
    g.replay()
    torch.testing.assert_close(static_y, m(x))
print("inférence par rejeu de graphe : OK")

# 3. Pas d'entraînement complet capturé (avant, arrière, optimiseur), comparé à l'exécution directe
model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4)).to(dev)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
static_in = torch.randn(16, 8, device=dev)
static_tgt = torch.randn(16, 4, device=dev)


def step(mdl, o, x, t):
    o.zero_grad(set_to_none=True)
    loss = F.mse_loss(mdl(x), t)
    loss.backward()
    o.step()
    return loss


warmup(lambda: step(model, opt, static_in, static_tgt))
ref = copy.deepcopy(model)
ref_opt = torch.optim.SGD(ref.parameters(), lr=0.1, momentum=0.9)
ref_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
g = torch.cuda.CUDAGraph()
opt.zero_grad(set_to_none=True)
with torch.cuda.graph(g):
    static_loss = F.mse_loss(model(static_in), static_tgt)
    static_loss.backward()
    opt.step()
for p, q in zip(model.parameters(), ref.parameters()):
    torch.testing.assert_close(p, q)  # la capture n'a pas fait de pas d'optimisation
for i in range(4):
    x, t = torch.randn(16, 8, device=dev), torch.randn(16, 4, device=dev)
    static_in.copy_(x)
    static_tgt.copy_(t)
    g.replay()
    ref_loss = step(ref, ref_opt, x, t)
    torch.testing.assert_close(static_loss, ref_loss)
for p, q in zip(model.parameters(), ref.parameters()):
    torch.testing.assert_close(p, q, atol=1e-5, rtol=1e-4)
print("pas d'entraînement capturé = exécution directe (4 rejeux) : OK")

# 4. torch.compile mode="reduce-overhead" (graphes CUDA d'Inductor)
net = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)).to(dev)
cnet = torch.compile(net, mode="reduce-overhead")
for i in range(4):
    x = torch.randn(8, 32, device=dev)
    with torch.no_grad():
        y = cnet(x)
        torch.testing.assert_close(y, net(x), atol=1e-4, rtol=1e-4)
print("torch.compile(mode='reduce-overhead') : OK")
print("PASS")
