# Entraînement d'un petit CNN sur GPU émulé, comparé au même entraînement sur CPU.
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch.cuda.is_available(), "pas de GPU CUDA visible"
dev = torch.device("cuda")
print("GPU :", torch.cuda.get_device_name(0), "| CC", torch.cuda.get_device_capability(0))

class Net(nn.Module):
    def __init__(self, p_drop=0.1):
        super().__init__()
        self.c1 = nn.Conv2d(1, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.c2 = nn.Conv2d(8, 16, 3, padding=1)
        self.fc = nn.Linear(16 * 7 * 7, 10)
        self.drop = nn.Dropout(p_drop)
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn(self.c1(x))), 2)
        x = F.max_pool2d(F.gelu(self.c2(x)), 2)
        return self.fc(self.drop(torch.flatten(x, 1)))

torch.manual_seed(0)
X = torch.randn(512, 1, 28, 28)
Y = (X.mean(dim=(1, 2, 3)) > 0).long() + 2 * (X[:, 0, 0, 0] > 0).long()
ds = torch.utils.data.TensorDataset(X, Y)
dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, pin_memory=True)

def train(device, epochs=3, p_drop=0.0):
    torch.manual_seed(1)
    m = Net(p_drop).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    losses = []
    for ep in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(xb), yb)
            loss.backward()
            opt.step()
        losses.append(loss.item())
    m.eval()
    with torch.no_grad():
        acc = (m(X.to(device)).argmax(1).cpu() == Y).float().mean().item()
    return losses, acc, m

start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
start.record()
lg, accg, mg = train(dev)
end.record(); torch.cuda.synchronize()
t0 = time.time(); lc, accc, _ = train("cpu"); tc = time.time() - t0
print(f"cuda : pertes {[round(x,4) for x in lg]} précision {accg:.3f} ({start.elapsed_time(end):.0f} ms)")
print(f"cpu  : pertes {[round(x,4) for x in lc]} précision {accc:.3f} ({tc*1000:.0f} ms)")
assert all(abs(a - b) < 1e-3 for a, b in zip(lg, lc)), "divergence CUDA/CPU"
# Avec dropout, les tirages CUDA diffèrent du CPU (comme sur un vrai GPU) mais restent reproductibles
t0 = time.time(); ld1, _, _ = train(dev, p_drop=0.1); t1 = time.time(); ld2, _, _ = train(dev, p_drop=0.1)
print(f"cuda + dropout : pertes {[round(x,4) for x in ld1]} ({(t1-t0)*1000:.0f} ms)")
assert ld1 == ld2, "dropout CUDA non reproductible"
print("paramètres sur", next(mg.parameters()).device, "| mémoire allouée", torch.cuda.memory_allocated() // 1024, "Kio",
      "| max", torch.cuda.max_memory_allocated() // 1024, "Kio")

# Précision mixte
with torch.autocast("cuda", dtype=torch.float16):
    out = mg(X[:8].to(dev))
print("autocast fp16 :", out.dtype)
scaler = torch.amp.GradScaler("cuda")
opt = torch.optim.SGD(mg.parameters(), lr=0.01)
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = F.cross_entropy(mg(X[:64].to(dev)), Y[:64].to(dev))
scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
print("GradScaler OK, échelle", scaler.get_scale())

# Flux et événements
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    z = torch.randn(1000, 1000, device=dev) @ torch.randn(1000, 1000, device=dev)
torch.cuda.current_stream().wait_stream(s)
print("flux secondaire OK", z.shape, z.device)
print("attention :", F.scaled_dot_product_attention(torch.randn(2, 4, 16, 8, device=dev), torch.randn(2, 4, 16, 8, device=dev),
                                                    torch.randn(2, 4, 16, 8, device=dev), is_causal=True).shape)
print("PASS")
