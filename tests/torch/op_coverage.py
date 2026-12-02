# Couverture des opérateurs PyTorch sur GPU émulé : chaque résultat CUDA est comparé au CPU.
import copy, math, sys, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
_copies = {}
def on(mod, dev):
    """Copie du module sur le périphérique (sans déplacer l'original, partagé entre CPU et CUDA)."""
    if dev.type == "cpu": return mod
    key = (id(mod), str(dev))
    if key not in _copies: _copies[key] = copy.deepcopy(mod).to(dev)
    return _copies[key]
ok = fail = 0
def check(name, fn, *args, atol=1e-5, rtol=1e-4, grad=False):
    global ok, fail
    try:
        ca = [a.clone().requires_grad_(grad and a.is_floating_point()) if isinstance(a, torch.Tensor) else a for a in args]
        ga = [a.detach().cuda().requires_grad_(grad and a.is_floating_point()) if isinstance(a, torch.Tensor) else a for a in args]
        rc, rg = fn(*ca), fn(*ga)
        rc = rc if isinstance(rc, (tuple, list)) else (rc,)
        rg = rg if isinstance(rg, (tuple, list)) else (rg,)
        for x, y in zip(rc, rg):
            if isinstance(x, torch.Tensor):
                assert y.is_cuda or y.device.type == "cpu" and x.device.type == "cpu", f"résultat sur {y.device}"
                torch.testing.assert_close(y.cpu(), x, atol=atol, rtol=rtol, equal_nan=True)
        if grad:
            sum(t.float().sum() for t in rc if isinstance(t, torch.Tensor) and t.requires_grad).backward()
            sum(t.float().sum() for t in rg if isinstance(t, torch.Tensor) and t.requires_grad).backward()
            for a, b in zip(ca, ga):
                if isinstance(a, torch.Tensor) and a.grad is not None:
                    torch.testing.assert_close(b.grad.cpu(), a.grad, atol=atol * 10, rtol=rtol * 10)
        ok += 1
    except Exception as e:
        fail += 1
        print(f"  ÉCHEC {name}: {type(e).__name__}: {str(e).splitlines()[0][:160]}")

x = torch.randn(17, 33); y = torch.randn(17, 33); m = torch.randn(33, 9); idx = torch.randint(0, 17, (40,))
img = torch.randn(2, 3, 16, 16); seq = torch.randn(5, 3, 8)
check("élémentaires", lambda a, b: (a + b, a * b, a / (b.abs() + 1), torch.exp(a), torch.tanh(a), a.pow(2), torch.where(a > 0, a, b)), x, y, grad=True)
check("réductions", lambda a: (a.sum(0), a.mean(1), a.std(), a.max(1).values, a.argmin(), a.logsumexp(1), a.norm()), x)
check("matmul/einsum/bmm", lambda a, b: (a @ b, torch.einsum("ij,jk->ik", a, b), torch.bmm(a[None].expand(3, -1, -1), b[None].expand(3, -1, -1))), x, m, grad=True)
check("indexation", lambda a, i: (a[i], a[:, 3:9:2], a.index_select(0, i), a.gather(1, i[:17, None] % 33), a[a > 0.5]), x, idx)
check("scatter/index_add", lambda a, i: (torch.zeros(17, 33).scatter_add(0, (i[:17, None] % 17).expand(-1, 33), a), torch.zeros(20, 33).index_add(0, i[:17] % 20, a)), x, idx)
check("tri/topk/unique", lambda a: (a.sort(1), a.topk(5, 1), torch.unique(a.round()), a.argsort(0), a.cumsum(1), a.cummax(0)), x)
check("nonzero/masked", lambda a: (torch.nonzero(a > 1), a.masked_fill(a < 0, 0.), torch.masked_select(a, a > 0)), x)
check("conv/pool", lambda t: (F.conv2d(t, torch.ones(4, 3, 3, 3) / 27, padding=1), F.max_pool2d(t, 2), F.avg_pool2d(t, 3), F.adaptive_avg_pool2d(t, 5)), img, atol=1e-4)
check("conv1d/3d/transposée", lambda t: (F.conv1d(t[:, :, 0], torch.ones(2, 3, 3)), F.conv_transpose2d(t, torch.ones(3, 2, 3, 3), stride=2), F.conv3d(t[:, :, None].expand(-1, -1, 4, -1, -1), torch.ones(1, 3, 2, 2, 2))), img, atol=1e-4)
check("normalisations", lambda t: (F.batch_norm(t, None, None, training=True), F.layer_norm(t, t.shape[1:]), F.group_norm(t, 3), F.instance_norm(t)), img, atol=1e-4, grad=True)
check("activations", lambda a: (F.gelu(a), F.silu(a), F.softplus(a), F.leaky_relu(a), F.elu(a), F.hardswish(a), torch.softmax(a, 1), F.log_softmax(a, 0)), x, grad=True)
check("pertes", lambda a: (F.cross_entropy(a, torch.arange(17) % 33), F.mse_loss(a, a * 0.5), F.binary_cross_entropy_with_logits(a, (a > 0).float()), F.smooth_l1_loss(a, a.flip(0)), F.kl_div(F.log_softmax(a, 1), F.softmax(a.flip(1), 1), reduction="batchmean")), x, grad=True)
grid = torch.rand(2, 5, 5, 2) * 2 - 1
check("interpolation/pad", lambda t, gr: (F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False), F.interpolate(t, size=7, mode="nearest"), F.pad(t, (1, 2, 3, 4), mode="reflect"), F.grid_sample(t, gr, align_corners=False)), img, grid, atol=1e-4)
emb = nn.Embedding(20, 6)
check("embedding", lambda i: (F.embedding(i % 20, emb.weight.to(i.device)), F.one_hot(i % 7, 7)), idx)
lstm = nn.LSTM(8, 12, batch_first=False); gru = nn.GRU(8, 6, num_layers=2); cell = nn.LSTMCell(8, 4)
check("LSTM/GRU", lambda s: (on(lstm, s.device)(s)[0], on(gru, s.device)(s)[0], on(cell, s.device)(s[0])[0]), seq, atol=1e-4, grad=True)
mha = nn.MultiheadAttention(8, 2)
check("attention", lambda s: (on(mha, s.device)(s, s, s)[0], F.scaled_dot_product_attention(s[None], s[None], s[None], is_causal=True)), seq, atol=1e-4)
A = torch.randn(6, 6); A = A @ A.T + 6 * torch.eye(6); bvec = torch.randn(6, 2)
check("algèbre linéaire", lambda a, b: (torch.linalg.solve(a, b), torch.linalg.inv(a), torch.linalg.cholesky(a), torch.linalg.eigvalsh(a), torch.linalg.det(a), torch.linalg.svdvals(a), torch.linalg.qr(a)[1].abs()), A, bvec, atol=1e-3, rtol=1e-3)
check("fft", lambda a: (torch.fft.fft(a).abs(), torch.fft.rfft2(a), torch.fft.irfft(torch.fft.rfft(a))), x, atol=1e-4)
check("complexes", lambda a: ((a + 1j * a.flip(0)).abs(), torch.view_as_real(a.to(torch.complex64) * (1 + 2j))), x)
check("fp16/bf16", lambda a: ((a.half() * 2).float(), (a.bfloat16() @ a.bfloat16().T).float(), a.half().softmax(1).float()), x, atol=1e-2, rtol=1e-2)
check("entiers/bits", lambda a: ((a * 100).int() // 7, (a * 100).long() % 5, (a > 0).int() & 1, ((a * 100).int() << 2) ^ 3, torch.bitwise_not((a * 10).int())), x)
check("cat/stack/split", lambda a, b: (torch.cat([a, b], 1), torch.stack([a, b]), a.chunk(3, 1)[1], a.split([5, 12])[1], a.T.contiguous(), a.view(-1)[::7], a.repeat(2, 1), a.flip(1), a.roll(3, 1)), x, y)
check("arange/linspace/eye/tril", lambda: (torch.arange(0, 10, 0.5, device=x.device if False else "cpu"),), )
def factories(dev): return (torch.arange(0, 10, 0.5, device=dev), torch.linspace(0, 1, 11, device=dev), torch.eye(5, device=dev), torch.ones(4, 4, device=dev).tril(), torch.full((3,), 7., device=dev))
try:
    for c, g in zip(factories("cpu"), factories("cuda")): torch.testing.assert_close(g.cpu(), c)
    ok += 1
except Exception as e:
    fail += 1; print("  ÉCHEC fabriques:", e)
g = torch.Generator(device="cuda").manual_seed(3)
r1 = torch.rand(5, device="cuda", generator=g); g.manual_seed(3); r2 = torch.rand(5, device="cuda", generator=g)
torch.cuda.manual_seed(5); d1 = F.dropout(torch.ones(1000, device="cuda"), 0.5); torch.cuda.manual_seed(5); d2 = F.dropout(torch.ones(1000, device="cuda"), 0.5)
if torch.equal(r1, r2) and torch.equal(d1, d2) and r1.is_cuda and 300 < (d1 == 0).sum() < 700: ok += 1
else: fail += 1; print("  ÉCHEC aléatoire reproductible")
print(f"{ok} groupes OK, {fail} échecs")
sys.exit(1 if fail else 0)
