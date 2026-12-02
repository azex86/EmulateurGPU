# Noyaux Triton exécutés par le moteur d'émulation gpuemu (PTX généré par Triton)
import torch, triton, triton.language as tl

@triton.jit
def add_kernel(x, y, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out + offs, tl.load(x + offs, mask=m) + tl.load(y + offs, mask=m), mask=m)

@triton.jit
def softmax_kernel(out, inp, stride, ncols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(inp + row * stride + cols, mask=cols < ncols, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    tl.store(out + row * stride + cols, e / tl.sum(e, axis=0), mask=cols < ncols)

@triton.jit
def matmul_kernel(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        av = tl.load(a + rm[:, None] * K + (k + rk)[None, :], mask=(rm[:, None] < M) & ((k + rk)[None, :] < K), other=0.)
        bv = tl.load(b + (k + rk)[:, None] * N + rn[None, :], mask=((k + rk)[:, None] < K) & (rn[None, :] < N), other=0.)
        acc += tl.dot(av, bv, input_precision=PREC)
    tl.store(c + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

dev = "cuda"
n = 100003
x, y = torch.randn(n, device=dev), torch.randn(n, device=dev)
o = torch.empty_like(x)
add_kernel[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
assert torch.equal(o, x + y); print("add : OK")

s = torch.randn(64, 781, device=dev)
so = torch.empty_like(s)
softmax_kernel[(64,)](so, s, s.stride(0), 781, BLOCK=1024)
assert torch.allclose(so, torch.softmax(s, 1), atol=1e-6); print("softmax : OK")

for dt, prec, tol in ((torch.float32, "ieee", 1e-4), (torch.float16, "ieee", 2e-2), (torch.float32, "tf32", 5e-2)):
    M, N, K = 96, 80, 64
    a, b = torch.randn(M, K, device=dev, dtype=dt), torch.randn(K, N, device=dev, dtype=dt)
    c = torch.empty(M, N, device=dev, dtype=torch.float32)
    try:
        matmul_kernel[(triton.cdiv(M, 32), triton.cdiv(N, 32))](a, b, c, M, N, K, BM=32, BN=32, BK=16, PREC=prec)
        err = (c - (a.float() @ b.float())).abs().max().item()
        print(f"matmul {dt} {prec} : erreur max {err:.2e}", "OK" if err < tol else "ÉCHEC")
        assert err < tol
    except Exception as e:
        print(f"matmul {dt} {prec} : ÉCHEC {type(e).__name__}: {str(e)[:300]}")
        raise

@torch.compile
def fused(x, y):
    return torch.nn.functional.gelu(x * y + 1).sum(dim=-1)
r = fused(torch.randn(128, 512, device=dev), torch.randn(128, 512, device=dev))
print("torch.compile (inductor -> Triton) :", r.shape, r.device)
print("PASS")
