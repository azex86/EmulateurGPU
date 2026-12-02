# Extension CUDA C++ compilée avec torch.utils.cpp_extension et exécutée sur le GPU émulé
import os, torch
from torch.utils.cpp_extension import load
here = os.path.dirname(os.path.abspath(__file__))
ext = load(name="gpuemu_test_ext", sources=[os.path.join(here, "ext", "my_ops.cu")], verbose=bool(os.environ.get("V")))
x = torch.randn(10007, device="cuda")
y = ext.scaled_relu(x, 2.5)
assert torch.allclose(y, torch.relu(x) * 2.5), "scaled_relu faux"
m = torch.randn(33, 700, device="cuda")
assert torch.allclose(ext.row_sum(m), m.sum(1), atol=1e-4), "row_sum faux"
print("extension CUDA : OK (", y.device, ")")
print("PASS")
