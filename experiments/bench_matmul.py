"""GPU sanity benchmark: sustained FP16 matmul throughput (3 x 8 s rounds)."""
import time

import torch

a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
b = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
for _ in range(5):
    a @ b
for rnd in range(3):
    torch.cuda.synchronize()
    t, n = time.time(), 0
    while time.time() - t < 8:
        a @ b
        n += 1
    torch.cuda.synchronize()
    print(f"round {rnd}: fp16 matmul {2 * 8192**3 * n / (time.time() - t) / 1e12:.1f} TFLOPS", flush=True)
