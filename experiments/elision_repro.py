import sys
import numpy as np


def f(a, b):
    y = a.astype(bool)
    _ = (y & b).sum()   # should not modify y
    return int(y.sum())


for n in (100_000, 3_000_000):
    a = np.zeros(n, np.float32); a[: n // 10] = 1
    b = np.zeros(n, bool); b[:10] = True
    print(f"python {sys.version.split()[0]} numpy {np.__version__} n={n:>9}: y.sum() = {f(a, b)} (expected {n // 10})")
