"""NumPy temporary-elision correctness check (companion of elision_repro.py, see numpy-bug.md).

For each operator, a *named* local array is used as an operand and compared with a copy afterwards. If NumPy wrongly
treats the named array as a temporary, it writes the result into it ("CORRUPTED"). Arrays above NumPy's elision
threshold (256 KiB) are the test; a 40 KB array is the control (elision never applies below the threshold).

It also checks that legitimate elision of real temporaries still works, via the peak traced memory of
((x * 2) + 1) + 3: ~1 array when temporaries are reused in place, ~2 arrays when elision is disabled.
Also prints the opcode used to load the local operand (LOAD_FAST in <= 3.13, LOAD_FAST_BORROW in 3.14).
"""
import dis
import sys
import tracemalloc

import numpy as np


# Each case creates its operand inside the function, so the local variable holds the only reference to it (the
# situation of elision_repro.py). An operand that is also referenced elsewhere (e.g. by the caller) is never elided.
def _data(n):
    rng = np.random.default_rng(0)
    x = rng.random(n, dtype=np.float32)
    return x, rng.random(n) > 0.5


def op_and(n):
    x, b = _data(n)
    m = x > 0.5
    ref = m.copy()
    _ = m & b
    return np.array_equal(ref, m)


def op_add(n):
    x = _data(n)[0] * 1.0
    ref = x.copy()
    _ = x + 1.0
    return np.array_equal(ref, x)


def op_mul(n):
    x = _data(n)[0] * 1.0
    ref = x.copy()
    _ = x * 2.0
    return np.array_equal(ref, x)


def op_neg(n):
    x = _data(n)[0] * 1.0
    ref = x.copy()
    _ = -x
    return np.array_equal(ref, x)


def op_invert(n):
    m = _data(n)[0] > 0.5
    ref = m.copy()
    _ = ~m
    return np.array_equal(ref, m)


def op_index(n):  # pattern of numpy/numpy#28681: x[~m] must not flip m
    x, _b = _data(n)
    m = x > 0.5
    ref = m.copy()
    _ = x[~m]
    return np.array_equal(ref, m)


def chain(x):
    return ((x * 2.0) + 1.0) + 3.0


CASES = {"m & b": op_and, "x + 1.0": op_add, "x * 2.0": op_mul, "-x": op_neg, "~m": op_invert, "x[~m]": op_index}


def check(n):
    return {name: "ok" if fn(n) else "CORRUPTED" for name, fn in CASES.items()}


def elision_active(n=3_000_000):
    x = np.ones(n, np.float64)
    tracemalloc.start()
    chain(x)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / x.nbytes


ops = sorted({i.opname for i in dis.get_instructions(op_add) if i.opname.startswith("LOAD_FAST")})
print(f"python {sys.version.split()[0]:8} numpy {np.__version__:7} load opcode: {','.join(ops)}")
for n in (10_000, 3_000_000):
    res = check(n)
    bad = [k for k, v in res.items() if v != "ok"]
    print(f"  n={n:>9} ({n * 4 / 1024:>6.0f} KiB float32): " + ("all ok" if not bad else "CORRUPTED: " + ", ".join(bad)))
print(f"  real temporaries reused (peak/array for ((x*2)+1)+3): {elision_active():.2f}  (~1 = elision on, ~2 = off)")
