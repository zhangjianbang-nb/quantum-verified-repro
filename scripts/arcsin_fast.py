"""Fast arcsin checks: classical spec fit + interval-tension disclosure +
direct permutation arithmetic.

Skips the heavy density-matrix library checks (those run in the full self-test).
Used to validate the spec fit, the 440-vs-660 disclosure, and the
compute/add/uncompute wiring quickly.
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.arcsin import (
    verify_classical_spec,
    verify_paper_interval_tension,
    direct_arithmetic_check,
)

t = time.time()
r1 = verify_classical_spec()
print(f"[{time.time()-t:6.1f}s] classical spec done")
print()

t = time.time()
rt = verify_paper_interval_tension()
print(f"[{time.time()-t:6.1f}s] interval tension done")
print()

t = time.time()
r2 = direct_arithmetic_check()
print(f"[{time.time()-t:6.1f}s] direct arithmetic done")
print()

print(f"FAST classical_pass={r1['pass']} tension_pass={rt['pass']} direct_pass={r2['pass']}")
print("FAST_DONE")