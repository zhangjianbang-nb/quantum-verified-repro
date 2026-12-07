"""Quick targeted check: the exact-Grover and WG via-wp agreement that previously
failed due to the premature wp fixpoint.  Times each suite so a hang is obvious.
"""
from __future__ import annotations
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.grover import verify_grover_exact, verify_wg_explicit

t = time.time()
r = verify_grover_exact(2, [2], 1)
print(f"[{time.time()-t:6.1f}s] exact N=4 k=1 j=1:")
for k, v in r.items():
    print(f"    {'PASS' if v else 'FAIL'}  {k}")

t = time.time()
r = verify_grover_exact(3, [1, 5], 1)
print(f"[{time.time()-t:6.1f}s] exact N=8 k=2 j=1:")
for k, v in r.items():
    print(f"    {'PASS' if v else 'FAIL'}  {k}")

for marked in ([2], [1, 2]):
    t = time.time()
    r = verify_wg_explicit(2, marked)
    print(f"[{time.time()-t:6.1f}s] WG N=4 k={len(marked)}:")
    for k, v in r.items():
        if isinstance(v, bool):
            print(f"    {'PASS' if v else 'FAIL'}  {k}")
        else:
            print(f"    INFO  {k} = {v}")
print("QUICK_DONE")