"""Focused diagnostic for the near-y=1 region of the arcsin approximation.

Dumps, for intervals close to 1 and for the worst-error grid point, the interval
bounds, fitted coefficients, the grid points the *fit* used, the grid points the
*eval* assigns, and the per-point error -- to expose any fit/eval mismatch.
"""
import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from algorithms.arcsin import (
    build_intervals,
    fit_piecewise_quadratic,
    eval_piecewise,
    grid_points,
    FRAC_BITS,
    EPS_SPEC,
)

los, his, A, B, C = fit_piecewise_quadratic()
ys = grid_points()
ay = np.abs(ys)
z = eval_piecewise(los, his, A, B, C, ay)
err = np.abs(z - np.arcsin(ay))

STEP = 2.0 ** -FRAC_BITS
print(f"max_err={err.max():.4e} at y={ay[np.argmax(err)]:.12f}")
print()

# --- detail for the single worst point ---
j_worst = int(np.argmax(err))
y = ay[j_worst]
idx = int(np.searchsorted(los, y, side="right") - 1)
idx = max(0, min(idx, len(A) - 1))
lo, hi = los[idx], his[idx]
w = hi - lo
t = (y - lo) / w
r_quad = A[idx] + B[idx] * t + C[idx] * t * t
r_true = math.asin(min(y, 1.0)) - y
print("=== worst point ===")
print(f"y={y!r}  grid_index={round(y*2**FRAC_BITS)}")
print(f"interval idx={idx}  lo={lo!r} hi={hi!r} width={w!r}")
print(f"A={A[idx]!r} B={B[idx]!r} C={C[idx]!r}")
print(f"t={t!r}  r_quad={r_quad!r}  r_true={r_true!r}  diff={r_quad-r_true!r}")
print(f"z={y+r_quad!r}  asin(y)={math.asin(min(y,1.0))!r}  err={abs((y+r_quad)-math.asin(min(y,1.0))):.4e}")
# what did the FIT use for this interval?
j_lo = max(0, int(math.ceil(lo * 2 ** FRAC_BITS - 0.5)))
j_hi = min(2 ** FRAC_BITS, int(math.floor(hi * 2 ** FRAC_BITS + 0.5)))
print(f"fit j_lo={j_lo} j_hi={j_hi}  (grid pts in fit: {j_hi-j_lo+1})")
print()

# --- dump intervals 300..340 and the grid points assigned to each ---
print("=== intervals 300..345: bounds, coeffs, fit-point count, eval points, errors ===")
ys_pos = np.arange(0, 2 ** FRAC_BITS + 1, dtype=np.int64).astype(np.float64) / (2.0 ** FRAC_BITS)
for i in range(300, 346):
    lo, hi = los[i], his[i]
    j_lo = max(0, int(math.ceil(lo * 2 ** FRAC_BITS - 0.5)))
    j_hi = min(2 ** FRAC_BITS, int(math.floor(hi * 2 ** FRAC_BITS + 0.5)))
    n_fit = j_hi - j_lo + 1 if j_hi >= j_lo else 0
    # grid points the eval assigns to this interval
    m = (ay >= lo) & (ay < hi)
    n_eval = int(m.sum())
    emax = float(err[m].max()) if n_eval else 0.0
    flag = "  <-- worst" if emax > 1e-4 else ""
    print(
        f"i={i:3d} lo={lo:.10f} w={hi-lo:.3e} nfit={n_fit:3d} nev={n_eval:3d} "
        f"A={A[i]: .6f} B={B[i]: .6f} C={C[i]: .6f} emax={emax:.3e}{flag}"
    )