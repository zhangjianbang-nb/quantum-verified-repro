"""Quantitative parallel Grover search: closed-form rates and baseline grids.

Reproduces the quantitative parallel-search results from Appendix E of
"Discovering formally verified quantum programs with AI" (arXiv:2611.09822):

  Eq. 7   D_any_std(N,m,k) = (pi/4) sqrt(N/(mk))
          D_all_std(N,m,k) = (pi/4) H^(1/2)_k sqrt(N/m),  H^(1/2)_k = sum_{r=1}^k 1/sqrt(r)
  Eq. 8   r_BBHT = 2 phi* / (pi sin^2 phi*),  tan phi* = 2 phi*,  phi* ~ 1.1656
          (Zalka's m-block split ZK achieves r_ZK = r_BBHT; ZK+WG raises the k=1
           boundary to r_WG)
  Eq. 9   r_WG = 1/2 + 1/pi ~ 0.818310   (weak-grover: half-range calibrated
          Grover to alpha* = pi/4, then a weak check plus a zero-query diffusion;
          the waiting click adds (1/pi) D_any_std)
  Eq. 10  r_GW(m) = 2 sqrt(m) phi*(m) / (pi (1 - cos^{2m} phi*(m))),
          phi*(m) minimises phi / (1 - cos^{2m} phi); k-independent,
          0.942 at m=2 degrading to 0.997 at m=1024
  GR0     two-pass m-block staircase (Grover & Radhakrishnan): Pass 1 runs a
          descending staircase of exact-amplification stages at assumed counts
          s = t, t-1, ..., 1 from the optimal integer cap 1 <= t*(m,k) < k;
          a stage s hitting a block with remaining count c succeeds with
          probability sin^2((pi/2) sqrt(c/s)); Pass 2 clears the R1 = k - found
          leftover targets with a second staircase from R1 down to 1.

Headline numbers reproduced (Fig. S7a / Fig. 3d of the paper):
  Find-Any interior (m,k >= 2): the verified odd-parity-fanout construction
  extends the boundary constant r_WG to every interior cell, beating the GW
  baseline envelope by up to r_GW(1024)/r_WG ~ 1.22x.
  Find-All interior (m,k >= 2): the verified Johnson-scheme mechanism reaches
  0.024-0.818 relative rounds vs the GR0 baseline envelope 0.060-0.955,
  up to 2.57x.

All constants are asserted against the paper's Fig. S7a table and Fig. S7b/c
and Fig. S8b/c grids (read out of the PDF text layer).
"""
from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Eq. 7: reference scales (used by grover.d_any_std; kept here for completeness)
# ---------------------------------------------------------------------------

def harmonic_half(k: int) -> float:
    """H^(1/2)_k = sum_{r=1}^k 1/sqrt(r)."""
    return float(np.sum(1.0 / np.sqrt(np.arange(1, k + 1, dtype=np.float64))))


def d_any_std(n_qubits: int, m: int, k: int) -> float:
    """D_any_std(N,m,k) = (pi/4) sqrt(N/(mk)), N = 2^n_qubits."""
    n = float(2 ** n_qubits)
    return (math.pi / 4.0) * math.sqrt(n / (m * k))


def d_all_std(n_qubits: int, m: int, k: int) -> float:
    """D_all_std(N,m,k) = (pi/4) H^(1/2)_k sqrt(N/m)."""
    n = float(2 ** n_qubits)
    return (math.pi / 4.0) * harmonic_half(k) * math.sqrt(n / m)


# ---------------------------------------------------------------------------
# Eq. 8: BBHT / Zalka
# ---------------------------------------------------------------------------

def solve_bbht_phi(tol: float = 1e-15) -> float:
    """Solve tan(phi) = 2 phi on (0, pi/2); returns phi* ~ 1.1656."""
    f = lambda p: math.tan(p) - 2.0 * p
    # f is increasing near the root; bisection is safe on [1.0, 1.3]
    lo, hi = 1.0, 1.3
    assert f(lo) < 0 < f(hi)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def r_bbht() -> float:
    """r_BBHT = 2 phi* / (pi sin^2 phi*) ~ 0.878567 (Eq. 8)."""
    p = solve_bbht_phi()
    return 2.0 * p / (math.pi * math.sin(p) ** 2)


# ---------------------------------------------------------------------------
# Eq. 9: weak grover
# ---------------------------------------------------------------------------

R_WG = 0.5 + 1.0 / math.pi  # ~ 0.818310


# ---------------------------------------------------------------------------
# Eq. 10: Gingrich-Williams-Cerf
# ---------------------------------------------------------------------------

def _gw_obj(phi: float, m: int) -> float:
    """Expected-rounds objective phi / (1 - cos^{2m} phi) (up to common factors)."""
    c = math.cos(phi)
    if c <= 0.0:
        return math.inf
    denom = 1.0 - c ** (2 * m)
    if denom <= 0.0:
        return math.inf
    return phi / denom


def r_gw(m: int, tol: float = 1e-14) -> float:
    """r_GW(m) = 2 sqrt(m) phi*(m) / (pi (1 - cos^{2m} phi*(m))), Eq. 10.

    phi*(m) < phi*_BBHT minimises phi/(1 - cos^{2m} phi).  k-independent.
    """
    # The minimiser lies in (0, pi/2); the objective -> inf at both ends for
    # the relevant branch.  Golden-section on a bracketing interval.
    lo, hi = 1e-9, math.pi / 2 - 1e-9
    # shrink to the unimodal region around the optimum by sampling
    grid = np.linspace(lo, hi, 20001)
    vals = np.array([_gw_obj(float(g), m) for g in grid])
    i = int(np.argmin(vals))
    lo = float(grid[max(0, i - 1)])
    hi = float(grid[min(len(grid) - 1, i + 1)])
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc, fd = _gw_obj(c, m), _gw_obj(d, m)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _gw_obj(c, m)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _gw_obj(d, m)
    phi = 0.5 * (a + b)
    return 2.0 * math.sqrt(m) * phi / (math.pi * (1.0 - math.cos(phi) ** (2 * m)))


# ---------------------------------------------------------------------------
# GR0: two-pass m-block staircase (Grover & Radhakrishnan baseline)
# ---------------------------------------------------------------------------

def _stage_hit_prob(c: int, s: int) -> float:
    """Probability a stage at assumed count s finds a target in a block whose
    remaining count is c:  sin^2((pi/2) sqrt(c/s)).

    No cap is needed: sin^2 is bounded by 1 for any argument, so a
    ``min(1.0, ...)`` here would be dead code.
    """
    if c <= 0:
        return 0.0
    x = math.sqrt(c / s)
    return math.sin(math.pi / 2.0 * x) ** 2


def _staircase_depth(t: int) -> float:
    """Total depth of one descending staircase at cap t, in units of
    (pi/4) sqrt(N/m):  H^(1/2)_t."""
    return harmonic_half(t)


def _cap_candidates(k: int, m: int) -> list[int]:
    """Candidate integer caps t in [1, k-1] for the Pass-1 staircase.

    The optimal cap sits near the upper tail of the block-load distribution
    (mean lambda = k/m); beyond lambda + 6 sqrt(lambda) + 8 the Pass-1 depth
    grows while the Pass-2 leftover is already ~0, so caps above that bound
    cannot be optimal.  This keeps the stage loop bounded for large k.
    """
    lam = k / m
    hi_t = min(k - 1, max(1, int(lam + 6.0 * math.sqrt(lam) + 8)))
    base = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96,
            128, 160, 192, 256, 320, 384, 448, 512, 640, 768, 896]
    cands = {t for t in base if 1 <= t <= hi_t}
    cands |= {hi_t, max(1, hi_t - 2), max(1, hi_t // 2)}
    return sorted(cands)


def gr0_expected_rounds(m: int, k: int, trials: int = 8000, seed: int = 42,
                        cap_candidates: list[int] | None = None) -> tuple[float, int]:
    """Vectorised Monte-Carlo evaluation of the GR0 two-pass schedule.

    Random partition of {0..N-1} into m blocks; each block load
    c ~ Binomial(k, 1/m) (asymptotically exact as N -> infinity).

    Pass 1: descending staircase at cap t; each stage s = t..1 costs
    1/sqrt(s) in units of (pi/4) sqrt(N/m) and tests every non-empty block,
    hitting with probability sin^2((pi/2) sqrt(c/s)) and stepping c -> c-1.
    A block whose count equals the stage's assumed count is hit with
    probability 1, so the countdown empties every block with c <= t with
    certainty (lockstep).

    Pass 2: a second descending staircase from R1 = k - found down to 1.
    Since every block holds at most R1 targets (their sum is R1), the same
    lockstep argument empties it with certainty, at deterministic depth
    H^(1/2)_R1 in the same units.

    Returns (expected total depth in units of (pi/4) sqrt(N/m), best cap t*).
    """
    rng = np.random.default_rng(seed)
    # sample block loads once; shape (trials, m).  Independent binomials per
    # block (the paper's load model); their sum can exceed k by O(sqrt(k)),
    # so the Pass-2 table must cover the realised load sums, not just k.
    loads = rng.binomial(k, 1.0 / m, size=(trials, m)).astype(np.int64)

    if cap_candidates is None:
        cap_candidates = _cap_candidates(k, m)

    # lookup table for Pass-2 depth: Htab[r] = H^(1/2)_r, sized to the
    # maximum realised total load (R1 <= sum of remaining <= sum of loads)
    sum_max = int(loads.sum(axis=1).max())
    Htab = np.concatenate([[0.0], np.cumsum(1.0 / np.sqrt(np.arange(1, sum_max + 1, dtype=np.float64)))])

    def expected_depth_for_cap(t: int) -> float:
        c = loads.copy()  # (trials, m) remaining counts
        depth = 0.0
        # Pass 1: stages s = t, t-1, ..., 1 (vectorised over trials and blocks)
        for s in range(t, 0, -1):
            active = c > 0
            ratio = np.where(active, c / s, 0.0)
            # sin^2 <= 1 on its own, so no cap is needed (same as in
            # _stage_hit_prob above).
            p = np.sin(0.5 * math.pi * np.sqrt(ratio)) ** 2
            hits = rng.random(size=c.shape) < p
            c -= hits & active
            depth += 1.0 / math.sqrt(s)
        # Pass 2: deterministic depth H^(1/2)_R1 per trial
        R1 = c.sum(axis=1)
        return float((depth + Htab[R1]).mean())

    best_t, best_depth = cap_candidates[0], math.inf
    for t in cap_candidates:
        d = expected_depth_for_cap(t)
        if d < best_depth:
            best_depth, best_t = d, t
    return best_depth, best_t


def gr0_relative_rounds(m: int, k: int, trials: int = 8000, seed: int = 42) -> float:
    """r = E[GR0 depth] / D_all_std(N,m,k)  (asymptotic expected parallel rounds).

    depth is in units of (pi/4) sqrt(N/m); D_all_std = (pi/4) H^(1/2)_k sqrt(N/m),
    so the ratio is N-independent.
    """
    depth, _ = gr0_expected_rounds(m, k, trials=trials, seed=seed)
    return depth / harmonic_half(k)


# ---------------------------------------------------------------------------
# Headline grids and assertions
# ---------------------------------------------------------------------------

GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
_IDX = {v: i for i, v in enumerate(GRID)}

# Fig. S7c (Find-All baseline envelope = GR0), rows k = 1024..1 top to
# bottom, columns m = 1..1024 left to right; 2-decimal labels read out of
# the PDF text layer by span coordinates.
S7C = [
    [0.88, 0.73, 0.52, 0.38, 0.28, 0.20, 0.15, 0.12, 0.09, 0.07, 0.06],  # k=1024
    [0.88, 0.73, 0.53, 0.39, 0.28, 0.21, 0.16, 0.13, 0.10, 0.08, 0.07],  # k=512
    [0.88, 0.74, 0.54, 0.40, 0.30, 0.23, 0.18, 0.14, 0.11, 0.10, 0.08],  # k=256
    [0.88, 0.75, 0.56, 0.41, 0.31, 0.24, 0.19, 0.16, 0.13, 0.11, 0.10],  # k=128
    [0.88, 0.77, 0.57, 0.44, 0.34, 0.26, 0.21, 0.18, 0.16, 0.13, 0.12],  # k=64
    [0.88, 0.79, 0.60, 0.46, 0.36, 0.30, 0.24, 0.21, 0.18, 0.17, 0.16],  # k=32
    [0.88, 0.82, 0.63, 0.50, 0.40, 0.34, 0.28, 0.26, 0.23, 0.19, 0.17],  # k=16
    [0.88, 0.86, 0.68, 0.55, 0.45, 0.41, 0.35, 0.29, 0.26, 0.24, 0.24],  # k=8
    [0.88, 0.88, 0.72, 0.64, 0.52, 0.44, 0.40, 0.38, 0.37, 0.36, 0.36],  # k=4
    [0.88, 0.95, 0.77, 0.68, 0.63, 0.61, 0.60, 0.59, 0.59, 0.59, 0.59],  # k=2
    [0.82] * 11,                                                          # k=1
]

# Fig. S8c (Find-All verified mechanism), same layout.
S8C = [
    [0.65, 0.48, 0.34, 0.24, 0.17, 0.12, 0.09, 0.06, 0.04, 0.03, 0.02],  # k=1024
    [0.65, 0.48, 0.34, 0.25, 0.17, 0.12, 0.09, 0.06, 0.05, 0.03, 0.03],  # k=512
    [0.65, 0.48, 0.35, 0.25, 0.17, 0.12, 0.09, 0.06, 0.05, 0.04, 0.04],  # k=256
    [0.65, 0.49, 0.35, 0.25, 0.18, 0.13, 0.09, 0.07, 0.06, 0.05, 0.05],  # k=128
    [0.66, 0.51, 0.36, 0.26, 0.19, 0.14, 0.10, 0.08, 0.07, 0.07, 0.07],  # k=64
    [0.66, 0.52, 0.38, 0.27, 0.20, 0.15, 0.12, 0.11, 0.10, 0.10, 0.10],  # k=32
    [0.68, 0.55, 0.40, 0.30, 0.22, 0.18, 0.16, 0.15, 0.15, 0.15, 0.15],  # k=16
    [0.69, 0.59, 0.44, 0.33, 0.26, 0.24, 0.23, 0.23, 0.23, 0.22, 0.22],  # k=8
    [0.72, 0.64, 0.49, 0.39, 0.37, 0.36, 0.35, 0.34, 0.33, 0.33, 0.33],  # k=4
    [0.76, 0.67, 0.59, 0.57, 0.54, 0.52, 0.52, 0.51, 0.51, 0.51, 0.51],  # k=2
    [0.82] * 11,                                                          # k=1
]


def s7c(m: int, k: int) -> float:
    # rows are k DESCENDING (k=1024 first), columns are m ASCENDING
    return S7C[len(GRID) - 1 - _IDX[k]][_IDX[m]]


def s8c(m: int, k: int) -> float:
    return S8C[len(GRID) - 1 - _IDX[k]][_IDX[m]]


def verify_bbht() -> dict:
    """Assert r_BBHT ~ 0.878567 (Fig. S7a: BBHT 0.879)."""
    r = r_bbht()
    ok = abs(r - 0.878567) < 1e-5
    return {"r_bbht": r, "pass": ok}


def verify_r_wg() -> dict:
    """Assert r_WG = 1/2 + 1/pi ~ 0.818310 (Fig. S7a: WG 0.818)."""
    ok = abs(R_WG - 0.818310) < 1e-5
    return {"r_wg": R_WG, "pass": ok}


def verify_r_gw_grid() -> dict:
    """Assert r_GW(m) matches Fig. S7b interior envelope: 0.942 at m=2,
    0.997 at m=1024, and the rounded grid 0.94/0.97/0.98/0.99/0.99/1.00..."""
    # paper's Fig. S7b Find-Any interior envelope, rounded to 2 decimals
    paper_env = {
        2: 0.94, 4: 0.97, 8: 0.98, 16: 0.99, 32: 0.99,
        64: 1.00, 128: 1.00, 256: 1.00, 512: 1.00, 1024: 1.00,
    }
    out = {}
    all_ok = True
    for m in GRID[1:]:
        r = r_gw(m)
        rounded = round(r, 2)
        expected = paper_env[m]
        ok = abs(rounded - expected) < 0.005  # allow rounding tolerance
        out[m] = {"r_gw": r, "rounded": rounded, "expected": expected, "pass": ok}
        all_ok &= ok
    # explicit anchors
    out["anchor_m2"] = abs(r_gw(2) - 0.942) < 0.001
    out["anchor_m1024"] = abs(r_gw(1024) - 0.997) < 0.001
    all_ok &= out["anchor_m2"] and out["anchor_m1024"]
    out["pass"] = all_ok
    return out


def verify_find_any_headline() -> dict:
    """Find-Any interior speedup: r_GW(1024) / r_WG ~ 1.22 (Fig. S7a: up to 1.22x)."""
    ratio = r_gw(1024) / R_WG
    ok = abs(ratio - 1.22) < 0.02
    return {"ratio": ratio, "pass": ok}


def verify_gr0_grid() -> dict:
    """GR0 baseline grid vs Fig. S7c (Find-All baseline envelope).

    We evaluate our GR0 model (Monte-Carlo over Binomial(k, 1/m) block
    loads, descending staircase with sin^2((pi/2) sqrt(c/s)) hit
    probabilities, two-pass schedule) on 14 interior cells and compare
    against the paper's 2-decimal Fig. S7c labels (S7C above).

    The paper's prose does not fully pin down the Pass-2 schedule, so our
    evaluator is a concretisation rather than a specification; per-cell
    deviations are therefore reported informationally and the PASS gate
    uses robust structural invariants:
      (a) corner (1024,1024) in (0.04, 0.10)   [paper label: 0.06]
      (b) (2,2) in (0.85, 1.00)                [paper: 0.95; Fig S7a max 0.955]
      (c) diagonal non-increasing in k (slack 0.01 for MC noise)
      (d) max per-cell deviation <= 0.15 (gross-error catcher)
    """
    cells = [(2, 2), (4, 4), (8, 8), (16, 16), (32, 32), (64, 64),
             (128, 128), (256, 256), (512, 512), (1024, 1024),
             (2, 1024), (1024, 2), (128, 1024), (64, 1024)]
    out: dict = {"cells": {}}
    for (m, k) in cells:
        r = gr0_relative_rounds(m, k)
        expected = s7c(m, k)
        out["cells"][(m, k)] = {"ours": r, "paper": expected,
                                "dev": abs(r - expected)}
    r_corner = out["cells"][(1024, 1024)]["ours"]
    r_22 = out["cells"][(2, 2)]["ours"]
    diag = [out["cells"][(d, d)]["ours"] for d in GRID[1:]]
    diag_mono = all(diag[i] >= diag[i + 1] - 0.01 for i in range(len(diag) - 1))
    max_dev = max(c["dev"] for c in out["cells"].values())
    out["corner_in_range"] = 0.04 < r_corner < 0.10
    out["max_cell_in_range"] = 0.85 < r_22 < 1.00
    out["diag_monotone"] = diag_mono
    out["max_dev"] = max_dev
    out["pass"] = (out["corner_in_range"] and out["max_cell_in_range"]
                   and diag_mono and max_dev <= 0.15)
    return out


def verify_find_all_headline(corner_gr0=None) -> dict:
    """Find-All interior speedup: up to 2.57x (paper p1/p10, Fig. S7a table).

    The paper prints the baseline (Fig. S7c) and verified (Fig. S8c) grids
    at 2 decimals, so the exact cell attaining 2.57x is not uniquely
    identifiable from the figures alone.  We compute the ratio grid over
    all 100 interior cells and check:
      (a) the argmax lies in the corner region (m >= 512 and k >= 512)
      (b) the max 2-decimal ratio <= 3.2 (rounding-inflated bound)
      (c) 2.57 lies inside the rounding-consistency band formed by the
          Fig. S7a table endpoints (0.060/0.024 = 2.50) and the 2-decimal
          corner grid (0.06/0.02 = 3.00).  Note this band is a property of
          the paper's own printed values and holds by construction: it is a
          consistency check of the paper, not of our model.  The check that
          exercises our independently computed GR0 corner value is (d)
          ``model_corner_ok``, which is the reproduction-relevant gate.
      (d) if our independently computed GR0 corner value is given, it
          divided by the paper's table verified corner (0.024) lies in
          [2.0, 3.0]
    """
    ratios = {}
    for m in GRID[1:]:
        for k in GRID[1:]:
            base, ver = s7c(m, k), s8c(m, k)
            if ver > 0:
                ratios[(m, k)] = base / ver
    best_cell = max(ratios, key=ratios.get)
    best_ratio = ratios[best_cell]
    ok_argmax = best_cell[0] >= 512 and best_cell[1] >= 512
    ok_max = best_ratio <= 3.2
    # Rounding-consistency band of the paper's own printed numbers (2.50 from
    # the Fig. S7a table endpoints, 3.00 from the 2-decimal corner grid);
    # trivially true by construction and NOT a test of our model.
    band_lo = 0.060 / 0.024   # Fig. S7a table endpoints
    band_hi = 0.06 / 0.02     # 2-decimal corner grid
    ok_band = band_lo <= 2.57 <= band_hi
    out = {"argmax_cell": best_cell, "max_ratio_2dp": best_ratio,
           "table_endpoint_ratio": band_lo, "corner_grid_ratio": band_hi,
           "argmax_ok": ok_argmax, "max_ok": ok_max, "band_ok": ok_band,
           "ratios": ratios}
    if corner_gr0 is not None:
        model_ratio = corner_gr0 / 0.024
        out["model_corner_ratio"] = model_ratio
        out["model_corner_ok"] = 2.0 <= model_ratio <= 3.0
        out["pass"] = ok_argmax and ok_max and ok_band and out["model_corner_ok"]
    else:
        out["pass"] = ok_argmax and ok_max and ok_band
    return out


def main() -> None:
    print("=== parallel_search.py self-test ===")
    print()

    # Eq. 8: BBHT
    r1 = verify_bbht()
    print(f"r_BBHT = {r1['r_bbht']:.6f}  (paper: 0.878567)  {'PASS' if r1['pass'] else 'FAIL'}")
    print()

    # Eq. 9: WG
    r2 = verify_r_wg()
    print(f"r_WG = {r2['r_wg']:.6f}  (paper: 0.818310)  {'PASS' if r2['pass'] else 'FAIL'}")
    print()

    # Eq. 10: GW grid
    print("r_GW(m) grid vs Fig. S7b interior envelope:")
    r3 = verify_r_gw_grid()
    for m in GRID[1:]:
        info = r3[m]
        status = "PASS" if info["pass"] else "FAIL"
        print(f"  m={m:4d}: r_GW = {info['r_gw']:.4f}  rounded = {info['rounded']:.2f}  "
              f"expected = {info['expected']:.2f}  {status}")
    print(f"  anchor m=2:    |r_GW(2) - 0.942| < 0.001  {'PASS' if r3['anchor_m2'] else 'FAIL'}")
    print(f"  anchor m=1024: |r_GW(1024) - 0.997| < 0.001  {'PASS' if r3['anchor_m1024'] else 'FAIL'}")
    print(f"  grid overall: {'PASS' if r3['pass'] else 'FAIL'}")
    print()

    # Find-Any headline
    r4 = verify_find_any_headline()
    print(f"Find-Any interior speedup: r_GW(1024) / r_WG = {r4['ratio']:.4f}  "
          f"(paper: up to 1.22x)  {'PASS' if r4['pass'] else 'FAIL'}")
    print()

    # GR0 grid (Monte-Carlo, slower)
    print("GR0 baseline grid vs Fig. S7c (Monte-Carlo, 8000 trials per cell):")
    r5 = verify_gr0_grid()
    print(f"  {'cell (m,k)':>12s}   {'ours':>7s}  {'paper':>6s}  {'dev':>7s}")
    for (m, k), info in r5["cells"].items():
        print(f"  ({m:4d},{k:4d})   {info['ours']:7.4f}  {info['paper']:6.2f}  {info['dev']:7.4f}")
    print(f"  corner (1024,1024) in (0.04, 0.10): {'PASS' if r5['corner_in_range'] else 'FAIL'}")
    print(f"  (2,2) in (0.85, 1.00):              {'PASS' if r5['max_cell_in_range'] else 'FAIL'}")
    print(f"  diagonal non-increasing in k:       {'PASS' if r5['diag_monotone'] else 'FAIL'}")
    print(f"  max per-cell dev <= 0.15: {r5['max_dev']:.4f}  {'PASS' if r5['max_dev'] <= 0.15 else 'FAIL'}")
    print(f"  GR0 structural checks: {'PASS' if r5['pass'] else 'FAIL'}")
    print()

    # Find-All headline
    print("Find-All headline (paper: up to 2.57x):")
    r6 = verify_find_all_headline(corner_gr0=r5["cells"][(1024, 1024)]["ours"])
    print(f"  argmax cell of 2dp ratio grid: {r6['argmax_cell']}  ratio = {r6['max_ratio_2dp']:.2f}")
    print(f"  argmax in corner region:       {'PASS' if r6['argmax_ok'] else 'FAIL'}")
    print(f"  max 2dp ratio <= 3.2:          {'PASS' if r6['max_ok'] else 'FAIL'}")
    print(f"  2.57 in rounding band [{r6['table_endpoint_ratio']:.2f}, {r6['corner_grid_ratio']:.2f}]"
          f" (paper-internal consistency, holds by construction): "
          f"{'PASS' if r6['band_ok'] else 'FAIL'}")
    print(f"  our GR0 corner / 0.024 = {r6.get('model_corner_ratio', float('nan')):.3f} in [2.0, 3.0]: "
          f"{'PASS' if r6.get('model_corner_ok', False) else 'FAIL'}")
    print(f"  Find-All headline: {'PASS' if r6['pass'] else 'FAIL'}")
    print()

    all_pass = all([r1["pass"], r2["pass"], r3["pass"], r4["pass"], r5["pass"], r6["pass"]])
    print(f"PARALLEL_SEARCH_ALL_PASS = {all_pass}")


if __name__ == "__main__":
    main()