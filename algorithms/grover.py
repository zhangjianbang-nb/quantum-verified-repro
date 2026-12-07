"""Grover search as verified quantum programs (paper Sec. 2.1, Appendix E).

Re-implementation of the parallel Grover search machinery of
*"Discovering formally verified quantum programs with AI"*
(arXiv:2611.09822) on top of the :mod:`qhl` verification library:

* the reversible marking oracle ``O_S |b>|x> = |b ^ [x in S]>|x>`` (Eq. 4)
  built as an explicit ``(n+1)``-qubit unitary (target bit = qubit ``n``);
* the weak measurement of Eq. (6): with ``|chi_gamma> = cos(g)|0> - sin(g)|1>``
  and ``kappa = cos^2(2 g)``,

      M1 = sqrt(kappa) Pi_S            (click, outcome |chi_perp>, no false positives)
      M0 = (I - Pi_S) - sqrt(1-kappa) Pi_S   (no-click, damp + sign flip)

  which is a trace-preserving two-outcome instrument (M0^dag M0 + M1^dag M1 = I);
* the Fang-Heunen weakly measured loop (WG, Eq. 9) whose calibrated damping
  restores the marked weight to 1/2 after every no-click round, giving
  ``r_WG = 1/2 + 1/pi``;
* repeat-until-success Grover as a ``qwhile`` program (the paper's
  "exact / zero-error" requirement: terminate with probability 1 and output an
  index in ``S``);
* Hoare-triple / wp / oracle-cost verification of every program above.

Exact calibration of the weak measurement
-----------------------------------------
Starting from the halfway state ``(|S> + |S_perp>)/sqrt(2)`` (marked weight
1/2), a no-click round applies ``M0`` (marked amplitude damped by
``-sqrt(1-kappa)``) and then the zero-query diffusion ``D = 2|s><s| - I``.
The marked weight is restored to exactly 1/2 iff

    sqrt(1-kappa) = (cos 2t - sin 2t) / (cos 2t + sin 2t),   t = arcsin sqrt(k/N),

which expands to ``kappa = 8 t + O(t^2) ~ 8 sqrt(k/N)`` -- the paper's
calibration (Eq. 9 discussion).  With it the per-round click probability is
``kappa/2`` and the expected wait is ``2/kappa`` queries, i.e. ``(1/pi) D_std``
asymptotically.
"""

from __future__ import annotations

import os
import sys

# Allow running as a plain script (``python algorithms/grover.py``) as well as a
# package module: when imported directly, put the project root on sys.path so
# the absolute ``qhl`` imports resolve.
if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from qhl.assertions import constant_assertion, projector_observable
from qhl.hoare import verify_triple, verify_triple_via_wp
from qhl.language import (Apply, Measure, QIf, QProg, QSet, QWhile, Seq, seq,
                          oracle_phase_flip, apply_grover_diffusion)
from qhl.resources import (CostModel, costed_run, costed_run_consistent,
                           expected_cost, oracle_cost_model)
from qhl.semantics import interp, restrict
from qhl.states import (CQState, Store, basis_state, density_matrix, dm_trace,
                        embed_unitary, is_density_matrix, zero_state)
from qhl.wp import expect_wpEquality_holds, wp

# The wp calculus for ``qwhile`` builds deeply nested closure chains (one level
# per unrolling of the omega-CPO fixpoint).  Raise the recursion limit so long
# unrollings do not overflow the default 1000-frame stack during verification.
# NOTE: this is an *import side effect*: importing this module raises the
# process-wide recursion limit for the whole interpreter.  It is a deliberate,
# documented trade-off -- the qwhile wp verification needs the raised limit,
# and it is only ever raised, never lowered, so unrelated code that fit within
# the old 1000-frame stack is unaffected.  ``main()`` re-sets a lower limit
# for the self-test runs.
sys.setrecursionlimit(max(sys.getrecursionlimit(), 30000))


# --------------------------------------------------------------------------- #
# Grover geometry
# --------------------------------------------------------------------------- #
def theta_of(n_qubits: int, k: int) -> float:
    """Half-angle ``t = arcsin sqrt(k/N)`` of the search space (N = 2**n)."""
    n = 1 << n_qubits
    if not (1 <= k <= n):
        raise ValueError(f"k={k} out of range for N={n}")
    return float(np.arcsin(np.sqrt(k / n)))


def success_probability(j: int, n_qubits: int, k: int) -> float:
    """Success probability of ``j`` exact Grover iterations: ``sin^2((2j+1) t)``."""
    t = theta_of(n_qubits, k)
    return float(np.sin((2 * j + 1) * t) ** 2)


def optimal_iterations(n_qubits: int, k: int) -> int:
    """``j`` maximising ``sin^2((2j+1) t)`` (angle closest to pi/2)."""
    t = theta_of(n_qubits, k)
    j_real = (np.pi / 2 - t) / (2 * t)
    return max(0, int(round(j_real)))


def marked_states(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """Unit vectors of the marked basis states (columns of the marked block)."""
    dim = 1 << n_qubits
    cols = []
    for x in marked:
        if not (0 <= x < dim):
            raise ValueError(f"marked index {x} out of range")
        cols.append(basis_state(int(x), n_qubits))
    return np.stack(cols, axis=1) if cols else np.zeros((dim, 0), dtype=np.complex128)


def marked_state_vector(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """Normalised uniform superposition |S> over the marked set."""
    v = marked_states(marked, n_qubits).sum(axis=1) if len(marked) else None
    if v is None:
        raise ValueError("marked set is empty")
    return v / np.linalg.norm(v)


def unmarked_state_vector(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """Normalised uniform superposition |S_perp> over the complement of ``marked``."""
    dim = 1 << n_qubits
    mask = np.ones(dim, dtype=bool)
    for x in marked:
        mask[int(x)] = False
    v = np.zeros(dim, dtype=np.complex128)
    v[mask] = 1.0
    return v / np.linalg.norm(v)


def uniform_state(n_qubits: int) -> np.ndarray:
    return np.ones(1 << n_qubits, dtype=np.complex128) / np.sqrt(1 << n_qubits)


def hadamard_n(n_qubits: int) -> np.ndarray:
    """H^{otimes n} on an n-qubit register."""
    from qhl.gates import H
    u = np.array([[1.0 + 0j]])
    for _ in range(n_qubits):
        u = np.kron(u, H)
    return u


def half_grover_unitary(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """S-independent unitary rotating |psi0> exactly to the halfway state.

    Acts as a rotation by ``pi/4 - t`` in the plane spanned by ``|S>`` and
    ``|S_perp>`` (identity elsewhere), mapping the uniform superposition to
    ``(|S> + |S_perp>)/sqrt(2)`` -- the "standard Grover halfway to alpha* =
    pi/4" of the WG loop (cost ``j0 ~ (pi/8) sqrt(N/k) = (1/2) D_any_std``
    oracle queries if run as integer Grover iterations instead).
    """
    dim = 1 << n_qubits
    t = theta_of(n_qubits, len(marked))
    s_vec = marked_state_vector(marked, n_qubits)
    p_vec = unmarked_state_vector(marked, n_qubits)
    psi0 = uniform_state(n_qubits)
    psi_perp = np.cos(t) * s_vec - np.sin(t) * p_vec   # in-plane orthogonal
    # Target halfway state and its in-plane orthogonal partner.
    chi = (s_vec + p_vec) / np.sqrt(2.0)
    chi_perp = (s_vec - p_vec) / np.sqrt(2.0)
    # R = |chi><psi0| + |chi_perp><psi_perp| + (I - P_plane)
    r = np.outer(chi, psi0.conj()) + np.outer(chi_perp, psi_perp.conj())
    plane = np.outer(psi0, psi0.conj()) + np.outer(psi_perp, psi_perp.conj())
    r = r + (np.eye(dim, dtype=np.complex128) - plane)
    return r


# --------------------------------------------------------------------------- #
# Weak measurement (Eq. 6)
# --------------------------------------------------------------------------- #
def chi_gamma(gamma: float) -> np.ndarray:
    """|chi_gamma> = cos(gamma)|0> - sin(gamma)|1>."""
    return np.array([np.cos(gamma), -np.sin(gamma)], dtype=np.complex128)


def chi_gamma_perp(gamma: float) -> np.ndarray:
    """|chi_perp> = sin(gamma)|0> + cos(gamma)|1>."""
    return np.array([np.sin(gamma), np.cos(gamma)], dtype=np.complex128)


def kappa_of(gamma: float) -> float:
    return float(np.cos(2.0 * gamma) ** 2)


def weak_measurement_kraus(gamma: float, marked: Sequence[int],
                           n_qubits: int) -> Tuple[np.ndarray, np.ndarray]:
    """The Eq. (6) Kraus pair ``(M0, M1)`` acting on the index register.

    ``M1 = sqrt(kappa) Pi_S`` (click) and ``M0 = (I - Pi_S) - sqrt(1-kappa) Pi_S``
    (no-click).  ``M0^dag M0 + M1^dag M1 = I`` exactly, so this is a valid
    trace-preserving measurement instrument.
    """
    dim = 1 << n_qubits
    pi_s = projector_observable(list(marked), n_qubits)
    kap = kappa_of(gamma)
    m1 = np.sqrt(kap) * pi_s
    m0 = (np.eye(dim, dtype=np.complex128) - pi_s) - np.sqrt(1.0 - kap) * pi_s
    return m0, m1


def exact_calibrated_gamma(n_qubits: int, k: int) -> float:
    """Weak-measurement angle restoring the marked weight to exactly 1/2.

    Solves ``sqrt(1-kappa) = (cos 2t - sin 2t)/(cos 2t + sin 2t)`` with
    ``t = arcsin sqrt(k/N)``; equivalently ``kappa = 1 - w^2`` for w above.
    Valid only when ``k/N < sin^2(pi/8) ~ 0.146`` (weak-measurement regime);
    otherwise raises ``ValueError`` (the leading-order ``kappa ~ 8 sqrt(k/N)``
    fallback should be used instead).
    """
    t = theta_of(n_qubits, k)
    c, s = np.cos(2 * t), np.sin(2 * t)
    w = (c - s) / (c + s)
    if not (0.0 < w < 1.0):
        raise ValueError(
            f"exact calibration invalid for k/N={k/(1<<n_qubits):.4f} "
            f"(w={w:.4f} outside (0,1)); use paper_kappa fallback")
    kappa = 1.0 - w * w
    gamma = 0.5 * float(np.arccos(np.sqrt(kappa)))
    return gamma


def paper_kappa(n_qubits: int, k: int) -> float:
    """The paper's leading-order calibration ``kappa ~ 8 sqrt(k/N)``."""
    return 8.0 * np.sqrt(k / (1 << n_qubits))


# --------------------------------------------------------------------------- #
# Explicit (n+1)-qubit oracle model (Eq. 4/5, Fig. S6)
# --------------------------------------------------------------------------- #
def oracle_full(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """``O_S`` on ``n_qubits + 1`` qubits: target bit = qubit ``n`` (MSB).

    ``O_S |b>|x> = |b ^ [x in S]>|x>``; basis index ``o = x + b * 2**n`` with
    the little-endian convention (qubit ``i`` = bit ``2**i``).
    """
    dim = 1 << (n_qubits + 1)
    half = 1 << n_qubits
    marked_set = {int(x) for x in marked}
    u = np.zeros((dim, dim), dtype=np.complex128)
    for o in range(dim):
        b = o >> n_qubits
        x = o & (half - 1)
        b2 = b ^ (1 if x in marked_set else 0)
        u[b2 * half + x, o] = 1.0
    return u


def ancilla_rotation(gamma: float) -> np.ndarray:
    """Single-qubit rotation ``R`` with ``R|0> = |chi_gamma>`` (and ``R|1> = |chi_perp>``)."""
    c, s = np.cos(gamma), np.sin(gamma)
    return np.array([[c, s], [-s, c]], dtype=np.complex128)


def ancilla_measurement_kraus(gamma: float, n_qubits: int) -> Tuple[np.ndarray, np.ndarray]:
    """Projective measurement of the ancilla (qubit ``n``) in ``{|chi>, |chi_perp>}``.

    Returns ``(P_chi, P_perp)`` as full ``(n+1)``-qubit matrices (index register
    untouched).  Outcome 0 = no-click (ancilla -> ``|chi>``), 1 = click.
    Layout ``o = b*2**n + x`` matches ``np.kron(ancilla_op, index_op)``.
    """
    half = 1 << n_qubits
    chi, chi_p = chi_gamma(gamma), chi_gamma_perp(gamma)
    proj_chi = np.outer(chi, chi.conj())
    proj_perp = np.outer(chi_p, chi_p.conj())
    p_chi = np.kron(proj_chi, np.eye(half, dtype=np.complex128))
    p_perp = np.kron(proj_perp, np.eye(half, dtype=np.complex128))
    return p_chi, p_perp


def extraction_kraus(gamma: float, marked: Sequence[int], n_qubits: int) -> Tuple[np.ndarray, ...]:
    """Post-click readout: measure the index register, ancilla projected to ``|chi_perp>``.

    ``M_x = (|x><x| _index) (x) (|chi_perp><chi_perp| _anc)`` arranged for the
    ``o = b*2**n + x`` index layout (ancilla = most significant factor).
    """
    half = 1 << n_qubits
    chi_p = chi_gamma_perp(gamma)
    proj_perp = np.outer(chi_p, chi_p.conj())
    out = []
    for x in range(half):
        diag_x = np.zeros((half, half), dtype=np.complex128)
        diag_x[x, x] = 1.0
        out.append(np.kron(proj_perp, diag_x))
    return tuple(out)


def diffusion_full(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """Grover diffusion on the index register, identity on the ancilla (qubit n)."""
    d_idx = apply_grover_diffusion(n_qubits, marked)
    # o = b*2**n + x layout -> diffusion is the outer factor on the index side.
    return np.kron(np.eye(2, dtype=np.complex128), d_idx)


# --------------------------------------------------------------------------- #
# WG weakly measured loop as QProg (explicit model)
# --------------------------------------------------------------------------- #
def wg_loop_program(gamma: float, marked: Sequence[int], n_qubits: int) -> QProg:
    """The WG loop *without* the initial ancilla preparation (see ``wg_program``).

    Body per round (1 oracle query):
      ``apply O_S`` ; ``x0 := meas {|chi>,|chi_perp>}`` ;
      ``qif x0==1 then x1 := meas index else apply D``.
    The loop guard keeps iterating while the last outcome was not a click.
    On exit the index register is supported on ``S`` (ancilla in ``|chi_perp>``).
    """
    o_full = oracle_full(marked, n_qubits)
    p_chi, p_perp = ancilla_measurement_kraus(gamma, n_qubits)
    d_full = diffusion_full(marked, n_qubits)
    ext = extraction_kraus(gamma, marked, n_qubits)

    body: QProg = seq(
        Apply(o_full),
        Measure(0, (p_chi, p_perp)),
        QIf(lambda s: len(s) > 0 and s[0] == 1,
            Measure(1, ext),          # click: read out the marked index
            Apply(d_full)),           # no-click: zero-query diffusion restores pi/4
    )
    guard = lambda s: len(s) == 0 or s[0] != 1   # loop until a click is recorded
    return QWhile(guard, body)


def wg_program(gamma: float, marked: Sequence[int], n_qubits: int) -> QProg:
    """Full WG Find-Any program: prepare ancilla, then the weak loop.

    Find-Any contract (paper Sec. E.1): terminate with probability 1 and output
    an index ``x in S``.  Verified below via the Hoare triple
    ``{{I}} wg_program {{Pi_S (x) P_perp (ancilla)}}``.
    """
    r_anc = embed_unitary(ancilla_rotation(gamma), n_qubits + 1, [n_qubits])
    return seq(Apply(r_anc), wg_loop_program(gamma, marked, n_qubits))


def wg_post_observable(gamma: float, marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """Postcondition: index in ``S`` AND ancilla in ``|chi_perp>`` (satisfaction 1 on output).

    Layout ``o = b*2**n + x`` -> ``kron(proj_perp_anc, diag_S_idx)``.
    """
    half = 1 << n_qubits
    marked_set = {int(x) for x in marked}
    diag_s = np.zeros((half, half), dtype=np.complex128)
    for x in marked_set:
        diag_s[x, x] = 1.0
    chi_p = chi_gamma_perp(gamma)
    proj_perp = np.outer(chi_p, chi_p.conj())
    return np.kron(proj_perp, diag_s)


# --------------------------------------------------------------------------- #
# WG fast simulation kernel (index register only; identical query statistics)
# --------------------------------------------------------------------------- #
@dataclass
class WGSimResult:
    n_qubits: int
    k: int
    gamma: float
    kappa: float
    j0: int                      # integer halfway Grover iterations
    expected_depth: float        # E[query depth] = j0 + E[weak-check rounds]
    expected_rounds: float       # E[rounds to click] (geometric, 2/kappa exact)
    p_click: float               # per-round click probability
    r_empirical: float           # expected_depth / D_any_std
    r_theory: float              # (j0 + 2/kappa) / D_any_std
    converged: bool
    weight_trace: List[float] = field(default_factory=list)  # marked weight per round


def d_any_std(n_qubits: int, m: int, k: int) -> float:
    """Reference scale ``D_any_std(N,m,k) = (pi/4) sqrt(N/(m k))`` (Eq. 7)."""
    n = 1 << n_qubits
    return float(np.pi / 4.0 * np.sqrt(n / (m * k)))


def wg_simulate(n_qubits: int, marked: Sequence[int],
                gamma: Optional[float] = None,
                use_paper_kappa: bool = False,
                max_rounds: int = 200000,
                mass_tol: float = 1e-13) -> WGSimResult:
    """Simulate the WG loop on the index register and measure E[query depth].

    Memory-efficient (O(N) not O(N^2)): the phase oracle is diagonal and the
    diffusion ``D = 2|s><s| - I`` is rank-one, so every round is a vector op.
    Scales to N = 2**20 on one 4090 CPU core.

    Per round: weak check (1 query) -- click ends the loop; no-click applies
    ``M0`` (diagonal: 1 off S, ``-sqrt(1-kappa)`` on S) then ``D``.  With the
    exact calibration the marked weight returns to 1/2 every round, so the
    round count is geometric with ``p = kappa/2``.

    E[query depth] = j0 (halfway Grover iterations, 1 query each) +
    sum_{u>=0} P(still looping after u no-click rounds).
    """
    k = len(marked)
    dim = 1 << n_qubits
    marked_set = {int(x) for x in marked}
    if gamma is None:
        # The paper's leading-order calibration kappa ~ 8 sqrt(k/N) can exceed
        # 1 for dense marked sets (k/N large); it is then silently clamped to
        # 0.999999 so that gamma stays well-defined (arccos(1) = 0 would give
        # a degenerate, no-op weak measurement).  The clamp only binds outside
        # the weak-measurement regime; the effective kappa is reported back in
        # WGSimResult.kappa so the clamped value is never hidden.
        if use_paper_kappa:
            kap = min(paper_kappa(n_qubits, k), 0.999999)
            gamma = 0.5 * float(np.arccos(np.sqrt(kap)))
        else:
            try:
                gamma = exact_calibrated_gamma(n_qubits, k)
            except ValueError:
                kap = min(paper_kappa(n_qubits, k), 0.999999)
                gamma = 0.5 * float(np.arccos(np.sqrt(kap)))
    kap = kappa_of(gamma)
    sqrt_1mk = float(np.sqrt(1.0 - kap))

    # diagonal oracle sign vector: -1 on S, +1 off S
    oracle_sign = np.ones(dim, dtype=np.float64)
    oracle_sign[sorted(marked_set)] = -1.0
    # diagonal of M0 = (I - Pi_S) - sqrt(1-kappa) Pi_S
    m0_diag = np.ones(dim, dtype=np.float64)
    m0_diag[sorted(marked_set)] = -sqrt_1mk
    # uniform diffusion vector |s>
    s_vec = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.float64)
    marked_mask = np.zeros(dim, dtype=bool)
    marked_mask[sorted(marked_set)] = True

    def grover_iter(psi: np.ndarray) -> np.ndarray:
        o_psi = oracle_sign * psi                 # diagonal oracle
        coef = np.dot(s_vec, o_psi)               # <s|O|psi>  (s real)
        return 2.0 * coef * s_vec - o_psi         # D O psi

    # halfway Grover: integer iterations j0 (each = 1 oracle query + diffusion)
    t = theta_of(n_qubits, k)
    j0 = max(0, int(round((np.pi / 4 - t) / (2 * t))))
    psi = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.complex128)
    for _ in range(j0):
        psi = grover_iter(psi)
    psi = psi / np.linalg.norm(psi)

    weight_trace: List[float] = []
    survival = 1.0
    e_rounds_emp = 0.0
    converged = False
    for _ in range(max_rounds):
        w_marked = float(np.real(np.sum(np.abs(psi[marked_mask]) ** 2)))
        weight_trace.append(w_marked)
        nc = m0_diag * psi                        # M0 psi (diagonal)
        p_surv = float(np.real(np.vdot(nc, nc)))  # P(no-click | reached round)
        e_rounds_emp += survival                  # E[rounds] = sum_u P(reach u)
        survival *= p_surv
        if survival < mass_tol:
            converged = True
            break
        nc = nc / np.sqrt(p_surv)
        coef = np.dot(s_vec, nc)                  # <s|nc>
        psi = 2.0 * coef * s_vec - nc             # D nc
    # renormalise for numerical hygiene
    psi = psi / np.linalg.norm(psi)

    p_click = kap / 2.0
    e_rounds_geo = 1.0 / p_click
    expected_depth = j0 + e_rounds_emp
    r_emp = expected_depth / d_any_std(n_qubits, 1, k)
    r_th = (j0 + e_rounds_geo) / d_any_std(n_qubits, 1, k)
    return WGSimResult(
        n_qubits=n_qubits, k=k, gamma=gamma, kappa=kap, j0=j0,
        expected_depth=expected_depth, expected_rounds=e_rounds_emp,
        p_click=p_click, r_empirical=r_emp, r_theory=r_th,
        converged=converged, weight_trace=weight_trace[:20],
    )


# --------------------------------------------------------------------------- #
# Repeat-until-success (standard) Grover as QProg
# --------------------------------------------------------------------------- #
def full_basis_kraus(n_qubits: int) -> Tuple[np.ndarray, ...]:
    """Projective computational-basis measurement: outcome ``o`` = basis index."""
    dim = 1 << n_qubits
    return tuple(np.diag(np.eye(dim)[i]).astype(np.complex128) for i in range(dim))


def grover_iteration_unitary(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """One Grover iteration ``G = D O`` (oracle first, then diffusion)."""
    o = oracle_phase_flip(list(marked), n_qubits)
    d = apply_grover_diffusion(n_qubits, list(marked))
    return d @ o


def grover_rus(n_qubits: int, marked: Sequence[int], j: int,
               max_rounds: Optional[int] = None) -> QProg:
    """Repeat-until-success Grover: ``qwhile not found loop { qset; H^n; (O D)^j; meas }``.

    Each round costs ``j`` oracle queries (the diffusion is S-independent and
    free).  The oracle and the diffusion are applied as *separate* ``apply``
    commands so the paper's oracle cost model charges exactly the queries (a
    fused ``G = D O`` matrix would be invisible to it).  Terminates with
    probability 1; on exit the quantum register holds a marked basis state and
    ``store[0]`` is that index.
    """
    marked_set = {int(x) for x in marked}
    h = hadamard_n(n_qubits)
    o = oracle_phase_flip(list(marked), n_qubits)
    d = apply_grover_diffusion(n_qubits, list(marked))
    kraus = full_basis_kraus(n_qubits)
    body_ops: List[QProg] = [QSet(), Apply(h)]
    for _ in range(j):
        body_ops += [Apply(o), Apply(d)]
    body_ops += [Measure(0, kraus)]
    body = seq(*body_ops)
    guard = lambda s: len(s) == 0 or s[0] not in marked_set
    return QWhile(guard, body)


def grover_post(marked: Sequence[int], n_qubits: int):
    """Postcondition observable: projector onto the marked subspace."""
    return constant_assertion(projector_observable(list(marked), n_qubits))


# --------------------------------------------------------------------------- #
# Oracle cost model for the explicit (n+1)-qubit WG program
# --------------------------------------------------------------------------- #
def wg_oracle_cost_model(gamma: float, marked: Sequence[int], n_qubits: int) -> CostModel:
    return oracle_cost_model(oracle_full(marked, n_qubits), query_cost=1.0)


# --------------------------------------------------------------------------- #
# Verification suites
# --------------------------------------------------------------------------- #
def verify_grover_exact(n_qubits: int, marked: Sequence[int], j: Optional[int] = None) -> Dict[str, bool]:
    """Verify the exact-case Grover program: Hoare triple (forward + wp), duality, cost."""
    if j is None:
        j = optimal_iterations(n_qubits, len(marked))
    prog = grover_rus(n_qubits, marked, j)
    n = 1 << n_qubits
    delta0 = CQState.pure(uniform_state(n_qubits), n_qubits)
    pre = constant_assertion(np.eye(n, dtype=np.complex128))
    post = grover_post(marked, n_qubits)
    o = oracle_phase_flip(list(marked), n_qubits)
    d = apply_grover_diffusion(n_qubits, list(marked))

    out: Dict[str, bool] = {}
    # Forward Hoare triple: E[pre] <= E[post-run].  For exact j the loop runs one
    # round with success probability 1, so the inequality is tight (gap ~ 0).
    res = verify_triple(pre, prog, post, n_qubits, [delta0], max_unroll=64)
    out["triple_forward"] = res.holds
    # wp-based verification (must agree with the forward run).  The loop fixpoint
    # is detected by expectation stability over the sample states (see
    # qhl.wp._wp_while), so the unrolling stops as soon as the wp converges
    # instead of building 256 nested closures.
    res_wp = verify_triple_via_wp(pre, prog, post, n_qubits, [delta0],
                                  max_unroll=256)
    out["triple_via_wp_agrees"] = (res_wp.holds == res.holds)
    # expect-wp duality on one full round of the loop body.
    body_one = seq(QSet(), Apply(hadamard_n(n_qubits)),
                   *[op for _ in range(j) for op in (Apply(o), Apply(d))],
                   Measure(0, full_basis_kraus(n_qubits)))
    out["wp_duality_body"] = expect_wpEquality_holds(body_one, post, n_qubits,
                                                     [delta0], max_unroll=64)
    # Oracle cost: j separate oracle applications = j queries (diffusion free).
    cm = oracle_cost_model(o)
    iter_prog = seq(*([Apply(o), Apply(d)] * j))
    cost = expected_cost(iter_prog, delta0, cm)
    out["oracle_cost_j"] = bool(np.allclose(cost, float(j), atol=1e-9))
    # Costed run must not perturb semantics.
    out["cost_consistency"] = costed_run_consistent(prog, delta0, CostModel(),
                                                    max_iter=1000)
    # Termination: final trace == 1 (probability-1 termination) for exact cases.
    final = interp(prog, delta0, max_iter=1000)
    out["terminates_trace_1"] = bool(np.allclose(final.total_trace(), 1.0, atol=1e-9))
    return out


def verify_wg_explicit(n_qubits: int, marked: Sequence[int],
                       gamma: Optional[float] = None) -> Dict[str, object]:
    """Verify the explicit (n+1)-qubit WG program on a small register.

    Checks: Kraus instrument identity, Hoare triple {{I}} wg {{Pi_S x P_perp}},
    wp agreement, oracle-query cost against the geometric expectation, and
    semantic consistency of the costed run.
    """
    n1 = n_qubits + 1
    dim = 1 << n1
    k = len(marked)
    if gamma is None:
        # Default to the paper's leading-order calibration (clipped into the
        # weak regime); exact weight-restoring calibration may be invalid for
        # dense marked sets and is not needed for the correctness checks.
        kap = min(paper_kappa(n_qubits, k), 0.99)
        gamma = 0.5 * float(np.arccos(np.sqrt(kap)))
    prog = wg_program(gamma, marked, n_qubits)
    # sample: uniform superposition on the index register, ancilla |0>.
    # layout o = b*2**n + x  ->  kron(|0>_anc, uniform_idx) puts uniform in b=0 block.
    psi0 = np.kron(np.array([1.0, 0.0]), uniform_state(n_qubits))
    delta0 = CQState.pure(psi0, n1)

    pre = constant_assertion(np.eye(dim, dtype=np.complex128))
    post_obs = wg_post_observable(gamma, marked, n_qubits)
    post = constant_assertion(post_obs)

    out: Dict[str, object] = {}
    # Kraus instrument identity on the index register.
    m0, m1 = weak_measurement_kraus(gamma, marked, n_qubits)
    instrument = m0.conj().T @ m0 + m1.conj().T @ m1
    out["kraus_instrument_is_I"] = bool(np.allclose(instrument, np.eye(1 << n_qubits), atol=1e-12))
    # Hoare triple (forward).
    res = verify_triple(pre, prog, post, n1, [delta0], max_unroll=64)
    out["triple_forward_holds"] = res.holds
    out["triple_forward_max_gap"] = float(res.max_gap)
    # wp agreement; the loop fixpoint is detected by expectation stability over
    # the sample state (qhl.wp._wp_while), so the WG unrolling stops once the wp
    # converges rather than building 256 nested closures.
    res_wp = verify_triple_via_wp(pre, prog, post, n1, [delta0], max_unroll=256)
    out["triple_via_wp_agrees"] = (res_wp.holds == res.holds)
    # Oracle cost vs an independent index-register Kraus simulation.  The loop
    # starts from the uniform superposition (marked weight k/N, not 1/2), so the
    # asymptotic geometric value 2/kappa does not apply; instead the QHL cost
    # semantics must match a direct survival-mass simulation of the same loop.
    cm = wg_oracle_cost_model(gamma, marked, n_qubits)
    cost = expected_cost(prog, delta0, cm, max_iter=100000)
    m0_idx, _ = weak_measurement_kraus(gamma, marked, n_qubits)
    d_idx = apply_grover_diffusion(n_qubits, list(marked))
    psi = uniform_state(n_qubits)
    mass = 1.0
    cost_sim = 0.0
    for _ in range(100000):
        cost_sim += mass
        nc = m0_idx @ psi
        p_surv = float(np.real(np.vdot(nc, nc)))
        mass *= p_surv
        if mass < 1e-13:
            break
        psi = d_idx @ (nc / np.sqrt(p_surv))
    out["oracle_cost_matches_sim"] = bool(np.allclose(cost, cost_sim, rtol=1e-6, atol=1e-6))
    out["oracle_cost_value"] = float(cost)
    out["oracle_cost_sim"] = float(cost_sim)
    out["geometric_2_over_kappa"] = float(2.0 / kappa_of(gamma))
    # Costed run consistency.
    out["cost_consistency"] = costed_run_consistent(prog, delta0, cm, max_iter=100000)
    # Final state: supported on marked indices with ancilla in |chi_perp>.
    final = interp(prog, delta0, max_iter=100000)
    out["final_support_on_marked"] = bool(
        np.allclose(final.expect(lambda s: post_obs), final.total_trace(), atol=1e-9))
    out["final_trace"] = float(final.total_trace())
    return out


def main() -> int:
    """Self-test: run the verification suites on small registers."""
    sys.setrecursionlimit(20000)
    np.set_printoptions(precision=6, suppress=True)
    ok = True

    print("[grover] exact cases (N=4 k=1 j=1 ; N=8 k=2 j=1):")
    for n, marked, j in [(2, [2], 1), (3, [1, 5], 1)]:
        checks = verify_grover_exact(n, marked, j)
        for name, passed in checks.items():
            print(f"  {'PASS' if passed else 'FAIL'}  N={1<<n} k={len(marked)} j={j}  {name}")
            ok &= bool(passed)

    print("[grover] WG explicit program (N=4, k=1 and k=2):")
    for marked in ([2], [1, 2]):
        checks = verify_wg_explicit(2, marked)
        for name, val in checks.items():
            if isinstance(val, bool):
                print(f"  {'PASS' if val else 'FAIL'}  k={len(marked)}  {name}")
                ok &= val
            else:
                print(f"  INFO  k={len(marked)}  {name} = {val}")

    print("[grover] WG calibration (exact vs paper kappa ~ 8 sqrt(k/N)):")
    for n, k in [(6, 1), (8, 1), (10, 1), (8, 2), (8, 4), (10, 8)]:
        g = exact_calibrated_gamma(n, k)
        kap = kappa_of(g)
        kap_paper = paper_kappa(n, k)
        print(f"  N=2^{n} k={k}: kappa_exact={kap:.6f}  kappa_paper={kap_paper:.6f}  "
              f"ratio={kap/kap_paper:.4f}")
    # dense marked sets leave the weak regime: exact calibration is invalid there
    try:
        exact_calibrated_gamma(2, 1)
        print("  NOTE  N=4 k=1 unexpectedly admitted an exact calibration")
    except ValueError:
        print("  N=4 k=1: exact calibration invalid (k/N=0.25 > sin^2(pi/8)); "
              "paper kappa fallback used  [as expected]")

    print("[grover] WG simulation (expected depth vs reference scale, converging to r_WG):")
    for n in [6, 8, 10, 12, 14, 16]:
        r = wg_simulate(n, [0])
        print(f"  N=2^{n:>2} k=1: j0={r.j0:>4} E[rounds]={r.expected_rounds:>8.2f} "
              f"E[depth]={r.expected_depth:>8.2f} D_std={d_any_std(n,1,1):>8.2f} "
              f"r_emp={r.r_empirical:.4f}  (r_WG={0.5+1/np.pi:.4f})")

    print()
    print("ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())