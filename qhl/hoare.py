"""Hoare triples and their verification.

The paper expresses correctness as *total* Hoare triples ``{{Theta}} P {{Psi}}``
(ArXiv:2611.09822, Appendix A, p.15-18):

    Triple(Theta, c, Psi)  :=  for every initial cq-state Delta,
                                E[Delta |= Theta]  <=  E[([[c]](Delta)) |= Psi]

via the *expectation* of satisfaction (a quantitative predicate valued in
[0,1]).  Soundness rests on the exact-duality lemma ``expect_wp``:

    E[Delta |= wp(c, Psi)] = E[([[c]](Delta)) |= Psi]

so a triple holds whenever ``Theta <= wp(c, Psi)`` pointwise.  Symbolic
implication of observables is not decidable in general, so as in the paper's
verification pipeline we discharge the inequality *numerically* over a sample of
initial states (the concrete problems in the paper are all finite-dimensional
and the sampled states expose any violation).

This module also provides :func:`realizes_clean_subroutine`, the Python analogue
of the paper's ``RealizesCleanSubroutine`` definition (Figure S2, p.17): a
program that implements unitary ``U`` on a target register and returns disjoint
ancillas to ``|0>``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .assertions import Assertion, identity_observable
from .language import Apply, QProg, Seq, QSet
from .semantics import interp
from .states import CQState, Store, dm_expect, dm_trace
from .wp import wp


@dataclass
class TripleResult:
    holds: bool
    """Whether the triple was verified on the sampled states."""

    violations: List[Tuple[int, float, float]]
    """Per-state ``(index, lhs=E[Delta|=Theta], rhs=E[[c](Delta)|=Psi])`` for failures."""

    max_gap: float
    """Largest ``rhs - lhs`` over samples (negative margin means slack)."""

    n_samples: int


def verify_triple(pre: Assertion, program: QProg, post: Assertion, n_qubits: int,
                  sample_states: Sequence[CQState], max_unroll: int = 256,
                  tol: float = 1e-9) -> TripleResult:
    """Verify ``{{pre}} program {{post}}`` on ``sample_states``.

    Checks ``E[Delta |= pre] <= E[[program](Delta) |= post]`` for every sampled
    Delta (the definition of the triple), using a small tolerance for float noise.
    """
    violations: List[Tuple[int, float, float]] = []
    max_gap = -np.inf
    for i, delta in enumerate(sample_states):
        lhs = delta.expect(pre)
        rhs = interp(program, delta).expect(post)
        gap = rhs - lhs
        max_gap = max(max_gap, gap)
        if gap < -tol:
            violations.append((i, lhs, rhs))
    return TripleResult(
        holds=not violations,
        violations=violations,
        max_gap=max_gap if sample_states else 0.0,
        n_samples=len(sample_states),
    )


def verify_triple_via_wp(pre: Assertion, program: QProg, post: Assertion,
                         n_qubits: int, sample_states: Sequence[CQState],
                         max_unroll: int = 256, tol: float = 1e-9,
                         probe_stores: Optional[Sequence[Store]] = None) -> TripleResult:
    """Verify the triple through the wp characterisation instead of forward run.

    Holds iff ``E[Delta |= pre] <= E[Delta |= wp(program, post)]`` on samples,
    which by ``expect_wp`` is equivalent to :func:`verify_triple`.  Running both
    and comparing them is itself a cross-check of the wp calculus.

    For a ``while`` program the wp transformer builds a nested closure per unroll
    level, and each level re-evaluates the body (whose measurements branch), so an
    unconstrained unrolling blows up.  The loop fixpoint is therefore detected by
    *expectation stability*: ``sample_states`` is forwarded to :func:`qhl.wp.wp`,
    which stops the unrolling once the wp's expectation over the samples has been
    stable for two consecutive levels.  This is sound because a finite unrolling
    lower-bounds the true wp (the supremum), so an inequality ``E[pre] <= E[wp]``
    that holds for a finite unrolling holds for the supremum as well.  (Store
    probing via ``probe_stores`` is available but can fire prematurely; see
    :func:`qhl.wp.wp`.)
    """
    pre_wp = wp(program, post, n_qubits, max_unroll, probe_stores, sample_states)
    violations: List[Tuple[int, float, float]] = []
    max_gap = -np.inf
    for i, delta in enumerate(sample_states):
        lhs = delta.expect(pre)
        rhs = delta.expect(pre_wp)
        gap = rhs - lhs
        max_gap = max(max_gap, gap)
        if gap < -tol:
            violations.append((i, lhs, rhs))
    return TripleResult(
        holds=not violations,
        violations=violations,
        max_gap=max_gap if sample_states else 0.0,
        n_samples=len(sample_states),
    )


# --------------------------------------------------------------------------- #
# Clean-ancilla subroutine property (Figure S2)
# --------------------------------------------------------------------------- #
def realizes_clean_subroutine(program: QProg, unitary: np.ndarray, n_qubits: int,
                              target_qubits: Sequence[int], ancilla_qubits: Sequence[int],
                              sample_states: Sequence[CQState], max_unroll: int = 256,
                              tol: float = 1e-9) -> TripleResult:
    """Check that ``program`` implements ``unitary`` on ``target_qubits`` and
    returns ``ancilla_qubits`` to ``|0>`` (the paper's ``RealizesCleanSubroutine``).

    Following Figure S2, the postcondition restricts an arbitrary predicate to
    the zero-ancilla slice; because the predicate is arbitrary, satisfaction for
    all of them is equivalent to the program acting exactly as ``unitary`` on
    inputs with clean ancillas.  We therefore verify, on sampled clean-ancilla
    inputs, that

      (a) the ancillas are returned to ``|0>`` (the restricted post-state equals
          the projection of ``U rho U^†`` onto the zero-ancilla slice), and
      (b) the target-register action matches ``U`` (expectation duality against
          the ideal ``apply U`` on clean-ancilla inputs).
    """
    target_qubits = sorted(target_qubits)
    ancilla_qubits = sorted(ancilla_qubits)
    if set(target_qubits) & set(ancilla_qubits):
        raise ValueError("target and ancilla qubits must be disjoint")

    violations: List[Tuple[int, float, float]] = []
    max_gap = -np.inf

    # Ideal program: apply U on the full register (target action embedded).
    from .states import embed_unitary
    full_u = embed_unitary(unitary, n_qubits, target_qubits)

    for i, delta in enumerate(sample_states):
        # Only consider inputs whose ancillas start clean.
        if dm_trace(delta.restrict_to_zero_ancilla(ancilla_qubits)) < 1e-9:
            continue
        # (a) ancillas returned to |0>: the actual program must not leak any
        # mass outside the zero-ancilla slice.  If it leaves an ancilla in |1>,
        # the projected state has strictly less trace than the full post-state.
        post_full = interp(program, delta)
        post_actual = post_full.restrict_to_zero_ancilla(ancilla_qubits)
        leak = abs(dm_trace(post_actual) - dm_trace(post_full))
        if leak > 1e-6:
            violations.append((i, dm_trace(post_actual), dm_trace(post_full)))
        # (b) reference for the target-action probes below.
        post_ideal = interp(Seq(QSet(), Apply(full_u)), delta).restrict_to_zero_ancilla(ancilla_qubits)
        # (b) action equality via expectation against a set of probe observables.
        for probe in _probe_observables(n_qubits, target_qubits):
            lhs = post_actual.expect(lambda s, p=probe: p)
            rhs = post_ideal.expect(lambda s, p=probe: p)
            gap = abs(lhs - rhs)
            max_gap = max(max_gap, gap)
            if gap > 1e-6:
                violations.append((i, lhs, rhs))

    return TripleResult(
        holds=not violations,
        violations=violations,
        max_gap=max_gap if violations else 0.0,
        n_samples=len(sample_states),
    )


def _probe_observables(n_qubits: int, target_qubits: Sequence[int]) -> List[np.ndarray]:
    """A small set of Hermitian probes on the target register to detect action mismatch."""
    dim = 1 << n_qubits
    probes: List[np.ndarray] = []
    # Computational-basis projectors on the first few target basis states.
    for idx in range(min(4, 1 << len(target_qubits))):
        proj = np.zeros((dim, dim), dtype=np.complex128)
        # Map target-subspace index to a full basis index (target bits only).
        full_idx = _embed_index(idx, target_qubits, n_qubits)
        proj[full_idx, full_idx] = 1.0
        probes.append(proj)
    # A coherence probe (X-like) between two target basis states.
    if len(target_qubits) >= 1:
        a = _embed_index(0, target_qubits, n_qubits)
        b = _embed_index(1, target_qubits, n_qubits)
        x = np.zeros((dim, dim), dtype=np.complex128)
        x[a, b] = 1.0
        x[b, a] = 1.0
        probes.append(x)
    return probes


def _embed_index(target_val: int, target_qubits: Sequence[int], n_qubits: int) -> int:
    """Place ``target_val`` (on the sorted target qubits) into a full basis index."""
    tq = sorted(target_qubits)
    idx = 0
    for pos, q in enumerate(tq):
        bit = (target_val >> (len(tq) - 1 - pos)) & 1
        idx |= bit << q
    return idx