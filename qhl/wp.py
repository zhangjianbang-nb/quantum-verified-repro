"""Weakest-precondition (wp) transformer for ``QProg``.

Backward predicate-transformer semantics from Figure S3 of arXiv:2611.09822
(Appendix A, p.18-19).  Given a postcondition ``Psi : Store -> O(d)``, ``wp(P,
Psi)`` computes the weakest assertion that must hold before ``P`` so that ``Psi``
holds afterwards.  The central exact-duality lemma (Lemma 4.14 of Feng & Ying,
formalised as ``expect_wp``) is

    E[Delta |= wp(c, Psi)]  =  E[([[c]](Delta)) |= Psi]

which immediately gives soundness and weakness of wp; both are exercised as
property tests in ``tests/test_core.py``.

Rules (Figure S3, wp column):

=========  =====================================================
command    wp(P, Psi)
=========  =====================================================
skip       Psi
abort      0
x := e     sigma |-> Psi(sigma[x -> e(sigma)])
qset       sigma |-> <0|Psi(sigma)|0> * I
apply U    sigma |-> U^dagger Psi(sigma) U
x:=meas M  sigma |-> sum_o M_o^dagger Psi(sigma[x -> o]) M_o
P1 ; P2    wp(P1, wp(P2, Psi))
qif b      wp(P1,Psi)|_b + wp(P2,Psi)|_{not b}   (pointwise branch)
qwhile b   sup_n Psi_n,  Psi_{n+1} = wp(P,Psi_n)|_b + Psi|_{not b}
=========  =====================================================

The while-rule is the supremum of an increasing chain of finite unrollings
(cq-assertions form an omega-CPO, not a lattice -- paper p.17-18).  We compute
it by iterating the unrolling recursion to a fixpoint, guarded by ``max_unroll``.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np

from .assertions import Assertion, identity_observable, zero_observable
from .language import (Apply, Assign, Measure, QIf, QProg, QSet, QWhile, Seq,
                       Abort, Skip)
from .states import Store

# Default bound on while-loop unrollings inside wp.  Programs verified in this
# repo terminate well within this; the bound only prevents divergence.
DEFAULT_MAX_UNROLL = 256


def _assign_store(store: Store, var: int, value: int) -> Store:
    lst = list(store)
    while len(lst) <= var:
        lst.append(0)
    lst[var] = value
    return tuple(lst)


def wp(program: QProg, post: Assertion, n_qubits: int,
       max_unroll: int = DEFAULT_MAX_UNROLL,
       probe_stores: Optional[Sequence[Store]] = None,
       sample_states: Optional[Sequence] = None) -> Assertion:
    """Return the weakest-precondition assertion ``wp(program, post)``.

    ``n_qubits`` fixes the quantum dimension used to build identity/zero
    observables.  ``probe_stores`` (optional) guides fixpoint detection for
    ``qwhile``: iteration stops early once the assertion stops changing on these
    stores, avoiding deep closure nesting for short loops.

    ``sample_states`` (optional) is the preferred fixpoint guide for ``qwhile``.
    The unrolling chain ``Psi_n`` is increasing, so its expectation over a sample
    of initial cq-states is monotone and converges; iteration stops once that
    expectation has been stable for two consecutive levels.  Because the finite
    unrolling is a lower bound on the true wp (``Psi_n <= sup_n Psi_n``), stopping
    on expectation stability is *sound* for discharging ``E[pre] <= E[wp]``: any
    inequality that holds for a finite unrolling holds for the supremum.  This
    avoids the premature-fixpoint failure of store-probing, which can fire while
    the wp is still trivially zero at the probed store but has not converged
    elsewhere (e.g. the exact-Grover loop, whose wp is 0 at ``()`` for the first
    two levels yet reaches 1.0 from level 2 on).
    """
    if isinstance(program, Skip):
        return post

    if isinstance(program, Abort):
        return lambda store: zero_observable(n_qubits)

    if isinstance(program, Assign):
        var, expr = program.var, program.expr

        def after_assign(store: Store) -> np.ndarray:
            return post(_assign_store(store, var, expr(store)))

        return after_assign

    if isinstance(program, QSet):
        # <0|Psi(sigma)|0> * I  -- the [0,0] entry times the identity.
        def after_reset(store: Store) -> np.ndarray:
            obs = post(store)
            scalar = float(np.real(obs[0, 0]))
            return scalar * np.eye(obs.shape[0], dtype=np.complex128)

        return after_reset

    if isinstance(program, Apply):
        u = program.unitary
        u_dag = u.conj().T

        def after_unitary(store: Store) -> np.ndarray:
            return u_dag @ post(store) @ u

        return after_unitary

    if isinstance(program, Measure):
        var, kraus = program.var, program.kraus
        kraus_dag = [m.conj().T for m in kraus]

        def after_measure(store: Store) -> np.ndarray:
            acc = np.zeros((1 << n_qubits, 1 << n_qubits), dtype=np.complex128)
            for o, m in enumerate(kraus):
                acc = acc + kraus_dag[o] @ post(_assign_store(store, var, o)) @ m
            return acc

        return after_measure

    if isinstance(program, Seq):
        inner = wp(program.second, post, n_qubits, max_unroll, probe_stores,
                   sample_states)
        return wp(program.first, inner, n_qubits, max_unroll, probe_stores,
                  sample_states)

    if isinstance(program, QIf):
        guard = program.guard
        left = wp(program.then_branch, post, n_qubits, max_unroll, probe_stores,
                  sample_states)
        right = wp(program.else_branch, post, n_qubits, max_unroll, probe_stores,
                   sample_states)

        def branch(store: Store) -> np.ndarray:
            return left(store) if guard(store) else right(store)

        return branch

    if isinstance(program, QWhile):
        return _wp_while(program.guard, program.body, post, n_qubits,
                         max_unroll, probe_stores, sample_states)

    raise TypeError(f"unknown QProg node: {program!r}")


def _wp_while(guard, body: QProg, post: Assertion, n_qubits: int,
              max_unroll: int,
              probe_stores: Optional[Sequence[Store]],
              sample_states: Optional[Sequence] = None) -> Assertion:
    """sup_n Psi_n via the unrolling recursion Psi_{n+1} = wp(P,Psi_n)|_b + Psi|_{not b}.

    Fixpoint detection, in order of preference:

    1. ``sample_states`` -- expectation-based convergence.  The chain is
       increasing, so ``E[Delta |= Psi_n]`` is monotone; stop once the max change
       across the sample has been < ``_EXP_TOL`` for two consecutive levels.  This
       is sound for discharging ``E[pre] <= E[wp]`` because a finite unrolling is a
       lower bound on the supremum, and it is robust to the wp being trivially
       zero at some stores while still converging at others.
    2. ``probe_stores`` -- pointwise agreement on a fixed set of stores.  Kept for
       backward compatibility, but note it can fire prematurely when the wp is
       equal at the probed stores yet not yet converged elsewhere.
    3. neither -- run the full ``max_unroll`` levels (no early exit).
    """
    zero = zero_observable(n_qubits)
    psi: Assertion = lambda store: zero.copy()

    probes = list(probe_stores) if probe_stores is not None else None
    samples = list(sample_states) if sample_states is not None else None
    use_exp = bool(samples)

    def equals_on_other(a: Assertion, b: Assertion) -> bool:
        if probes is None:
            return False
        for s in probes:
            if not np.allclose(a(s), b(s), atol=1e-10):
                return False
        return True

    # Tolerance on the *change* of the wp expectation between two unroll levels.
    _EXP_TOL = 1e-11
    stable = 0  # consecutive levels with (near-)zero expectation change

    for _ in range(max_unroll):
        body_wp = wp(body, psi, n_qubits, max_unroll, probes, samples)

        def unrolled(store: Store, _bwp=body_wp) -> np.ndarray:
            return _bwp(store) if guard(store) else post(store)

        if use_exp:
            change = max(abs(s.expect(unrolled) - s.expect(psi)) for s in samples)
            if change < _EXP_TOL:
                stable += 1
                if stable >= 2:
                    return unrolled
            else:
                stable = 0
        elif equals_on_other(unrolled, psi):
            return unrolled
        psi = unrolled

    return psi


def expect_wpEquality_holds(program: QProg, post: Assertion, n_qubits: int,
                            states, max_unroll: int = DEFAULT_MAX_UNROLL,
                            tol: float = 1e-8) -> bool:
    """Numerically check the exact-duality lemma on a list of CQStates.

    ``E[Delta |= wp(c, Psi)] == E[([[c]](Delta)) |= Psi]`` for every Delta in
    ``states``.  Used as a property test that wp and the forward semantics agree.
    """
    from .semantics import interp  # local import to avoid a cycle

    pre = wp(program, post, n_qubits, max_unroll)
    for delta in states:
        lhs = delta.expect(pre)
        rhs = interp(program, delta).expect(post)
        if abs(lhs - rhs) > tol:
            return False
    return True