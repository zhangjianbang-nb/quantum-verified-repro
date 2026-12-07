"""Classical-quantum assertions and the expectation-of-satisfaction.

Re-implementation of the assertion layer of the Lean QHL library
(arXiv:2611.09822, Appendix A, p.16-18).

* ``Observable(d) = O(d) = { M in L(d) : 0 <= M <= I }`` -- unit-interval
  observables, the *quantum predicates* of Feng & Ying's quantum Hoare logic.
* ``CQAssertion(State, d) = State -> O(d)`` -- an assertion assigns an
  observable to each classical store.
* Expectation of satisfaction (Eq. 1)::

      E[Delta |= Theta] = sum_sigma tr(Theta(sigma) Delta(sigma))  in [0, 1]

Because observables form only an ``omega-CPO`` (not a complete lattice) under
the Löwner order, the paper implements the wp-calculus from scratch rather than
reusing generic verification-condition generators; the same design choice is
reflected here by treating assertions as plain store-indexed observables.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .states import CQState, Store, _hermitian_part

# An assertion is a function store -> observable (numpy array, 0 <= M <= I).
Assertion = Callable[[Store], np.ndarray]


def identity_observable(n_qubits: int) -> np.ndarray:
    return np.eye(1 << n_qubits, dtype=np.complex128)


def zero_observable(n_qubits: int) -> np.ndarray:
    return np.zeros((1 << n_qubits, 1 << n_qubits), dtype=np.complex128)


def projector_observable(subspace_indices: np.ndarray, n_qubits: int) -> np.ndarray:
    """Orthogonal projector onto the span of the given basis indices."""
    dim = 1 << n_qubits
    proj = np.zeros((dim, dim), dtype=np.complex128)
    for i in subspace_indices:
        proj[int(i), int(i)] = 1.0
    return proj


def is_observable(m: np.ndarray, tol: float = 1e-8) -> bool:
    """Check 0 <= M <= I (Löwner order), i.e. eigenvalues in [0 - tol, 1 + tol]."""
    m = _hermitian_part(np.asarray(m, dtype=np.complex128))
    ev = np.linalg.eigvalsh(m)
    return bool(ev.min() >= -tol and ev.max() <= 1.0 + tol)


def constant_assertion(obs: np.ndarray) -> Assertion:
    """An assertion independent of the classical store."""
    return lambda store: obs


def assertion_on_stores(mapping: Dict[Store, np.ndarray], n_qubits: int,
                        default: Optional[np.ndarray] = None) -> Assertion:
    """Build an assertion from a finite store->observable map.

    Stores not in ``mapping`` fall back to ``default`` (identity if None).
    """
    if default is None:
        default = identity_observable(n_qubits)

    def look(store: Store) -> np.ndarray:
        return mapping.get(tuple(store), default)

    return look


def meet(a: Assertion, b: Assertion) -> Assertion:
    """Pointwise Löwner meet is *not* available in general (no lattice); we keep
    the pointwise *sum capped at I* only when both are diagonal and comparable.
    Provided for constructing conjunctions of diagonal (classical-like)
    assertions, where the meet is the pointwise minimum matrix."""
    def combined(store: Store) -> np.ndarray:
        ma, mb = _hermitian_part(a(store)), _hermitian_part(b(store))
        # For commuting diagonal observables the meet is the elementwise min.
        if np.allclose(ma, np.diag(np.diag(ma))) and np.allclose(mb, np.diag(np.diag(mb))):
            return np.diag(np.minimum(np.diag(ma).real, np.diag(mb).real)).astype(np.complex128)
        raise NotImplementedError(
            "meet of non-commuting observables is not defined (O(d) is not a lattice)"
        )

    return combined


def expect(state: CQState, assertion: Assertion) -> float:
    """``E[Delta |= Theta]`` -- delegates to :meth:`CQState.expect` (Eq. 1)."""
    return state.expect(assertion)


def implies(pre: Assertion, post: Assertion, states: List[CQState],
            tol: float = 1e-9) -> bool:
    """Numerically check the pointwise Löwner order ``pre(store) <= post(store)``.

    An assertion evaluates to a Hermitian operator ``Theta(store)``.  Here we
    verify, on a sample of CQ states, that ``post(store) - pre(store)`` is
    positive semidefinite for every sampled store -- the operator (Löwner) form
    of ``pre <= post``.  This is a sound one-sided numerical test: ``diff`` is a
    difference of Hermitian operators (hence Hermitian), so ``eigvalsh`` is a
    valid spectrum computation and ``diff >= 0`` is exactly the asserted order.
    Full symbolic implication ``Theta <= wp(c, Psi)`` is undecidable in general;
    this checks the operator inequality on representative states.
    """
    for s in states:
        # The order is pointwise in the store, so every distinct branch store is
        # a separate check point; the branch density operator is not needed for
        # an operator (Löwner) inequality.
        for store, _ in s.branches:
            ma = _hermitian_part(pre(store))
            mb = _hermitian_part(post(store))
            diff = mb - ma
            ev = np.linalg.eigvalsh(diff)
            scale = max(1.0, float(np.abs(ev).max()))
            if ev.min() < -tol * scale:
                return False
    return True