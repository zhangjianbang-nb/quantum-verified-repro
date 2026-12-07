"""Denotational semantics ``[[P]](Delta)`` of ``QProg``.

Direct implementation of the forward semantics table in Figure S3 of
arXiv:2611.09822 (Appendix A, p.19).  Each command maps a classical-quantum
state ``Delta`` to a (possibly new) ``Delta``:

===========  ==========================================================
command      semantics
===========  ==========================================================
skip         Delta
abort        0
x := e       sigma' |-> sum_{sigma : sigma[x->e(sigma)] = sigma'} Delta(sigma)
qset         sigma |-> Tr(Delta(sigma)) |0><0|
apply U      sigma |-> U Delta(sigma) U^dagger
x := measure M   sigma' |-> sum_o M_o [[x:=o]](Delta) M_o^dagger
P1 ; P2      [[P2]]([[P1]](Delta))
qif b        [[P1]](Delta|_b) + [[P2]](Delta|_{not b})
qwhile b     sum_{n>=0} W_n(Delta),  W_{n+1} = Delta|_{not b} + W_n([[P]](Delta|_b))
===========  ==========================================================

The while-loop is evaluated operationally (iterate the body on the active
branches, collect the branches whose guard has gone false); this is equivalent
to the supremum-of-unrollings definition and terminates exactly when the
denotational sum does.  A ``max_iter`` cap guards against genuine divergence,
whose residual mass shows up as a trace deficit (non-termination, paper p.16).
"""

from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from .language import (Apply, Assign, Measure, QIf, QProg, QSet, QWhile, Seq,
                       Abort, Skip)
from .states import CQState, Store, dm_trace, density_matrix, zero_state

# Default cap for while-loop unrollings during semantic evaluation.  Concrete
# algorithms in this repo terminate in far fewer steps; the cap only prevents a
# pathological non-terminating program from hanging the interpreter.
DEFAULT_MAX_ITER = 10000


def restrict(delta: CQState, guard: Callable[[Store], bool], keep_true: bool) -> CQState:
    """``Delta|_b`` (keep_true=True) or ``Delta|_{not b}`` (keep_true=False).

    Keeps exactly those branches whose store satisfies (or violates) the guard.
    """
    want = keep_true
    branches = [(s, rho) for s, rho in delta.branches if guard(s) == want]
    return CQState(delta.n_qubits, branches)


def _assign_store(store: Store, var: int, value: int) -> Store:
    lst = list(store)
    while len(lst) <= var:
        lst.append(0)
    lst[var] = value
    return tuple(lst)


def interp(program: QProg, delta: CQState, max_iter: int = DEFAULT_MAX_ITER) -> CQState:
    """Evaluate ``[[program]](delta)`` forward, returning the resulting CQState."""
    if isinstance(program, Skip):
        return delta

    if isinstance(program, Abort):
        # Zero state: all mass is lost (non-termination).
        return CQState(delta.n_qubits, [])

    if isinstance(program, Assign):
        # Group branches by the new store and sum their (sub-normalized) density
        # operators, exactly as the semantics table prescribes.
        grouped: dict[Store, np.ndarray] = {}
        order: List[Store] = []
        for s, rho in delta.branches:
            s2 = _assign_store(s, program.var, program.expr(s))
            if s2 not in grouped:
                grouped[s2] = np.zeros_like(rho)
                order.append(s2)
            grouped[s2] = grouped[s2] + rho
        return CQState(delta.n_qubits, [(s2, grouped[s2]) for s2 in order])

    if isinstance(program, QSet):
        return delta.reset()

    if isinstance(program, Apply):
        return delta.apply_unitary(program.unitary)

    if isinstance(program, Measure):
        # Each outcome branches the store; the quantum post-state is M_o rho M_o^†.
        return delta.measure_into(program.var, program.kraus)

    if isinstance(program, Seq):
        return interp(program.second, interp(program.first, delta, max_iter), max_iter)

    if isinstance(program, QIf):
        left = interp(program.then_branch, restrict(delta, program.guard, True), max_iter)
        right = interp(program.else_branch, restrict(delta, program.guard, False), max_iter)
        return _merge(left, right)

    if isinstance(program, QWhile):
        return _interp_while(program.guard, program.body, delta, max_iter)

    raise TypeError(f"unknown QProg node: {program!r}")


def _interp_while(guard: Callable[[Store], bool], body: QProg,
                  delta: CQState, max_iter: int) -> CQState:
    """Operational while-loop: run the body on active branches, collect exits."""
    result: List[Tuple[Store, np.ndarray]] = []
    current = delta
    for _ in range(max_iter):
        done = restrict(current, guard, False)      # guard false -> leave the loop
        active = restrict(current, guard, True)     # guard true  -> run the body
        result.extend(done.branches)
        if not active.branches:
            return CQState(delta.n_qubits, result)
        current = interp(body, active, max_iter)
    # Reached the iteration cap with active mass still looping: the residual
    # active mass is dropped (non-termination), reflected as a trace deficit.
    return CQState(delta.n_qubits, result)


def _merge(left: CQState, right: CQState) -> CQState:
    """Disjoint union of two CQStates (branching adds probability mass)."""
    if left.n_qubits != right.n_qubits:
        raise ValueError("cannot merge CQStates of differing quantum dimension")
    return CQState(left.n_qubits, list(left.branches) + list(right.branches))


def run(program: QProg, initial: CQState, max_iter: int = DEFAULT_MAX_ITER) -> CQState:
    """Convenience alias for :func:`interp` (forward execution of a program)."""
    return interp(program, initial, max_iter)