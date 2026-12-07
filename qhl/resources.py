"""Resource counting: cost models and ``expectedCost`` (Eq. 3 of the paper).

The paper counts resources *semantically*: a cost model ``w`` assigns a weight to
each command, and ``expectedCost(w, P, Delta)`` is the expected total weight of
running program ``P`` on classical-quantum state ``Delta``, computed by structural
recursion (arXiv:2611.09822, Appendix A, Eq. 3):

* ``skip``, ``x := e``, ``qset``            cost 0 (classical / free)
* ``apply U``                               ``w(U)``  (e.g. 1 for an oracle call)
* ``x := measure M``                        ``w(M)``
* ``P1 ; P2``                               ``cost(P1) + cost(P2)``
* ``qif b then P1 else P2``                 mass-weighted sum over the two arms
* ``qwhile b loop P``                       expected number of iterations times the
  per-iteration cost (repeat-until-success loops included)

The central use in this repo is the **oracle-query cost model** for Grover-style
search (paper Appendix E): every oracle application is charged ``1``, everything
else ``0``, so ``expectedCost`` returns the expected number of oracle queries --
the quantum query-complexity measure the paper optimises.

A command's weight is charged against the probability mass (trace) of the state
it acts on, so branching and early loop exit are weighted correctly.  The
implementation mirrors :mod:`qhl.semantics` so that cost and semantics stay in
lockstep; a cross-check that costed execution and plain execution agree on the
final state is provided by :func:`costed_run_consistent`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .language import (Apply, Assign, Measure, QIf, QProg, QSet, QWhile, Seq,
                       Abort, Skip)
from .semantics import interp, restrict, DEFAULT_MAX_ITER
from .states import CQState, Store


# --------------------------------------------------------------------------- #
# Cost models
# --------------------------------------------------------------------------- #
@dataclass
class CostModel:
    """Assigns a real weight to each command kind.

    ``unitary_cost(U)`` is called for ``apply U``; the default charges nothing
    (Cliffords and arbitrary unitaries are free).  The measurement / assignment /
    reset / abort weights default to ``0`` so that a model can charge a single
    resource axis (e.g. oracle queries) while leaving the rest free, exactly as
    the paper's specifications do.
    """

    unitary_cost: Callable[[np.ndarray], float] = field(default=lambda U: 0.0)
    measure_cost: float = 0.0
    assign_cost: float = 0.0
    qset_cost: float = 0.0
    abort_cost: float = 0.0


def oracle_cost_model(oracle: np.ndarray, query_cost: float = 1.0,
                      tol: float = 1e-9) -> CostModel:
    """Cost model charging ``query_cost`` per application of the phase oracle.

    The oracle is identified by matrix equality (within ``tol``); for the small
    registers used in the query-complexity demos this is exact and cheap.
    """
    ref = np.asarray(oracle, dtype=np.complex128)

    def unitary_cost(u: np.ndarray) -> float:
        return query_cost if np.allclose(u, ref, atol=tol) else 0.0

    return CostModel(unitary_cost=unitary_cost)


def t_gate_cost_model(t_count_fn: Callable[[np.ndarray], int]) -> CostModel:
    """Cost model charging the ``T`` count of each applied unitary (spacetime axis)."""
    return CostModel(unitary_cost=lambda U: float(t_count_fn(U)))


# --------------------------------------------------------------------------- #
# Costed execution
# --------------------------------------------------------------------------- #
def expected_cost(program: QProg, delta: CQState, cost_model: CostModel,
                  max_iter: int = DEFAULT_MAX_ITER) -> float:
    """Expected resource cost of running ``program`` on ``delta`` (Eq. 3).

    Returns a float; for the oracle cost model this is the expected number of
    oracle queries.  Mirrors :func:`qhl.semantics.interp` so cost and semantics
    agree; see :func:`costed_run_consistent`.
    """
    cost, _ = _run_costed(program, delta, cost_model, max_iter)
    return cost


def costed_run(program: QProg, delta: CQState, cost_model: CostModel,
               max_iter: int = DEFAULT_MAX_ITER) -> Tuple[float, CQState]:
    """Run ``program`` on ``delta``, returning ``(expected_cost, final_state)``."""
    return _run_costed(program, delta, cost_model, max_iter)


def _cmd_weight(program: QProg, cm: CostModel) -> float:
    if isinstance(program, Apply):
        return cm.unitary_cost(program.unitary)
    if isinstance(program, Measure):
        return cm.measure_cost
    if isinstance(program, Assign):
        return cm.assign_cost
    if isinstance(program, QSet):
        return cm.qset_cost
    if isinstance(program, Abort):
        return cm.abort_cost
    return 0.0  # Skip, Seq, QIf, QWhile have no direct weight


def _run_costed(program: QProg, delta: CQState, cm: CostModel,
                max_iter: int) -> Tuple[float, CQState]:
    """Combined cost-accumulating forward semantics (mirrors ``interp``)."""
    if isinstance(program, Skip):
        return 0.0, delta

    if isinstance(program, Abort):
        return delta.total_trace() * _cmd_weight(program, cm), CQState(delta.n_qubits, [])

    if isinstance(program, Apply):
        w = _cmd_weight(program, cm)
        return delta.total_trace() * w, delta.apply_unitary(program.unitary)

    if isinstance(program, Assign):
        w = _cmd_weight(program, cm)
        return delta.total_trace() * w, interp(program, delta, max_iter)

    if isinstance(program, QSet):
        w = _cmd_weight(program, cm)
        return delta.total_trace() * w, delta.reset()

    if isinstance(program, Measure):
        w = _cmd_weight(program, cm)
        return delta.total_trace() * w, delta.measure_into(program.var, program.kraus)

    if isinstance(program, Seq):
        c1, mid = _run_costed(program.first, delta, cm, max_iter)
        c2, final = _run_costed(program.second, mid, cm, max_iter)
        return c1 + c2, final

    if isinstance(program, QIf):
        left_state = restrict(delta, program.guard, True)
        right_state = restrict(delta, program.guard, False)
        c_left, left_final = _run_costed(program.then_branch, left_state, cm, max_iter)
        c_right, right_final = _run_costed(program.else_branch, right_state, cm, max_iter)
        # Merge the two arm finals in the same order that ``interp`` merges the
        # QIf branches (then-branches first, then else-branches, see
        # qhl.semantics._merge), so the costed post-state matches the plain
        # post-state position-for-position -- which costed_run_consistent
        # compares via zip.  Nested QIfs recurse with the same order, so no
        # re-run of ``interp`` is needed.
        final = CQState(delta.n_qubits,
                        list(left_final.branches) + list(right_final.branches))
        return c_left + c_right, final

    if isinstance(program, QWhile):
        return _run_costed_while(program.guard, program.body, delta, cm, max_iter)

    raise TypeError(f"unknown QProg node: {program!r}")


def _run_costed_while(guard, body: QProg, delta: CQState, cm: CostModel,
                      max_iter: int) -> Tuple[float, CQState]:
    """Expected cost of a loop = sum over iterations of (active mass x iteration cost).

    Each iteration's cost is the expected cost of the body applied to the still-active
    branches; the active mass is the probability of reaching that iteration.  This is
    exactly the repeat-until-success expected-query count the paper reports.
    """
    total = 0.0
    current = delta
    final_branches: List[Tuple[Store, np.ndarray]] = []
    for _ in range(max_iter):
        active = restrict(current, guard, True)
        done = restrict(current, guard, False)
        final_branches.extend(done.branches)
        if not active.branches:
            return total, CQState(delta.n_qubits, final_branches)
        iter_cost, next_active = _run_costed(body, active, cm, max_iter)
        total += iter_cost
        current = next_active
    # Iteration cap reached with active mass still looping: drop residual mass
    # (non-termination), consistent with the plain semantics.
    return total, CQState(delta.n_qubits, final_branches)


# --------------------------------------------------------------------------- #
# Cross-checks
# --------------------------------------------------------------------------- #
def costed_run_consistent(program: QProg, delta: CQState, cost_model: CostModel,
                          max_iter: int = DEFAULT_MAX_ITER, tol: float = 1e-9) -> bool:
    """Check that costed execution and plain ``interp`` agree on the final state.

    The cost accumulation must not perturb the semantics: the final CQState of
    :func:`costed_run` must equal :func:`qhl.semantics.interp` branch-for-branch.
    """
    _, state_costed = costed_run(program, delta, cost_model, max_iter)
    state_plain = interp(program, delta, max_iter)
    if len(state_costed.branches) != len(state_plain.branches):
        return False
    for (s1, r1), (s2, r2) in zip(state_costed.branches, state_plain.branches):
        if s1 != s2 or not np.allclose(r1, r2, atol=tol):
            return False
    return True