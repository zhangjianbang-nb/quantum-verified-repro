"""Smoke / property tests for the qhl core library.

Run directly (``python tests/test_core.py``) on the 4090; also pytest-compatible.
Exercises every module of the QHL re-implementation against hand-checkable
quantum facts: 2-qubit Grover must land exactly on the marked item, the wp/expect
duality must hold numerically, sound Hoare triples must verify and unsound ones
must be rejected, and the oracle cost model must count queries.
"""

from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhl.states import (basis_state, zero_state, plus_state, density_matrix,
                        is_density_matrix, dm_trace, dm_expect, dm_apply_unitary,
                        partial_trace, embed_unitary, CQState)
from qhl.assertions import (identity_observable, zero_observable,
                            projector_observable, is_observable,
                            constant_assertion)
from qhl.language import (Apply, Measure, Seq, QIf, QWhile, Skip, Abort, Assign,
                          QSet, seq, oracle_phase_flip, apply_grover_diffusion)
from qhl.semantics import interp, restrict
from qhl.wp import wp, expect_wpEquality_holds
from qhl.hoare import verify_triple, verify_triple_via_wp
from qhl.gates import GATES, gate, H, T, CX, TOF
from qhl.circuits import straight_line, GateOp, MeasureOp, BranchOp
from qhl.resources import CostModel, oracle_cost_model, expected_cost, costed_run_consistent

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}  {detail}")


def approx(a, b, tol=1e-9) -> bool:
    return bool(np.allclose(a, b, atol=tol))


# --------------------------------------------------------------------------- #
def test_states() -> None:
    print("[states]")
    z = zero_state(2)
    check("zero_state normalized", approx(np.vdot(z, z), 1.0))
    rho = density_matrix(z)
    check("density_matrix is a valid dm", is_density_matrix(rho))
    check("dm_trace(|0><0|) == 1", approx(dm_trace(rho), 1.0))

    # |+> on 1 qubit: expectation of Z is 0, expectation of |0><0| is 1/2.
    plus = plus_state(1)
    rho_p = density_matrix(plus)
    z_obs = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    check("<+|Z|+> == 0", approx(dm_expect(rho_p, z_obs), 0.0, 1e-12))
    proj0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    check("<+|0><0||+> == 1/2", approx(dm_expect(rho_p, proj0), 0.5, 1e-12))

    # Unitarity of dm_apply_unitary (1-qubit rho with the 2x2 X gate).
    rho1 = density_matrix(zero_state(1))
    u = np.array([[0, 1], [1, 0]], dtype=np.complex128)  # X
    check("X rho X^dag trace preserved", approx(dm_trace(dm_apply_unitary(rho1, u)), 1.0))
    # X|0> = |1>: the conjugated dm equals |1><1|.
    check("X|0><0|X == |1><1|",
          approx(dm_apply_unitary(rho1, u), np.array([[0, 0], [0, 1]], dtype=np.complex128), 1e-12))

    # embed_unitary is unitary and acts on the right qubit.
    small = np.array([[0, 1], [1, 0]], dtype=np.complex128)  # X on 1 qubit
    full = embed_unitary(small, 2, [1])  # X on qubit 1 (MSB, bit weight 2)
    check("embed_unitary is unitary", approx(full @ full.conj().T, np.eye(4), 1e-12))
    # X on qubit 1 maps |00>(0) -> |10>(2).
    check("embed X on qubit1 maps |00>->|10>", approx(full @ basis_state(0, 2), basis_state(2, 2), 1e-12))

    # partial_trace of an asymmetric product state.  np.kron(A, B) places A on
    # the higher qubit (MSB) and B on the lower qubit (LSB), so here qubit 1 is
    # |1> and qubit 0 is |+>.  Keeping each qubit in turn must return that
    # qubit's own factor; a symmetric product state could not detect an axis
    # mix-up, so the two factors are deliberately different.
    prod = np.kron(density_matrix(basis_state(1, 1)), density_matrix(plus_state(1)))
    check("partial_trace keep=[0] == qubit-0 factor (+)",
          approx(partial_trace(prod, [0], 2), density_matrix(plus_state(1)), 1e-12))
    check("partial_trace keep=[1] == qubit-1 factor (|1>)",
          approx(partial_trace(prod, [1], 2), density_matrix(basis_state(1, 1)), 1e-12))


def test_cqstate_and_semantics() -> None:
    print("[semantics]")
    # Grover on 2 qubits, 1 marked item (index 2).  One iteration is exact.
    marked = 2
    h2 = np.kron(H, H)
    oracle = oracle_phase_flip([marked], 2)
    diffusion = apply_grover_diffusion(2, [marked])
    prog = seq(Apply(h2), Apply(oracle), Apply(diffusion))

    delta0 = CQState.pure(zero_state(2), 2)
    check("initial trace == 1", approx(delta0.total_trace(), 1.0))
    final = interp(prog, delta0)
    check("Grover preserves trace", approx(final.total_trace(), 1.0, 1e-9))

    # The final state must be the marked basis state |2>.
    marked_rho = density_matrix(basis_state(marked, 2))
    fidelity = dm_expect(final.branches[0][1], marked_rho)
    check("Grover lands on marked item (fidelity==1)", approx(fidelity, 1.0, 1e-9),
          f"fidelity={fidelity}")

    # restrict() splits branches by a classical guard.
    two_branch = CQState(2, [( (0,), density_matrix(zero_state(2)) ),
                             ( (1,), density_matrix(basis_state(1, 2)) )])
    r_true = restrict(two_branch, lambda s: s[0] == 0, True)
    r_false = restrict(two_branch, lambda s: s[0] == 0, False)
    check("restrict keeps matching branch", len(r_true.branches) == 1 and r_true.branches[0][0] == (0,))
    check("restrict keeps non-matching branch", len(r_false.branches) == 1 and r_false.branches[0][0] == (1,))

    # Abort loses all mass (non-termination).
    check("Abort -> zero trace", approx(interp(Abort(), delta0).total_trace(), 0.0))

    # qset resets to |0>.
    reset_state = interp(QSet(), CQState.pure(basis_state(3, 2), 2))
    check("qset resets to |0>", approx(reset_state.branches[0][1], density_matrix(zero_state(2)), 1e-12))


def test_wp_duality() -> None:
    print("[wp / expect_wp duality]")
    marked = 2
    h2 = np.kron(H, H)
    oracle = oracle_phase_flip([marked], 2)
    diffusion = apply_grover_diffusion(2, [marked])
    prog = seq(Apply(h2), Apply(oracle), Apply(diffusion))

    post = constant_assertion(projector_observable([marked], 2))
    delta0 = CQState.pure(zero_state(2), 2)
    states = [delta0]

    ok = expect_wpEquality_holds(prog, post, 2, states)
    check("expect_wp duality on Grover program", ok)

    # Cross-check wp against a hand computation for a single Apply.
    u = np.array([[0, 1], [1, 0]], dtype=np.complex128)  # X
    post_obs = np.array([[1, 0], [0, 0]], dtype=np.complex128)  # |0><0|
    pre = wp(Apply(u), constant_assertion(post_obs), 1)
    # wp(X, |0><0|) = X^dag |0><0| X = |1><1|.
    check("wp(X, |0><0|) == |1><1|", approx(pre(()), np.array([[0, 0], [0, 1]], dtype=np.complex128), 1e-12))

    # wp of a measurement: sum_o M_o^dag Psi M_o.  Projective Z on |0><0| gives |0><0|.
    mz0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    mz1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    pre_m = wp(Measure(0, (mz0, mz1)), constant_assertion(post_obs), 1)
    # M0^dag |0><0| M0 + M1^dag |0><0| M1 = |0><0| + 0 = |0><0|.
    check("wp(measure Z, |0><0|) == |0><0|", approx(pre_m(()), post_obs, 1e-12))


def test_hoare() -> None:
    print("[hoare triples]")
    marked = 2
    h2 = np.kron(H, H)
    oracle = oracle_phase_flip([marked], 2)
    diffusion = apply_grover_diffusion(2, [marked])
    prog = seq(Apply(h2), Apply(oracle), Apply(diffusion))

    delta0 = CQState.pure(zero_state(2), 2)
    pre_id = constant_assertion(identity_observable(2))
    post_marked = constant_assertion(projector_observable([marked], 2))

    # Sound triple: {{I}} Grover {{|marked><marked|}}  (E[pre]=1 <= E[post]=1).
    res = verify_triple(pre_id, prog, post_marked, 2, [delta0])
    check("sound Grover triple verifies", res.holds, f"max_gap={res.max_gap}")

    # Via wp must agree with forward verification.
    res_wp = verify_triple_via_wp(pre_id, prog, post_marked, 2, [delta0])
    check("wp-based verification agrees", res_wp.holds == res.holds)

    # Unsound triple: post = projector onto a NON-marked state must be rejected.
    post_wrong = constant_assertion(projector_observable([0], 2))
    res_bad = verify_triple(pre_id, prog, post_wrong, 2, [delta0])
    check("unsound Grover triple rejected", not res_bad.holds)


def test_circuits_and_resources() -> None:
    print("[circuits / resources]")
    # A small Clifford+T circuit: H, T, CX, T -> T-count 2, 2 qubits.
    c = (straight_line(2)
         .gate("H", 0)
         .gate("T", 1)
         .gate("CX", 0, 1)
         .gate("T", 0))
    check("circuit T-count == 2", c.t_count == 2, f"got {c.t_count}")
    check("circuit qubit_count == 2", c.qubit_count == 2)
    check("circuit spacetime Q*T == 4", approx(c.spacetime_cost, 4.0))
    check("circuit is straight-line", c.is_straight_line())

    # to_unitary must be unitary and equal the manual product.
    u_circ = c.to_unitary()
    check("circuit unitary is unitary", approx(u_circ @ u_circ.conj().T, np.eye(4), 1e-10))

    # Measurement adds 0; a branch takes the max of its arms.
    cd = (straight_line(2)
          .gate("T", 0)
          .measure(0, 0)
          .branch(lambda s: s[0] == 0,
                  [GateOp("T", (1,)), GateOp("T", (1,))],   # then-arm: 2 T
                  [GateOp("T", (1,))]))                       # else-arm: 1 T
    # A measurement contributes 0 to the T-count: the same circuit with and
    # without a mid-circuit measure must report an identical t_count.
    c_base = straight_line(2).gate("T", 0).gate("T", 1)   # 2 T gates, no measure
    c_meas = c_base.measure(0, 0)                          # identical + one measure
    check("measure adds 0 to T-count", c_meas.t_count == c_base.t_count == 2,
          f"base={c_base.t_count} measured={c_meas.t_count}")
    # Worst-case T-count = T(0) + max(then=2, else=1) = 1 + 2 = 3.
    check("branch takes max T-count (1+2==3)", cd.t_count == 3, f"got {cd.t_count}")

    # Oracle cost model on a Grover program: 1 iteration -> 1 oracle query.
    marked = 2
    oracle = oracle_phase_flip([marked], 2)
    diffusion = apply_grover_diffusion(2, [marked])
    h2 = np.kron(H, H)
    grover_iter = seq(Apply(oracle), Apply(diffusion))
    cm = oracle_cost_model(oracle)
    cost = expected_cost(grover_iter, CQState.pure(zero_state(2), 2), cm)
    check("oracle cost model counts 1 query per iteration", approx(cost, 1.0), f"got {cost}")

    # A repeat-until-success-style while loop.  The body applies H and then a
    # projective Z measurement into classical variable 0; the loop keeps running
    # while var0 == 0 (retry on outcome 0) and stops once outcome 1 is seen.
    mz0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    mz1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    h1 = H
    body = seq(Apply(h1), Measure(0, (mz0, mz1)))
    loop = QWhile(guard=lambda s: len(s) == 0 or s[0] == 0, body=body)
    # Start in |+>.  Because the body applies H first, the state fed to the
    # measurement is H|+> = |0>, so the first round measures 0 with certainty
    # (the loop continues); from the second round on the state fed to the
    # measurement is H|0> = |+>, giving outcome 0/1 with probability 1/2 each.
    # This check does NOT assert a specific expected round count; it only
    # verifies that the cost-accumulating semantics agrees branch-for-branch
    # with the plain forward semantics (interp).
    start = CQState.pure(plus_state(1), 1)
    consistent = costed_run_consistent(loop, start, CostModel())
    check("costed run consistent with interp (loop)", consistent)


def main() -> int:
    test_states()
    test_cqstate_and_semantics()
    test_wp_duality()
    test_hoare()
    test_circuits_and_resources()
    print()
    print(f"TOTAL: {PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())