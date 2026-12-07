"""Diagnostic: wp convergence for the exact-Grover while-loop.

Prints, for increasing unroll depths, the wp assertion's expectation on the
initial state, alongside the forward-semantics expectation of the postcondition.
This tells us (a) whether the wp chain converges, (b) to what value, and
(c) whether probing at the measurement-outcome stores fixes the fixpoint.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhl.states import CQState
from qhl.assertions import constant_assertion
from qhl.language import seq, oracle_phase_flip, apply_grover_diffusion, QSet, Apply, Measure, QWhile
from qhl.semantics import interp
from qhl.wp import wp, _wp_while
from algorithms.grover import (grover_rus, grover_post, full_basis_kraus,
                               hadamard_n, optimal_iterations)

n_qubits = 2
marked = [2]
j = 1
n = 1 << n_qubits
delta0 = CQState.pure(np.ones(n) / np.sqrt(n), n_qubits)
post = grover_post(marked, n_qubits)
prog = grover_rus(n_qubits, marked, j)

# Forward semantics ground truth.
fwd = interp(prog, delta0).expect(post)
print(f"forward E[post] = {fwd:.12f}")

# The loop body, loop-free, for a single-round duality reference.
o = oracle_phase_flip(marked, n_qubits)
d = apply_grover_diffusion(n_qubits, marked)
body_one = seq(QSet(), Apply(hadamard_n(n_qubits)), Apply(o), Apply(d),
               Measure(0, full_basis_kraus(n_qubits)))
body_wp_assertion = wp(body_one, post, n_qubits, max_unroll=64)
print(f"wp(body_one, post) expectation = {delta0.expect(body_wp_assertion):.12f}")
print(f"forward(body_one) E[post]      = {interp(body_one, delta0).expect(post):.12f}")

# wp of the full loop at increasing unroll depths, no probe stores.
print("\n-- wp(loop, post) by unroll depth (no probe) --")

# Use _wp_while with controlled max_unroll and no probe.
for depth in [1, 2, 3, 4, 5, 6, 8, 12, 16, 24]:
    psi = _wp_while(prog.guard, prog.body, post, n_qubits, depth, None)
    val = delta0.expect(psi)
    print(f"  depth={depth:>3}  E[wp] = {val:.12f}")

# Now with probe stores = () plus all measurement-outcome stores.
probe_all = [()] + [(x,) for x in range(n)]
print("\n-- wp(loop, post) by unroll depth (probe at () and all (x,)) --")
for depth in [1, 2, 3, 4, 5, 6, 8, 12, 16, 24]:
    psi = _wp_while(prog.guard, prog.body, post, n_qubits, depth, probe_all)
    val = delta0.expect(psi)
    print(f"  depth={depth:>3}  E[wp] = {val:.12f}")