"""qhl -- a Python re-implementation of the Quantum Hoare Logic verification
library from *"Discovering formally verified quantum programs with AI"*
(Shirobokov et al., Google DeepMind / Quantum AI, arXiv:2611.09822).

The original library is written in Lean 4 on top of Mathlib and Physlib's
Lean-QuantumInfo, adding a classical-quantum imperative while-language with a
Hoare logic (weakest-precondition calculus) and formal resource counting.  This
package mirrors its structure in Python/numpy so the verification pipeline and
the paper's quantum algorithms can be exercised end-to-end on commodity hardware:

* :mod:`qhl.states`      -- density operators and classical-quantum states (CQState)
* :mod:`qhl.assertions`  -- unit-interval observables, cq-assertions, expectation (Eq. 1)
* :mod:`qhl.language`    -- the QProg imperative while-language (Eq. 2)
* :mod:`qhl.semantics`   -- denotational semantics [[P]](Delta) (Figure S3)
* :mod:`qhl.wp`          -- weakest-precondition transformer (Figure S3, expect_wp)
* :mod:`qhl.hoare`       -- Hoare triples {{Theta}} P {{Psi}} and their verification
* :mod:`qhl.gates`       -- Clifford+T / SWAP / TOFFOLI primitive gates
* :mod:`qhl.circuits`    -- Circuit and DynamicCircuit (mid-circuit measure + branching)
* :mod:`qhl.resources`   -- cost models, expectedCost (Eq. 3), spacetime Q*T counting
"""

from .states import (CQState, basis_state, zero_state, plus_state, density_matrix,
                     is_density_matrix, dm_trace, dm_expect, dm_apply_unitary,
                     dm_measure_kraus, partial_trace, embed_unitary)
from .assertions import (Assertion, identity_observable, zero_observable,
                         projector_observable, is_observable, constant_assertion,
                         assertion_on_stores, expect)
from .language import (QProg, Skip, Abort, Assign, QSet, Apply, Measure, Seq, QIf,
                       QWhile, seq, oracle_phase_flip, apply_grover_diffusion)
from .semantics import interp, run, restrict
from .wp import wp, expect_wpEquality_holds
from .hoare import verify_triple, verify_triple_via_wp, realizes_clean_subroutine, TripleResult
from .gates import GATES, gate, apply_gate
from .circuits import Circuit, DynamicCircuit, GateOp, MeasureOp, BranchOp, straight_line
from .resources import CostModel, oracle_cost_model, t_gate_cost_model, expected_cost, costed_run, costed_run_consistent

__all__ = [
    # states
    "CQState", "basis_state", "zero_state", "plus_state", "density_matrix",
    "is_density_matrix", "dm_trace", "dm_expect", "dm_apply_unitary",
    "dm_measure_kraus", "partial_trace", "embed_unitary",
    # assertions
    "Assertion", "identity_observable", "zero_observable", "projector_observable",
    "is_observable", "constant_assertion", "assertion_on_stores", "expect",
    # language
    "QProg", "Skip", "Abort", "Assign", "QSet", "Apply", "Measure", "Seq", "QIf",
    "QWhile", "seq", "oracle_phase_flip", "apply_grover_diffusion",
    # semantics / wp / hoare
    "interp", "run", "restrict", "wp", "expect_wpEquality_holds",
    "verify_triple", "verify_triple_via_wp", "realizes_clean_subroutine", "TripleResult",
    # gates / circuits / resources
    "GATES", "gate", "apply_gate",
    "Circuit", "DynamicCircuit", "GateOp", "MeasureOp", "BranchOp", "straight_line",
    "CostModel", "oracle_cost_model", "t_gate_cost_model", "expected_cost",
    "costed_run", "costed_run_consistent",
]

__version__ = "0.1.0"