"""Structured circuits: ``Circuit`` and ``DynamicCircuit`` with syntactic counting.

From arXiv:2611.09822 (Appendix A, p.19): straight-line circuits are an inductive
type parametrised by the number of wires, built from the primitive gates of
:mod:`qhl.gates`; the count of each gate type is the sum of its occurrences.
``DynamicCircuit`` additionally packages *mid-circuit single-qubit measurements*
and *classical branching*, for which

* a measurement adds ``0`` to gate counts, and
* the cost of a classical branch is the **maximum** of its two branch counts,
  giving a worst-case bound.

The typed output keeps track of the number of qubits used, which together with
the ``T`` count yields the fault-tolerant *spacetime* cost ``Q * T``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Tuple, Union

import numpy as np

from .gates import GATES, gate as get_gate_spec
from .states import Store


# --------------------------------------------------------------------------- #
# Operations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GateOp:
    """Apply primitive gate ``name`` to ``qubits`` (MSB-first within the gate)."""

    name: str
    qubits: Tuple[int, ...]


@dataclass(frozen=True)
class MeasureOp:
    """Measure ``qubit`` in the computational basis, storing the outcome in ``var``."""

    qubit: int
    var: int


@dataclass(frozen=True)
class BranchOp:
    """Classical branch on ``guard(store)``: run ``then_ops`` or ``else_ops``."""

    guard: Callable[[Store], bool]
    then_ops: Tuple["Op", ...]
    else_ops: Tuple["Op", ...]


Op = Union[GateOp, MeasureOp, BranchOp]


# --------------------------------------------------------------------------- #
# DynamicCircuit
# --------------------------------------------------------------------------- #
@dataclass
class DynamicCircuit:
    """A circuit on ``n_qubits`` wires given as a sequence of operations.

    Operations are :class:`GateOp`, :class:`MeasureOp` and :class:`BranchOp`.
    Counting follows the paper: gate counts sum along sequences, a measurement
    contributes ``0``, and a branch contributes the *maximum* of its two arms.
    """

    n_qubits: int
    ops: Tuple[Op, ...] = field(default_factory=tuple)

    # -- construction ------------------------------------------------------- #
    def with_ops(self, *ops: Op) -> "DynamicCircuit":
        return DynamicCircuit(self.n_qubits, self.ops + tuple(ops))

    def gate(self, name: str, *qubits: int) -> "DynamicCircuit":
        return self.with_ops(GateOp(name, tuple(qubits)))

    def measure(self, qubit: int, var: int) -> "DynamicCircuit":
        return self.with_ops(MeasureOp(qubit, var))

    def branch(self, guard: Callable[[Store], bool],
               then_ops: Sequence[Op], else_ops: Sequence[Op]) -> "DynamicCircuit":
        return self.with_ops(BranchOp(guard, tuple(then_ops), tuple(else_ops)))

    # -- syntactic gate counting ------------------------------------------- #
    def _count_ops(self, ops: Sequence[Op], gate_name: str) -> int:
        total = 0
        for op in ops:
            if isinstance(op, GateOp):
                if op.name == gate_name:
                    total += 1
            elif isinstance(op, MeasureOp):
                continue  # measurement adds 0
            elif isinstance(op, BranchOp):
                total = max(total + self._count_ops(op.then_ops, gate_name),
                            self._count_ops(op.else_ops, gate_name))
        return total

    def count(self, gate_name: str) -> int:
        """Worst-case number of applications of primitive gate ``gate_name``."""
        return self._count_ops(self.ops, gate_name)

    def gate_counts(self) -> dict:
        """Worst-case count of every primitive gate type present."""
        return {name: self._count_ops(self.ops, name) for name in GATES}

    @property
    def t_count(self) -> int:
        """Number of ``T`` gates (T and T-dagger), the spacetime-cost driver."""
        return self.count("T") + self.count("Tdg")

    @property
    def toffoli_count(self) -> int:
        return self.count("TOF")

    @property
    def qubit_count(self) -> int:
        """Number of qubits (wires) used by the circuit."""
        return self.n_qubits

    @property
    def spacetime_cost(self) -> float:
        """Fault-tolerant spacetime cost ``Q * T`` (qubits times T gates)."""
        return float(self.n_qubits) * float(self.t_count)

    # -- straight-line unitary --------------------------------------------- #
    def is_straight_line(self) -> bool:
        """True when the circuit has no measurement and no classical branch."""
        return not any(isinstance(op, (MeasureOp, BranchOp)) for op in self.ops)

    def to_unitary(self) -> np.ndarray:
        """Build the full ``2**n x 2**n`` unitary (straight-line circuits only)."""
        if not self.is_straight_line():
            raise ValueError("to_unitary requires a straight-line circuit "
                             "(no measurement / branch)")
        from .states import embed_unitary
        dim = 1 << self.n_qubits
        u = np.eye(dim, dtype=np.complex128)
        for op in self.ops:
            assert isinstance(op, GateOp)
            spec = get_gate_spec(op.name)
            full = embed_unitary(spec.unitary, self.n_qubits, list(op.qubits))
            u = full @ u
        return u

    def apply(self, state: np.ndarray) -> np.ndarray:
        """Apply the circuit to a state vector / density matrix (straight-line)."""
        return self.to_unitary() @ state if state.ndim == 1 else \
            self.to_unitary() @ state @ self.to_unitary().conj().T

    def __repr__(self) -> str:  # pragma: no cover
        return (f"DynamicCircuit(n_qubits={self.n_qubits}, ops={len(self.ops)}, "
                f"T={self.t_count}, Q*T={self.spacetime_cost:.3g})")


# A straight-line circuit is just a DynamicCircuit without measure/branch.
Circuit = DynamicCircuit


def straight_line(n_qubits: int) -> Circuit:
    """Empty straight-line circuit on ``n_qubits`` wires."""
    return Circuit(n_qubits, ())