"""Primitive gates: Clifford+T, SWAP and TOFFOLI.

The paper's ``Circuit`` type is built sequentially from primitive unitary gates
-- "Clifford+T, SWAP and TOFF gates" (arXiv:2611.09822, Appendix A, p.19) -- and
tracks each gate type separately so that a specification may charge, e.g., only
``T`` gates while treating Cliffords as free.  The fault-tolerant cost metric is
the *spacetime* ``Q * T`` (qubits times ``T`` gates, p.2, p.22-23); ``Toffoli``
is tracked on its own axis (the stopping-power specification even requires a
Toffoli-free circuit, Figure 2).

Gate matrices use the standard conventions; a gate acting on ``k`` qubits is
embedded into a larger register by :func:`qhl.states.embed_unitary`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

_SQRT2 = 1.0 / np.sqrt(2.0)
_PI4 = np.pi / 4.0

# --------------------------------------------------------------------------- #
# Raw gate matrices
# --------------------------------------------------------------------------- #
H = _SQRT2 * np.array([[1, 1], [1, -1]], dtype=np.complex128)
S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
SDG = np.array([[1, 0], [0, -1j]], dtype=np.complex128)
T = np.array([[1, 0], [0, np.exp(1j * _PI4)]], dtype=np.complex128)
TDG = np.array([[1, 0], [0, np.exp(-1j * _PI4)]], dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)

# CNOT with control = first (more significant) qubit, target = second.
CX = np.array([[1, 0, 0, 0],
               [0, 1, 0, 0],
               [0, 0, 0, 1],
               [0, 0, 1, 0]], dtype=np.complex128)
CZ = np.array([[1, 0, 0, 0],
               [0, 1, 0, 0],
               [0, 0, 1, 0],
               [0, 0, 0, -1]], dtype=np.complex128)
SWAP = np.array([[1, 0, 0, 0],
                 [0, 0, 1, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1]], dtype=np.complex128)

# Toffoli (CCX): flips the least-significant qubit when the two control qubits
# are both |1>.  On the 3-qubit basis |q0 q1 q2> (q0 most significant) it swaps
# |110> (index 6) and |111> (index 7).
_TOF = np.eye(8, dtype=np.complex128)
_TOF[6, 6] = 0
_TOF[7, 7] = 0
_TOF[6, 7] = 1
_TOF[7, 6] = 1
TOF = _TOF


@dataclass(frozen=True)
class GateSpec:
    """Metadata for a primitive gate type used by resource counting."""

    name: str
    unitary: np.ndarray
    n_qubits: int          # number of wires the gate acts on
    is_clifford: bool      # part of the Clifford group (charged 0 in T-count)
    is_T: bool             # counted as a T gate (the spacetime-cost driver)
    is_toffoli: bool       # counted on the separate Toffoli axis


# The primitive gate set.  ``T``/``TDG`` are the non-Clifford generators; their
# count drives the Q*T spacetime cost.  Cliffords are free under the usual
# specification (cost 0), matching "counting only T gates while treating
# Cliffords as free" (paper p.19).
GATES: Dict[str, GateSpec] = {
    "I":    GateSpec("I", I2, 1, True, False, False),
    "H":    GateSpec("H", H, 1, True, False, False),
    "S":    GateSpec("S", S, 1, True, False, False),
    "Sdg":  GateSpec("Sdg", SDG, 1, True, False, False),
    "T":    GateSpec("T", T, 1, False, True, False),
    "Tdg":  GateSpec("Tdg", TDG, 1, False, True, False),
    "X":    GateSpec("X", X, 1, True, False, False),
    "Y":    GateSpec("Y", Y, 1, True, False, False),
    "Z":    GateSpec("Z", Z, 1, True, False, False),
    "CX":   GateSpec("CX", CX, 2, True, False, False),
    "CZ":   GateSpec("CZ", CZ, 2, True, False, False),
    "SWAP": GateSpec("SWAP", SWAP, 2, True, False, False),
    "TOF":  GateSpec("TOF", TOF, 3, False, False, True),
}


def gate(name: str) -> GateSpec:
    if name not in GATES:
        raise KeyError(f"unknown primitive gate {name!r}; have {sorted(GATES)}")
    return GATES[name]


def t_count_of(name: str) -> int:
    """Number of T gates contributed by one application of gate ``name``."""
    return 1 if GATES[name].is_T else 0


def is_clifford(name: str) -> bool:
    return GATES[name].is_clifford


def apply_gate(register: np.ndarray, name: str, qubits: Sequence[int]) -> np.ndarray:
    """Apply primitive gate ``name`` to the given qubits of a state/operator.

    ``register`` is either a state vector (length ``2**n``) or a density matrix /
    unitary (``2**n x 2**n``); ``qubits`` lists the wires the gate acts on, from
    most-significant to least-significant within the gate's sub-register (matching
    :func:`qhl.states.embed_unitary`).
    """
    from .states import embed_unitary

    spec = gate(name)
    n_qubits = int(np.log2(register.shape[0])) if register.ndim == 2 else int(np.log2(len(register)))
    full = embed_unitary(spec.unitary, n_qubits, list(qubits))
    if register.ndim == 1:
        return full @ register
    return full @ register @ full.conj().T