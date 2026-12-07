"""The classical-quantum imperative while-language ``QProg``.

Re-implementation of the program syntax of the Lean QHL library
(arXiv:2611.09822, Appendix A, Eq. (2), p.18)::

    P ::= skip | abort | x := e | qset | apply U
        | x := measure M | P1 ; P2
        | qif b then P1 else P2 | qwhile b loop P

Design notes mirroring the paper:

* Classical variables are integer-valued; a *store* is ``Var -> Z`` (we model it
  as a tuple of ints).  Boolean guards are encoded as integer-valued predicates
  (non-zero == true), following the paper's choice to work with ``Z``-valued
  variables and shallow-embed expressions/guards as functions on the store.
* Expressions ``e : Store -> Z`` and guards ``b : Store -> Bool`` are Python
  callables on the store (the paper shallow-embeds them as Lean functions).
* ``qset`` resets the quantum register to ``|0>``; ``apply U`` applies a
  unitary; ``x := measure M`` performs an i-outcome measurement with Kraus
  operators ``M = {M_o}``, ``sum_o M_o^† M_o <= I``, storing outcome ``o`` in ``x``.
* ``qwhile`` supports repeat-until-success loops (the paper highlights this).

The AST is a frozen tagged union of dataclasses; ``interp`` (semantics.py) and
``wp`` (wp.py) are structural recursions over these constructors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .states import Store

# A classical expression maps a store to an integer.
Expr = Callable[[Store], int]
# A decidable guard maps a store to a boolean.
Guard = Callable[[Store], bool]


# --------------------------------------------------------------------------- #
# AST nodes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Skip:
    """Do nothing."""


@dataclass(frozen=True)
class Abort:
    """Diverge / produce the zero state (non-termination mass)."""


@dataclass(frozen=True)
class Assign:
    """Classical assignment ``x := e``; ``var`` indexes the classical store tuple."""

    var: int
    expr: Expr


@dataclass(frozen=True)
class QSet:
    """Reset the quantum register to ``|0...0>`` (``qset``)."""


@dataclass(frozen=True)
class Apply:
    """Apply a unitary ``U`` to the quantum register (``apply U``)."""

    unitary: np.ndarray


@dataclass(frozen=True)
class Measure:
    """``x := measure M``: i-outcome measurement with Kraus operators ``{M_o}``.

    ``var`` indexes the classical store slot receiving the outcome; ``kraus`` is
    the tuple of Kraus operators (each ``d x d``), with ``sum M_o^† M_o <= I``.
    """

    var: int
    kraus: Tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Seq:
    """Sequential composition ``P1 ; P2``."""

    first: "QProg"
    second: "QProg"


@dataclass(frozen=True)
class QIf:
    """Classical branch ``qif b then P1 else P2`` on guard ``b``."""

    guard: Guard
    then_branch: "QProg"
    else_branch: "QProg"


@dataclass(frozen=True)
class QWhile:
    """Loop ``qwhile b loop P`` (repeat-until-success when ``b`` is a success test)."""

    guard: Guard
    body: "QProg"


QProg = Union[Skip, Abort, Assign, QSet, Apply, Measure, Seq, QIf, QWhile]


# --------------------------------------------------------------------------- #
# Smart constructors / syntax helpers
# --------------------------------------------------------------------------- #
def seq(*programs: QProg) -> QProg:
    """Left-associated sequential composition of zero or more programs."""
    if not programs:
        return Skip()
    out = programs[0]
    for p in programs[1:]:
        out = Seq(out, p)
    return out


def const_expr(value: int) -> Expr:
    return lambda store: value


def var_expr(var: int) -> Expr:
    return lambda store: store[var]


def true_guard() -> Guard:
    return lambda store: True


def false_guard() -> Guard:
    return lambda store: False


def apply_grover_diffusion(n_qubits: int, marked: Sequence[int]) -> np.ndarray:
    """Grover diffusion about the uniform state: ``2|s><s| - I``.

    Provided as a convenience; algorithms normally build their own unitaries.
    """
    dim = 1 << n_qubits
    s = np.ones(dim, dtype=np.complex128) / np.sqrt(dim)
    return 2.0 * np.outer(s, s.conj()) - np.eye(dim, dtype=np.complex128)


def oracle_phase_flip(marked: Sequence[int], n_qubits: int) -> np.ndarray:
    """Phase oracle ``I - 2 Pi_S`` acting on an ``n_qubits`` register (|b>=|-`)."""
    dim = 1 << n_qubits
    diag = np.ones(dim, dtype=np.complex128)
    for x in marked:
        diag[int(x)] = -1.0
    return np.diag(diag)