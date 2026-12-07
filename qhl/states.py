"""Quantum states: density operators and classical-quantum (CQ) states.

Faithful Python re-implementation of the state layer of the Lean QHL library
from *"Discovering formally verified quantum programs with AI"*
(Shirobokov et al., Google DeepMind / Quantum AI, arXiv:2611.09822, Appendix A).

The paper models a *single* quantum system of dimension ``d = 2**n`` (``n``
qubits) together with a classical store ``Store Var = Var -> Z``.  A
classical-quantum state is ``Delta : Store -> D(d)`` where

    D(d) = { rho in L(d) : 0 <= rho, Tr(rho) <= 1 }

is the set of *partial* (sub-normalized) density operators ordered by the
Löwner order.  The trace deficit ``1 - ||Delta||`` represents non-termination
(paper p.16).  ``tr(Delta(sigma))`` is the probability mass of classical branch
``sigma`` and ``Delta(sigma)`` (normalised) is the quantum state in that branch.

Qubit-indexing convention
-------------------------
Basis states are little-endian in the *qubit* index used by :func:`basis_state`:
qubit ``i`` corresponds to the bit ``2**i`` of the integer basis index.  This
matches ``numpy.kron`` ordering when registers are combined left-to-right by
:func:`embed_unitary` with ``target`` listing qubits from most-significant to
least-significant.  All unitaries in this package are given as full ``2**n x
2**n`` matrices on the same convention, so no hidden re-ordering occurs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Tolerances used for numerical property checks (positive-semidefiniteness and
# trace bounds).  Density matrices produced by exact unitary/measurement
# evolution satisfy these to machine precision; small slack absorbs float noise.
PSD_TOL = 1e-9
TRACE_TOL = 1e-9
# Measurement branches whose post-state trace is below this are numerically zero
# and are pruned (see :meth:`CQState.measure_into`).  A Kraus outcome with
# probability ~0 carries no mass, so it contributes nothing to any expectation
# or cost, yet keeping it as an active classical branch lets it proliferate
# exponentially inside ``while`` loops (e.g. the N-k unmarked outcomes of a
# full-basis Grover measurement, each with mass ~1e-32).  Pruning is physically
# exact (zero-probability outcomes never occur) and keeps the costed execution
# consistent with the plain semantics because both route through this method.
ZERO_MASS_TOL = 1e-14


# --------------------------------------------------------------------------- #
# Pure states and density operators
# --------------------------------------------------------------------------- #
def basis_state(index: int, n_qubits: int) -> np.ndarray:
    """Column vector |index> in the computational basis of ``n_qubits`` qubits."""
    dim = 1 << n_qubits
    if not (0 <= index < dim):
        raise ValueError(f"basis index {index} out of range for {n_qubits} qubits")
    psi = np.zeros(dim, dtype=np.complex128)
    psi[index] = 1.0
    return psi


def zero_state(n_qubits: int) -> np.ndarray:
    """|0...0> pure state vector."""
    return basis_state(0, n_qubits)


def plus_state(n_qubits: int) -> np.ndarray:
    """Uniform superposition (|+>)^{otimes n} as a pure state vector."""
    dim = 1 << n_qubits
    return np.ones(dim, dtype=np.complex128) / np.sqrt(dim)


def normalize(psi: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(psi)
    if norm == 0:
        raise ValueError("cannot normalize the zero vector")
    return psi / norm


def density_matrix(psi: np.ndarray) -> np.ndarray:
    """Pure state |psi><psi| (psi normalised here for safety)."""
    psi = normalize(np.asarray(psi, dtype=np.complex128).reshape(-1))
    return np.outer(psi, psi.conj())


def is_density_matrix(rho: np.ndarray, tol: float = 1e-8) -> bool:
    """Check 0 <= rho and Tr(rho) <= 1 + tol (partial density operator)."""
    rho = np.asarray(rho, dtype=np.complex128)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        return False
    if not np.allclose(rho, rho.conj().T, atol=1e-8):
        return False
    eigvals = np.linalg.eigvalsh(_hermitian_part(rho))
    if eigvals.min() < -tol:
        return False
    tr = float(np.real(np.trace(rho)))
    return tr <= 1.0 + tol


def _hermitian_part(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.conj().T)


def dm_trace(rho: np.ndarray) -> float:
    """Real trace of a (possibly sub-normalized) density operator."""
    return float(np.real(np.trace(rho)))


def dm_expect(rho: np.ndarray, observable: np.ndarray) -> float:
    """Hilbert-Schmidt pairing <rho, M> = Tr(rho M), returned as a real number.

    This is the paper's *expectation of satisfaction* for a single branch:
    ``tr(Delta(sigma) Theta(sigma))`` (Eq. 1, p.17).  Both arguments Hermitian
    makes the trace real; we take the real part to discard float noise.
    """
    return float(np.real(np.trace(np.asarray(rho) @ np.asarray(observable))))


def dm_apply_unitary(rho: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """``U rho U^dagger`` (paper semantics row ``apply U``)."""
    u = np.asarray(unitary, dtype=np.complex128)
    return u @ np.asarray(rho) @ u.conj().T


def dm_reset(rho: np.ndarray, n_qubits: int) -> np.ndarray:
    """``qset``: discard the state, keep the branch trace mass, reset to |0>.

    Paper semantics: ``sigma |-> Tr(Delta(sigma)) |0><0|`` (Figure S3).
    """
    mass = dm_trace(rho)
    z = zero_state(n_qubits)
    return mass * density_matrix(z)


def dm_measure_projective(rho: np.ndarray, projector: np.ndarray) -> Tuple[float, np.ndarray]:
    """One projective measurement outcome with Kraus operator ``projector``.

    Returns ``(probability, unnormalized_post_state)`` where the post-state is
    ``M rho M^dagger`` and ``probability = Tr(M rho M^dagger)``.  For a set of
    outcomes use :func:`dm_measure_kraus`.
    """
    m = np.asarray(projector, dtype=np.complex128)
    post = m @ np.asarray(rho) @ m.conj().T
    return dm_trace(post), post


def dm_measure_kraus(rho: np.ndarray, kraus: Sequence[np.ndarray]) -> List[Tuple[int, float, np.ndarray]]:
    """Generalized measurement with Kraus operators ``{M_o}``, ``sum M_o^† M_o <= I``.

    Returns a list of ``(outcome, probability, unnormalized_post_state)`` with
    post-state ``M_o rho M_o^†``.  The probabilities sum to ``Tr(rho)`` (the
    branch mass), matching the paper's measure semantics which preserves the
    classical-quantum state's total trace.
    """
    out: List[Tuple[int, float, np.ndarray]] = []
    for o, m in enumerate(kraus):
        m = np.asarray(m, dtype=np.complex128)
        post = m @ np.asarray(rho) @ m.conj().T
        out.append((o, dm_trace(post), post))
    return out


# --------------------------------------------------------------------------- #
# Multi-qubit register plumbing
# --------------------------------------------------------------------------- #
def tensor_factors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Kronecker/tensor product ``a (x) b`` (register combination)."""
    return np.kron(a, b)


def partial_trace(rho: np.ndarray, keep: Sequence[int], n_qubits: int) -> np.ndarray:
    """Trace out all qubits not in ``keep`` from an ``n_qubits``-qubit ``rho``.

    ``keep`` lists qubit indices (same convention as :func:`basis_state`) that
    are retained; the result is the reduced density operator on those qubits.

    Output convention: the result is a ``2**len(keep) x 2**len(keep)`` matrix
    whose basis index is little-endian in ``keep`` -- bit ``j`` of the output
    index is the j-th entry of ``keep`` in increasing qubit order, so
    ``keep[0]`` is the least-significant bit.

    Axis convention: ``rho.reshape([2] * (2 * n_qubits))`` is C-ordered, so
    axis ``a`` corresponds to qubit ``n_qubits - 1 - a`` (qubit 0 is the last
    axis / least-significant bit).  The permutation below therefore maps a
    qubit number ``q`` to axis ``n_qubits - 1 - q``.
    """
    rho = np.asarray(rho, dtype=np.complex128)
    keep = sorted(keep)
    traced = [q for q in range(n_qubits) if q not in keep]
    # Qubit q lives on axis n_qubits - 1 - q after the C-order reshape.
    # keep_desc orders the kept qubits decreasingly so that, when the kept bra
    # axes are C-order-flattened into the output row index, keep[0] (the last
    # kept axis) lands on the least-significant bit.
    keep_desc = keep[::-1]
    keep_axes = [n_qubits - 1 - q for q in keep_desc]
    traced_axes = [n_qubits - 1 - q for q in traced]
    t = rho.reshape([2] * (2 * n_qubits))
    # Group kept and traced axes (bra copies then ket copies) so the einsum
    # below can trace the traced bra/ket pairs: [keep_bra, traced_bra,
    # keep_ket, traced_ket].  Bra axis a and ket axis a + n_qubits address the
    # same qubit, so each traced qubit's bra/ket pair is contracted correctly.
    perm = (keep_axes + traced_axes
            + [a + n_qubits for a in keep_axes]
            + [a + n_qubits for a in traced_axes])
    t = t.transpose(perm)
    dk = len(keep)
    dt = len(traced)
    # Now axes: [keep_bra(dk), traced_bra(dt), keep_ket(dk), traced_ket(dt)]
    # Trace over the traced bra/ket pairs by summing the diagonal.
    t = t.reshape(2**dk, 2**dt, 2**dk, 2**dt)
    return np.einsum("abcb->ac", t)


def embed_unitary(small: np.ndarray, n_qubits: int, target: Sequence[int]) -> np.ndarray:
    """Lift a unitary acting on ``len(target)`` qubits to the full ``n_qubits`` space.

    ``target`` lists the qubits the small unitary acts on, ordered from
    most-significant to least-significant within the sub-register (i.e. the
    first entry of ``target`` is the highest qubit index of the embedded block).
    Untargeted qubits are left untouched (tensor identity).
    """
    small = np.asarray(small, dtype=np.complex128)
    k = len(target)
    dim = 1 << n_qubits
    full = np.zeros((dim, dim), dtype=np.complex128)
    # Build the full unitary by summing over basis states, mapping only target bits.
    target = list(target)
    not_mask = ~_mask_of(target, n_qubits)   # bits outside the target set
    for i in range(dim):
        # Extract the target-bit value of basis state i.
        ti = 0
        for pos, q in enumerate(target):
            bit = (i >> q) & 1
            ti |= bit << (k - 1 - pos)
        diff = i & not_mask                   # non-target bits of i (invariant in j)
        for j in range(dim):
            # Non-target bits of j must equal those of i for a non-zero matrix element.
            if (j & not_mask) != diff:
                continue
            tj = 0
            for pos, q in enumerate(target):
                bit = (j >> q) & 1
                tj |= bit << (k - 1 - pos)
            amp = small[ti, tj]
            if amp != 0:
                full[i, j] += amp
    return full


def _mask_of(qubits: Sequence[int], n_qubits: int) -> int:
    mask = 0
    for q in qubits:
        mask |= 1 << q
    return mask


# --------------------------------------------------------------------------- #
# Classical-quantum states
# --------------------------------------------------------------------------- #
Store = Tuple[int, ...]  # classical store: values of the classical variables, in fixed order


@dataclass
class CQState:
    """A classical-quantum state ``Delta : Store -> D(d)``.

    Represented as a finite list of ``(store, rho)`` branches.  Each ``rho`` is
    a *sub-normalized* density operator whose trace is the probability mass of
    that classical branch.  The total trace ``sum tr(rho)`` is at most 1; a
    deficit represents non-termination (paper p.16).

    ``n_qubits`` fixes the quantum register dimension ``d = 2**n_qubits``.
    ``store`` is a tuple of integers (the classical variable valuation); an
    empty tuple ``()`` denotes the absence of classical variables.
    """

    n_qubits: int
    branches: List[Tuple[Store, np.ndarray]] = field(default_factory=list)

    # -- construction ------------------------------------------------------ #
    @classmethod
    def pure(cls, psi: np.ndarray, n_qubits: int, store: Store = ()) -> "CQState":
        return cls(n_qubits, [(store, density_matrix(psi))])

    @classmethod
    def zero(cls, n_qubits: int, store: Store = ()) -> "CQState":
        return cls.pure(zero_state(n_qubits), n_qubits, store)

    # -- basic queries ----------------------------------------------------- #
    @property
    def dim(self) -> int:
        return 1 << self.n_qubits

    def total_trace(self) -> float:
        return sum(dm_trace(rho) for _, rho in self.branches)

    def is_valid(self, tol: float = 1e-8) -> bool:
        if self.total_trace() > 1.0 + tol:
            return False
        return all(is_density_matrix(rho, tol) for _, rho in self.branches)

    def is_pure_like(self) -> bool:
        """True when there is a single branch (no classical branching)."""
        return len(self.branches) == 1

    # -- transformations --------------------------------------------------- #
    def apply_unitary(self, unitary: np.ndarray) -> "CQState":
        u = np.asarray(unitary, dtype=np.complex128)
        return CQState(self.n_qubits, [(s, dm_apply_unitary(rho, u)) for s, rho in self.branches])

    def reset(self) -> "CQState":
        return CQState(self.n_qubits, [(s, dm_reset(rho, self.n_qubits)) for s, rho in self.branches])

    def expect(self, assertion: Callable[[Store], np.ndarray]) -> float:
        """``E[Delta |= Theta] = sum_sigma tr(Theta(sigma) Delta(sigma))`` (Eq. 1)."""
        return sum(dm_expect(rho, assertion(s)) for s, rho in self.branches)

    def measure_into(self, variable_index: int, kraus: Sequence[np.ndarray]) -> "CQState":
        """Measure the quantum system, storing the outcome into a classical variable.

        The measured-outcome register is *not* part of the traced-out quantum
        system here; each outcome branches the classical store at position
        ``variable_index`` and yields the unnormalized post-state ``M_o rho M_o^†``.
        """
        new_branches: List[Tuple[Store, np.ndarray]] = []
        for s, rho in self.branches:
            for o, _prob, post in dm_measure_kraus(rho, kraus):
                # Prune numerically-zero outcomes: their post-state carries no
                # probability mass, so they contribute nothing to expectations or
                # costs, but keeping them would let zero-probability classical
                # branches proliferate inside loops (see ZERO_MASS_TOL).
                if dm_trace(post) < ZERO_MASS_TOL:
                    continue
                store2 = list(s)
                # Grow the store if needed so variable_index is addressable.
                while len(store2) <= variable_index:
                    store2.append(0)
                store2[variable_index] = o
                new_branches.append((tuple(store2), post))
        return CQState(self.n_qubits, new_branches)

    def restrict_to_zero_ancilla(self, ancilla_qubits: Sequence[int]) -> "CQState":
        """Project every branch onto the subspace where ``ancilla_qubits`` are |0>.

        Used to express the *clean-ancilla* property (Figure S2): a subroutine
        must return its workspace qubits to |0...0>.  Branches with no support
        on the all-zero ancilla slice are discarded (their expectation drops).
        """
        proj = _ancilla_zero_projector(self.n_qubits, ancilla_qubits)
        out: List[Tuple[Store, np.ndarray]] = []
        for s, rho in self.branches:
            post = proj @ rho @ proj
            if dm_trace(post) > 1e-12:
                out.append((s, post))
        return CQState(self.n_qubits, out)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"CQState(n_qubits={self.n_qubits}, branches={len(self.branches)}, trace={self.total_trace():.4f})"


def _ancilla_zero_projector(n_qubits: int, ancilla_qubits: Sequence[int]) -> np.ndarray:
    """Projector onto basis states whose ``ancilla_qubits`` bits are all zero."""
    dim = 1 << n_qubits
    mask = _mask_of(ancilla_qubits, n_qubits)
    proj = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(dim):
        if (i & mask) == 0:
            proj[i, i] = 1.0
    return proj