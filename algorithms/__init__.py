"""Quantum algorithms from arXiv:2611.09822 implemented as *verified programs*.

Each submodule builds a concrete algorithm on top of the :mod:`qhl` library and
discharges its correctness/cost specification numerically (Hoare triples, the
expect-wp duality, and oracle / spacetime resource counting), mirroring the
paper's Lean verification pipeline:

* :mod:`algorithms.grover`     -- parallel Grover search, weak measurement (Eq. 6),
  the WG weakly measured loop (Eq. 9), repeat-until-success Grover, and the
  exact weak-measurement calibration.
* :mod:`algorithms.arithmetic` -- modular increment / addition as verified programs.
* :mod:`algorithms.qft`        -- quantum Fourier transform (unitary + circuit).
* :mod:`algorithms.arcsin`     -- fixed-point arcsin state preparation (Sec. 2.2).
"""

from . import grover  # noqa: F401

__all__ = ["grover"]