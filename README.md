# Reproduction: Discovering Formally Verified Quantum Programs with AI

A from-scratch Python/numpy reproduction of the verification library and the
verified quantum programs from

> Shirobokov, Jaderberg, et al. (Google DeepMind & Google Quantum AI),
> *Discovering formally verified quantum programs with AI*,
> [arXiv:2611.09822](https://arxiv.org/abs/2611.09822).

The original library is written in Lean 4. This repository re-implements the
same concepts in Python so the reasoning pipeline is runnable and auditable
without a Lean toolchain: quantum states, assertions, a while-language for
quantum programs, forward semantics, weakest preconditions (wp), Hoare
triples, Clifford+T circuits, resource counting, and the clean-subroutine
realization relation.

## Layout

```
qhl/                  the verification library (Python re-implementation)
  states.py           CQState: lists of branch density operators
  assertions.py       assertions and expectations (paper Eq. 1)
  language.py         QProg while-language (Skip/Seq/If/While/Apply/...)
  semantics.py        forward semantics (interp)
  wp.py               weakest precondition, Hoare total triples
  gates.py            Clifford+T gate set
  circuits.py         circuits, dynamic circuits, resource counting
  resources.py        cost model constants (Table S2), expected cost
  hoare.py            Hoare-triple helpers
algorithms/
  grover.py           Grover search as a verified program (exact + weak-grover)
  arcsin.py           fixed-point arcsin subroutine (paper Appendix F)
scripts/              fast/diagnostic entry points
tests/test_core.py    32 assertions over the library and both algorithms
results/              verification logs produced on an RTX 4090 workstation
paper_src/paper.pdf   the paper (for offline reference)
```

## Running

Requires Python 3.10+ and numpy only (no GPU needed; density-matrix checks at
12 qubits are the heaviest part).

```bash
PYTHONPATH=. python tests/test_core.py        # 32 assertions
PYTHONPATH=. python scripts/arcsin_fast.py    # classical spec + arithmetic
PYTHONPATH=. python -m algorithms.arcsin      # full arcsin self-test
PYTHONPATH=. python -m algorithms.grover      # Grover verification + WG convergence
```

## Verification evidence (RTX 4090, numpy 2.3.5)

All numbers below come from actual runs; raw logs are in `results/`.

| Check | Result | Log |
|---|---|---|
| Core library + algorithms unit tests | 32 passed, 0 failed | `results/test_core.log` |
| arcsin classical spec (660 intervals, 16,777,217 grid points) | max err 1.134e-07 <= 1.2e-07 spec | `results/arcsin_full.log` |
| arcsin direct arithmetic (all valid (y,b) inputs) | 144 inputs, 0 failures | `results/arcsin_full.log` |
| arcsin wp / forward-semantics / wp-duality / clean-ancilla | all True (4 representative samples) | `results/arcsin_full.log` |
| arcsin cost model vs Table S2 (9 checks) | all PASS; baseline/non-kickmix ratio 291.9 (paper: 290x) | `results/arcsin_full.log` |
| Grover exact verification (incl. via-wp agreement) | all PASS | `results/grover_selftest.log` |
| Weak-grover rate convergence to r_WG = 1/2 + 1/pi = 0.8183 | r_emp 0.9003 -> 0.8208 as N: 2^6 -> 2^16 | `results/grover_selftest.log` |

## Honest disclosures

1. **440 -> 660 intervals.** The paper's Appendix F fits a piecewise quadratic
   over 440 intervals to meet `max |z(y) - arcsin(y)| <= 1.25e-7`. Under a
   Lawson-style minimax construction the quadratic lower bound for that first
   interval width is 2.351e-07, above the spec, and a least-squares fit on the
   paper's 440 intervals reaches 3.762e-07 (fails). We therefore use 660
   intervals of the same structure, reaching 1.134e-07 (passes). This tension
   is computed and asserted in-code by `verify_paper_interval_tension()`.
2. **Library checks use 4 representative samples.** The wp / forward /
   duality / clean-ancilla checks each cost cubic matrix algebra per sample
   (4096-dim density operators at 12 qubits), so a full sweep over all
   (y, b) patterns is intractable in Python. Exhaustive *arithmetic* coverage
   over all valid inputs is provided by `direct_arithmetic_check()` (144
   inputs, no matrices); the library-level Hoare checks run on a spread-out
   subset of 4 samples that span different y and b patterns.
3. **Re-implementation, not the original code.** This is an independent Python
   re-implementation of the paper's concepts; it is not the Lean 4 library,
   and it does not inherit Lean's kernel-level guarantees. "Verified" here
   means the same Hoare-style reasoning pipeline, checked numerically.
4. **Not yet included:** the quantitative parallel-search headline numbers
   (Find-Any 1.22x, Find-All 2.57x) and the LLM multi-agent discovery demo.

## License

The paper itself is arXiv open access. No license is asserted for the code
here beyond the repository's default.