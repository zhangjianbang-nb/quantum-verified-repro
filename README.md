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
  parallel_search.py  quantitative parallel search (Appendix E): closed-form
                      rates + GR0 Monte-Carlo model vs the paper's Fig S7c/S8c
scripts/              fast/diagnostic entry points
  llm_discovery_demo.py  lightweight multi-agent discovery demo (paper Sec 1.2):
                      frozen spec -> Qwen4 proposer -> QHL verifier -> critic
                      audit -> wiki-style log of the best verified solution
tests/test_core.py    33 assertions over the library and both algorithms
results/              verification logs produced on an RTX 4090 workstation,
                      incl. llm_discovery_wiki.json written by the demo
paper_src/paper.pdf   the paper (for offline reference)
agents/ experiments/  empty placeholders kept for future extensions
```

## Running

Requires Python 3.10+ and numpy only (no GPU needed; density-matrix checks at
12 qubits are the heaviest part).

```bash
PYTHONPATH=. python tests/test_core.py        # 33 assertions
PYTHONPATH=. python scripts/arcsin_fast.py    # classical spec + arithmetic
PYTHONPATH=. python -m algorithms.arcsin      # full arcsin self-test
PYTHONPATH=. python -m algorithms.grover      # Grover verification + WG convergence
PYTHONPATH=. python -m algorithms.parallel_search  # Appendix E quantitative search
PYTHONPATH=. python scripts/llm_discovery_demo.py  # multi-agent demo, see below
```

The LLM demo is the only entry point with runtime dependencies beyond numpy:
it talks to an OpenAI-compatible Qwen4 server at `http://127.0.0.1:8080` and
reads the API key from `~/.qwen4_key` (never printed). Without that server it
fails fast at the first request; everything else in the repo runs offline.
On success it also writes the full per-round wiki log to
`results/llm_discovery_wiki.json`.

## Verification evidence (RTX 4090, numpy 2.3.5)

All numbers below come from actual runs; raw logs are in `results/`.
Logs are timestamped at the top of each file (all re-run 2026-12-07 after the
post-review fixes).

| Check | Result | Log |
|---|---|---|
| Core library + algorithms unit tests | 33 passed, 0 failed | `results/test_core.log` |
| arcsin classical spec (660 intervals, 16,777,217 grid points) | max err 1.134e-07 <= 1.25e-07 spec | `results/arcsin_full.log` |
| arcsin direct arithmetic (all valid (y,b) inputs) | 144 inputs, 0 failures | `results/arcsin_full.log` |
| arcsin wp / forward-semantics / wp-duality / clean-ancilla | all True (4 representative samples) | `results/arcsin_full.log` |
| arcsin cost model vs Table S2 (9 checks) | all PASS; baseline/non-kickmix ratio 291.9 (paper: 290x) | `results/arcsin_full.log` |
| Grover exact verification (incl. via-wp agreement) | all PASS | `results/grover_selftest.log` |
| Weak-grover rate convergence to r_WG = 1/2 + 1/pi = 0.8183 | r_emp 0.9003 -> 0.8208 as N: 2^6 -> 2^16 | `results/grover_selftest.log` |
| Parallel search: r_BBHT 0.878567 (Eq. 8), r_WG 0.818310 (Eq. 9), r_GW grid (Eq. 10); Fig. S7b anchors 0.942/0.997 (2-decimal figure readings, not equations) | all PASS | `results/parallel_search.log` |
| Find-Any headline: r_GW(1024)/r_WG = 1.2189 | paper: up to 1.22x, PASS | `results/parallel_search.log` |
| Find-All headline: two separate gates -- (a) paper-internal rounding-consistency band ratio 2.57 in [2.50, 3.00], holds by construction (a check of the paper's printed numbers, not of our model); (b) reproduction gate `model_corner_ok`: our independently computed GR0 corner 0.0604 vs paper 0.06, ratio 2.516 in [2.0, 3.0] | both PASS | `results/parallel_search.log` |
| LLM multi-agent discovery demo (Qwen4 proposer + QHL verifier + critic + wiki) | 5/5 assertions PASS; proposer found k=3 (P=0.9613 >= 0.95, 3 queries) in round 1; verifier self-check rejects k=2 (0.9084) and k=4 (0.5817) | `results/llm_discovery.log` |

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
4. **Parallel search: closed-form constants are exact, the GR0 grid is a
   concretization.** The Find-Any numbers (r_BBHT, r_WG, r_GW grid, the 1.22x
   headline) are closed-form reproductions of the paper's Eq. 8/9/10 and are
   asserted to paper precision. The GR0 baseline grid (Fig. S7c) and the
   verified-program grid (Fig. S8c) are read off the paper's 2-decimal figures;
   our Monte-Carlo GR0 model (independent Binomial block loads, descending
   1/sqrt(s) staircase, two-pass schedule) matches 13 of 14 sampled cells to
   within 0.0132, but cell (2, 1024) deviates by 0.056 (ours 0.786 vs paper
   0.73). The paper's prose does not fully pin down the Pass-1 cap search in
   the m << k regime, so this cell is a model reading, not an exact check.
   The 2.57x headline's exact cell is not uniquely identifiable from the
   2-decimal grid; the rounding-consistent band is [2.50, 3.00] and our model
   corner ratio 2.516 lies inside it.
5. **The LLM demo is a lightweight stand-in, not the paper's discovery run.**
   The paper's pipeline runs Gemini agents against the Lean library at research
   scale (virtual conferences, wikis, cross-team lineage). This demo reproduces
   the same closed loop at toy scale: a frozen specification (N=16, one marked
   entry, P >= 0.95), a Qwen4 proposer whose only free choice is the Grover
   iteration count k, the deterministic QHL verifier as referee (the agents
   cannot touch the spec or the verdict), a critic that audits the final
   solution, and a wiki-style log of the best verified solution. In the
   recorded run the proposer found k=3 in round 1; the error-feedback path is
   exercised by the verifier self-check (k=2 and k=4 are rejected) rather than
   by a live rejection, since the model solved the task immediately.

## License

The code in this repository is released under the MIT license (see
[LICENSE](LICENSE)). The paper itself is arXiv open access and is included in
`paper_src/` for offline reference only; its copyright remains with the
authors.