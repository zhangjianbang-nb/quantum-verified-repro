"""Lightweight multi-agent discovery demo (paper Sec. 1.2 / Fig. 1a).

Pipeline: a frozen specification -> an LLM Proposer agent proposes a Grover
search program (its only free choice: the iteration count k) -> a
deterministic QHL verifier checks the assertion and the cost -> failed
candidates are fed back to the Proposer -> a Critic agent audits the final
solution (the paper's "conference critique" role) -> a wiki-style log records
every round and the best verified solution.

The verifier is the referee: the LLM cannot modify the specification, the
library, or the verdict. This mirrors the paper's anti-loophole design where
an external verifier checks every submission against a frozen specification.

Runs against the local Qwen4 server on the RTX 4090 (OpenAI-compatible API,
key read from ~/.qwen4_key; never printed).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qhl.states import CQState
from qhl.language import (QSet, Apply, Measure, seq, oracle_phase_flip,
                          apply_grover_diffusion)
from qhl.resources import oracle_cost_model, expected_cost
from algorithms.grover import (hadamard_n, uniform_state,
                               grover_iteration_unitary, full_basis_kraus)

# --------------------------------------------------------------------------- #
# Frozen specification (agents cannot touch this)
# --------------------------------------------------------------------------- #
N_QUBITS = 4                       # N = 16 database entries
MARKED = [3]                       # exactly one marked entry, index 3
THRESHOLD = 0.95                   # P(find marked) >= 0.95
MAX_K = 8                          # iteration budget
MAX_ROUNDS = 3                     # feedback loop budget

API_URL = "http://127.0.0.1:8080/v1/chat/completions"


def _api_key() -> str:
    path = os.path.expanduser("~/.qwen4_key")
    with open(path) as f:
        return f.read().strip()


def call_llm(messages, timeout: int = 180) -> str:
    req = urllib.request.Request(
        API_URL,
        data=json.dumps({
            "model": "qwen4",
            "messages": messages,
            "temperature": 0.7,
            # Qwen4 is a thinking model: reasoning_content is emitted before
            # the answer, so the budget must cover both (400 was exhausted by
            # the reasoning and left content empty).
            "max_tokens": 3000,
        }).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + _api_key()},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"]


def extract_json(text: str):
    """Pull the first JSON object out of an LLM reply."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# --------------------------------------------------------------------------- #
# Deterministic verifier (the referee)
# --------------------------------------------------------------------------- #
def verify_candidate(k: int) -> dict:
    """Check a candidate program: success probability + oracle-query cost.

    Probability: P(k) = sum over marked entries of |<x| G^k |s>|^2, with
    G = D O the Grover iteration unitary (N = 16, computed exactly).
    Cost: expected oracle queries via the library's costed semantics, which
    charges exactly one query per ``apply oracle`` inside the k iterations.
    """
    G = grover_iteration_unitary(MARKED, N_QUBITS)
    v = uniform_state(N_QUBITS).astype(np.complex128)
    for _ in range(k):
        v = G @ v
    p_marked = float(sum(abs(v[x]) ** 2 for x in MARKED))

    oracle = oracle_phase_flip(MARKED, N_QUBITS)
    diffusion = apply_grover_diffusion(N_QUBITS, MARKED)
    prog = seq(*([QSet(), Apply(hadamard_n(N_QUBITS))]
                 + [Apply(oracle), Apply(diffusion)] * k
                 + [Measure(0, full_basis_kraus(N_QUBITS))]))
    cost = expected_cost(prog, CQState.pure(uniform_state(N_QUBITS), N_QUBITS),
                         oracle_cost_model(oracle))
    return {
        "k": int(k),
        "p_marked": p_marked,
        "assertion_ok": bool(p_marked >= THRESHOLD),
        "queries": float(cost),
    }


def verifier_self_check() -> bool:
    """The verifier itself must be correct before it judges anyone."""
    r2 = verify_candidate(2)
    r3 = verify_candidate(3)
    r4 = verify_candidate(4)
    print(f"[self-check] k=2: P={r2['p_marked']:.4f} queries={r2['queries']:.0f} "
          f"assertion={r2['assertion_ok']}")
    print(f"[self-check] k=3: P={r3['p_marked']:.4f} queries={r3['queries']:.0f} "
          f"assertion={r3['assertion_ok']}")
    print(f"[self-check] k=4: P={r4['p_marked']:.4f} queries={r4['queries']:.0f} "
          f"assertion={r4['assertion_ok']}")
    ok = (not r2["assertion_ok"]) and r3["assertion_ok"] and (not r4["assertion_ok"])
    print(f"[self-check] verifier correct: {ok}")
    return ok


# --------------------------------------------------------------------------- #
# Agent prompts
# --------------------------------------------------------------------------- #
PROPOSER_SYSTEM = (
    "You are the Proposer agent in a formally verified quantum program "
    "discovery pipeline. A deterministic verifier judges every proposal "
    "against a frozen specification; you cannot change the specification.\n"
    f"Frozen specification: a {N_QUBITS}-qubit register over N = {1 << N_QUBITS} "
    f"database entries with exactly one marked entry (index {MARKED[0]}). "
    f"Propose a Grover search program that finds the marked entry with "
    f"probability >= {THRESHOLD}.\n"
    "Program shape (fixed): prepare the uniform superposition, apply k Grover "
    "iterations (each iteration = 1 oracle query + diffusion), then measure. "
    "Your only free choice is the iteration count k, an integer in [1, 8]. "
    "Cost axis: oracle queries = k. Minimize cost subject to the probability "
    "constraint.\n"
    'Respond with ONLY a JSON object: {"k": <int>, "reason": "<one sentence>"}.'
)

FEEDBACK_TEMPLATE = (
    "The verifier rejected your previous proposal:\n{verdict}\n"
    f"The constraint is P(find marked) >= {THRESHOLD} and cost = oracle queries. "
    "Propose a new k. Respond with ONLY a JSON object with keys k and reason."
)

CRITIC_SYSTEM = (
    "You are the Critic agent. An independent verifier has audited the final "
    "candidate. Your job (the paper's conference-critique role) is to check "
    "that the proposer's reasoning matches the verifier's numbers and that the "
    "solution is cost-optimal (smallest k satisfying the constraint).\n"
    'Respond with ONLY a JSON object: {"agree": true/false, "comment": "<one sentence>"}.'
)


def run_discovery(verbose: bool = True) -> dict:
    """Run the proposer/verifier/critic/wiki loop. Returns the run record."""
    wiki: list = []
    feedback = ""
    final: dict | None = None
    t0 = time.time()

    for rnd in range(1, MAX_ROUNDS + 1):
        if verbose:
            print(f"\n--- round {rnd}/{MAX_ROUNDS} ---")
        msgs = [{"role": "system", "content": PROPOSER_SYSTEM}]
        if feedback:
            msgs.append({"role": "user", "content": FEEDBACK_TEMPLATE.format(verdict=feedback)})
        reply = call_llm(msgs)
        if verbose:
            print(f"[proposer] {reply.strip()[:200]}")
        obj = extract_json(reply)
        if obj is None or "k" not in obj:
            # one retry with a stricter instruction
            msgs.append({"role": "user", "content": "Respond with ONLY the JSON object."})
            reply = call_llm(msgs)
            obj = extract_json(reply)
            if verbose:
                print(f"[proposer retry] {reply.strip()[:200]}")
        if obj is None or "k" not in obj:
            wiki.append({"round": rnd, "error": "unparseable proposer reply",
                         "reply": reply[:300]})
            feedback = "Your reply was not a JSON object with key k. Try again."
            continue

        try:
            k = int(obj["k"])
        except (TypeError, ValueError):
            wiki.append({"round": rnd, "error": "k not an integer", "reply": str(obj)[:300]})
            feedback = "k must be an integer."
            continue
        if not (1 <= k <= MAX_K):
            wiki.append({"round": rnd, "error": f"k={k} out of range [1,{MAX_K}]",
                         "reply": str(obj)[:300]})
            feedback = f"k must be in [1, {MAX_K}]."
            continue

        v = verify_candidate(k)
        entry = {"round": rnd, "proposed": obj, "verifier": v,
                 "wall_s": round(time.time() - t0, 1)}
        wiki.append(entry)
        if verbose:
            print(f"[verifier] k={v['k']}: P={v['p_marked']:.4f} "
                  f"queries={v['queries']:.0f} assertion_ok={v['assertion_ok']}")

        if v["assertion_ok"]:
            final = v
            final["round"] = rnd
            break
        feedback = (f"k={v['k']} gives P(find marked) = {v['p_marked']:.4f}, "
                    f"below the required {THRESHOLD}. Cost = {v['queries']:.0f} "
                    f"oracle queries. Choose a larger k.")

    # Critic audits the final solution (or the last failure).
    audit = None
    if final is not None:
        msgs = [
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": (
                f"Proposer chose k={final['k']} (round {final['round']}). "
                f"Verifier: P={final['p_marked']:.4f} >= {THRESHOLD} "
                f"(assertion_ok={final['assertion_ok']}), "
                f"oracle queries={final['queries']:.0f}. "
                f"Proposer reason: {wiki[-1]['proposed'].get('reason', '')}"
            )},
        ]
        reply = call_llm(msgs)
        audit = extract_json(reply)
        if verbose:
            print(f"\n[critic] {reply.strip()[:200]}")

    # Wiki: best verified solution across all rounds.
    best = None
    for e in wiki:
        v = e.get("verifier")
        if v and v["assertion_ok"] and (best is None or v["queries"] < best["queries"]):
            best = v
    record = {
        "spec": {"n_qubits": N_QUBITS, "marked": MARKED, "threshold": THRESHOLD,
                 "max_k": MAX_K},
        "rounds": len(wiki),
        "final": final,
        "critic_audit": audit,
        "best_verified": best,
        "wiki": wiki,
        "wall_s": round(time.time() - t0, 1),
    }
    if verbose:
        print(f"\n=== wiki ===")
        print(f"rounds used: {record['rounds']}/{MAX_ROUNDS}")
        if best:
            print(f"best verified: k={best['k']} P={best['p_marked']:.4f} "
                  f"queries={best['queries']:.0f}")
        else:
            print("best verified: NONE (no candidate passed)")
        if audit:
            print(f"critic: agree={audit.get('agree')} {audit.get('comment', '')[:120]}")
    return record


def main() -> None:
    print("=== LLM multi-agent discovery demo (Qwen4 on RTX 4090) ===")
    print(f"frozen spec: N={1 << N_QUBITS}, marked={MARKED}, "
          f"P >= {THRESHOLD}, k in [1, {MAX_K}], max rounds {MAX_ROUNDS}\n")

    ok_self = verifier_self_check()
    print()

    rec = run_discovery()

    # Persist the full wiki log (spec, per-round candidates + verifier
    # verdicts, final solution, critic audit) so the demo output is
    # auditable after the fact, not just in the console transcript.
    results_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    wiki_path = os.path.join(results_dir, "llm_discovery_wiki.json")
    with open(wiki_path, "w") as f:
        json.dump(rec, f, indent=2, ensure_ascii=False)
    print(f"\nwiki log written to {wiki_path}")

    r1 = ok_self
    r2 = rec["final"] is not None and rec["final"]["assertion_ok"]
    r3 = rec["critic_audit"] is not None
    r4 = any(e.get("verifier") for e in rec["wiki"])
    # r5: the loop terminated properly -- either it produced a final solution
    # (early exit on a verified candidate) or it consumed its full round
    # budget.  ``rounds >= 1`` alone would be vacuously true.
    r5 = rec["final"] is not None or rec["rounds"] >= MAX_ROUNDS
    print()
    print(f"r1 verifier self-check:        {r1}")
    print(f"r2 final solution verified:    {r2}")
    print(f"r3 critic audit parsed:        {r3}")
    print(f"r4 at least one verifier run:  {r4}")
    print(f"r5 loop completed:             {r5}")
    all_pass = all([r1, r2, r3, r4, r5])
    print(f"\nLLM_DISCOVERY_ALL_PASS = {all_pass}")


if __name__ == "__main__":
    main()