"""aflow_search.py — AFlow (Zhang et al., "AFlow: Automating Agentic Workflow Generation",
ICLR 2025 Oral; official repo FoundationAgents/AFlow) ported onto this engine's round loop as
a new `evidence` kind, `aflow_mcts`.

WHAT WAS VERIFIED AGAINST THE OFFICIAL SOURCE (FoundationAgents/AFlow,
scripts/optimizer.py and scripts/optimizer_utils/data_utils.py; see BASELINES.md for the
full writeup):

  - The official algorithm is NOT textbook UCT/MCTS: there is no tree, no visit counts and no
    backpropagation. `Optimizer.optimize()` is a flat for-loop over `max_rounds` (default 20).
    Each iteration: `get_top_rounds(sample)` builds a pool of previously evaluated workflow
    rounds (deduped by round number, sorted by mean score, round 1 — the seed — always kept
    in the pool); `select_round(pool)` draws ONE parent from that pool with probability
        p_i = lambda*(1/n) + (1-lambda)*softmax(alpha * 100 * score_i),  alpha=0.2, lambda=0.3
    (`_compute_probabilities`, `DEFAULT_ALPHA`/`DEFAULT_LAMBDA`); an LLM ("optimize_llm")
    is asked to write exactly ONE new workflow variant extending that parent, conditioned on
    the parent's current graph/prompt code and its own "experience" log (modifications
    attempted on it before, and whether they helped); the new variant is evaluated on the
    validation set (`evaluate_graph`, averaged over `validation_rounds` repeats, default 5);
    the result is appended to that parent's experience log. `check_convergence` can stop the
    loop early on score plateau, but it is OFF by default (`check_convergence=False`), so the
    default behaviour is simply: run every round, keep every variant as a future parent
    candidate.

  - That selection rule (`get_top_rounds` + `select_round`) is exactly what this module
    reproduces (`_pool` / `_select` below), with the same alpha/lambda defaults. What is
    NOT reproduced line-for-line is `create_graph_optimize_prompt`'s exact prompt template
    and the exact `evaluate_graph` repeat-averaging (we evaluate each new
    variant once on validation, not `validation_rounds` times — see BASELINES.md for
    why, in one line: a fixed, shared, cross-baseline executor-episode budget).

HOW THIS MAPS ONTO THE ENGINE (see driver.py's three small, hasattr-gated hooks around
`round_begin`/`_aflow_forced_base_round`, none of which touch any other evidence kind):

  - AFlow "round" (one workflow variant, scored on validation)  <-> this engine's "round"
    (one committed harness edit, scored on the val sweep). gate: keep_all (every valid edit
    stays in the lineage — this is load-bearing: it is what lets `base_round` reset to ANY
    earlier round, not only the most recent one, so the pool in `_pool` below is always
    reachable via `edit_space.reset_to`).
  - AFlow "graph.py / prompt.py" (the editable workflow code)  <-> this engine's
    harness_code/hooks.py + the markdown components (edit_space: code_hooks, unchanged,
    including its 32,000-char static-audit cap).
  - AFlow "operator catalogue" (Custom/AnswerGenerate/ScEnsemble/...), which is designed for
    single-shot QA/code generation, has NO multi-turn-tool-agent analogue in the official
    repo. We do not invent a fake operator catalogue: the search object is redefined as
    "the next hooks.py/workflow.md edit, in this engine's existing harness representation",
    searched with AFlow's selection algorithm instead of AFlow's operator-graph algorithm.
    This is the one deliberate, necessary departure from a literal port (see
    BASELINES.md, "operator -> harness-edit mapping").
  - AFlow's optimizer LLM (GPT-4 class in the official configs) <-> this engine's shared
    intervener model (qwen38-flash-next, _base.yaml `intervener.model`), unchanged: every
    evidence kind in this file runs through the SAME `run_intervener` call the other
    baselines use, so this requirement needs no special-casing here.
  - AFlow's `max_rounds` (a round budget) <-> this engine does not have a native
    "executor-episode budget" concept, only a round count. `round_begin` below recomputes,
    purely from the journal (`rounds.jsonl`, already written by the shared driver code: no
    new persisted state file), how many executor episodes (train sweep + val sweep + smoke
    attempts + flip-confirm reruns; screening is 0 because this arm's yaml sets
    `search.n_candidates: 1`, matching AFlow generating exactly one variant per round, not a
    best-of-N) have been spent so far, and tells the driver to stop once the configured
    `episode_budget` is crossed. This is an *estimate*, not an exact counter instrumented at
    every sweep() call site (that would require touching the shared sweep()/run_task() code
    paths used by every baseline); see BASELINES.md for the known undercount sources
    (NaN-retry passes inside sweep(), and any round that throws before journaling a partial
    cost).
"""
from __future__ import annotations

import re

from verse.evolution.protocols import EvidenceSource
from verse.evolution.registry import register_component

# AFlow optimizer_utils/data_utils.py DEFAULT_ALPHA / DEFAULT_LAMBDA (verified against the
# official source; see module docstring).
_DEFAULT_ALPHA = 0.2
_DEFAULT_LAMBDA = 0.3

_FRAC_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def _frac(s):
    """Parse a journaled "passed/total" string (e.g. rec['val_score_after']) to (passed, total),
    or None. Same convention as verse/evolution/ledger.py's _frac."""
    m = _FRAC_RE.match(str(s or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


@register_component("evidence", "aflow_mcts")
class AFlowMCTSEvidence(EvidenceSource):
    """AFlow's selection/expansion/evaluation loop, reusing this engine's round as the
    evaluation unit. See the module docstring for the verified mapping.

    round_begin(rnd, history, round0, edit_space, ws_dir, out_dir) -> (stop, forced_base_round)
    is NOT part of the generic EvidenceSource protocol: it is an additional, duck-typed method
    driver.py calls only if the configured evidence component defines it (hasattr-gated,
    exactly like the existing `intervener_tools` extension point), so every other evidence
    kind is unaffected. It must run once, at the very start of each round, before the train
    sweep and before the optimizer's workspace mirror are built:
      - it reconstructs the pool of previously evaluated rounds purely from the journal
        (`history`/`round0`, already passed to every evidence component; no new persisted
        state file — the same "read the journal back" pattern verse/evolution/ledger.py
        already uses for its own render()),
      - it draws this round's parent via AFlow's score-weighted selection,
      - it resets ws_dir to that parent's commit (edit_space.reset_to — the same call
        driver.py's own existing `base_round` branching logic already makes; nothing new is
        spawned or killed),
      - it reports whether the configured executor-episode budget is spent.
    gather(ctx) then reads back the selection round_begin made for ctx.round_idx (stored as
    self._pending; both calls happen in the same round, in the same process, so no cross-call
    persistence is needed) and renders it as the optimizer's evidence report.
    """

    def __init__(self, episode_budget: int, pool_size: int = 5,
                 alpha: float = _DEFAULT_ALPHA, lam: float = _DEFAULT_LAMBDA,
                 seed: int = 42, max_experience_lines: int = 10, max_fail_lines: int = 6):
        self.episode_budget = int(episode_budget)
        self.pool_size = int(pool_size)
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.seed = int(seed)
        self.max_experience_lines = int(max_experience_lines)
        self.max_fail_lines = int(max_fail_lines)
        self._pending = None   # {"round", "pool", "chosen", "spent_before_round"}; see gather()

    # ---- pool reconstruction: AFlow optimizer_utils/data_utils.py get_top_rounds ----
    def _pool(self, history: list, round0: dict, upto_round: int) -> list:
        """{round: node} for round 0 (the seed, scored on its own val sweep) plus every kept
        round < upto_round that reached a val sweep, then the top `pool_size` by score with
        round 0 always included — the same two properties as get_top_rounds (dedup by round
        number; the seed round is never dropped by truncation)."""
        nodes = {}
        v0 = (round0 or {}).get("val_outcomes") or {}
        if v0:
            n = len(v0)
            passed = sum(1 for v in v0.values() if float(v) >= 0.5)
            nodes[0] = {"round": 0, "sha": round0.get("ws_head"),
                        "score": passed / max(1, n), "passed": passed, "n": n}
        for h in history:
            r = h.get("round")
            if not isinstance(r, int) or not (0 < r < upto_round):
                continue
            if not h.get("kept") or not h.get("ws_head"):
                continue            # failed expansion (smoke/degraded/error): no new node
            fr = _frac(h.get("val_score_after"))
            if not fr:
                continue
            passed, n = fr
            nodes[r] = {"round": r, "sha": h["ws_head"],
                        "score": passed / max(1, n), "passed": passed, "n": n}
        ordered = sorted(nodes.values(), key=lambda x: x["score"], reverse=True)
        pool = ordered[: self.pool_size]
        if nodes and 0 not in {p["round"] for p in pool}:
            pool = pool[: max(0, self.pool_size - 1)] + [nodes[0]]
        return pool

    # ---- selection: AFlow optimizer_utils/data_utils.py select_round / _compute_probabilities ----
    def _select(self, pool: list, rnd: int) -> dict | None:
        if not pool:
            return None
        if len(pool) == 1:
            return pool[0]
        import math
        import random
        scores = [p["score"] * 100.0 for p in pool]
        hi = max(scores)
        exp_w = [math.exp(self.alpha * (s - hi)) for s in scores]
        tot = sum(exp_w) or 1.0
        score_prob = [w / tot for w in exp_w]
        uni = 1.0 / len(pool)
        mixed = [self.lam * uni + (1 - self.lam) * sp for sp in score_prob]
        norm = sum(mixed) or 1.0
        mixed = [x / norm for x in mixed]
        # deterministic per (seed, round, pool) so a crash-and-resume mid-round (the round
        # never reaches the journal) re-derives the same pick, like every other piece of state
        # in this engine, which is journal-replay-resumable rather than checkpointed.
        seed_int = (self.seed * 1_000_003 + rnd * 97 + len(pool) * 13
                    + int(sum(scores) * 1000)) & 0xFFFFFFFF
        idx = random.Random(seed_int).choices(range(len(pool)), weights=mixed, k=1)[0]
        return pool[idx]

    # ---- executor-episode budget: reconstructed from the journal, see module docstring ----
    def _spent(self, history: list, round0: dict) -> int:
        spent = len((round0 or {}).get("val_outcomes") or {}) \
            + len((round0 or {}).get("train_outcomes") or {})
        for h in history:
            if not isinstance(h.get("round"), int):
                continue
            # train sweep: this arm forces a fresh one every round (driver.py's `aflow_on`),
            # because round_begin may reset ws_dir to a different parent every round; its
            # size is the train_score denominator this engine always journals.
            fr_t = _frac(h.get("train_score"))
            if fr_t:
                spent += fr_t[1]
            # smoke attempts: each logged "stage": "smoke" entry is one executor episode on
            # the fixed smoke instance, whether it passed or crashed (see smoke_with_repair).
            spent += sum(1 for e in (h.get("smoke_log") or []) if e.get("stage") == "smoke")
            # val sweep: only charged if the round actually reached it (val_coverage is set
            # right after a successful val sweep, before the degraded-sweep check).
            if h.get("val_coverage") is not None:
                fr_v = _frac(h.get("val_score_after"))
                if fr_v:
                    spent += fr_v[1]
            # flip confirmation: one rerun per journaled entry.
            spent += len(h.get("flip_confirm") or [])
            # screening is not charged: this arm's yaml sets search.n_candidates: 1, under
            # which _screen_candidates returns immediately with no sweep (0 cost) — matching
            # AFlow generating exactly one variant per round, not a best-of-N.
        return spent

    def round_begin(self, rnd: int, history: list, round0: dict, edit_space, ws_dir: str,
                    out_dir: str):
        """Called once at the very start of round `rnd`, before anything else in the round
        body runs. Returns (stop: bool, forced_base_round: int | None)."""
        spent = self._spent(history, round0)
        if spent >= self.episode_budget:
            self._pending = None
            return True, None
        pool = self._pool(history, round0, rnd)
        chosen = self._select(pool, rnd)
        if chosen is None:
            self._pending = None
            return False, None
        if chosen.get("sha") and edit_space.head(ws_dir) != chosen["sha"]:
            edit_space.reset_to(ws_dir, chosen["sha"])
        self._pending = {"round": rnd, "pool": pool, "chosen": chosen,
                         "spent_before_round": spent}
        return False, chosen["round"]

    def gather(self, ctx):
        pend = self._pending if (self._pending
                                 and self._pending["round"] == ctx.round_idx) else None
        if pend is None:
            # defensive only: should not happen when this evidence kind is wired through
            # driver.py's round_begin hook (see module docstring); fails open with a report
            # that says so, rather than crashing the round.
            return ("AFLOW-MCTS: round_begin was not called for this round (driver wiring "
                    "problem) — no parent selection is available; propose from the workspace "
                    "as given.", [])
        chosen, pool = pend["chosen"], pend["pool"]

        pool_lines = [
            f"- round {p['round']}: val {p['passed']}/{p['n']} ({p['score']:.3f})"
            + ("  <- SELECTED PARENT this round" if p["round"] == chosen["round"] else "")
            for p in pool
        ]

        # "experience" at the selected parent: every earlier round that extended it, and the
        # outcome (AFlow's experience_utils.create_experience_data / update_experience).
        children = [h for h in ctx.history
                   if isinstance(h.get("round"), int) and h.get("base_round") == chosen["round"]]
        exp_lines = []
        for h in children[-self.max_experience_lines:]:
            fr = _frac(h.get("val_score_after"))
            outcome = (f"val {fr[0]}/{fr[1]}" if fr else
                      (h.get("verdict") or {}).get("label", "no score (failed expansion)"))
            exp_lines.append(f"  - round {h.get('round')}: "
                             f"{(h.get('description') or '')[:160]} -> {outcome}")

        # a few concrete current failures at the selected parent (train split), so the
        # optimizer has something to point the edit at beyond a bare score.
        from verse.evolution.evidence import _last_error_line
        outcomes = ctx.train_outcomes or {}
        fails = [t for t, v in outcomes.items() if v < 0.5][: self.max_fail_lines]
        fail_lines = [f"  - {tid}: {_last_error_line(ctx.fail_transcripts.get(tid, [])) or '(no error line)'}"
                     for tid in fails if tid in ctx.fail_transcripts]

        report = (
            "AFLOW-MCTS SEARCH STATE (ported from FoundationAgents/AFlow's optimizer loop onto "
            "this engine's round; see BASELINES.md for the exact mapping and what is "
            "and is not a literal reproduction).\n"
            f"Executor-episode budget: ~{pend['spent_before_round']}/{self.episode_budget} "
            "spent before this round (train sweep + val sweep + smoke + flip-confirm; "
            "screening is 0 because n_candidates=1).\n\n"
            f"Candidate pool this round (top {self.pool_size} previously evaluated harness "
            "variants by validation score; round 0 is the unedited seed harness and is never "
            "dropped by the pool's size cap):\n" + "\n".join(pool_lines) + "\n\n"
            f"SELECTED PARENT: round {chosen['round']} (val {chosen['passed']}/{chosen['n']}, "
            f"{chosen['score']:.3f}). This pick is algorithmic — a score-weighted random "
            "sample over the pool above, mixed with a uniform term so weaker nodes are still "
            "occasionally revisited (AFlow's select_round / _compute_probabilities: "
            f"p_i = {self.lam:g}*(1/n) + {1 - self.lam:g}*softmax({self.alpha:g}*100*score_i)) "
            "— it is not your choice to make. The workspace you can read right now IS round "
            f"{chosen['round']}'s harness (hooks.py / system_prompt.md / workflow.md etc. as "
            f"they stood after that round). Propose exactly ONE new edit on top of it: AFlow "
            "generates exactly one new workflow variant per MCTS iteration, never a best-of-N "
            "batch, and this round carries that through (n_candidates=1 — there is no "
            "screening stage after your proposal).\n\n"
            f"EXPERIENCE AT THIS PARENT (earlier attempts to extend round {chosen['round']} "
            "and what happened to them):\n"
            + ("\n".join(exp_lines) if exp_lines
               else f"  (none yet — you are the first attempt to extend round {chosen['round']})")
            + "\n\nCURRENT FAILURES AT THIS PARENT (train split, this round's fresh sweep):\n"
            + ("\n".join(fail_lines) if fail_lines else "  (no train failures recorded)")
        )
        return report, []
