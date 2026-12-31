"""gepa_search.py — GEPA (Agrawal, Khattab, Klein, Zaharia 2025, "GEPA: Reflective Prompt
Evolution Can Outperform Reinforcement Learning", arXiv:2507.19457; official repo gepa-ai/gepa)
reimplemented inside this engine's single-workspace round loop, the same way evidence.py's
pull_explore/pull_digest reimplement Meta-Harness/HarnessX, ledger.py reimplements RRSI, and
aflow_search.py (this file's sibling) reimplements AFlow: GEPA's own engine
(gepa.core.engine.GEPAEngine.run, from github.com/gepa-ai/gepa) is NOT run — this engine's
driver.py round loop is — but every GEPA-specific decision (which archived candidate to mutate
next, whether a mutation is accepted) is computed with the SAME algorithms GEPA's engine uses,
reading only this run's own journal (rounds.jsonl / round0), the way ledger.py and
aflow_search.py already do.

What is a faithful port vs. an approximation is spelled out in BASELINES.md at the repo root.

Three pieces, matching GEPA's three moving parts, wired onto the two duck-typed, hasattr-gated
extension points aflow_search.py introduced (driver.py's round loop; see BASELINES.md
section on driver changes for the one additional hunk this baseline needed beyond those two):

  1. round_begin(rnd, history, round0, edit_space, ws_dir, out_dir) -> (stop, forced_base_round)
     Candidate archive + Pareto-frontier parent selection, GEPA's
     gepa.core.state.GEPAState (program_at_pareto_front_valset) and
     gepa.strategies.candidate_selector.ParetoCandidateSelector, reimplemented by replaying
     THIS run's own journal: round0's val_outcomes is candidate 0 (the seed); each later round
     that reached a gate verdict (i.e. was not NO_COMMIT / INVALID / a degraded sweep) is one
     more archived candidate, its full per-task val vector reconstructed from the verdict's
     fixed/regressed lists (the same replay driver.py itself does on resume — see
     run_evolution's "On resume ..." comment — and the same "read the journal back" pattern
     ledger.py's render() and aflow_search.py's _pool() already use). remove_dominated_programs
     and select_program_candidate_from_pareto_front below are ported near-verbatim from
     gepa.gepa_utils (MIT License, Copyright (c) 2025 Lakshya A Agrawal and the GEPA
     contributors, https://github.com/gepa-ai/gepa/blob/main/src/gepa/gepa_utils.py). Unlike
     AFlow's get_top_rounds, GEPA's own selector does NOT truncate the archive to a fixed pool
     size, so neither does this: the full set of every archived candidate competes for the
     Pareto frontier every round, exactly as gepa.core.state.GEPAState.program_candidates does.
     Also carries GEPA's max_metric_calls budget: an episode-spend estimate reconstructed from
     the journal (aflow_search.AFlowMCTSEvidence._spent's exact pattern, extended with this
     arm's own reflection-minibatch cost) triggers round_begin's stop=True once
     self.episode_budget is crossed.

  2. gather(ctx) -> (report, claims)   [the standard EvidenceSource interface]
     Reflective-dataset evidence: samples this round's reflection minibatch from the
     Pareto-selected parent's train outcomes (round_begin already reset ws_dir to that
     parent, so ctx.train_outcomes already describes it), renders GEPA-style per-task feedback
     (adapted from gepa.core.adapter.GEPAAdapter.make_reflective_dataset's documented record
     schema: Inputs / Generated Outputs / Feedback), and names the ONE harness component this
     round's mutation should touch (GEPA's RoundRobinReflectionComponentSelector, GEPA's own
     default module_selector). Stashes the minibatch and the parent's score on it in
     ctx.extra["gepa_minibatch"] for minibatch_gate below, because that check runs later in the
     SAME round (after the optimizer episode), once the mutated candidate exists.

  3. minibatch_gate(ctx, proposal, edit_space, ws_dir, rdir, rnd, insts_by_tid, executor, conc)
     Minibatch accept/reject: reimplements GEPA's default StrictImprovementAcceptance. The
     mutated harness is evaluated ONLY on the reflection minibatch (reusing driver.sweep — the
     same executor-episode path every other method uses, never a new one) and is accepted iff
     its score on that minibatch strictly exceeds the parent's (already known for free from
     this round's train sweep). A rejected candidate never reaches the smoke check or the
     (expensive) validation sweep, exactly as an unaccepted GEPA child never gets a full
     valset eval. This is the one piece with no AFlow precedent (AFlow accepts every generated
     variant unconditionally — see aflow_search.py's docstring, "keep every variant as a future
     parent candidate"), so it is the one genuinely new driver.py hunk this baseline adds
     (hasattr(evidence_src, "minibatch_gate"), mirroring round_begin's existing pattern).
"""
from __future__ import annotations

import os
import random
import re
import shutil

from verse.claims import Claim
from verse.evolution.evidence import materialize_run_dir, _last_error_line, _tail
from verse.evolution.protocols import EvidenceSource
from verse.evolution.registry import register_component

# The GEPA candidate = dict[component_name, component_text] in the official engine. Here a
# "component" is one of this engine's own editable files (verse/workspace.py's COMPONENTS7),
# fixed at round 0 and cycled round-robin (GEPA's default module_selector="round_robin"),
# matching the deliverable's explicit scope: system_prompt.md, workflow.md and the executable
# harness_code/hooks.py. memory.md is included because, unlike the other five COMPONENTS7
# members (tool_notes/skills/middleware/subagents — each "one of N files in a directory", a
# convention GEPA's dict[str, str] candidate shape has no analogue for), it is a single file
# that maps onto a GEPA component directly. See BASELINES.md for the full discussion of
# what GEPA is allowed to edit here and why code_hooks's 32,000-character static-audit cap does
# not materially constrain a method that, unlike the code-editing baselines, is not expected to
# spend most of its edits on harness_code/hooks.py in the first place.
DEFAULT_COMPONENTS = ("system_prompt.md", "workflow.md", "memory.md", "harness_code/hooks.py")

_FRAC_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def _frac(s):
    """Parse a journaled "passed/total" string (e.g. rec['val_score_after']) to (passed, total),
    or None. Same convention as aflow_search.py's _frac / ledger.py's _frac."""
    m = _FRAC_RE.match(str(s or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


# ---------------------------------------------------------------------------
# 1a. Pareto archive reconstruction + selection math (pure functions, no I/O)
# ---------------------------------------------------------------------------

def rebuild_val_archive(round0: dict, history: list) -> tuple:
    """Replay this run's own journal into GEPA's program pool: one full per-task val-outcome
    vector per archived candidate. Candidate 0 is round0 (the seed harness). A later round
    enters the archive iff its gate verdict carries fixed/regressed lists (every gate in
    gates.py computes these from a real validation sweep); NO_COMMIT, INVALID and
    coverage-degraded rounds never reached the gate and so are not archive members — the same
    criterion GEPA uses (only a minibatch-accepted child gets a full valset eval and a pool
    slot). The reconstruction is exact regardless of which parent a round branched from: the
    gate's "before" is always the single running val_out the driver maintains, so fixed/
    regressed plus that running baseline fully determine the round's own absolute val vector —
    it does not assume (or require) a linear lineage.

    Returns (vectors, shas, rounds): index-aligned lists; vectors[i] is a {task_id: phi} dict,
    shas[i] the workspace commit that produced it, rounds[i] the driver.py round number (0 for
    the seed).
    """
    seed_vec = dict((round0 or {}).get("val_outcomes") or {})
    vectors, shas, rounds = [seed_vec], [(round0 or {}).get("ws_head")], [0]
    running = dict(seed_vec)
    for h in sorted((history or []), key=lambda h: h.get("round", 0)):
        v = h.get("verdict") or {}
        if "fixed" not in v and "regressed" not in v:
            continue  # NO_COMMIT / INVALID / degraded sweep — GEPA never pools these either
        cand = dict(running)
        for t in v.get("fixed", []):
            cand[t] = 1.0
        for t in v.get("regressed", []):
            cand[t] = 0.0
        vectors.append(cand)
        shas.append(h.get("ws_head"))
        rounds.append(h.get("round"))
        if h.get("kept"):
            running = cand
    return vectors, shas, rounds


def pareto_front_mapping(vectors: list) -> dict:
    """GEPA's program_at_pareto_front_valset for frontier_type="instance" (the GEPA default):
    {task_id: {candidate indices tied for the best score on that task}}."""
    tasks = vectors[0].keys() if vectors else ()
    front = {}
    for tid in tasks:
        best = max(v.get(tid, float("-inf")) for v in vectors)
        front[tid] = {i for i, v in enumerate(vectors) if v.get(tid, float("-inf")) == best}
    return front


def tracked_scores(vectors: list) -> list:
    """GEPA's per_program_tracked_scores (program_full_scores_val_set): each candidate's mean
    val score, used only to break dominance ties (remove_dominated_programs), never to pick
    the parent directly — that is what makes this Pareto selection and not greedy
    hill-climbing."""
    return [sum(v.values()) / len(v) if v else float("-inf") for v in vectors]


def remove_dominated_programs(program_at_pareto_front, scores=None):
    """Ported near-verbatim from gepa.gepa_utils.remove_dominated_programs (MIT License,
    Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors; see module docstring for
    the source URL and commit). A program is dropped from its fronts only while every front it
    covers still has another survivor, processed lowest-scored-first so a sole survivor is
    always kept."""
    program_fronts: dict = {}
    remaining_counts: dict = {}
    for key, front in program_at_pareto_front.items():
        remaining_counts[key] = len(front)
        for p in front:
            program_fronts.setdefault(p, []).append(key)

    dominated: set = set()
    programs = list(program_fronts)
    if scores is None:
        scores = dict.fromkeys(programs, 1)
    programs = sorted(programs, key=lambda x: scores[x], reverse=False)

    for y in programs:
        fronts = program_fronts[y]
        if all(remaining_counts[key] > 1 for key in fronts):
            dominated.add(y)
            for key in fronts:
                remaining_counts[key] -= 1

    dominators = {p for p in programs if p not in dominated}
    return {val_id: {p for p in front if p in dominators}
            for val_id, front in program_at_pareto_front.items()}


def select_program_candidate_from_pareto_front(pareto_front_programs: dict,
                                               tracked_scores_: list,
                                               rng: random.Random) -> int:
    """Ported near-verbatim from gepa.gepa_utils.select_program_candidate_from_pareto_front
    (same license/source as remove_dominated_programs): prune dominated programs from the
    per-task frontier, then sample uniformly from the (task-count-weighted) multiset of
    survivors — GEPA's actual "genetic-pareto" selection step."""
    pruned = remove_dominated_programs(pareto_front_programs, scores=tracked_scores_)
    freq: dict = {}
    for front in pruned.values():
        for idx in front:
            freq[idx] = freq.get(idx, 0) + 1
    sampling_list = [idx for idx, f in freq.items() for _ in range(f)]
    assert sampling_list, "pareto front produced no candidates to sample from"
    return rng.choice(sampling_list)


# ---------------------------------------------------------------------------
# 1b + 2 + 3: the evidence component
# ---------------------------------------------------------------------------

@register_component("evidence", "gepa_reflective")
class GepaReflectiveEvidence(EvidenceSource):
    """GEPA reflective-mutation evidence. See the module docstring for how its three methods
    (round_begin / gather / minibatch_gate) map onto GEPA's own three moving parts and onto
    driver.py's existing (round_begin) and one new (minibatch_gate) hasattr-gated extension
    points.
    """

    def __init__(self, episode_budget: int, minibatch_size: int = 4,
                 components: list | None = None, acceptance: str = "strict", seed: int = 42):
        self.episode_budget = int(episode_budget)
        self.minibatch_size = int(minibatch_size)
        self.components = list(components or DEFAULT_COMPONENTS)
        self.acceptance = str(acceptance)  # "strict" (default) | "improvement_or_equal"
        self.seed = int(seed)
        self._pending = None  # {"round", "chosen_round", "component", "archive_size"}

    # ---- executor-episode budget: reconstructed from the journal (aflow_search.py's
    # AFlowMCTSEvidence._spent pattern, plus this arm's own minibatch cost) ----
    def _spent(self, history: list, round0: dict) -> int:
        spent = len((round0 or {}).get("val_outcomes") or {}) \
            + len((round0 or {}).get("train_outcomes") or {})
        for h in history:
            if not isinstance(h.get("round"), int):
                continue
            fr_t = _frac(h.get("train_score"))
            if fr_t:
                spent += fr_t[1]
            spent += sum(1 for e in (h.get("smoke_log") or []) if e.get("stage") == "smoke")
            if h.get("val_coverage") is not None:
                fr_v = _frac(h.get("val_score_after"))
                if fr_v:
                    spent += fr_v[1]
            spent += len(h.get("flip_confirm") or [])
            # the reflection-minibatch child eval (minibatch_gate): spent whether the mutation
            # was accepted or rejected; 0 on rounds that never reached it (episode_failed, no
            # proposal at all).
            spent += len((h.get("gepa_minibatch") or {}).get("tids") or [])
            # screening is not charged: this arm's yaml sets search.n_candidates: 1, under
            # which _screen_candidates returns immediately with no sweep (0 cost) — matching
            # GEPA's SingleMutationSampling default (one child per iteration, no best-of-N).
        return spent

    def round_begin(self, rnd: int, history: list, round0: dict, edit_space, ws_dir: str,
                    out_dir: str):
        """Called once at the very start of round `rnd` (driver.py's existing, AFlow-
        introduced hasattr hook). Returns (stop: bool, forced_base_round: int | None)."""
        if self._spent(history, round0) >= self.episode_budget:
            self._pending = None
            return True, None
        vectors, shas, rounds = rebuild_val_archive(round0, history)
        if len(vectors) == 1:
            idx = 0
        else:
            front = pareto_front_mapping(vectors)
            # deterministic per (seed, round) so a crash-and-resume mid-round (the round never
            # reaches the journal) re-derives the same pick, matching how every other piece of
            # state in this engine is journal-replay-resumable rather than checkpointed (the
            # same reasoning aflow_search.py's _select documents for its own per-round reseed).
            rng = random.Random(f"gepa-pareto-select-{self.seed}-r{rnd}")
            idx = select_program_candidate_from_pareto_front(front, tracked_scores(vectors), rng)
        chosen_round, chosen_sha = rounds[idx], shas[idx]
        if chosen_sha and edit_space.head(ws_dir) != chosen_sha:
            edit_space.reset_to(ws_dir, chosen_sha)
        comp = self.components[(rnd - 1) % len(self.components)] if self.components else None
        self._pending = {"round": rnd, "chosen_round": chosen_round, "component": comp,
                         "archive_size": len(vectors)}
        return False, chosen_round

    def gather(self, ctx):
        materialize_run_dir(ctx)
        pend = self._pending if (self._pending
                                 and self._pending["round"] == ctx.round_idx) else None
        if pend is None:
            # defensive only: should not happen when this evidence kind is wired through
            # driver.py's round_begin hook (see module docstring); fails open with a report
            # that says so, rather than crashing the round. ctx.extra["gepa_minibatch"] stays
            # unset, so minibatch_gate below will reject (0-task minibatch never beats a
            # 0-score parent), which is the safe failure direction.
            return ("GEPA: round_begin was not called for this round (driver wiring problem) "
                    "— no parent selection is available; propose from the workspace as "
                    "given, but this round cannot be committed.", [])

        outcomes = ctx.train_outcomes or {}
        tids = sorted(outcomes)
        rng = random.Random(f"gepa-minibatch-{self.seed}-r{ctx.round_idx}")
        mb = rng.sample(tids, k=min(self.minibatch_size, len(tids))) if tids else []
        parent_sum = sum(outcomes.get(t, 0.0) for t in mb)
        # read by driver.py's minibatch_gate hook later in this same round (same ctx object)
        ctx.extra["gepa_minibatch"] = {"tids": mb, "parent_sum": parent_sum}

        comp = pend["component"] or "?"
        claims, chunks = [], []
        for t in mb:
            tr = ctx.fail_transcripts.get(t) or ctx.success_transcripts.get(t) or []
            passed = outcomes.get(t, 0.0) >= 0.5
            feedback = "PASSED" if passed else (_last_error_line(tr) or "FAILED (no error line found)")
            chunks.append(f"### task {t}  (score {outcomes.get(t, 0.0):g})\n"
                         f"Feedback: {feedback}\n{_tail(tr, 1200)}")
            claims.append(Claim(statement=f"GEPA reflective minibatch item ({t}): "
                                          f"{feedback[:200]}", task_id=t))
        report = (
            f"# GEPA reflective dataset — round {ctx.round_idx}\n"
            f"This is GEPA's reflective-mutation step, reimplemented in this engine: the "
            f"parent harness (round {pend['chosen_round']}, selected this round by "
            f"Pareto-frontier sampling over all {pend['archive_size']} archived candidates' "
            f"per-task validation scores — see gepa_search.py) is shown here on a freshly "
            f"sampled minibatch of {len(mb)} training tasks.\n"
            f"Parent score on this minibatch: {parent_sum:g}/{len(mb)}.\n\n"
            f"## Round-robin component assignment\n"
            f"Mutate ONLY the `{comp}` component this round (submit an edit touching only "
            f"that file); leave every other component byte-identical to the current head. "
            f"The round-robin cycles through: {list(self.components)}.\n\n"
            f"## Acceptance rule (read this before you invest effort)\n"
            f"Your mutation is judged ONLY against this minibatch: it is added to the "
            f"candidate pool iff the new harness's score on these SAME {len(mb)} tasks is "
            f"{'strictly higher than' if self.acceptance != 'improvement_or_equal' else 'at least'} "
            f"{parent_sum:g}. Otherwise it is discarded before the (expensive) validation "
            f"sweep even runs — no partial credit, no revert needed, it simply never enters "
            f"the archive. Next round samples a new parent from the archive by Pareto "
            f"frontier; this may or may not be the harness you are mutating now.\n\n"
            f"## Minibatch trajectories (Inputs/Generated Outputs/Feedback per task)\n"
            + "\n\n".join(chunks)
        )
        return report, claims

    def minibatch_gate(self, ctx, proposal, edit_space, ws_dir: str, rdir: str, rnd: int,
                       insts_by_tid: dict, executor: dict, conc: int) -> dict:
        """driver.py's new hasattr-gated hook (see module docstring, point 3). Returns a plain
        dict (never None for this evidence kind, so the caller always journals and always
        applies the accept/reject decision)."""
        mb = ctx.extra.get("gepa_minibatch") or {}
        tids = mb.get("tids") or []
        parent_sum = float(mb.get("parent_sum", 0.0))
        child_sum, _child_out = _minibatch_eval_child(
            proposal, edit_space, ws_dir, rdir, rnd, tids, insts_by_tid, executor, conc)
        strict = (self.acceptance != "improvement_or_equal")
        accept = (child_sum > parent_sum) if strict else (child_sum >= parent_sum)
        reason = (f"GEPA minibatch reject: child {child_sum:g} not "
                  f"{'>' if strict else '>='} parent {parent_sum:g} on {len(tids)} tasks")
        return {"accept": accept, "reason": reason, "tids": tids,
               "parent_sum": parent_sum, "child_sum": child_sum}


# ---------------------------------------------------------------------------
# helper used only by minibatch_gate above
# ---------------------------------------------------------------------------

def _minibatch_eval_child(proposal, edit_space, ws_dir: str, rdir: str, rnd: int,
                          tids: list, insts_by_tid: dict, executor: dict, conc: int) -> tuple:
    """Evaluate the proposal's edited harness on the reflection minibatch only — GEPA's child
    minibatch rollout. Reuses driver.sweep (the one executor-episode path every method in this
    engine goes through; see driver.py's run_task/sweep) on a scratch git worktree copied from
    ws_dir, the same apply-to-scratch pattern driver._screen_candidates already uses for
    best-of-N screening. Returns (child_sum, child_outcomes: dict[task_id, float]); an apply
    or assemble failure scores 0.0 on every minibatch task (so it is rejected, same as a
    screen-time apply failure elsewhere in this driver)."""
    from verse.evolution.driver import sweep, _load_hooks_src, _proposal_payload
    from verse.workspace import HarnessWorkspace7

    if not tids:
        return 0.0, {}
    payload = _proposal_payload(proposal)
    scratch = os.path.join(rdir, "gepa_minibatch_scratch")
    shutil.rmtree(scratch, ignore_errors=True)
    shutil.copytree(ws_dir, scratch, ignore=shutil.ignore_patterns(".git"))
    try:
        HarnessWorkspace7(scratch).init_blank()
        edit_space.apply(payload, scratch, rnd)
        sp = edit_space.assemble(scratch)
        hooks = _load_hooks_src(scratch)
    except Exception:
        shutil.rmtree(scratch, ignore_errors=True)
        return 0.0, {t: 0.0 for t in tids}

    insts = [insts_by_tid[t] for t in tids if t in insts_by_tid]
    out, _fails = sweep(insts, sp, executor, concurrency=max(1, min(conc, len(insts))),
                        label=f"r{rnd}-gepa-minibatch", hooks_src=hooks,
                        traj_dir=os.path.join(rdir, "gepa_minibatch_traj"))
    shutil.rmtree(scratch, ignore_errors=True)
    return sum(out.values()), out
