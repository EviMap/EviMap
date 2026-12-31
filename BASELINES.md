# Baselines

This document describes the three external baselines that this repository compares against:
**AFlow**, **GEPA**, and **Reflexion**. Each is reimplemented as a component of the `verse`
agent-harness evolution engine and is driven by the engine's own round loop
(`verse/evolution/driver.py`), not by the baseline's original optimization engine.

The reason for porting rather than running each baseline's own engine is comparability. When
every arm — the EviMap methods and all three external baselines — runs through one executor
loop, one optimizer model, one gate / journal / commit machinery, and one set of fairness
controls (see [Fairness controls](#fairness-controls)), the differences between arms reflect
the *search algorithm* under study and not differences in execution infrastructure. Each
baseline reproduces the published method's core search algorithm faithfully; where the
engine's search space or its shared budget forces a difference, that difference is a
deliberate, documented adaptation, described per baseline below.

## How a baseline attaches to the engine

A method is a YAML config that selects one component per slot. The baselines use the following
extension points:

- **`evidence` component** (`EvidenceSource.gather(ctx) -> (report, claims)`): shapes what the
  optimizer episode sees of the task trajectories each round.
- **`edit_space` component**: defines what may change in the executor harness
  (`code_hooks` for the full prompt/workflow/hook-code harness; `memory_only` for a
  memory-file-only harness).
- **`gate` component**: decides whether a round's edit is kept (`keep_all` retains every
  evaluated round in the lineage).
- **Two optional, duck-typed hooks on the evidence component**, called by the round loop only
  when the component defines them (guarded by `hasattr`, so components that do not define them
  are unaffected):
  - `round_begin(rnd, history, round0, edit_space, ws_dir, out_dir) -> (stop, forced_base_round)`
    — runs once at the start of a round to choose the parent to branch from and to signal a
    budget-based stop.
  - `minibatch_gate(...)` — accepts or rejects a candidate before the expensive validation
    sweep.

No new registry slot is introduced by any baseline; the two hooks above are additive methods
on the existing `evidence` slot.

## AFlow

### Method

AFlow (Zhang et al., *"AFlow: Automating Agentic Workflow Generation"*, ICLR 2025 Oral;
arXiv:2410.10762). Official repository:
[FoundationAgents/AFlow](https://github.com/FoundationAgents/AFlow).

AFlow searches over agentic workflows. Despite the "MCTS-inspired" framing, the official
optimizer is a flat loop over a fixed number of rounds with no tree, no visit counts, and no
backpropagation. Each round:

- **Selection** — `get_top_rounds` builds a pool of previously evaluated rounds (deduplicated
  by round number, sorted by mean score, truncated to a pool size, with the seed round always
  retained); `select_round` draws exactly one parent with probability
  `p_i = lambda * (1/n) + (1 - lambda) * softmax(alpha * 100 * score_i)`
  (`DEFAULT_ALPHA = 0.2`, `DEFAULT_LAMBDA = 0.3`).
- **Expansion** — the optimizer LLM proposes exactly one new workflow variant extending the
  selected parent, conditioned on the parent's code, its score, and an "experience" log of
  modifications previously tried on it and their outcomes.
- **Evaluation** — the variant is scored, and its outcome is appended to the parent's
  experience log for future rounds.

### Port onto the engine

AFlow is the evidence component `aflow_mcts` (class `AFlowMCTSEvidence`,
`verse/evolution/aflow_search.py`), configured with `gate: {kind: keep_all}` and
`edit_space: {kind: code_hooks}`. The engine round is the evaluation unit — one committed
harness edit scored on a validation sweep — in place of AFlow's workflow round. The
`keep_all` gate is load-bearing: every evaluated variant must stay reachable so the selection
pool can branch from any earlier round, not only the most recent one.

The component uses `round_begin` to, at the start of each round, reconstruct the candidate
pool purely from the round journal, draw the parent via AFlow's score-weighted selection, and
reset the workspace to the chosen parent's commit. `gather` then renders the selection, the
parent's experience log, and current failures as the optimizer's report. No separate persisted
search state is kept — the pool is recomputed from the journal every round, mirroring the fact
that the official code also recomputes `get_top_rounds` from on-disk round records each
iteration.

### Faithful port, adaptation, deviation

- **Faithful** — The selection formula (`get_top_rounds` + `select_round`, including
  `alpha = 0.2`, `lambda = 0.3`, and the always-retained seed round) is ported near
  line-for-line. Exactly one variant is generated per round, with no best-of-N screening
  (`search.n_candidates: 1` makes the engine's screening stage a no-op). No early-convergence
  stopping is applied, matching AFlow's default, which leaves it off. There is no tree, no
  visit counts, and no backpropagation in the port, matching the official algorithm.
- **Necessary adaptation** — AFlow's operator catalogue (Custom, AnswerGenerate, ScEnsemble,
  …) is built for single-call QA/code generation and has no analogue for a multi-turn tool-use
  agent, so there is no operator semantics to port for these task families. The search object
  is instead defined as the next edit to the harness (hook code and the markdown components) in
  the engine's existing representation, searched with AFlow's selection algorithm. This is a
  faithful port of AFlow's *search algorithm* onto a different *search space*, not a port of
  AFlow's operator semantics.
- **Deliberate deviation** — Each new variant is evaluated once on validation rather than
  averaged over repeated validation passes (AFlow's default repeat-averaging), to respect the
  shared cross-baseline executor-episode budget; repeat-averaging would multiply AFlow's
  per-round cost relative to every other arm. The pool size, which the official constructor
  requires per experiment with no universal published default, is a configured, tunable value.
  The optimizer prompt carries the same information as AFlow's prompt template (parent score,
  experience log, concrete failures) in the engine's own prose rather than reproducing the
  exact template text.

## GEPA

### Method

GEPA (Agrawal, Khattab, Klein, Zaharia et al., *"GEPA: Reflective Prompt Evolution Can
Outperform Reinforcement Learning"*, arXiv:2507.19457). Official repository:
[gepa-ai/gepa](https://github.com/gepa-ai/gepa).

GEPA evolves a pool of candidate programs by reflective mutation. Each iteration selects a
parent from a per-instance Pareto frontier over the validation set, samples a reflection
minibatch, mutates one component via an LLM reflection step, and accepts the child into the
pool only if it strictly improves on the parent over that minibatch; accepted children then
receive a full validation evaluation. The default configuration uses Pareto candidate
selection, round-robin component selection, an epoch-shuffled minibatch sampler,
strict-improvement acceptance, no merge proposer, and the per-instance frontier type.

### Port onto the engine

GEPA is the evidence component `gepa_reflective` (class `GepaReflectiveEvidence`,
`verse/evolution/gepa_search.py`), configured with `gate: {kind: keep_all}` and
`edit_space: {kind: code_hooks}`. Three methods map onto GEPA's three moving parts:

- `round_begin` reconstructs the candidate archive from the journal and performs Pareto-frontier
  parent selection, resetting the workspace to the chosen parent's commit. Unlike AFlow's
  selector, GEPA's does not truncate the archive to a fixed pool size, so the full set of
  archived candidates competes for the frontier every round.
- `gather` samples the reflection minibatch from the selected parent's training outcomes,
  renders GEPA-style per-task feedback, and names the single round-robin component to mutate.
- `minibatch_gate` evaluates the mutated candidate on the minibatch only and accepts it iff it
  strictly beats the parent, *before* any smoke check or validation sweep, so a rejected child
  never pays for a full validation sweep — exactly as an unaccepted GEPA child never gets a
  full valset evaluation.

The `keep_all` gate is load-bearing for the same reason as AFlow's: every pooled round must
stay reachable so the Pareto-frontier selection can branch from any archived candidate.

### Attribution

The Pareto-selection math — `remove_dominated_programs` and
`select_program_candidate_from_pareto_front` — is ported **near-verbatim** from GEPA's
`gepa_utils` (GEPA, MIT License, Copyright (c) 2025 Lakshya A Agrawal and the GEPA
contributors;
[`src/gepa/gepa_utils.py`](https://github.com/gepa-ai/gepa/blob/main/src/gepa/gepa_utils.py)).
The full upstream license text is reproduced in [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md).

### Faithful port, adaptation, deviation

- **Faithful** — The dominance-pruning and Pareto-sampling functions are ported near-verbatim
  (see Attribution). The full archive competes for the frontier each round with no pool-size
  truncation, matching the official default. Exactly one child is generated per iteration, on
  exactly one round-robin component, with a strict-improvement minibatch gate that runs before
  any full validation sweep — the three load-bearing defaults of the method.
- **Necessary adaptation** — The candidate archive has no persisted object; it is replayed
  from the run's journal on each call, with every archived candidate's per-task validation
  vector reconstructed exactly from the seed's validation outcomes plus each later round's
  gate-verdict fixed/regressed lists. The round-robin component scope is a declared list
  (`system_prompt.md`, `workflow.md`, `memory.md`, `harness_code/hooks.py`) rather than GEPA's
  dynamic full predictor list, because several of the harness's editable components are
  directories of variable-length file lists for which GEPA's `dict[name, text]` candidate shape
  has no convention. The round-robin pointer advances per run (on the absolute round number)
  rather than per-candidate-lineage, since there is no persisted per-candidate state object to
  carry it; the qualitative behavior (roughly equal mutation attention across components over a
  run) is preserved, the exact per-lineage bookkeeping is not. The "mutate only this component"
  instruction is a soft, prompt-level restriction honored by the optimizer, not a hard
  edit-space constraint.
- **Deliberate deviation** — The reflection minibatch size, for which the official API resolves
  a per-run value with no fixed published constant, is a configured, tunable value. No merge
  proposer, no cross-round evaluation cache, and the per-instance frontier type only; the first
  and third are GEPA's own defaults (noted so a reader familiar with GEPA's ablations does not
  assume otherwise), and the absence of an evaluation cache costs real episodes that GEPA's own
  engine would save, consistent with the engine's uniform no-cache behavior for every arm.

## Reflexion

### Method

Reflexion (Shinn et al., *"Reflexion: Language Agents with Verbal Reinforcement Learning"*,
NeurIPS 2023; arXiv:2303.11366). Official repository:
[noahshinn/reflexion](https://github.com/noahshinn/reflexion).

After a failed trial, the agent produces a *verbal* self-reflection grounded in that specific
trajectory and stores it in an episodic memory that conditions the next attempt; performance
improves across the trial → reflect → retry loop.

### Port onto the engine

Reflexion is the evidence component `reflexion` (class `ReflexionMemory`,
`verse/evolution/evidence.py`) plus the edit_space component `memory_only` (class
`MemoryOnlyEditSpace`, `verse/evolution/edit_spaces.py`). `gather` reads the failed training
trajectories produced by the round's existing train sweep and makes one reflection call per
failed task, producing a two-part reflection in the paper's shape: *what went wrong* (grounded
in a concrete step of that trajectory, using the grader's ground-truth verdict the agent never
saw during the attempt) and *next time* (one concrete behavior change for a future attempt).
The reflections are merged into `memory.md`, which the executor reads through the same assembly
path every arm uses.

The reflect → retry loop is closed by the engine's existing train/validation sweeps and gate:
a reflection earns its keep only if the next round's sweep measures an improvement, the same
bar every arm meets. `gather` never runs a task itself; it only reads trajectories the shared
sweep already produced and makes the reflection calls.

### Faithful port, adaptation, deviation

- **Faithful** — The core act is preserved: a per-failure, self-referential, two-part verbal
  reflection grounded in the specific failed trajectory — one reflection per failed trial, not
  a digest or cluster over many trials.
- **Necessary adaptation** — Because the engine runs one optimizer episode per round, the
  component precomputes the exact next `memory.md` text and instructs the optimizer to submit
  it verbatim as the round's single edit (other evidence sources hand a report to a free-roaming
  optimizer that decides the edit itself). There is one shared, pooled `memory.md` for the whole
  task population rather than a per-instance buffer; reflections are merged by a model-emitted
  tag (a repeat of a known failure pattern replaces the prior entry and increments a seen
  counter) and bounded by a character budget that drops the stalest entries, instead of
  accumulating without bound.
- **Deliberate deviation** — The edit space is restricted to `memory.md` only: the
  `memory_only` component hard-rejects any edit to another path, so Reflexion cannot drift into
  prompt, skill, or hook-code search under evaluation pressure. This is a code-level backstop,
  not merely a prompt instruction. Reflexion is budgeted by a fixed round count rather than by
  the executor-episode budget used for AFlow and GEPA; its reflection calls are optimizer LLM
  calls (not task executions) and so are not charged against the episode budget, exactly like
  the other evidence sources' analysis calls, which makes matching the round count match the
  per-round executor-episode cost by construction. At test time the reflection path is
  structurally unreachable: the held-out evaluation checks out the selected round's committed
  workspace and runs it read-only, so `memory.md` is frozen like every other arm's harness.

## Fairness controls

All arms — the three external baselines and the EviMap methods — share the following controls,
so that an arm differs from the others only in its search algorithm:

- **Frozen executor model.** Every arm runs the same fixed executor model (`qwen38-27b`) on the
  tasks; no arm fine-tunes or swaps it. The baselines differ only in how the harness around
  that executor is searched.
- **Single unified optimizer model.** Every optimizer and reflection call uses the one shared
  optimizer model (`qwen38-flash-next`, the engine's `intervener.model`), not any baseline's
  original proprietary optimizer model. This holds by construction: each baseline is an
  `evidence` component, so its generated text is always consumed by the shared optimizer call.
- **Shared optimizer context window.** All optimizer episodes share one served model with one
  context window and the same turn cap. An engine-level, optimizer-scoped guard ends an episode
  gracefully rather than issue a call whose prompt would exceed that window; it applies
  identically to every method and never to the executor's own task-solving calls (which use a
  different model and are outside the guard's code path).
- **Shared cross-baseline executor-episode budget.** Each benchmark defines one
  executor-episode budget shared across arms, and each arm's configuration records the
  per-benchmark value. AFlow and GEPA are gated by it: each reconstructs its spend from the
  round journal and stops the round loop once the budget is crossed (final selection still runs
  afterward). Reflexion is budgeted instead by a fixed round count chosen to match the
  shared-budget arms' per-round executor-episode cost.
- **Identical executor task contract.** For each benchmark, the executor's seed prompt
  (`base_prompt`) and task contract (tools, working directory, corpus layout, answer file) are
  byte-identical across arms (copied verbatim), so arms differ only in the search algorithm,
  not in the starting point or the environment.
- **Deterministic task sampling.** Task sampling uses seed 42 across arms, so all arms see the
  same train/validation task draws.
- **Train/validation/test isolation.** The search loop reads only the train and validation
  splits; the test split is scored separately, read-only, after the run, through the shared
  evaluation path.
