"""Measured-evidence harness evolution (EviMap), built on the VERSE agent-harness
framework.

A frozen LLM executor solves benchmark tasks under an evolvable executor harness
(markdown files plus an executable hooks.py). Each round an optimizer LLM inspects the
training trajectories and edits the harness, a validation sweep scores the result, and a
gate keeps or reverts the edit; the best round on validation is evaluated on a held-out
test set.

EviMap replaces the optimizer's free-text round history with a runner-computed evidence
map: per-instance, re-confirmed measured effects with stability-aware screening and a
two-pass commit bar. The engine also provides the Meta-Harness baseline and an
RRSI-style edit-ledger comparison arm.

Methods are selected by config; see verse/configs/tb/ (OfficeQA, BrowseComp-Plus and
AppWorld task families).

Package layout:
    evolution/   the engine: driver (round loop), intervener (optimizer episode),
                 evidence sources, edit spaces, probes, hooks runtime, gates, the
                 evidence map (evimap), the edit ledger, eval (test-set scoring)
    runtime/     execution: container task sessions and grading, the executor loop and
                 LLM transport, step certificates
    configs/     one yaml per method; deep-merged over _base.yaml
"""
