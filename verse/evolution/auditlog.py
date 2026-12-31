"""Audit logging for log-based analysis of a search (P1). Record-only and OFF by default.

Enabled by T2E_AUDIT_LOG=1. Every function here only writes files under <out_dir>/audit/:
it never returns data the caller acts on, never raises (all errors are swallowed and counted
in audit/_errors.jsonl when possible), never touches the global `random` state, and never
changes what the driver runs, in which order, or with what concurrency.

Layout (<out_dir>/audit/):
  traj/<label>/<tid>.json          transcripts of sweeps that do not keep them otherwise
                                   (val, screen, final-confirm, ...) - same format as traj_train
  traj/r<NN>-confirm/<tid>.json    flip-confirmation reruns of round NN
  round_<NN>/candidates/<lens>.json  every candidate of the round: lens, edits sha, status,
                                   the full proposed change-set (edits with their content), a
                                   unified diff against the round's base workspace, the
                                   description / predicted fixes
  round_<NN>/screen.json           per candidate, per screen task: baseline (train) outcome,
                                   candidate outcome, fixed / regressed, probe-confirmed flips
  round_<NN>/val.json              raw val outcomes of the round's sweep (before flip
                                   confirmation), the flip-confirmation log, the outcomes after it
  round_<NN>/teacher_notes.md      copies of the notes files the optimizer rewrites in place
  round_<NN>/teacher_ws_notes.md   (<out_dir>/teacher_notes.md, <out_dir>/teacher_ws/notes.md) as
                                   they stand when round NN ends (the driver moves to round NN+1
                                   or to the final confirmation); a missing file is skipped
  optimizer_usage.jsonl            one line per optimizer-model call: round, candidate (lens)
                                   or phase, input / output tokens, model, wall seconds
  task_times.jsonl                 one line per executor episode of every sweep (train, screen,
                                   val, final confirm, test eval) and flip-confirmation rerun:
                                   label, task id, start / end wall time, phi, round; plus
                                   "event" lines for sweep start / batch start (incl. NaN
                                   retries) / sweep done
"""
from __future__ import annotations

import difflib
import json
import os
import threading
import time

_STATE = {"root": None, "round": None}
_LOCK = threading.Lock()
_CTX = threading.local()           # per-thread context: lens / phase of an optimizer episode


def enabled() -> bool:
    return os.environ.get("T2E_AUDIT_LOG", "0") == "1"


def _err(where: str, e: Exception) -> None:
    try:
        root = _STATE["root"]
        if root:
            os.makedirs(root, exist_ok=True)
            with _LOCK, open(os.path.join(root, "_errors.jsonl"), "a") as f:
                f.write(json.dumps({"ts": time.time(), "where": where,
                                    "error": f"{type(e).__name__}: {e}"[:500]}) + "\n")
    except Exception:
        pass


def set_root(out_dir: str) -> None:
    if not enabled():
        return
    try:
        _STATE["root"] = os.path.join(out_dir, "audit")
        os.makedirs(_STATE["root"], exist_ok=True)
    except Exception as e:
        _err("set_root", e)


# notes files the optimizer rewrites in place (paths relative to out_dir): the driver's
# write_notes target and the meta-teacher's cross-round memory. Copied when a round ends.
_NOTES_FILES = ("teacher_notes.md", os.path.join("teacher_ws", "notes.md"))


def notes_snapshot(rnd) -> None:
    """Copy the in-place notes files to audit/round_<NN>/ (teacher_notes.md and
    teacher_ws_notes.md) as they stand at the end of round rnd. Missing files are skipped."""
    if not enabled() or not _STATE["root"]:
        return
    try:
        out_dir = os.path.dirname(_STATE["root"])
        for rel in _NOTES_FILES:
            src = os.path.join(out_dir, rel)
            if not os.path.isfile(src):
                continue
            with open(src, "rb") as f:
                data = f.read()
            dst = os.path.join(_STATE["root"], f"round_{int(rnd):02d}", rel.replace(os.sep, "_"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = f"{dst}.tmp{threading.get_ident()}"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)
    except Exception as e:
        _err("notes_snapshot", e)


def set_round(rnd) -> None:
    """Also marks the end of the previous round: when the driver moves from round N to N+1 or
    to "final", the notes files are snapshotted for round N (a resume that jumps rounds does
    not snapshot, since the files then belong to an earlier round than the one recorded)."""
    if enabled():
        prev = _STATE["round"]
        if isinstance(prev, int) and (rnd == "final" or (isinstance(rnd, int) and rnd == prev + 1)):
            notes_snapshot(prev)
        _STATE["round"] = rnd


def set_context(**kw) -> None:
    """Thread-local context for optimizer-usage attribution (e.g. lens=..., phase=...)."""
    if not enabled():
        return
    try:
        _CTX.ctx = dict(kw)
    except Exception:
        pass


def _write_json(rel: str, obj) -> None:
    root = _STATE["root"]
    if not root:
        return
    p = os.path.join(root, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{threading.get_ident()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=str)
    os.replace(tmp, p)


def _safe_name(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(s))[:120] or "_"


# --- d. transcripts ------------------------------------------------------------------------
def traj(label: str, tid: str, phi, transcript, tokens=None) -> None:
    if not enabled() or not _STATE["root"]:
        return
    try:
        _write_json(os.path.join("traj", _safe_name(label), f"{_safe_name(tid)}.json"),
                    {"instance_id": tid, "phi": phi if phi == phi else None,
                     "transcript": transcript, "tokens": tokens, "ts": time.time()})
    except Exception as e:
        _err("traj", e)


def confirm_traj(tid: str, phi, transcript) -> None:
    if not enabled():
        return
    r = _STATE["round"]
    traj(f"r{r:02d}-confirm" if isinstance(r, int) else "confirm", tid, phi, transcript)


# --- a. candidates -------------------------------------------------------------------------
def _diff_against(ws_dir: str, edits: list) -> str:
    out = []
    for e in edits or []:
        path = e.get("path", "")
        old = ""
        try:
            fp = os.path.join(ws_dir, path)
            if os.path.isfile(fp):
                old = open(fp, errors="replace").read()
        except Exception:
            pass
        new = "" if e.get("delete") else (e.get("content") or "")
        out.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        f"a/{path}", f"b/{path}"))
    return "".join(out)


def candidate(rnd, lens: str, prop, ws_dir: str, status: str, **extra) -> None:
    """Save one candidate's full change-set and its fate. status examples: proposed,
    screen_winner, screened_out, duplicate_disqualified, apply_failed, episode_failed,
    smoke_failed, committed (final payload after smoke repairs)."""
    if not enabled() or not _STATE["root"]:
        return
    try:
        meta = getattr(prop, "meta", None) or {}
        edits = extra.pop("edits", None) or meta.get("edits") or []
        from verse.evolution.probes import edits_sha
        rec = {"round": rnd, "lens": lens, "status": status, "ts": time.time(),
               "edits_sha": edits_sha(edits) if edits else None,
               "description": getattr(prop, "description", None),
               "predicted_fixes": list(getattr(prop, "predicted_fixes", None) or []),
               "at_risk": list(getattr(prop, "at_risk", None) or []),
               "base_round": meta.get("base_round"),
               "edits": edits, "diff_vs_round_base": _diff_against(ws_dir, edits), **extra}
        rel = os.path.join(f"round_{int(rnd):02d}", "candidates", f"{_safe_name(lens)}.json")
        p = os.path.join(_STATE["root"], rel)
        hist = []
        if os.path.exists(p):                     # keep earlier statuses of the same lens
            try:
                old = json.load(open(p))
                hist = old.get("status_history") or [old.get("status")]
            except Exception:
                pass
        rec["status_history"] = hist + [status]
        _write_json(rel, rec)
    except Exception as e:
        _err("candidate", e)


def candidate_status(rnd, lens: str, status: str, **extra) -> None:
    """Update only the status of an already saved candidate."""
    if not enabled() or not _STATE["root"]:
        return
    try:
        rel = os.path.join(f"round_{int(rnd):02d}", "candidates", f"{_safe_name(lens)}.json")
        p = os.path.join(_STATE["root"], rel)
        rec = json.load(open(p)) if os.path.exists(p) else {"round": rnd, "lens": lens}
        rec["status_history"] = (rec.get("status_history") or []) + [status]
        rec["status"] = status
        rec.update(extra)
        _write_json(rel, rec)
    except Exception as e:
        _err("candidate_status", e)


# --- b. screen -----------------------------------------------------------------------------
def screen(rnd, lens: str, sha: str, train_out: dict, out: dict, probe_confirmed) -> None:
    if not enabled() or not _STATE["root"]:
        return
    try:
        rows = []
        for t in sorted(out):
            b, c = train_out.get(t), out[t]
            rows.append({"tid": t, "baseline": b, "candidate": c,
                         "fixed": bool(c >= 0.5 and (b if b is not None else 1.0) < 0.5),
                         "regressed": bool(c < 0.5 and (b if b is not None else 0.0) >= 0.5)})
        rel = os.path.join(f"round_{int(rnd):02d}", "screen.json")
        with _LOCK:                               # parallel screen: one writer at a time
            p = os.path.join(_STATE["root"], rel)
            doc = json.load(open(p)) if os.path.exists(p) else {}
            doc[lens] = {"sha": sha, "probe_confirmed_flips": probe_confirmed, "tasks": rows}
            _write_json(rel, doc)
    except Exception as e:
        _err("screen", e)


# --- c. val --------------------------------------------------------------------------------
def val(rnd, stage: str, outcomes: dict, **extra) -> None:
    """stage: 'raw' (sweep result before flip confirmation), 'after_confirm', 'before' (the
    val outcomes the gate compares against)."""
    if not enabled() or not _STATE["root"]:
        return
    try:
        rel = os.path.join(f"round_{int(rnd):02d}", "val.json")
        with _LOCK:
            p = os.path.join(_STATE["root"], rel)
            doc = json.load(open(p)) if os.path.exists(p) else {}
            doc[stage] = {"outcomes": dict(outcomes),
                          "solved": sum(1 for v in outcomes.values() if v >= 0.5),
                          "n": len(outcomes), **extra}
            _write_json(rel, doc)
    except Exception as e:
        _err("val", e)


# --- e. optimizer usage --------------------------------------------------------------------
def _optimizer_models() -> set:
    return {m.strip() for m in os.environ.get("T2E_AUDIT_OPT_MODELS", "qwen38-flash-next").split(",")
            if m.strip()}


def usage(model_id: str, usage_obj: dict, wall_s: float) -> None:
    if not enabled() or not _STATE["root"]:
        return
    try:
        if model_id not in _optimizer_models():
            return
        ctx = dict(getattr(_CTX, "ctx", None) or {})
        u = usage_obj or {}
        line = {"ts": time.time(), "round": _STATE["round"], **ctx,
                "thread": threading.current_thread().name, "model": model_id,
                "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                "wall_s": round(wall_s, 3)}
        with _LOCK, open(os.path.join(_STATE["root"], "optimizer_usage.jsonl"), "a") as f:
            f.write(json.dumps(line) + "\n")
    except Exception as e:
        _err("usage", e)


# --- f. per-task timing --------------------------------------------------------------------
def task_time(label: str, tid: str, start: float, end: float, phi) -> None:
    """One executor episode: start = just before run_task, end = after it returned (episode
    and judge). Timestamps are taken by the caller with time.time(); nothing here is read back."""
    if not enabled() or not _STATE["root"]:
        return
    try:
        line = {"label": label, "tid": tid, "start": round(start, 3), "end": round(end, 3),
                "phi": phi if phi == phi else None, "round": _STATE["round"],
                "thread": threading.current_thread().name}
        with _LOCK, open(os.path.join(_STATE["root"], "task_times.jsonl"), "a") as f:
            f.write(json.dumps(line) + "\n")
    except Exception as e:
        _err("task_time", e)


def sweep_event(label: str, event: str, **extra) -> None:
    """event: sweep_start / batch_start (first batch and every NaN-retry batch) / sweep_done."""
    if not enabled() or not _STATE["root"]:
        return
    try:
        line = {"label": label, "event": event, "ts": round(time.time(), 3),
                "round": _STATE["round"], **extra}
        with _LOCK, open(os.path.join(_STATE["root"], "task_times.jsonl"), "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
    except Exception as e:
        _err("sweep_event", e)
