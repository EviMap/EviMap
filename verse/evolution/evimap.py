"""EviMap: a runner-computed evidence base of measured, re-confirmed effects.

Only the evidence part. In `evimap` mode the proposer's brief carries one runner-computed section,
MEASURED EFFECTS, instead of the time-ordered history text, the val frontier and the notes
read-back. Screening, committing, the gate and final selection are unchanged.

The evidence base is rebuilt from the run's own records at the start of every round (a resume
reproduces it):
  rounds.jsonl                         round records (heads, base_round, verdicts, val scores)
  round_NN/outcomes.json               the evidence (train) sweep of round NN's base harness
  round_NN/traj_train/<tid>.json       its transcripts (failure types)
  audit/round_NN/screen.json           per-item screen results (T2E_AUDIT_LOG=1 is required)
  audit/round_NN/val.json              per-item val results (raw / after flip-confirm)
  audit/round_NN/candidates/<lens>.json  candidate status, edits, description
  evimap/reconfirm/round_NN_*.json     the re-confirmation reruns this mode adds
Candidate code is parsed as text (ast.parse only); nothing from a candidate is executed here.
"""
from __future__ import annotations

import ast
import difflib
import glob
import json
import os
import re
import subprocess

MAX_CHARS = 6000
KEEP_NEAREST = 12


# ---- small readers ---------------------------------------------------------------------------
def _json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _rounds(out_dir):
    recs = {}
    p = os.path.join(out_dir, "rounds.jsonl")
    if os.path.exists(p):
        for l in open(p):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            recs[r.get("round")] = r                 # a resumed round overwrites the earlier line
    return recs


def _ok(v):
    return v is not None and v == v and float(v) >= 0.5


def _dataset(tid):
    # textclf ids: textclf__<Dataset>-<split><idx>; others: whole id
    m = re.match(r"textclf__(.+)-[a-z]+\d+$", tid)
    return m.group(1) if m else "all"


# ---- parts touched (program-derived, as in runs/p1_audit/offline_v1) ---------------------------
_MD = {"system_prompt.md", "workflow.md", "memory.md"}
# methods that are hook surfaces (executor hooks, textclf memory system); any other method of the
# Hooks class is grouped as hooks:helpers
_SURFACE = {"__init__", "system_prompt", "before_llm", "after_llm", "before_tool", "after_tool",
            "on_turn_end", "extra_tools", "run_tool", "predict", "learn_from_batch"}
_DIRS = ("tool_notes", "skills", "middleware", "subagents")


def _segments(src):
    """{part: text} of a hooks.py: one part per method of the Hooks class, 'module' for the rest."""
    if not src:
        return {}
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError):
        return {"hooks:unparsed": src}
    lines = src.splitlines(keepends=True)
    segs, used = {}, set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Hooks":
            for sub in node.body:
                start = min([sub.lineno] + [d.lineno for d in getattr(sub, "decorator_list", [])])
                a, b = start - 1, sub.end_lineno
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"hooks:{sub.name}" if sub.name in _SURFACE else "hooks:helpers"
                else:
                    name = "hooks:class_attrs"
                segs[name] = segs.get(name, "") + "".join(lines[a:b])
                used.update(range(a, b))
    segs["hooks:module"] = "".join(l for i, l in enumerate(lines) if i not in used)
    return segs


def _git_file(ws_git, sha, path):
    try:
        r = subprocess.run(["git", "-C", ws_git, "show", f"{sha}:{path}"], capture_output=True, timeout=30)
        return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""
    except Exception:
        return None


def parts_touched(base_ws, edits, ws_git=None, parent=None):
    """Parts a candidate's edits change relative to the harness it was measured on: read from git
    at `parent` when given, else from the round's base workspace copy."""
    parts = set()
    for e in edits or []:
        path = str(e.get("path", "")).lstrip("./")
        if path.startswith("workspace/"):
            path = path[len("workspace/"):]
        new = e.get("content") or ""
        old = _git_file(ws_git, parent, path) if (ws_git and parent) else None
        if old is None:
            try:
                old = open(os.path.join(base_ws, path), errors="replace").read() if base_ws else ""
            except OSError:
                old = ""
        if old == new:
            continue
        if path == "harness_code/hooks.py":
            so, sn = _segments(old), _segments(new)
            for k in set(so) | set(sn):
                a = [x for x in so.get(k, "").splitlines() if x.strip()]
                b = [x for x in sn.get(k, "").splitlines() if x.strip()]
                if a != b:
                    parts.add(k)
        elif path in _MD:
            parts.add(path)
        elif path.split("/", 1)[0] in _DIRS:
            parts.add(path.split("/", 1)[0])
        else:
            parts.add(path)
    return sorted(parts)


# ---- git distance ----------------------------------------------------------------------------
def _distance(ws_git, a, b):
    if not a or not b:
        return None
    if a == b:
        return 0
    try:
        out = subprocess.run(["git", "-C", ws_git, "rev-list", "--count", "--left-right", f"{a}...{b}"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return int(out[0]) + int(out[1]) if len(out) == 2 else None
    except Exception:
        return None


# ---- failure types ---------------------------------------------------------------------------
_VERDICT = re.compile(r"\[verdict\] dataset=(\S+) prediction=(.*) target=(.*) correct=(\w+) "
                      r"llm_calls=(\d+) truncated_calls=(\d+)", re.S)


_SEPS = {"USPTO": r"\.", "LawBench": r"[;；,，、]"}


def _norm(x):
    x = re.sub(r"<[^<>]*>?\s*$", "", str(x))          # trailing special token (<eoa>, <eoa, </s>)
    x = re.sub(r"[\s\.,;:!?，。；：！？、'\"`]+", "", x.lower())
    return x


def _classify(ds, gold, pred):
    """no_answer | format | partial | other (for a prediction scored wrong)."""
    if not str(pred).strip():
        return "no_answer"
    g, p = _norm(gold), _norm(pred)
    if g and (g == p or g in p):
        return "format"
    sep = _SEPS.get(ds)
    if sep:
        gs = {_norm(x) for x in re.split(sep, str(gold)) if _norm(x)}
        ps = {_norm(x) for x in re.split(sep, re.sub(r"<[^<>]*>?\s*$", "", str(pred))) if _norm(x)}
        if gs and ps and gs != ps and (ps < gs or gs < ps):
            return "partial"
    return "other"


def _failure(traj_path):
    """(kind, (gold, pred)) for a failed textclf item, kind in no_answer/format/partial/other;
    None when the trajectory has no verdict line."""
    d = _json(traj_path)
    if not d:
        return None
    for m in reversed(d.get("transcript") or []):
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str) and c.startswith("[verdict]"):
            v = _VERDICT.search(c)
            if not v:
                return None
            try:
                pred, gold = ast.literal_eval(v.group(2)), ast.literal_eval(v.group(3))
            except Exception:
                return None
            if int(v.group(6)) > 0 or not str(pred).strip():
                return ("no_answer", None)
            return (_classify(v.group(1), gold, pred), (str(gold)[:40], str(pred)[:40]))
        if isinstance(c, str) and (c.startswith("HARNESS_CODE_LOAD_ERROR") or c.startswith("HARNESS_CODE_ERROR")):
            return ("no_answer", None)
    return None


# ---- tb / OfficeQA outcomes (failure-mode groups) ----------------------------------------------
FM_MODES = ["STOPPED", "WALL", "WRONG"]


def evrerun_dir(out_dir, k, hidden=None):
    """Transcripts of round k's v4 evidence reruns: round_NN/traj_evrerun (v4), or <out>/evimap/traj_evrerun/round_NN
    (ablation B1 nomap: outside the proposer's run dir). hidden=None: the one that exists (round dir first)."""
    a = os.path.join(out_dir, f"round_{k:02d}", "traj_evrerun")
    b = os.path.join(out_dir, "evimap", "traj_evrerun", f"round_{k:02d}")
    if hidden is None:
        return a if (os.path.isdir(a) or not os.path.isdir(b)) else b
    return b if hidden else a


def _traj_dir_of(label, out_dir):
    """traj dir of an evidence sweep label 'r<k>-evidence' (round 0: round_00/traj_train)."""
    k = int(str(label)[1:].split("-")[0])
    return os.path.join(out_dir, f"round_{k:02d}", "traj_train")


def _base_traj_dir(sweeps, sha, r, out_dir):
    """traj dir of the newest evidence sweep of harness `sha` taken at or before round r."""
    lab = None
    for l, _ in sweeps.get(sha) or []:
        if int(l[1:].split("-")[0]) <= r:
            lab = l
    return _traj_dir_of(lab, out_dir) if lab else None


def _tb_outcome(tdir, tid, phi=None):
    """OK / WRONG / STOPPED / WALL / UNCLASSIFIED for one tb (OfficeQA) result, from its transcript:
    WALL = no answer and the episode wall-clock cap was hit; STOPPED = no answer file otherwise (the
    executor stopped calling tools); WRONG = an answer was written and graded wrong."""
    if phi is not None and _ok(phi):
        return "OK"
    d = _json(os.path.join(tdir, f"{tid}.json")) if tdir else None
    if not d:
        return "UNCLASSIFIED"
    if _ok(d.get("phi")):
        return "OK"
    txt = "\n".join(str(m.get("content", "")) for m in (d.get("transcript") or []) if isinstance(m, dict))
    if "answer.txt not found" in txt or "answer.txt is empty" in txt:
        return "WALL" if "wall-clock cap" in txt else "STOPPED"
    if "FAIL: answer did not match" in txt:
        return "WRONG"
    return "UNCLASSIFIED"


_FENCE = re.compile(r"```(\w+)\n(.*?)```", re.S)


def _tb_calls(traj_path):
    """[(tool, args)] of the executor's tool calls in a tb transcript, in order (fenced calls in the assistant turns;
    '(tool call)' turns take the tool name from the result that follows). A call that writes the answer file is
    shown without its content. None when the transcript is missing."""
    d = _json(traj_path)
    if not d:
        return None
    tr = [m for m in (d.get("transcript") or []) if isinstance(m, dict)]
    calls = []
    for i, m in enumerate(tr):
        if m.get("role") != "assistant":
            continue
        c = str(m.get("content") or "")
        fs = _FENCE.findall(c)
        if fs:
            calls += [(lang, body.strip()) for lang, body in fs]
        elif c.strip() == "(tool call)":
            nxt = tr[i + 1] if i + 1 < len(tr) and tr[i + 1].get("role") == "user" else {}
            mt = re.match(r"\[tool (\w+)\]", str(nxt.get("content") or ""))
            calls.append((mt.group(1) if mt else "tool", ""))
    return [(t, "(writes the answer file; content not shown)" if "answer.txt" in a and not re.match(r"\s*cat\s", a)
             else a) for t, a in calls]


def _tb_difficulty(tid):
    """task.toml [metadata].difficulty of a tb task (T2T_TB_TASKS roots), '?' if unknown."""
    import tomllib
    for part in os.environ.get("T2T_TB_TASKS", "").split(":"):
        root = part.split("=", 1)[-1]
        p = os.path.join(root, tid, "task.toml")
        if root and os.path.exists(p):
            try:
                return (tomllib.load(open(p, "rb")).get("metadata") or {}).get("difficulty") or "?"
            except Exception:
                return "?"
    return "?"


# ---- task-family readers (11-27: SWE-rebench port of the frozen v4). evimap.reader: tb (default) | swe ----------
_RD = {"name": "tb"}


def _swe_outcome(tdir, tid, phi=None):
    """OK / WRONG / STOPPED / WALL / UNCLASSIFIED for one swe (SWE-rebench) result, from its transcript (executor.py's
    native loop): WALL = no patch and the episode wall-clock cap was hit; STOPPED = no patch otherwise; WRONG = a patch
    was submitted and the tests failed; NaN (environment error) = UNCLASSIFIED."""
    if phi is not None and phi == phi and _ok(phi):
        return "OK"
    d = _json(os.path.join(tdir, f"{tid}.json")) if tdir else None
    if not d:
        return "UNCLASSIFIED"
    if _ok(d.get("phi")):
        return "OK"
    txt = "\n".join(str(m.get("content", "")) for m in (d.get("transcript") or []) if isinstance(m, dict))
    if "no patch submitted" in txt:
        return "WALL" if "wall-clock cap" in txt else "STOPPED"
    if "VERIFIER TEST FAILURES" in txt or "VERIFIER RESULT: not resolved" in txt:
        return "WRONG"
    return "UNCLASSIFIED"


_SWE_EDIT = re.compile(r"(<<|\bsed\s+-i|\btee\b|\bgit\s+apply|\bpatch\b|>\s*[\w./-]+\.(py|txt|cfg|toml|ini|json|yaml|yml|rst|md)\b|"
                       r"\.write\(|open\([^)]*[\"']w)")


def _swe_calls(traj_path):
    """_tb_calls on a swe transcript; a call that edits files (heredoc, sed -i, tee, git apply / patch, redirect into a
    source file, python writes) is shown without its content, as the answer file is in the tb family."""
    c = _tb_calls(traj_path)
    if c is None:
        return None
    return [(t, "(edits a file; content not shown)" if _SWE_EDIT.search(a) else a) for t, a in c]


def _fm_outcome(tdir, tid, phi=None):
    return (_swe_outcome if _RD["name"] == "swe" else _tb_outcome)(tdir, tid, phi)


def _fm_calls(traj_path):
    return (_swe_calls if _RD["name"] == "swe" else _tb_calls)(traj_path)


def _fm_difficulty(tid):
    return "?" if _RD["name"] == "swe" else _tb_difficulty(tid)


# ---- v3: stability classes and the screen plan ---------------------------------------------------
V3_SCREEN = {"n": 24, "sf": 10, "sp": 10}
# v4: screen-plan shares (unstable, always-pass, always-fail) as fractions of the plan
V4_SHARES = (10 / 24, 8 / 24, 6 / 24)
V4_CONTRAST_N = 3
V4_CONTRAST_CAP = 2000


def v4_score(out, p):
    """v4 (E): sum over the screened slots of (outcome - p(t)), outcome 1 for a pass, 0 for a fail (NaN results and
    tasks without p are skipped)."""
    return sum((1.0 if v >= 0.5 else 0.0) - p[t] for t, v in out.items() if t in p and v is not None and v == v)


def v4_sigma(tids, p):
    """v4 (F): sqrt(sum over the slots of p (1 - p)), the score's spread for a candidate that changes nothing."""
    return sum(p[t] * (1 - p[t]) for t in tids if t in p) ** 0.5


def growth_allowance(head_chars, max_chars):
    """v4 (H): how many chars a candidate may add to hooks.py: half of the remaining budget; once less than 1/8 of the
    limit remains, at most 1/16 of the limit (4,000 / 2,000 for 32,000), never more than what remains."""
    rem = max(0, int(max_chars) - int(head_chars))
    return rem // 2 if rem >= int(max_chars) // 8 else min(int(max_chars) // 16, rem)


def hooks_growth_error(head_chars, edits, max_chars, slack=1.0):
    """v4 (H): '' when the change-set keeps hooks.py within the growth allowance (times `slack`), else the message
    (also the discard cause, read back by _discard_cause). The proposer is told the allowance B (slack 1.0); the
    pre-screen discard uses slack 1.1."""
    new = None
    for e in edits or []:
        q = os.path.normpath(str(e.get("path", "")))
        if q.startswith("workspace" + os.sep):
            q = q[len("workspace" + os.sep):]
        if q == os.path.join("harness_code", "hooks.py"):
            new = 0 if e.get("delete") else len(e.get("content") or "")
    if new is None:
        return ""
    allow = growth_allowance(head_chars, max_chars)
    g = new - int(head_chars)
    if g <= allow * slack:
        return ""
    return (f"hooks.py grows +{g:,} > allowance {allow:,} chars ({int(head_chars):,} -> {new:,} of {int(max_chars):,}): "
            f"this round a candidate may add at most {allow:,} chars to hooks.py (half of the remaining budget). "
            "Edit the file in place with targeted changes; do not rewrite or print the whole file.")


def _v3_stability(upto_round, current, kept_rows, kept, sweeps, rc_ev, rc_sb, cur_sweep, recs, v4=False, win_meas=None,
                  v4_decide="v4"):
    """Classes per evidence task from every measurement on the head and its last two lineage ancestors (evidence
    sweeps incl. the round-1 calibration sweep, evidence-phase reruns and parent-side reruns, screen-base reruns):
    SP = the head's own result passes, every counted measurement passed, >= 2 measurements; SF = the same for fail;
    U = anything else. Also the 24-task screen plan: up to 10 SF (longest fail streak first), up to 10 SP (sorted,
    rotating offset (round x 10) mod len(SP)), fill with U failing in the head's sweep, U passing, then the rest."""
    by_id = {x["id"]: x for x in kept_rows}
    head = next((x for x in kept_rows if x["head"]), None)
    chain, x = [], head
    while x is not None and len(chain) < 3:
        chain.append(x["sha"]); x = by_id.get(x["parent"]) if x["parent"] else None
    shas = set(chain)
    meas = {}                                     # tid -> list of phi
    seq = []                                      # (round, outcomes) of the lineage's evidence sweeps, for streaks
    for sha in chain:
        for lab, o in sweeps.get(sha) or []:
            seq.append((int(lab[1:].split("-")[0]), o))
            for t, v in o.items():
                meas.setdefault(t, []).append(v)
    for d in rc_ev.values():
        if d.get("harness") in shas:
            for t, v in (d.get("rerun") or {}).items():
                meas.setdefault(t, []).append(v)
        if d.get("parent") in shas:
            for t, v in (d.get("parent_second") or {}).items():
                meas.setdefault(t, []).append(v)
    for d in rc_sb.values():
        if d.get("harness") in shas:
            for t, v in (d.get("rerun") or {}).items():
                meas.setdefault(t, []).append(v)
    head_meas = {}                                # v4: measurements on the current head only
    if v4:
        # v4 (A): the committed winner's two screen passes are measurements of the tree it became (committed tree =
        # screened tree under the single-lineage rule; only counted when the committed change-set is the screened one)
        for sha in chain:
            for o in (win_meas or {}).get(sha) or []:
                for t, v in o.items():
                    meas.setdefault(t, []).append(v)
        for lab, o in sweeps.get(current) or []:
            for t, v in o.items():
                head_meas.setdefault(t, []).append(v)
        for d in rc_ev.values():
            if d.get("harness") == current:
                for t, v in (d.get("rerun") or {}).items():
                    head_meas.setdefault(t, []).append(v)
        for o in (win_meas or {}).get(current) or []:
            for t, v in o.items():
                head_meas.setdefault(t, []).append(v)
    seq.sort(key=lambda x: x[0])
    tasks = {}
    for t, r in cur_sweep.items():
        m = [v for v in meas.get(t, []) if v is not None and v == v]
        if len(m) >= 2 and _ok(r) and all(_ok(v) for v in m):
            cls = "SP"
        elif len(m) >= 2 and not _ok(r) and not any(_ok(v) for v in m):
            cls = "SF"
        else:
            cls = "U"
        streak = 0
        for _, o in reversed(seq):
            if t in o and not _ok(o[t]):
                streak += 1
            elif t in o:
                break
        tasks[t] = {"class": cls, "n": len(m), "streak": streak, "head": r}
        if v4:
            k = sum(1 for v in m if _ok(v))
            hm = [v for v in head_meas.get(t, []) if v is not None and v == v]
            tasks[t].update({"passes": k, "p": round((k + 0.5) / (len(m) + 1), 4),
                             "v4class": "U" if 0 < k < len(m) else ("SP" if m and k == len(m) else "SF"),
                             "n_head": len(hm), "head_mixed": any(_ok(v) for v in hm) and not all(_ok(v) for v in hm)})
    sf = sorted((t for t, x in tasks.items() if x["class"] == "SF"), key=lambda t: (-tasks[t]["streak"], t))
    sp = sorted(t for t, x in tasks.items() if x["class"] == "SP")
    uf = sorted(t for t, x in tasks.items() if x["class"] == "U" and not _ok(x["head"]))
    up = sorted(t for t, x in tasks.items() if x["class"] == "U" and _ok(x["head"]))
    off = (upto_round * V3_SCREEN["sp"]) % len(sp) if sp else 0
    sp_rot = sp[off:] + sp[:off]
    plan = sf[:V3_SCREEN["sf"]] + sp_rot[:V3_SCREEN["sp"]]
    for t in uf + up + sf[V3_SCREEN["sf"]:] + sp_rot[V3_SCREEN["sp"]:]:
        if len(plan) >= V3_SCREEN["n"]:
            break
        if t not in plan:
            plan.append(t)
    plan = plan[:V3_SCREEN["n"]]
    cnt = {c: sum(1 for x in tasks.values() if x["class"] == c) for c in ("SF", "SP", "U")}
    comp = {c: sum(1 for t in plan if tasks[t]["class"] == c) for c in ("SF", "SP", "U")}
    calib = None
    r1 = recs.get(1) or {}
    if r1.get("v3_calibration_differ") is not None:
        calib = r1["v3_calibration_differ"]
    v3_plan, v3_comp = plan, comp
    if v4:
        # v4 (D): up to 10 / 8 / 6 of the 24 slots: unstable (p closest to 0.5 first), always-pass (rotating as in v3),
        # always-fail (longest-failing first); remaining slots filled in that order
        n = V3_SCREEN["n"]
        nu, nsp, nsf = (int(round(n * f)) for f in V4_SHARES)
        u4 = sorted((t for t, x in tasks.items() if x["v4class"] == "U"), key=lambda t: (abs(tasks[t]["p"] - 0.5), t))
        sp4 = sorted(t for t, x in tasks.items() if x["v4class"] == "SP")
        sf4 = sorted((t for t, x in tasks.items() if x["v4class"] == "SF"), key=lambda t: (-tasks[t]["streak"], t))
        off = (upto_round * nsp) % len(sp4) if sp4 else 0
        sp4 = sp4[off:] + sp4[:off]
        plan = u4[:nu] + sp4[:nsp] + sf4[:nsf]
        for t in u4[nu:] + sp4[nsp:] + sf4[nsf:]:
            if len(plan) >= n:
                break
            plan.append(t)
        plan = plan[:n]
        comp = {c: sum(1 for t in plan if tasks[t]["v4class"] == c) for c in ("SF", "SP", "U")}
        cnt4 = {c: sum(1 for x in tasks.values() if x["v4class"] == c) for c in ("SF", "SP", "U")}
        if v4_decide == "v3":
            # ablation A2: screen plan as in v3 (classes SF / SP / U)
            plan, comp = v3_plan, v3_comp
        sigma = v4_sigma(plan, {t: x["p"] for t, x in tasks.items()})
        return {"v3": True, "v4": True, **({"v4_decide": "v3"} if v4_decide == "v3" else {}),
                "stability": {"tasks": tasks, "counts": cnt, "counts_v4": cnt4, "lineage": chain},
                "screen_plan": {"tids": plan, "composition": comp, "sigma": round(sigma, 4)},
                "calibration_differ": calib}
    return {"v3": True, "stability": {"tasks": tasks, "counts": cnt, "lineage": chain},
            "screen_plan": {"tids": plan, "composition": comp}, "calibration_differ": calib}


def _first_diff(a, b):
    """index of the first step where two call lists differ (len of the shorter one if one is a prefix of the other)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def _v4_contrast(out_dir, tasks, runs_head, runs_parent, prev_shown):
    """v4 (C): up to V4_CONTRAST_N unstable tasks with one passing and one failing run on the current head (else a pair
    between the head and its parent, marked), p closest to 0.5 first, tasks shown last round after the others. Per task:
    p, n, the failing run's failure mode, the number of tool calls of each run, the first step where the calls differ
    (and the step before), the last call of a failing run that ended without an answer, the transcript paths."""
    def _newest(R, t, want_pass):
        for lab, tdir, o in reversed(R):
            v = o.get(t)
            if v is None or v != v or bool(_ok(v)) != want_pass or not tdir:
                continue
            f = os.path.join(tdir, f"{t}.json")
            if os.path.exists(f):
                return lab, tdir, f, v
        return None
    order = sorted((t for t, x in tasks.items() if x.get("v4class") == "U"),
                   key=lambda t: (t in prev_shown, abs(tasks[t]["p"] - 0.5), t))
    picked = []
    for t in order:
        a, b = _newest(runs_head, t, True), _newest(runs_head, t, False)
        if a and b:
            picked.append((t, a, b, None))
        if len(picked) >= V4_CONTRAST_N:
            break
    if len(picked) < V4_CONTRAST_N:
        for t in order:
            if any(t == x[0] for x in picked):
                continue
            a, b = _newest(runs_head, t, True), _newest(runs_head, t, False)
            if a and not b:
                b, mark = _newest(runs_parent, t, False), "failing run on the parent"
            elif b and not a:
                a, mark = _newest(runs_parent, t, True), "passing run on the parent"
            else:
                continue
            if a and b:
                picked.append((t, a, b, mark))
            if len(picked) >= V4_CONTRAST_N:
                break
    out = []
    for t, a, b, mark in picked:
        ca, cb = _fm_calls(a[2]) or [], _fm_calls(b[2]) or []
        i = _first_diff(ca, cb)
        mode = _fm_outcome(b[1], t, b[3])
        rel = lambda f: os.path.relpath(f, out_dir)
        out.append({"tid": t, "p": tasks[t]["p"], "n": tasks[t]["n"], "mode": mode, "parent_side": mark,
                    "pass_run": a[0], "fail_run": b[0], "pass_path": rel(a[2]), "fail_path": rel(b[2]),
                    "n_pass": len(ca), "n_fail": len(cb), "step": i + 1,
                    "before": list(ca[i - 1]) if 0 < i <= len(ca) else None,
                    "pass_call": list(ca[i]) if i < len(ca) else None, "fail_call": list(cb[i]) if i < len(cb) else None,
                    "fail_last": list(cb[-1]) if (cb and mode in ("STOPPED", "WALL")) else None})
    return out


# ---- build -----------------------------------------------------------------------------------
def build(out_dir, upto_round, ws_git=None, extended=False, symmetric=False, groups=None, regression_gap=None,
          v3=False, show_limits=False, force_head=False, v4=False, gate_tol=None, gate_noise=None,
          v4_contrast=True, v4_decide="v4", v4_allowance=True, reader="tb", engine_screen=None):
    """Evidence base as of the start of round `upto_round` (before its proposals): every round
    < upto_round fully, plus round upto_round's evidence sweep if it exists. `extended` (v1) adds
    the apply error of each candidate and the number of flip reruns behind each kept val.
    `symmetric` (v1, F): a flip is confirmed only if a rerun on the base harness repeats the base
    result as well as a rerun on the candidate repeating the candidate result.
    `groups="failure_mode"` (tb / OfficeQA): flips are keyed by failure mode
    read from the transcripts (fixed: the base's mode; broken: what the item became; moves between failure
    modes counted separately) instead of by dataset; needs screen trajectories (round_NN/screen_traj_<lens>).
    `show_limits`: a candidate that failed to apply and was never screened becomes a `discarded`
    row with its cause, and base["limits"] carries the current head's hooks.py size, the static-audit limit and
    how many candidates so far were discarded for exceeding it (STATUS line).
    `v4`: per-task pass-rate estimates p(t), the v4 screen plan and sigma,
    the CONTRAST block (passing vs failing run of the same task on the same harness), the growth allowance in STATUS;
    `gate_tol` / `gate_noise` are the val gate's tolerance and noise guard (for the ANCHOR sentence)."""
    fm = groups == "failure_mode"
    _RD["name"] = reader                          # task-family reader (tb default; swe for SWE-rebench)
    # v3: stability classes per evidence task (SP / SF / U), the screen plan built
    # from them, and screen rows confirmed by the winner-only candidate reruns on SF / SP tasks
    ws_git = ws_git or os.path.join(out_dir, "workspace")
    recs = _rounds(out_dir)
    r0 = recs.get(0) or {}
    rounds = sorted(k for k in recs if isinstance(k, int) and 0 < k <= upto_round)
    # harness heads: HEAD before each round, kept heads
    head = r0.get("ws_head"); kept = {0: head}; head_before = {}
    for r in range(1, upto_round + 1):           # the current round may have no record yet
        head_before[r] = head
        rec = recs.get(r) or {}
        if r < upto_round and rec.get("kept") and rec.get("ws_head"):
            head = rec["ws_head"]; kept[r] = rec["ws_head"]
    current = head_before.get(upto_round, head)
    # evidence sweeps by harness sha (with repeats)
    sweeps = {}                                   # sha -> [(label, {tid: phi})]
    if r0.get("train_outcomes"):
        sweeps.setdefault(r0.get("ws_head"), []).append(("r0-evidence", {t: float(v) for t, v in r0["train_outcomes"].items()}))
    fresh = {}                                    # round -> True if its evidence sweep was run (not reused)
    for r in range(1, upto_round + 1):
        o = _json(os.path.join(out_dir, f"round_{r:02d}", "outcomes.json"))
        tdir = os.path.join(out_dir, f"round_{r:02d}", "traj_train")
        if not o and os.path.isdir(tdir) and r == upto_round:
            # outcomes.json is written with the round's evidence files; before that (offline
            # preview) the sweep is read from its trajectories (NaN episodes are missing there too)
            o = {}
            for f in glob.glob(os.path.join(tdir, "*.json")):
                d = _json(f, {})
                if d.get("phi") is not None and d["phi"] == d["phi"]:
                    o[d.get("instance_id") or os.path.basename(f)[:-5]] = float(d["phi"])
        fresh[r] = bool(o) and os.path.isdir(tdir) and bool(os.listdir(tdir))
        if o and fresh[r]:
            sweeps.setdefault(head_before.get(r), []).append((f"r{r}-evidence", o))
    # re-confirmation records
    rc_ev, rc_scr, rc_sb = {}, {}, {}
    # only what existed at the start of round upto_round (before its proposals): screen reruns of
    # earlier rounds, evidence reruns up to and including this round's evidence sweep
    for p in glob.glob(os.path.join(out_dir, "evimap", "reconfirm", "round_*_evidence.json")):
        d = _json(p, {})
        if int(d.get("round", 0)) <= upto_round:
            rc_ev[int(d.get("round", 0))] = d
    for p in glob.glob(os.path.join(out_dir, "evimap", "reconfirm", "round_*_screen_*.json")):
        d = _json(p, {})
        if int(d.get("round", 0)) < upto_round:
            if p.endswith("_screen_base.json"):
                if symmetric:
                    rc_sb[int(d.get("round", 0))] = d
                continue
            rc_scr[(int(d.get("round", 0)), d.get("lens"))] = d
    unstable = set()

    def _note_unstable(a, b):
        for t in set(a) & set(b):
            if _ok(a[t]) != _ok(b[t]):
                unstable.add(t)
    for sha, lst in sweeps.items():
        for (_, a), (_, b) in zip(lst, lst[1:]):
            _note_unstable(a, b)
    for d in rc_ev.values():
        _note_unstable(d.get("first", {}), d.get("rerun", {}))
    for d in rc_scr.values():
        _note_unstable(d.get("first", {}), d.get("rerun", {}))
    if symmetric:
        for d in rc_sb.values():
            _note_unstable(d.get("first", {}), d.get("rerun", {}))
        for d in rc_ev.values():
            _note_unstable(d.get("parent_first", {}), d.get("parent_second", {}))
    for r in rounds:
        if r >= upto_round:
            continue
        for x in (recs[r].get("flip_confirm") or []):
            if not x.get("confirmed") and x.get("claim") == "flaky":
                unstable.add(x.get("tid"))

    stab_by_round = {}
    if v3:
        for r in rounds:
            d = _json(os.path.join(out_dir, "evimap", f"round_{r:02d}", "stability.json"))
            if d:
                stab_by_round[r] = {t: x["class"] for t, x in (d.get("tasks") or {}).items()}
    # candidates
    rows = []
    for r in rounds:
        if r >= upto_round:
            continue
        rec = recs[r]
        adir = os.path.join(out_dir, "audit", f"round_{r:02d}")
        screen = _json(os.path.join(adir, "screen.json"), {}) or {}
        base_ws = os.path.join(out_dir, f"round_{r:02d}", "workspace")
        for cp in sorted(glob.glob(os.path.join(adir, "candidates", "*.json"))):
            c = _json(cp, {})
            lens = c.get("lens") or os.path.basename(cp)[:-5]
            hist = [h if isinstance(h, str) else h.get("status", "?") for h in c.get("status_history", [])]
            if hist.count("proposed") > 1:            # resumed round: keep the last attempt
                hist = hist[len(hist) - 1 - hist[::-1].index("proposed"):]
            status = hist[-1] if hist else c.get("status", "?")
            if status in ("episode_failed", "duplicate_disqualified", "single_candidate_no_screen") \
                    and lens not in screen:
                continue
            row = {"round": r, "lens": lens, "status": status,
                   "label": (c.get("description") or "")[:140].replace("\n", " "),
                   "parts": None,
                   "parent": head_before.get(r), "measured_on": None,
                   "fixed": {}, "broken": {}, "unconfirmed": 0, "ufix": {}, "ubreak": {}, "items": {}}
            if fm:
                row["moved"] = 0
                bdir = _base_traj_dir(sweeps, head_before.get(r), r, out_dir)
                cdir = os.path.join(out_dir, f"round_{r:02d}", f"screen_traj_{lens}")
            # screen measurement (on HEAD)
            S = screen.get(lens) or {}
            rr = rc_scr.get((r, lens), {}).get("rerun", {})
            sb = rc_sb.get(r, {}).get("rerun", {})
            if S.get("tasks"):
                row["measured_on"] = f"screen({len(S['tasks'])})"
                row["screen_score"] = {"candidate": sum(_ok(x.get("candidate")) for x in S["tasks"]),
                                       "base": sum(_ok(x.get("baseline")) for x in S["tasks"]),
                                       "n": len(S["tasks"])}
                for x in S["tasks"]:
                    t, b, cnd = x["tid"], x.get("baseline"), x.get("candidate")
                    row["items"][t] = {"base": b, "cand": [cnd] + ([rr[t]] if t in rr else [])}
                    if fm:
                        bm, cm = _fm_outcome(bdir, t, b), _fm_outcome(cdir, t, cnd)
                        row["items"][t]["modes"] = [bm, cm]
                        if not _ok(b) and not _ok(cnd) and bm != cm and bm in FM_MODES and cm in FM_MODES:
                            row["moved"] += 1
                    if _ok(b) == _ok(cnd):
                        continue
                    agree = t in rr and _ok(rr[t]) == _ok(cnd)
                    if v3 and r in stab_by_round:
                        # v3: the base side of an SF / SP task is stable by construction; U tasks stay unconfirmed
                        agree = agree and stab_by_round[r].get(t) in ("SF", "SP")
                    elif symmetric:
                        agree = agree and t in sb and _ok(sb[t]) == _ok(b)
                        if t in sb:
                            row["items"][t]["base_rerun"] = sb[t]
                    ds = (bm if _ok(cnd) else cm) if fm else _dataset(t)
                    if agree and _ok(cnd):
                        row["fixed"][ds] = row["fixed"].get(ds, 0) + 1
                    elif agree:
                        row["broken"][ds] = row["broken"].get(ds, 0) + 1
                    else:
                        row["unconfirmed"] += 1
                        u = row["ufix"] if _ok(cnd) else row["ubreak"]
                        u[ds] = u.get(ds, 0) + 1
            # committed: full evidence set, its harness vs the harness it was committed on
            if status == "committed":
                br = rec.get("base_round")
                parent = kept.get(br) if br is not None and br in kept else head_before.get(r)
                row["parent"] = parent
                row["val"] = {"parent": None, "after": rec.get("val_score_after"),
                              "engine_before": rec.get("val_score_before"),
                              "engine_before_is_parent": parent == head_before.get(r),
                              "fixed": len((rec.get("verdict") or {}).get("fixed", [])),
                              "lost": len((rec.get("verdict") or {}).get("regressed", []))}
                commit = rec.get("ws_head")
                later = [k for k in range(r + 1, upto_round + 1) if head_before.get(k) == commit and fresh.get(k)]
                psweep = sweeps.get(parent) or []
                if later and psweep:
                    k = later[0]
                    after = next(o for lab, o in sweeps[commit] if lab == f"r{k}-evidence")
                    before = psweep[-1][1]
                    rv = (rc_ev.get(k) or {}).get("rerun", {})
                    pv = (rc_ev.get(k) or {}).get("parent_second", {})
                    row["measured_on"] = f"evidence({len(after)}) r{k}" if fm else f"evidence(130) r{k}"
                    row["fixed"], row["broken"], row["unconfirmed"], row["items"] = {}, {}, 0, {}
                    row["ufix"], row["ubreak"] = {}, {}
                    if fm:
                        row["moved"] = 0
                        bdir = _traj_dir_of(psweep[-1][0], out_dir)
                        cdir = os.path.join(out_dir, f"round_{k:02d}", "traj_train")
                    for t in sorted(set(before) & set(after)):
                        row["items"][t] = {"base": before[t], "cand": [after[t]] + ([rv[t]] if t in rv else [])}
                        if fm:
                            bm, cm = _fm_outcome(bdir, t, before[t]), _fm_outcome(cdir, t, after[t])
                            row["items"][t]["modes"] = [bm, cm]
                            if not _ok(before[t]) and not _ok(after[t]) and bm != cm and bm in FM_MODES and cm in FM_MODES:
                                row["moved"] += 1
                        if _ok(before[t]) == _ok(after[t]):
                            continue
                        agree = t in rv and _ok(rv[t]) == _ok(after[t])
                        if symmetric and not v4:     # v4 (B): evidence reruns are spent on the head only
                            agree = agree and t in pv and _ok(pv[t]) == _ok(before[t])
                            if t in pv:
                                row["items"][t]["base_rerun"] = pv[t]
                        ds = (bm if _ok(after[t]) else cm) if fm else _dataset(t)
                        if agree and _ok(after[t]):
                            row["fixed"][ds] = row["fixed"].get(ds, 0) + 1
                        elif agree:
                            row["broken"][ds] = row["broken"].get(ds, 0) + 1
                        else:
                            row["unconfirmed"] += 1
                            u = row["ufix"] if _ok(after[t]) else row["ubreak"]
                            u[ds] = u.get(ds, 0) + 1
                elif not later:
                    row["full_set"] = "not re-measured"
            if v3:
                lab = ((rec.get("verdict") or {}).get("label"))
                if status == "committed" and lab == "REVERTED":
                    row["status"] = "reverted"
                    row["val"] = {"parent": rec.get("val_score_before"), "after": rec.get("val_score_after"),
                                  "engine_before": rec.get("val_score_before"), "engine_before_is_parent": True,
                                  "fixed": 0, "lost": 0}
                for e in (rec.get("search") or {}).get("screen") or []:
                    if e.get("lens") == lens and e.get("v3_score") is not None:
                        row["v3s"] = {k: e.get(k) for k in ("sf_fixed", "u_fixed", "sp_broken", "u_broken", "v3_score")}
                    if v4 and e.get("lens") == lens and e.get("v4_score") is not None:
                        row["v4s"] = {k: e.get(k) for k in ("v4_score", "v4_score2", "v4_mean", "v4_bar")}
            if show_limits and status in ("apply_failed", "smoke_failed") and not S.get("tasks"):
                row["status"], row["cause"] = "discarded", _discard_cause(c.get("error"))
            row["parts"] = parts_touched(base_ws, c.get("edits") or [], ws_git=ws_git, parent=row["parent"])
            row["distance"] = _distance(ws_git, row["parent"], current)
            row["net"] = sum(row["fixed"].values()) - sum(row["broken"].values())
            if extended:
                row["error"] = c.get("error")
            rows.append(row)

    # kept harnesses (A): id, parent, evidence solved per dataset, val
    sha_id = {sha: (f"r{k}") for k, sha in kept.items()}
    val_of = {0: (sum(_ok(v) for v in (r0.get("val_outcomes") or {}).values()), len(r0.get("val_outcomes") or {}))}
    for k in kept:
        if k and (recs.get(k) or {}).get("val_score_after"):
            a, b = recs[k]["val_score_after"].split("/")
            val_of[k] = (int(a), int(b))
    kept_rows = []
    for k, sha in sorted(kept.items()):
        rec = recs.get(k) or {}
        if k == 0:
            par = None
        else:
            br = rec.get("base_round")
            par = kept.get(br) if br is not None and br in kept else head_before.get(k)
        sw = (sweeps.get(sha) or [])
        ev = sw[-1][1] if sw else None
        per = {}
        if ev:
            for t, v in ev.items():
                d = per.setdefault(_dataset(t), [0, 0]); d[0] += _ok(v); d[1] += 1
        kept_rows.append({"id": f"r{k}", "round": k, "sha": sha, "parent": sha_id.get(par) if par else None,
                          "evidence": {d: f"{a}/{n}" for d, (a, n) in sorted(per.items())} if ev else None,
                          "evidence_total": f"{sum(a for a, _ in per.values())}/{sum(n for _, n in per.values())}" if ev else None,
                          "val": f"{val_of[k][0]}/{val_of[k][1]}" if k in val_of else None,
                          "head": sha == current})
        if extended:
            kept_rows[-1]["flip_reruns"] = len(rec.get("flip_confirm") or []) if k else 0
    best = max((x for x in kept_rows if x["val"]), key=lambda x: (int(x["val"].split("/")[0]), x["round"]), default=None)
    for x in kept_rows:
        x["best_val"] = best is not None and x["id"] == best["id"]
    for row in rows:
        if row.get("val") is not None:
            pid = sha_id.get(row["parent"])
            row["val"]["parent"] = (kept_rows[[x["id"] for x in kept_rows].index(pid)]["val"]
                                    if pid in [x["id"] for x in kept_rows] else None)
            row["parent_id"] = pid
        else:
            row["parent_id"] = sha_id.get(row["parent"])
    # status of the current harness on the evidence set
    meas = [o for _, o in sweeps.get(current, [])]
    rc_cur = (rc_ev.get(upto_round) or {}).get("rerun", {})
    cur_sweep = meas[-1] if meas else {}
    traj_round = next((k for k in range(upto_round, 0, -1) if fresh.get(k) and head_before.get(k) == current), None)
    status = {}
    for t, v in cur_sweep.items():
        ds = _dataset(t)
        s = status.setdefault(ds, {"items": 0, "solved": 0, "failing_all": 0, "unstable": 0,
                                   "types": {"no_answer": [], "format": [], "partial": [], "other": []},
                                   "pairs": {}})
        s["items"] += 1
        s["solved"] += _ok(v)
        allm = [o[t] for o in meas if t in o] + ([rc_cur[t]] if t in rc_cur else [])
        if allm and not any(_ok(x) for x in allm):
            s["failing_all"] += 1
            f = _failure(os.path.join(out_dir, f"round_{traj_round:02d}", "traj_train", f"{t}.json")) if traj_round else None
            kind = f[0] if f else "other"
            s["types"][kind].append(t)
            if f and f[1]:
                s["pairs"][f"{f[1][0]} -> {f[1][1]}"] = s["pairs"].get(f"{f[1][0]} -> {f[1][1]}", 0) + 1
        s["unstable"] += t in unstable
    if fm:
        # STATUS by failure mode: always-failing items of the current harness, the mode read from its newest
        # evidence transcripts; plus the benchmark's own difficulty label (solved of easy / hard)
        tdir = os.path.join(out_dir, f"round_{traj_round:02d}", "traj_train") if traj_round else _traj_dir_of(
            (sweeps.get(current) or [("r0-evidence", {})])[-1][0], out_dir)
        sfm = {"items": len(cur_sweep), "solved": sum(_ok(v) for v in cur_sweep.values()),
               "failing": {"STOPPED": [], "WALL": [], "WRONG": [], "UNCLASSIFIED": []},
               "unstable": sum(1 for t in cur_sweep if t in unstable), "difficulty": {}}
        for t, v in sorted(cur_sweep.items()):
            allm = [o[t] for o in meas if t in o] + ([rc_cur[t]] if t in rc_cur else [])
            if allm and not any(_ok(x) for x in allm):
                sfm["failing"].setdefault(_fm_outcome(tdir, t, v), []).append(t)
            dl = _fm_difficulty(t)
            d = sfm["difficulty"].setdefault(dl, [0, 0]); d[0] += _ok(v); d[1] += 1
        extra_fm = {"groups": "failure_mode", "status_fm": sfm,
                    "regression_gap": int(regression_gap) if regression_gap is not None else REGRESSION_GAP}
    else:
        extra_fm = {}
    extra = {"symmetric": True} if symmetric else {}
    extra.update(extra_fm)
    win_meas, win_runs = {}, {}
    if v4:
        # the committed winner's two screen passes (first pass: audit screen.json; second pass: its reconfirm file)
        for k in rounds:
            rec = recs.get(k) or {}
            if k >= upto_round or not rec.get("kept") or not rec.get("ws_head"):
                continue
            wl = (rec.get("search") or {}).get("winner_lens")
            e = next((x for x in (rec.get("search") or {}).get("screen") or [] if x.get("lens") == wl), {})
            if not wl or not e.get("sha") or e.get("sha") != rec.get("edits_sha"):
                continue                          # repaired after screening: the screened tree is not the commit
            S = (_json(os.path.join(out_dir, "audit", f"round_{k:02d}", "screen.json"), {}) or {}).get(wl) or {}
            first = {x["tid"]: x.get("candidate") for x in S.get("tasks") or []}
            d2 = rc_scr.get((k, wl), {})
            second = (d2.get("rerun") or {}) if d2.get("second_pass") else {}
            win_meas[rec["ws_head"]] = [second] if second else []   # the first pass selected the winner (biased up)
            rd = os.path.join(out_dir, f"round_{k:02d}")
            win_runs[rec["ws_head"]] = ([(f"r{k}-screen", os.path.join(rd, f"screen_traj_{wl}"), first)] if first else []) + \
                ([(f"r{k}-screen-2nd", os.path.join(rd, f"screen_traj2_{wl}"), second)] if second else [])
    if v3:
        extra.update(_v3_stability(upto_round, current, kept_rows, kept, sweeps, rc_ev, rc_sb, cur_sweep, recs,
                                   **({"v4": True, "win_meas": win_meas} if v4 else {}),
                                   **({"v4_decide": "v3"} if v4 and v4_decide == "v3" else {})))
    if v4 and extra.get("stability"):
        def _runs_on(sha):
            R = [(lab, _traj_dir_of(lab, out_dir), o) for lab, o in sweeps.get(sha) or []]
            for k, d in sorted(rc_ev.items()):
                if d.get("v4") and d.get("harness") == sha:
                    R.append((f"r{k}-evidence-rerun", evrerun_dir(out_dir, k), d.get("rerun") or {}))
            R += win_runs.get(sha, [])
            kind = {"evidence": 0, "evidence-rerun": 1, "screen": 2, "screen-2nd": 3}
            return sorted(R, key=lambda x: (int(x[0][1:].split("-")[0]), kind.get(x[0].split("-", 1)[1], 9)))
        hk = next((x for x in kept_rows if x["head"]), None)
        par_sha = next((x["sha"] for x in kept_rows if hk and x["id"] == hk["parent"]), None)
        prev = _json(os.path.join(out_dir, "evimap", f"round_{upto_round - 1:02d}", "contrast.json"), {}) or {}
        rh, rp = _runs_on(current), (_runs_on(par_sha) if par_sha else [])
        extra["contrast"] = _v4_contrast(out_dir, extra["stability"]["tasks"], rh, rp, set(prev.get("tids") or []))
        # LARGEST GAP under v4: expected failing dev tasks per failure mode on an average run, sum of (1 - p) attributed
        # to the mode of the task's most recent failing run (head runs first, then the parent's)
        gv = {}
        for t, x in extra["stability"]["tasks"].items():
            mode = None
            for lab, tdir, o in list(reversed(rh)) + list(reversed(rp)):
                v = o.get(t)
                if v is not None and v == v and not _ok(v):
                    mode = _fm_outcome(tdir, t, v)
                    break
            if mode is None:
                continue
            g = gv.setdefault(mode, {"expected": 0.0, "always": 0, "sometimes": 0})
            g["expected"] += 1 - x["p"]
            g["always" if x["v4class"] == "SF" else "sometimes"] += 1
        extra["gap_v4"] = {m: dict(g, expected=round(g["expected"], 2)) for m, g in gv.items()}
        extra["gate"] = {"tolerance": gate_tol, "noise": gate_noise}
        if not v4_contrast:
            # ablation A1: no CONTRAST block (and its heading sentence), LARGEST GAP in the v3 wording
            extra["no_contrast"] = True
            extra.pop("gap_v4", None)
    if show_limits:
        from verse.evolution.hooks_runtime import MAX_HOOKS_SOURCE
        src = _git_file(ws_git, current, "harness_code/hooks.py") if ws_git and current else None
        extra["limits"] = {"hooks_chars": len(src or ""), "hooks_known": src is not None, "max": MAX_HOOKS_SOURCE,
                           "candidates": len(rows),
                           "over": sum(1 for r in rows if r.get("cause", "").startswith("hooks.py ") and ">" in r["cause"])}
        if v4 and v4_allowance:
            extra["limits"]["allowance"] = growth_allowance(len(src or ""), MAX_HOOKS_SOURCE)
    if force_head:
        extra["force_head"] = True
    if v4 and v4_decide == "engine":
        # ablation B2 (noselect): selection by the engine's default screen (engine_screen = {"n": screen tasks,
        # "pass": passing tasks among them}); the ANCHOR states that rule instead of v4's
        extra["v4_decide"] = "engine"
        extra["engine_screen"] = dict(engine_screen or {})
    if reader != "tb":
        extra["reader"] = reader
    return {**extra, "round": upto_round, "current_head": current, "current_id": sha_id.get(current),
            "kept": kept_rows, "status": status, "rows": rows,
            "unstable": sorted(unstable),
            "extra_evals": {k: v.get("n_reruns", 0) for k, v in rc_ev.items()},
            "extra_evals_screen": {f"{k[0]}:{k[1]}": v.get("n_reruns", 0) for k, v in rc_scr.items()}}


# ---- render ----------------------------------------------------------------------------------
_ABBR = {"LawBench": "Law", "Symptom2Disease": "S2D", "USPTO": "USPTO"}


def _dirn(pos, neg, datasets):
    return " · ".join(f"{_ABBR.get(d, d)} +{pos.get(d, 0)}/−{neg.get(d, 0)}" for d in datasets)


def _tag(parts):
    t = []
    if "system_prompt.md" in parts:
        t.append("prompt")
    if any(p.startswith("hooks:") for p in parts):
        t.append("hooks")
    for name, key in (("skills", "skills"), ("workflow", "workflow.md"), ("memory", "memory.md"),
                      ("tool_notes", "tool_notes"), ("middleware", "middleware"), ("subagents", "subagents")):
        if key in parts:
            t.append(name)
    return "+".join(t) or "-"


def render(base, max_chars=MAX_CHARS, keep_nearest=KEEP_NEAREST):
    datasets = sorted(base["status"]) or sorted({_dataset(t) for r in base["rows"] for t in r["items"]})
    L = ["## MEASURED EFFECTS (computed by the runner from re-confirmed measurements; replaces history and notes)",
         "CONFIRMED = a rerun on the same harness agreed with the first result; other flips are unconfirmed. "
         "Counts are +fixed/−broken per dataset. Unstable = items that gave two different results on one harness.",
         "", "### KEPT HARNESSES"]
    for x in base.get("kept", []):
        mark = " [CURRENT HEAD]" * x["head"] + " [BEST VAL]" * x["best_val"]
        ev = (" · ".join(f"{_ABBR.get(d, d)} {v}" for d, v in x["evidence"].items()) + f" · all {x['evidence_total']}"
              if x["evidence"] else "evidence not measured")
        L.append(f"- {x['id']}{mark}: parent {x['parent'] or '-'}; evidence {ev}; val {x['val'] or '?'}")
    L += ["", "### STATUS of the current harness on the evidence set (failing items by type, up to 3 ids each)"]
    for ds, s in sorted(base["status"].items()):
        ty = s["types"]
        parts = []
        for k, name in (("no_answer", "no answer or cut"), ("format", "format"), ("partial", "partial"), ("other", "other wrong")):
            ids = ty[k]
            parts.append(f"{name} {len(ids)}" + (f" ({', '.join(ids[:3])})" if ids else ""))
        pairs = [f"{k} (x{n})" for k, n in sorted(s["pairs"].items(), key=lambda x: -x[1]) if n >= 2][:3]
        L.append(f"- {_ABBR.get(ds, ds)}: {s['solved']}/{s['items']} solved; failing in every measurement {s['failing_all']}: "
                 + "; ".join(parts) + f"; unstable {s['unstable']}"
                 + (f"; repeated gold -> predicted: " + "; ".join(pairs) if pairs else ""))
    rows = sorted(base["rows"], key=lambda r: (r["distance"] if r["distance"] is not None else 10 ** 6, -r["round"], r["lens"]))
    keep = rows[:keep_nearest] + [r for r in rows[keep_nearest:] if r["net"] >= 2]
    L += ["", "### EFFECTS of past evaluated candidates (nearest to the current harness first)",
          "round/lens | status | parts | parent | measured on | confirmed | unconfirmed | distance | label"]
    head = "\n".join(L)
    body = []
    for r in keep:
        meas = r["measured_on"] or "not measured"
        if r.get("screen_score"):
            ss = r["screen_score"]
            meas += f" {ss['candidate']}/{ss['n']} vs base {ss['base']}/{ss['n']}" if meas.startswith("screen") else ""
        if r.get("full_set") == "not re-measured":
            meas += "; full set not re-measured"
        line = (f"- r{r['round']}/{r['lens']} | {r['status']} | {_tag(r['parts'])} | {r.get('parent_id') or '?'} | {meas} | "
                f"{_dirn(r['fixed'], r['broken'], datasets)} | {_dirn(r.get('ufix', {}), r.get('ubreak', {}), datasets)} | "
                f"{r['distance'] if r['distance'] is not None else '?'} | {r['label']}")
        v = r.get("val")
        if v:
            line += f" || val {v['parent'] or '?'} -> {v['after']}"
            if v.get("engine_before_is_parent"):
                line += f" (engine-confirmed fixed {v['fixed']}, lost {v['lost']})"
        body.append(line)
    tail = "\nFull per-item data: evimap/effects.json and evimap/effects.md in this run directory."
    out = head
    n = 0
    for line in body:                         # nearest first; overflow drops the farthest rows
        if len(out) + len(line) + 1 + len(tail) + 60 > max_chars:
            break
        out += "\n" + line
        n += 1
    if n < len(body):
        out += f"\n(+{len(body) - n} more rows in evimap/effects.md)"
    out += tail
    if len(out) > max_chars:                  # only if KEPT + STATUS alone exceed the cap
        mark = f"\n... (cut at {max_chars} chars; +{len(body) - n} more rows in evimap/effects.md)"
        out = out[:max(0, max_chars - len(mark))] + mark
    return out


def write_round_files(base, rdir):
    d = os.path.join(rdir, "evimap")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "effects.json"), "w") as f:
        json.dump(base, f, indent=1)
    L = [render(base, max_chars=10 ** 9, keep_nearest=10 ** 6), "", "## Per-item results per candidate (base -> candidate [rerun])"]
    for r in base["rows"]:
        L.append(f"\n### r{r['round']}/{r['lens']} ({r['status']}, {r['measured_on']})")
        for t, x in sorted(r["items"].items()):
            if _ok(x["base"]) != _ok(x["cand"][0]) or len(x["cand"]) > 1:
                L.append(f"- {t}: {x['base']} -> {x['cand']}")
    with open(os.path.join(d, "effects.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def strip_history(history):
    """history.json for the proposer's run dir in evimap mode: runner fields only."""
    keep = ("round", "kept", "val_score_before", "val_score_after", "files", "base_round", "train_score")
    out = []
    for h in history:
        x = {k: h.get(k) for k in keep if k in h}
        x["verdict_label"] = (h.get("verdict") or {}).get("label")
        x["label"] = (h.get("description") or "")[:80]
        out.append(x)
    return out


# ---- v1 ------------------------------------------------------
# Information-only changes on top of v0: ANCHOR replaces KEPT HARNESSES (no best-val mark), compact
# EFFECTS rows, a DIRECTIONS aggregate, no per-item files in the proposer's run directory.
V1_MAX_CHARS = 8000
V1_KEEP_NEAREST = 24
V1_MD_CAP = 16000
REGRESSION_GAP = 4          # val items out of 130: below this, differences are within rerun noise
GAP_SENTENCE = ("This round your proposal must work on the LARGEST GAP dataset through one of its "
                "least-tried parts as listed in DIRECTIONS.")
_LENS_SHORT = {"sample_a": "a", "sample_b": "b", "sample_c": "c"}
# "Tried on a dataset" (DIRECTIONS): the candidate had a confirmed flip on that dataset, or its
# label names the dataset (case-insensitive patterns below); unconfirmed flips do not count
# Program-only rule.
_DS_NAMES = {"USPTO": r"uspto|reaction|smiles", "LawBench": r"law|charge|罪名",
             "Symptom2Disease": r"symptom|s2d|disease"}
# Direction tags. With prose_merge (textclf: every markdown component is assembled into the one
# system message, so they are one direction) the markdown parts form one tag "prose" and hooks.py
# is split into its surfaces; otherwise the v0 tags.
_V0_TAGS = ["prompt", "hooks", "skills", "workflow", "memory", "tool_notes", "middleware", "subagents"]
_MERGED_TAGS = ["hooks:predict", "hooks:learn_from_batch", "hooks:__init__", "hooks:helpers", "prose"]
# tb (OfficeQA): the tool-loop hook surfaces; extra_tools/run_tool together; every other method or module code
# is hooks:helpers; markdown merged into prose (the tb system message is one assembled block too)
_MERGED_TAGS_TB = ["hooks:system_prompt", "hooks:before_llm", "hooks:after_llm", "hooks:before_tool",
                   "hooks:after_tool", "hooks:on_turn_end", "hooks:tools", "hooks:helpers", "prose"]
# "Tried on a failure mode" (tb DIRECTIONS): a confirmed fix of that mode, or the label names it (case-insensitive
# patterns below; breaks do not count). Program-only rule.
_MODE_NAMES_SWE = {"STOPPED": r"stopped|no patch|empty patch|stopp", "WALL": r"wall|time|budget|cap|slow",
                   "WRONG": r"wrong|incorrect|test fail|regression|patch"}
_MODE_NAMES = {"STOPPED": r"stopped|no answer|answer file|stopp", "WALL": r"wall|time|budget|cap|slow",
               "WRONG": r"wrong|incorrect|calculation|unit|lookup"}


def _dir_tags_tb(parts):
    out = set()
    for p in parts:
        if p in ("hooks:system_prompt", "hooks:before_llm", "hooks:after_llm", "hooks:before_tool",
                 "hooks:after_tool", "hooks:on_turn_end"):
            out.add(p)
        elif p in ("hooks:extra_tools", "hooks:run_tool"):
            out.add("hooks:tools")
        elif p.startswith("hooks:"):
            out.add("hooks:helpers")
        else:
            out.add("prose")
    return sorted(out)


def _dir_tags(parts, prose_merge):
    if not prose_merge:
        t = _tag(parts)
        return [] if t == "-" else t.split("+")
    out = set()
    for p in parts:
        if p in ("hooks:predict", "hooks:learn_from_batch", "hooks:__init__"):
            out.add(p)
        elif p.startswith("hooks:"):
            out.add("hooks:helpers")
        else:
            out.add("prose")
    return sorted(out)


def _short_err(e):
    e = str(e or "")
    if "> limit" in e or "too long" in e:
        return "too long"
    if "syntax error" in e:
        return "syntax error"
    if "no edits" in e:
        return "no edits"
    e = re.sub(r"^(apply failed:\s*)", "", e).strip().splitlines()[0] if e.strip() else "?"
    return e[:16]


_OVER = re.compile(r"hooks\.py is (\d+) chars > limit (\d+)")
_GROW = re.compile(r"hooks\.py grows \+([\d,]+) > allowance ([\d,]+)")


def _discard_cause(e):
    """The cause of a discarded candidate, e.g. 'hooks.py 33,412 > 32,000', 'no edits', 'syntax error'."""
    e = str(e or "")
    m = _OVER.search(e)
    if m:
        return f"hooks.py {int(m.group(1)):,} > {int(m.group(2)):,}"
    m = _GROW.search(e)
    if m:
        return f"hooks.py +{m.group(1)} > allowance {m.group(2)}"
    if "syntax error" in e:
        return "syntax error"
    if "no edits" in e:
        return "no edits"
    return _short_err(e)


def _limits_line(base):
    x = base["limits"]
    n = f"{x['hooks_chars']:,}" if x.get("hooks_known", True) else "?"
    if x.get("allowance") is not None:
        return (f"- hooks.py of the current head: {n} chars of {x['max']:,}. This round a candidate may add at most "
                f"{x['allowance']:,} chars to it; larger candidates are discarded without being screened. {x['over']} of "
                f"the last {x['candidates']} candidates were discarded for size. Edit the file in place with targeted "
                "changes; do not rewrite or print the whole file.")
    return (f"- hooks.py of the current head: {n} chars of {x['max']:,} allowed. A candidate whose hooks.py exceeds the "
            f"limit is discarded without being screened; {x['over']} of the last {x['candidates']} candidates were "
            f"discarded for this.")


def _val_n(v):
    try:
        return int(str(v).split("/")[0])
    except (ValueError, TypeError):
        return None


def _sum(d):
    return sum(d.values()) if d else 0


def _revert_sentence(base, head):
    """v4: ' A commit that lowers val by k or more of n below the best kept val is reverted.' from the gate's tolerance
    and noise guard (tolerance_gate: reverted iff score < best - tol and |delta passed| >= noise)."""
    k = _revert_k(base, head)
    if k is None:
        return ""
    return f" A commit that lowers val by {k} or more of {str(head.get('val')).split('/')[-1]} below the best kept val is reverted."


def _revert_k(base, head):
    g = base.get("gate") or {}
    n = str(head.get("val") or "").split("/")[-1]
    if g.get("tolerance") is None or not n.isdigit():
        return None
    n = int(n)
    return next(k for k in range(1, n + 2) if k / n > float(g["tolerance"]) + 1e-12 and k >= int(g.get("noise") or 0))


def _anchor_lines(base):
    kept = {x["id"]: x for x in base.get("kept", [])}
    head = next((x for x in base.get("kept", []) if x["head"]), None)
    L = ["### ANCHOR"]
    if head is None:
        return L + ["- head not identified"]
    chain, x, seen = [], head, set()
    while x is not None and x["id"] not in seen:
        seen.add(x["id"]); chain.append(x["id"])
        x = kept.get(x["parent"]) if x["parent"] else None
    L.append("lineage: " + " > ".join(reversed(chain)) + " (head)")

    def _desc(x, role):
        ev = (" · ".join(f"{_ABBR.get(d, d)} {v}" for d, v in x["evidence"].items())
              if x["evidence"] else "evidence not measured")
        fr = x.get("flip_reruns", 0)
        meas = "journaled, 1 sweep" + (f" + {fr} flip reruns" if fr else "")
        return f"- {role} {x['id']}: evidence {ev}; val {x['val'] or '?'} ({meas})"
    L.append(_desc(head, "head"))
    if base.get("force_head"):
        L.append(f"Every candidate is applied to the current head ({head['id']}); a base_round other than the head is ignored.")
    if base.get("v4_decide") == "engine":
        es = base.get("engine_screen") or {}
        L.append(f"Candidates are screened on {es.get('n')} dev tasks (their predicted fixes and other failing tasks, plus "
                 f"{es.get('pass')} passing); the candidate with the most fixes minus breaks is evaluated on val and kept.")
    elif base.get("v4") and base.get("screen_plan") and base.get("v4_decide") != "v3":
        c, sg = base["screen_plan"]["composition"], base["screen_plan"].get("sigma") or 0.0
        L.append(f"Candidates are screened on {c['U']} unstable, {c['SP']} always-passing and {c['SF']} always-failing dev "
                 "tasks; each task counts by how far the candidate's result is from the head's measured pass rate on it "
                 "(a fix of an always-failing task counts about +1, a break of an always-passing task about -1). The "
                 "winner is screened a second time on the same tasks; the round is committed only if the second pass "
                 f"scores above 0 and the mean of both passes is at least {sg / 2:.2f} (half the spread the score has for "
                 "a candidate that changes nothing)." + _revert_sentence(base, head))
    elif base.get("screen_plan"):
        c = base["screen_plan"]["composition"]
        L.append(f"Candidates are screened on {c['SF']} stable-fail, {c['SP']} stable-pass and {c['U']} unstable dev tasks; "
                 "breaking a stable-pass task counts against a candidate as much as fixing a stable-fail task counts for it. "
                 "A round whose best candidate scores 0 or less is not committed; a commit that lowers val by 5 or more "
                 "of 98 is reverted.")
    par = kept.get(head["parent"]) if head["parent"] else None
    if par:
        L.append(_desc(par, "parent"))
    hv, pv = _val_n(head["val"]), _val_n(par["val"]) if par else None
    gap = base.get("regression_gap", REGRESSION_GAP)
    if base.get("v4") and _revert_k(base, head) is not None:
        gap = _revert_k(base, head)                  # v4 (G): one threshold, the val gate's
    if par is not None and hv is not None and pv is not None and hv <= pv - gap:
        L.append(f"BASE: the head {head['id']} is a confirmed regression (val {pv} -> {hv}); "
                 + ("it can only be repaired forward: edits always apply on the head." if base.get("force_head")
                    else f"set base_round to its parent {par['id']}."))
    else:
        others = [(v, x["id"]) for x in base.get("kept", []) if x["id"] != head["id"]
                  for v in [_val_n(x["val"])] if v is not None]
        top = max(others, default=None)
        if hv is None or top is None or top[0] - hv < gap:
            nval = str(head["val"]).split("/")[-1] if "regression_gap" in base else "130"
            L.append(f"BASE: build on the head {head['id']}. No kept harness is measurably better: val "
                     f"differences under {gap} of {nval} between harnesses are within the measured "
                     f"rerun noise.")
        else:
            # conflict case of the spec's default sentence (it would be false): state the numbers
            L.append(f"BASE: build on the head {head['id']}. Highest journaled val among kept harnesses: "
                     f"{top[1]} {top[0]} against the head's {hv}; each is a single val sweep, and the "
                     f"engine's flip reruns cover only flipped items.")
    return L


def _status_lines_fm(base):
    s = base["status_fm"]
    f = s["failing"]
    k = 2 if base.get("v4") else 3                  # v4 (C): counts by failure mode and 2 ids each
    L = [f"### STATUS of the current harness on the evidence set (always-failing items by failure mode, up to {k} ids each)",
         f"- solved {s['solved']}/{s['items']}; failing in every measurement "
         f"{sum(len(v) for v in f.values())}: " + "; ".join(
             f"{m} {len(f.get(m, []))}" + (f" ({', '.join(f[m][:k])})" if f.get(m) else "")
             for m in FM_MODES + (["UNCLASSIFIED"] if f.get("UNCLASSIFIED") else []))
         + f"; unstable {base['stability']['counts_v4']['U'] if (base.get('v4') and base.get('stability')) else s['unstable']}",
         "- by the benchmark's difficulty label: " + " · ".join(
             f"{k} {a}/{n}" for k, (a, n) in sorted(s["difficulty"].items()))]
    if base.get("stability") and base["stability"].get("counts_v4"):
        c4 = base["stability"]["counts_v4"]
        L.append(f"- per-task results over the head and its last two ancestors: unstable (passed and failed) {c4['U']} · "
                 f"always passed {c4['SP']} · always failed {c4['SF']}; pass rate p = (passes + 0.5) / (runs + 1)")
    elif base.get("stability"):
        c = base["stability"]["counts"]
        L.append(f"- stability classes (head and its last two ancestors): stable-fail {c['SF']} · stable-pass {c['SP']} · "
                 f"unstable {c['U']}")
    if base.get("limits"):
        L.append(_limits_line(base))
    return L


def _contrast_lines(base, width=160, n=None):
    C = base.get("contrast") or []
    st = (base.get("stability") or {}).get("counts_v4") or {}
    N = len((base.get("stability") or {}).get("tasks") or {})
    L = ["### CONTRAST (one passing and one failing run of the same task with the same harness; tool calls as recorded)",
         "These tasks pass on some runs and fail on others with the same harness. Making such tasks pass reliably is "
         f"where most of the remaining score is: {st.get('U', 0)} of {N} dev tasks are unstable, {st.get('SF', 0)} always fail."]
    if not C:
        return L + ["- (no task has a passing and a failing run on the current head or its parent yet)"]

    def _c(x):
        return "-" if not x else f"{x[0]}: " + " ".join(str(x[1]).split())[:width]
    for x in C[:n]:
        L.append(f"- {x['tid']}: p {x['p']:.2f} over {x['n']} runs; failing run {x['mode']}; tool calls: passing run "
                 f"{x['n_pass']}, failing run {x['n_fail']}" + (f" ({x['parent_side']})" if x.get("parent_side") else ""))
        if x.get("before"):
            L.append(f"  step {x['step'] - 1}, same in both: {_c(x['before'])}")
        L.append(f"  step {x['step']}, first difference: passing: {_c(x['pass_call'])} | failing: {_c(x['fail_call'])}")
        if x.get("fail_last"):
            L.append(f"  the failing run ended without {'a patch' if base.get('reader') == 'swe' else 'an answer'} after "
                     f"{x['n_fail']} calls; last call: {_c(x['fail_last'])}")
        L.append(f"  transcripts: passing {x['pass_path']} · failing {x['fail_path']}")
    return L


def _contrast_block(base):
    """v4 (C): the block under V4_CONTRAST_CAP chars: shorter call excerpts first, then fewer tasks."""
    for n in range(V4_CONTRAST_N, 0, -1):
        for w in (160, 120, 80):
            L = _contrast_lines(base, w, n)
            if len("\n".join(L)) <= V4_CONTRAST_CAP:
                return L
    return L


def _status_lines(base):
    if base.get("groups") == "failure_mode":
        return _status_lines_fm(base)
    L = ["### STATUS of the current harness on the evidence set (failing items by type, up to 3 ids each)"]
    for ds, s in sorted(base["status"].items()):
        ty = s["types"]
        parts = []
        for k, name in (("no_answer", "no answer or cut"), ("format", "format"), ("partial", "partial"), ("other", "other wrong")):
            ids = ty[k]
            parts.append(f"{name} {len(ids)}" + (f" ({', '.join(ids[:3])})" if ids else ""))
        pairs = [f"{k} (x{n})" for k, n in sorted(s["pairs"].items(), key=lambda x: -x[1]) if n >= 2][:3]
        L.append(f"- {_ABBR.get(ds, ds)}: {s['solved']}/{s['items']} solved; failing in every measurement {s['failing_all']}: "
                 + "; ".join(parts) + f"; unstable {s['unstable']}"
                 + (f"; repeated gold -> predicted: " + "; ".join(pairs) if pairs else ""))
    return L


def _evaluated(rows):
    return [r for r in rows if r.get("measured_on")]


def directions(base, prose_merge=True):
    """Aggregate over all evaluated candidates per direction tag (spec D). Failure-mode groups (tb):
    columns are the failure modes; "tried on a mode" = a confirmed fix of that mode or a label naming it."""
    fm = base.get("groups") == "failure_mode"
    if fm:
        datasets, universe = list(FM_MODES), (_MERGED_TAGS_TB if prose_merge else _V0_TAGS)
    else:
        datasets = sorted(base["status"]) or sorted({_dataset(t) for r in base["rows"] for t in r["items"]})
        universe = _MERGED_TAGS if prose_merge else _V0_TAGS
    agg = {t: {"tried": 0, "committed": 0, "fixed": {}, "broken": {}, "net2": {}, "last": None,
               "on": {}} for t in universe}
    for r in _evaluated(base["rows"]):
        on = set()
        for ds in datasets:
            flips = r["fixed"].get(ds, 0) + (0 if fm else r["broken"].get(ds, 0))
            names = (_MODE_NAMES_SWE if base.get("reader") == "swe" else _MODE_NAMES) if fm else _DS_NAMES
            if flips or re.search(names.get(ds, re.escape(ds)), r["label"] or "", re.I):
                on.add(ds)
        for t in (_dir_tags_tb(r["parts"] or []) if (fm and prose_merge) else _dir_tags(r["parts"] or [], prose_merge)):
            a = agg.setdefault(t, {"tried": 0, "committed": 0, "fixed": {}, "broken": {}, "net2": {},
                                   "last": None, "on": {}})
            a["tried"] += 1
            a["committed"] += r["status"] == "committed"
            a["last"] = max(a["last"] or 0, r["round"])
            for ds in datasets:
                f, b = r["fixed"].get(ds, 0), r["broken"].get(ds, 0)
                a["fixed"][ds] = a["fixed"].get(ds, 0) + f
                a["broken"][ds] = a["broken"].get(ds, 0) + b
                a["net2"][ds] = a["net2"].get(ds, 0) + (f - b >= 2)
                if ds in on:
                    o = a["on"].setdefault(ds, [0, 0, 0]); o[0] += 1; o[1] += f; o[2] += b
    if fm and base.get("gap_v4") is not None:
        gv = base["gap_v4"]
        g = max(FM_MODES, key=lambda m: ((gv.get(m) or {}).get("expected", 0), -FM_MODES.index(m)))
        return {"datasets": datasets, "universe": universe, "agg": agg,
                "gap": (g, gv.get(g) or {"expected": 0, "always": 0, "sometimes": 0}, base["status_fm"]["items"]),
                "gap_v4": True}
    if fm:
        f = base["status_fm"]["failing"]
        g = max(FM_MODES, key=lambda m: (len(f.get(m, [])), -FM_MODES.index(m)))
        gap_t = (g, len(f.get(g, [])), base["status_fm"]["items"]) if base["status_fm"]["items"] else None
        return {"datasets": datasets, "universe": universe, "agg": agg, "gap": gap_t}
    gap = max(base["status"].items(), key=lambda kv: (kv[1]["failing_all"], kv[0]), default=None)
    return {"datasets": datasets, "universe": universe, "agg": agg,
            "gap": (gap[0], gap[1]["failing_all"], gap[1]["items"]) if gap else None}


def _directions_lines(base, prose_merge=True):
    D = directions(base, prose_merge)
    ds = D["datasets"]
    if base.get("groups") == "failure_mode":
        L = ["### DIRECTIONS (all evaluated candidates by part; per failure mode: confirmed +fixed (fixes counted "
             "by the base's mode) / -broken (breaks counted by what the item became), (n) = candidates with "
             "confirmed net >= +2 there)"]
    else:
        L = ["### DIRECTIONS (all evaluated candidates by part; confirmed +fixed/-broken per dataset, "
             "(n) = candidates with confirmed net >= +2 there)"]
    if prose_merge:
        L.append("prose = any markdown component (system_prompt, workflow, skills, memory, tool_notes, "
                 "middleware, subagents): all are sent as the one system message")
    for t in D["universe"] + sorted(set(D["agg"]) - set(D["universe"])):
        a = D["agg"][t]
        if not a["tried"]:
            continue
        per = " ".join(f"{_ABBR.get(d, d)} +{a['fixed'].get(d, 0)}/-{a['broken'].get(d, 0)} ({a['net2'].get(d, 0)})"
                       for d in ds)
        L.append(f"- {t}: tried {a['tried']}, committed {a['committed']} | {per} | last r{a['last']}")
    never = [t for t in D["universe"] if not D["agg"][t]["tried"]]
    L.append("never tried: " + (", ".join(never) if never else "-"))
    if D["gap"]:
        g, nf, n = D["gap"]
        on = sorted(((a["on"][g][0], t, a["on"][g][1], a["on"][g][2]) for t, a in D["agg"].items() if g in a["on"]),
                    key=lambda x: (-x[0], x[1]))
        tried = ", ".join(f"{t} x{k} (confirmed +{f}/-{b})" for k, t, f, b in on) or "nothing"
        counts = {t: (D["agg"][t]["on"].get(g, [0])[0]) for t in D["universe"]}
        least = sorted(D["universe"], key=lambda t: (counts[t], D["universe"].index(t)))[:2]
        if D.get("gap_v4"):
            L.append(f"LARGEST GAP: {g} - about {nf['expected']:.1f} of {n} dev tasks fail this way on an average run "
                     f"({nf['always']} always, {nf['sometimes']} sometimes). Tried on it: {tried}. "
                     f"Least tried: {', '.join(least)}.")
        elif base.get("groups") == "failure_mode":
            L.append(f"LARGEST GAP: {g} — {nf}/{n} evidence items fail this way in every measurement. Tried on it: "
                     f"{tried}. Least tried: {', '.join(least)}.")
        else:
            L.append(f"LARGEST GAP: {_ABBR.get(g, g)} {nf}/{n} failing in every measurement. Tried on it: {tried}. "
                     f"Least tried: {', '.join(least)}.")
    return L


def _row_fm(r):
    lab = (r["label"] or "")[:80]
    ln = _LENS_SHORT.get(r["lens"], r["lens"])
    if r["status"] == "apply_failed":
        return f"- r{r['round']}/{ln} apply_failed ({_short_err(r.get('error'))}) | {lab}"
    if r["status"] == "discarded":
        return f"- r{r['round']}/{ln} discarded ({r.get('cause')}) | {lab}"
    fx = " · ".join(f"{m} +{r['fixed'].get(m, 0)}" for m in FM_MODES)
    br = " · ".join(f"{m} {r['broken'].get(m, 0)}" for m in ["WRONG", "STOPPED", "WALL"])
    extra = "".join(f" · {k} {v}" for k, v in r["fixed"].items() if k not in FM_MODES)
    unc = f"(unconf +{_sum(r.get('ufix'))}/-{_sum(r.get('ubreak'))})"
    if r.get("val"):
        v = r["val"]
        meas = f"val {_val_n(v['parent']) if v['parent'] else '?'}>{_val_n(v['after']) if v['after'] else '?'}"
        if r.get("full_set") == "not re-measured":
            meas += " (evidence not re-measured)"
    elif r.get("screen_score"):
        meas = f"screen {r['screen_score']['candidate']} vs {r['screen_score']['base']}"
    else:
        meas = "not measured"
    d = r["distance"] if r["distance"] is not None else "?"
    v3s = ""
    if r.get("v4s"):
        q = r["v4s"]
        v3s = f" | score {q['v4_score']:+.2f}" + (f", 2nd pass {q['v4_score2']:+.2f}, mean {q['v4_mean']:+.2f} (bar {q['v4_bar']:.2f})"
                                                if q.get("v4_score2") is not None else "")
    elif r.get("v3s"):
        q = r["v3s"]
        v3s = (f" | screen SF +{q['sf_fixed']} · U +{q['u_fixed']} | SP -{q['sp_broken']} · U -{q['u_broken']} | "
               f"score {q['v3_score']:g}")
    return (f"- r{r['round']}/{ln} {r['status']} {_tag(r['parts'] or [])} | fixed {fx}{extra} | broke -> {br} | "
            f"moved {r.get('moved', 0)} {unc} | {meas}{v3s} | d{d} | {lab}")


def _row_v1(r, datasets):
    if r.get("moved") is not None:
        return _row_fm(r)
    lab = (r["label"] or "")[:80]
    if r["status"] == "apply_failed":
        return f"- r{r['round']}/{_LENS_SHORT.get(r['lens'], r['lens'])} apply_failed ({_short_err(r.get('error'))}) | {lab}"
    if r["status"] == "discarded":
        return f"- r{r['round']}/{_LENS_SHORT.get(r['lens'], r['lens'])} discarded ({r.get('cause')}) | {lab}"
    conf = " ".join(f"{_ABBR.get(d, d)} +{r['fixed'].get(d, 0)}/-{r['broken'].get(d, 0)}" for d in datasets)
    unc = f"(unconf +{_sum(r.get('ufix'))}/-{_sum(r.get('ubreak'))})"
    if r.get("val"):
        v = r["val"]
        meas = f"val {_val_n(v['parent']) if v['parent'] else '?'}>{_val_n(v['after']) if v['after'] else '?'}"
        if r.get("full_set") == "not re-measured":
            meas += " (evidence not re-measured)"
    elif r.get("screen_score"):
        meas = f"screen {r['screen_score']['candidate']} vs {r['screen_score']['base']}"
    else:
        meas = "not measured"
    d = r["distance"] if r["distance"] is not None else "?"
    return (f"- r{r['round']}/{_LENS_SHORT.get(r['lens'], r['lens'])} {r['status']} {_tag(r['parts'] or [])} | "
            f"{conf} {unc} | {meas} | d{d} | {lab}")


_V1_HEAD = ["## MEASURED EFFECTS (computed by the runner from re-confirmed measurements; replaces history and notes)",
            "CONFIRMED = a rerun on the same harness agreed with the first result; other flips are unconfirmed. "
            "Counts are +fixed/-broken per dataset. Unstable = items that gave two different results on one harness."]


_V1_SYM = ("CONFIRMED = a rerun on the base harness repeated the base result AND a rerun on the candidate "
           "repeated the candidate result; other flips are unconfirmed. Counts are +fixed/-broken per dataset. "
           "Unstable = items that gave two different results on one harness.")


_FM_LINE_SWE = ("Outcomes per task: OK; WRONG = a patch was submitted and the tests failed; STOPPED = no patch, the "
                "executor stopped; WALL = no patch, the episode wall-clock cap was hit. Fixes are counted by the base's "
                "failure mode, breaks by what the item became; moved = items that changed from one failure mode to another "
                "(not a fix).")
_FM_LINE = ("Outcomes per task: OK; WRONG = an answer was written and graded wrong; STOPPED = no answer file, the "
            "executor stopped calling tools; WALL = no answer file, the episode wall-clock cap was hit. Fixes are counted "
            "by the base's failure mode, breaks by what the item became; moved = items that changed from one failure "
            "mode to another (not a fix).")


def _v1_sections(base, prose_merge):
    head = [_V1_HEAD[0], _V1_SYM] if base.get("symmetric") else _V1_HEAD
    if base.get("groups") == "failure_mode":
        head = [h.replace("Counts are +fixed/-broken per dataset. ", "") for h in head] + [
            _FM_LINE_SWE if base.get("reader") == "swe" else _FM_LINE]
    return (head + [""] + _anchor_lines(base) + [""] + _status_lines(base) + [""]
            + ((_contrast_block(base) + [""]) if (base.get("v4") and not base.get("no_contrast")) else [])
            + _directions_lines(base, prose_merge) + ["",
            "### EFFECTS of past evaluated candidates (nearest to the current harness first)",
            ("round/lens status parts | confirmed fixed by failure mode | broke -> | moved (unconfirmed) | val parent>this or screen cand vs base | distance | label"
             if base.get("groups") == "failure_mode" else
             "round/lens status parts | confirmed per dataset (unconfirmed) | val parent>this or screen cand vs base | distance | label")])


def _sorted_rows(base):
    return sorted(base["rows"], key=lambda r: (r["distance"] if r["distance"] is not None else 10 ** 6, -r["round"], r["lens"]))


def _fit(head, body, tail, cap, more_msg):
    out, n = head, 0
    for line in body:                         # nearest first; overflow drops the farthest rows
        if len(out) + len(line) + 1 + len(tail) + 70 > cap:
            break
        out += "\n" + line
        n += 1
    if n < len(body):
        out += "\n" + more_msg.format(n=len(body) - n)
    out += tail
    if len(out) > cap:
        mark = f"\n... (cut at {cap} chars)"
        out = out[:max(0, cap - len(mark))] + mark
    return out, n


def render_v1(base, max_chars=V1_MAX_CHARS, keep_nearest=V1_KEEP_NEAREST, prose_merge=True, stats=None):
    datasets = sorted(base["status"]) or sorted({_dataset(t) for r in base["rows"] for t in r["items"]})
    rows = _sorted_rows(base)
    keep = rows[:keep_nearest] + [r for r in rows[keep_nearest:] if r["net"] >= 2]
    head = "\n".join(_v1_sections(base, prose_merge))
    body = [_row_v1(r, datasets) for r in keep]
    tail = ("\nAll evaluated candidates in this format: evimap/effects.md. Per-item detail is in traj_train/ "
            "and outcomes.json as before.")
    out, n = _fit(head, body, tail, max_chars,
                  "(+{n} farther rows dropped here; all rows in evimap/effects.md)")
    if stats is not None:
        stats.update({"rows_total": len(rows), "rows_selected": len(keep), "rows_shown": n, "chars": len(out)})
    return out


def write_round_files_v1(base, rdir, out_dir, rnd, prose_merge=True, proposer_files=True):
    """effects.json goes to <out>/evimap/round_NN/ (audit, outside the proposer's run dir); the run
    dir gets only the compact effects.md (all rows, no per-item listing, <= V1_MD_CAP chars)."""
    adir = os.path.join(out_dir, "evimap", f"round_{rnd:02d}")
    os.makedirs(adir, exist_ok=True)
    if base.get("stability"):
        with open(os.path.join(adir, "stability.json"), "w") as f:
            json.dump({"round": rnd, **base["stability"], "screen_plan": base.get("screen_plan"),
                       "calibration_differ": base.get("calibration_differ")}, f, indent=1)
    if base.get("v4"):
        with open(os.path.join(adir, "contrast.json"), "w") as f:
            json.dump({"round": rnd, "tids": [x["tid"] for x in base.get("contrast") or []],
                       "contrast": base.get("contrast")}, f, indent=1)
    with open(os.path.join(adir, "effects.json"), "w") as f:
        json.dump(base, f, indent=1)
    if not proposer_files:
        return                                    # ablation B1 (nomap): nothing in the proposer's run dir
    datasets = sorted(base["status"]) or sorted({_dataset(t) for r in base["rows"] for t in r["items"]})
    head = "\n".join(_v1_sections(base, prose_merge))
    body = [_row_v1(r, datasets) for r in _sorted_rows(base)]
    tail = "\nPer-item detail is in traj_train/ and outcomes.json."
    md, _ = _fit(head, body, tail, V1_MD_CAP, "(+{n} farthest rows dropped to stay under "
                 + str(V1_MD_CAP) + " chars)")
    d = os.path.join(rdir, "evimap")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "effects.md"), "w") as f:
        f.write(md + "\n")
