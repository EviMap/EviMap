"""Edit ledger (RRSI-style) - comparison arm "ledger".

A program-written record of every evaluated (screened) candidate, added to the proposer briefing of the baseline as one
extra block. Aggregate effects only: no task ids and no per-task lists. Built from the run's own records at briefing time:
  rounds.jsonl                      round records (screen entries: fixed / regressed / n; winner; verdict; val before/after)
  audit/round_NN/candidates/*.json  each candidate's own description (hypothesis) and edits (T2E_AUDIT_LOG=1)
  round_NN/workspace/               the head the round's candidates started from (to name the hook functions changed)
  screen entry "ledger_tok"         mean executor tokens of the candidate's screen episodes (recorded in ledger runs)
  round_MM/traj_train/*.json        the head's tokens on the same tasks (latest train sweep at or before the round)
Older journals have no "ledger_tok"; then audit/traj/r<N>-screen-<lens>/*.json is used if present, else "dC n/a".
Enabled by the config block  ledger: {enabled: true, max_entries: 40}; off by default (nothing here runs then)."""
import ast
import glob
import json
import os
import re

RULE = "A rejected mechanism is negative evidence; do not redraw it unchanged."
HYP_CHARS = 300


def _json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _journal(out_dir):
    recs = []
    try:
        with open(os.path.join(out_dir, "rounds.jsonl")) as f:
            for line in f:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    pass
    except OSError:
        pass
    return recs


def _frac(s):
    m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", str(s or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def _funcs(src):
    """{qualified top-level function / method name: source text} of a Python module (empty if it does not parse)."""
    try:
        tree = ast.parse(src or "")
    except Exception:
        return {}
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = ast.get_source_segment(src, node) or ""
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{node.name}.{sub.name}"] = ast.get_source_segment(src, sub) or ""
    return out


def _components(out_dir, rnd, cand):
    """Files changed; for hooks.py also the functions whose source differs from the round's head."""
    parts = []
    for e in (cand or {}).get("edits") or []:
        path = e.get("path") or "?"
        label = os.path.basename(path) if path.startswith("harness_code/") else path
        if path.endswith("hooks.py") and isinstance(e.get("content"), str):
            old = ""
            for p in (os.path.join(out_dir, f"round_{rnd:02d}", "workspace", path),):
                try:
                    old = open(p, errors="replace").read()
                except OSError:
                    pass
            fo, fn = _funcs(old), _funcs(e["content"])
            ch = sorted(k for k in set(fo) | set(fn) if fo.get(k) != fn.get(k))
            if ch:
                label += ": " + ", ".join(ch[:8]) + (f" (+{len(ch) - 8} more)" if len(ch) > 8 else "")
        if label not in parts:
            parts.append(label)
    return "; ".join(parts) or "(no file list)"


_TRAIN_IDX = {}
DISK_CACHE = True          # offline checks on finished runs set this False (nothing is written there)


def _train_index(out_dir, rnd):
    """(round, {tid: (phi, tokens in+out or None)}) of the latest train sweep at or before round rnd; cached in memory and
    in <out_dir>/ledger_cache/ (outside every round directory), since the trajectory files are large."""
    for r in range(rnd, -1, -1):
        d = os.path.join(out_dir, f"round_{r:02d}", "traj_train")
        if not os.path.isdir(d):
            continue
        key = (out_dir, r)
        if key in _TRAIN_IDX:
            return r, _TRAIN_IDX[key]
        cp = os.path.join(out_dir, "ledger_cache", f"train_r{r:02d}.json")
        idx = _json(cp) if DISK_CACHE else None
        if idx is None:
            idx = {}
            for f in glob.glob(os.path.join(d, "*.json")):
                j = _json(f) or {}
                tk = j.get("tokens") or {}
                idx[os.path.basename(f)[:-5]] = (j.get("phi"), ((tk.get("input") or 0) + (tk.get("output") or 0))
                                                 if tk.get("calls") else None)
            try:
                if not DISK_CACHE:
                    raise OSError
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                with open(cp + ".tmp", "w") as fh:
                    json.dump(idx, fh)
                os.replace(cp + ".tmp", cp)
            except OSError:
                pass
        _TRAIN_IDX[key] = idx
        return r, idx
    return None, {}


def _head_tokens(out_dir, rnd, tids):
    """Mean executor tokens (input + output) per episode of the head on `tids`, from the latest train sweep at or
    before round rnd; None if not recorded."""
    _r, idx = _train_index(out_dir, rnd)
    vals = [idx[t][1] for t in tids if t in idx and idx[t][1] is not None]
    return sum(vals) / len(vals) if vals else None


def _cand_tokens(out_dir, rnd, entry):
    lt = entry.get("ledger_tok")
    if lt and lt.get("episodes") and lt.get("calls"):
        return ((lt.get("input") or 0) + (lt.get("output") or 0)) / lt["episodes"]
    files = glob.glob(os.path.join(out_dir, "audit", "traj", f"r{rnd}-screen-{entry.get('lens')}", "*.json"))
    vals = []
    for p in files:
        tk = (_json(p) or {}).get("tokens") or {}
        if tk.get("calls"):
            vals.append((tk.get("input") or 0) + (tk.get("output") or 0))
    return sum(vals) / len(vals) if vals else None


def _head_solved(out_dir, rnd, tids):
    r, idx = _train_index(out_dir, rnd)
    if r is None:
        return None
    return sum(1 for t in tids if t in idx and isinstance(idx[t][0], (int, float)) and idx[t][0] == idx[t][0]
               and idx[t][0] >= 0.5)


def _redact(text, tids):
    """Replace every task id, and its short form (the part after the last '-' or '_', e.g. q0925 / uid0028), by
    <task>: the ledger carries no task ids."""
    for t in sorted(tids, key=len, reverse=True):
        if t and t in text:
            text = text.replace(t, "<task>")
    shorts = sorted({re.split(r"[-_]", t)[-1] for t in tids if t} - {""}, key=len, reverse=True)
    shorts = [x for x in shorts if re.search(r"\d", x) and len(x) >= 3]
    if shorts:
        text = re.sub(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, shorts)) + r")(?![A-Za-z0-9])", "<task>", text)
    return text


def render(out_dir, rnd, task_ids=(), max_entries=40):
    """Ledger text for the briefing of round rnd (entries from rounds 1 .. rnd-1, the last max_entries, oldest first)."""
    recs = [r for r in _journal(out_dir) if isinstance(r.get("round"), int)]
    tids_all = set(task_ids or ())
    r0 = next((r for r in recs if r["round"] == 0), {})
    vo = r0.get("val_outcomes") or {}
    n_val = len(vo) or None
    head = sum(1 for v in vo.values() if isinstance(v, (int, float)) and v >= 0.5) if vo else None
    best = head
    entries = []
    for rec in sorted((r for r in recs if 0 < r["round"] < rnd), key=lambda r: r["round"]):
        rr = rec["round"]
        srch = rec.get("search") or {}
        win = srch.get("winner_lens")
        verdict = rec.get("verdict") or {}
        vb, va = _frac(rec.get("val_score_before")), _frac(rec.get("val_score_after"))
        for e in srch.get("screen") or []:
            if not isinstance(e, dict) or e.get("score") is None or "lens" not in e:
                continue                                   # never screened: audit failure, duplicate, no edits, ...
            lens = e["lens"]
            cand = _json(os.path.join(out_dir, "audit", f"round_{rr:02d}", "candidates", f"{lens}.json"), {}) or {}
            hyp = (cand.get("description") or (rec.get("description") if lens == win else "") or "").strip()
            hyp = _redact(" ".join(hyp.split()), tids_all)[:HYP_CHARS]
            tids = [t for t in (e.get("screen_tids") or [])]
            n = len(tids)
            fx, rg = int(e.get("fixed") or 0), int(e.get("regressed") or 0)
            hs = _head_solved(out_dir, rr, tids)
            screen = (f"screen head {hs}/{n} -> cand {hs + fx - rg}/{n} (+{fx} -{rg})" if hs is not None
                      else f"screen +{fx} -{rg} of {n}")
            ct, ht = _cand_tokens(out_dir, rr, e), _head_tokens(out_dir, rr, tids)
            dc = (f"dC {100.0 * (ct - ht) / ht:+.0f}% tokens/episode" if (ct is not None and ht) else "dC n/a (not recorded)")
            if lens == win:
                val = f"val {vb[0]} -> {va[0]} of {va[1]}" if (vb and va) else "val not measured"
                lab = verdict.get("label")
                why = verdict.get("reason", "") if lab in ("ACCEPTED", None) else f"{lab}: {verdict.get('reason', '')}"
                status = f"{'ACCEPTED' if rec.get('kept') else 'REJECTED'} ({why})"
            else:
                val = "val not measured (lost screening)"
                ws = next((x for x in srch.get("screen") or [] if isinstance(x, dict) and x.get("lens") == win), {})
                status = (f"NOT SELECTED (lost screening to {win}: net {fx - rg} vs {ws.get('score')})"
                          if win else "NOT SELECTED (lost screening)")
            entries.append(f"- r{rr} {lens} | {_components(out_dir, rr, cand)} | \"{hyp}\" | {screen} | {val} | {dc} | "
                           f"{_redact(status, tids_all)[:220]}")
        if rec.get("kept") and va:
            head = va[0]
            if best is None or va[0] > best:
                best = va[0]
    nv = f" of {n_val}" if n_val else ""
    head_txt = (f"EDIT LEDGER (program-written, one line per evaluated candidate, oldest first, last "
                f"{max_entries}). S* (best accepted val so far): {best}{nv}. Head's val: {head}{nv}.\n{RULE}\n"
                "Columns: round lens | components changed | the candidate's own hypothesis | screen result vs the head on "
                "the same tasks | val (screened winner only) | dC = change in executor tokens per episode vs the head on "
                "the same tasks | ACCEPTED (committed winner) or REJECTED (screened winner that failed the val gate) or NOT "
                "SELECTED (screened, lost the screening to a sibling candidate)")
    if not entries:
        return head_txt + "\n(no evaluated candidates yet)"
    return head_txt + "\n" + "\n".join(entries[-int(max_entries):])
