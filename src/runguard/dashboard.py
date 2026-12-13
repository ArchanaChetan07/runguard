"""One self-contained HTML page from an audit log: `runguard dashboard`.

The page needs nothing but a browser (no server, no network, no libraries) and
is built from the audit log alone, like the Markdown report:

- status tiles: the current recommendation, steps, incidents, integrity
  checks, checkpoints, final loss, and whether the log verifies and replays;
- loss and gradient-norm charts over the step. A rollback re-runs steps, so
  each step can appear more than once in the log: the run that was kept is
  drawn in colour, the steps that a restore threw away in grey. Incidents are
  shaded from the step they opened to the step they were decided, restores
  and checkpoints are marked;
- tables of incidents, decisions, restores (with their rollback checks),
  recovery plans, checkpoints and rank (liveness) reports;
- a table view of every charted step.

`--watch N` rewrites the page every N seconds until the log is closed, and the
page reloads itself on the same interval while the run is live.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
import math
import time
from pathlib import Path

from .audit import latest_step, read, replay, sibling, verify

MAX_POINTS = 100_000   # telemetry rows embedded in the page; more are thinned (min / max per bucket kept)

LEVEL = {"continue": "warning", "watch": "warning", "rollback": "serious", "restart": "critical",
         "stop": "critical"}
LEVEL_TEXT = {"good": "OK", "warning": "Watch", "serious": "Rollback", "critical": "Critical"}


def _num(x):
    """JSON-safe float: NaN / inf become None (the page shows them as non-finite)."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _rows(records) -> list[dict]:
    rows = []
    for r in records:
        if r["kind"] != "telemetry":
            continue
        for s in r["data"]["steps"]:
            st = s.get("stats") or {}
            raw = s.get("loss")
            rows.append({"step": s["step"], "ep": r["_ep"], "loss": _num(raw), "gnorm": _num(st.get("gnorm")),
                         "nonfinite": raw is None or _num(raw) is None or s.get("grad_finite") is False,
                         "violations": len(s.get("violations") or []),
                         "checked": bool(s.get("integrity_checked"))})
    # a row was rolled back when a later row re-ran its step (or an earlier one): the restore threw it away
    low = math.inf
    for row in reversed(rows):
        row["kept"] = row["step"] < low
        low = min(low, row["step"])
    return rows


def _thin(rows: list[dict], limit: int = MAX_POINTS) -> tuple[list[dict], bool]:
    """At most ~`limit` rows, keeping each bucket's first row and its loss minimum and maximum
    (spikes survive), and every row with a non-finite value or a violation."""
    if len(rows) <= limit:
        return rows, False
    per = math.ceil(len(rows) * 3 / limit)
    out = []
    for a in range(0, len(rows), per):
        b = rows[a:a + per]
        keep = {0}
        fin = [i for i, r in enumerate(b) if r["loss"] is not None]
        if fin:
            keep |= {min(fin, key=lambda i: b[i]["loss"]), max(fin, key=lambda i: b[i]["loss"])}
        keep |= {i for i, r in enumerate(b) if r["nonfinite"] or r["violations"]}
        # never merge rows across a rollback boundary
        keep |= {i for i in range(1, len(b)) if b[i]["kept"] != b[i - 1]["kept"] or b[i]["step"] < b[i - 1]["step"]}
        out += [b[i] for i in sorted(keep)]
    return out, True


def _incidents(records) -> dict:
    inc: dict = {}
    for r in records:
        if r["kind"] == "incident":
            old = inc.get(r["data"]["id"], {})
            inc[r["data"]["id"]] = dict(r["data"]) | {
                "_ep_open": old.get("_ep_open", r["_ep"]),
                "_ep_decided": old.get("_ep_decided") if old.get("decided_step") is not None else r["_ep"]}
        elif r["kind"] == "resume":
            for i in r["data"].get("resolves", []):
                if i in inc and inc[i]["status"] == "action_required":
                    inc[i] = inc[i] | {"status": "resolved", "resumed_at": r["step"]}
    return dict(sorted(inc.items()))


def _state(records) -> dict:
    """The current recommendation, as `runguard status` reports it."""
    dec = [r["data"] for r in records if r["kind"] == "decision"]
    resumed = {i for r in records if r["kind"] == "resume" for i in r["data"].get("resolves", [])}
    if not dec:
        return {"action": None, "level": "good", "title": "No decisions yet", "detail": "", "pending": False}
    d = dec[-1]
    hard = d["action"] in ("rollback", "restart", "stop") and d["incident"] not in resumed
    shadow = d.get("enforced") is False
    if hard and not shadow:
        return {"action": d["action"], "level": "critical", "pending": True,
                "title": f"Action required: {d['action']}", "detail": d.get("reason", "")}
    if hard:
        return {"action": d["action"], "level": "serious", "pending": False,
                "title": f"Would {d['action']} (shadow mode)", "detail": d.get("reason", "")}
    if d["action"] == "watch":
        return {"action": "watch", "level": "warning", "pending": False, "title": "Watching an incident",
                "detail": d.get("reason", "")}
    return {"action": d["action"], "level": "good", "pending": False, "title": "Healthy: continue training",
            "detail": "no open incident"}


def collect(audit_path, check_replay: bool = True) -> dict:
    """Everything the page shows, from the audit log alone. `check_replay=False` skips re-deriving
    the decisions (the slow part on a long log; `--watch` replays once, when the log is closed)."""
    audit_path = Path(audit_path)
    v = verify(audit_path)
    records = read(audit_path)
    rp = replay(records) if v.ok and check_replay else None
    # segment of the run: the number of restores logged before the record (telemetry is flushed before each
    # `resume` record, so a step and its segment identify one row even when a rollback re-ran the step)
    ep = 0
    for r in records:
        ep += r["kind"] == "resume"
        r["_ep"] = ep
    hdr = next((r for r in records if r["kind"] == "header"), {"data": {}})["data"]
    close = next((r["data"] for r in reversed(records) if r["kind"] == "close"), None)
    rows = _rows(records)
    incidents = _incidents(records)
    ckpts = [r["data"]["record"] | {"_ep": r["_ep"]} for r in records if r["kind"] == "checkpoint"]
    files = {(r["data"]["checkpoint_step"], r["data"]["path"]): r["data"]["file"]
             for r in records if r["kind"] == "checkpoint_file"}
    rejected = [r["data"] | {"step": r["step"]} for r in records if r["kind"] == "checkpoint_rejected"]
    resumes = [r for r in records if r["kind"] == "resume"]
    checks = [r["data"] for r in records if r["kind"] == "rollback_check"]
    plans = [r for r in records if r["kind"] == "recovery_plan"]
    ranks = [r for r in records if r["kind"] == "rank_report"]
    decisions = [r["data"] | {"_ep": r["_ep"]} for r in records if r["kind"] == "decision"]
    kept = [r for r in rows if r["kept"]]
    final = next((r for r in reversed(kept) if r["loss"] is not None), None)
    return {"path": audit_path, "verify": v, "replay": rp, "header": hdr, "close": close, "rows": rows,
            "kept": kept, "final": final, "incidents": incidents, "checkpoints": ckpts, "files": files,
            "rejected": rejected, "resumes": resumes, "checks": checks, "plans": plans, "ranks": ranks,
            "decisions": decisions, "state": _state(records), "at": latest_step(records),
            "first_time": records[0]["time"] if records else None,
            "last_time": records[-1]["time"] if records else None}


# ---------------------------------------------------------------------------------------------- page

def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _fmt(x, nd=4) -> str:
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        if not math.isfinite(x):
            return "NaN" if math.isnan(x) else ("Inf" if x > 0 else "-Inf")
        return f"{x:.{nd}g}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def _compact(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 10_000:
        return f"{n / 1e3:.1f}K"
    return f"{n:,}"


ICON = {  # status glyphs: the icon and the label carry the state, never the colour alone
    "good": '<path d="M5 8.2l2 2 4-4.4" fill="none" stroke="#fff" stroke-width="1.8" stroke-linecap="round" '
            'stroke-linejoin="round"/>',
    "warning": '<path d="M8 4.5v4.2M8 11.2v.3" stroke="#0b0b0b" stroke-width="1.8" stroke-linecap="round"/>',
    "serious": '<path d="M8 4.5v4.2M8 11.2v.3" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/>',
    "critical": '<path d="M5.5 5.5l5 5M10.5 5.5l-5 5" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/>',
}


def _badge(level: str, label: str) -> str:
    return (f'<span class="badge"><svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">'
            f'<circle cx="8" cy="8" r="7.5" fill="var(--status-{level})"/>{ICON[level]}</svg>'
            f'<span>{_e(label)}</span></span>')


def _tile(label: str, value: str, sub: str = "", level: str | None = None) -> str:
    v = _badge(level, value) if level else _e(value)
    return (f'<div class="tile"><div class="tile-label">{_e(label)}</div><div class="tile-value">{v}</div>'
            f'<div class="tile-sub">{_e(sub)}</div></div>')


def _table(caption: str, head: list[str], body: list[list], empty: str, raw_cols: frozenset = frozenset()) -> str:
    if not body:
        return f'<section class="card"><h2>{_e(caption)}</h2><p class="muted">{_e(empty)}</p></section>'
    th = "".join(f"<th scope=\"col\">{_e(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c if j in raw_cols else _e(c)}</td>" for j, c in enumerate(row)) + "</tr>"
                 for row in body)
    return (f'<section class="card"><h2>{_e(caption)}</h2><div class="scroll"><table><thead><tr>{th}</tr></thead>'
            f'<tbody>{tr}</tbody></table></div></section>')


def _evidence(inc) -> str:
    kinds = []
    for e in inc.get("evidence", []):
        k = e.get("kind", "")
        if k != "resumed" and k not in kinds:
            kinds.append(k)
    return ", ".join(k.replace("_", " ") for k in kinds) or "–"


def _band_end(inc) -> int:
    return max(x for x in (inc.get("opened_step"), inc.get("decided_step"), inc.get("last_bad_step"),
                           inc.get("peak_step"), inc.get("last_alarm_step")) if x is not None)


def _chart_data(c: dict) -> dict:
    rows, thinned = _thin(c["rows"])
    events: list = []
    bands = []
    for inc in c["incidents"].values():
        lvl = LEVEL.get(inc.get("action"), "warning")
        end = _band_end(inc)
        bands.append({"id": inc["id"], "start": inc["opened_step"], "end": end, "level": lvl,
                      "label": f"#{inc['id']} {inc.get('action', '')}"})
        events.append([inc["opened_step"], inc["_ep_open"], f"incident #{inc['id']} opened: {_evidence(inc)}"])
        if inc.get("decided_step") is not None:
            events.append([inc["decided_step"], inc["_ep_decided"],
                           f"incident #{inc['id']} decided: {inc.get('action')} "
                           f"({(inc.get('classification') or 'open').replace('_', ' ')})"])
    for d in c["decisions"]:
        if d["action"] in ("rollback", "restart", "stop"):
            events.append([d["step"], d["_ep"],
                           f"recommendation: {d['action']}" + ("" if d.get("enforced", True) else " (shadow mode)")])
    ck = []
    for rec in c["checkpoints"]:
        ok = bool(rec.get("verified")) and bool(rec.get("complete", True))
        ck.append({"step": rec["step"], "ok": ok})
        events.append([rec["step"], rec["_ep"], "checkpoint saved" + (", verified" if rec.get("verified") else ", NOT verified")
                       + ("" if rec.get("complete", True) else ", incomplete")])
    restores = []
    for r in c["resumes"]:
        d = r["data"]
        restores.append({"step": r["step"]})
        events.append([r["step"], r["_ep"], f"restored from the checkpoint of step {r['step']}"
                       + (" (incomplete: " + ", ".join(d["incomplete"]) + ")" if d.get("incomplete") else "")])
    return {"step": [r["step"] for r in rows], "ep": [r["ep"] for r in rows], "loss": [r["loss"] for r in rows],
            "gnorm": [r["gnorm"] for r in rows], "kept": [1 if r["kept"] else 0 for r in rows],
            "nonfinite": [r["step"] for r in rows if r["nonfinite"]], "thinned": thinned,
            "bands": bands, "checkpoints": ck, "restores": restores, "events": events}


def render(c: dict, refresh: float | None = None, generated: str | None = None) -> str:
    hdr, close, st = c["header"], c["close"], c["state"]
    v, rp = c["verify"], c["replay"]
    rows, kept = c["rows"], c["kept"]
    name = hdr.get("run_name") or c["path"].stem
    generated = generated or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    inc = c["incidents"]
    acted = [i for i in inc.values() if i.get("action") in ("rollback", "restart", "stop")]
    rerun = len(rows) - len(kept)
    checked = sum(r["checked"] for r in rows)
    viol = sum(r["violations"] for r in rows)
    n_ck = len(c["checkpoints"])
    n_ver = sum(1 for k in c["checkpoints"] if k.get("verified"))

    # ---- tiles
    audit_ok = v.ok and (rp is None or rp.ok)
    if not v.ok:
        audit_sub = "hash chain BROKEN: " + v.error
    elif rp is None:
        audit_sub = f"hash chain intact ({v.records:,} records); decisions are replayed when the log closes"
    elif rp.ok:
        audit_sub = f"hash chain intact ({v.records:,} records); replay reproduces all {len(rp.logged)} decisions"
    else:
        audit_sub = "replay MISMATCH" + (": " + rp.error if rp.error else "")
    tiles = [
        _tile("Recommendation", st["title"], st["detail"][:140], level=st["level"]),
        _tile("Audit log", ("Verified" if rp is not None else "Chain intact") if audit_ok else "Failed", audit_sub,
              level="good" if audit_ok else "critical"),
        _tile("Steps run", _compact(len(rows)),
              f"at step {_fmt(c['at'])}" + (f"; {rerun:,} re-run after restores" if rerun else "")),
        _tile("Incidents", str(len(inc)),
              f"{len(acted)} needing rollback, restart or stop" if inc else "none opened"),
        _tile("Integrity violations", str(viol), f"{checked:,} steps checked" + {
            "update_recomputed": "; update recomputed on samples", "moment_sums": "; moment sums, update not recomputed",
            "between_steps": "; between steps only"}.get((hdr.get("integrity") or {}).get("level"), "")),
        _tile("Checkpoints verified", f"{n_ver} of {n_ck}" if n_ck else "–",
              f"{len(c['rejected'])} rejected at restore" if c["rejected"] else
              ("none recorded" if not n_ck else "each matched the integrity-checked state" if n_ver == n_ck
               else f"{n_ck - n_ver} could not be verified")),
        _tile("Final loss", _fmt(c["final"]["loss"]) if c["final"] else "–",
              f"step {c['final']['step']:,} of the kept run" if c["final"] else ""),
    ]

    # ---- tables
    inc_rows = []
    for i in inc.values():
        lvl = "good" if i.get("status") in ("closed", "resolved") else LEVEL.get(i.get("action"), "warning")
        inc_rows.append([f"#{i['id']}", _fmt(i.get("opened_step")), _fmt(i.get("decided_step")), _evidence(i),
                         (i.get("classification") or "open").replace("_", " "), i.get("action"),
                         _badge(lvl, (i.get("status") or "").replace("_", " ")), _fmt(i.get("peak_loss")),
                         _fmt(i.get("alarms"))])
    dec_rows = [[_fmt(d["step"]), d["action"], f"#{d['incident']}" if d.get("incident") else "–",
                 "yes" if d.get("enforced", True) else "no (shadow)", d.get("reason", "")] for d in c["decisions"]]
    res_rows = []
    for r in c["resumes"]:
        d = r["data"]
        comp = "; ".join(f"{k}: {s}" for k, s in (d.get("components") or {}).items())
        k = next((x for x in c["checks"] if x.get("checkpoint_step") == r["step"]), None)
        chk = (f"{k['verdict']} ({k.get('compared', 0)} steps, worst rel. diff {_fmt(k.get('worst_rel_diff'))})"
               if k else "–")
        bad = d.get("incomplete") or []
        res_rows.append([_fmt(r["step"]), d.get("path", ""), ", ".join(f"#{i}" for i in d.get("resolves", [])) or "–",
                         _badge("critical", "incomplete: " + ", ".join(bad)) if bad else _badge("good", "complete"),
                         comp, chk])
    plan_rows = []
    for p in c["plans"]:
        d = p["data"]
        tgt = d.get("target") or {}
        plan_rows.append([_fmt(p["step"]), f"#{d.get('incident')}", d.get("action"), _fmt(tgt.get("step")),
                          _badge("good", "ok") if d.get("ok") else _badge("critical", "no usable checkpoint"),
                          " | ".join("; ".join(x.get("notes", [])) or x.get("why", "") for x in d.get("checks", []))])
    ck_rows = []
    for k in c["checkpoints"]:
        f = c["files"].get((k["step"], k.get("path")))
        ok = bool(k.get("verified")) and bool(k.get("complete", True))
        ck_rows.append([_fmt(k["step"]), k.get("path", ""),
                        _badge("good", "verified") if ok else _badge("critical", "not verified"),
                        ", ".join(sorted((k.get("components") or {}).keys())) or "–",
                        ", ".join(k.get("missing") or []) or "–",
                        _fmt(f.get("bytes")) if f else "–", (f.get("sha256") or "")[:12] if f else "–"])
    for k in c["rejected"]:
        ck_rows.append([_fmt(k.get("checkpoint_step", k["step"])), k.get("path", ""),
                        _badge("critical", "rejected"), "–", "–", "–", k.get("why", "")])
    rank_rows = [[_fmt(r["step"]), _fmt(r["data"].get("rank")), r["data"].get("kind"),
                  r["data"].get("diagnosis", "")] for r in c["ranks"]]
    badge_col = frozenset({6})
    tables = "".join([
        _table("Incidents", ["id", "opened", "decided", "trigger", "classification", "action", "status",
                             "peak loss", "alarms"], inc_rows, "No incident was opened.", badge_col),
        _table("Restores", ["step", "checkpoint", "resolves", "state", "components", "rollback check"],
               res_rows, "No restore was logged.", frozenset({3})),
        _table("Recovery plans", ["step", "incident", "action", "target step", "plan", "checks"], plan_rows,
               "No recovery plan was logged.", frozenset({4})),
        _table("Checkpoints", ["step", "path", "state", "components", "missing", "bytes", "file sha256"], ck_rows,
               "No checkpoint was recorded.", frozenset({2})),
        _table("Rank reports (liveness)", ["step", "rank", "kind", "diagnosis"], rank_rows,
               "No rank stall or failure was reported."),
        _table("Decisions (logged when the recommendation changes)",
               ["step", "action", "incident", "enforced", "reason"], dec_rows, "No decision was logged."),
    ])

    data = json.dumps(_chart_data(c), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    meta = [f"mode {hdr.get('mode', 'enforce')}", hdr.get("optimizer"),
            f"{hdr.get('world_size')} rank(s)" if hdr.get("world_size") else None,
            f"torch {hdr['torch']}" if hdr.get("torch") else None,
            f"RunGuard {hdr['runguard']}" if hdr.get("runguard") else None]
    meta += [f"{k} {val}" for k, val in (hdr.get("meta") or {}).items() if isinstance(val, (str, int, float))]
    sub = " · ".join(_e(m) for m in meta if m)
    live = "" if close else " · live: the log is not closed yet"
    head_hash = v.head[:16] if v.head else "–"
    refresh_tag = f'<meta http-equiv="refresh" content="{refresh:g}">' if refresh and not close else ""
    page = (PAGE.replace("__TITLE__", _e(f"RunGuard · {name}"))
            .replace("__REFRESH__", refresh_tag)
            .replace("__NAME__", _e(name))
            .replace("__SUB__", sub)
            .replace("__LOG__", _e(c["path"].name))
            .replace("__TIMES__", _e(f"{(c['first_time'] or '')[:19].replace('T', ' ')} to "
                                     f"{(c['last_time'] or '')[:19].replace('T', ' ')} UTC{live}"))
            .replace("__GENERATED__", _e(generated))
            .replace("__HEAD__", _e(head_hash))
            .replace("__TILES__", "".join(tiles))
            .replace("__TABLES__", tables)
            .replace("__DATA__", data))
    return page


def write_dashboard(audit_path, out_path=None, refresh: float | None = None, check_replay: bool = True) -> Path:
    audit_path = Path(audit_path)
    out = Path(out_path) if out_path else sibling(audit_path, ".html")
    page = render(collect(audit_path, check_replay=check_replay), refresh=refresh)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(out)   # a reloading browser never sees a half-written page
    return out


def watch(audit_path, out_path=None, every: float = 10.0, max_iter: int | None = None) -> Path:
    """Rewrite the page every `every` seconds until the log has a close record, then once more with
    the decisions replayed."""
    n = 0
    while True:
        closed = any(r["kind"] == "close" for r in read(audit_path)[-3:])
        out = write_dashboard(audit_path, out_path, refresh=every, check_replay=closed)
        n += 1
        if closed or (max_iter and n >= max_iter):
            return out
        time.sleep(every)


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
__REFRESH__
<title>__TITLE__</title>
<style>
.viz-root {
  color-scheme: light;
  --page: #f9f9f9; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --series-1: #257de0; --deemph: #9c9c9c;
  --status-good: #0aac23; --status-warning: #fbb315; --status-serious: #f18a59; --status-critical: #dc3c3d;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --deemph: #6b6b6b;
  }
}
:root[data-theme="dark"] .viz-root {
  color-scheme: dark;
  --page: #0b0b0b; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
  --series-1: #338ced; --deemph: #6b6b6b;
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--page); color: var(--text-primary); min-height: 100vh;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 24px; }
.wrap { max-width: 1240px; margin: 0 auto; }
header { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 16px; }
h1 { font-size: 22px; font-weight: 600; margin: 0 0 4px; }
h2 { font-size: 15px; font-weight: 600; margin: 0 0 2px; }
.muted, .sub { color: var(--text-secondary); }
.sub { font-size: 13px; margin: 0; }
button { font: inherit; color: var(--text-primary); background: var(--surface-1); border: 1px solid var(--border);
  border-radius: 6px; padding: 4px 10px; cursor: pointer; }
button:focus-visible, svg:focus-visible, summary:focus-visible { outline: 2px solid var(--series-1); outline-offset: 2px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin-bottom: 16px; }
.tile { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.tile:first-child { grid-column: span 2; }
.tile-label { color: var(--text-secondary); font-size: 12.5px; }
.tile-value { font-size: 24px; font-weight: 600; margin: 2px 0; line-height: 1.25; }
.tile-value .badge { font-size: 16px; }
.tile-sub { color: var(--text-secondary); font-size: 12px; overflow-wrap: anywhere; }
.badge { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.badge svg { flex: none; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  margin-bottom: 16px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 16px; margin: 8px 0 4px; font-size: 12.5px;
  color: var(--text-secondary); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.chart { position: relative; }
.chart svg { display: block; width: 100%; overflow: visible; }
.chart text { fill: var(--text-secondary); font-size: 11px; font-variant-numeric: tabular-nums; }
.chart .lbl { fill: var(--text-primary); }
.tip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12.5px; min-width: 160px;
  max-width: 340px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); display: none; }
.tip .t-step { color: var(--text-secondary); margin-bottom: 4px; }
.tip .t-row { display: flex; align-items: center; gap: 8px; font-variant-numeric: tabular-nums; }
.tip .t-row b { font-weight: 600; }
.tip .t-row span { color: var(--text-secondary); }
.tip .t-ev { color: var(--text-secondary); margin-top: 4px; border-top: 1px solid var(--grid); padding-top: 4px; }
details { margin-top: 8px; }
summary { cursor: pointer; color: var(--text-secondary); font-size: 12.5px; }
.scroll { overflow: auto; max-height: 420px; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th { text-align: left; font-weight: 600; color: var(--text-secondary); position: sticky; top: 0;
  background: var(--surface-1); }
th, td { padding: 5px 10px 5px 0; border-bottom: 1px solid var(--grid); vertical-align: top; }
td { font-variant-numeric: tabular-nums; overflow-wrap: break-word; }
td:first-child { white-space: nowrap; }
footer { color: var(--text-secondary); font-size: 12px; margin-top: 8px; }
.note { font-size: 12px; color: var(--text-secondary); margin: 4px 0 0; }
@media (max-width: 640px) { .viz-root { padding: 12px; } .tile:first-child { grid-column: auto; } }
</style>
</head>
<body>
<div class="viz-root">
<div class="wrap">
<header>
  <div>
    <h1>__NAME__</h1>
    <p class="sub">__SUB__</p>
    <p class="sub">__LOG__ · __TIMES__</p>
  </div>
  <button id="theme" type="button" aria-label="Colour theme">Theme: auto</button>
</header>
<div class="tiles">__TILES__</div>

<section class="card" aria-labelledby="h-loss">
  <h2 id="h-loss">Loss</h2>
  <p class="sub" id="loss-sub"></p>
  <div class="legend" id="legend-loss"></div>
  <div class="chart" id="chart-loss"></div>
  <details data-table="1"><summary>Table view: every charted step</summary><div class="scroll" id="table-steps"></div></details>
</section>
<section class="card" aria-labelledby="h-gn">
  <h2 id="h-gn">Gradient norm before clipping</h2>
  <p class="sub" id="gn-sub">Log scale. Same steps as the loss chart.</p>
  <div class="legend" id="legend-gn"></div>
  <div class="chart" id="chart-gn"></div>
</section>
__TABLES__
<footer>Generated __GENERATED__ by <code>runguard dashboard</code> from the audit log alone · log head __HEAD__ ·
re-check with <code>runguard verify</code> and <code>runguard replay</code></footer>
</div>
<div class="tip" id="tip" role="status" aria-live="polite"></div>
</div>
<script type="application/json" id="rg-data">__DATA__</script>
<script>
(function () {
"use strict";
const D = JSON.parse(document.getElementById("rg-data").textContent);
const NS = "http://www.w3.org/2000/svg";
const root = document.documentElement;

// ---- theme toggle: auto -> light -> dark
const tbtn = document.getElementById("theme");
const modes = ["auto", "light", "dark"];
let mode = "auto";
try { mode = localStorage.getItem("rg-theme") || "auto"; } catch (e) {}
function applyTheme() {
  if (mode === "auto") delete root.dataset.theme; else root.dataset.theme = mode;
  tbtn.textContent = "Theme: " + mode;
}
tbtn.addEventListener("click", function () {
  mode = modes[(modes.indexOf(mode) + 1) % 3];
  try { localStorage.setItem("rg-theme", mode); } catch (e) {}
  applyTheme();
});
applyTheme();

// ---- data
const N = D.step.length;
const K = [];            // indices of kept rows, in step order
const A = [];            // rolled-back segments: arrays of indices
let seg = null;
for (let i = 0; i < N; i++) {
  if (D.kept[i]) { K.push(i); seg = null; continue; }
  if (!seg || D.step[i] <= D.step[seg[seg.length - 1]]) { seg = []; A.push(seg); }
  seg.push(i);
}
const KS = K.map(i => D.step[i]);
const abandonedAt = new Map();
for (const s of A) for (const i of s) {
  if (!abandonedAt.has(D.step[i])) abandonedAt.set(D.step[i], []);
  abandonedAt.get(D.step[i]).push(i);
}
// events belong to a row: same step and same run segment, else the kept row of that step
const rowOf = new Map();
for (let i = 0; i < N; i++) rowOf.set(D.step[i] + ":" + D.ep[i], i);
const events = new Map();   // row index -> texts
for (const [s, e, t] of D.events) {
  let i = rowOf.get(s + ":" + e);
  if (i === undefined) { const k = nearest(s); i = (k !== null && KS[k] === s) ? K[k] : (abandonedAt.get(s) || [undefined])[0]; }
  if (i === undefined) continue;
  if (!events.has(i)) events.set(i, []);
  events.get(i).push(t);
}
const nonfinite = new Set(D.nonfinite);
const xmin = N ? Math.min.apply(null, D.step) : 0, xmax = N ? Math.max.apply(null, D.step) : 1;

function fmt(v, nd) {
  if (v === null || v === undefined) return "non-finite";
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(2);
  return Number(v.toPrecision(nd || 4)).toString();
}
function fmtStep(s) { return s.toLocaleString("en-US"); }
function tickLabel(v) {
  const a = Math.abs(v);
  if (a >= 1e4) return (v / 1000).toLocaleString("en-US", {maximumFractionDigits: 1}) + "K";
  return Number(v.toPrecision(4)).toLocaleString("en-US", {maximumFractionDigits: 6});
}
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1;
  let step = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = span / n / step;
  if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}
function logTicks(lo, hi) {
  const a = Math.floor(Math.log10(lo)), b = Math.ceil(Math.log10(hi));
  const mult = (b - a) <= 2 ? [1, 2, 5] : [1];
  const out = [];
  for (let k = a; k <= b; k++) for (const m of mult) {
    const v = m * Math.pow(10, k);
    if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v);
  }
  return out;
}
function quantile(arr, q) {
  const s = arr.slice().sort((x, y) => x - y);
  return s.length ? s[Math.min(s.length - 1, Math.floor(q * (s.length - 1)))] : 0;
}
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

// ---- y domains
const lossVals = D.loss.filter(v => v !== null);
let lossLo = lossVals.length ? Math.min.apply(null, lossVals) : 0;
let lossHi = lossVals.length ? Math.max.apply(null, lossVals) : 1;
let lossClip = null;
if (lossVals.length > 20) {
  const q = quantile(lossVals, 0.995);
  if (lossHi > lossLo + 3 * (q - lossLo)) { lossClip = lossLo + 1.6 * (q - lossLo); }
}
const gnVals = D.gnorm.filter(v => v !== null && v > 0);
const gnLo = gnVals.length ? Math.min.apply(null, gnVals) : 1e-3, gnHi = gnVals.length ? Math.max.apply(null, gnVals) : 1;

const lossSub = document.getElementById("loss-sub");
const notes = [];
if (A.length) notes.push("Grey: steps run and then discarded by a restore. Colour: the run that was kept.");
if (lossClip !== null) {
  let pk = 0; for (let i = 1; i < N; i++) if (D.loss[i] !== null && (D.loss[pk] === null || D.loss[i] > D.loss[pk])) pk = i;
  notes.push("Axis cut at " + fmt(lossClip) + "; the peak, " + fmt(D.loss[pk]) + " at step " + fmtStep(D.step[pk]) +
             ", and every other value are in the tooltip and the table view.");
}
if (D.thinned) notes.push("Long log: the page keeps each interval's first, lowest and highest loss.");
if (nonfinite.size) notes.push(nonfinite.size + " step(s) had a non-finite loss or gradient (marked at the top edge).");
lossSub.textContent = notes.join(" ");

// ---- legends (identity is never colour alone: every mark is named here)
function legend(id, items) {
  const box = document.getElementById(id);
  for (const it of items) {
    const s = document.createElement("span");
    const sw = el("svg", {width: 18, height: 12, "aria-hidden": "true"});
    if (it.kind === "line") el("line", {x1: 1, y1: 6, x2: 17, y2: 6, stroke: it.color, "stroke-width": 2, "stroke-linecap": "round"}, sw);
    else if (it.kind === "band") el("rect", {x: 1, y: 1, width: 16, height: 10, rx: 2, fill: it.color, "fill-opacity": 0.22}, sw);
    else if (it.kind === "vline") el("line", {x1: 9, y1: 0, x2: 9, y2: 12, stroke: it.color, "stroke-width": 1}, sw);
    else el("circle", {cx: 9, cy: 6, r: 4, fill: it.color}, sw);
    s.appendChild(sw);
    s.appendChild(document.createTextNode(it.label));
    box.appendChild(s);
  }
}
const levels = new Set(D.bands.map(b => b.level));
const bandItems = [];
if (levels.has("warning")) bandItems.push({kind: "band", color: "var(--status-warning)", label: "Incident: watched, then continued"});
if (levels.has("serious")) bandItems.push({kind: "band", color: "var(--status-serious)", label: "Incident: rollback"});
if (levels.has("critical")) bandItems.push({kind: "band", color: "var(--status-critical)", label: "Incident: restart or stop"});
const common = bandItems.slice();
if (D.restores.length) common.push({kind: "vline", color: "var(--text-secondary)", label: "Restore"});
legend("legend-loss", [{kind: "line", color: "var(--series-1)", label: "Loss, kept run"}]
  .concat(A.length ? [{kind: "line", color: "var(--deemph)", label: "Loss, rolled back"}] : [])
  .concat(common)
  .concat(D.checkpoints.length ? [{kind: "dot", color: "var(--text-secondary)", label: "Checkpoint, verified"}] : [])
  .concat(D.checkpoints.some(c => !c.ok) ? [{kind: "dot", color: "var(--status-critical)", label: "Checkpoint, not verified"}] : []));
legend("legend-gn", [{kind: "line", color: "var(--series-1)", label: "Gradient norm, kept run"}]
  .concat(A.length ? [{kind: "line", color: "var(--deemph)", label: "Gradient norm, rolled back"}] : [])
  .concat(common));

// ---- charts
const charts = [];
let cursor = null;     // index into K
const tip = document.getElementById("tip");

function pathFor(idx, key, x, y, clipHi) {
  // min/max per pixel column: spikes survive at any zoom; null values break the line
  let d = "", col = null, open = false;
  function flush() {
    if (!col) return;
    const pts = [col.first, col.min, col.max, col.last].sort((p, q) => p[2] - q[2]);
    for (const p of pts) { d += (open ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1); open = true; }
    col = null;
  }
  for (let j = 0; j < idx.length; j++) {
    const i = idx[j], v = D[key][i];
    if (v === null || (key === "gnorm" && v <= 0)) { if (key === "loss") { flush(); open = false; } continue; }
    const px = x(D.step[i]), py = y(clipHi !== null && v > clipHi ? clipHi : v);
    const c = Math.round(px);
    if (col && col.c !== c) flush();
    const p = [px, py, j];
    if (!col) col = {c: c, first: p, min: p, max: p, last: p};
    else { if (py < col.min[1]) col.min = p; if (py > col.max[1]) col.max = p; col.last = p; }
  }
  flush();
  return d;
}

function makeChart(id, key, opts) {
  const host = document.getElementById(id);
  const c = {host: host, key: key, opts: opts};
  charts.push(c);
  c.draw = function () {
    host.textContent = "";
    const W = Math.max(320, host.clientWidth), H = opts.height;
    const m = {l: 56, r: 48, t: opts.labels && D.bands.length ? 36 : 10, b: 26};
    const pw = W - m.l - m.r, ph = H - m.t - m.b;
    const svg = el("svg", {viewBox: "0 0 " + W + " " + H, height: H, tabindex: 0, role: "img",
                           "aria-label": opts.aria}, host);
    const x = s => m.l + (xmax === xmin ? pw / 2 : (s - xmin) / (xmax - xmin) * pw);
    let y, yt;
    if (opts.log) {
      const a = Math.log10(gnLo / 1.15), b = Math.log10(gnHi * 1.15);
      y = v => m.t + ph - (Math.log10(v) - a) / (b - a) * ph;
      yt = logTicks(gnLo / 1.15, gnHi * 1.15);
    } else {
      const hi = lossClip !== null ? lossClip : lossHi;
      const pad = (hi - lossLo) * 0.06 || 0.5;
      const lo = lossLo >= 0 ? Math.max(0, lossLo - pad) : lossLo - pad;
      yt = niceTicks(lo, hi + pad, 5);
      const y0 = Math.min(lo, yt[0]), y1 = Math.max(hi + pad, yt[yt.length - 1]);
      y = v => m.t + ph - (v - y0) / (y1 - y0) * ph;
    }
    c.x = x; c.y = y; c.m = m; c.pw = pw; c.ph = ph; c.svg = svg;
    // grid + y ticks (hairline, solid, recessive)
    const g = el("g", {}, svg);
    for (const t of yt) {
      const py = y(t);
      if (py < m.t - 0.5 || py > m.t + ph + 0.5) continue;
      el("line", {x1: m.l, x2: m.l + pw, y1: py, y2: py, stroke: "var(--grid)", "stroke-width": 1}, g);
      const tx = el("text", {x: m.l - 8, y: py + 3.5, "text-anchor": "end"}, g);
      tx.textContent = opts.log ? fmt(t, 2) : tickLabel(t);
    }
    // incident bands; labels on two rows above the plot, dropped (tooltip and table keep them) when both rows are full
    const rowEnd = [-Infinity, -Infinity];
    for (const b of D.bands.slice().sort((p, q) => p.start - q.start)) {
      const x0 = x(b.start), x1 = Math.max(x(b.end), x0 + 2);
      el("rect", {x: x0, y: m.t, width: x1 - x0, height: ph, fill: "var(--status-" + b.level + ")", "fill-opacity": 0.16}, svg);
      if (!opts.labels) continue;
      const row = x0 - 4 >= rowEnd[0] + 8 ? 0 : (x0 - 4 >= rowEnd[1] + 8 ? 1 : -1);
      const cy = row === 1 ? m.t - 23 : m.t - 9;
      el("circle", {cx: x0 + 4, cy: cy, r: 3.5, fill: "var(--status-" + b.level + ")"}, svg);
      if (row < 0) continue;
      const t = el("text", {x: x0 + 11, y: cy + 4, class: "lbl"}, svg);
      t.textContent = b.label;
      rowEnd[row] = x0 + 11 + t.getComputedTextLength();
    }
    // restores
    for (const r of D.restores) el("line", {x1: x(r.step), x2: x(r.step), y1: m.t, y2: m.t + ph, stroke: "var(--text-secondary)", "stroke-width": 1}, svg);
    // baseline + x ticks
    el("line", {x1: m.l, x2: m.l + pw, y1: m.t + ph + 0.5, y2: m.t + ph + 0.5, stroke: "var(--axis)", "stroke-width": 1}, svg);
    for (const t of niceTicks(xmin, xmax, Math.max(2, Math.floor(pw / 110)))) {
      const tx = el("text", {x: x(t), y: m.t + ph + 17, "text-anchor": "middle"}, svg);
      tx.textContent = tickLabel(t);
    }
    // series: rolled back first (underneath), then the kept run
    const clipHi = opts.log ? null : lossClip;
    for (const s of A) el("path", {d: pathFor(s, key, x, y, clipHi), fill: "none", stroke: "var(--deemph)", "stroke-width": 2,
                                   "stroke-linejoin": "round", "stroke-linecap": "round"}, svg);
    el("path", {d: pathFor(K, key, x, y, clipHi), fill: "none", stroke: "var(--series-1)", "stroke-width": 2,
                "stroke-linejoin": "round", "stroke-linecap": "round"}, svg);
    // non-finite steps at the top edge, checkpoints on the baseline (2px surface ring)
    if (opts.labels) {
      for (const s of nonfinite) el("path", {d: "M" + (x(s) - 4) + "," + (m.t + 1) + "l4,7l4,-7z", fill: "var(--status-critical)"}, svg);
      for (const ck of D.checkpoints) el("circle", {cx: x(ck.step), cy: m.t + ph, r: 4, fill: ck.ok ? "var(--text-secondary)" : "var(--status-critical)",
                                                    stroke: "var(--surface-1)", "stroke-width": 2}, svg);
      // direct label: the kept run's last value
      const last = K.length ? K[K.length - 1] : null;
      if (last !== null && D.loss[last] !== null) {
        const t = el("text", {x: x(D.step[last]) + 8, y: y(Math.min(D.loss[last], clipHi !== null ? clipHi : Infinity)) + 4, class: "lbl"}, svg);
        t.textContent = fmt(D.loss[last], 3);
      }
    }
    // crosshair layer
    c.cross = el("line", {y1: m.t, y2: m.t + ph, stroke: "var(--text-secondary)", "stroke-width": 1, visibility: "hidden"}, svg);
    c.dots = el("g", {}, svg);
    const hit = el("rect", {x: m.l, y: 0, width: pw, height: H, fill: "transparent"}, svg);
    hit.addEventListener("pointermove", ev => {
      const r = svg.getBoundingClientRect();
      const px = (ev.clientX - r.left) * W / r.width;
      setCursor(nearest(xmin + (px - m.l) / pw * (xmax - xmin)), ev.clientX, ev.clientY);
    });
    hit.addEventListener("pointerleave", () => setCursor(null));
    svg.addEventListener("focus", () => { if (cursor === null && K.length) setCursor(K.length - 1); else setCursor(cursor); });
    svg.addEventListener("blur", () => setCursor(null));
    svg.addEventListener("keydown", ev => {
      if (!K.length) return;
      const big = Math.max(1, Math.round(K.length / 100));
      let k = cursor === null ? K.length - 1 : cursor;
      if (ev.key === "ArrowLeft") k -= ev.shiftKey ? big : 1;
      else if (ev.key === "ArrowRight") k += ev.shiftKey ? big : 1;
      else if (ev.key === "Home") k = 0;
      else if (ev.key === "End") k = K.length - 1;
      else return;
      ev.preventDefault();
      setCursor(Math.max(0, Math.min(K.length - 1, k)));
    });
    if (cursor !== null) place(c, cursor);
  };
  return c;
}

function nearest(s) {
  if (!K.length) return null;
  let lo = 0, hi = KS.length - 1;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (KS[mid] < s) lo = mid + 1; else hi = mid; }
  if (lo > 0 && Math.abs(KS[lo - 1] - s) <= Math.abs(KS[lo] - s)) lo--;
  return lo;
}

function place(c, k) {
  const i = K[k], s = D.step[i], px = c.x(s);
  c.cross.setAttribute("x1", px); c.cross.setAttribute("x2", px); c.cross.setAttribute("visibility", "visible");
  c.dots.textContent = "";
  const v = D[c.key][i];
  if (v !== null && !(c.opts.log && v <= 0)) {
    const hi = c.opts.log ? v : Math.min(v, lossClip !== null ? lossClip : Infinity);
    el("circle", {cx: px, cy: c.y(hi), r: 4, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2}, c.dots);
  }
  for (const j of abandonedAt.get(s) || []) {
    const w = D[c.key][j];
    if (w === null || (c.opts.log && w <= 0)) continue;
    const hi = c.opts.log ? w : Math.min(w, lossClip !== null ? lossClip : Infinity);
    el("circle", {cx: px, cy: c.y(hi), r: 4, fill: "var(--deemph)", stroke: "var(--surface-1)", "stroke-width": 2}, c.dots);
  }
}

function row(parent, value, label, color) {
  const r = document.createElement("div"); r.className = "t-row";
  const sw = el("svg", {width: 14, height: 8, "aria-hidden": "true"});
  el("line", {x1: 1, y1: 4, x2: 13, y2: 4, stroke: color, "stroke-width": 2, "stroke-linecap": "round"}, sw);
  r.appendChild(sw);
  const b = document.createElement("b"); b.textContent = value; r.appendChild(b);
  const l = document.createElement("span"); l.textContent = label; r.appendChild(l);
  parent.appendChild(r);
}

function setCursor(k, cx, cy) {
  cursor = k;
  if (k === null) {
    for (const c of charts) { c.cross.setAttribute("visibility", "hidden"); c.dots.textContent = ""; }
    tip.style.display = "none";
    return;
  }
  for (const c of charts) place(c, k);
  const i = K[k], s = D.step[i];
  tip.textContent = "";
  const h = document.createElement("div"); h.className = "t-step"; h.textContent = "Step " + fmtStep(s); tip.appendChild(h);
  row(tip, fmt(D.loss[i]), "loss", "var(--series-1)");
  if (D.gnorm[i] !== null) row(tip, fmt(D.gnorm[i]), "gradient norm", "var(--series-1)");
  for (const j of abandonedAt.get(s) || []) {
    row(tip, fmt(D.loss[j]), "loss, rolled back", "var(--deemph)");
    if (D.gnorm[j] !== null) row(tip, fmt(D.gnorm[j]), "gradient norm, rolled back", "var(--deemph)");
  }
  const evs = (events.get(i) || []).slice();
  for (const j of abandonedAt.get(s) || []) for (const t of events.get(j) || []) evs.push("rolled-back run: " + t);
  for (const t of evs) {
    const e = document.createElement("div"); e.className = "t-ev"; e.textContent = t; tip.appendChild(e);
  }
  tip.style.display = "block";
  if (cx === undefined) {   // keyboard: anchor to the crosshair of the focused chart
    const c = charts.find(c => c.svg === document.activeElement) || charts[0];
    const r = c.svg.getBoundingClientRect();
    cx = r.left + c.x(s) * r.width / c.svg.viewBox.baseVal.width; cy = r.top + 30;
  }
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  let left = cx + 14, top = cy + 14;
  if (left + tw > window.innerWidth - 8) left = cx - tw - 14;
  if (top + th > window.innerHeight - 8) top = cy - th - 14;
  tip.style.left = Math.max(8, left) + "px"; tip.style.top = Math.max(8, top) + "px";
}

makeChart("chart-loss", "loss", {height: 300, labels: true, log: false,
  aria: "Loss by step. " + K.length + " kept steps" + (A.length ? ", " + (N - K.length) + " rolled-back steps" : "") +
        ", " + D.bands.length + " incidents. The table view lists every value."});
if (D.gnorm.some(v => v !== null)) makeChart("chart-gn", "gnorm", {height: 190, labels: false, log: true,
  aria: "Gradient norm before clipping by step, log scale. The table view lists every value."});
else { document.getElementById("gn-sub").textContent = "No gradient norm was logged (stats_every or grad_norm not set)."; }
function drawAll() { for (const c of charts) c.draw(); }
drawAll();
let rt = null;
window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(drawAll, 80); });

// ---- table view, built when opened
const det = document.querySelector("details[data-table]");
det.addEventListener("toggle", function () {
  if (!det.open || det.dataset.built) return;
  det.dataset.built = "1";
  const t = document.createElement("table");
  const hr = t.createTHead().insertRow();
  for (const h of ["step", "loss", "gradient norm", "run", "events"]) {
    const th = document.createElement("th"); th.scope = "col"; th.textContent = h; hr.appendChild(th);
  }
  const tb = t.createTBody();
  const frag = document.createDocumentFragment();
  for (let i = 0; i < N; i++) {
    const r = document.createElement("tr");
    const ev = (events.get(i) || []).join("; ");
    for (const v of [fmtStep(D.step[i]), fmt(D.loss[i], 6), D.gnorm[i] === null ? "–" : fmt(D.gnorm[i], 6),
                     D.kept[i] ? "kept" : "rolled back", ev]) {
      const td = document.createElement("td"); td.textContent = v; r.appendChild(td);
    }
    frag.appendChild(r);
  }
  tb.appendChild(frag);
  document.getElementById("table-steps").appendChild(t);
});
})();
</script>
</body>
</html>
"""
