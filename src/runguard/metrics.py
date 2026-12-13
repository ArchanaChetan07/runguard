"""Operational metrics from an audit log: what each incident cost, and what needed a person.

Built for pilots, where the same numbers must be computed the same way on every run. Every
number comes from the hash-chained log alone, and its definition is in `DEFINITIONS`. Times
are the log's record times (UTC, milliseconds). The log has no per-step timestamps: a step's
time is read from the record that logged it, so step times are accurate to one telemetry
flush (`heartbeat_every` steps, 100 by default) unless another record was written then.

Per incident that required action (rollback, restart or stop):
  decision_latency_s   incident opened -> rollback / restart / stop decided
  steps_discarded      decided step - target checkpoint step: training that had to be redone
  recovery_s           decided -> training resumed from the checkpoint (the `resume` record);
                       includes any process restart in between
  wasted_s             target checkpoint saved -> resumed: the compute spent on steps that were
                       discarded, plus detection and recovery
  est_gpu_hours        ESTIMATED: wasted_s x the GPU count (--gpus, else the world size) / 3600.
                       Not measured utilisation: every GPU counts as busy for the whole time
In shadow mode nothing is restored: the incident lists what the recommendation would have
discarded, and how it ended (`recovered_without_action`: the recommendation was unnecessary).

Interventions are events that need a person or the job scheduler: a `stop` decision, a
recovery plan with no usable checkpoint, a rank stall / failure report, a restore that left a
component unrestored, a rollback check `mismatch`, and every process restart (a new `header`
in the same log).
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from .audit import read

DEFINITIONS = {
    "decision_latency_s": "incident opened -> rollback / restart / stop decided (wall clock)",
    "steps_discarded": "decided step - target checkpoint step (training redone after the restore)",
    "recovery_s": "decided -> training resumed from the checkpoint; includes a process restart if there was one",
    "wasted_s": "target checkpoint saved -> resumed: discarded compute plus detection and recovery",
    "est_gpu_hours": "ESTIMATE, not measured utilisation: wasted_s x GPU count / 3600, where the GPU count is "
                     "--gpus or else the world size, and every GPU counts as busy for the whole time",
    "est_usd": "est_gpu_hours x --usd-per-gpu-hour (an estimate, like est_gpu_hours)",
    "downtime_s": "gap between the last record of a process and the next process's header",
    "steps_redone_after_restarts": "after a crash or manual restart (not an incident's recovery): the last step the "
                                   "old process logged - the checkpoint step the new one resumed from (a lower "
                                   "bound: telemetry not yet flushed when a process dies is lost)",
    "wasted_s_restarts": "for those restarts: checkpoint saved -> resumed in the new process",
    "interventions": "stop decisions, plans with no usable checkpoint, rank stall / failure reports, incomplete "
                     "restores, rollback-check mismatches, process restarts",
}


def _t(rec: dict) -> _dt.datetime:
    return _dt.datetime.fromisoformat(rec["time"])


def _secs(a: dict | None, b: dict | None) -> float | None:
    return None if a is None or b is None else round((_t(b) - _t(a)).total_seconds(), 3)


def _saved_record(records: list[dict], res: dict) -> dict | None:
    """The `checkpoint` record of the checkpoint a `resume` record restored (its latest save before it)."""
    ck = res["data"].get("record") or {}
    return next((r for r in reversed(records[:res["_i"]]) if r["kind"] == "checkpoint"
                 and r["data"]["record"]["step"] == ck.get("step") and r["data"]["record"]["path"] == ck.get("path")),
                None)


def compute(records: list[dict], gpus: int | None = None, usd_per_gpu_hour: float | None = None) -> dict:
    """Metrics of one audit log (records as `audit.read` returns them)."""
    records = [dict(r, _i=i) for i, r in enumerate(records)]
    headers = [r for r in records if r["kind"] == "header"]
    hdr = headers[0]["data"] if headers else {}
    world = int(hdr.get("world_size") or 1)
    n_gpus = int(gpus) if gpus else world

    # process restarts: a new header continues the log; the gap before it is downtime
    restarts = []
    for i, r in enumerate(records):
        if r["kind"] == "header" and i > 0:
            restarts.append({"_i": i, "seq": r["seq"], "downtime_s": _secs(records[i - 1], r),
                             "after_step": next((x["step"] for x in reversed(records[:i])
                                                 if isinstance(x.get("step"), int)), None)})

    # each incident's records, in order
    first_seen: dict[int, dict] = {}       # incident id -> first record about it (its opening)
    hard: dict[int, tuple[dict, dict]] = {}  # incident id -> (decision record, decision data)
    for r in records:
        if r["kind"] == "decision" and r["data"].get("incident") is not None:
            iid = int(r["data"]["incident"])
            first_seen.setdefault(iid, r)
            if r["data"]["action"] in ("rollback", "restart", "stop") and iid not in hard:
                hard[iid] = (r, r["data"])
    final: dict[int, dict] = {}
    for r in records:
        if r["kind"] == "incident":
            final[int(r["data"]["id"])] = r["data"]

    incidents = []
    for iid, inc in sorted(final.items()):
        row = {"id": iid, "opened_step": inc.get("opened_step"), "trigger": inc.get("trigger"),
               "classification": inc.get("classification"), "action": inc.get("action"),
               "outcome": inc.get("outcome")}
        if iid not in hard:
            row["required_action"] = False
            incidents.append(row)
            continue
        drec, d = hard[iid]
        tgt = d.get("rollback_to") or {}
        row.update({"required_action": True, "enforced": bool(d.get("enforced")), "decided_step": drec["step"],
                    "target_step": tgt.get("step"),
                    "decision_latency_s": _secs(first_seen.get(iid), drec),
                    "steps_discarded": (drec["step"] - tgt["step"]) if tgt.get("step") is not None else None})
        after = records[drec["_i"] + 1:]
        res = next((r for r in after if r["kind"] == "resume" and iid in (r["data"].get("resolves") or [])), None)
        plan = next((r for r in after if r["kind"] == "recovery_plan" and r["data"].get("incident") == iid), None)
        row["plan_ok"] = None if plan is None else bool(plan["data"].get("ok"))
        if res is not None:
            ck = res["data"].get("record") or {}
            wasted = _secs(_saved_record(records, res), res)
            row.update({"resumed": True, "resume_seq": res["seq"], "resumed_from_step": ck.get("step"),
                        "recovery_s": _secs(drec, res),
                        "restore_verified": bool(res["data"].get("verified")),
                        "incomplete": res["data"].get("incomplete") or [],
                        "wasted_s": wasted,
                        "est_gpu_hours": None if wasted is None else round(wasted * n_gpus / 3600, 6)})
            if res["data"].get("record") and res["data"]["record"].get("step") is not None:
                row["steps_discarded"] = drec["step"] - res["data"]["record"]["step"]
        else:
            row["resumed"] = False
        incidents.append(row)

    # a crash or a manual restart: the work redone after it, unless it was an incident's recovery
    by_resume = {i["resume_seq"]: i["id"] for i in incidents if i.get("resume_seq") is not None}
    for n, x in enumerate(restarts):
        end = restarts[n + 1]["_i"] if n + 1 < len(restarts) else len(records)
        res = next((r for r in records[x["_i"]:end] if r["kind"] == "resume"), None)
        if res is None:
            x["resumed_from_step"] = None
        elif res["seq"] in by_resume:
            x["recovery_of_incident"] = by_resume[res["seq"]]
        else:
            ck = (res["data"].get("record") or {}).get("step")
            wasted = _secs(_saved_record(records, res), res)
            x.update({"resumed_from_step": ck,
                      "steps_redone": None if ck is None or x["after_step"] is None else max(0, x["after_step"] - ck),
                      "wasted_s": wasted})
    crash_wasted = sum(x.get("wasted_s") or 0 for x in restarts)

    checks = [r["data"] for r in records if r["kind"] == "rollback_check"]
    interventions = []
    for r in records:
        k, d = r["kind"], r["data"]
        item = None
        if k == "decision" and d.get("action") == "stop":
            item = ("stop", d.get("reason", "")[:200])
        elif k == "recovery_plan" and not d.get("ok"):
            item = ("no_usable_checkpoint", d.get("reason", ""))
        elif k == "rank_report":
            item = (f"rank_{d.get('kind', 'report')}", f"suspects {d.get('suspects')}: {str(d.get('diagnosis', ''))[:200]}")
        elif k == "resume" and d.get("incomplete"):
            item = ("incomplete_restore", ", ".join(d["incomplete"]))
        elif k == "rollback_check" and d.get("verdict") == "mismatch":
            item = ("rollback_mismatch", d.get("why", "")[:200])
        elif k == "header" and r["_i"] > 0:
            x = next(x for x in restarts if x["_i"] == r["_i"])
            why = f"new process after {x['downtime_s']} s of downtime"
            if x.get("recovery_of_incident") is not None:
                why += f", to recover incident #{x['recovery_of_incident']}"
            elif x.get("resumed_from_step") is not None:
                why += (f"; resumed from step {x['resumed_from_step']}, at least {x['steps_redone']} steps redone, "
                        f"{x['wasted_s']} s lost since that checkpoint was saved")
            item = ("process_restart", why)
            r = dict(r, step=x["after_step"])
        if item is not None:
            interventions.append({"seq": r["seq"], "step": r["step"], "kind": item[0], "why": item[1]})

    acted = [i for i in incidents if i.get("resumed")]
    incident_wasted = sum(i["wasted_s"] for i in acted if i.get("wasted_s") is not None)
    total_wasted = incident_wasted + crash_wasted
    span = _secs(records[0], records[-1]) if records else None
    close = next((r["data"] for r in reversed(records) if r["kind"] == "close"), None)
    out = {
        "run_name": hdr.get("run_name"), "mode": hdr.get("mode"), "world_size": world, "gpus": n_gpus,
        "gpus_source": "given with --gpus" if gpus else "assumed equal to the world size",
        "wall_s": span, "steps": close.get("steps") if close else None, "closed": close is not None,
        "incidents": incidents,
        "summary": {
            "incidents": len(incidents),
            "required_action": sum(1 for i in incidents if i.get("required_action")),
            "recovered": len(acted),
            "recommended_not_enforced": sum(1 for i in incidents if i.get("required_action") and not i.get("enforced")),
            "unnecessary_in_shadow": sum(1 for i in incidents if i.get("outcome") == "recovered_without_action"),
            "steps_discarded": sum(i.get("steps_discarded") or 0 for i in acted),
            "steps_redone_after_restarts": sum(x.get("steps_redone") or 0 for x in restarts),
            "wasted_s_incidents": round(incident_wasted, 3),
            "wasted_s_restarts": round(crash_wasted, 3),
            "recovery_s_max": max((i["recovery_s"] for i in acted if i.get("recovery_s") is not None), default=None),
            "wasted_s": round(total_wasted, 3),
            "est_gpu_hours": round(total_wasted * n_gpus / 3600, 6),
            "wasted_fraction": round(total_wasted / span, 6) if span else None,
            "rollback_checks": {v: sum(1 for c in checks if c.get("verdict") == v)
                                for v in sorted({c.get("verdict") for c in checks})},
            "process_restarts": len(restarts),
            "restarts": [{k: v for k, v in x.items() if k != "_i"} for x in restarts],
            "downtime_s": round(sum(x["downtime_s"] or 0 for x in restarts), 3),
            "interventions": len(interventions),
        },
        "interventions": interventions,
        "definitions": DEFINITIONS,
    }
    if usd_per_gpu_hour is not None:
        out["summary"]["est_usd"] = round(out["summary"]["est_gpu_hours"] * float(usd_per_gpu_hour), 2)
    return out


def _fmt(x, unit: str = "") -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:,.3f}{unit}" if abs(x) < 1000 else f"{x:,.0f}{unit}"
    return f"{x}{unit}"


def format_text(m: dict) -> str:
    s = m["summary"]
    lines = [f"run {m['run_name'] or '(unnamed)'}: mode {m['mode']}, {m['world_size']} rank(s), "
             f"{m['gpus']} GPU(s) {m['gpus_source']}, {_fmt(m['steps'])} steps, {_fmt(m['wall_s'], ' s')} logged"
             + ("" if m["closed"] else " (log not closed: run live or killed)"),
             f"incidents {s['incidents']}, requiring action {s['required_action']}, recovered {s['recovered']}"
             + (f", recommended but not enforced {s['recommended_not_enforced']} (shadow; "
                f"{s['unnecessary_in_shadow']} turned out unnecessary)" if s["recommended_not_enforced"] else ""),
             f"steps discarded by recoveries {s['steps_discarded']}, redone after restarts "
             f"{s['steps_redone_after_restarts']}; wasted {_fmt(s['wasted_s'], ' s')} (incidents "
             f"{_fmt(s['wasted_s_incidents'], ' s')}, restarts {_fmt(s['wasted_s_restarts'], ' s')}) = "
             f"est. {_fmt(s['est_gpu_hours'])} GPU-hours"
             + (f" = est. ${s['est_usd']:,.2f}" if "est_usd" in s else "")
             + (f" ({s['wasted_fraction']:.2%} of the logged time)" if s["wasted_fraction"] is not None else ""),
             f"slowest recovery (decision -> resumed) {_fmt(s['recovery_s_max'], ' s')}; process restarts "
             f"{s['process_restarts']} (downtime {_fmt(s['downtime_s'], ' s')}); rollback checks "
             f"{s['rollback_checks'] or 'none'}",
             f"interventions needing a person or the scheduler: {s['interventions']}"]
    for i in m["incidents"]:
        if not i.get("required_action"):
            what = f"{i['classification']} -> {i['action']}" if i["classification"] else "still open (watching)"
            lines.append(f"  #{i['id']} step {i['opened_step']} {what}"
                         + (f" ({i['outcome']})" if i.get("outcome") else ""))
            continue
        lines.append(f"  #{i['id']} step {i['opened_step']} {i['classification']} -> {i['action']} at step "
                     f"{i['decided_step']} (after {_fmt(i['decision_latency_s'], ' s')}), target step "
                     f"{i['target_step']}, {i['steps_discarded']} steps discarded"
                     + (f"; resumed after {_fmt(i['recovery_s'], ' s')}, wasted {_fmt(i['wasted_s'], ' s')}"
                        f" = est. {_fmt(i['est_gpu_hours'])} GPU-h, restore "
                        f"{'verified' if i['restore_verified'] else 'NOT verified'}"
                        if i.get("resumed") else
                        f"; not restored ({'shadow: ' + str(i.get('outcome')) if not i.get('enforced') else 'pending'})"))
    for x in m["interventions"]:
        lines.append(f"  ! step {x['step']}: {x['kind']}: {x['why']}")
    lines.append("GPU-hours and costs are estimates (elapsed time x GPU count), not measured utilisation; "
                 "times are accurate to one telemetry flush")
    return "\n".join(lines)


def write_json(m: dict, path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return p


def from_log(path, **kw) -> dict:
    return compute(read(path), **kw)
