"""Recovery report, built from the audit log alone.

Anyone holding the log can regenerate the report, check the log's hash chain
(`verify`) and re-derive every decision from the logged inputs (`replay`):
the report states the result of both.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from .audit import latest_step, read, replay, sibling, verify

ACTION_TEXT = {"continue": "continue training", "watch": "keep training, have the last good checkpoint ready",
               "rollback": "stop and roll back", "restart": "stop, replace the suspect node, restart from a checkpoint",
               "stop": "stop and wait for an operator"}
OUTCOME_TEXT = {"not_acted_on": "shadow mode: not carried out, the run continued on its state",
                "recovered_without_action": "shadow mode: the loss recovered without it (the recommendation was "
                                            "unnecessary)"}
CLASS_TEXT = {
    "recoverable_spike": "loss spike that recovered on its own",
    "benign_fluctuation": "detector alarm with no loss excursion",
    "transient_nonfinite": "isolated non-finite loss/gradients, state stayed finite",
    "divergence": "training diverged",
    "optimizer_state_corruption": "optimizer state corrupted (invariant violated)",
    "replica_inconsistency": "data-parallel replicas disagree",
    "interrupted": "incident still open when the run was restored",
}


def _f(x, nd=4) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        if math.isnan(x):
            return "NaN"
        return f"{x:.{nd}g}"
    return str(x)


def _series(records):
    steps, loss = [], []
    for r in records:
        if r["kind"] == "telemetry":
            for s in r["data"]["steps"]:
                steps.append(s["step"])
                x = s["loss"]
                loss.append(float("nan") if x is None else x)
    return steps, loss


def _incidents(records) -> dict:
    inc: dict = {}
    for r in records:
        if r["kind"] == "incident":
            inc[r["data"]["id"]] = r["data"]
        elif r["kind"] == "resume":
            for i in r["data"].get("resolves", []):
                if i in inc and inc[i]["status"] == "action_required":
                    inc[i] = inc[i] | {"status": "resolved", "closed_step": r["step"]}
    return dict(sorted(inc.items()))


def _plot(records, incidents: dict, out: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    steps, loss = _series(records)
    if not steps:
        return None
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=130)
    ax.plot(range(len(steps)), loss, lw=0.6, color="#2a78d6")
    pos = {}
    for i, s in enumerate(steps):
        pos.setdefault(s, i)
    color = {"continue": "#9aa5b1", "rollback": "#d64545", "restart": "#8a3ffc"}
    for inc in incidents.values():
        a = pos.get(inc["opened_step"])
        b = pos.get(inc.get("closed_step") or inc.get("decided_step") or inc["opened_step"], a)
        if a is None:
            continue
        ax.axvspan(a, max(b or a, a + 1), color=color.get(inc["action"], "#f0b429"), alpha=0.25, lw=0)
        ax.text(a, ax.get_ylim()[1], f"#{inc['id']}", fontsize=7, va="top")
    ax.set_xlabel("logged step (in order; restarts continue to the right)")
    ax.set_ylabel("loss")
    ax.set_title("Loss with incidents (grey: continue, red: rollback, purple: restart)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def build_report(audit_path, figure: Path | None = None) -> str:
    audit_path = Path(audit_path)
    v = verify(audit_path)
    records = read(audit_path)
    rp = replay(records) if v.ok else None
    hdr = next((r for r in records if r["kind"] == "header"), {"data": {}})["data"]
    cfg = hdr.get("config", {})
    pol = cfg.get("policy", {})
    incidents = _incidents(records)
    ckpts = [r["data"]["record"] for r in records if r["kind"] == "checkpoint"]
    resumes = [r for r in records if r["kind"] == "resume"]
    decisions = [r for r in records if r["kind"] == "decision"]
    close = next((r for r in reversed(records) if r["kind"] == "close"), None)
    # the integrity level the run actually reached (close), else the one it started with (header)
    integ = (close["data"].get("integrity") if close else None) or hdr.get("integrity")
    steps, loss = _series(records)
    alarms = close["data"]["alarms"] if close else sum(
        1 for i in incidents.values() for e in i.get("evidence", []) if e.get("kind") == "detector_alarm")
    pending = [i for i in incidents.values() if i["status"] == "action_required"]
    last = decisions[-1]["data"] if decisions else None
    mode = hdr.get("mode", "enforce")
    files = {(r["data"]["checkpoint_step"], r["data"]["path"]): r["data"]["file"] for r in records
             if r["kind"] == "checkpoint_file"}
    rejected = {(r["data"]["checkpoint_step"], r["data"]["path"]): r["data"]["why"] for r in records
                if r["kind"] == "checkpoint_rejected"}
    plans = [r for r in records if r["kind"] == "recovery_plan"]
    checks = [r["data"] for r in records if r["kind"] == "rollback_check"]
    rank_reports = [r for r in records if r["kind"] == "rank_report"]

    L = [f"# RunGuard recovery report{': ' + hdr['run_name'] if hdr.get('run_name') else ''}", ""]
    if mode == "shadow":
        L += ["> **Shadow mode.** RunGuard recorded what it would recommend; the training loop was not asked to "
              "act on it. Hard recommendations below are what enforce mode would have done.", ""]
    if pending:
        p = pending[-1]
        L += [f"> **Action required: {p['action'].upper()}** (incident #{p['id']}, {p['classification']}, decided at "
              f"step {p['decided_step']}). {p['reason']}", ""]
    elif last is not None:
        L += [f"> **Current recommendation: {last['action'].upper()}** ({ACTION_TEXT.get(last['action'], '')}) as of "
              f"step {latest_step(records)}.", ""]
    L += ["## Audit trail", "",
          f"- Log: `{audit_path.name}`, {v.records} records, hash chain **{'intact' if v.ok else 'BROKEN'}**"
          + ("" if v.ok else f": {v.error}"),
          f"- Head hash: `{v.head}`"]
    if rp is not None:
        L.append(f"- Replay: the policy re-run on the {rp.steps} logged steps "
                 + (f"**reproduces all {len(rp.logged)} logged decisions**." if rp.ok else
                    f"**does NOT reproduce the logged decisions** (first difference at decision #{rp.first_mismatch}"
                    f"{': ' + rp.error if rp.error else ''})."))
    L += ["- Check it yourself: `runguard verify <log>` and `runguard replay <log>`.", ""]

    L += ["## Run", "", "| | |", "|---|---|",
          f"| RunGuard / torch | {hdr.get('runguard')} / {hdr.get('torch')} |",
          f"| Mode | {mode} ({'recommends only' if mode == 'shadow' else 'the loop acts on rollback / restart / stop'}) |",
          f"| Optimizer | {hdr.get('optimizer')} " + (f"(integrity level `{integ['level']}`: "
                                                       f"{integ['what']}) |" if integ else
              f"(in-step invariants: {'yes' if hdr.get('in_step_invariants') else 'no, between-step only'}) |"),
          f"| World size | {hdr.get('world_size')} ({'sharded optimizer' if hdr.get('sharded') else 'replicated'}; replica checks: "
          f"{(hdr.get('replica_check_method') or 'on') if hdr.get('replica_check') else 'off'}) |",
          f"| Steps monitored | {len(steps)} (steps {min(steps) if steps else '-'} to {max(steps) if steps else '-'}) |",
          f"| Detector alarms | {alarms} |",
          f"| Incidents | {len(incidents)}: " + (", ".join(f"{n} {c}" for c, n in Counter(
              i['classification'] or 'open' for i in incidents.values()).items()) or "none") + " |",
          f"| Checkpoints registered | {len(ckpts)} ({sum(c.get('verified', False) for c in ckpts)} verified, "
          f"{sum(c.get('complete') is True for c in ckpts)} complete, "
          f"{sum(r['kind'] == 'checkpoint_file' for r in records)} hashed on disk, "
          f"{len(rejected)} rejected) |",
          f"| Restores | {len(resumes)}; rollback checks: " + (", ".join(f"{n} {v}" for v, n in Counter(
              c['verdict'] for c in checks).items()) or "none") + " |",
          f"| Rank reports | {len(rank_reports)} |",
          f"| Integrity | {close['data'].get('integrity_checked_steps') if close else '-'} steps checked, "
          f"{close['data'].get('integrity_violations') if close else '-'} violations"
          + _coverage(close["data"].get("integrity") if close else None) + " |", ""]
    mism = [r for r in records if r["kind"] == "replica_mismatch"]
    if mism:
        L += ["Replica mismatches (parameters that differ from rank 0's):", ""]
        L += [f"- step {r['step']}: rank {rk}: {d['n_tensors']} tensor(s) "
              f"({', '.join(f'`{n}`' for n in d['tensors'][:5])}{', ...' if d['n_tensors'] > 5 else ''}); "
              f"{'sum and checksums' if d['sum_differs'] and d.get('checksum_differs') else 'checksums only' if d.get('checksum_differs') else 'sum'} differ"
              for r in mism for rk, d in r["data"]["ranks"].items()]
        L.append("")
    if hdr.get("meta"):
        L += ["Run metadata: " + ", ".join(f"{k}={v}" for k, v in hdr["meta"].items()), ""]
    if figure is not None:
        L += [f"![loss and incidents]({figure.name})", ""]

    L += ["## Incidents", ""]
    if not incidents:
        L += ["None. No detector alarm, loss excursion, non-finite value or integrity violation.", ""]
    for i in incidents.values():
        L += [f"### #{i['id']} {i['classification'] or 'open'}: {CLASS_TEXT.get(i['classification'], 'in progress')}", "",
              "| | |", "|---|---|",
              f"| Trigger | {i['trigger']} at step {i['opened_step']} |",
              f"| Recommendation | **{i['action']}** ({ACTION_TEXT.get(i['action'], '')}) |",
              "| Status | " + ({"resolved": f"resolved: run restored to step {i.get('closed_step')}",
                                  "closed": f"closed at step {i.get('closed_step')}",
                                  "action_required": "**action required**"}.get(i['status'], i['status'])) + " |"]
        if i.get("outcome"):
            L.append(f"| Outcome | {OUTCOME_TEXT.get(i['outcome'], i['outcome'])} |")
        if i.get("excursion_step") is not None:
            L.append(f"| Loss | baseline {_f(i['baseline'])} (sigma {_f(i['sigma'])}); excursion at step "
                     f"{i['excursion_step']}; peak {_f(i['peak_loss'])} at step {_f(i['peak_step'])} "
                     f"(severity {_f(i['severity'], 3)} x baseline) |")
        if i.get("rollback_to"):
            c = i["rollback_to"]
            L.append(f"| Rollback target | step {c['step']}, `{c['path']}` ({'verified' if c.get('verified') else 'not verified'}) |")
        if i.get("suspect_ranks"):
            L.append(f"| Suspect ranks | {i['suspect_ranks']} |")
        L += ["", f"**Why.** {i['reason']}", ""]
        ev = i.get("evidence", [])
        al = [e for e in ev if e["kind"] == "detector_alarm"]
        if al:
            L += ["Detector alarms (signals with tail events in the 200 steps before):", ""]
            for e in al[:5]:
                sig = ", ".join(f"{k} ({s['tail_events']} tail, min p {s['min_p']:.2g})" for k, s in e["signals"].items()
                                if s["tail_events"]) or "no single signal stood out"
                L.append(f"- step {e['step']}: log R = {e['log_stat']:.1f}; {sig}")
            L.append("")
        vi = [e for e in ev if e["kind"] == "integrity_violation"]
        if vi:
            L += ["| step | rank | check | tensor | expected | observed | x tolerance |", "|---|---|---|---|---|---|---|"]
            L += [f"| {e['step']} | {e.get('rank', 0)} | {e['check']} | {e['param']} | {_f(e['expected'], 8)} | "
                  f"{_f(e['observed'], 8)} | {_f(e.get('error_over_tolerance'), 3)} |" for e in vi[:10]]
            L.append("")
        nf = i.get("nonfinite_steps") or []
        if nf:
            L += [f"Non-finite values at steps {nf[:10]}{' ...' if len(nf) > 10 else ''}.", ""]
        for e in ev:
            if e["kind"] == "rollback_check":
                L += [f"Rollback check after restoring step {e.get('checkpoint_step')}: **{e['verdict']}**. "
                      f"{e.get('why', '')}", ""]

    L += ["## Checkpoints", ""]
    if ckpts:
        L += ["| step | path | optimizer state verified | complete | file sha256 | pre-flight |", "|---|---|---|---|---|---|"]
        for c in ckpts:
            f = files.get((c["step"], c["path"]))
            comp = {True: "yes", False: f"no: {', '.join(c.get('missing', []))} missing", None: "unknown"}[c.get("complete")]
            rej = rejected.get((c["step"], c["path"]))
            L.append(f"| {c['step']} | `{c['path']}` | {'yes' if c.get('verified') else 'no'} | {comp} | "
                     f"{'`' + f['sha256'][:16] + '`' if f and f.get('sha256') else '-'} | "
                     f"{'**rejected**: ' + rej if rej else '-'} |")
        L.append("")
        L.append("Verified: the state saved equals the optimizer state the integrity checks last confirmed, on every "
                 "rank. Complete: model, optimizer, every rank's RNG and data position were saved (`capture`). The "
                 "file hash is taken after saving (`checkpoint_saved`) and checked again before a recovery loads it. "
                 "Rollback and restart targets prefer verified, complete checkpoints; in enforce mode only complete, "
                 "hashed ones are used. What verified covers depends on the optimizer's integrity level (above).")
    else:
        L.append("None registered (`RunGuard.on_checkpoint`). Rollback decisions cannot name a target.")
    L.append("")
    if plans:
        L += ["## Recovery plans (pre-flight)", ""]
        for r in plans:
            d = r["data"]
            tgt = d.get("target") or {}
            L.append(f"- step {r['step']}: {d.get('action')} for incident #{d.get('incident')} "
                     f"({d.get('classification')}): " + (f"target step {tgt.get('step')} `{tgt.get('path')}`"
                                                         if d.get("ok") else f"**no target**: {d.get('reason')}")
                     + ("" if d.get("enforced", True) else " (shadow mode: not carried out)"))
            for c in d.get("checks", []):
                L.append(f"  - `{c.get('path')}`: " + ("ok; " + "; ".join(c.get("notes", [])) if c.get("ok")
                                                        else f"**rejected**: {c.get('why')}"))
        L.append("")
    if resumes:
        L += ["## Restores", ""]
        for r in resumes:
            d = r["data"]
            L.append(f"- step {r['step']}: from `{d.get('path')}`; loaded state "
                     f"{'matches' if d.get('verified') else 'was NOT verified against'} its saved fingerprint; resolves "
                     f"incident(s) {d.get('resolves') or '-'}"
                     + ("" if d.get("expect_identical", True) else "; resumed with an intentional change")
                     + (f"; **incomplete: {', '.join(d['incomplete'])}**" if d.get("incomplete") else ""))
            for k, v in (d.get("components") or {}).items():
                L.append(f"  - {k}: {v}")
        for c in checks:
            L.append(f"- rollback check, restore of step {c.get('checkpoint_step')} at {c.get('resumed_at')}: "
                     f"**{c['verdict']}**" + (f" ({c.get('compared')} losses, worst relative difference "
                                              f"{_f(c.get('worst_rel_diff'), 3)})" if c.get("compared") else "")
                     + f". {c.get('why', '')}")
        L.append("")
    if rank_reports:
        L += ["## Rank reports (liveness)", "", "| step | rank | kind | suspects | diagnosis |", "|---|---|---|---|---|"]
        seen = set()
        for r in rank_reports:
            d = r["data"]
            k = (d.get("rank"), d.get("time"))
            if k in seen:
                continue
            seen.add(k)
            L.append(f"| {d.get('step')} | {d.get('rank')} | {d.get('kind')} | {d.get('suspects', '-')} | "
                     f"{d.get('diagnosis', '')}{' Error: ' + d['error'] if d.get('error') else ''} |")
        L += ["", "Nothing is killed or restarted automatically: the recommendation is for the operator or the "
              "job scheduler.", ""]

    L += _torchft_section(records)

    L += ["## Decision timeline", "", "| step | decision | incident | classification |", "|---|---|---|---|"]
    rows = [r for r in records if r["kind"] in ("decision", "resume", "restore")]
    for r in rows[:300]:
        if r["kind"] == "decision":
            L.append(f"| {r['step']} | {r['data']['action']} | {r['data']['incident'] or '-'} | "
                     f"{r['data']['classification'] or '-'} |")
        elif r["kind"] == "resume":
            L.append(f"| {r['step']} | *restored from `{r['data'].get('path')}`* | {r['data'].get('resolves') or '-'} | |")
        else:
            L.append(f"| {r['step']} | *RunGuard state restored (new process)* | | |")
    L.append("")

    thr = cfg.get("threshold")
    L += ["## Method", "",
          f"- **Detector**: e-detector (conformal p-values, calibrated tail e-values, mixture "
          f"Shiryaev-Roberts) over {', '.join(s['name'] for s in cfg.get('signals', []))}. Alarm threshold "
          f"{_f(thr)} = {cfg.get('alarm_window')} / {cfg.get('alarm_alpha')}: the design target is at most "
          f"{cfg.get('alarm_alpha')} false alarms per {cfg.get('alarm_window')} steps. That bound is a theorem "
          f"for valid e-values; it assumes exchangeable residuals and a calibration that matches the run, "
          f"neither of which a training run guarantees (README: what the detector assumes). Calibration: "
          f"{cfg.get('calibration_source')}; measured false-alarm rates are in the README. Armed after step "
          f"{cfg.get('burn_in')}.",
          _integrity_method(cfg, integ),
          f"- **Recovery safety**: in shadow mode nothing is acted on. In enforce mode only rollback / restart / "
          f"stop halt the loop (watch never does); the target checkpoint's files are re-hashed before loading and a "
          f"changed one is rejected; after {pol.get('max_recoveries')} recoveries within "
          f"{pol.get('recovery_window')} steps the next hard decision is stop; after a restore the first "
          f"{pol.get('repro_steps')} losses are compared with the original run's, and when they are bit-exact up to "
          f"{pol.get('repro_extend')} more (rollback check); a restore that leaves a saved component out is flagged "
          f"incomplete."
          + (" Enforce mode recovers only to checkpoints with complete training state and a file hash (otherwise: "
             "stop), and restores strictly: a missing or mismatched component, another world size or CUDA device "
             "count rejects the checkpoint instead of continuing." if pol.get("require_complete_target") else ""),
          f"- **Spike vs divergence**: a loss excursion opens at > max({pol.get('spike_sigma')} sigma, "
          f"{_f(pol.get('spike_rel'))} x baseline) over the median of the previous {pol.get('baseline_window')} "
          f"losses. Recovered = {pol.get('recover_steps')} consecutive losses back within max({pol.get('band_sigma')} "
          f"sigma, {_f(pol.get('band_rel'))} x baseline) -> continue. Divergence = no recovery within "
          f"{pol.get('patience')} steps, the median of {pol.get('confirm_steps')} consecutive losses more than "
          f"{pol.get('diverge_severity')} x baseline above it, non-finite state, or "
          f"{pol.get('nonfinite_patience')} consecutive non-finite steps -> rollback to a checkpoint at least "
          f"{pol.get('rollback_margin')} steps before the incident opened. Alarms without a loss excursion close as "
          f"benign after {pol.get('watch_steps')} quiet steps.",
          "- **Hardware suspicion** (restart): integrity violations, or replicas holding different weights "
          f"(checked every {cfg.get('replica_check_every')} steps).",
          "- These rules are policy, stated here so the recommendation can be checked; they are not a learned "
          "classifier.", ""]
    return "\n".join(L)


def _torchft_section(records: list) -> list[str]:
    """RunGuard with TorchFT: the quorum check, the recovery states, every heal with what it did
    not restore, and the vetoes, failed commits and halts."""
    hdrs = [r["data"] for r in records if r["kind"] == "torchft_header"]
    if not hdrs:
        return []
    h = hdrs[-1]
    ev = [r for r in records if r["kind"] == "torchft_event"]
    count = Counter(r["data"]["kind"] for r in ev)
    L = ["## TorchFT", "",
         f"Replica group `{h.get('group_id')}` ({len(hdrs)} process start(s)), TorchFT "
         f"{(h.get('torchft') or {}).get('distribution')} {(h.get('torchft') or {}).get('version')}. "
         "RunGuard checks and recommends around TorchFT's commits and heals; it does not make TorchFT a durable "
         "rollback system: heals copy a peer's current state, and a rollback is job-wide, from a durable "
         "checkpoint, by an operator.", ""]
    q = h.get("quorum_check") or {}
    if q:
        verdict = {True: "safe", False: "**UNSAFE**", None: "not checked"}[q.get("ok")]
        L.append(f"- Quorum: {verdict} (groups {q.get('replica_groups')}, lighthouse min_replicas "
                 f"{q.get('lighthouse_min_replicas')}, Manager min_replica_size {q.get('manager_min_replica_size')})"
                 + "".join(f"; {x}" for x in q.get("problems", []) + q.get("notes", [])))
    states = [r["data"] for r in records if r["kind"] == "torchft_state"]
    if states:
        L.append("- Recovery states: " + " -> ".join([states[0]["from"]] + [x["to"] for x in states][:40]))
    L.append(f"- Vetoes {count.get('veto', 0)}, failed commits {count.get('commit_failed', 0)}, minority quorums "
             f"{count.get('minority_quorum', 0)}, TorchFT errors {count.get('torchft_error', 0)}, "
             f"halts {count.get('halt', 0)}, exits to be healed {count.get('exit', 0)}")
    heals = [r for r in records if r["kind"] == "heal"]
    if heals:
        L += ["", "| step | from group (its step) | verified | resolves | problems |", "|---|---|---|---|---|"]
        for r in heals:
            d = r["data"]
            src = d.get("source") or {}
            L.append(f"| {r['step']} | {src.get('group_id', '-')} ({src.get('torchft_step', '-')}) | "
                     f"{'yes' if d.get('verified') else '**no**'} | {d.get('resolves') or '-'} | "
                     f"{'; '.join(d.get('problems') or []) or '-'} |")
        traj = next((r["data"].get("trajectory") for r in heals if r["data"].get("trajectory")), None)
        if traj:
            L += ["", "After a verified heal the run is not the run that would have happened without the failure:"]
            L += [f"- {t}" for t in traj]
    L.append("")
    return L


def _integrity_method(cfg: dict, integ: dict | None) -> str:
    """The Method bullet for the optimizer-state checks, at the level this run reached."""
    level = (integ or {}).get("level")
    every = cfg.get("integrity_every")
    out = (f"- **Optimizer-state integrity**, checked every {every} step(s): the state must be unchanged between "
           f"steps and while AMP skips a step")
    if level in (None, "update_recomputed", "moment_sums"):
        out += ("; Adam sum invariants (sum m' = b1 sum m + (1-b1) sum g, same for v with g^2, accumulated in "
                "float64) at every checked step")
    if level in (None, "update_recomputed"):
        out += (f"; and the update itself recomputed in float64 at {cfg.get('integrity_sample_size', 64)} random "
                f"elements of {cfg.get('integrity_sample_tensors', 8)} tensors per checked step (round robin), from "
                f"the step's own hyperparameters")
    out += (f". Expected values come from the state recorded after the last verified step, not from the state "
            f"being checked. Tolerances are float rounding bounds (rtol {cfg.get('integrity_rtol')}), not learned.")
    if integ:
        out += f" This run's optimizer is covered at level `{integ['level']}`: {integ['what']}."
    return out


def _coverage(cov: dict | None) -> str:
    """The integrity checks' coverage, for the run table (integrity.AdamIntegrity.coverage)."""
    if not cov:
        return ""
    out = f"; level `{cov['level']}`"
    if cov.get("tensors_with_grad"):
        every = cov.get("every") or 1
        p = cov["p_detect_one_step_whole_tensor"]
        if "persistent_fault_within_recomputed_steps" in cov:
            bound, unit = cov["persistent_fault_within_recomputed_steps"], "steps whose sample was recomputed"
        else:                                           # logs written before v0.2.0
            bound, unit = cov["persistent_fault_within_checked_steps"], "checked steps"
        skipped = cov.get("picks_skipped") or 0
        out += (f"; update recomputed for {cov['tensors_per_check']} of {cov['tensors_with_grad']} tensors per "
                f"checked step, {cov['elements_per_tensor']} elements each ({cov['tensors_recomputed']:,} tensor "
                f"recomputations" + (f"; {skipped:,} picks skipped, e.g. on AMP overflow, and kept for later"
                                     if skipped else "") + "); "
                f"a one-step fault on one whole tensor is caught with p = {p:.3g} when it falls on a checked step"
                + (f" ({p / every:.3g} at a random step: 1 step in {every} is checked, faults on the others are "
                   f"not seen)" if every > 1 else "")
                + f"; a persistent one within {bound} {unit}"
                + (f" (x {every} training steps)" if every > 1 else ""))
    return out


def write_report(audit_path, out_path=None, plot: bool = True) -> Path:
    audit_path = Path(audit_path)
    out = Path(out_path) if out_path else sibling(audit_path, ".report.md")
    fig = None
    if plot:
        recs = read(audit_path)
        fig = _plot(recs, _incidents(recs), out.with_suffix(".png"))
    out.write_text(build_report(audit_path, fig), encoding="utf-8")
    return out
