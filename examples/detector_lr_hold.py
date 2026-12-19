"""The detector's LR-change hold: evaluation and report (docs/detector_lr_hold.md).

    python examples/detector_lr_hold.py analyze --out results/detector-lr-hold/evaluation.json
    python examples/detector_lr_hold.py report

The residual rules (docs/detector_v2.md) made RunGuard as sensitive to drift as
CUSUM: most of the added false alarms came at learning-rate restarts. RunGuard sees
the learning rate in the training loop, so `FastRules.lr_hold` holds every detector
alarm for 200 steps after a scheduled-looking LR change: a change of more than 5%
in one step to a value no higher than the largest the run has used (a decay, a
cosine restart, a warmup after a resume). A jump above every earlier value, the
signature of a bad config, is not held. The hold was fixed before this evaluation
(the calibration runs have no LR change after burn-in, so there is nothing to tune
it on); the rule thresholds are unchanged.

Three detectors, replayed with RunGuard's Monitor on the published runs:

  v1  the published detector (rules off)
  v2  the residual rules at their shipped thresholds, no hold
  v3  v2 plus the hold (Config.small_run() from this change)

on (a) the loss / gradient-norm series, as in docs/detector_evaluation.md, with
the false-alarm study's clean runs, the 216 injected faults and the 42 drift runs;
and (b) the audit logs with all six signals (clean, drift, corruption). The
learning rate of each step comes from the drift series (recorded) or from the
run's deterministic schedule (examples/false_alarms.py, detector_runs.py,
corruption_runs.py). The baselines do not use the learning rate; their numbers are
those of results/detector-v2/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
import detector_eval as de  # noqa: E402
import detector_v2 as v2  # noqa: E402
from _provenance import provenance  # noqa: E402
from detector_runs import fa_lr  # noqa: E402
from false_alarms import ARCHS  # noqa: E402
from runguard.config import Config  # noqa: E402
from runguard.policy import HALT, Monitor, StepInput  # noqa: E402

FA_DIR = ROOT / "results" / "v0.1.0" / "windows-t1000" / "fa"
DE_DIR = ROOT / "results" / "detector-eval" / "windows-t1000"
COR_DIR = ROOT / "results" / "detector-v2" / "windows-t1000" / "corruption"
V2_EVAL = ROOT / "results" / "detector-v2" / "evaluation.json"
SHIP = Config.small_run()
CFGS = {"v1": {"fast_sigma": None, "cusum_h": None, "lr_hold": None},
        "v2": {"fast_sigma": SHIP.fast_sigma, "cusum_h": SHIP.cusum_h, "lr_hold": None},
        "v3": {"fast_sigma": SHIP.fast_sigma, "cusum_h": SHIP.cusum_h, "lr_hold": SHIP.lr_hold}}


# --------------------------------------------------------------------------- learning rates
def schedule(arch: str, n: int, steps: int, mult_from: int | None = None, mult: float = 1.0) -> np.ndarray:
    """The false-alarm study's schedule (warmup 500, cosine to 10% at `steps`), optionally multiplied
    by `mult` from step `mult_from` on (the LR faults)."""
    base = ARCHS[arch]["lr"]
    lr = np.array([fa_lr(base, s, steps) for s in range(n)])
    if mult_from is not None:
        lr[mult_from:] *= mult
    return lr


# --------------------------------------------------------------------------- replays
def replay(loss, gnorm, lr, kw: dict) -> dict:
    """RunGuard's Monitor on loss and gradient norm (and the LR), as detector_eval.replay."""
    mon = Monitor(Config.small_run(**kw))
    pc = mon.pc
    ev = {"alarm": [], "trigger": [], "incident": [], "halt": []}
    for t in range(len(loss)):
        l, g = float(loss[t]), float(gnorm[t])
        fl, fg = math.isfinite(l), math.isfinite(g)
        base = mon.base.stats()
        exc = fl and base is not None and l - base[0] > max(pc.spike_sigma * base[1], pc.spike_rel * abs(base[0]))
        ni, na = len(mon.incidents), mon.detector.n_alarms
        d = mon.update(StepInput(t, l, stats={"gnorm": g} if fg else {}, grad_finite=fg, lr=float(lr[t])))
        alarm = mon.detector.n_alarms > na
        if alarm or not (fl and fg):
            ev["alarm"].append(t)
        if alarm or exc or not (fl and fg):
            ev["trigger"].append(t)
        if len(mon.incidents) > ni:
            ev["incident"].append(t)
        if d.action in HALT and (not ev["halt"] or ev["halt"][-1][1] != d.incident):
            ev["halt"].append((t, d.incident, d.action, d.classification))
    ev["held"] = mon.detector.held
    ev["holds"] = len(mon.detector.holds)
    return ev


def replay_log(path: str, lr: list, kw: dict) -> dict:
    recs = v2.read_log(Path(path))
    hdr = next(r for r in recs if r["kind"] == "header")
    d = dict(hdr["data"]["config"])
    d.update(kw)
    mon = Monitor(Config.from_dict(d))
    ev = {"alarm": [], "incident": [], "notice": [], "halt": []}
    seen = set()
    for r in recs:
        if r["kind"] == "checkpoint":
            mon.checkpoint(r["data"]["record"])
        elif r["kind"] == "telemetry":
            for s in r["data"]["steps"]:
                s = dict(s)
                s["lr"] = float(lr[s["step"]])
                ni, na = len(mon.incidents), mon.detector.n_alarms
                dec = mon.update(StepInput(**s))
                t = dec.step
                if mon.detector.n_alarms > na:
                    ev["alarm"].append(t)
                if len(mon.incidents) > ni:
                    ev["incident"].append(t)
                if dec.action != "continue":
                    ev["notice"].append(t)
                if dec.action in HALT and dec.incident not in seen:
                    seen.add(dec.incident)
                    ev["halt"].append((t, dec.incident, dec.action, dec.classification))
    ev["by_rule"] = dict(mon.detector.alarms_by_rule)
    ev["held"] = mon.detector.held
    ev["classes"] = [(i.opened_step, i.trigger, i.classification, i.action) for i in mon.incidents]
    return ev


def _job(job):
    kind, key, payload, tag = job
    if kind == "series":
        loss, gnorm, lr = payload
        return key, tag, replay(loss, gnorm, lr, CFGS[tag])
    path, lr = payload
    return key, tag, replay_log(path, lr, CFGS[tag])


# --------------------------------------------------------------------------- analysis
def analyze(a):
    t0 = time.time()
    jobs, meta = [], {}
    # (a) series: false-alarm study (calibration seeds 0-1, evaluation seed 2)
    for arch in de.ARCH_ORDER:
        for seed in (0, 1, 2):
            d = FA_DIR / f"{arch}_s{seed}"
            s = np.load(d / "series.npz")
            n = len(s["loss"])
            lr = schedule(arch, n, n)
            key = ("fa", arch, seed)
            meta[key] = {"n": n}
            for tag in CFGS:
                jobs.append(("series", key, (s["loss"].astype(float), s["grad_norm"].astype(float), lr), tag))
    # fault runs: trunk + each continuation
    for f in sorted((DE_DIR / "faults").glob("*/summary.json")):
        r = json.loads(f.read_text())
        S = np.load(f.parent / "series.npz")
        F, H = r["fork"], r["horizon"]
        for seg in ["clean"] + r["faults"]:
            kind, _, mag = seg.partition("_")
            loss = np.concatenate([S["trunk_loss"], S[f"{seg}_loss"]]).astype(float)
            gn = np.concatenate([S["trunk_grad_norm"], S[f"{seg}_grad_norm"]]).astype(float)
            lr = schedule(r["arch"], F + H, r["schedule_steps"], F if kind == "lr" else None,
                          float(mag) if kind == "lr" else 1.0)
            key = ("fault", r["arch"], r["seed"], seg)
            meta[key] = {"F": F, "H": H}
            for tag in CFGS:
                jobs.append(("series", key, (loss, gn, lr), tag))
    # drift runs: the recorded LR
    for f in sorted((DE_DIR / "drift").glob("*/summary.json")):
        r = json.loads(f.read_text())
        S = np.load(f.parent / "series.npz")
        key = ("drift", r["arch"], r["scenario"])
        meta[key] = {"n": r["steps"]}
        for tag in CFGS:
            jobs.append(("series", key, (S["loss"].astype(float), S["grad_norm"].astype(float),
                                         S["lr"].astype(float)), tag))
            jobs.append(("log", ("drift_log",) + key[1:], (str(v2.log_path(f.parent)), S["lr"].tolist()), tag))
    # (b) audit logs: false-alarm study and corruption runs (schedule LR)
    for d in sorted(p for p in FA_DIR.glob("*_s*") if p.is_dir()):
        r = json.loads((d / "summary.json").read_text())
        lr = schedule(r["arch"], r["steps"], r["steps"]).tolist()
        for tag in CFGS:
            jobs.append(("log", ("fa_log", r["arch"], r["seed"]), (str(v2.log_path(d)), lr), tag))
    for d in sorted(p for p in COR_DIR.glob("*_s*") if (p / "summary.json").exists()):
        r = json.loads((d / "summary.json").read_text())
        lr = schedule(r["arch"], r["steps"], 10_000).tolist()
        key = ("cor_log", r["arch"], r["fault"], r["seed"])
        meta[key] = {"F": r["fault_step"], "first_violation_step": r["first_violation_step"]}
        for tag in CFGS:
            jobs.append(("log", key, (str(v2.log_path(d)), lr), tag))
    print(f"{len(jobs)} replays", flush=True)
    out = {}
    with mp.Pool(a.procs) as pool:
        for i, (key, tag, ev) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1)):
            out.setdefault(key, {})[tag] = ev
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    res = summarize(out, meta, a.horizon_corruption)
    res["configs"] = CFGS
    res["v2_evaluation"] = "results/detector-v2/evaluation.json"
    res["provenance"] = provenance()
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {p} ({time.time() - t0:.0f}s)", flush=True)


def summarize(out: dict, meta: dict, Hc: int) -> dict:
    tags = tuple(CFGS)
    res = {"clean": {}, "faults": {}, "drift": {}, "six_signal": {}}
    # clean series: calibration / evaluation, alarm events (detector) and incidents (policy)
    for split, seeds in (("calibration", (0, 1)), ("evaluation", (2,))):
        keys = [k for k in out if k[0] == "fa" and k[2] in seeds]
        n = sum(meta[k]["n"] - de.BURN_IN for k in keys)
        res["clean"][split] = {t: {"detector": de.rate(sum(de.events(out[k][t]["alarm"]) for k in keys), n),
                                   "policy": de.rate(sum(sum(1 for x in out[k][t]["incident"] if x >= de.BURN_IN)
                                                         for k in keys), n)} for t in tags}
    # faults: detection within H, clean continuations' false alarms
    fk = [k for k in out if k[0] == "fault"]
    for fault in sorted({k[3] for k in fk} - {"clean"}, key=lambda f: de.FAULTS.index(f)):
        rows = {t: {"detector": [], "policy": [], "halt": []} for t in tags}
        for k in (k for k in fk if k[3] == fault):
            F, H = meta[k]["F"], meta[k]["H"]
            for t in tags:
                ev = out[k][t]
                for name, lst in (("detector", ev["alarm"]), ("policy", ev["trigger"])):
                    first = next((x for x in lst if F <= x < F + H), None)
                    rows[t][name].append(None if first is None else first - F)
                h = next((x for x in ev["halt"] if F <= x[0] < F + H), None)
                rows[t]["halt"].append(None if h is None else h[0] - F)
        res["faults"][fault] = {t: {k2: de.summarize_delays(v) for k2, v in rows[t].items()} for t in tags}
    res["faults_all"] = {t: {name: de.summarize_delays([x for f in res["faults"] for x in
                                                         _delays(out, meta, fk, f, t, name)])
                             for name in ("detector", "policy")} for t in tags}
    # drift series
    for sc in de.SCENARIOS:
        keys = [k for k in out if k[0] == "drift" and k[2] == sc]
        n = sum(meta[k]["n"] - de.BURN_IN for k in keys)
        res["drift"][sc] = {t: {"detector": de.rate(sum(de.events(out[k][t]["alarm"]) for k in keys), n),
                                "held": sum(out[k][t]["held"] for k in keys),
                                "holds": sum(out[k][t]["holds"] for k in keys),
                                "halts": sum(len(out[k][t]["halt"]) for k in keys)} for t in tags}
    # six-signal logs
    for kind in ("fa_log", "drift_log", "cor_log"):
        rows = []
        for k in sorted(k for k in out if k[0] == kind):
            row = {"key": list(k[1:]), **{t: {x: out[k][t][x] for x in ("alarm", "incident", "notice", "halt",
                                                                         "by_rule", "held", "classes")}
                                         for t in tags}}
            if kind == "cor_log":
                row.update(meta[k])
            rows.append(row)
        res["six_signal"][kind] = rows
    res["corruption_horizon"] = Hc
    return res


def _delays(out, meta, fk, fault, tag, name):
    src = "alarm" if name == "detector" else "trigger"
    for k in (k for k in fk if k[3] == fault):
        F, H = meta[k]["F"], meta[k]["H"]
        first = next((x for x in out[k][tag][src] if F <= x < F + H), None)
        yield None if first is None else first - F


# --------------------------------------------------------------------------- report
def _pct(x):
    return f"{100 * x:.0f}%"


def _r(rt):
    lo, hi = rt["per_1k_ci95"]
    return f"{rt['events']}: {rt['per_1k']:.3f} ({lo:.3f}-{hi:.3f})"


def report(a):
    res = json.loads(Path(a.eval).read_text(encoding="utf-8"))
    v2e = json.loads(V2_EVAL.read_text(encoding="utf-8"))
    tb = v2e["operating_points"]["target"]
    L = []
    add = L.append
    src = res["provenance"]["source"]
    tags = ("v1", "v2", "v3")
    add("# Detector: the LR-change hold")
    add("")
    add("<!-- generated by `python examples/detector_lr_hold.py report`; edit the template in that script -->")
    add("")
    add("The [residual rules](detector_v2.md) brought RunGuard level with CUSUM and Page-Hinkley on injected "
        "faults, but they also made it as drift-sensitive as CUSUM. Under drift, in-loop alarms rose from 10 to "
        "60, most of them at learning-rate restarts. RunGuard sees the learning rate in the training loop. "
        "`FastRules.lr_hold` uses that: after a *scheduled-looking* LR change, every detector alarm is held for "
        "200 steps while the statistics restart. A scheduled-looking change moves the LR by more than 5% in "
        "one step, to a value no higher than the largest the run has used: a decay, a cosine restart, or a "
        "warmup after a resume. A jump above every earlier value, which is what a bad config looks like, is "
        "not held. The hold suppresses only the detector. The policy's loss-excursion, non-finite and "
        "integrity triggers stay active through it.")
    add("")
    add("`Config.small_run()` enables it (`lr_hold=200`). It is off in `Config.default()` and in configs from "
        "older logs. The guard records each step's learning rate in the audit log (`StepInput.lr`) only when "
        "the hold is on. The 200 steps (twice the residual window) were fixed before this evaluation: the "
        "calibration runs have no LR change after burn-in, so there was nothing to tune them on.")
    add("")
    add("*v1* is the published detector, *v2* the residual rules without the hold, *v3* the rules with the "
        "hold (what `small_run()` now ships). Every number is in `results/detector-lr-hold/evaluation.json`, "
        f"computed at commit `{(src.get('commit') or 'unknown')[:7]}`. The baselines' numbers come from "
        "[detector_v2.md](detector_v2.md), at its design-target thresholds; they do not use the learning "
        "rate.")
    add("")
    add("## Drift (loss and gradient norm, offline)")
    add("")
    add("Detector alarm events per 1000 monitored steps (95% CI), the drift runs' recorded learning rate:")
    add("")
    add("| scenario | v1 | v2 | v3 | v3 holds started | CUSUM | Page-Hinkley |")
    add("|---|---|---|---|---|---|---|")
    tot = {t: 0 for t in tags}
    for sc, row in res["drift"].items():
        add(f"| `{sc}` | " + " | ".join(_r(row[t]["detector"]) for t in tags) +
            f" | {row['v3']['holds']} | {_r(tb['drift_by_scenario'][sc]['cusum'])} | "
            f"{_r(tb['drift_by_scenario'][sc]['page_hinkley'])} |")
        if sc != "clean":
            for t in tags:
                tot[t] += row[t]["detector"]["events"]
    cu = sum(tb["drift_by_scenario"][sc]["cusum"]["events"] for sc in de.SCENARIOS if sc != "clean")
    ph = sum(tb["drift_by_scenario"][sc]["page_hinkley"]["events"] for sc in de.SCENARIOS if sc != "clean")
    add(f"| all drift | {tot['v1']} | {tot['v2']} | {tot['v3']} | | {cu} | {ph} |")
    add("")
    add("The same drift runs replayed from their audit logs with all six signals (alarms after burn-in; "
        "incidents; would-be halts):")
    add("")
    add("| scenario | v1 | v2 | v3 |")
    add("|---|---|---|---|")
    for sc in de.SCENARIOS:
        R = [r for r in res["six_signal"]["drift_log"] if r["key"][1] == sc]
        cells = []
        for t in tags:
            al = sum(len([x for x in r[t]["alarm"] if x >= de.BURN_IN]) for r in R)
            cells.append(f"{al}; {sum(len(r[t]['incident']) for r in R)}; {sum(len(r[t]['halt']) for r in R)}")
        add(f"| `{sc}` | " + " | ".join(cells) + " |")
    six_tot = {t: sum(len([x for x in r[t]["alarm"] if x >= de.BURN_IN]) for r in res["six_signal"]["drift_log"]
                      if r["key"][1] != "clean") for t in tags}
    add("")
    add("## Injected faults (loss and gradient norm, offline)")
    add("")
    add("Detection rate within 500 steps, then the median delay in steps, for RunGuard's detector / its whole "
        "policy:")
    add("")
    add("| fault | v1 | v2 | v3 | CUSUM | Page-Hinkley |")
    add("|---|---|---|---|---|---|")

    def c(s):
        return f"{_pct(s['detection_rate'])}, {s['delay_median']:.0f}" if s["detected"] else "0%"
    for f, row in res["faults"].items():
        add(f"| `{f}` | " + " | ".join(f"{c(row[t]['detector'])} / {c(row[t]['policy'])}" for t in tags) +
            f" | {c(tb['faults'][f]['cusum'])} | {c(tb['faults'][f]['page_hinkley'])} |")
    fa = res["faults_all"]
    add("| **all 216** | " + " | ".join(f"**{_pct(fa[t]['detector']['detection_rate'])}** / "
                                        f"{_pct(fa[t]['policy']['detection_rate'])}" for t in tags) +
        f" | **{_pct(tb['faults_all']['cusum']['detection_rate'])}** | "
        f"**{_pct(tb['faults_all']['page_hinkley']['detection_rate'])}** |")
    add("")
    lr_rows = {f: res["faults"][f] for f in res["faults"] if f.startswith("lr_")}
    add("A learning-rate fault multiplies the LR above anything the run has used, so it never starts a hold. "
        "The LR faults' rows are the check: "
        + "; ".join(f"`{f}` {_pct(r['v2']['detector']['detection_rate'])} (v2) and "
                    f"{_pct(r['v3']['detector']['detection_rate'])} (v3)" for f, r in lr_rows.items()) + ".")
    add("")
    add("## Clean runs")
    add("")
    add("| split (loss and gradient norm) | v1 | v2 | v3 |")
    add("|---|---|---|---|")
    labels = {"calibration": "calibration seeds 0-1", "evaluation": "evaluation seed 2"}
    for split, row in res["clean"].items():
        add(f"| {labels[split]} | " + " | ".join(_r(row[t]["detector"]) for t in tags) + " |")
    R = res["six_signal"]["fa_log"]
    n = sum(1 for _ in R)
    add(f"| false-alarm study logs, all six signals ({n} runs) | " + " | ".join(
        str(sum(de.events(r[t]["alarm"]) for r in R)) for t in tags) + " |")
    add("")
    add("The clean runs change only in their warmup, before burn-in, so the hold changes nothing there, as "
        "intended.")
    add("")
    add("## Gradient and optimizer-state corruption (six signals)")
    add("")
    add(f"These are the 60 corruption runs of [detector_v2.md](detector_v2.md#3-gradient-corruption-and-"
        f"optimizer-state-corruption), replayed. Each cell gives how many runs the policy flagged (a decision "
        f"other than `continue`) within {res['corruption_horizon']} steps of the fault, for v2 / v3:")
    add("")
    add("| fault | runs | v2 | v3 |")
    add("|---|---|---|---|")
    C = res["six_signal"]["cor_log"]
    for f in sorted({r["key"][1] for r in C}):
        R = [r for r in C if r["key"][1] == f]
        hit = {t: sum(1 for r in R if any(r["F"] <= x < r["F"] + res["corruption_horizon"] for x in r[t]["notice"]))
               for t in ("v2", "v3")}
        add(f"| `{f}` | {len(R)} | {hit['v2']} | {hit['v3']} |")
    add("")
    add("## False recovery decisions")
    add("")
    halts = {t: sum(len(r[t]["halt"]) for k in ("fa_log", "drift_log") for r in res["six_signal"][k])
             for t in tags}
    add(f"Would-be halts on the clean and drift logs (six signals): v1 {halts['v1']}, v2 {halts['v2']}, "
        f"v3 {halts['v3']}.")
    add("")
    add("## Verdict")
    add("")
    add(f"- **Drift.** Offline, detector alarm events on the drift runs fell from {tot['v2']} (v2) to "
        f"{tot['v3']} (v3); v1 had {tot['v1']}, CUSUM {cu}, Page-Hinkley {ph}. With all six signals, in-loop "
        f"drift alarms fell from {six_tot['v2']} to {six_tot['v3']} (v1: {six_tot['v1']}).")
    add(f"- **Faults.** Detection pooled over 216 faults: v2 {_pct(fa['v2']['detector']['detection_rate'])}, "
        f"v3 {_pct(fa['v3']['detector']['detection_rate'])} (detector); CUSUM "
        f"{_pct(tb['faults_all']['cusum']['detection_rate'])}.")
    add("- **What the hold cannot tell apart.** It cannot separate a bad LR that stays at or below the run's "
        "earlier peak from a scheduled change. Examples are a mistaken decay, or a bad multiplier applied late "
        "in a cosine schedule. Such a change starts a hold, and only the policy's loss-excursion and "
        "non-finite triggers watch through it. The scenarios that still alarm without any LR change "
        "(`mixture_shift`, `noise_ramp`) are unaffected.")
    add("")
    add("## Reproduce")
    add("")
    add("```")
    add("python examples/detector_lr_hold.py analyze      # replays the published runs, about half an hour")
    add("python examples/detector_lr_hold.py report")
    add("```")
    Path(a.doc).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {a.doc}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("analyze")
    z.add_argument("--out", default="results/detector-lr-hold/evaluation.json")
    z.add_argument("--procs", type=int, default=12)
    z.add_argument("--horizon-corruption", type=int, default=300)
    r = sub.add_parser("report")
    r.add_argument("--eval", default="results/detector-lr-hold/evaluation.json")
    r.add_argument("--doc", default="docs/detector_lr_hold.md")
    a = ap.parse_args()
    return {"analyze": analyze, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
