"""The detector's residual rules (FastRules): tuning, evaluation, report (docs/detector_v2.md).

    python examples/detector_v2.py tune --out results/detector-v2/tuning.json
    python examples/corruption_runs.py --all --out runs/corruption
    python examples/detector_v2.py analyze --tuning results/detector-v2/tuning.json \\
        --deteval runs/deteval --corruption runs/corruption --out results/detector-v2/evaluation.json
    python examples/detector_v2.py report      # docs/detector_v2.md from the evaluation JSON

`tune` sets the two thresholds of `FastRules` on the calibration split only: the
false-alarm study's clean runs with seeds 0 and 1 (examples/detector_eval.py uses
the same split for the baselines). The detector is RunGuard's e-detector of
`Config.small_run()` fed the loss and the gradient norm, plus the rules; nothing
else of the configuration changes. In order:

  1. fast_sigma: the smallest value at which the e-detector plus the fast rule
     raise at most BUDGET alarm events on the calibration split;
  2. cusum_h: with that fast_sigma, the smallest value at which the e-detector
     plus both rules stay within the same budget.

cusum_k = 0.5 is fixed (the textbook choice, as for the CUSUM baseline). Two budgets:
`matched`, the e-detector's own count on the split (the operating point the
baselines were matched to), and `target`, 0.05 per 1000 steps. Alarm events are
counted as in detector_eval.py (alarms less than 100 steps after an event's first
alarm belong to it; a non-finite value is an alarm; nothing before step 1000).
"""

from __future__ import annotations

import argparse
import gzip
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
from _provenance import clean_path, provenance  # noqa: E402
from runguard.config import Config  # noqa: E402
from runguard.detector import EDetector, FastRules  # noqa: E402
from runguard.policy import HALT, Monitor, StepInput  # noqa: E402

FA_DIR = ROOT / "results" / "v0.1.0" / "windows-t1000" / "fa"
_SERIES: list = []


def detector_alarms(loss, gnorm, fast_sigma=None, cusum_h=None, cusum_k=0.5) -> list[int]:
    """Alarm steps of small_run()'s e-detector with the residual rules, on loss and gradient norm;
    a non-finite value is an alarm (as for every detector in detector_eval.py)."""
    cfg = Config.small_run()
    det = EDetector(cfg.signals, cfg.calibrators, cfg.threshold, cfg.burn_in, seed=cfg.seed,
                    rules=FastRules(fast_sigma, cusum_h, cusum_k))
    out = []
    for t in range(len(loss)):
        l, g = float(loss[t]), float(gnorm[t])
        vals = {}
        if math.isfinite(l):
            vals["loss"] = l
        if math.isfinite(g):
            vals["gnorm"] = g
        if det.update(t, vals).alarm or len(vals) < 2:
            out.append(t)
    return out


def _init(paths):
    global _SERIES
    _SERIES = [(np.load(p)["loss"].astype(float), np.load(p)["grad_norm"].astype(float)) for p in paths]


def _count(args):
    i, fs, ch = args
    return de.events(detector_alarms(*_SERIES[i], fs, ch))


class Calib:
    def __init__(self, fa_dir: Path, seeds, procs: int):
        self.paths = [str(fa_dir / f"{a}_s{s}" / "series.npz") for a in de.ARCH_ORDER for s in seeds]
        self.steps = sum(len(np.load(p)["loss"]) - de.BURN_IN for p in self.paths)
        self.pool = mp.Pool(min(procs, len(self.paths)), initializer=_init, initargs=(self.paths,))
        self.calls = 0

    def count(self, fast_sigma=None, cusum_h=None) -> int:
        self.calls += 1
        return sum(self.pool.map(_count, [(i, fast_sigma, cusum_h) for i in range(len(self.paths))]))


def smallest(f, target: int, hi: float = 4.0, rel: float = 1e-3) -> float:
    """Smallest x (to `rel`) with f(x) <= target, for f non-increasing."""
    lo = 0.0
    while f(hi) > target:
        lo, hi = hi, hi * 2
        if hi > 1e6:
            raise RuntimeError("no threshold reaches the budget")
    while hi - lo > rel * hi:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > target else (lo, mid)
    return hi


def tune(a):
    t0 = time.time()
    cal = Calib(Path(a.fa), de.CAL_SEEDS, a.procs)
    base = cal.count()
    budgets = {"matched": base, "target": int(math.floor(de.TARGET_PER_1K * cal.steps / 1000))}
    print(f"calibration: {cal.steps} monitored steps; e-detector alone: {base} events ({time.time() - t0:.0f}s)",
          flush=True)
    res = {"calibration_seeds": list(de.CAL_SEEDS), "steps": cal.steps, "e_detector_events": base,
           "cusum_k": 0.5, "budgets": budgets, "points": {}}
    for op, k in budgets.items():
        fs = smallest(lambda x: cal.count(fast_sigma=x), k)
        ch = smallest(lambda x: cal.count(fast_sigma=fs, cusum_h=x), k)
        n = cal.count(fast_sigma=fs, cusum_h=ch)
        res["points"][op] = {"fast_sigma": fs, "cusum_h": ch, "events": n,
                             "fast_only_events": cal.count(fast_sigma=fs)}
        print(f"{op}: fast_sigma {fs:.4f}, cusum_h {ch:.4f}: {n} events (budget {k}) ({time.time() - t0:.0f}s)",
              flush=True)
    res["count_calls"] = cal.calls
    res["fa"] = clean_path(Path(a.fa).resolve().as_posix())
    res["provenance"] = provenance()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}", flush=True)


# --------------------------------------------------------------------------- audit-log replays (six signals)
def read_log(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def replay_log(records: list[dict], rules: dict | None) -> dict:
    """Re-run the decision policy on a log's recorded inputs (all signals, integrity, non-finite), with
    its own configuration except the residual rules: `rules` None turns them off (the detector as
    published), else {"fast_sigma", "cusum_h"}. Returns per-step events and the time per update."""
    hdr = next(r for r in records if r["kind"] == "header")
    d = dict(hdr["data"]["config"])
    d.update({"fast_sigma": None, "cusum_h": None} if rules is None else rules)
    mon = Monitor(Config.from_dict(d))
    ev = {"alarm": [], "incident": [], "halt": [], "notice": [], "by_rule": None, "us_per_step": None}
    seen_halt = set()
    dt, n = 0.0, 0
    for r in records:
        k = r["kind"]
        if k == "checkpoint":
            mon.checkpoint(r["data"]["record"])
        elif k == "telemetry":
            for s in r["data"]["steps"]:
                n_inc, n_al = len(mon.incidents), mon.detector.n_alarms
                t0 = time.perf_counter()
                dec = mon.update(StepInput(**s))
                dt += time.perf_counter() - t0
                n += 1
                t = dec.step
                if mon.detector.n_alarms > n_al:
                    ev["alarm"].append(t)
                if len(mon.incidents) > n_inc:
                    ev["incident"].append(t)
                if dec.action != "continue":
                    ev["notice"].append(t)
                if dec.action in HALT and dec.incident not in seen_halt:
                    seen_halt.add(dec.incident)
                    ev["halt"].append((t, dec.incident, dec.action, dec.classification))
    ev["by_rule"] = dict(mon.detector.alarms_by_rule)
    ev["classes"] = [(i.opened_step, i.trigger, i.classification, i.action) for i in mon.incidents]
    ev["us_per_step"] = 1e6 * dt / max(1, n)
    ev["steps"] = n
    return ev


def log_path(d: Path) -> Path:
    return d / "runguard.jsonl.gz" if (d / "runguard.jsonl.gz").exists() else d / "runguard.jsonl"


# --------------------------------------------------------------------------- analysis
OPS = ("matched", "target")
V1, V2 = "runguard_detector", "runguard_v2_detector"
P1, P2 = "runguard_policy", "runguard_v2_policy"
ALL = (V1, P1, V2, P2) + de.BASELINES


def offline(series_fa, fr, dr, rules: dict | None):
    """Replays of the loss / gradient-norm series with RunGuard's Monitor, rules on or off."""
    de.MONITOR_KW = dict(rules or {})
    try:
        sc = de.Scorer(series_fa)
        fprep = de.prepare_faults(fr)
        dprep = de.prepare_drift(dr)
    finally:
        de.MONITOR_KW = {}
    return sc, fprep, dprep


def merge_rg(dst: dict, src: dict, names: tuple[str, str]):
    """Copy RunGuard's two entries of a scoring dict under new names."""
    for old, new in zip((V1, P1), names):
        dst[new] = src[old]


def analyze(a):
    t0 = time.time()
    tun = json.loads(Path(a.tuning).read_text())
    ev0 = json.loads(Path(a.published).read_text())
    rules = {op: {"fast_sigma": tun["points"][op]["fast_sigma"], "cusum_h": tun["points"][op]["cusum_h"]}
             for op in OPS}
    shipped = Config.small_run()
    rules["target"] = {"fast_sigma": shipped.fast_sigma, "cusum_h": shipped.cusum_h}   # tuned, rounded up
    fa_dir, run_dir, cor_dir = Path(a.fa), Path(a.deteval), Path(a.corruption)
    fr, dr = de.load_runs(run_dir, "faults"), de.load_runs(run_dir, "drift")
    cal_series, eval_series = de.load_fa(fa_dir, de.CAL_SEEDS), de.load_fa(fa_dir, de.EVAL_FA_SEEDS)
    res = {"tuning": tun, "rules": rules, "baseline_thresholds": ev0["thresholds"], "operating_points": {}}
    # --- offline (loss and gradient norm): v1 once, v2 per operating point
    v1 = {"cal": offline(cal_series, [], [], None)[0], **dict(zip(("eval", "faults", "drift"),
                                                                    offline(eval_series, fr, dr, None)))}
    print(f"v1 replays ({time.time() - t0:.0f}s)", flush=True)
    for op in OPS:
        v2c = offline(cal_series, [], [], rules[op])[0]
        v2e, v2f, v2d = offline(eval_series, fr, dr, rules[op])
        th = ev0["thresholds"][op]
        out = {}
        # calibration and clean evaluation counts
        cal = {d: v1["cal"].count(d, th.get(d)) for d in (V1, P1) + de.BASELINES}
        cal[V2], cal[P2] = v2c.count(V1), v2c.count(P1)
        ev = {d: v1["eval"].count(d, th.get(d)) for d in (V1, P1) + de.BASELINES}
        ev[V2], ev[P2] = v2e.count(V1), v2e.count(P1)
        rows1, x1 = de.fault_scores(v1["faults"], th)
        rows2, x2 = de.fault_scores(v2f, th)
        for f in rows1:
            merge_rg(rows1[f], rows2[f], (V2, P2))
        clean_k = {d: ev[d] + x1["clean_events"][d] for d in (V1, P1) + de.BASELINES}
        clean_k[V2], clean_k[P2] = ev[V2] + x2["clean_events"][V1], ev[P2] + x2["clean_events"][P1]
        clean_n = v1["eval"].steps + x1["clean_steps"]
        d1, d2 = de.drift_scores(v1["drift"], th), de.drift_scores(v2d, th)
        drift = {}
        for sc in de.SCENARIOS:
            r1 = [r for r in d1 if r["scenario"] == sc]
            r2 = [r for r in d2 if r["scenario"] == sc]
            n = sum(r["monitored_steps"] for r in r1)
            drift[sc] = {d: de.rate(sum(r["offline"][d] for r in r1), n) for d in (V1, P1) + de.BASELINES}
            drift[sc][V2] = de.rate(sum(r["offline"][V1] for r in r2), n)
            drift[sc][P2] = de.rate(sum(r["offline"][P1] for r in r2), n)
        pol = {"v1": x1["policy"], "v2": x2["policy"]}
        out = {"calibration": {d: de.rate(cal[d], v1["cal"].steps) for d in ALL},
               "eval_clean": {d: de.rate(clean_k[d], clean_n) for d in ALL},
               "faults": {f: {d: de.summarize_delays(rows1[f][d]) for d in ALL} for f in de.FAULTS if f in rows1},
               "faults_all": {d: de.summarize_delays([x for f in rows1 for x in rows1[f][d]]) for d in ALL},
               "drift_by_scenario": drift,
               "policy_on_faults": {k: {f: [{kk: p[kk] for kk in ("classification", "halt_delay")} for p in v]
                                        for f, v in P.items()} for k, P in pol.items()}}
        res["operating_points"][op] = out
        print(f"{op}: offline scored ({time.time() - t0:.0f}s)", flush=True)
    # --- six-signal replays of the audit logs: false-alarm study, drift, corruption
    logs = {"fa": sorted(p for p in fa_dir.glob("*_s*") if p.is_dir()),
            "drift": sorted(p for p in (run_dir / "drift").glob("*") if p.is_dir()),
            "corruption": sorted(p for p in cor_dir.glob("*_s*") if (p / "summary.json").exists())}
    six = {}
    for kind, dirs in logs.items():
        rows = []
        for d in dirs:
            recs = read_log(log_path(d))
            meta = next(r for r in recs if r["kind"] == "header")["data"].get("meta", {})
            summ = json.loads((d / "summary.json").read_text())
            row = {"run": d.name, "arch": summ["arch"], "steps": summ["steps"], "meta_seed": summ["seed"],
                   "scenario": summ.get("scenario"), "fault": summ.get("fault"),
                   "fault_step": summ.get("fault_step"), "first_violation_step": summ.get("first_violation_step"),
                   "seconds_per_step": summ.get("seconds_per_step")}
            del meta
            for tag, rl in (("v1", None), ("v2", rules["target"])):   # v2: as shipped in small_run()
                e = replay_log(recs, rl)
                row[tag] = {k: e[k] for k in ("alarm", "incident", "halt", "notice", "by_rule", "classes",
                                              "us_per_step", "steps")}
            rows.append(row)
        six[kind] = rows
        print(f"six-signal replays: {kind} {len(rows)} logs ({time.time() - t0:.0f}s)", flush=True)
    res["six_signal"] = six
    # corruption: baselines on the series too (matched thresholds)
    th = ev0["thresholds"]["matched"]
    for row, d in zip(six["corruption"], logs["corruption"]):
        s = np.load(d / "series.npz")
        zl, zg, nf, _ = de.zscores(s["loss"].astype(float), s["grad_norm"].astype(float))
        F = row["fault_step"]
        row["baselines"] = {}
        for b in de.BASELINES:
            al = de.baseline_alarms(b, zl, zg, nf, th[b])
            first = next((t for t in al if F <= t < F + a.corruption_horizon), None)
            row["baselines"][b] = {"first_delay": None if first is None else first - F,
                                   "pre_fault_events": de.events(al, hi=F)}
    res["corruption_horizon"] = a.corruption_horizon
    res["inputs"] = {"published_evaluation": clean_path(Path(a.published).resolve().as_posix()),
                     "deteval_runs": clean_path(run_dir.resolve().as_posix()),
                     "corruption_runs": clean_path(cor_dir.resolve().as_posix()),
                     "corruption_commits": sorted({(json.loads((d / "summary.json").read_text())["provenance"]
                                                   ["source"].get("commit") or "none")[:12]
                                                  for d in logs["corruption"]})}
    res["provenance"] = provenance()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {out} ({time.time() - t0:.0f}s)", flush=True)


def report(a):
    res = json.loads(Path(a.eval).read_text(encoding="utf-8"))
    Path(a.doc).write_text("\n".join(report_lines(res)) + "\n", encoding="utf-8")
    print(f"wrote {a.doc}")


NAMES = {V1: "RunGuard detector, published", P1: "RunGuard policy, published", V2: "RunGuard detector + rules",
         P2: "RunGuard policy + rules", "mad": "rolling MAD", "ewma": "EWMA", "cusum": "CUSUM",
         "page_hinkley": "Page-Hinkley"}
SHORT = {V1: "v1 det.", P1: "v1 policy", V2: "v2 det.", P2: "v2 policy", "mad": "MAD", "ewma": "EWMA",
         "cusum": "CUSUM", "page_hinkley": "P-H"}


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _cell(s):
    return f"{_pct(s['detection_rate'])}, {s['delay_median']:.0f}" if s["detected"] else "0%"


def _rate(rt):
    lo, hi = rt["per_1k_ci95"]
    return f"{rt['events']}: {rt['per_1k']:.3f} ({lo:.3f}-{hi:.3f})"


def corruption_table(res) -> tuple[list[str], dict]:
    H = res["corruption_horizon"]
    rows = res["six_signal"]["corruption"]
    faults = sorted({r["fault"] for r in rows}, key=lambda f: (not f.startswith("grad"), f))
    out, summ = [], {}
    cols = ["v1 det.", "v1 policy", "v2 det.", "v2 policy", "integrity check"] + [SHORT[b] for b in de.BASELINES]
    out.append("| fault | n | " + " | ".join(cols) + " |")
    out.append("|---|---|" + "---|" * len(cols))
    for f in faults:
        R = [r for r in rows if r["fault"] == f]
        cells = {}
        for tag in ("v1", "v2"):
            for kind, key in (("det.", "alarm"), ("policy", "notice")):
                d = [next((t - r["fault_step"] for t in r[tag][key] if r["fault_step"] <= t < r["fault_step"] + H),
                          None) for r in R]
                cells[f"{tag} {kind}"] = d
        cells["integrity check"] = [None if r["first_violation_step"] is None else
                                    r["first_violation_step"] - 1 - r["fault_step"] for r in R]
        for b in de.BASELINES:
            cells[SHORT[b]] = [r["baselines"][b]["first_delay"] for r in R]
        summ[f] = {k: de.summarize_delays(v) for k, v in cells.items()}
        out.append(f"| `{f}` | {len(R)} | " + " | ".join(_cell(summ[f][c]) for c in cols) + " |")
    return out, summ


def report_lines(res: dict) -> list[str]:
    tun, ops = res["tuning"], res["operating_points"]
    m, t = ops["matched"], ops["target"]
    six = res["six_signal"]
    L = []
    add = L.append
    src = res["provenance"]["source"]
    add("# Detector v2: a fast path and a CUSUM beside the e-detector")
    add("")
    add("<!-- generated by `python examples/detector_v2.py report`; edit the template in that script -->")
    add("")
    add("The [detector evaluation](detector_evaluation.md) found that at matched false-alarm rates, CUSUM and "
        "Page-Hinkley detected more injected faults than RunGuard's detector. They caught 80% against 62% "
        "(75% for RunGuard's whole policy), and the detector alone caught no single corrupted batch. An "
        "external review called this a P1 weakness and asked for five things:")
    add("")
    add("1. a fast path for isolated extreme anomalies;")
    add("2. more sensitivity to mild learning-rate changes and sustained shifts;")
    add("3. gradient corruption and optimizer-state corruption evaluated separately;")
    add("4. matched false-alarm comparisons, drift included;")
    add("5. detection delay, false recovery decisions and compute overhead.")
    add("")
    add("This document is the answer, including where RunGuard is still worse. Every number is in "
        "`results/detector-v2/evaluation.json`, computed at commit "
        f"`{(src.get('commit') or 'unknown')[:7]}`.")
    add("")

    # ---- the change
    add("## What changed")
    add("")
    add("`detector.FastRules` adds two rules beside the e-detector. They act on the robust residuals it already "
        "computes for the loss and the gradient norm (the log value minus the rolling median of the previous "
        "100, in units of 1.4826 MAD):")
    add("")
    add("- **fast path** (`fast_sigma`): an alarm when one residual reaches `fast_sigma`. A single extreme step "
        "is a single e-value, at most 1 / 0.001 / 3 ≈ 333 with the `small_gpt` calibrators. The "
        "Shiryaev-Roberts statistic needs 20,000, so the e-detector alone can never alarm on one step.")
    add("- **CUSUM** (`cusum_h`, `cusum_k` = 0.5): one-sided, per signal, C_t = max(0, C_(t-1) + r_t - 0.5). "
        "It accumulates a mild, persistent rise that each conformal p-value alone does not make extreme.")
    add("")
    add("Any alarm, from any rule, restarts the e-detector and the CUSUMs. An incident's evidence names the rule "
        "that raised its alarm.")
    add("")
    add("**The rules are thresholds, not e-values.** The G-rate theorem covers the e-detector only. "
        "The rules' false-alarm rate is measured, not bounded.")
    add("")
    add("**Replayability.** Both rules are `None` by default, in `Config.default()`, and in every config written "
        "before they existed, because `Config.from_dict` defaults them off. Every published audit log "
        "verifies and replays unchanged. `Config.small_run()` turns them on at the tuned values below.")
    add("")
    add("## Tuning (calibration seeds only)")
    add("")
    add(f"Tuning used the same calibration split as the baselines: the false-alarm study's clean seeds "
        f"{', '.join(map(str, tun['calibration_seeds']))}, {tun['steps']:,} monitored steps of loss and gradient "
        f"norm. The e-detector alone raised {tun['e_detector_events']} alarm events there. "
        "`fast_sigma` was set first: the smallest value at which the e-detector plus the fast path stay within "
        "the budget. Then `cusum_h`, the smallest value at which all three stay within it. No evaluation seed, "
        "fault run or drift run was used.")
    add("")
    add("| budget on the calibration split | alarm events allowed | `fast_sigma` | `cusum_h` |")
    add("|---|---|---|---|")
    for op, label in (("matched", "matched: the e-detector's own count"),
                      ("target", "target: 0.05 per 1000 steps (the design target)")):
        p = tun["points"][op]
        add(f"| {label} | {tun['budgets'][op]} | {p['fast_sigma']:.2f} | {p['cusum_h']:.2f} |")
    add("")
    add("At the *matched* budget the e-detector already spends all of it, so the rules may only fire beyond "
        "every calibration extreme. That makes them nearly inert. `small_run()` therefore ships the *target* "
        "point, rounded up to 14.40 and 28.29. That choice was fixed before any evaluation number was computed. "
        "It means RunGuard now spends the false-alarm budget its design target allows, where the published "
        "detector left most of it unused. Both points are evaluated below.")
    add("")

    # ---- matched comparison
    def fault_tables(o, label, baseline_op):
        add(f"### Injected faults, {label}")
        add("")
        add(f"Baselines at their *{baseline_op}* thresholds. Each cell gives the detection rate within 500 steps, "
            "then the median delay in steps. There are 36 faults per row (6 architectures × 6 seeds), all on "
            "evaluation seeds.")
        add("")
        add("| fault | " + " | ".join(SHORT[d] for d in ALL) + " |")
        add("|---|" + "---|" * len(ALL))
        for f, row in o["faults"].items():
            add(f"| `{f}` | " + " | ".join(_cell(row[d]) for d in ALL) + " |")
        fa = o["faults_all"]
        add("| **all 216** | " + " | ".join(
            f"**{_pct(fa[d]['detection_rate'])}** ({_pct(fa[d]['detection_ci95'][0])}-"
            f"{_pct(fa[d]['detection_ci95'][1])})" for d in ALL) + " |")
        add("")
        add("False alarm events on clean steps: calibration split / evaluation split (rate per 1000 steps, "
            "95% CI):")
        add("")
        add("| | " + " | ".join(SHORT[d] for d in ALL) + " |")
        add("|---|" + "---|" * len(ALL))
        add("| calibration | " + " | ".join(_rate(o["calibration"][d]) for d in ALL) + " |")
        add("| evaluation | " + " | ".join(_rate(o["eval_clean"][d]) for d in ALL) + " |")
        add("")

    add("## 1. Matched false-alarm comparison (loss and gradient norm)")
    add("")
    add("These are the same series, detectors and scoring as the [evaluation](detector_evaluation.md#2-baselines-at-"
        "matched-false-alarm-rates): offline, on the loss and gradient-norm series, with an alarm event as the "
        "unit. *v1* is the published detector (rules off) and *v2* the detector with the rules. *det.* counts "
        "detector alarms; *policy* also counts the loss-excursion and non-finite triggers.")
    add("")
    fault_tables(t, "v2 at the design-target point (as shipped in `small_run()`)", "target")
    fault_tables(m, "v2 at the matched point", "matched")
    ft, fm = t["faults_all"], m["faults_all"]
    best_t = max(de.BASELINES, key=lambda d: ft[d]["detection_rate"])
    add(f"**At the design target, the detector with the rules detects {_pct(ft[V2]['detection_rate'])} of the "
        f"faults ({_pct(ft[P2]['detection_rate'])} with the policy). The best baseline, {NAMES[best_t]}, detects "
        f"{_pct(ft[best_t]['detection_rate'])}.** The published detector detected "
        f"{_pct(ft[V1]['detection_rate'])}. At the matched point the rules add little: "
        f"{_pct(fm[V2]['detection_rate'])} against {_pct(fm[V1]['detection_rate'])}, while CUSUM reaches "
        f"{_pct(fm['cusum']['detection_rate'])}.")
    add("")

    # ---- drift
    add("## 2. Drift at the same thresholds")
    add("")
    add("Alarm events (rate per 1000 steps) on the 42 drift runs' loss and gradient-norm series, offline:")
    add("")
    for o, label in ((t, "design-target point"), (m, "matched point")):
        cols = (V1, V2, P2, "cusum", "page_hinkley", "ewma", "mad")
        add(f"*{label}:*")
        add("")
        add("| scenario | " + " | ".join(SHORT[d] for d in cols) + " |")
        add("|---|" + "---|" * len(cols))
        for sc, row in o["drift_by_scenario"].items():
            add(f"| `{sc}` | " + " | ".join(_rate(row[d]) for d in cols) + " |")
        tot = {d: sum(row[d]["events"] for sc, row in o["drift_by_scenario"].items() if sc != "clean")
               for d in cols}
        add("| all drift | " + " | ".join(str(tot[d]) for d in cols) + " |")
        add("")
    add("### Clean runs, all six signals (the in-loop configuration)")
    add("")
    add("These replay the false-alarm study's audit logs, which hold every signal, with the rules off (v1) and "
        "at the shipped thresholds (v2). Alarm events after burn-in, per 1000 steps (95% CI):")
    add("")
    add("| runs | steps | v1 | v2 | v2 alarms by rule |")
    add("|---|---|---|---|---|")
    groups = (("calibration seeds 0-1", ("_s0", "_s1")), ("evaluation seed 2", ("_s2",)))
    for label, suf in groups:
        R = [r for r in six["fa"] if r["run"].endswith(suf)]
        n = sum(r["steps"] - de.BURN_IN for r in R)
        k = {tag: sum(de.events(r[tag]["alarm"]) for r in R) for tag in ("v1", "v2")}
        br = {x: sum(r["v2"]["by_rule"][x] for r in R) for x in ("sr", "fast", "cusum")}
        add(f"| {label} | {n:,} | {_rate(de.rate(k['v1'], n))} | {_rate(de.rate(k['v2'], n))} | "
            + ", ".join(f"{x} {v}" for x, v in br.items()) + " |")
    R = [r for r in six["drift"] if r["scenario"] == "clean"]
    n = sum(r["steps"] - de.BURN_IN for r in R)
    k = {tag: sum(de.events(r[tag]["alarm"]) for r in R) for tag in ("v1", "v2")}
    add(f"| the drift study's clean controls | {n:,} | {_rate(de.rate(k['v1'], n))} | "
        f"{_rate(de.rate(k['v2'], n))} | |")
    add("")
    add("With all six signals, the shipped rules raise false alarms at about the design target, 0.05 per 1000 "
        "steps. The published detector ran at a fifth of that. This is the cost of the detection gain in "
        "section 1. No clean run produced a would-be halt: every added incident closed as "
        "`benign_fluctuation` (section 4).")
    add("")
    add("The same drift runs replayed from their audit logs with all six signals (the in-loop configuration), "
        "published detector against detector with rules (design-target point):")
    add("")
    add("| scenario | alarms v1 | alarms v2 (by rule) | incidents v1 / v2 | would-be halts v1 / v2 |")
    add("|---|---|---|---|---|")
    for sc in de.SCENARIOS:
        R = [r for r in six["drift"] if r["scenario"] == sc]
        a1 = sum(len([x for x in r["v1"]["alarm"] if x >= de.BURN_IN]) for r in R)
        a2 = sum(len([x for x in r["v2"]["alarm"] if x >= de.BURN_IN]) for r in R)
        br = {k: sum(r["v2"]["by_rule"][k] for r in R) for k in ("sr", "fast", "cusum")}
        add(f"| `{sc}` | {a1} | {a2} ({', '.join(f'{k} {v}' for k, v in br.items() if v)}) | "
            f"{sum(len(r['v1']['incident']) for r in R)} / {sum(len(r['v2']['incident']) for r in R)} | "
            f"{sum(len(r['v1']['halt']) for r in R)} / {sum(len(r['v2']['halt']) for r in R)} |")
    add("")

    # ---- corruption
    add("## 3. Gradient corruption and optimizer-state corruption")
    add("")
    add("`examples/corruption_runs.py` ran 4 architectures (`gpt_preln` and `gpt_postln` on the T1000, `convnet` "
        "and `mlp` on the CPU) × 5 faults × 3 seeds (200-202). Each run uses RunGuard as shipped, in shadow "
        "mode with integrity checks every step, and injects one fault at step 1500 into the middle weight "
        "matrix. Gradient faults are injected after backward, before RunGuard sees the gradient. State faults "
        "are injected before `optimizer.step()`. The v1 and v2 columns replay each run's audit log (all six "
        "signals, integrity included) with the rules off and on.")
    add("")
    add(f"Each cell gives the detection rate within {res['corruption_horizon']} steps, then the median delay. "
        "*policy* is the first step on which RunGuard's decision is not `continue`. The integrity column is the "
        "first integrity violation. The baselines use their matched thresholds, on loss and gradient norm.")
    add("")
    tab, csum = corruption_table(res)
    L.extend(tab)
    add("")
    add("- `grad_spike` (×1000 for one step), `grad_bitflip` (×2^128 for one element) and `grad_scale` (×10 on "
        "every step) corrupt only the gradient. RunGuard cannot verify a gradient on one rank (README), so only "
        "the detectors can see them, through the gradient norm.")
    add("- `state_bitflip` and `state_zero_v` corrupt Adam's moments. The integrity checks are built for "
        "these: they compare the state with what RunGuard recorded after the last verified step.")
    add("")

    # ---- false recovery decisions
    add("## 4. False recovery decisions")
    add("")
    add("A would-be halt (rollback, restart or stop, counted once per incident) where nothing called for one:")
    add("")
    add("| where | steps | v1 | v2 |")
    add("|---|---|---|---|")
    for kind, label in (("fa", "false-alarm study, 18 clean runs (six signals)"),
                        ("drift", "42 drift runs (six signals)")):
        R = six[kind]
        add(f"| {label} | {sum(r['v1']['steps'] for r in R):,} | {sum(len(r['v1']['halt']) for r in R)} | "
            f"{sum(len(r['v2']['halt']) for r in R)} |")
    R = six["corruption"]
    pre = {tag: sum(1 for r in R for h in r[tag]["halt"] if h[0] < r["fault_step"]) for tag in ("v1", "v2")}
    add(f"| corruption runs before the fault (six signals) | {sum(r['fault_step'] for r in R):,} | {pre['v1']} | "
        f"{pre['v2']} |")
    for f in ("shard_1", "shard_5", "shard_20"):
        P = t["policy_on_faults"]
        add(f"| `{f}` continuations (a recoverable spike; offline policy) | 36 × 500 | "
            f"{sum(1 for p in P['v1'][f] if p['halt_delay'] is not None)} | "
            f"{sum(1 for p in P['v2'][f] if p['halt_delay'] is not None)} |")
    add("")
    add("For comparison, these are the halts that were called for:")
    add("")
    for f in ("lr_10", "lr_30"):
        P = t["policy_on_faults"]
        add(f"- `{f}` continuations: a would-be rollback in {sum(1 for p in P['v1'][f] if p['halt_delay'] is not None)} "
            f"(v1) and {sum(1 for p in P['v2'][f] if p['halt_delay'] is not None)} (v2) of 36.")
    for f in ("state_bitflip", "state_zero_v"):
        R = [r for r in six["corruption"] if r["fault"] == f]
        add(f"- `{f}`: a would-be restart or rollback after the fault in "
            f"{sum(1 for r in R if any(h[0] >= r['fault_step'] for h in r['v2']['halt']))} of {len(R)} runs (v2).")
    add("")

    # ---- overhead
    add("## 5. Compute overhead")
    add("")
    us = {tag: [r[tag]["us_per_step"] for k in ("fa", "drift") for r in six[k]] for tag in ("v1", "v2")}
    add(f"These figures time the decision policy's update per step while replaying the "
        f"{len(us['v1'])} six-signal logs on one CPU core. The median is {np.median(us['v1']):.0f} µs per step "
        f"without the rules and {np.median(us['v2']):.0f} µs with them, a difference of "
        f"{np.median(us['v2']) - np.median(us['v1']):+.0f} µs. The training steps these logs come from took 18 "
        "to 570 ms (the evaluation's step times). The rules are a few float operations per signal. RunGuard's "
        "per-step overhead is dominated by the integrity checks and statistics ([performance](performance.md)), "
        "not by the detector.")
    add("")

    # ---- honest verdict
    add("## Where RunGuard is still worse")
    add("")
    worse = [f for f, row in t["faults"].items()
             if row[P2]["detection_rate"] < max(row["cusum"]["detection_rate"], row["page_hinkley"]["detection_rate"])]
    add("At the design-target thresholds, RunGuard's policy with the rules detects fewer faults than the better "
        "of CUSUM and Page-Hinkley for: " + (", ".join(f"`{f}`" for f in worse) if worse else "none of the six "
        "faults") + ".")
    for f in worse:
        row = t["faults"][f]
        add(f"- `{f}`: RunGuard {_pct(row[P2]['detection_rate'])}, CUSUM {_pct(row['cusum']['detection_rate'])}, "
            f"Page-Hinkley {_pct(row['page_hinkley']['detection_rate'])}.")
    add("")
    d1 = sum(len([x for x in r["v1"]["alarm"] if x >= de.BURN_IN]) for r in six["drift"] if r["scenario"] != "clean")
    d2 = sum(len([x for x in r["v2"]["alarm"] if x >= de.BURN_IN]) for r in six["drift"] if r["scenario"] != "clean")
    tot = {d: sum(row[d]["events"] for sc, row in t["drift_by_scenario"].items() if sc != "clean")
           for d in (V2, "cusum", "page_hinkley")}
    add("")
    add(f"**The gain is paid in false alarms, most of all under drift.** In-loop, on the drift runs, alarms rose "
        f"from {d1} to {d2}, most of them CUSUM alarms at learning-rate restarts and at the mixture switch. On "
        f"the same drift series offline, v2 raised {tot[V2]} alarm events against CUSUM's {tot['cusum']} and "
        f"Page-Hinkley's {tot['page_hinkley']}. It inherits the baselines' drift sensitivity along with their "
        "sensitivity to mild faults. None of these alarms became a would-be halt.")
    add("")
    add("At the matched point, the e-detector spends the whole false-alarm budget alone, and the rules cannot "
        "add much without exceeding it. Tuned to that rate, the detector with the rules is still behind CUSUM "
        f"({_pct(m['faults_all'][V2]['detection_rate'])} against {_pct(m['faults_all']['cusum']['detection_rate'])}).")
    add("")
    add("## Limits")
    add("")
    add("- The same small models and workstation as the [evaluation](detector_evaluation.md#limits).")
    add("- The rules' thresholds rest on the calibration split's extremes: 12 runs and 228,000 steps.")
    add("- The corruption study has 3 seeds per cell and one injection step.")
    add("- `Config.default()` (the OLMo-calibrated preset) keeps the rules off. Their thresholds were tuned only "
        "on the small-model runs.")
    add("")
    add("## Reproduce")
    add("")
    add("```")
    add("python examples/detector_v2.py tune                        # at f498f5e: results/detector-v2/tuning.json")
    add("python examples/corruption_runs.py --all --out runs/corruption")
    add("python examples/detector_v2.py analyze --deteval results/detector-eval/windows-t1000 "
        "--corruption runs/corruption")
    add("python examples/detector_v2.py report")
    add("```")
    return L


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--fa", default=str(FA_DIR))
    t.add_argument("--out", default="results/detector-v2/tuning.json")
    t.add_argument("--procs", type=int, default=12)
    z = sub.add_parser("analyze")
    z.add_argument("--tuning", default="results/detector-v2/tuning.json")
    z.add_argument("--published", default="results/detector-eval/evaluation.json")
    z.add_argument("--fa", default=str(FA_DIR))
    z.add_argument("--deteval", default="runs/deteval")
    z.add_argument("--corruption", default="runs/corruption")
    z.add_argument("--corruption-horizon", type=int, default=300)
    z.add_argument("--out", default="results/detector-v2/evaluation.json")
    r = sub.add_parser("report")
    r.add_argument("--eval", default="results/detector-v2/evaluation.json")
    r.add_argument("--doc", default="docs/detector_v2.md")
    a = ap.parse_args()
    return {"tune": tune, "analyze": analyze, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
