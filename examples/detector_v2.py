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
            for tag, rl in (("v1", None), ("v2", rules["matched"])):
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


def report_lines(res: dict) -> list[str]:
    return ["# Detector v2", "", "(template pending)"]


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
