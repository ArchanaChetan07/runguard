"""Detector evaluation: drift, simple baselines at matched false-alarm rates, rates per hour.

    python examples/detector_eval.py runs --out runs/deteval            # train every run (hours)
    python examples/detector_eval.py analyze --runs runs/deteval \\
        --fa results/v0.1.0/windows-t1000/fa --out results/detector-eval/evaluation.json
    python examples/detector_eval.py report --eval results/detector-eval/evaluation.json \\
        --doc docs/detector_evaluation.md

`runs` starts every run of examples/detector_runs.py (drift scenarios with
RunGuard in shadow mode; fault-injection series) and skips the ones whose
summary.json exists. `analyze` reads them and the per-step series of the
published false-alarm study and writes the evaluation JSON; `report` renders
docs/detector_evaluation.md from that JSON. Everything `analyze` computes is
deterministic.

Detectors compared offline, on the same two series (training loss and
pre-clipping gradient norm), all silent before step BURN_IN:

  runguard_detector  RunGuard's e-detector (Config.small_run(): conformal p-values,
                     the small_gpt tail calibrators, mixture Shiryaev-Roberts,
                     threshold alarm_window / alarm_alpha = 20,000), fed only the
                     loss and the gradient norm. Not tuned
  runguard_policy    RunGuard's whole decision logic (policy.Monitor, small_run()) on
                     the same two series: an incident opens on a detector alarm, a
                     loss excursion (8 sigma and 5% above the rolling median) or a
                     non-finite value. Not tuned
  mad                rolling median / MAD threshold: z_t >= h
  ewma               EWMA control chart of z_t, lambda = 0.2, in units of its
                     stationary standard deviation: S_t / sqrt(lambda / (2 - lambda)) >= h
  cusum              one-sided CUSUM, C_t = max(0, C_{t-1} + z_t - 0.5) >= h
  page_hinkley       Page-Hinkley: m_t = sum (z_i - mean_i - 0.5), alarm when
                     m_t - min_{i<=t} m_i >= h; the mean runs since the last reset

z_t is RunGuard's own causal robust residual of the log value (median and 1.4826 MAD
of the previous 100 values, `detector.RobustResidual`), so every detector sees
the same detrended input; the baselines differ from RunGuard only in the
sequential statistic. A baseline evaluates each signal and alarms when either
exceeds h; after an alarm its statistics restart (as RunGuard's does). Every
detector alarms on a non-finite loss or gradient norm. Alarms less than
MERGE steps after an event's first alarm belong to that alarm event.

Only h is tuned, on the calibration split (the false-alarm study's runs with
seeds 0 and 1, CPU), to two operating points:

  matched  the largest number of alarm events at most RunGuard's detector's own
           number on the calibration split (the smallest h that achieves it)
  target   at most the design target, alarm_alpha / alarm_window = 0.05 per 1000 steps

Everything else is the evaluation split, never used for tuning: the study's
seed-2 runs (CUDA), the fault-injection runs (new seeds) and the drift runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
from _provenance import clean_path, provenance  # noqa: E402
from detector_runs import FAULTS, SCENARIOS, is_text  # noqa: E402
from fa_summary import clopper, garwood  # noqa: E402
from runguard.config import Config  # noqa: E402
from runguard.detector import RobustResidual  # noqa: E402
from runguard.policy import HALT, Monitor, StepInput  # noqa: E402

ARCH_ORDER = ("gpt_preln", "gpt_postln", "gpt_adam999", "lstm", "convnet", "mlp")
CUDA_ARCHS = ("gpt_preln", "gpt_postln")      # the rest run on the CPU (`runs` only; recorded per run)
DRIFT_SEED, DRIFT_STEPS = 0, 10_000
FAULT_SEEDS = tuple(range(100, 106))
HORIZON = 500
CAL_SEEDS, EVAL_FA_SEEDS = (0, 1), (2,)
BURN_IN = 1000           # Config.small_run().burn_in
MERGE = 100              # small_run's watch_steps: alarms closer than this are one event
BASELINES = ("mad", "ewma", "cusum", "page_hinkley")
DETECTORS = ("runguard_detector", "runguard_policy") + BASELINES
EWMA_LAMBDA, CUSUM_K, PH_DELTA = 0.2, 0.5, 0.5
TARGET_PER_1K = 0.05     # alarm_alpha / alarm_window
STEP_TIMES = (0.1, 1.0, 10.0)


# --------------------------------------------------------------------------- runs
def plan() -> list[dict]:
    jobs = []
    for arch in ARCH_ORDER:
        for sc in SCENARIOS:
            jobs.append({"kind": "drift", "arch": arch, "scenario": sc, "seed": DRIFT_SEED,
                         "name": f"{arch}_{sc}_s{DRIFT_SEED}"})
        for seed in FAULT_SEEDS:
            jobs.append({"kind": "faults", "arch": arch, "seed": seed, "name": f"{arch}_s{seed}"})
    # longest first: text models, drift before faults
    return sorted(jobs, key=lambda j: (not is_text(j["arch"]), j["kind"] != "drift"))


def runs(a):
    import torch
    out = Path(a.out)
    pools = {"cpu": a.cpu_jobs, "cuda": a.cuda_jobs if torch.cuda.is_available() else 0}
    todo = []
    for j in plan():
        j["device"] = "cuda" if j["arch"] in CUDA_ARCHS and pools["cuda"] else "cpu"
        if not (out / j["kind"] / j["name"] / "summary.json").exists():
            todo.append(j)
    print(f"{len(todo)} runs to do", flush=True)
    running: list[tuple[dict, subprocess.Popen, object]] = []
    (out / "logs").mkdir(parents=True, exist_ok=True)
    failed = []
    while todo or running:
        for j, p, f in list(running):
            if p.poll() is not None:
                f.close()
                running.remove((j, p, f))
                print(f"{time.strftime('%H:%M:%S')} done {j['kind']} {j['name']} ({j['device']}): exit {p.returncode}",
                      flush=True)
                if p.returncode:
                    failed.append(j["name"])
        for dev in ("cuda", "cpu"):
            while sum(1 for j, _, _ in running if j["device"] == dev) < pools[dev]:
                nxt = next((j for j in todo if j["device"] == dev), None)
                if nxt is None:
                    break
                todo.remove(nxt)
                cmd = [sys.executable, str(ROOT / "examples" / "detector_runs.py"), nxt["kind"], "--arch", nxt["arch"],
                       "--seed", str(nxt["seed"]), "--device", dev, "--threads", str(a.threads),
                       "--out", str(out / nxt["kind"])]
                if nxt["kind"] == "drift":
                    cmd += ["--scenario", nxt["scenario"], "--steps", str(DRIFT_STEPS)]
                else:
                    cmd += ["--horizon", str(HORIZON)]
                if a.corpus:
                    cmd += ["--corpus", a.corpus]
                f = open(out / "logs" / f"{nxt['kind']}_{nxt['name']}.log", "w")
                p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
                running.append((nxt, p, f))
                print(f"{time.strftime('%H:%M:%S')} start {nxt['kind']} {nxt['name']} on {dev}", flush=True)
        time.sleep(2)
    print("failed: " + (", ".join(failed) if failed else "none"), flush=True)
    return 1 if failed else 0


# --------------------------------------------------------------------------- detectors
def zscores(loss, gnorm, state=None):
    """RunGuard's causal robust residuals of log loss and log gradient norm (NaN where not yet
    defined or where the value is non-finite), and whether each step was non-finite. `state`
    continues from where an earlier call stopped (a fork)."""
    rl, rg = state or (RobustResidual(100), RobustResidual(100))
    n = len(loss)
    zl, zg = np.full(n, np.nan), np.full(n, np.nan)
    nf = ~(np.isfinite(loss) & np.isfinite(gnorm))
    for i in range(n):
        if math.isfinite(loss[i]):
            zl[i] = rl.update(math.log(max(float(loss[i]), 1e-30)))
        if math.isfinite(gnorm[i]):
            zg[i] = rg.update(math.log(max(float(gnorm[i]), 1e-30)))
    return zl, zg, nf, (rl, rg)


def baseline_alarms(kind: str, zl, zg, nf, h: float, start: int = 0) -> list[int]:
    """Steps (start + index) at which a baseline alarms. Silent before BURN_IN; statistics start there."""
    sd = math.sqrt(EWMA_LAMBDA / (2 - EWMA_LAMBDA))
    out = []
    s = [0.0, 0.0]                      # EWMA / CUSUM statistic, or PH cumulative sum m
    mn = [0.0, 0.0]                     # PH: min of m
    mean = [0.0, 0.0]                   # PH: running mean since reset
    cnt = [0, 0]
    zs = (zl, zg)
    for i in range(len(zl)):
        t = start + i
        if t < BURN_IN:
            continue
        if nf[i]:
            out.append(t)
            s, mn, mean, cnt = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0, 0]
            continue
        stat = -math.inf
        for k in (0, 1):
            z = zs[k][i]
            if z != z:                  # NaN: residual not yet defined
                continue
            if kind == "mad":
                v = z
            elif kind == "ewma":
                s[k] = EWMA_LAMBDA * z + (1 - EWMA_LAMBDA) * s[k]
                v = s[k] / sd
            elif kind == "cusum":
                s[k] = max(0.0, s[k] + z - CUSUM_K)
                v = s[k]
            elif kind == "page_hinkley":
                cnt[k] += 1
                mean[k] += (z - mean[k]) / cnt[k]
                s[k] += z - mean[k] - PH_DELTA
                mn[k] = min(mn[k], s[k])
                v = s[k] - mn[k]
            else:
                raise ValueError(kind)
            stat = max(stat, v)
        if stat >= h:
            out.append(t)
            s, mn, mean, cnt = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0, 0]
    return out


MONITOR_KW: dict = {}    # Config overrides for the replays (examples/detector_v2.py sets the residual rules)


def new_monitor() -> Monitor:
    """small_run() as evaluated in docs/detector_evaluation.md: shadow mode, seed 0, burn-in 1000,
    threshold 20,000, and the residual rules (FastRules) off unless MONITOR_KW sets them."""
    cfg = Config.small_run(**{"fast_sigma": None, "cusum_h": None, "lr_hold": None, **MONITOR_KW})
    assert cfg.burn_in == BURN_IN
    return Monitor(cfg)


def replay(loss, gnorm, mon: Monitor | None = None, start: int = 0) -> tuple[dict, Monitor]:
    """Drive RunGuard's Monitor with the two series. Returns per-step events: detector alarms,
    policy triggers (alarm, loss excursion or non-finite), incidents opened, halting decisions."""
    mon = mon or new_monitor()
    pc = mon.pc
    ev = {"alarm": [], "trigger": [], "incident": [], "halt": []}
    for i in range(len(loss)):
        t = start + i
        l, g = float(loss[i]), float(gnorm[i])
        fin_l, fin_g = math.isfinite(l), math.isfinite(g)
        base = mon.base.stats()
        exc = fin_l and base is not None and l - base[0] > max(pc.spike_sigma * base[1], pc.spike_rel * abs(base[0]))
        n_inc, n_al = len(mon.incidents), mon.detector.n_alarms
        d = mon.update(StepInput(t, l, stats={"gnorm": g} if fin_g else {}, grad_finite=fin_g))
        alarm = mon.detector.n_alarms > n_al
        if alarm or not (fin_l and fin_g):
            ev["alarm"].append(t)     # non-finite counts as an alarm for every detector
        if alarm or exc or not (fin_l and fin_g):
            ev["trigger"].append(t)
        if len(mon.incidents) > n_inc:
            ev["incident"].append(t)
        if d.action in HALT:
            ev["halt"].append((t, d.incident, d.action, d.classification))
    return ev, mon


def events(alarms: list[int], lo: int = BURN_IN, hi: int | None = None) -> int:
    """Alarm events in [lo, hi): an alarm less than MERGE steps after the first alarm of the current event
    belongs to that event. (Measured from the event's first alarm, not the previous alarm: chaining would
    let a detector that alarms on every step count one event per run.)"""
    n, first = 0, None
    for t in alarms:
        if t < lo or (hi is not None and t >= hi):
            continue
        if first is None or t - first >= MERGE:
            n += 1
            first = t
    return n


# --------------------------------------------------------------------------- data
class Series:
    """One monitored series: (loss, gnorm) arrays, or a fault run (trunk + one continuation per segment)."""

    def __init__(self, name, loss, gnorm, meta):
        self.name, self.loss, self.gnorm, self.meta = name, loss, gnorm, meta


def load_fa(fa_dir: Path, seeds) -> list[Series]:
    out = []
    for arch in ARCH_ORDER:
        for seed in seeds:
            d = fa_dir / f"{arch}_s{seed}"
            s = np.load(d / "series.npz")
            r = json.loads((d / "summary.json").read_text())
            out.append(Series(d.name, s["loss"].astype(float), s["grad_norm"].astype(float),
                              {"arch": arch, "seed": seed, "device": r.get("device"), "steps": r["steps"],
                               "inloop_alarms": r["alarms"], "inloop_incidents": len(r["incidents"])}))
    return out


def load_runs(run_dir: Path, kind: str) -> list[dict]:
    out = []
    for f in sorted((run_dir / kind).glob("*/summary.json")):
        r = json.loads(f.read_text())
        r["series"] = dict(np.load(f.parent / "series.npz"))
        r["dir"] = f.parent
        out.append(r)
    return out


# --------------------------------------------------------------------------- scoring
class Scorer:
    """Caches each series' residuals and RunGuard replay, then scores any baseline threshold."""

    def __init__(self, series: list[Series]):
        self.items = []
        for s in series:
            zl, zg, nf, _ = zscores(s.loss, s.gnorm)
            ev, _ = replay(s.loss, s.gnorm)
            self.items.append((s, zl, zg, nf, ev))
        self.steps = sum(max(0, len(s.loss) - BURN_IN) for s in series)

    def count(self, det: str, h: float | None = None) -> int:
        n = 0
        for s, zl, zg, nf, ev in self.items:
            if det == "runguard_detector":
                n += events(ev["alarm"])
            elif det == "runguard_policy":
                n += sum(1 for t in ev["incident"] if t >= BURN_IN)
            else:
                n += events(baseline_alarms(det, zl, zg, nf, h))
        return n


def tune(sc: Scorer, det: str, target: int) -> float:
    """Smallest h (to 1e-4 relative) with at most `target` alarm events on the calibration split."""
    lo, hi = 0.0, 1.0
    while sc.count(det, hi) > target:
        lo, hi = hi, hi * 2
        if hi > 1e7:
            raise RuntimeError(f"{det}: no threshold reaches {target} events")
    while hi - lo > 1e-4 * hi:
        mid = (lo + hi) / 2
        if sc.count(det, mid) > target:
            lo = mid
        else:
            hi = mid
    return hi


def rate(k: int, steps: int) -> dict:
    if not steps:
        return {"events": k, "steps": 0, "per_1k": None, "per_1k_ci95": [None, None], "per_1m": None,
                "per_1m_ci95": [None, None], "per_hour": None}
    lo, hi = garwood(k, steps)
    return {"events": k, "steps": steps, "per_1k": 1000 * k / steps if steps else None, "per_1k_ci95": [lo, hi],
            "per_1m": 1e6 * k / steps if steps else None, "per_1m_ci95": [lo * 1000, hi * 1000],
            "per_hour": {str(st): 3600 / st * k / steps for st in STEP_TIMES} if steps else None}


def prepare_faults(fr: list[dict]) -> list[dict]:
    """Residuals and RunGuard replays of every fault run: the trunk once, each continuation from a copy
    of the state at the fork. Independent of the baselines' thresholds."""
    out = []
    for r in fr:
        S, F = r["series"], r["fork"]
        tl, tg = S["trunk_loss"].astype(float), S["trunk_grad_norm"].astype(float)
        zl0, zg0, nf0, zstate = zscores(tl, tg)
        ev0, mon0 = replay(tl, tg)
        segs = {}
        for seg in ("clean",) + tuple(r["faults"]):
            sl, sg = S[f"{seg}_loss"].astype(float), S[f"{seg}_grad_norm"].astype(float)
            zl1, zg1, nf1, _ = zscores(sl, sg, copy.deepcopy(zstate))
            ev1, mon1 = replay(sl, sg, copy.deepcopy(mon0), start=F)
            clean_l = S["clean_loss"].astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = sl / clean_l
            excess = float(np.nanmax(np.where(np.isfinite(ratio), ratio, np.inf))) - 1 if seg != "clean" else 0.0
            inc = next((i for i in mon1.incidents if F <= i.opened_step < F + r["horizon"]), None)
            halt = next((h for h in ev1["halt"] if F <= h[0] < F + r["horizon"]), None)
            segs[seg] = {"z": (np.concatenate([zl0, zl1]), np.concatenate([zg0, zg1]), np.concatenate([nf0, nf1])),
                         "alarm": ev0["alarm"] + ev1["alarm"], "trigger": ev0["trigger"] + ev1["trigger"],
                         "incident": ev0["incident"] + ev1["incident"],
                         "policy": {"open_at_fork": mon0.open is not None, "loss_excess": excess,
                                    "nonfinite": int(nf1.sum()),
                                    "classification": None if inc is None else inc.classification,
                                    "halt_delay": None if halt is None else halt[0] - F,
                                    "halt_classification": None if halt is None else halt[3]}}
        out.append({"name": r["dir"].name, "arch": r["arch"], "seed": r["seed"], "fork": F, "horizon": r["horizon"],
                    "faults": list(r["faults"]), "segs": segs})
    return out


def fault_scores(prep: list[dict], th: dict) -> tuple[dict, dict]:
    """Detection on the fault runs, and false alarms on their clean parts (the trunk after burn-in and the
    clean continuation). th: detector -> h (None for RunGuard's two)."""
    det_rows = defaultdict(lambda: defaultdict(list))     # fault -> detector -> [delay or None]
    policy = defaultdict(list)
    clean = defaultdict(int)
    clean_steps = 0
    for r in prep:
        F, H = r["fork"], r["horizon"]
        for seg, x in r["segs"].items():
            alarms = {"runguard_detector": x["alarm"], "runguard_policy": x["trigger"]}
            for d in BASELINES:
                alarms[d] = baseline_alarms(d, *x["z"], th[d])
            if seg == "clean":
                clean_steps += (F - BURN_IN) + H
                for d in DETECTORS:
                    clean[d] += (sum(1 for t in x["incident"] if t >= BURN_IN) if d == "runguard_policy"
                                 else events(alarms[d]))
                continue
            for d in DETECTORS:
                first = next((t for t in alarms[d] if F <= t < F + H), None)
                det_rows[seg][d].append(None if first is None else first - F)
            policy[seg].append({"run": r["name"], **x["policy"]})
    return det_rows, {"clean_events": dict(clean), "clean_steps": clean_steps, "policy": dict(policy)}


def summarize_delays(v: list) -> dict:
    hit = [x for x in v if x is not None]
    lo, hi = clopper(len(hit), len(v))
    return {"n": len(v), "detected": len(hit), "detection_rate": len(hit) / len(v), "detection_ci95": [lo, hi],
            "miss_rate": 1 - len(hit) / len(v), "delay_median": float(np.median(hit)) if hit else None,
            "delay_p90": float(np.percentile(hit, 90)) if hit else None,
            "delay_mean": float(np.mean(hit)) if hit else None}


def prepare_drift(dr: list[dict]) -> list[dict]:
    out = []
    for r in dr:
        S = r["series"]
        loss, gn = S["loss"].astype(float), S["grad_norm"].astype(float)
        zl, zg, nf, _ = zscores(loss, gn)
        ev, _ = replay(loss, gn)
        inc = r["incidents"]
        out.append({"z": (zl, zg, nf), "ev": ev, "row": {
            "arch": r["arch"], "scenario": r["scenario"], "seed": r["seed"], "device": r["device"],
            "monitored_steps": r["steps"] - r["burn_in"], "seconds_per_step": r["seconds_per_step"],
            "inloop_alarms": r["alarms"], "inloop_incidents": len([i for i in inc if i[1] >= r["burn_in"]]),
            "inloop_incidents_all": len(inc), "inloop_incident_detail": inc,
            "inloop_would_halt": len(r["would_halt"]), "inloop_would_halt_detail": r["would_halt"],
            "integrity_violations": r["integrity_violations"],
            "offline_policy_halts": len({h[1] for h in ev["halt"]})}})
    return out


def drift_scores(prep: list[dict], th: dict) -> list[dict]:
    rows = []
    for x in prep:
        off = {"runguard_detector": events(x["ev"]["alarm"]),
               "runguard_policy": sum(1 for t in x["ev"]["incident"] if t >= BURN_IN)}
        for d in BASELINES:
            off[d] = events(baseline_alarms(d, *x["z"], th[d]))
        rows.append(x["row"] | {"offline": off})
    return rows


# --------------------------------------------------------------------------- report
def fmt_rate(rt: dict, per: str = "per_1k") -> str:
    lo, hi = rt[f"{per}_ci95"]
    nd = 3 if per == "per_1k" else 0
    return f"{rt[per]:.{nd}f} ({lo:.{nd}f}-{hi:.{nd}f})"


def analyze(a):
    t0 = time.time()
    fa_dir, run_dir = Path(a.fa), Path(a.runs)
    cal = Scorer(load_fa(fa_dir, CAL_SEEDS))
    print(f"calibration: {cal.steps} monitored steps ({time.time() - t0:.0f}s)", flush=True)
    rg_cal = cal.count("runguard_detector")
    targets = {"matched": rg_cal, "target": int(math.floor(TARGET_PER_1K * cal.steps / 1000))}
    thresholds = {op: {d: None for d in ("runguard_detector", "runguard_policy")} for op in targets}
    for op, k in targets.items():
        for d in BASELINES:
            thresholds[op][d] = tune(cal, d, k)
            print(f"{op}: {d} h = {thresholds[op][d]:.4f} ({cal.count(d, thresholds[op][d])} events, "
                  f"target <= {k})", flush=True)
    cal_counts = {op: {d: cal.count(d, thresholds[op][d]) for d in DETECTORS} for op in targets}

    ev_fa = Scorer(load_fa(fa_dir, EVAL_FA_SEEDS))
    fr = load_runs(run_dir, "faults")
    dr = load_runs(run_dir, "drift")
    fprep = prepare_faults(fr)
    dprep = prepare_drift(dr)
    print(f"evaluation series prepared ({time.time() - t0:.0f}s)", flush=True)
    res = {"settings": {"burn_in": BURN_IN, "merge": MERGE, "ewma_lambda": EWMA_LAMBDA, "cusum_k": CUSUM_K,
                        "page_hinkley_delta": PH_DELTA, "horizon": HORIZON, "calibration_seeds": CAL_SEEDS,
                        "eval_fa_seeds": EVAL_FA_SEEDS, "fault_seeds": FAULT_SEEDS, "drift_seed": DRIFT_SEED,
                        "drift_steps": DRIFT_STEPS, "step_times_s": STEP_TIMES, "target_per_1k": TARGET_PER_1K},
           "calibration": {"steps": cal.steps, "runguard_detector_events": rg_cal, "targets": targets,
                           "counts": cal_counts},
           "thresholds": thresholds, "operating_points": {}}
    for op in targets:
        th = thresholds[op]
        fa_eval = {d: ev_fa.count(d, th[d]) for d in DETECTORS}
        det_rows, fextra = fault_scores(fprep, th)
        clean_k = {d: fa_eval[d] + fextra["clean_events"][d] for d in DETECTORS}
        clean_n = ev_fa.steps + fextra["clean_steps"]
        drift = drift_scores(dprep, th)
        res["operating_points"][op] = {
            "calibration": {d: rate(cal_counts[op][d], cal.steps) for d in DETECTORS},
            "eval_clean": {d: rate(clean_k[d], clean_n) for d in DETECTORS},
            "eval_clean_parts": {"fa_seed2": {d: rate(fa_eval[d], ev_fa.steps) for d in DETECTORS},
                                 "fault_runs": {d: rate(fextra["clean_events"][d], fextra["clean_steps"])
                                                for d in DETECTORS}},
            "faults": {f: {d: summarize_delays(det_rows[f][d]) for d in DETECTORS} for f in FAULTS if f in det_rows},
            "faults_all": {d: summarize_delays([x for f in det_rows for x in det_rows[f][d]]) for d in DETECTORS},
            "policy_on_faults": fextra["policy"],
            "drift_runs": drift,
            "drift_by_scenario": {sc: {d: rate(sum(r["offline"][d] for r in drift if r["scenario"] == sc),
                                               sum(r["monitored_steps"] for r in drift if r["scenario"] == sc))
                                       for d in DETECTORS} for sc in SCENARIOS},
        }
        print(f"{op}: scored ({time.time() - t0:.0f}s)", flush=True)
    # in-loop RunGuard (all six signals) on the drift runs: independent of the operating point
    drift = res["operating_points"]["matched"]["drift_runs"]
    res["drift_inloop"] = {sc: {"runs": sum(1 for r in drift if r["scenario"] == sc),
                                "alarms": rate(sum(r["inloop_alarms"] for r in drift if r["scenario"] == sc),
                                               sum(r["monitored_steps"] for r in drift if r["scenario"] == sc)),
                                "incidents": sum(r["inloop_incidents_all"] for r in drift if r["scenario"] == sc),
                                "would_halt": sum(r["inloop_would_halt"] for r in drift if r["scenario"] == sc),
                                "integrity_violations": sum(r["integrity_violations"] for r in drift
                                                            if r["scenario"] == sc)}
                           for sc in SCENARIOS}
    res["step_times_measured"] = {
        "drift": {arch: float(np.median([r["seconds_per_step"] for r in drift if r["arch"] == arch]))
                  for arch in ARCH_ORDER if any(r["arch"] == arch for r in drift)}}
    res["inputs"] = {"fa": clean_path(fa_dir.resolve().as_posix()), "runs": clean_path(run_dir.resolve().as_posix()),
                     "fault_runs": len(fr), "drift_runs": len(dr),
                     "run_commits": sorted({(r["provenance"]["source"].get("commit") or "none")[:12] for r in fr + dr}),
                     "run_dirty": sorted({str(r["provenance"]["source"].get("dirty")) for r in fr + dr})}
    res["provenance"] = provenance()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    if a.doc:
        Path(a.doc).write_text(render(res), encoding="utf-8")
    print(f"wrote {out}" + (f" and {a.doc}" if a.doc else "") + f" ({time.time() - t0:.0f}s)", flush=True)


def render(res: dict) -> str:
    return "\n".join(report_lines(res)) + "\n"


def report(a):
    res = json.loads(Path(a.eval).read_text(encoding="utf-8"))
    Path(a.doc).write_text(render(res), encoding="utf-8")
    print(f"wrote {a.doc}")


NAMES = {"runguard_detector": "RunGuard detector", "runguard_policy": "RunGuard policy", "mad": "rolling MAD",
         "ewma": "EWMA", "cusum": "CUSUM", "page_hinkley": "Page-Hinkley"}


def _r(rt: dict, per: str = "per_1k", nd: int | None = None) -> str:
    """A rate with its exact 95% interval."""
    if rt.get(per) is None:
        return "n/a"
    nd = (3 if per == "per_1k" else 0) if nd is None else nd
    lo, hi = rt[f"{per}_ci95"]
    return f"{rt[per]:.{nd}f} ({lo:.{nd}f}-{hi:.{nd}f})"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _delay(s: dict) -> str:
    if not s["detected"]:
        return "none detected"
    return f"{s['delay_median']:.0f} / {s['delay_p90']:.0f}"


def _hours(rt: dict, st: float) -> str:
    """Mean time between alarm events at `st` seconds per step, from a rate per step."""
    if not rt["events"]:
        lo, hi = rt["per_1k_ci95"]
        return f"none seen (at least {1000 / hi * st / 3600:,.1f} h at the 95% bound)" if hi else "n/a"
    return f"{rt['steps'] / rt['events'] * st / 3600:,.1f} h"


def change_points(scenario: str, n: int) -> list[int]:
    """Steps at which a drift scenario changes abruptly (detector_runs.scenario_fns)."""
    if scenario == "step_decay":
        return [int(math.ceil(0.4 * n)), int(math.ceil(0.7 * n))]
    if scenario == "cosine_restarts":
        cycle = (n - 500) / 4
        return [int(math.ceil(500 + k * cycle)) for k in (1, 2, 3)]
    if scenario == "mixture_shift":
        return [int(math.ceil(0.5 * n))]
    return []


def report_lines(res: dict) -> list[str]:
    S, cal, th = res["settings"], res["calibration"], res["thresholds"]
    ops = res["operating_points"]
    m, t = ops["matched"], ops["target"]
    drift_rows = m["drift_runs"]
    archs = [a for a in ARCH_ORDER if any(r["arch"] == a for r in drift_rows)]
    L = []
    add = L.append
    src = res["provenance"]["source"]
    add("# Detector evaluation: drift, simple baselines, rates per hour")
    add("")
    add("<!-- generated by `python examples/detector_eval.py report`; edit the template in that script -->")
    add("")
    add("An external code review of RunGuard's loss / gradient detector asked for three measurements. "
        "The README's [assumptions section](../README.md#what-the-detector-guarantees-and-what-it-assumes) "
        "explains why the detector's false-alarm bound is a theorem about a model of the telemetry, not a "
        "property of a run. This document measures what the bound cannot promise:")
    add("")
    add("1. **Drift.** False alarms, incidents and would-be halts when the run changes on purpose: "
        "learning-rate schedule changes, data-mixture shifts and gradual loss drift.")
    add("2. **Baselines.** Detection delay and miss rate against a rolling MAD threshold, an EWMA chart, "
        "Page-Hinkley and CUSUM. Each baseline is tuned to RunGuard's false-alarm rate on a calibration "
        "split and scored on a separate evaluation split.")
    add("3. **Units.** Rates per 1000 steps, per million steps and per wall-clock hour at stated step times.")
    add("")
    add("The results are reported as measured, whichever detector they favour. They come from small models "
        "on one workstation (see [Limits](#limits)).")
    add("")
    add("Every number below is in `results/detector-eval/evaluation.json`. That file was computed at commit "
        f"`{(src.get('commit') or 'unknown')[:7]}` from the runs in `results/detector-eval/windows-t1000/` "
        f"(commit{'s' if len(res['inputs']['run_commits']) > 1 else ''} "
        f"{', '.join('`' + c[:7] + '`' for c in res['inputs']['run_commits'])}) and the false-alarm study's series "
        "in `results/v0.1.0/windows-t1000/fa/`. Run `python examples/detector_eval.py report` to regenerate "
        "this file from the JSON. Reproduction steps are at the end.")
    add("")

    # ---- summary
    add("## Summary")
    add("")
    di = res["drift_inloop"]
    clean_ctrl = di["clean"]
    worst = max((sc for sc in SCENARIOS if sc != "clean"), key=lambda sc: di[sc]["alarms"]["per_1k"] or 0)
    drift_k = sum(di[sc]["alarms"]["events"] for sc in SCENARIOS if sc != "clean")
    drift_n = sum(di[sc]["alarms"]["steps"] for sc in SCENARIOS if sc != "clean")
    drift_rt = rate(drift_k, drift_n)
    wh = sum(di[sc]["would_halt"] for sc in SCENARIOS if sc != "clean")
    inc = sum(di[sc]["incidents"] for sc in SCENARIOS if sc != "clean")
    add(f"- **Drift, RunGuard as deployed** (all six signals, `Config.small_run()`, shadow mode; "
        f"{sum(di[sc]['runs'] for sc in SCENARIOS if sc != 'clean')} runs, {drift_n:,} monitored steps): "
        f"{drift_k} detector alarms, {_r(drift_rt, 'per_1k')} per 1000 steps. That is "
        f"{_r(drift_rt, 'per_1m')} per million steps, against the design target of "
        f"{1000 * S['target_per_1k']:.0f} per million. The highest scenario rate was `{worst}`, at "
        f"{_r(di[worst]['alarms'])} per 1000 steps. The same runs opened {inc} incidents and made {wh} "
        f"would-be halts. The clean control runs had {clean_ctrl['alarms']['events']} alarms in "
        f"{clean_ctrl['alarms']['steps']:,} steps.")
    rg_ev = m["eval_clean"]["runguard_detector"]
    add(f"- **Calibration.** On the calibration split ({cal['steps']:,} clean monitored steps), RunGuard's "
        f"detector, fed only the loss and the gradient norm, raised {cal['runguard_detector_events']} alarm "
        f"events. Each baseline's threshold was set to allow at most that many. On the evaluation split's "
        f"clean steps ({rg_ev['steps']:,}), each detector raised:")
    add("  " + "; ".join(f"{NAMES[d]} {m['eval_clean'][d]['events']}" for d in DETECTORS) + ".")
    fa = m["faults_all"]
    add(f"- **Injected faults** ({fa['runguard_detector']['n']} faults, {len(FAULTS)} kinds, "
        f"{S['horizon']}-step horizon). At the matched threshold, these are the detection rates, with the "
        f"median delay in steps:")
    add("  " + "; ".join(f"{NAMES[d]} {_pct(fa[d]['detection_rate'])}"
                         + (f" ({fa[d]['delay_median']:.0f})" if fa[d]["detected"] else "") for d in DETECTORS) + ".")
    best = max(BASELINES, key=lambda d: (fa[d]["detection_rate"], -(fa[d]["delay_median"] or 1e9)))
    rgd = fa["runguard_detector"]
    cmp = ("higher than" if rgd["detection_rate"] > fa[best]["detection_rate"] else
           "lower than" if rgd["detection_rate"] < fa[best]["detection_rate"] else "equal to")
    add(f"  RunGuard's detector catches a share of the faults {cmp} the best baseline's ({NAMES[best]}). "
        "Its delay is in the per-fault table below.")
    ft = t["faults_all"]
    add(f"- **At the design target** (thresholds allowing {S['target_per_1k']} alarms per 1000 calibration "
        "steps; RunGuard's detector is unchanged), these are the detection rates:")
    add("  " + "; ".join(f"{NAMES[d]} {_pct(ft[d]['detection_rate'])}" for d in DETECTORS) + ".")
    add("")

    # ---- findings
    add("## Findings")
    add("")
    fm = m["faults"]
    pol = m["policy_on_faults"]
    halts = {f: sum(1 for p in pol[f] if p["halt_delay"] is not None) for f in pol}
    cu = sum(m["drift_by_scenario"][sc]["cusum"]["events"] for sc in SCENARIOS if sc != "clean")
    rgo = sum(m["drift_by_scenario"][sc]["runguard_detector"]["events"] for sc in SCENARIOS if sc != "clean")
    add(f"1. **Under drift, RunGuard stays near its design target but not below it in every scenario.** "
        f"Pooled over the six drift scenarios, the deployed detector raised {drift_rt['per_1m']:.0f} false "
        f"alarms per million steps. The clean control runs on the same models raised "
        f"{clean_ctrl['alarms']['events']}. The two abrupt changes, `cosine_restarts` and `mixture_shift`, "
        f"each ran at {di['cosine_restarts']['alarms']['per_1m']:.0f} and "
        f"{di['mixture_shift']['alarms']['per_1m']:.0f} per million: above the 50-per-million target, though "
        "the intervals include it. Some alarms were not at a change point (incident table below): an alarm "
        "under drift is not always caused by the drift. No drift run produced a would-be halt; every incident "
        "was classified `benign_fluctuation` or `recoverable_spike`, with the action `continue`.")
    add(f"2. **At matched false-alarm rates, CUSUM and Page-Hinkley detect more of the injected faults than "
        f"RunGuard's detector.** Pooled, they detect {_pct(fa['cusum']['detection_rate'])} and "
        f"{_pct(fa['page_hinkley']['detection_rate'])}, against {_pct(fa['runguard_detector']['detection_rate'])} "
        f"for RunGuard's detector and {_pct(fa['runguard_policy']['detection_rate'])} for its whole policy. "
        f"The largest gap is the mildest fault, `lr_3`: CUSUM {_pct(fm['lr_3']['cusum']['detection_rate'])}, "
        f"RunGuard {_pct(fm['lr_3']['runguard_detector']['detection_rate'])}. The rolling MAD threshold and "
        "EWMA detect fewer than RunGuard's detector.")
    add(f"3. **The trade-off is drift.** On the same drift series, at the same matched thresholds, CUSUM "
        f"raised {cu} alarm events and RunGuard's detector {rgo}. Most of CUSUM's came from `cosine_restarts` "
        f"({m['drift_by_scenario']['cosine_restarts']['cusum']['events']}). Accumulating a small, persistent "
        "shift is what makes CUSUM and Page-Hinkley sensitive to a mild LR fault, and it is also what makes "
        "them alarm on an LR restart. The calibration split, which has no drift, does not show this.")
    add(f"4. **RunGuard's detector alone never caught a single corrupted batch** (`shard_1`: "
        f"{_pct(fm['shard_1']['runguard_detector']['detection_rate'])}). One extreme step is one e-value, "
        "and the Shiryaev-Roberts statistic needs more evidence than that to cross 20,000. The policy's "
        f"loss-excursion rule caught {_pct(fm['shard_1']['runguard_policy']['detection_rate'])} of them, at "
        "delay 0. RunGuard as shipped relies on that rule for isolated spikes.")
    add(f"5. **The policy's decisions matched the faults' kinds.** Corrupted shards were classified "
        f"`recoverable_spike` or `benign_fluctuation`, with no would-be halt in "
        f"{sum(len(pol[f]) for f in ('shard_1', 'shard_5', 'shard_20'))} continuations. A 10× or 30× learning "
        f"rate led to a would-be rollback in {halts['lr_10']} and {halts['lr_30']} of 36 continuations "
        f"respectively, about 300 steps after the fault (the `patience` of `small_run()`). The baselines "
        "only alarm: they have no such step.")
    add("6. **The matched thresholds held out of sample.** On the evaluation split's clean steps, every "
        "detector stayed at one or two alarm events (section 2). That is the same rate as on the calibration "
        "split, within the intervals.")
    add("")

    # ---- setup
    add("## What was run")
    add("")
    add("All runs are fresh-clone runs on the workstation of `results/README.md`: Windows 11, torch 2.6, "
        "an Intel Core i7-13700 and an NVIDIA T1000. They use the false-alarm study's six architectures, "
        "learning rates, batch sizes, AdamW settings and gradient clipping "
        "([method](false_alarms.md#runs)). `examples/detector_runs.py` has every detail.")
    add("")
    add(f"**Drift runs** (`detector_runs.py drift`). Each run has {S['drift_steps']:,} steps, seed "
        f"{S['drift_seed']}, and RunGuard as in the false-alarm study: `Config.small_run()` in shadow mode, "
        "with integrity checks every step and a checkpoint fingerprint every 1000 steps. Nothing is injected, "
        "so every alarm, incident and would-be halt is a false positive. N is the run length:")
    add("")
    add("| scenario | what changes |")
    add("|---|---|")
    for sc, what in (
            ("clean", "nothing: the study's schedule (warmup 500 steps, cosine decay to 10%); the control"),
            ("step_decay", "warmup 500, constant LR, then × 0.1 at 0.4 N and × 0.1 again at 0.7 N"),
            ("cosine_restarts", "warmup 500, then cosine to 10% in 4 cycles; the LR jumps back to its peak at "
                                "each restart (SGDR)"),
            ("long_warmup", "linear warmup over 0.4 N; the detector arms at step 1000 while the LR is still "
                            "rising"),
            ("mixture_shift", "from 0.5 N on, half of every batch comes from a second source"),
            ("mixture_ramp", "the second source's share ramps from 0 to 0.5 between 0.3 N and 0.7 N"),
            ("noise_ramp", "label noise ramps up linearly from 0.1 N to N, so the loss drifts upwards")):
        add(f"| `{sc}` | {what} |")
    add("")
    add("The second source is Python source code for the text models: the first 8 MB of the local "
        "Python 3.11.5 standard library, recorded by SHA-256. It is the corpus family the `small_gpt` "
        "calibrators were fitted on. For `mlp` and `convnet` the second source is a second random teacher. "
        "Label noise reaches 20% random target bytes for the text models, 30% random labels for `convnet`, "
        "and an extra target-noise standard deviation of 0.5 for `mlp`.")
    add("")
    add(f"**Fault-injection runs** (`detector_runs.py faults`). Seeds {S['fault_seeds'][0]} to "
        f"{S['fault_seeds'][-1]}; none of them was used for tuning. A clean trunk is trained to a fork step F, "
        "drawn uniformly from 2000 to 3000. The state at F is then restored before each of seven "
        f"{S['horizon']}-step continuations: one clean, and one per fault. The faults are those of "
        "`examples/demo_gpt.py`, at three sizes each:")
    add("")
    add("| fault | injected at F |")
    add("|---|---|")
    add("| `shard_1`, `shard_5`, `shard_20` | 1, 5 or 20 consecutive corrupted batches. For text, the bytes of "
        "each window are shuffled. For `mlp` and `convnet`, targets and labels are permuted within the batch. "
        "Then clean data again: a recoverable spike |")
    add("| `lr_3`, `lr_10`, `lr_30` | the learning rate is multiplied by 3, 10 or 30 from F on (a bad config) |")
    add("")
    add("Every continuation sees the same batches, so the fault is the only difference from the clean "
        "continuation. The size of each fault, measured as the largest loss excess over the clean "
        "continuation, is in the per-fault table.")
    add("")
    add("**Detectors** (`detector_eval.py`), applied offline to the same two per-step series: the training "
        "loss and the pre-clipping gradient norm.")
    add("")
    add("| detector | rule | tuned |")
    add("|---|---|---|")
    add("| RunGuard detector | `EDetector` of `Config.small_run()` (conformal p-values, `small_gpt` tail "
        "calibrators, mixture Shiryaev-Roberts, threshold 20,000) on loss and gradient norm only | no |")
    add("| RunGuard policy | the whole `policy.Monitor` of `small_run()` on the same two series: an incident "
        "opens on a detector alarm, on a loss excursion (8σ and 5% above the rolling median) or on a "
        "non-finite value. A detection is the first of these | no |")
    add("| rolling MAD | z ≥ h | h |")
    add(f"| EWMA | S_t = λ z_t + (1-λ) S_(t-1), λ = {S['ewma_lambda']}; S_t / √(λ/(2-λ)) ≥ h | h |")
    add(f"| CUSUM | C_t = max(0, C_(t-1) + z_t - {S['cusum_k']}) ≥ h | h |")
    add(f"| Page-Hinkley | m_t = Σ (z_i - mean_i - {S['page_hinkley_delta']}), mean since the last reset; "
        "m_t - min m ≥ h | h |")
    add("")
    add("z_t is RunGuard's own causal robust residual: the log value minus the median of the previous 100, "
        "divided by 1.4826 × MAD. Every detector therefore sees the same detrended input, and the baselines "
        "differ from RunGuard only in the sequential statistic.")
    add("")
    add("Each baseline:")
    add("- evaluates both signals and alarms when either exceeds h;")
    add("- restarts its statistics after an alarm, as RunGuard does.")
    add("")
    add(f"Every detector alarms on a non-finite value and is silent before step {S['burn_in']} (RunGuard's "
        f"burn-in). Alarms less than {S['merge']} steps after an event's first alarm belong to that **alarm "
        "event**, the unit counted (so a detector that alarms continuously counts one event per "
        f"{S['merge']} steps). A fault is **detected** if any alarm falls in "
        f"[F, F + {S['horizon']}). The **delay** is the steps from F to that alarm.")
    add("")
    add("**Splits and tuning.**")
    add(f"- The *calibration split* is the false-alarm study's clean runs with seeds "
        f"{', '.join(map(str, S['calibration_seeds']))} (12 runs on the CPU, {cal['steps']:,} monitored steps).")
    add("- Only the baselines' h is tuned, and only on that split. λ, k and δ are the textbook choices, "
        "fixed before any run.")
    add("- *matched*: the smallest h whose alarm events on the calibration split are at most RunGuard's "
        f"detector's own count there ({cal['targets']['matched']}).")
    add(f"- *target*: at most {S['target_per_1k']} per 1000 steps ({cal['targets']['target']} events), the "
        "design target `alarm_alpha / alarm_window`.")
    add("- The *evaluation split* is everything else, never used for tuning:")
    add(f"  - the study's seed-{S['eval_fa_seeds'][0]} runs (CUDA);")
    add("  - the clean parts of the fault runs (trunk after burn-in, plus the clean continuation);")
    add("  - the faults themselves;")
    add("  - the drift runs.")
    add("")
    add("| threshold h | " + " | ".join(NAMES[d] for d in BASELINES) + " |")
    add("|---|" + "---|" * len(BASELINES))
    for op in ("matched", "target"):
        add(f"| {op} | " + " | ".join(f"{th[op][d]:.3f}" for d in BASELINES) + " |")
    add("")

    # ---- drift
    add("## 1. Drift")
    add("")
    add("### RunGuard as deployed (in the training loop, six signals)")
    add("")
    add("| scenario | runs | monitored steps | detector alarms | per 1000 steps (95% CI) | per million steps | "
        "incidents | would-be halts | integrity violations |")
    add("|---|---|---|---|---|---|---|---|---|")
    for sc in SCENARIOS:
        x = di[sc]
        add(f"| `{sc}` | {x['runs']} | {x['alarms']['steps']:,} | {x['alarms']['events']} | {_r(x['alarms'])} | "
            f"{_r(x['alarms'], 'per_1m')} | {x['incidents']} | {x['would_halt']} | {x['integrity_violations']} |")
    add("")
    add("Alarms (incidents in brackets, then would-be halts) per run:")
    add("")
    add("| scenario | " + " | ".join(f"`{a}`" for a in archs) + " |")
    add("|---|" + "---|" * len(archs))
    for sc in SCENARIOS:
        cells = []
        for a in archs:
            r = next((r for r in drift_rows if r["arch"] == a and r["scenario"] == sc), None)
            cells.append("-" if r is None else
                         f"{r['inloop_alarms']} ({r['inloop_incidents_all']})"
                         + (f", {r['inloop_would_halt']} halt" if r["inloop_would_halt"] else ""))
        add(f"| `{sc}` | " + " | ".join(cells) + " |")
    add("")
    details = [(r, i) for r in drift_rows for i in r["inloop_incident_detail"]]
    if details:
        add("Every incident on the drift runs. The last column gives the steps since the scenario's most "
            "recent abrupt change, if one came before the incident. Those changes are the LR drops, the "
            "restarts and the mixture switch. The ramps have no single change point.")
        add("")
        add("| run | step opened | trigger | classification | action | after the change |")
        add("|---|---|---|---|---|---|")
        for r, i in details:
            cp = [c for c in change_points(r["scenario"], S["drift_steps"]) if c <= i[1]]
            add(f"| `{r['arch']}` `{r['scenario']}` | {i[1]} | {i[2]} | {i[3]} | {i[4]} | "
                f"{f'{i[1] - cp[-1]} steps (change at {cp[-1]})' if cp else '-'} |")
        add("")
    add("### All detectors on the same drift series (offline, loss and gradient norm)")
    add("")
    add("Alarm events per 1000 monitored steps (95% CI) at the *matched* thresholds. RunGuard policy counts "
        "incidents.")
    add("")
    add("| scenario | " + " | ".join(NAMES[d] for d in DETECTORS) + " |")
    add("|---|" + "---|" * len(DETECTORS))
    for sc in SCENARIOS:
        add(f"| `{sc}` | " + " | ".join(f"{m['drift_by_scenario'][sc][d]['events']}: "
                                         f"{_r(m['drift_by_scenario'][sc][d])}" for d in DETECTORS) + " |")
    add("")
    add("The same at the *target* thresholds (RunGuard's two are unchanged):")
    add("")
    add("| scenario | " + " | ".join(NAMES[d] for d in BASELINES) + " |")
    add("|---|" + "---|" * len(BASELINES))
    for sc in SCENARIOS:
        add(f"| `{sc}` | " + " | ".join(f"{t['drift_by_scenario'][sc][d]['events']}: "
                                         f"{_r(t['drift_by_scenario'][sc][d])}" for d in BASELINES) + " |")
    add("")

    # ---- baselines
    add("## 2. Baselines at matched false-alarm rates")
    add("")
    add("### False alarms on clean steps")
    add("")
    add("| detector | calibration, matched | evaluation, matched | calibration, target | evaluation, target |")
    add("|---|---|---|---|---|")
    for d in DETECTORS:
        add(f"| {NAMES[d]} | {m['calibration'][d]['events']}: {_r(m['calibration'][d])} | "
            f"{m['eval_clean'][d]['events']}: {_r(m['eval_clean'][d])} | "
            f"{t['calibration'][d]['events']}: {_r(t['calibration'][d])} | "
            f"{t['eval_clean'][d]['events']}: {_r(t['eval_clean'][d])} |")
    add("")
    add("These are alarm events (incidents for RunGuard policy), then the rate per 1000 monitored steps "
        f"with its exact 95% Poisson interval. The evaluation split has {m['eval_clean']['mad']['steps']:,} "
        "clean steps: "
        f"{m['eval_clean_parts']['fa_seed2']['mad']['steps']:,} from the study's seed-2 runs and "
        f"{m['eval_clean_parts']['fault_runs']['mad']['steps']:,} from the fault runs.")
    add("")
    for op, label in (("matched", "matched"), ("target", "design target")):
        o = ops[op]
        add(f"### Detection of injected faults, {label} thresholds")
        add("")
        add("Each cell gives the detection rate within the horizon, then the median / 90th-percentile delay "
            "in steps. The size column is the median largest loss excess over the clean continuation.")
        add("")
        add("| fault | n | size | " + " | ".join(NAMES[d] for d in DETECTORS) + " |")
        add("|---|---|---|" + "---|" * len(DETECTORS))
        for f in FAULTS:
            if f not in o["faults"]:
                continue
            ex = [p["loss_excess"] for p in o["policy_on_faults"][f] if "loss_excess" in p]
            size = f"{100 * float(np.median(ex)):+.0f}%" if ex else "n/a"
            add(f"| `{f}` | {o['faults'][f]['mad']['n']} | {size} | "
                + " | ".join(f"{_pct(o['faults'][f][d]['detection_rate'])}, {_delay(o['faults'][f][d])}"
                             for d in DETECTORS) + " |")
        add(f"| all | {o['faults_all']['mad']['n']} | | " + " | ".join(
            f"{_pct(o['faults_all'][d]['detection_rate'])} "
            f"({_pct(o['faults_all'][d]['detection_ci95'][0])}-{_pct(o['faults_all'][d]['detection_ci95'][1])}), "
            f"{_delay(o['faults_all'][d])}" for d in DETECTORS) + " |")
        add("")
    add("### What RunGuard's policy decided about the faults")
    add("")
    add("RunGuard does more than alarm: its policy classifies the incident and recommends an action. The "
        "table shows how the incidents opened within the horizon were classified, and how many continuations "
        "led to a would-be halt (with its median delay). This uses the offline replay on loss and gradient "
        "norm.")
    add("")
    add("| fault | incidents classified as | would-be halts (median delay) |")
    add("|---|---|---|")
    for f in FAULTS:
        if f not in m["policy_on_faults"]:
            continue
        P = m["policy_on_faults"][f]
        cls = defaultdict(int)
        for p in P:
            cls[p["classification"] or "no incident / undecided"] += 1
        hd = [p["halt_delay"] for p in P if p["halt_delay"] is not None]
        add(f"| `{f}` | " + ", ".join(f"{k} {v}" for k, v in sorted(cls.items(), key=lambda kv: -kv[1])) +
            f" | {len(hd)}/{len(P)}" + (f" ({float(np.median(hd)):.0f} steps)" if hd else "") + " |")
    add("")

    # ---- rates
    add("## 3. Rates per 1000 steps, per million steps and per hour")
    add("")
    add("A false-alarm rate per step becomes a rate per hour only at a step time. The table gives the "
        "mean time between false alarm events at 0.1 s, 1 s and 10 s per step. Those are typical of "
        "small, mid-size and large pretraining runs. The runs here took "
        + ", ".join(f"{1000 * v:.0f} ms (`{a}`)" for a, v in res["step_times_measured"]["drift"].items())
        + " per step with RunGuard checking every step.")
    add("")
    add("| detector, condition | events / steps | per 1000 steps | per million steps | "
        + " | ".join(f"one per … at {st:g} s/step" for st in S["step_times_s"]) + " |")
    add("|---|---|---|---|" + "---|" * len(S["step_times_s"]))
    rows = [("RunGuard as deployed, clean control runs", di["clean"]["alarms"]),
            ("RunGuard as deployed, all drift scenarios", drift_rt),
            (f"RunGuard as deployed, worst scenario (`{worst}`)", di[worst]["alarms"])]
    for d in DETECTORS:
        rows.append((f"{NAMES[d]}, clean evaluation steps (matched)", m["eval_clean"][d]))
    for d in DETECTORS:
        k = sum(m["drift_by_scenario"][sc][d]["events"] for sc in SCENARIOS if sc != "clean")
        n = sum(m["drift_by_scenario"][sc][d]["steps"] for sc in SCENARIOS if sc != "clean")
        rows.append((f"{NAMES[d]}, all drift scenarios (matched)", rate(k, n)))
    for name, rt in rows:
        add(f"| {name} | {rt['events']} / {rt['steps']:,} | {_r(rt)} | {_r(rt, 'per_1m')} | "
            + " | ".join(_hours(rt, st) for st in S["step_times_s"]) + " |")
    add("")
    add("The design target is 0.05 per 1000 steps, or 50 per million. That is one false alarm per 20,000 "
        "steps: every 0.6 h at 0.1 s per step, every 5.6 h at 1 s, and every 2.3 days at 10 s.")
    add("")

    # ---- limits
    add("## Limits")
    add("")
    add("- **Small models, one machine.** Models of 0.06 to 1.0 million parameters, at most 10,000 steps. Production "
        "step times and model sizes were not run. The per-hour figures convert measured per-step rates; "
        "they are not measurements at those step times.")
    add("- **Few runs per cell.** There is one seed per drift scenario and architecture, and six seeds per "
        "fault. The intervals are wide. A scenario with no alarm bounds the rate; it does not show it is "
        "zero.")
    add("- **The matched comparison uses two of RunGuard's six signals.** The deployed detector also watches "
        "per-tensor gradient maxima, the Adam update ratio, second-moment staleness and curvature (section 1). "
        "The baselines were given the loss and gradient norm only, as the review asked. RunGuard's "
        "detection with all six signals on these faults was not measured.")
    add("- **Thresholds set by few events.** Matching RunGuard's rate means allowing a handful of "
        "events on the calibration split, so each baseline's h is set by the calibration split's extremes. "
        "Its false-alarm rate on the evaluation split is the out-of-sample check (section 2).")
    add("- **Two fault families.** Corrupted data and a wrong learning rate, from `examples/demo_gpt.py`. "
        "Optimizer-state corruption is caught by the integrity checks, not by this detector "
        "([false_alarms.md](false_alarms.md), README).")
    add("- **Drift counted as false alarms.** In the drift scenarios a real change is happening. Whether an "
        "operator wants an alarm when the learning rate restarts is a policy question. The tables count "
        "every alarm, so a detector that alarms on a restart scores worse here.")
    add("")

    # ---- reproduce
    add("## Reproduce")
    add("")
    add("From a fresh clone at the runs' commit, with enwik8 in `data/` (`python examples/get_corpus.py`):")
    add("")
    add("```")
    add("python examples/detector_eval.py runs --out runs/deteval          # 42 drift + 36 fault runs, hours")
    add("python examples/detector_eval.py analyze --runs runs/deteval --out results/detector-eval/evaluation.json")
    add("python examples/detector_eval.py report                            # this document")
    add("python scripts/check_provenance.py results/detector-eval")
    add("```")
    add("")
    add("`analyze` is deterministic: the same runs give the same JSON. Each drift run's audit log "
        "(`runguard.jsonl.gz`) replays with `runguard replay`.")
    return L


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runs")
    r.add_argument("--out", default="runs/deteval")
    r.add_argument("--cpu-jobs", type=int, default=max(1, min(7, (os.cpu_count() or 2) // 3)))
    r.add_argument("--cuda-jobs", type=int, default=2)
    r.add_argument("--threads", type=int, default=2)
    r.add_argument("--corpus", default=None)
    z = sub.add_parser("analyze")
    z.add_argument("--runs", default="runs/deteval")
    z.add_argument("--fa", default="results/v0.1.0/windows-t1000/fa")
    z.add_argument("--out", default="results/detector-eval/evaluation.json")
    z.add_argument("--doc", default=None)
    p = sub.add_parser("report", help="render the document from an evaluation JSON")
    p.add_argument("--eval", default="results/detector-eval/evaluation.json")
    p.add_argument("--doc", default="docs/detector_evaluation.md")
    a = ap.parse_args()
    return {"runs": runs, "analyze": analyze, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
