"""The detector's residual rules (FastRules): tuning, evaluation, report (docs/detector_v2.md).

    python examples/detector_v2.py tune --out results/detector-v2/tuning.json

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


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("--fa", default=str(FA_DIR))
    t.add_argument("--out", default="results/detector-v2/tuning.json")
    t.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    return {"tune": tune}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
