"""Tune the residual rules for Config.default() on OLMo-1B's calibration split (docs/detector_default.md).

    python examples/tune_default.py --spikewatch ../spikewatch --out results/detector-default/tuning.json

Config.default() uses the `olmo1b` tail calibrators, fitted by spikewatch on OLMo-1B
optimizer steps 10k-250k. This script tunes the residual rules (`fast_sigma`,
`cusum_h`, with the LR-change hold of 200 steps on) on exactly that split, and
reads nothing else. The split follows spikewatch (scripts/run_olmo_eval.py): every
stream position before the series first passes step 250,000, monitored from step
10,000 on. The held-out series (OLMo-1B after that point, OLMo-7B, OLMo-1.7-7B) are
not read.

OLMo pretraining has real loss spikes, so not every alarm is false. An alarm event
within 100 steps before a labelled episode's onset or 200 steps after its end
(spikewatch.labels.label_tiers: major and minor episodes) is not counted; the rate
is per 1000 monitored steps outside those windows. Budgets, as for small_run():
`matched`, the e-detector's own count there; `target`, 0.05 per 1000 steps. The
detector sees what RunGuard would see: the loss every step, the five optimizer
statistics every 10 steps (`stats_every` = 10), and the learning rate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))
import detector_eval as de  # noqa: E402
from _provenance import clean_path, provenance  # noqa: E402
from detector_v2 import smallest  # noqa: E402
from runguard.config import Config  # noqa: E402
from runguard.detector import EDetector, FastRules  # noqa: E402

CAL_END, MONITOR_FROM = 250_000, 10_000
BEFORE, AFTER = 100, 200
STATS = ("gnorm", "gmax", "uratio", "stale", "curv")


def load(spikewatch: Path):
    import pandas as pd
    sys.path.insert(0, str(spikewatch / "src"))
    from spikewatch.labels import label_tiers
    path = spikewatch / "data" / "processed" / "OLMo-1B.parquet"
    df = pd.read_parquet(path)
    steps = df["step"].to_numpy()
    first_test = int(np.argmax(steps > CAL_END)) if (steps > CAL_END).any() else len(steps)
    df = df.iloc[:first_test].reset_index(drop=True)
    major, minor = label_tiers(df, burn_in=MONITOR_FROM)
    excl = np.zeros(len(df), bool)
    for e in major + minor:
        excl[max(0, e.onset - BEFORE): e.end + AFTER + 1] = True
    monitored = df["step"].to_numpy() >= MONITOR_FROM
    info = {"file": "spikewatch/data/processed/OLMo-1B.parquet",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "positions": len(df),
            "first_test_position": first_test, "major_episodes": len(major), "minor_episodes": len(minor),
            "monitored_steps": int(monitored.sum()), "counted_steps": int((monitored & ~excl).sum())}
    cols = {k: df[k].to_numpy(float) for k in ("loss", "lr") + STATS}
    return cols, monitored, excl, info


def alarms(cols, fast_sigma=None, cusum_h=None, lr_hold=200) -> list[int]:
    cfg = Config.default()
    det = EDetector(cfg.signals, cfg.calibrators, cfg.threshold, 0, seed=cfg.seed,
                    rules=FastRules(fast_sigma, cusum_h, lr_hold=lr_hold))
    det.burn_in = 0
    out = []
    n = len(cols["loss"])
    for t in range(n):
        vals = {"loss": cols["loss"][t]}
        for k in STATS:
            v = cols[k][t]
            if v == v:
                vals[k] = v
        lr = cols["lr"][t]
        if det.update(t, vals, lr if lr == lr else None).alarm or not math.isfinite(cols["loss"][t]):
            out.append(t)
    return out


class Counter:
    def __init__(self, cols, monitored, excl):
        self.cols, self.monitored, self.excl = cols, monitored, excl
        self.calls = 0

    def __call__(self, fast_sigma=None, cusum_h=None, lr_hold=200) -> int:
        self.calls += 1
        al = [t for t in alarms(self.cols, fast_sigma, cusum_h, lr_hold) if self.monitored[t]]
        n, first = 0, None
        for t in al:                      # alarm events, as in detector_eval.events
            if first is None or t - first >= de.MERGE:
                first = t
                if not self.excl[t]:
                    n += 1
        return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spikewatch", default=str(ROOT.parent / "spikewatch"))
    ap.add_argument("--out", default="results/detector-default/tuning.json")
    a = ap.parse_args()
    t0 = time.time()
    cols, monitored, excl, info = load(Path(a.spikewatch))
    print(f"OLMo-1B calibration split: {info} ({time.time() - t0:.0f}s)", flush=True)
    c = Counter(cols, monitored, excl)
    base_nohold = c(lr_hold=None)
    base = c()
    budgets = {"matched": base, "target": int(math.floor(de.TARGET_PER_1K * info["counted_steps"] / 1000))}
    print(f"e-detector alone: {base_nohold} events (no hold), {base} with the hold; budgets {budgets} "
          f"({time.time() - t0:.0f}s)", flush=True)
    res = {"split": info, "e_detector_events": {"no_hold": base_nohold, "hold": base}, "budgets": budgets,
           "lr_hold": 200, "cusum_k": 0.5, "points": {}}
    for op, k in budgets.items():
        fs = smallest(lambda x: c(fast_sigma=x), k, hi=8.0, rel=2e-3)
        ch = smallest(lambda x: c(fast_sigma=fs, cusum_h=x), k, hi=8.0, rel=2e-3)
        res["points"][op] = {"fast_sigma": fs, "cusum_h": ch, "events": c(fast_sigma=fs, cusum_h=ch)}
        print(f"{op}: {res['points'][op]} ({time.time() - t0:.0f}s)", flush=True)
    res["count_calls"] = c.calls
    res["spikewatch"] = clean_path(Path(a.spikewatch).resolve().as_posix())
    res["provenance"] = provenance()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
