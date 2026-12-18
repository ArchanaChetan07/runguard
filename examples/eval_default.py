"""Score Config.default() with and without the residual rules on held-out OLMo (docs/detector_default.md).

    python examples/eval_default.py --spikewatch ../spikewatch --out results/detector-default/evaluation.json

The thresholds were fixed by examples/tune_default.py on OLMo-1B's calibration
split and written into Config.default() before this script was run; nothing here
is tuned. Held-out series, as in spikewatch (scripts/run_olmo_eval.py): OLMo-1B
from the first stream position past step 250,000 on (the detector runs over the
whole series, so its state at that point is the one training would have), OLMo-7B
and OLMo-1.7-7B, each monitored from step 10,000.

Per series and detector (the e-detector of Config.default() with the rules off, as
published, and with the shipped rules and LR-change hold):

  false alarm events   alarm events outside the labelled spike windows (100 steps
                       before onset to 200 after the end, major and minor episodes,
                       spikewatch.labels.label_tiers), per 1000 such steps
  spikes detected      major episodes with an alarm from 100 steps before onset to
                       the episode's end

Only the detector is scored; RunGuard's policy also opens incidents on loss
excursions (the same 8-sigma rule that labels the episodes), so that rule is left
out here, as it would detect every labelled spike by construction.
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
from runguard.config import Config  # noqa: E402
from runguard.detector import EDetector, FastRules  # noqa: E402
from tune_default import AFTER, BEFORE, CAL_END, MONITOR_FROM, STATS  # noqa: E402

SERIES = ("OLMo-1B", "OLMo-7B", "OLMo-1.7-7B")


def detector(rules: bool) -> EDetector:
    cfg = Config.default()
    fr = FastRules(cfg.fast_sigma, cfg.cusum_h, cfg.cusum_k, lr_hold=cfg.lr_hold, lr_jump=cfg.lr_jump) \
        if rules else None
    return EDetector(cfg.signals, cfg.calibrators, cfg.threshold, 0, seed=cfg.seed, rules=fr)


def run(df, rules: bool) -> list[int]:
    det = detector(rules)
    loss, lr = df["loss"].to_numpy(float), df["lr"].to_numpy(float)
    st = {k: df[k].to_numpy(float) for k in STATS}
    out = []
    for t in range(len(loss)):
        vals = {"loss": loss[t]}
        for k in STATS:
            v = st[k][t]
            if v == v:
                vals[k] = v
        if det.update(t, vals, lr[t] if lr[t] == lr[t] else None).alarm or not math.isfinite(loss[t]):
            out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spikewatch", default=str(ROOT.parent / "spikewatch"))
    ap.add_argument("--out", default="results/detector-default/evaluation.json")
    a = ap.parse_args()
    import pandas as pd
    sw = Path(a.spikewatch)
    sys.path.insert(0, str(sw / "src"))
    from spikewatch.labels import label_tiers
    t0 = time.time()
    cfg = Config.default()
    res = {"config": {"fast_sigma": cfg.fast_sigma, "cusum_h": cfg.cusum_h, "lr_hold": cfg.lr_hold},
           "series": {}}
    for name in SERIES:
        path = sw / "data" / "processed" / f"{name}.parquet"
        df = pd.read_parquet(path)
        steps = df["step"].to_numpy()
        start = 0
        if name == "OLMo-1B":
            start = int(np.argmax(steps > CAL_END)) if (steps > CAL_END).any() else len(steps)
        major, minor = label_tiers(df, burn_in=MONITOR_FROM)
        major = [e for e in major if e.onset >= start]
        excl = np.zeros(len(df), bool)
        for e in major + minor:
            excl[max(0, e.onset - BEFORE): e.end + AFTER + 1] = True
        counted = (np.arange(len(df)) >= start) & (steps >= MONITOR_FROM)
        n = int((counted & ~excl).sum())
        row = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "held_out_from_position": start, "counted_steps": n, "major_episodes": len(major)}
        for tag, rules in (("published", False), ("rules", True)):
            al = [t for t in run(df, rules) if counted[t]]
            ev, first = 0, None
            for t in al:
                if first is None or t - first >= de.MERGE:
                    first = t
                    if not excl[t]:
                        ev += 1
            hit = sum(1 for e in major if any(e.onset - BEFORE <= t <= e.end for t in al))
            row[tag] = {"false_alarm_events": de.rate(ev, n), "spikes_detected": hit,
                        "detection_rate": hit / len(major) if major else None}
            print(f"{name} {tag}: {ev} false alarm events in {n} steps; {hit}/{len(major)} spikes "
                  f"({time.time() - t0:.0f}s)", flush=True)
        res["series"][name] = row
    res["spikewatch"] = clean_path(sw.resolve().as_posix())
    res["provenance"] = provenance()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
