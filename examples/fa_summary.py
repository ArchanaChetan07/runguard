"""Aggregate the false-alarm study (examples/false_alarms.py) into one table.

    python examples/fa_summary.py --runs runs/fa --out runs/fa/summary

Every run is clean (nothing injected), so every alarm, incident, would-be
rollback / restart / stop, integrity violation and unverified checkpoint is a
false positive. Rates are per 1000 monitored steps after burn-in (the detector
is silent during burn-in), with an exact (Garwood) 95% Poisson interval; the
window rate is the fraction of 1000-step windows after burn-in in which an
incident opened, the unit RunGuard's alpha = 0.05 target is stated in.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def garwood(k: int, n: float, per: float = 1000.0) -> tuple[float, float]:
    """Exact 95% interval for a Poisson rate, k events in n units, scaled to `per`."""
    try:
        from scipy.stats import chi2
        lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
        hi = chi2.ppf(0.975, 2 * (k + 1)) / 2
    except ImportError:  # k = 0 only, closed form
        lo, hi = 0.0, -math.log(0.025) if k == 0 else float("nan")
    return lo / n * per, hi / n * per


def clopper(k: int, n: int) -> tuple[float, float]:
    try:
        from scipy.stats import beta
        lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    except ImportError:
        lo, hi = 0.0, (1 - 0.025 ** (1 / n)) if k == 0 else float("nan")
    return lo, hi


def burn_in_of(run_dir: Path) -> int:
    with open(run_dir / "runguard.jsonl", encoding="utf-8") as f:
        head = json.loads(f.readline())
    return int(head["data"]["config"]["burn_in"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs/fa"])
    ap.add_argument("--out", default="runs/fa/summary")
    ap.add_argument("--window", type=int, default=1000)
    a = ap.parse_args()
    runs = []
    for s in sorted(f for d in a.runs for f in Path(d).glob("*/summary.json")):
        r = json.loads(s.read_text())
        r["burn_in"] = burn_in_of(s.parent)
        runs.append(r)
    if not runs:
        raise SystemExit(f"no finished runs under {a.runs}")
    by_arch = defaultdict(list)
    for r in runs:
        by_arch[r["arch"]].append(r)

    def agg(rs):
        steps = sum(r["steps"] - r["burn_in"] for r in rs)
        alarms = sum(r["alarms"] for r in rs)
        inc = [i for r in rs for i in r["incidents"]]
        windows = hit = 0
        for r in rs:
            n_w = (r["steps"] - r["burn_in"]) // a.window
            opened = {(i[1] - r["burn_in"]) // a.window for i in r["incidents"] if i[1] >= r["burn_in"]}
            windows += n_w
            hit += len({w for w in opened if w < n_w})
        lo, hi = garwood(alarms, steps)
        wlo, whi = clopper(hit, windows)
        return {"runs": len(rs), "seeds": sorted({r["seed"] for r in rs}), "monitored_steps": steps,
                "alarms": alarms, "alarms_per_1k": alarms / steps * 1000, "alarms_per_1k_ci95": [lo, hi],
                "windows": windows, "windows_with_incident": hit, "window_rate": hit / windows if windows else None,
                "window_rate_ci95": [wlo, whi],
                "incidents": len(inc), "by_class": dict(Counter(str(i[3]) for i in inc)),
                "would_halt": sum(len(r["would_halt"]) for r in rs),
                "integrity_violations": sum(r["integrity_violations"] for r in rs),
                "integrity_checked_steps": sum(r["integrity_checked_steps"] for r in rs),
                "sampled_elements": sum(r.get("integrity_sampled_elements", 0) for r in rs),
                "devices": sorted({r.get("device", "cpu") for r in rs}),
                "checkpoints": sum(r["checkpoints"] for r in rs),
                "checkpoints_verified": sum(r["checkpoints_verified"] for r in rs),
                "final_loss": [round(r["final_loss"], 4) for r in rs]}

    table = {arch: agg(rs) for arch, rs in sorted(by_arch.items())}
    table["ALL"] = agg(runs)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(table, indent=1))
    lines = ["| arch | runs (device) | monitored steps | alarms | per 1k steps (95% CI) | windows with incident (95% CI) "
             "| would-halt | integrity violations / checked steps | checkpoints verified |",
             "|---|---|---|---|---|---|---|---|---|"]
    for arch, t in table.items():
        lo, hi = t["alarms_per_1k_ci95"]
        wlo, whi = t["window_rate_ci95"]
        lines.append(f"| {arch} | {t['runs']} ({', '.join(t['devices'])}) | {t['monitored_steps']:,} | {t['alarms']} | "
                     f"{t['alarms_per_1k']:.3f} ({lo:.3f}-{hi:.3f}) | {t['windows_with_incident']}/{t['windows']} "
                     f"({wlo:.3f}-{whi:.3f}) | {t['would_halt']} | {t['integrity_violations']} / "
                     f"{t['integrity_checked_steps']:,}"
                     + (f" ({t['sampled_elements'] / 1e6:.1f}M elements recomputed)" if t["sampled_elements"] else "")
                     + f" | {t['checkpoints_verified']}/{t['checkpoints']} |")
    md = "\n".join(lines) + "\n"
    out.with_suffix(".md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
