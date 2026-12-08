"""Per-step overhead of RunGuard on the demo GPT.

    python examples/overhead.py --device cuda --out runs/overhead.json

Method (docs/performance.md has the full description):

  models      byte-level GPT, T=128, batch 16, AdamW; one per --configs entry
              (d x layers; default 256x6 = 4.9M and 512x8 = 25.5M parameters)
  conditions  off (no RunGuard) / integrity every 10 steps / every step without
              the sampled recomputation / every step (the default configuration);
              statistics every 10 steps in all RunGuard conditions
  design      --warmup untimed steps first, then --blocks rounds; each round runs
              every condition for --steps steps, in a rotated order, so slow drift
              of the machine hits all conditions alike; the first 3 steps of each
              block are dropped (hook installation, allocator)
  timing      wall clock from before the forward pass to after guard.step, with a
              device synchronisation at both ends; the loop reads the loss as a
              Python float every step (as most training loops do for logging)
  statistic   overhead = median(condition) / median(off) - 1; 95% interval from
              10,000 bootstrap resamples of whole blocks (blocks, not steps, are the
              independent unit)

Every timed step is written to the JSON output (raw measurements), with the
machine's GPU utilisation before and after and the provenance of the run.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import nvidia_smi, provenance  # noqa: E402
from demo_gpt import GPT  # noqa: E402
from runguard import Config, RunGuard  # noqa: E402

CONDITIONS = {"off": None,
              "every 10": dict(integrity_every=10, stats_every=10),
              "every 1, no sampling": dict(integrity_every=1, stats_every=10, integrity_sample_tensors=0),
              "every 1 (default)": dict(integrity_every=1, stats_every=10)}


def bootstrap(blocks_c: list[list[float]], blocks_off: list[list[float]], n: int = 10_000, seed: int = 0):
    rng = random.Random(seed)
    k = len(blocks_c)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        c = statistics.median([t for i in idx for t in blocks_c[i]])
        o = statistics.median([t for i in idx for t in blocks_off[i]])
        vals.append(c / o - 1)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def measure(dev, d, layers, a):
    torch.manual_seed(0)
    model = GPT(d=d, L=layers, h=8, T=128).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    n_params = sum(p.numel() for p in model.parameters())
    tmp = Path(tempfile.mkdtemp())
    x = torch.randint(0, 256, (16, 129), generator=torch.Generator().manual_seed(0)).to(dev)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def one(g, s):
        loss = F.cross_entropy(model(x[:, :-1]).reshape(-1, 256), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = float(loss)
        if g is not None:
            g.step(lv, s, grad_norm=gn)

    for s in range(a.warmup):
        one(None, s)
    sync()
    names = list(CONDITIONS)
    times = {c: [[] for _ in range(a.blocks)] for c in names}
    for b in range(a.blocks):
        order = names[b % len(names):] + names[:b % len(names)]
        for c in order:
            kw = CONDITIONS[c]
            g = RunGuard(model, opt, Config.default(**kw), audit_path=tmp / f"{b}_{names.index(c)}.jsonl") \
                if kw is not None else None
            for s in range(a.steps):
                sync()
                t = time.perf_counter()
                one(g, s)
                sync()
                if s >= 3:
                    times[c][b].append(time.perf_counter() - t)
            if g is not None:
                g.close(report=False)
    off = statistics.median([t for blk in times["off"] for t in blk])
    rows = {}
    for c in names:
        med = statistics.median([t for blk in times[c] for t in blk])
        lo, hi = bootstrap(times[c], times["off"]) if c != "off" else (0.0, 0.0)
        rows[c] = {"median_ms": med * 1e3, "overhead": med / off - 1, "overhead_ci95": [lo, hi],
                   "steps_timed": sum(len(blk) for blk in times[c])}
    return {"d": d, "layers": layers, "params": n_params, "rows": rows,
            "raw_seconds": {c: times[c] for c in names}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--configs", default="256x6,512x8", help="comma-separated d x layers")
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", default="runs/overhead.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    util_before = nvidia_smi("utilization.gpu", "memory.used") if dev.type == "cuda" else None
    models = []
    for spec in a.configs.split(","):
        d, layers = (int(v) for v in spec.lower().split("x"))
        r = measure(dev, d, layers, a)
        models.append(r)
        off = r["rows"]["off"]["median_ms"]
        print(f"model {r['params'] / 1e6:.1f}M params (d={d}, L={layers}) on {dev}; median step {off:.1f} ms "
              f"without RunGuard", flush=True)
        for c, row in r["rows"].items():
            lo, hi = row["overhead_ci95"]
            print(f"  {c:22s} {row['median_ms']:7.1f} ms  {row['overhead'] * 100:+5.1f}%  "
                  f"(95% CI {lo * 100:+.1f}% to {hi * 100:+.1f}%)", flush=True)
    util_after = nvidia_smi("utilization.gpu", "memory.used") if dev.type == "cuda" else None
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": str(dev), "blocks": a.blocks, "steps_per_block": a.steps,
                               "dropped_per_block": 3, "warmup": a.warmup, "conditions": CONDITIONS,
                               "gpu_utilization_memory_before": util_before,
                               "gpu_utilization_memory_after": util_after, "models": models,
                               "provenance": provenance()}, indent=1))


if __name__ == "__main__":
    main()
