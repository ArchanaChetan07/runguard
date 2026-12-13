"""Training continuity across a crash: does a restored run end exactly where an
uninterrupted one does?

    python examples/continuity_check.py --device cpu  --out runs/continuity_cpu
    python examples/continuity_check.py --device cuda --out runs/continuity_cuda

The run: an MLP with dropout (global RNG), a torch DataLoader whose RandomSampler
shuffles every epoch from a seeded generator (data position), a warmup + cosine
LambdaLR schedule, an AMP GradScaler whose scale changes every 50 steps,
gradient accumulation 2, AdamW, 600 optimizer steps; deterministic algorithms on.

  reference  one process, steps 0-599, uninterrupted
  crashed    another process: full-state checkpoint at step 300 (mid-epoch), then
             the process dies at step 420 (no clean shutdown)
  resumed    a third process: fresh objects, the same audit log; plan_recovery-style
             restore of the step-300 checkpoint through RunGuard, data repositioned,
             steps 301-599

Variants of the resume leave one component out: no_rng, no_data, no_scheduler,
no_scaler. The full restore must give final weights and optimizer state bitwise
equal to the reference and every loss after the restore equal to the reference's;
each omission is reported by RunGuard's restore (component status) and rollback check.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

T, CKPT, CRASH, ACCUM, BS = 600, 300, 420, 2, 32
VARIANTS = ("full", "rng_before_data", "no_rng", "no_data", "no_scheduler", "no_scaler")


class ResumableLoader:
    """A torch DataLoader with a seeded RandomSampler, resumable mid-epoch: the
    data position is (epoch, batches consumed, sampler generator state at the
    start of the epoch)."""

    def __init__(self, ds, seed):
        self.gen = torch.Generator().manual_seed(seed)
        self.dl = torch.utils.data.DataLoader(ds, batch_size=BS, drop_last=True, num_workers=0,
                                              sampler=torch.utils.data.RandomSampler(ds, generator=self.gen))
        self.epoch, self.i, self._it, self._start = 0, 0, None, None

    def next(self):
        if self._it is None:
            self._start = self.gen.get_state()
            self._it = iter(self.dl)
        try:
            b = next(self._it)
        except StopIteration:
            self.epoch, self.i, self._it = self.epoch + 1, 0, None
            return self.next()
        self.i += 1
        return b

    def state_dict(self):
        if self._it is None:
            self._start = self.gen.get_state()
        return {"epoch": self.epoch, "batches": self.i, "gen_at_epoch_start": self._start.clone()}

    def load_state_dict(self, d):
        self.gen.set_state(d["gen_at_epoch_start"])
        self._start = self.gen.get_state()
        self._it = iter(self.dl)
        for _ in range(d["batches"]):
            next(self._it)
        self.epoch, self.i = d["epoch"], d["batches"]


def build(device):
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(4096, 32, generator=g)
    w = torch.randn(32, 1, generator=g)
    ds = torch.utils.data.TensorDataset(x, x @ w + 0.1 * torch.randn(4096, 1, generator=g))
    model = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Dropout(0.1), nn.LayerNorm(128),
                          nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(s, T) / T))))
    scaler = torch.amp.GradScaler(device.type, init_scale=2.0 ** 10, growth_interval=50)
    return model, opt, sched, scaler, ResumableLoader(ds, seed=3)


def train(device, model, opt, sched, scaler, loader, start, stop, guard=None, on_step=None):
    amp = torch.float16 if device.type == "cuda" else torch.bfloat16
    losses = {}
    for step in range(start, stop):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(ACCUM):
            xb, yb = (t.to(device) for t in loader.next())
            with torch.autocast(device.type, dtype=amp):
                loss = nn.functional.mse_loss(model(xb).float(), yb) / ACCUM
            scaler.scale(loss).backward()
            tot += float(loss)
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses[step] = tot
        if guard is not None:
            guard.step(tot, step, grad_norm=gn)
        if on_step is not None:
            on_step(step)
    return losses


def final_state(model, opt):
    return {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "opt": opt.state_dict()}


def phase(a):
    from runguard import Config, RunGuard
    dev = torch.device(a.device)
    out = Path(a.out)
    model, opt, sched, scaler, loader = build(dev)
    if a.phase == "reference":
        losses = train(dev, model, opt, sched, scaler, loader, 0, T)
        torch.save({"losses": losses, **final_state(model, opt), "scale": scaler.get_scale()}, out / "reference.pt")
        return
    vdir = out / a.variant
    cfg = Config.small_run(burn_in=200)
    if a.phase == "crashed":
        vdir.mkdir(parents=True, exist_ok=True)
        for f in vdir.glob("*"):
            f.unlink()
        guard = RunGuard(model, opt, cfg, audit_path=vdir / "audit.jsonl", run_name=f"continuity-{a.variant}")

        def on_step(step):
            if step == CKPT:
                path = vdir / "ckpt300.pt"
                torch.save(guard.capture(step, path, scheduler=sched, scaler=scaler,
                                         data_state=loader.state_dict()), path)
                guard.checkpoint_saved(path)
            if step == CRASH:
                os._exit(0)          # the process dies: no close(), nothing flushed on purpose
        train(dev, model, opt, sched, scaler, loader, 0, T, guard, on_step)
        return
    # resumed: a fresh process; RunGuard continues the same audit log
    guard = RunGuard(model, opt, cfg, audit_path=vdir / "audit.jsonl", run_name=f"continuity-{a.variant}")
    plan = guard.resume_plan()              # read from the audit log: the newest usable checkpoint
    assert plan["ok"] and plan["target"]["step"] == CKPT, plan["reason"]
    payload = guard.load_checkpoint(plan)   # the bytes re-hashed are the bytes loaded; tensors only
    if a.variant == "no_rng":
        payload.pop("rng")
    if a.variant == "rng_before_data":
        # the natural-looking order, wrong with a DataLoader: creating its iterator to skip to
        # the saved position draws a base seed from the global RNG RunGuard just restored
        r = guard.restore(payload, scheduler=sched, scaler=scaler)
        loader.load_state_dict(r["data"])
    else:
        # reposition= runs before RunGuard restores the RNG
        r = guard.restore(payload, scheduler=None if a.variant == "no_scheduler" else sched,
                          scaler=None if a.variant == "no_scaler" else scaler,
                          reposition=None if a.variant == "no_data" else loader.load_state_dict)
    losses = train(dev, model, opt, sched, scaler, loader, CKPT + 1, T, guard)
    ref = torch.load(out / "reference.pt", weights_only=False)
    fs = final_state(model, opt)
    diff = max(float((fs["model"][k].float() - ref["model"][k].float()).abs().max()) for k in ref["model"])
    opt_equal = all(torch.equal(fs["opt"]["state"][i][k].cpu(), ref["opt"]["state"][i][k].cpu())
                    for i in ref["opt"]["state"] for k in ref["opt"]["state"][i])
    loss_equal = all(losses[s] == ref["losses"][s] for s in losses)
    first_diff = next((s for s in sorted(losses) if losses[s] != ref["losses"][s]), None)
    checks = guard.monitor.rollback_checks
    guard.close(report=False)
    res = {"variant": a.variant, "device": a.device, "components": r["components"],
           "weights_bitwise_equal": diff == 0.0, "max_abs_weight_diff": diff, "optimizer_state_equal": opt_equal,
           "losses_equal": loss_equal, "first_differing_step": first_diff,
           "scale": [scaler.get_scale(), ref["scale"]],
           "rollback_check": {k: checks[-1].get(k) for k in ("verdict", "compared", "worst_rel_diff", "why")}
           if checks else None}
    (vdir / "result.json").write_text(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="runs/continuity_cpu")
    ap.add_argument("--phase", default=None, choices=(None, "reference", "crashed", "resumed"))
    ap.add_argument("--variant", default="full")
    a = ap.parse_args()
    if a.phase:
        torch.set_num_threads(2)
        return phase(a)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    me = [sys.executable, str(Path(__file__).resolve()), "--device", a.device, "--out", a.out]
    subprocess.run(me + ["--phase", "reference"], check=True, stdin=subprocess.DEVNULL)
    rows = []
    for v in VARIANTS:
        subprocess.run(me + ["--phase", "crashed", "--variant", v], check=True, stdin=subprocess.DEVNULL)
        subprocess.run(me + ["--phase", "resumed", "--variant", v], check=True, stdin=subprocess.DEVNULL)
        r = json.loads((Path(a.out) / v / "result.json").read_text())
        rows.append(r)
        rc = r["rollback_check"] or {}
        comp = ", ".join(f"{k}: {v2.split(' (')[0]}" for k, v2 in r["components"].items())
        print(f"{v:13s} weights equal {r['weights_bitwise_equal']!s:5s} (max diff {r['max_abs_weight_diff']:.3g}), "
              f"optimizer state equal {r['optimizer_state_equal']!s:5s}, losses equal {r['losses_equal']!s:5s} "
              f"(first diff at {r['first_differing_step']}); rollback check {rc.get('verdict')}; "
              f"restore: {comp}", flush=True)
    from _provenance import provenance
    (Path(a.out) / "summary.json").write_text(json.dumps({"device": a.device, "variants": rows,
                                                          "provenance": provenance()}, indent=1, default=str))


if __name__ == "__main__":
    main()
