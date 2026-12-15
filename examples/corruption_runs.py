"""Gradient corruption and optimizer-state corruption, injected separately (docs/detector_v2.md).

    python examples/corruption_runs.py --arch gpt_preln --fault grad_spike --seed 200 --out runs/corruption
    python examples/corruption_runs.py --all --out runs/corruption      # every run of the study

One run per (architecture, fault, seed): the false-alarm study's setup
(examples/false_alarms.py) with RunGuard as shipped, `Config.small_run()` in shadow
mode (integrity checks every step, a checkpoint fingerprint every 500 steps), for
--steps steps; one fault at step --fault-step. Faults, all on one weight matrix
(the middle one of the model's weight matrices):

  gradient (after backward, before RunGuard sees the gradient; nothing in the
  optimizer state is touched directly):
    grad_spike     the matrix's gradient x 1000, one step
    grad_bitflip   one gradient element's exponent bit 30 flipped (x 2^128), one step
    grad_scale     the matrix's gradient x 10 on every step from the fault on
  optimizer state (after gradient clipping, before optimizer.step(), as in examples/demo_gpt.py):
    state_bitflip  one element of Adam's first moment: exponent bit 30 flipped
    state_zero_v   the matrix's second moment (exp_avg_sq) set to zero

A single rank cannot verify a gradient (README: the gradient is an input), so the
gradient faults are for the detectors; the state faults are what the integrity
checks are for. Each run writes <out>/<arch>_<fault>_s<seed>/: runguard.jsonl (audit
log), series.npz (loss and pre-clipping gradient norm per step) and summary.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import load_corpus, provenance  # noqa: E402
from false_alarms import ARCHS, make  # noqa: E402
from runguard import Config, RunGuard  # noqa: E402

FAULTS = ("grad_spike", "grad_bitflip", "grad_scale", "state_bitflip", "state_zero_v")
STUDY_ARCHS = {"gpt_preln": "cuda", "gpt_postln": "cuda", "convnet": "cpu", "mlp": "cpu"}
SEEDS = (200, 201, 202)
GRAD_FAULTS = ("grad_spike", "grad_bitflip", "grad_scale")


def flip_exponent(t: torch.Tensor, idx: int) -> None:
    t.view(-1)[idx: idx + 1].view(torch.int32).bitwise_xor_(1 << 30)


def run(a):
    name = f"{a.arch}_{a.fault}_s{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "runguard.jsonl").unlink(missing_ok=True)
    text = a.arch.startswith("gpt") or a.arch == "lstm"
    data, corpus = load_corpus(a.corpus) if text else (None, None)
    model, host_batch, loss_fn = make(a.arch, a.seed, data)
    dev = torch.device(a.device)
    model = model.to(dev)
    hp = ARCHS[a.arch]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], betas=hp["betas"], weight_decay=0.1)
    mats = [p for p in model.parameters() if p.ndim >= 2]
    target = mats[len(mats) // 2]
    elem = int(np.random.default_rng(a.seed).integers(0, target.numel()))
    warm = 500

    def lr_at(s):
        if s < warm:
            return hp["lr"] * (s + 1) / warm
        frac = (s - warm) / max(1, 10_000 - warm)
        return hp["lr"] * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac)))

    cfg = Config.small_run(seed=a.seed)
    cfg.mode = "shadow"
    guard = RunGuard(model, opt, cfg, audit_path=out / "runguard.jsonl", run_name=f"corruption-{name}",
                     meta={"study": "corruption", "arch": a.arch, "fault": a.fault, "seed": a.seed,
                           "fault_step": a.fault_step, "steps": a.steps, "device": a.device, "corpus": corpus,
                           "target_shape": list(target.shape), "element": elem})
    F = a.fault_step
    losses = np.zeros(a.steps, dtype=np.float32)
    gnorms = np.zeros(a.steps, dtype=np.float32)
    decisions = []
    t0 = time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = float(lr_at(step))
        x, y = (t.to(dev) for t in host_batch())
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            if a.fault == "grad_spike" and step == F:
                target.grad.mul_(1000.0)
            elif a.fault == "grad_bitflip" and step == F:
                flip_exponent(target.grad, elem)
            elif a.fault == "grad_scale" and step >= F:
                target.grad.mul_(10.0)
        guard.after_backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        with torch.no_grad():
            if a.fault == "state_bitflip" and step == F:
                flip_exponent(opt.state[target]["exp_avg"], elem)
            elif a.fault == "state_zero_v" and step == F:
                opt.state[target]["exp_avg_sq"].zero_()
        opt.step()
        d = guard.step(loss, step, grad_norm=gn)
        losses[step], gnorms[step] = float(loss), float(gn)
        if d.action != "continue" and (not decisions or decisions[-1][1:3] != [d.action, d.incident]):
            decisions.append([step, d.action, d.incident, d.classification])
        if step % 500 == 0 and step > 0:
            guard.on_checkpoint(step, f"virtual/step{step}")
    guard.close(report=False)
    np.savez_compressed(out / "series.npz", loss=losses, grad_norm=gnorms)
    viol = guard.integrity.violations
    first_v = min((v.step for v in viol), default=None) if viol else None
    res = {"kind": "corruption", "arch": a.arch, "fault": a.fault, "seed": a.seed, "device": a.device,
           "steps": a.steps, "fault_step": F, "seconds": round(time.time() - t0),
           "seconds_per_step": (time.time() - t0) / a.steps, "burn_in": cfg.burn_in, "corpus": corpus,
           "config_rules": {"fast_sigma": cfg.fast_sigma, "cusum_h": cfg.cusum_h, "cusum_k": cfg.cusum_k},
           "alarms": guard.monitor.n_alarms, "alarms_by_rule": guard.monitor.detector.alarms_by_rule,
           "incidents": [(i.id, i.opened_step, i.trigger, i.classification, i.action) for i in guard.incidents],
           "decisions": decisions, "integrity_violations": len(viol), "first_violation_step": first_v,
           "integrity_checked_steps": guard.integrity.checked_steps, "final_loss": float(loss),
           "provenance": provenance()}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, default=str), flush=True)


def run_all(a):
    jobs = [(arch, f, s) for arch in STUDY_ARCHS for f in FAULTS for s in SEEDS]
    pools = {"cpu": a.cpu_jobs, "cuda": a.cuda_jobs if torch.cuda.is_available() else 0}
    todo = [j for j in jobs if not (Path(a.out) / f"{j[0]}_{j[1]}_s{j[2]}" / "summary.json").exists()]
    logs = Path(a.out) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    running, failed = [], []
    print(f"{len(todo)} runs to do", flush=True)
    while todo or running:
        for j, p, f, dev in list(running):
            if p.poll() is not None:
                f.close()
                running.remove((j, p, f, dev))
                print(f"{time.strftime('%H:%M:%S')} done {j} ({dev}): exit {p.returncode}", flush=True)
                if p.returncode:
                    failed.append("_".join(map(str, j)))
        for j in list(todo):
            dev = STUDY_ARCHS[j[0]] if pools[STUDY_ARCHS[j[0]]] else "cpu"
            if sum(1 for *_, d in running if d == dev) >= pools[dev]:
                continue
            todo.remove(j)
            cmd = [sys.executable, __file__, "--arch", j[0], "--fault", j[1], "--seed", str(j[2]), "--device", dev,
                   "--steps", str(a.steps), "--fault-step", str(a.fault_step), "--threads", str(a.threads),
                   "--out", a.out] + (["--corpus", a.corpus] if a.corpus else [])
            f = open(logs / f"{j[0]}_{j[1]}_s{j[2]}.log", "w")
            running.append((j, subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT),
                            f, dev))
        time.sleep(2)
    print("failed: " + (", ".join(failed) if failed else "none"), flush=True)
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arch", choices=sorted(ARCHS))
    ap.add_argument("--fault", choices=FAULTS)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--fault-step", type=int, default=1500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cpu-jobs", type=int, default=6)
    ap.add_argument("--cuda-jobs", type=int, default=2)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--out", default="runs/corruption")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.all:
        return run_all(a)
    if not (a.arch and a.fault):
        ap.error("--arch and --fault (or --all)")
    run(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
