"""Training runs for the detector evaluation (docs/detector_evaluation.md).

    python examples/detector_runs.py drift  --arch gpt_preln --scenario step_decay --seed 0 --out runs/deteval/drift
    python examples/detector_runs.py faults --arch mlp --seed 100 --out runs/deteval/faults

`examples/detector_eval.py` launches every run of the study and analyses them.

drift   Nothing is injected, but the run is not stationary: the learning-rate
        schedule or the data change on purpose. RunGuard runs exactly as in the
        false-alarm study (examples/false_alarms.py): `Config.small_run()`, shadow
        mode, integrity checks every step, a checkpoint fingerprint every 1000
        steps. Every alarm, incident and would-be halt is a false positive.
        Scenarios (N = --steps; "FA schedule" = warmup 500 steps, cosine to 10%):

          clean            the FA schedule, nothing changes (the control)
          step_decay       warmup 500, constant, then the LR x 0.1 at 0.4 N and x 0.1 again at 0.7 N
          cosine_restarts  warmup 500, then cosine to 10% in 4 cycles, back to the peak LR at each
                           restart (SGDR)
          long_warmup      linear warmup over 0.4 N (the detector arms at step 1000, while the LR is
                           still rising), then cosine to 10%
          mixture_shift    FA schedule; from 0.5 N on, half of every batch comes from a second source
          mixture_ramp     FA schedule; the second source's share ramps from 0 to 0.5 over 0.3-0.7 N
          noise_ramp       FA schedule; label noise ramps from 0 at 0.1 N to its maximum at N, so the
                           loss drifts upwards (gradual drift)

        The second source: for the text models, Python source code (the standard
        library of the Python running the script, its first 8 MB; name, Python
        version and SHA-256 are recorded); for mlp and convnet, a second random
        teacher. Label noise: text, a target byte replaced by a uniform random byte
        with probability up to 0.2; convnet, a label replaced by a uniform random
        class with probability up to 0.3; mlp, Gaussian target noise whose standard
        deviation grows by up to 0.5.

faults  The series the baseline comparison is scored on. A clean trunk is
        trained to a fork step F (uniform in [2000, 3000], drawn from the seed),
        then the state at F (weights, optimizer, data and noise generators) is
        restored before each of 7 continuations of --horizon steps: one clean, and
        one per injected fault, starting at F:

          shard_K  K consecutive corrupted batches (K = 1, 5, 20), then clean data:
                   text, the bytes of every window shuffled (examples/demo_gpt.py);
                   mlp / convnet, the targets / labels permuted within the batch
          lr_M     the learning rate multiplied by M (M = 3, 10, 30) from F on (demo_gpt.py
                   uses 30)

        Every continuation sees the same data, so a fault is the only difference
        from the clean continuation. No RunGuard object runs here: the detectors
        are applied afterwards to the loss and gradient-norm series, all with the
        same inputs (examples/detector_eval.py).

All runs: AdamW, weight decay 0.1, gradient clipping at 1.0, the architectures,
learning rates and batch sizes of examples/false_alarms.py. Each run writes
<out>/<name>/summary.json (with provenance) and series.npz; drift runs also
write the audit log runguard.jsonl.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import clean_path, load_corpus, provenance  # noqa: E402
from false_alarms import ARCHS, GPT, ConvNet, LSTMLM, mlp  # noqa: E402
from runguard import Config, RunGuard  # noqa: E402

SCENARIOS = ("clean", "step_decay", "cosine_restarts", "long_warmup", "mixture_shift", "mixture_ramp", "noise_ramp")
FAULTS = ("shard_1", "shard_5", "shard_20", "lr_3", "lr_10", "lr_30")
WARM = 500
NOISE_MAX = {"text": 0.2, "convnet": 0.3, "mlp": 0.5}
CODE_BYTES = 8_000_000
FAULT_SCHEDULE_STEPS = 10_000   # the LR schedule of the fault runs is that of a 10,000-step run


def is_text(arch: str) -> bool:
    return arch.startswith("gpt") or arch == "lstm"


def code_corpus(max_bytes: int = CODE_BYTES):
    """The second text source: the Python standard library's .py files (no tests, no site-packages),
    in sorted path order, first `max_bytes` bytes. Local, so nothing is downloaded; the SHA-256 of
    exactly these bytes is recorded."""
    lib = Path(sys.base_prefix) / "Lib"
    if not lib.is_dir():
        lib = Path(sys.base_prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    skip = {"site-packages", "test", "tests", "idlelib", "lib2to3"}
    files = sorted((p for p in lib.rglob("*.py") if not skip & set(p.relative_to(lib).parts)),
                   key=lambda p: p.relative_to(lib).as_posix())
    buf = bytearray()
    for p in files:
        buf += p.read_bytes()
        if len(buf) >= max_bytes:
            break
    raw = bytes(buf[:max_bytes])
    info = {"name": "python-stdlib", "python": sys.version.split()[0], "files": len(files), "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8), info


def make(arch: str, seed: int, data, code):
    """Model and a batch function batch(q, noise, corrupt): q = share of the second source,
    noise = label-noise level, corrupt = a corrupted batch. Every call draws the same amount of
    randomness from both generators whatever its arguments, so runs that differ only in q / noise /
    corrupt see the same data stream."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)     # the data
    aux = torch.Generator().manual_seed(20_000 + seed)     # mixture, noise and corruption draws
    if is_text(arch):
        T, B = 128, 16
        model = LSTMLM() if arch == "lstm" else GPT(T=T, post_ln=arch == "gpt_postln")

        def batch(q=0.0, noise=0.0, corrupt=False):
            i = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
            xy = torch.stack([data[j: j + T + 1] for j in i.tolist()]).long()
            u = torch.rand(B, generator=aux)
            j = torch.randint(0, len(code) - T - 1, (B,), generator=aux)
            perm = torch.randperm(T + 1, generator=aux)
            nm = torch.rand(B, T, generator=aux)
            rb = torch.randint(0, 256, (B, T), generator=aux)
            if q > 0:
                for r in torch.nonzero(u < q).flatten().tolist():
                    xy[r] = code[j[r]: j[r] + T + 1].long()
            if corrupt:
                xy = xy[:, perm]           # corrupted shard: bytes shuffled (examples/demo_gpt.py)
            x, y = xy[:, :-1], xy[:, 1:]
            if noise > 0:
                y = torch.where(nm < noise, rb, y)
            return x, y

        def loss_fn(out, y):
            return F.cross_entropy(out.reshape(-1, 256), y.reshape(-1))
        family = "text"
    elif arch == "convnet":
        model = ConvNet()
        teacher, teacher_b = (torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 16 * 16, 64),
                                                  torch.nn.Tanh(), torch.nn.Linear(64, 10)) for _ in range(2))
        for p in [*teacher.parameters(), *teacher_b.parameters()]:
            p.requires_grad_(False)

        def batch(q=0.0, noise=0.0, corrupt=False):
            x = torch.randn(64, 3, 16, 16, generator=gen)
            y = teacher(x).argmax(-1)
            u, nm = torch.rand(64, generator=aux), torch.rand(64, generator=aux)
            rl = torch.randint(0, 10, (64,), generator=aux)
            perm = torch.randperm(64, generator=aux)
            if q > 0:
                y = torch.where(u < q, teacher_b(x).argmax(-1), y)
            if noise > 0:
                y = torch.where(nm < noise, rl, y)
            if corrupt:
                y = y[perm]                # labels misaligned with their inputs
            return x, y

        loss_fn = F.cross_entropy
        family = "convnet"
    elif arch == "mlp":
        model = mlp()
        teacher, teacher_b = mlp(), mlp()
        for p in [*teacher.parameters(), *teacher_b.parameters()]:
            p.requires_grad_(False)

        def batch(q=0.0, noise=0.0, corrupt=False):
            x = torch.randn(128, 64, generator=gen)
            eps = torch.randn(128, 1, generator=gen)
            u, extra = torch.rand(128, 1, generator=aux), torch.randn(128, 1, generator=aux)
            perm = torch.randperm(128, generator=aux)
            y = teacher(x)
            if q > 0:
                y = torch.where(u < q, teacher_b(x), y)
            y = y + 0.1 * eps + noise * extra
            if corrupt:
                y = y[perm]                # targets misaligned with their inputs
            return x, y

        loss_fn = F.mse_loss
        family = "mlp"
    else:
        raise ValueError(arch)
    return model, batch, loss_fn, gen, aux, family


def fa_lr(base: float, s: int, n: int) -> float:
    """The false-alarm study's schedule: linear warmup over WARM steps, cosine to 10% at step n."""
    if s < WARM:
        return base * (s + 1) / WARM
    frac = min(1.0, (s - WARM) / max(1, n - WARM))
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))


def scenario_fns(scenario: str, base: float, n: int, noise_max: float):
    """(lr(s), mixture share q(s), label noise(s)) of a drift scenario."""
    def ramp(s, a, b):
        return min(1.0, max(0.0, (s - a) / (b - a)))
    lr, q, noise = (lambda s: fa_lr(base, s, n)), (lambda s: 0.0), (lambda s: 0.0)
    if scenario == "step_decay":
        def lr(s):
            return base * min(1.0, (s + 1) / WARM) * (0.1 if s >= 0.4 * n else 1.0) * (0.1 if s >= 0.7 * n else 1.0)
    elif scenario == "cosine_restarts":
        cycle = (n - WARM) / 4

        def lr(s):
            if s < WARM:
                return base * (s + 1) / WARM
            frac = ((s - WARM) % cycle) / cycle
            return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    elif scenario == "long_warmup":
        w = int(0.4 * n)

        def lr(s):
            if s < w:
                return base * (s + 1) / w
            return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - w) / max(1, n - w))))
    elif scenario == "mixture_shift":
        def q(s):
            return 0.5 if s >= 0.5 * n else 0.0
    elif scenario == "mixture_ramp":
        def q(s):
            return 0.5 * ramp(s, 0.3 * n, 0.7 * n)
    elif scenario == "noise_ramp":
        def noise(s):
            return noise_max * ramp(s, 0.1 * n, n)
    elif scenario != "clean":
        raise ValueError(scenario)
    return lr, q, noise


def drift(a, data, corpus, code, code_info):
    name = f"{a.arch}_{a.scenario}_s{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "runguard.jsonl").unlink(missing_ok=True)
    model, batch, loss_fn, _, _, family = make(a.arch, a.seed, data, code)
    dev = torch.device(a.device)
    model = model.to(dev)
    hp = ARCHS[a.arch]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], betas=hp["betas"], weight_decay=0.1)
    lr_at, q_at, noise_at = scenario_fns(a.scenario, hp["lr"], a.steps, NOISE_MAX[family])
    second = code_info if family == "text" else "second random teacher"
    cfg = Config.small_run(seed=a.seed)
    cfg.mode = "shadow"
    guard = RunGuard(model, opt, cfg, audit_path=out / "runguard.jsonl", run_name=f"drift-{name}",
                     meta={"study": "detector_drift", "arch": a.arch, "scenario": a.scenario, "seed": a.seed,
                           "steps": a.steps, "device": a.device, "params": sum(p.numel() for p in model.parameters()),
                           "lr": hp["lr"], "betas": list(hp["betas"]), "corpus": corpus, "second_source": second})
    t0 = time.time()
    would_halt = []
    cols = {k: np.zeros(a.steps, dtype=np.float32) for k in ("loss", "grad_norm", "lr", "q", "noise")}
    for step in range(a.steps):
        lr, q, noise = lr_at(step), q_at(step), noise_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = (t.to(dev) for t in batch(q, noise))
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        guard.after_backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d = guard.step(loss, step, grad_norm=gn)
        for k, v in (("loss", float(loss)), ("grad_norm", float(gn)), ("lr", lr), ("q", q), ("noise", noise)):
            cols[k][step] = v
        if d.action in ("rollback", "restart", "stop") and (not would_halt or would_halt[-1][1] != d.incident):
            would_halt.append((step, d.incident, d.action, d.classification))
        if step % 1000 == 0 and step > 0:
            guard.on_checkpoint(step, f"virtual/step{step}")
        if step % 2000 == 0:
            print(f"{name} step {step} loss {float(loss):.4f} {d.action} {time.time() - t0:.0f}s", flush=True)
    guard.close(report=False)
    np.savez_compressed(out / "series.npz", **cols)
    secs = time.time() - t0
    res = {"kind": "drift", "arch": a.arch, "scenario": a.scenario, "seed": a.seed, "device": a.device,
           "steps": a.steps, "seconds": round(secs), "seconds_per_step": secs / a.steps, "burn_in": cfg.burn_in,
           "corpus": corpus, "second_source": second,
           "alarms": guard.monitor.n_alarms,
           "incidents": [(i.id, i.opened_step, i.trigger, i.classification, i.action, i.outcome)
                         for i in guard.incidents],
           "would_halt": would_halt, "integrity_violations": len(guard.integrity.violations),
           "integrity_checked_steps": guard.integrity.checked_steps,
           "checkpoints": len(guard.monitor.checkpoints),
           "checkpoints_verified": sum(1 for c in guard.monitor.checkpoints if c.get("verified")),
           "final_loss": float(loss), "provenance": provenance()}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}), flush=True)


def faults(a, data, corpus, code, code_info):
    name = f"{a.arch}_s{a.seed}"
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    model, batch, loss_fn, gen, aux, family = make(a.arch, a.seed, data, code)
    dev = torch.device(a.device)
    model = model.to(dev)
    hp = ARCHS[a.arch]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], betas=hp["betas"], weight_decay=0.1)
    fork = 2000 + int(np.random.default_rng(a.seed).integers(0, 1001))
    H = a.horizon

    def train(s, lr_mult=1.0, corrupt=False):
        for g in opt.param_groups:
            g["lr"] = fa_lr(hp["lr"], s, FAULT_SCHEDULE_STEPS) * lr_mult
        x, y = (t.to(dev) for t in batch(corrupt=corrupt))
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(loss), float(gn)

    t0 = time.time()
    trunk = np.array([train(s) for s in range(fork)], dtype=np.float32)
    snap = {"model": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "opt": copy.deepcopy(opt.state_dict()), "gen": gen.get_state(), "aux": aux.get_state(),
            "rng": torch.get_rng_state()}
    series = {"trunk_loss": trunk[:, 0], "trunk_grad_norm": trunk[:, 1]}
    segments = {}
    for seg in ("clean",) + FAULTS:
        model.load_state_dict(snap["model"])
        opt.load_state_dict(copy.deepcopy(snap["opt"]))
        gen.set_state(snap["gen"])
        aux.set_state(snap["aux"])
        torch.set_rng_state(snap["rng"])
        kind, _, mag = seg.partition("_")
        rows = []
        for s in range(fork, fork + H):
            corrupt = kind == "shard" and s < fork + int(mag)
            rows.append(train(s, lr_mult=float(mag) if kind == "lr" else 1.0, corrupt=corrupt))
        r = np.array(rows, dtype=np.float32)
        series[f"{seg}_loss"], series[f"{seg}_grad_norm"] = r[:, 0], r[:, 1]
        segments[seg] = {"nonfinite_loss": int((~np.isfinite(r[:, 0])).sum()),
                         "loss_at_fork": float(r[0, 0]), "max_loss": float(np.nanmax(r[:, 0])),
                         "final_loss": float(r[-1, 0])}
        print(f"{name} {seg}: max loss {segments[seg]['max_loss']:.4f} final {segments[seg]['final_loss']:.4f} "
              f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(out / "series.npz", **series)
    steps = fork + H * (1 + len(FAULTS))
    secs = time.time() - t0
    res = {"kind": "faults", "arch": a.arch, "seed": a.seed, "device": a.device, "fork": fork, "horizon": H,
           "steps_trained": steps, "seconds": round(secs), "seconds_per_step": secs / steps,
           "schedule_steps": FAULT_SCHEDULE_STEPS, "corpus": corpus, "faults": list(FAULTS), "segments": segments,
           "provenance": provenance()}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("drift", "faults"))
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--scenario", default="clean", choices=SCENARIOS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10_000, help="drift: steps")
    ap.add_argument("--horizon", type=int, default=500, help="faults: steps per continuation")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--corpus", default=None, help="byte corpus for the text models (default: data/enwik8)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data = corpus = code = code_info = None
    if is_text(a.arch):
        data, corpus = load_corpus(a.corpus)
        code, code_info = code_corpus()
        code_info["path"] = clean_path(Path(sys.base_prefix) / "Lib")
    (drift if a.kind == "drift" else faults)(a, data, corpus, code, code_info)


if __name__ == "__main__":
    main()
