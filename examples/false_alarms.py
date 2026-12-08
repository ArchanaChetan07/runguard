"""False-alarm study: long, clean training runs across architectures.

    python examples/false_alarms.py --arch gpt_preln --seed 0 --steps 20000 --out runs/fa

Nothing is injected. RunGuard runs in shadow mode (it records what it would
recommend, the loop never acts), with integrity checks every step and a
checkpoint fingerprint every 1000 steps. Every alarm, incident, would-be
rollback / restart, integrity violation and unverified checkpoint on these runs
is a false positive. `examples/fa_summary.py` aggregates the runs; the full
method is in docs/false_alarms.md.

Each run writes <out>/<arch>_s<seed>/: runguard.jsonl (the audit log),
summary.json (counts, incidents, provenance, corpus SHA-256) and series.npz
(the loss and pre-clipping gradient norm of every step).

The text models read random windows of the first 40 MB of enwik8
(`python examples/get_corpus.py`); batches are drawn on the host from a seeded
generator, so every device sees the same data stream.

Architectures (all with AdamW, warmup 500 steps then cosine decay to 10%, grad clip 1.0):

  gpt_preln     byte-level GPT, Pre-LN, d=128 L=4, betas (0.9, 0.95), lr 3e-3
  gpt_postln    the same with Post-LN blocks, lr 1e-3
  gpt_adam999   Pre-LN GPT with betas (0.9, 0.999), lr 1e-3
  lstm          2-layer byte-level LSTM, hidden 256, lr 3e-3
  convnet       3-conv + BatchNorm classifier, 10 classes from a fixed random teacher, lr 1e-3
  mlp           3-layer MLP regression on a fixed random teacher + noise, lr 1e-3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import load_corpus, provenance  # noqa: E402
from runguard import Config, RunGuard  # noqa: E402


class Block(nn.Module):
    def __init__(self, d, h, post_ln=False):
        super().__init__()
        self.h, self.post = h, post_ln
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def attn(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.proj(a.transpose(1, 2).reshape(B, T, D))

    def mlp(self, x):
        return self.out(F.gelu(self.fc(x)))

    def forward(self, x):
        if self.post:
            x = self.ln1(x + self.attn(x))
            return self.ln2(x + self.mlp(x))
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, d=128, L=4, h=4, T=128, V=256, post_ln=False):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList(Block(d, h, post_ln) for _ in range(L))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, 0, 0.02)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


class LSTMLM(nn.Module):
    def __init__(self, V=256, e=128, h=256, L=2):
        super().__init__()
        self.emb = nn.Embedding(V, e)
        self.rnn = nn.LSTM(e, h, L, batch_first=True)
        self.head = nn.Linear(h, V)

    def forward(self, idx):
        return self.head(self.rnn(self.emb(idx))[0])


class ConvNet(nn.Module):
    def __init__(self, c=10):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                               nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                               nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, c))

    def forward(self, x):
        return self.f(x)


def mlp(i=64, h=256, o=1):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


ARCHS = {
    "gpt_preln": dict(lr=3e-3, betas=(0.9, 0.95)),
    "gpt_postln": dict(lr=1e-3, betas=(0.9, 0.95)),
    "gpt_adam999": dict(lr=1e-3, betas=(0.9, 0.999)),
    "lstm": dict(lr=3e-3, betas=(0.9, 0.95)),
    "convnet": dict(lr=1e-3, betas=(0.9, 0.999)),
    "mlp": dict(lr=1e-3, betas=(0.9, 0.999)),
}


def make(arch: str, seed: int, data: torch.Tensor | None):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    if arch.startswith("gpt") or arch == "lstm":
        T, B = 128, 16
        model = LSTMLM() if arch == "lstm" else GPT(T=T, post_ln=arch == "gpt_postln")

        def batch():
            i = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
            xy = torch.stack([data[j: j + T + 1] for j in i.tolist()]).long()
            return xy[:, :-1], xy[:, 1:]

        def loss_fn(out, y):
            return F.cross_entropy(out.reshape(-1, 256), y.reshape(-1))
    elif arch == "convnet":
        model = ConvNet()
        teacher = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 64), nn.Tanh(), nn.Linear(64, 10))
        for p in teacher.parameters():
            p.requires_grad_(False)

        def batch():
            x = torch.randn(64, 3, 16, 16, generator=gen)
            return x, teacher(x).argmax(-1)

        loss_fn = F.cross_entropy
    elif arch == "mlp":
        model = mlp()
        teacher = mlp()
        for p in teacher.parameters():
            p.requires_grad_(False)

        def batch():
            x = torch.randn(128, 64, generator=gen)
            return x, teacher(x) + 0.1 * torch.randn(128, 1, generator=gen)

        loss_fn = F.mse_loss
    else:
        raise ValueError(arch)
    return model, batch, loss_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--corpus", default=None, help="byte corpus for the text models (default: data/enwik8)")
    ap.add_argument("--out", default="runs/fa")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out) / f"{a.arch}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "runguard.jsonl").unlink(missing_ok=True)
    text = a.arch.startswith("gpt") or a.arch == "lstm"
    data, corpus = load_corpus(a.corpus) if text else (None, None)
    model, batch, loss_fn = make(a.arch, a.seed, data)
    dev = torch.device(a.device)
    model = model.to(dev)
    host_batch = batch

    def batch():   # data are drawn on the host (same stream on every device), then moved
        return tuple(t.to(dev) for t in host_batch())
    hp = ARCHS[a.arch]
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], betas=hp["betas"], weight_decay=0.1)
    warm = 500

    def lr_at(s):
        if s < warm:
            return hp["lr"] * (s + 1) / warm
        frac = (s - warm) / max(1, a.steps - warm)
        return hp["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))

    cfg = Config.small_run(seed=a.seed)
    if hasattr(cfg, "mode"):
        cfg.mode = "shadow"
    guard = RunGuard(model, opt, cfg, audit_path=out / "runguard.jsonl", run_name=f"fa-{a.arch}-s{a.seed}",
                     meta={"study": "false_alarms", "arch": a.arch, "seed": a.seed, "steps": a.steps,
                           "device": a.device,
                           "params": sum(p.numel() for p in model.parameters()), "lr": hp["lr"],
                           "betas": list(hp["betas"]), "corpus": corpus})
    t0 = time.time()
    would_halt = []
    losses = np.zeros(a.steps, dtype=np.float32)
    gnorms = np.zeros(a.steps, dtype=np.float32)
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = batch()
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        guard.after_backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d = guard.step(loss, step, grad_norm=gn)
        losses[step], gnorms[step] = float(loss), float(gn)
        if d.action in ("rollback", "restart", "stop") and (not would_halt or would_halt[-1][1] != d.incident):
            would_halt.append((step, d.incident, d.action, d.classification))
        if step % 1000 == 0 and step > 0:
            guard.on_checkpoint(step, f"virtual/step{step}")
        if step % 2000 == 0:
            print(f"{a.arch} s{a.seed} step {step} loss {float(loss):.4f} {d.action} {time.time() - t0:.0f}s",
                  flush=True)
    guard.close(report=False)
    np.savez_compressed(out / "series.npz", loss=losses, grad_norm=gnorms)
    res = {"arch": a.arch, "seed": a.seed, "device": a.device, "steps": a.steps, "seconds": round(time.time() - t0),
           "burn_in": cfg.burn_in, "corpus": corpus,
           "integrity_sampled_elements": guard.integrity.sampled_elements,
           "alarms": guard.monitor.n_alarms,
           "incidents": [(i.id, i.opened_step, i.trigger, i.classification, i.action) for i in guard.incidents],
           "would_halt": would_halt, "integrity_violations": len(guard.integrity.violations),
           "integrity_checked_steps": guard.integrity.checked_steps,
           "checkpoints": len(guard.monitor.checkpoints),
           "checkpoints_verified": sum(1 for c in guard.monitor.checkpoints if c.get("verified")),
           "final_loss": float(loss), "provenance": provenance()}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
