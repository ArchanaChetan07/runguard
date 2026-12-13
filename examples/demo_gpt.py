"""RunGuard demo: a small byte-level GPT that meets three failures.

    python examples/demo_gpt.py --device cuda --out runs/demo

  step 1500  a corrupted data shard (20 batches of shuffled bytes)  -> expect: recoverable spike, continue
  step 2200  the learning rate is set 30x too high (bad config)     -> expect: divergence, roll back
  step 3000  one bit flips in Adam's momentum (silent corruption)    -> expect: corruption, restart

Checkpoints are full-state (`guard.capture`: model, optimizer, every RNG, the
data generator's position; the learning rate is a pure function of the step),
hashed after saving (`guard.checkpoint_saved`). The loop runs RunGuard in
enforce mode and acts on its decisions itself: on `rollback` / `restart` it
asks for a recovery plan (`guard.plan_recovery`: the target checkpoint is
re-hashed and checked before anything is loaded), undoes the cause (the demo's
stand-in for an operator fixing the config or replacing the node), restores
through `guard.restore` (every component checked against its digest) and
repositions the data. RunGuard then compares the first 20 losses after the
restore with the original run's ("rollback check", extended up to 200 more
losses while they stay bit-exact). The run ends with the recovery report next
to the audit log and <out>/summary.json (outcomes + provenance).

Data: random 128-byte windows of the first 40 MB of enwik8
(`python examples/get_corpus.py`), or --corpus FILE.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import load_corpus, provenance  # noqa: E402
from runguard import Config, RunGuard  # noqa: E402


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).unbind(2)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, d=128, L=4, h=4, T=128, V=256):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(L))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, V, bias=False)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, 0, 0.02)

    def forward(self, idx):
        x = self.wte(idx) + self.wpe(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/demo")
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ckpt-every", type=int, default=250)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    for f in [out / "runguard.jsonl", *out.glob("ckpt/*.pt")]:
        f.unlink(missing_ok=True)

    torch.manual_seed(0)
    data, corpus = load_corpus(a.corpus)
    dev = torch.device(a.device)
    T, B = 128, 16
    model = GPT(T=T).to(dev)
    print(f"model: {sum(q.numel() for q in model.parameters()) / 1e6:.2f}M parameters on {dev}", flush=True)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    other = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(1)

    def lr_at(step):
        return a.lr * min(1.0, (step + 1) / 200)

    cfg = Config.small_run(burn_in=800, mode="enforce")  # the demo acts on decisions
    guard = RunGuard(model, opt, cfg, audit_path=out / "runguard.jsonl", run_name="demo-gpt",
                     meta={"model": "byte GPT d=128 L=4", "device": str(dev)})
    faults = {"shard": 1500, "lr": 2200, "bitflip": 3000}
    fixed = set()
    lr_mult = 1.0
    step, t0 = 0, time.time()
    log = []
    while step < a.steps:
        i = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
        xy = torch.stack([data[j: j + T + 1] for j in i.tolist()]).long()
        if faults["shard"] <= step < faults["shard"] + 20 and "shard" not in fixed:
            xy = xy[:, torch.randperm(T + 1, generator=gen)]  # corrupted shard: bytes shuffled
        if step == faults["lr"] and "lr" not in fixed:
            lr_mult = 30.0  # someone edits the schedule
        for g in opt.param_groups:
            g["lr"] = lr_at(step) * lr_mult
        xy = xy.to(dev)
        logits = model(xy[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), xy[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        guard.after_backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if step == faults["bitflip"] and "bitflip" not in fixed:
            # one bit of one momentum element flips in memory (exponent bit 30): x -> x * 2^128
            m = opt.state[model.blocks[1].qkv.weight]["exp_avg"]
            m.view(-1)[1234:1235].view(torch.int32).bitwise_xor_(1 << 30)
        opt.step()
        d = guard.step(loss, step, grad_norm=gn)
        log.append((step, float(loss), d.action))
        if d.halt:
            print(f"step {step}: {d.action.upper()} ({d.classification}): {d.reason}", flush=True)
            if d.action == "stop":
                print("RunGuard asks for an operator; stopping")
                break
            plan = guard.plan_recovery()      # re-hashes the target on disk before anything is loaded
            for c in plan["checks"]:
                print(f"  pre-flight {Path(c.get('path') or '?').name}: " + ("ok: " + "; ".join(c.get("notes", []))
                                                                   if c["ok"] else f"REJECTED: {c.get('why')}"))
            if not plan["ok"]:
                print(f"  no usable checkpoint ({plan['reason']}); stopping")
                break
            tgt = plan["target"]
            payload = guard.load_checkpoint(plan)   # checks the bytes it loads; tensors only
            # the operator's fix: restore the schedule / replace the node
            if d.classification == "divergence":
                lr_mult, _ = 1.0, fixed.add("lr")
            elif d.classification == "optimizer_state_corruption":
                fixed.add("bitflip")
            r = guard.restore(payload)
            gen.set_state(r["data"]["gen"])   # back to the data position of the checkpoint
            print(f"  restored step {tgt['step']}: " + ", ".join(f"{k} {v.split(' (')[0]}" for k, v in
                                                                r["components"].items()), flush=True)
            step = tgt["step"] + 1
            continue
        if step % a.ckpt_every == 0 and step > 0:
            path = out / "ckpt" / f"step{step:06d}.pt"
            torch.save(guard.capture(step, path, data_state={"gen": gen.get_state()}), path)
            guard.checkpoint_saved(path)
        if step % 500 == 0:
            print(f"step {step} loss {float(loss):.3f} {d.action} {time.time() - t0:.0f}s", flush=True)
        step += 1
    report = guard.close()
    print(f"done in {time.time() - t0:.0f}s; {len(log)} steps run ({len(log) - a.steps} repeated after "
          f"restores); incidents: {[(i.id, i.classification, i.action) for i in guard.incidents]}")
    for c in guard.monitor.rollback_checks:
        print(f"rollback check after restoring step {c.get('checkpoint_step')}: {c['verdict']} "
              f"({c.get('why', '')})")
    print(f"report: {report}")
    summary = {"steps": a.steps, "steps_run": len(log), "seconds": round(time.time() - t0), "corpus": corpus,
               "faults": faults, "incidents": [{"id": i.id, "opened": i.opened_step, "trigger": i.trigger,
                                                "classification": i.classification, "action": i.action}
                                               for i in guard.incidents],
               "rollback_checks": [{k: c.get(k) for k in ("checkpoint_step", "verdict", "compared",
                                                          "worst_rel_diff", "why")}
                                   for c in guard.monitor.rollback_checks],
               "checkpoints": len(guard.monitor.checkpoints),
               "checkpoints_verified": sum(1 for c in guard.monitor.checkpoints if c.get("verified")),
               "final_loss": log[-1][1] if log else None, "provenance": provenance()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
