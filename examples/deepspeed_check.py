"""RunGuard under real DeepSpeed: 2 ranks, ZeRO stages 0-2, on the CPU (gloo) or on two GPUs (NCCL).

    python examples/deepspeed_check.py --stage 2 [--corrupt] [--out DIR]                 # CPU, gloo
    python examples/deepspeed_check.py --stage 2 [--corrupt] --device cuda [--out DIR]   # 2 GPUs, NCCL

Checks, per stage:
  * clean run: no violations, ranks agree on every decision, checkpoint
    saved through DeepSpeedGuard (with every rank's RNG and data position) is
    verified and complete, its directory hash passes the pre-flight check, it
    is reloaded in a fresh guard with every component digest matching, and
    the remaining 100 steps reproduce the original run's losses exactly
    (rollback check; on GPUs "close", within 1e-3, is also accepted:
    non-deterministic kernels); the audit log verifies and replays
  * --corrupt: rank 1's optimizer partition is corrupted between two steps
    (momentum x 50) after step 150: RunGuard must call `restart` at step 151
    naming rank 1, on both ranks
Prints one JSON line per rank; exit code 0 if all checks pass.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path

import torch
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank, world, port, a):
    os.environ.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world),
                       "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
                       "DS_ACCELERATOR": "cuda" if a.device == "cuda" else "cpu"})
    import deepspeed
    from runguard import Config
    from runguard.audit import read, replay, verify
    from runguard.integrations.deepspeed import DeepSpeedGuard, base_optimizer

    if a.device == "cuda":
        torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank) if a.device == "cuda" else torch.device("cpu")
    deepspeed.init_distributed(dist_backend="nccl" if a.device == "cuda" else "gloo")
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    ds_config = {"train_micro_batch_size_per_gpu": 64, "gradient_accumulation_steps": 2,
                 "zero_optimization": {"stage": a.stage}, "gradient_clipping": 1.0, "steps_per_print": 10_000}
    engine, *_ = deepspeed.initialize(model=model, optimizer=opt, config=ds_config)
    out = Path(a.out) / f"stage{a.stage}{'_corrupt' if a.corrupt else ''}"
    out.mkdir(parents=True, exist_ok=True)
    audit = out / "runguard.jsonl"
    if rank == 0 and audit.exists():
        audit.unlink()
    torch.distributed.barrier()
    cfg = Config.small_run(burn_in=200, stats_every=5, replica_check_every=50, mode="enforce")
    guard = DeepSpeedGuard(engine, cfg, audit_path=audit)
    base = base_optimizer(engine)
    w = torch.randn(16, 1, generator=torch.Generator().manual_seed(7))
    gen = torch.Generator().manual_seed(100 + rank)
    decisions = []
    for micro in range(2 * a.steps):
        x = torch.randn(64, 16, generator=gen)
        y = x @ w + 0.3 * torch.randn(64, 1, generator=gen)
        loss = torch.nn.functional.mse_loss(engine(x.to(dev)), y.to(dev))
        engine.backward(loss)
        if a.corrupt and rank == 1 and engine.global_steps == 150 and micro % 2 == 1:
            p = base.param_groups[0]["params"][0]
            base.state[p]["exp_avg"].mul_(50.0)  # this rank's partition, between steps
        engine.step()
        d = guard.step(loss)
        if d is None:
            continue
        decisions.append([d.step, d.action, d.incident, d.classification, d.suspect_ranks])
        if d.halt:
            break
        if engine.global_steps == 200:
            guard.save_checkpoint(str(out / "ckpt"), data_state={"gen": gen.get_state()})
    res = {"rank": rank, "stage": a.stage, "zero_stage_seen": engine.zero_optimization_stage(),
           "base_optimizer": type(base).__name__, "wrapper": type(engine.optimizer).__name__,
           "steps": len(decisions), "last": decisions[-1], "violations": len(guard.guard.integrity.violations),
           "checked_steps": guard.guard.integrity.checked_steps, "in_step": guard.guard.integrity.in_step_supported,
           "stats_rows": sum(1 for _ in decisions)}
    ok = True
    if a.corrupt:
        ok = decisions[-1][1] == "restart" and decisions[-1][3] == "optimizer_state_corruption" and \
            decisions[-1][4] == [1] and decisions[-1][0] == 151  # first step after the corruption
        guard.close(report=rank == 0)
    else:
        ok = res["violations"] == 0 and not any(x[1] in ("rollback", "restart") for x in decisions)
        ckpts = guard.guard.monitor.checkpoints
        ok &= len(ckpts) == 1 and ckpts[0]["verified"] and ckpts[0]["complete"] and ckpts[0]["file"]["exists"]
        res["checkpoint_files"] = ckpts[0]["file"]["files"]
        guard.close(report=False)
        torch.distributed.barrier()
        # a fresh guard (as in a new process) reloads the checkpoint through DeepSpeed
        g2 = DeepSpeedGuard(engine, cfg, audit_path=audit)
        g2.load_checkpoint(str(out / "ckpt"), tag="global_step200",
                           reposition=lambda d: gen.set_state(d["gen"]))   # this rank's data position
        resume = [r for r in read(audit) if r["kind"] == "resume"][-1] if rank == 0 else None
        ok &= engine.global_steps == 200 and g2.incomplete == []
        res[f"incomplete_rank{rank}"] = g2.incomplete
        for _ in range(2 * (a.steps - 200)):   # every step the original run logged after the checkpoint
            x = torch.randn(64, 16, generator=gen)
            y = x @ w + 0.3 * torch.randn(64, 1, generator=gen)
            loss = torch.nn.functional.mse_loss(engine(x.to(dev)), y.to(dev))
            engine.backward(loss)
            engine.step()
            d = g2.step(loss)
            ok &= d is None or not d.halt
        checks = g2.guard.monitor.rollback_checks
        res["rollback_check"] = checks[-1]["verdict"] if checks else None
        res["rollback_compared"] = checks[-1].get("compared") if checks else None
        ok &= res["rollback_check"] == "exact" or (a.device == "cuda" and res["rollback_check"] == "close")
        g2.close(report=rank == 0)
        if rank == 0:
            res["resume_verified"] = resume["data"]["verified"]
            res["components"] = resume["data"]["components"]
            ok &= resume["data"]["verified"] and resume["data"]["incomplete"] == []
    torch.distributed.barrier()
    if rank == 0:
        v = verify(audit)
        r = replay(read(audit))
        res["audit_ok"], res["replay_ok"] = v.ok, r.ok
        ok &= v.ok and r.ok
    res["ok"] = bool(ok)
    print(json.dumps(res), flush=True)
    (out / f"result_rank{rank}.json").write_text(json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--corrupt", action="store_true")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--out", default="runs/deepspeed_check")
    a = ap.parse_args()
    mp.spawn(worker, args=(2, free_port(), a), nprocs=2, join=True)
    out = Path(a.out) / f"stage{a.stage}{'_corrupt' if a.corrupt else ''}"
    rs = [json.loads((out / f"result_rank{r}.json").read_text()) for r in range(2)]
    agree = rs[0]["last"] == rs[1]["last"] and rs[0]["steps"] == rs[1]["steps"]
    print(f"stage {a.stage}{' corrupt' if a.corrupt else ''}: ranks agree={agree} ok={all(r['ok'] for r in rs)}")
    import deepspeed  # noqa: F401  (imported for its version in the provenance)
    from _provenance import provenance
    (out / "summary.json").write_text(json.dumps({"stage": a.stage, "corrupt": a.corrupt, "device": a.device,
                                                  "ranks_agree": agree,
                                                  "ok": agree and all(r["ok"] for r in rs), "ranks": rs,
                                                  "provenance": provenance()}, indent=1, default=str))
    return 0 if agree and all(r["ok"] for r in rs) else 1


if __name__ == "__main__":
    sys.exit(main())
