"""Distributed fault scenarios: run on a multi-GPU node with NCCL, or locally with gloo.

  multi-GPU (one scenario per launch):
    torchrun --nproc_per_node=8 examples/multigpu_faults.py --scenario dead --backend nccl --out runs/mg
  local, every scenario (spawns the ranks itself):
    python examples/multigpu_faults.py --spawn 2 --backend gloo --device cuda --scenario all --out runs/mg

A byte-level GPT (d=128, L=4) under DDP; RunGuard in enforce mode with
integrity checks every step and replica checks every 50 steps; heartbeat 1 s,
stall timeout 15 s. Scenarios and what must happen:

  clean      300 steps, no violation, ranks agree on every decision; a full-state
             checkpoint at 200 passes the pre-flight check, is restored in place, and
             the next 20 losses reproduce the original run (exact or within 1e-3)
  bitflip    rank (W-1) flips an exponent bit of one Adam momentum element after
             step 150 -> restart at 151 naming rank W-1, on every rank (target: the
             full-state checkpoint saved at 100; without one, enforce mode stops)
  gradient   rank (W-1) adds 1e-3 to one gradient after the all-reduce at step 150
             -> its replica differs -> restart at 150 (a replica-check step) naming W-1
  dead       rank (W-1) exits at step 100 -> every survivor reports it unresponsive
  hung       rank (W-1) sleeps 45 s at step 100 (outside any collective) -> every
             survivor reports it alive but not in the collective, with its location
  recover    the bitflip fault, then the recovery: full-state checkpoint at step 100;
             restart at 151 naming W-1 on every rank; every rank asks for a recovery
             plan (the checkpoint is re-hashed first), restores step 100 through
             guard.restore (nothing incomplete), and trains to step 300: no further
             incident, the rollback check exact or close on every rank, and the final
             weights bitwise identical across ranks

Every rank writes <out>/<scenario>/rank<r>.json; rank 0 prints PASS / FAIL and
writes <out>/<scenario>/summary.json (verdict + provenance).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402

SCENARIOS = ("clean", "bitflip", "gradient", "dead", "hung", "recover")


def worker(rank: int, world: int, a, scenario: str, port: int | None = None):
    from false_alarms import GPT

    from runguard import Config, RunGuard
    from runguard.state import digest

    if port is not None:
        os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
                           "WORLD_SIZE": str(world), "USE_LIBUV": "0"})
    if a.device == "cuda":
        dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count())
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")
    dist.init_process_group(a.backend, rank=rank, world_size=world, timeout=timedelta(seconds=120))
    out = Path(a.out) / scenario
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        for f in out.glob("*"):
            if f.is_file():
                f.unlink()
    dist.barrier()
    torch.manual_seed(0)
    model = GPT(T=64).to(dev)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    cfg = Config.small_run(burn_in=150, mode="enforce", replica_check_every=50, heartbeat_s=1.0,
                           stall_timeout_s=15.0)
    guard = RunGuard(model, opt, cfg, audit_path=out / "runguard.jsonl", run_name=f"mg-{scenario}",
                     meta={"backend": a.backend, "device": str(dev), "world": world})
    gen = torch.Generator().manual_seed(1000 + rank)
    data = torch.randint(0, 256, (1 << 20,), generator=torch.Generator().manual_seed(5), dtype=torch.long)
    bad = world - 1
    res = {"rank": rank, "scenario": scenario, "decisions": [], "reports": []}

    def save():
        res["reports"] = list(guard.liveness.reports) if guard.liveness else []
        (out / f"rank{rank}.json").write_text(json.dumps(res, default=str))

    if guard.liveness is not None:
        orig = guard.liveness.on_report

        def on_report(rep):
            orig(rep)
            if rep["kind"] in ("stall", "failure"):   # a job would abort here and let the scheduler restart it
                save()
                time.sleep(3 * cfg.heartbeat_s)
                os._exit(0)
        guard.liveness.on_report = on_report

    def batch():
        i = torch.randint(0, len(data) - 65, (16,), generator=gen)
        xy = torch.stack([data[j: j + 65] for j in i.tolist()]).to(dev)
        return xy[:, :-1], xy[:, 1:]

    steps = 300
    try:
        step = 0
        while step < steps:
            if scenario == "dead" and rank == bad and step == 100:
                os._exit(0)
            if scenario == "hung" and rank == bad and step == 100:
                time.sleep(45)
            x, y = batch()
            loss = F.cross_entropy(ddp(x).reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if scenario == "gradient" and rank == bad and step == 150:
                model.head.weight.grad.view(-1)[7] += 1e-3
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if scenario in ("bitflip", "recover") and rank == bad and step == 151 and "restore" not in res:
                m = opt.state[model.blocks[1].qkv.weight]["exp_avg"]
                m.view(-1)[1234:1235].view(torch.int32).bitwise_xor_(1 << 30)
            opt.step()
            d = guard.step(loss, step, grad_norm=gn)
            res["decisions"].append([d.step, d.action, d.incident, d.classification, d.suspect_ranks])
            if d.halt and scenario == "recover" and "restore" not in res:
                plan = guard.plan_recovery()      # every rank re-hashes the target before loading it
                res["plan_ok"] = bool(plan["ok"])
                if not plan["ok"]:
                    break
                payload = guard.load_checkpoint(plan)   # the bytes checked are the bytes loaded
                r = guard.restore(payload)        # strict: the faulty node is "replaced": no new bit flip
                gen.set_state(r["data"]["gen"])
                res["restore"], res["incomplete"] = r["components"], r["incomplete"]
                step = plan["target"]["step"] + 1
                continue
            if d.halt:
                break
            # enforce mode recovers only to complete, hashed checkpoints: every scenario that
            # expects a recovery decision saves one
            if (scenario == "clean" and step == 200) or (scenario in ("recover", "bitflip", "gradient") and step == 100):
                path = out / f"ckpt{step}.pt"
                payload = guard.capture(step, path, data_state={"gen": gen.get_state()})
                if rank == 0:
                    torch.save(payload, path)
                dist.barrier()
                guard.checkpoint_saved(path)
            if scenario == "clean" and step == 260 and "restore" not in res:
                # an operator-initiated rollback to 200, through the controlled path
                rec = guard.monitor.checkpoints[-1]
                payload = guard.load_checkpoint(rec)
                r = guard.restore(payload)
                gen.set_state(r["data"]["gen"])
                res["restore"] = r["components"]
                step = 201
                continue
            step += 1
    except Exception as e:  # noqa: BLE001
        res["failure"] = guard.record_failure(e)
        save()
        os._exit(0)
    res["rollback_checks"] = guard.monitor.rollback_checks
    res["violations"] = len(guard.integrity.violations)
    res["final_weights_sha256"] = digest(model.state_dict())
    save()
    guard.close(report=rank == 0)
    dist.barrier()
    dist.destroy_process_group()


def judge(scenario: str, out: Path, world: int) -> tuple[bool, str]:
    rs = {int(f.stem[4:]): json.loads(f.read_text()) for f in out.glob("rank*.json")}
    bad = world - 1
    last = {r: x["decisions"][-1] if x["decisions"] else None for r, x in rs.items()}
    if scenario == "clean":
        agree = len({json.dumps(x["decisions"]) for x in rs.values()}) == 1
        chk = [x.get("rollback_checks", [{}])[-1].get("verdict") for x in rs.values()]
        ok = agree and all(x.get("violations") == 0 for x in rs.values()) and all(c in ("exact", "close") for c in chk) \
            and not any(d[1] in ("rollback", "restart", "stop") for d in rs[0]["decisions"])
        return ok, f"ranks agree={agree}, rollback check {chk}, restore {rs[0].get('restore')}"
    if scenario == "recover":
        halt = [d for x in rs.values() for d in x["decisions"] if d[1] in ("rollback", "restart", "stop")]
        first = {r: next((d for d in x["decisions"] if d[1] in ("restart", "rollback", "stop")), None)
                 for r, x in rs.items()}
        chk = {r: (x.get("rollback_checks") or [{}])[-1].get("verdict") for r, x in rs.items()}
        ends = {r: x["decisions"][-1][:2] if x["decisions"] else None for r, x in rs.items()}
        same = len({x.get("final_weights_sha256") for x in rs.values()}) == 1
        ok = (len(rs) == world and len(halt) == world
              and all(f is not None and (f[0], f[1], f[3], f[4]) == (151, "restart", "optimizer_state_corruption",
                                                                     [bad]) for f in first.values())
              and all(x.get("plan_ok") and x.get("incomplete") == [] for x in rs.values())
              and all(c in ("exact", "close") for c in chk.values())
              and all(e == [299, "continue"] for e in ends.values()) and same)
        return ok, (f"restart per rank {first}; plan ok {[x.get('plan_ok') for x in rs.values()]}; incomplete "
                    f"{[x.get('incomplete') for x in rs.values()]}; rollback check {chk}; last decision {ends}; "
                    f"final weights identical across ranks: {same}")
    if scenario in ("bitflip", "gradient"):
        want = (151, "restart", "optimizer_state_corruption") if scenario == "bitflip" else \
            (150, "restart", "replica_inconsistency")
        ok = all(v is not None and (v[0], v[1], v[3]) == want and v[4] == [bad] for v in last.values())
        return ok, f"last decision per rank {last}"
    survivors = [r for r in range(world) if r != bad]
    reps = {r: [p for p in rs.get(r, {}).get("reports", []) if p["kind"] in ("stall", "failure")] +
            ([rs[r]["failure"]] if rs.get(r, {}).get("failure") else []) for r in survivors}
    first = {r: (v[0] if v else None) for r, v in reps.items()}
    ok = all(f is not None and f.get("suspects") == [bad] for f in first.values())
    if scenario == "hung":
        ok = ok and all(not f["peers"][str(bad)].get("in_comm") for f in first.values() if f)
    return ok, "; ".join(f"rank {r}: {f['diagnosis'] if f else 'NO REPORT'}" for r, f in first.items())


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=("all",) + SCENARIOS)
    ap.add_argument("--backend", default="nccl")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--spawn", type=int, default=0, help="spawn this many local ranks (else: launched by torchrun)")
    ap.add_argument("--out", default="runs/multigpu_faults")
    a = ap.parse_args()
    scenarios = SCENARIOS if a.scenario == "all" else (a.scenario,)
    if a.spawn:
        import torch.multiprocessing as mp
        rows = []
        for sc in scenarios:
            t0 = time.time()
            ctx = mp.spawn(worker, args=(a.spawn, a, sc, free_port()), nprocs=a.spawn, join=False)
            while not ctx.join():
                pass
            ok, why = judge(sc, Path(a.out) / sc, a.spawn)
            rows.append({"scenario": sc, "ok": ok, "detail": why, "seconds": round(time.time() - t0)})
            print(f"{sc:9s} {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f}s): {why}", flush=True)
        Path(a.out, "summary.json").write_text(json.dumps({"backend": a.backend, "device": a.device,
                                                           "world": a.spawn, "results": rows,
                                                           "provenance": provenance()}, indent=1))
        return 0 if all(r["ok"] for r in rows) else 1
    worker(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), a, scenarios[0])
    if int(os.environ["RANK"]) == 0:
        time.sleep(2)
        ok, why = judge(scenarios[0], Path(a.out) / scenarios[0], int(os.environ["WORLD_SIZE"]))
        print(f"{scenarios[0]} {'PASS' if ok else 'FAIL'}: {why}", flush=True)
        Path(a.out, scenarios[0], "summary.json").write_text(json.dumps(
            {"scenario": scenarios[0], "ok": ok, "detail": why, "backend": a.backend, "device": a.device,
             "world": int(os.environ["WORLD_SIZE"]), "provenance": provenance()}, indent=1, default=str))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
