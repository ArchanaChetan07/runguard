"""Distributed fault scenarios: run on a multi-GPU node with NCCL, or locally with gloo.

  multi-GPU (one scenario per launch):
    torchrun --nproc_per_node=8 examples/multigpu_faults.py --scenario dead --backend nccl --out runs/mg
  a restart scenario (torchrun is the supervisor that restarts the job):
    torchrun --nproc_per_node=4 --max-restarts=1 examples/multigpu_faults.py --scenario stepkill --backend nccl --out runs/mg
  worldsize under torchrun: two launches, the second on fewer ranks:
    torchrun --nproc_per_node=4 --max-restarts=0 examples/multigpu_faults.py --scenario worldsize ...   (exits 75)
    torchrun --nproc_per_node=2 examples/multigpu_faults.py --scenario worldsize --attempt 1 ...
  local, every scenario (spawns the ranks itself, and restarts them as torchrun --max-restarts would):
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

Restart scenarios. RunGuard restarts nothing: a supervisor does (torchrun --max-restarts,
or --spawn's own loop, which does what torchrun does: when a rank exits non-zero, stop
every rank and start them all again). The fault is injected in the first attempt only
(the faulty node is "replaced"). The restarted job continues the same audit log, asks
guard.resume_plan() what to resume from, loads it with guard.load_checkpoint() and
restores it with the strict guard.restore(). Each passes only if, besides what is listed,
the audit log verifies and replays, and the losses after the restart repeat the first
attempt's (bit for bit, or within 1e-3 relative) up to the fault, on every rank.

  savekill   full-state checkpoints: step 100 -> ckpt100.pt; steps 150 and 200 ->
             latest.pt (overwritten). Rank 0 is killed while torch.save is writing
             latest.pt at step 200, half-way through the file -> restart: step 200 has no
             file hash (never a candidate in enforce mode); the pre-flight re-hashes
             latest.pt, finds it changed since step 150 and rejects it; the plan falls back
             to step 100; restore complete; step 300 reached with identical weights on
             every rank
  stepkill   checkpoint at 100; rank W-1 is killed inside optimizer.step() at step 120,
             after AdamW has updated half of its tensors -> restart; the plan targets step
             100 (no recovery was pending); restore complete; step 300 reached with
             identical weights on every rank
  partialstep  checkpoint at 100; at step 120 AdamW raises on rank W-1 after updating
             half of its tensors, and the loop swallows the error and trains on ->
             RunGuard halts with a restart naming rank W-1, on every rank, by step 150
             (the next replica check) at the latest; every rank calls
             guard.exit_for_restart() (exit code 75) -> restart; resume_plan honours the
             restart the first attempt decided: step 100; step 300 reached as above
  timeout    checkpoint at 100; rank W-1 hangs at step 120 (outside any collective) for
             10x the process-group timeout (--pg-timeout, 20 s); RunGuard's stall timeout
             is 4x the PG timeout, so the PG timeout fires first. gloo: the survivors'
             collective raises; each records the failure (naming W-1) and exits with 75.
             NCCL: TORCH_NCCL_ASYNC_ERROR_HANDLING (--nccl-async-error-handling) decides
             whether the watchdog takes the process down or the error reaches the loop as
             with gloo -> restart; resume from step 100; step 300 reached as above
  hangrestart  as timeout, but the other way round: RunGuard's stall timeout (15 s) is
             below the PG timeout (120 s), as recommended. Every survivor's liveness
             report names W-1 as alive but not in the collective, and it exits with 75
             before the PG timeout -> restart; resume from step 100; step 300 reached
  worldsize  checkpoint at 100 on W ranks; at step 120 every rank exits for a restart
             (75); the job comes back on --restart-world ranks (W/2) -> the plan targets
             step 100 and its file checks pass, but the strict restore raises RestoreError
             ("world size") on every rank before anything is loaded; the checkpoint is
             rejected, and a second resume_plan finds nothing usable: an operator decides

Every rank writes <out>/<scenario>/rank<r>.json (rank<r>.attempt<k>.json after a restart);
rank 0 prints PASS / FAIL and writes <out>/<scenario>/summary.json (verdict + provenance).
Host names and the repository / home paths are replaced by <host>, <repo>, ~ in these files
(the audit log is hash-chained and keeps them: review it before sharing it).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import socket
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch._dynamo  # noqa: F401  # eagerly: imported lazily (DDP's constructor) while NCCL's
#   debug dump of a failed attempt ran, it raised ImportError (IndentedBuffer, torch 2.11)
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import clean_path, provenance  # noqa: E402

SCENARIOS = ("clean", "bitflip", "gradient", "dead", "hung", "recover")
RESTART_SCENARIOS = ("savekill", "stepkill", "partialstep", "timeout", "hangrestart", "worldsize")
FAULT_STEP = {"savekill": 200, "stepkill": 120, "partialstep": 120, "timeout": 120, "hangrestart": 120,
              "worldsize": 120}


def hard_kill() -> None:
    """Die at once, as SIGKILL, the OOM killer or a lost node would: no Python cleanup, nothing flushed."""
    if os.name == "nt":
        os.kill(os.getpid(), 9)          # TerminateProcess, exit code 9
    else:
        import signal
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(60)


class DiesMidWrite:
    """A file torch.save writes through: after `limit` bytes the process is killed, leaving the
    partial file on disk, as a rank killed while its checkpoint is being written would."""

    def __init__(self, path, limit: int, before_kill=None):
        self.f, self.n, self.limit, self.before_kill = open(path, "wb"), 0, int(limit), before_kill

    def write(self, b) -> int:
        b = memoryview(b).cast("B")
        if self.n + len(b) >= self.limit:
            self.f.write(b[: self.limit - self.n])
            self.f.flush()
            if self.before_kill:
                self.before_kill(self.limit)
            hard_kill()
        self.f.write(b)
        self.n += len(b)
        return len(b)

    def flush(self) -> None:
        self.f.flush()


@contextlib.contextmanager
def adam_fails_halfway(then):
    """Inside optimizer.step(): torch's Adam / AdamW update is applied to the first half of the
    tensors, then `then(done, total)` runs (kill the process, or raise), as a failure part-way
    through the step would leave it. Patches the update functions the optimizer dispatches to."""
    import torch.optim.adam as adam_mod
    import torch.optim.adamw as adamw_mod
    patched = []
    for mod, name in ((adam_mod, "_single_tensor_adam"), (adam_mod, "_multi_tensor_adam"),
                      (adamw_mod, "_single_tensor_adamw"), (adamw_mod, "_multi_tensor_adamw")):
        orig = getattr(mod, name, None)
        if orig is None:
            continue

        def cut(params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps, *args, _orig=orig, **kw):
            k = len(params) // 2
            _orig(params[:k], grads[:k], exp_avgs[:k], exp_avg_sqs[:k], max_exp_avg_sqs[:k], state_steps[:k],
                  *args, **kw)
            then(k, len(params))
        setattr(mod, name, cut)
        patched.append((mod, name, orig))
    try:
        yield
    finally:
        for mod, name, orig in patched:
            setattr(mod, name, orig)


def scrub(obj):
    """Host names out of liveness reports: they identify the machine."""
    if isinstance(obj, dict):
        return {k: ("<host>" if k == "host" and v else scrub(v)) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    return obj


def publishable(text: str) -> str:
    text = clean_path(text)
    host = socket.gethostname()
    return text.replace(host, "<host>") if len(host) >= 4 else text


def plan_summary(plan: dict) -> dict:
    tgt = plan.get("target") or {}
    return {"ok": bool(plan.get("ok")), "action": plan.get("action"), "reason": plan.get("reason"),
            "target_step": tgt.get("step"), "target_path": tgt.get("path"),
            "pending": plan.get("pending"), "restarted_process": plan.get("restarted_process"),
            "checks": [[c.get("checkpoint_step"), c.get("path"), c.get("ok"), c.get("why")]
                       for c in plan.get("checks", [])]}


def worker(rank: int, world: int, a, scenario: str, port: int | None = None, attempt: int = 0):
    from false_alarms import GPT

    from runguard import Config, RunGuard
    from runguard.guard import CheckpointError, RestoreError, hash_path
    from runguard.state import digest

    restart = scenario in RESTART_SCENARIOS
    if port is not None:
        os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank),
                           "WORLD_SIZE": str(world), "USE_LIBUV": "0"})
    if scenario == "timeout" and a.nccl_async_error_handling is not None:
        os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = str(a.nccl_async_error_handling)
    if a.device == "cuda":
        dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)) % torch.cuda.device_count())
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")
        if restart:
            # one thread per rank: with several, torch 2.10's CPU AdamW left DDP replicas bitwise
            # different after identical all-reduced gradients (the replica check flagged step 0)
            torch.set_num_threads(1)
    pg_timeout = a.pg_timeout if scenario == "timeout" else 120.0
    if port is None and "TORCHELASTIC_RESTART_COUNT" in os.environ:
        # torchrun keeps its store across restarts; a restarted attempt found the dead attempt's
        # peer addresses in it (gloo: "connectFullMesh ... Connection refused"; NCCL across two
        # agents: "socketPollConnect ... refused"). Every launch of the group gets its own key
        # prefix, from a counter in the store. The same counter numbers the attempt:
        # TORCHELASTIC_RESTART_COUNT cannot, as only the agent whose worker failed counts the
        # restart, and ranks that disagree on it run different code (seen with two agents)
        store = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]), is_master=False,
                              timeout=timedelta(seconds=300))
        generation = (store.add(f"multigpu_faults/launches/{world}", 1) - 1) // world
        attempt += generation
        dist.init_process_group(a.backend, store=dist.PrefixStore(f"launch{generation}", store), rank=rank,
                                world_size=world, timeout=timedelta(seconds=pg_timeout))
    else:
        dist.init_process_group(a.backend, rank=rank, world_size=world, timeout=timedelta(seconds=pg_timeout))
    out = Path(a.out) / scenario
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0 and attempt == 0:
        for f in out.glob("*"):
            if f.is_file():
                f.unlink()
    dist.barrier()
    torch.manual_seed(0)
    model = GPT(T=64).to(dev)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == "cuda" else None)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    stall = 4 * pg_timeout if scenario == "timeout" else 15.0
    cfg = Config.small_run(burn_in=150, mode="enforce", replica_check_every=50, heartbeat_s=1.0,
                           stall_timeout_s=stall)
    guard = RunGuard(model, opt, cfg, audit_path=out / "runguard.jsonl", run_name=f"mg-{scenario}",
                     meta={"backend": a.backend, "device": str(dev), "world": world, "attempt": attempt})
    gen = torch.Generator().manual_seed(1000 + rank)
    data = torch.randint(0, 256, (1 << 20,), generator=torch.Generator().manual_seed(5), dtype=torch.long)
    bad = world - 1
    res = {"rank": rank, "scenario": scenario, "attempt": attempt, "world": world, "backend": a.backend,
           "decisions": [], "reports": []}
    if restart:
        res["losses"] = []
    if scenario in ("timeout", "hangrestart"):
        res["pg_timeout_s"], res["stall_timeout_s"] = pg_timeout, stall
        res["nccl_async_error_handling"] = os.environ.get("TORCH_NCCL_ASYNC_ERROR_HANDLING")
    rank_file = out / (f"rank{rank}.json" if attempt == 0 else f"rank{rank}.attempt{attempt}.json")
    inject = attempt == 0 and (rank == bad or scenario == "worldsize")

    def save():
        res["reports"] = scrub(list(guard.liveness.reports)) if guard.liveness else []
        rank_file.write_text(publishable(json.dumps(res, default=str)))

    def leave(why: dict, code: int = 75):
        """Exit so that the supervisor restarts the job (RunGuard's exit_for_restart)."""
        res["exit"] = {"code": code, "step": guard._step, "time": time.time(), **scrub(why)}
        save()
        guard.exit_for_restart(why, code=code)

    if guard.liveness is not None:
        orig = guard.liveness.on_report

        def on_report(rep):
            orig(rep)
            if rep["kind"] in ("stall", "failure"):   # a job would abort here and let the scheduler restart it
                if restart:
                    leave({"kind": rep["kind"], "error": rep.get("error"), "suspects": rep.get("suspects"),
                           "diagnosis": rep.get("diagnosis")})
                save()
                # exit a little later, and return now: this runs in RunGuard's heartbeat thread,
                # which must keep beating while slower survivors finish their own diagnosis
                # (blocked here, this rank looked dead to them)
                threading.Timer(20 * cfg.heartbeat_s, os._exit, args=(0,)).start()
        guard.liveness.on_report = on_report

    def batch():
        i = torch.randint(0, len(data) - 65, (16,), generator=gen)
        xy = torch.stack([data[j: j + 65] for j in i.tolist()]).to(dev)
        return xy[:, :-1], xy[:, 1:]

    def checkpoint(step, name, writer=None):
        path = out / name
        payload = guard.capture(step, path, data_state={"gen": gen.get_state()})
        if rank == 0:
            torch.save(payload, path if writer is None else writer(path))
        if a.replicate_checkpoints:   # nodes without a shared file system: rank 0's file, on every node
            blob = [path.read_bytes() if rank == 0 else None]
            dist.broadcast_object_list(blob, src=0, device=dev if a.backend == "nccl" else None)
            if rank != 0 and int(os.environ.get("LOCAL_RANK", rank)) == 0:
                path.write_bytes(blob[0])
        dist.barrier()
        guard.checkpoint_saved(path)

    steps = 300
    step = 0
    if restart and attempt > 0:
        # a restarted process: what to resume from comes from the audit log it continues
        if scenario == "savekill" and rank == 0:
            info = hash_path(out / "latest.pt")
            try:
                torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
                err = None
            except Exception as e:  # noqa: BLE001 - the evidence that the file is partial
                err = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            res["partial_file"] = {"bytes": info["bytes"], "sha256": info["sha256"], "torch_load": err}
        plan = guard.resume_plan()
        res["plan"] = plan_summary(plan)
        res["plan_ok"] = bool(plan["ok"])
        res["state_before"] = digest(model.state_dict())
        refusal = None
        if plan["ok"]:
            try:
                payload = guard.load_checkpoint(plan)
                r = guard.restore(payload)
            except (CheckpointError, RestoreError) as e:
                refusal = {"error": type(e).__name__, "problems": getattr(e, "problems", [str(e)]),
                           "loaded": getattr(e, "loaded", None)}
        if not plan["ok"] or refusal is not None:
            res["refused"] = refusal
            res["state_unchanged"] = digest(model.state_dict()) == res["state_before"]
            if refusal is not None:   # what is left after the refusal
                res["plan_after_refusal"] = plan_summary(guard.resume_plan())
            # a real job exits here with a code its supervisor does not retry
            res["stopped"] = "no usable checkpoint: an operator decides"
            save()
            guard.close(report=rank == 0)
            dist.barrier()
            dist.destroy_process_group()
            return
        gen.set_state(r["data"]["gen"])
        res["restore"], res["incomplete"], res["verified"] = r["components"], r["incomplete"], r["verified"]
        step = plan["target"]["step"] + 1
    try:
        while step < steps:
            if scenario == "dead" and rank == bad and step == 100:
                os._exit(0)
            if scenario == "hung" and rank == bad and step == 100:
                time.sleep(45)
            if restart and attempt == 0 and step == FAULT_STEP[scenario]:
                save()                    # the first attempt's losses, for the comparison after the restart
                if scenario in ("timeout", "hangrestart") and rank == bad:
                    res["hang"] = {"step": step, "time": time.time(), "seconds": 10 * max(pg_timeout, stall)}
                    save()
                    time.sleep(10 * max(pg_timeout, stall))     # the supervisor ends it
                if scenario == "worldsize":
                    leave({"kind": "operator", "reason": "restart on fewer ranks (a node was taken out)"})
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
            if inject and scenario in ("stepkill", "partialstep") and step == FAULT_STEP[scenario]:
                res["losses"].append([step, float(loss.detach())])

                def then(done, total, _sc=scenario, _step=step):
                    res["step_fault"] = {"step": _step, "tensors_updated": done, "tensors": total}
                    if _sc == "stepkill":
                        save()
                        hard_kill()
                    raise RuntimeError(f"injected: optimizer.step failed after {done} of {total} tensors")
                try:
                    with adam_fails_halfway(then):
                        opt.step()
                except RuntimeError as e:     # a loop that logs the error and trains on
                    res["step_fault"]["swallowed"] = str(e)
            else:
                opt.step()
                if restart:
                    res["losses"].append([step, float(loss.detach())])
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
            if d.halt and restart:
                leave({"kind": "decision", "action": d.action, "step": d.step, "incident": d.incident,
                       "classification": d.classification, "suspects": d.suspect_ranks})
            if d.halt:
                break
            # enforce mode recovers only to complete, hashed checkpoints: every scenario that
            # expects a recovery decision saves one
            if (scenario == "clean" and step == 200) or \
                    (scenario in ("recover", "bitflip", "gradient") + RESTART_SCENARIOS and step == 100):
                checkpoint(step, f"ckpt{step}.pt")
            if scenario == "savekill" and step in (150, 200):
                writer = None
                if attempt == 0 and step == 200:
                    save()

                    def writer(path):
                        def before_kill(n):
                            res["killed_while_saving"] = {"step": 200, "path": "latest.pt", "bytes_written": n,
                                                          "bytes_at_step_150": size}
                            save()
                        size = os.path.getsize(path)        # latest.pt as saved at step 150
                        return DiesMidWrite(path, size // 2, before_kill)
                checkpoint(step, "latest.pt", writer)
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
        res["failure"] = scrub(guard.record_failure(e))
        if restart:
            leave({"kind": "failure", "error": f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}",
                   "suspects": res["failure"].get("suspects"), "diagnosis": res["failure"].get("diagnosis")})
        save()
        time.sleep(20 * cfg.heartbeat_s)      # keep beating while slower survivors diagnose (one met its
        #                                       error 7.5 s after the others: gloo, torchrun, 4 ranks)
        os._exit(0)
    res["rollback_checks"] = guard.monitor.rollback_checks
    res["violations"] = len(guard.integrity.violations)
    res["final_weights_sha256"] = digest(model.state_dict())
    save()
    guard.close(report=rank == 0)
    dist.barrier()
    dist.destroy_process_group()


def judge(scenario: str, out: Path, world: int) -> tuple[bool, str]:
    rs = {int(m[1]): json.loads(f.read_text()) for f in out.glob("rank*.json")
          if (m := re.fullmatch(r"rank(\d+)\.json", f.name))}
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


def load_attempts(out: Path) -> dict[int, dict[int, dict]]:
    """{attempt: {rank: that rank's result}}."""
    by: dict[int, dict[int, dict]] = {}
    for f in out.glob("rank*.json"):
        m = re.fullmatch(r"rank(\d+)(?:\.attempt(\d+))?\.json", f.name)
        if m:
            by.setdefault(int(m[2] or 0), {})[int(m[1])] = json.loads(f.read_text())
    return by


def repeat_check(first: dict, again: dict, after: int, upto: int, n_close: int = 20) -> tuple[str, int, float]:
    """The restarted attempt's losses against the first attempt's, for steps after the restored
    checkpoint up to the fault, by RunGuard's rollback-check rule: exact (every one bit for bit),
    close (not exact, the first `n_close` within 1e-3 relative: trajectories that are not
    bit-exact drift apart), mismatch, no_reference. Returns (verdict, compared, worst relative
    difference over the steps the verdict rests on)."""
    ref = {s: v for s, v in first.get("losses", [])}
    pairs = sorted((s, ref[s], v) for s, v in again.get("losses", []) if after < s <= upto and s in ref)
    if not pairs:
        return "no_reference", 0, math.nan
    if all(g == e for _, e, g in pairs):
        return "exact", len(pairs), 0.0
    head = pairs[:n_close]
    worst = max(abs(g - e) / max(abs(e), 1e-12) for _, e, g in head)
    return ("close" if worst <= 1e-3 else "mismatch"), len(head), worst


def judge_restart(scenario: str, out: Path, world: int, attempts: list[dict] | None = None) -> tuple[bool, str]:
    """Restart scenarios: how the first attempt ended, what the restarted job planned, and how it ended."""
    from runguard.audit import read, replay, verify
    by = load_attempts(out)
    if not by:
        return False, "no results"
    bad, k = world - 1, max(by)
    first, final = by.get(0, {}), by[k]
    log = out / "runguard.jsonl"
    v = verify(log)
    rp = replay(read(log)) if v.ok else None
    audit_ok = v.ok and rp is not None and rp.ok
    notes = [f"attempts {k + 1}" + (f" (exit codes {[x['exit'] for x in attempts]})" if attempts else ""),
             f"audit log verifies={v.ok} replays={rp.ok if rp else None}"]
    checks = [audit_ok, k == 1, (not attempts) or (len(attempts) == 2 and attempts[0]["exit"] != 0)]
    plans = {r: x.get("plan") or {} for r, x in final.items()}
    target = {r: p.get("target_step") for r, p in plans.items()}
    if scenario == "worldsize":
        w1 = {x["world"] for x in final.values()}
        refused = {r: x.get("refused") or {} for r, x in final.items()}
        names = {r: any("world size" in p for p in f.get("problems", [])) for r, f in refused.items()}
        after = {r: (x.get("plan_after_refusal") or {}).get("ok") for r, x in final.items()}
        checks += [len(first) == world, all(x.get("exit", {}).get("code") == 75 for x in first.values()),
                   len(w1) == 1 and w1 != {world} and len(final) == next(iter(w1)),
                   all(p.get("ok") for p in plans.values()), all(t == 100 for t in target.values()),
                   all(f.get("error") == "RestoreError" and f.get("loaded") is False for f in refused.values()),
                   all(names.values()), all(x.get("state_unchanged") for x in final.values()),
                   all(a is False for a in after.values())]
        notes += [f"first attempt: {len(first)} ranks, exit codes {[x.get('exit', {}).get('code') for x in first.values()]}",
                  f"restarted on {sorted(w1)} ranks: plan target {target}",
                  f"restore refused: {sorted({p for f in refused.values() for p in f.get('problems', [])})[:2]}",
                  f"state unchanged {[x.get('state_unchanged') for x in final.values()]}",
                  f"plan after the refusal ok={list(after.values())}"]
        return all(checks), "; ".join(notes)
    # every other restart scenario resumes from step 100 and trains to the end
    ends = {r: x["decisions"][-1][:2] if x["decisions"] else None for r, x in final.items()}
    same = len({x.get("final_weights_sha256") for x in final.values()}) == 1
    rb = {r: (x.get("rollback_checks") or [{}])[-1].get("verdict") for r, x in final.items()}
    rep = {r: repeat_check(first.get(r, {}), x, 100, FAULT_STEP[scenario]) for r, x in final.items()}
    checks += [len(final) == world, all(p.get("ok") for p in plans.values()), all(t == 100 for t in target.values()),
               all(x.get("incomplete") == [] and x.get("verified") for x in final.values()),
               all(e == [299, "continue"] for e in ends.values()), same,
               all(x.get("violations") == 0 for x in final.values()),
               all(c != "mismatch" for c in rb.values()),
               all(v[0] in ("exact", "close") and v[1] >= 15 for v in rep.values())]
    if scenario == "savekill":
        r0 = first.get(0, {})
        pf = final.get(0, {}).get("partial_file") or {}
        ck = plans.get(0, {}).get("checks", [])
        checks += ["killed_while_saving" in r0, pf.get("torch_load") is not None,
                   len(ck) == 2 and ck[0][0] == 150 and ck[0][2] is False and "changed" in (ck[0][3] or "")
                   and ck[1][0] == 100 and ck[1][2] is True]
        notes += [f"rank 0 killed after {r0.get('killed_while_saving', {}).get('bytes_written')} bytes of latest.pt; "
                  f"torch.load of it: {pf.get('torch_load')}",
                  f"pre-flight: {[(c[0], c[1], c[2], (c[3] or '')[:70]) for c in ck]}"]
    elif scenario == "stepkill":
        sf = first.get(bad, {}).get("step_fault") or {}
        checks += [bool(sf), all(p.get("action") == "resume" for p in plans.values())]
        notes += [f"rank {bad} killed in optimizer.step at step {sf.get('step')} after {sf.get('tensors_updated')} "
                  f"of {sf.get('tensors')} tensors"]
    elif scenario == "partialstep":
        sf = first.get(bad, {}).get("step_fault") or {}
        ex = {r: x.get("exit") or {} for r, x in first.items()}
        halts = {(e.get("step"), e.get("action"), e.get("classification"), tuple(e.get("suspects") or ())) for e in ex.values()}
        h = next(iter(halts)) if len(halts) == 1 else None
        checks += ["swallowed" in sf, len(ex) == world, all(e.get("code") == 75 for e in ex.values()),
                   h is not None and h[1] in ("restart", "rollback") and h[3] == (bad,) and 120 <= h[0] <= 150,
                   all(p.get("action") == h[1] if h else False for p in plans.values())]
        notes += [f"rank {bad}: optimizer.step raised after {sf.get('tensors_updated')} of {sf.get('tensors')} tensors, "
                  f"swallowed", f"halt on every rank: {sorted(halts)}",
                  f"restart plan honoured: {[p.get('action') for p in plans.values()]}"]
    elif scenario in ("timeout", "hangrestart"):
        hang = first.get(bad, {}).get("hang") or {}
        ex = {r: x.get("exit") for r, x in first.items() if r != bad}
        rec = {r: e for r, e in ex.items() if e}
        lat = sorted(round(e["time"] - hang["time"], 1) for e in rec.values()) if hang else []
        named = all(e.get("suspects") == [bad] for e in rec.values())
        aeh = first.get(0, {}).get("nccl_async_error_handling")
        notes += [f"rank {bad} hung at step {hang.get('step')}; PG timeout {first.get(0, {}).get('pg_timeout_s')} s, "
                  f"stall timeout {first.get(0, {}).get('stall_timeout_s')} s; TORCH_NCCL_ASYNC_ERROR_HANDLING={aeh}",
                  f"survivors that recorded the failure and exited 75: {sorted(rec)} of {sorted(ex)}, "
                  f"after {lat} s, naming rank {bad}: {named}",
                  f"errors {sorted({(e.get('error') or '')[:90] for e in rec.values()})}"]
        checks += [bool(hang), named]
        pg, stall = first.get(0, {}).get("pg_timeout_s") or 0, first.get(0, {}).get("stall_timeout_s") or 0
        if scenario == "hangrestart":
            # RunGuard first: every survivor's stall report, before the PG timeout
            checks += [len(rec) == len(ex) == world - 1, all(e.get("kind") == "stall" for e in rec.values()),
                       all(stall <= x < pg for x in lat)]
        elif first.get(0, {}).get("backend") == "gloo":
            # gloo raises in the collective: every survivor records the failure and exits 75,
            # after the PG timeout and before RunGuard's own stall timeout
            checks += [len(rec) == len(ex) == world - 1, all(e.get("kind") == "failure" for e in rec.values()),
                       all(pg <= x < stall for x in lat)]
    notes += [f"plan target {target}", f"restore incomplete {[x.get('incomplete') for x in final.values()]}",
              f"RunGuard rollback check {rb}",
              f"losses after the restart vs the first attempt (verdict, compared, worst) "
              f"{[(v[0], v[1], float(f'{v[2]:.2g}')) for v in rep.values()]}",
              f"last decision {ends}", f"final weights identical across ranks: {same}"]
    return all(checks), "; ".join(notes)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def supervise(sc: str, a, world: int) -> list[dict]:
    """--spawn as torchrun --max-restarts does it: start every rank; when one exits non-zero,
    stop the others at once (SIGTERM) and start them all again, at most --max-restarts times."""
    import torch.multiprocessing as mp
    from torch.multiprocessing.spawn import ProcessException
    attempts, attempt = [], a.attempt
    while True:
        w = a.restart_world if (sc == "worldsize" and attempt > 0) else world
        t0 = time.time()
        ctx = mp.spawn(worker, args=(w, a, sc, free_port(), attempt), nprocs=w, join=False)
        try:
            while not ctx.join():
                pass
            attempts.append({"attempt": attempt, "world": w, "exit": 0, "seconds": round(time.time() - t0)})
            return attempts
        except ProcessException as e:
            attempts.append({"attempt": attempt, "world": w, "exit": getattr(e, "exit_code", 1),
                             "signal": getattr(e, "signal_name", None), "first_failed_rank": e.error_index,
                             "seconds": round(time.time() - t0)})
            if sc not in RESTART_SCENARIOS or attempt - a.attempt >= a.max_restarts:
                return attempts
            attempt += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=("all", "restarts") + SCENARIOS + RESTART_SCENARIOS)
    ap.add_argument("--backend", default="nccl")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--spawn", type=int, default=0, help="spawn this many local ranks (else: launched by torchrun)")
    ap.add_argument("--out", default="runs/multigpu_faults")
    ap.add_argument("--attempt", type=int, default=0, help="this launch restarts the job (under torchrun, "
                    "plus the launches counted in its store): no fault, resume from the audit log")
    ap.add_argument("--max-restarts", type=int, default=1, help="--spawn: restarts per restart scenario")
    ap.add_argument("--restart-world", type=int, default=0, help="--spawn worldsize: ranks after the restart "
                    "(default: half)")
    ap.add_argument("--pg-timeout", type=float, default=20.0, help="timeout scenario: process-group timeout, s")
    ap.add_argument("--nccl-async-error-handling", default=None,
                    help="timeout scenario: TORCH_NCCL_ASYNC_ERROR_HANDLING (default: torch's own)")
    ap.add_argument("--replicate-checkpoints", action="store_true", help="multi-node without a shared file "
                    "system: copy rank 0's checkpoint file to every node")
    a = ap.parse_args()
    scenarios = {"all": SCENARIOS + RESTART_SCENARIOS, "restarts": RESTART_SCENARIOS}.get(a.scenario, (a.scenario,))
    if a.spawn:
        a.restart_world = a.restart_world or max(1, a.spawn // 2)
        rows = []
        for sc in scenarios:
            t0 = time.time()
            if sc in RESTART_SCENARIOS:
                attempts = supervise(sc, a, a.spawn)
                ok, why = judge_restart(sc, Path(a.out) / sc, a.spawn, attempts)
            else:
                attempts = supervise(sc, a, a.spawn)
                ok, why = judge(sc, Path(a.out) / sc, a.spawn)
            rows.append({"scenario": sc, "ok": ok, "detail": why, "seconds": round(time.time() - t0),
                         **({"attempts": attempts} if sc in RESTART_SCENARIOS else {})})
            print(f"{sc:11s} {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f}s): {why}", flush=True)
        Path(a.out, "summary.json").write_text(publishable(json.dumps(
            {"backend": a.backend, "device": a.device, "world": a.spawn, "results": rows,
             "provenance": provenance()}, indent=1)))
        return 0 if all(r["ok"] for r in rows) else 1
    if len(scenarios) != 1:
        ap.error("under torchrun, one --scenario per launch")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    worker(rank, world, a, scenarios[0], None, a.attempt)
    if rank == 0:
        time.sleep(2)
        sc, out = scenarios[0], Path(a.out) / scenarios[0]
        if sc in RESTART_SCENARIOS:
            by = load_attempts(out)
            w0 = len(by.get(0, {})) or world
            ok, why = judge_restart(sc, out, w0)
        else:
            ok, why = judge(sc, out, world)
        print(f"{sc} {'PASS' if ok else 'FAIL'}: {why}", flush=True)
        Path(out, "summary.json").write_text(publishable(json.dumps(
            {"scenario": sc, "ok": ok, "detail": why, "backend": a.backend, "device": a.device,
             "world": world, "restarts": int(os.environ.get("TORCHELASTIC_RESTART_COUNT", 0)),
             "attempt": a.attempt, "provenance": provenance()}, indent=1, default=str)))
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
