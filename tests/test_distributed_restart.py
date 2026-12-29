"""Restarted distributed jobs (gloo, CPU): a rank killed while a checkpoint is being written,
and a restart on another world size. examples/multigpu_faults.py runs the same failures
(and a kill inside optimizer.step, a swallowed failed step, a process-group timeout) on a
GPT under a supervisor; these are the quick versions."""

import io
import json
import os
import socket
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

pytestmark = pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _hard_kill():
    if os.name == "nt":
        os.kill(os.getpid(), 9)
    else:
        import signal
        os.kill(os.getpid(), signal.SIGKILL)


def _job(rank, world, port, out):
    from runguard import Config, RunGuard
    os.environ.setdefault("USE_LIBUV", "0")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=timedelta(seconds=20))
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    opt = torch.optim.AdamW(ddp.parameters(), lr=3e-3)
    cfg = Config.small_run(mode="enforce", liveness=False)
    guard = RunGuard(model, opt, cfg, audit_path=Path(out) / "audit.jsonl")
    return model, ddp, opt, guard


def _train(rank, world, port, out, saves, kill_at):
    """Train 31 steps, saving full-state checkpoints {step: file}; at `kill_at` rank 0 is
    killed after writing half of the file."""
    model, ddp, opt, guard = _job(rank, world, port, out)
    w = torch.randn(16, 1, generator=torch.Generator().manual_seed(7))
    gen = torch.Generator().manual_seed(100 + rank)
    for step in range(31):
        x = torch.randn(64, 16, generator=gen)
        loss = torch.nn.functional.mse_loss(ddp(x), x @ w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        guard.step(loss, step)
        if step in saves:
            path = Path(out) / saves[step]
            payload = guard.capture(step, path, data_state={"gen": gen.get_state()})
            if rank == 0:
                if step == kill_at:
                    buf = io.BytesIO()
                    torch.save(payload, buf)
                    with open(path, "wb") as f:      # the process dies half-way through the file
                        f.write(buf.getvalue()[: len(buf.getvalue()) // 2])
                    _hard_kill()
                torch.save(payload, path)
            dist.barrier()
            guard.checkpoint_saved(path)
    guard.close(report=False)
    # every rank leaves together: rank 0 hosts the c10d store that the others' heartbeat threads
    # use, and a rank that exits first can abort a peer still shutting down (SIGABRT, "terminate
    # called without an active exception", seen on 2-vCPU CI runners)
    dist.barrier()
    dist.destroy_process_group()


def _resume(rank, world, port, out):
    from runguard.guard import RestoreError
    from runguard.state import digest
    model, _, _, guard = _job(rank, world, port, out)
    before = digest(model.state_dict())
    plan = guard.resume_plan()
    res = {"ok": plan["ok"], "target": (plan["target"] or {}).get("step"),
           "checks": [[c["checkpoint_step"], c["ok"], c["why"]] for c in plan["checks"]]}
    try:
        r = guard.restore(guard.load_checkpoint(plan))
        res.update(verified=r["verified"], incomplete=r["incomplete"])
    except RestoreError as e:
        res.update(refused=e.problems, loaded=e.loaded, unchanged=digest(model.state_dict()) == before,
                   after=guard.resume_plan()["ok"])
    guard.close(report=False)
    (Path(out) / f"resume{rank}.json").write_text(json.dumps(res))
    # every rank leaves together: rank 0 hosts the c10d store that the others' heartbeat threads
    # use, and a rank that exits first can abort a peer still shutting down (SIGABRT, "terminate
    # called without an active exception", seen on 2-vCPU CI runners)
    dist.barrier()
    dist.destroy_process_group()


def test_a_rank_killed_while_writing_a_checkpoint_leaves_a_file_the_restart_rejects(tmp_path):
    from runguard.audit import read, replay, verify
    saves = {10: "ckpt10.pt", 20: "latest.pt", 30: "latest.pt"}   # latest.pt is overwritten at 30
    with pytest.raises(mp.ProcessExitedException):
        mp.spawn(_train, args=(2, _free_port(), str(tmp_path), saves, 30), nprocs=2, join=True)
    with pytest.raises(Exception):
        torch.load(tmp_path / "latest.pt", weights_only=True)      # really torn
    mp.spawn(_resume, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    for r in range(2):
        res = json.loads((tmp_path / f"resume{r}.json").read_text())
        # step 30 was never hashed: no candidate. Step 20's file changed under it: rejected.
        assert [c[:2] for c in res["checks"]] == [[20, False], [10, True]]
        assert "changed since they were saved" in res["checks"][0][2]
        assert res["ok"] and res["target"] == 10 and res["verified"] and res["incomplete"] == []
    log = tmp_path / "audit.jsonl"
    assert verify(log).ok and replay(read(log)).ok


def test_a_restart_on_another_world_size_is_refused_before_anything_is_loaded(tmp_path):
    from runguard.audit import read, replay, verify
    mp.spawn(_train, args=(4, _free_port(), str(tmp_path), {10: "ckpt10.pt"}, None), nprocs=4, join=True)
    mp.spawn(_resume, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    for r in range(2):
        res = json.loads((tmp_path / f"resume{r}.json").read_text())
        assert res["ok"] and res["target"] == 10                 # the file itself is fine
        assert res["loaded"] is False and res["unchanged"]       # refused before loading
        assert any("world size: saved with 4 ranks, running on 2" in p for p in res["refused"])
        assert res["after"] is False                             # rejected: nothing else to resume from
    log = tmp_path / "audit.jsonl"
    assert verify(log).ok and replay(read(log)).ok


def _resume_with_local_failures(rank, world, port, out):
    from runguard import CheckpointError, RestoreError

    _, _, _, guard = _job(rank, world, port, out)
    plan = guard.resume_plan()
    assert plan["target"]["step"] == 30
    read_bytes = Path.read_bytes

    def read_checkpoint(path):
        if rank == 1 and path.name == "ckpt30.pt":
            raise PermissionError("checkpoint inaccessible on rank 1")
        return read_bytes(path)

    with patch.object(Path, "read_bytes", read_checkpoint):
        with pytest.raises(CheckpointError, match="rank 1: PermissionError"):
            guard.load_checkpoint(plan)

    plan = guard.resume_plan()
    assert plan["target"]["step"] == 20
    gen = torch.Generator()

    def reposition(state):
        gen.set_state(state["gen"])
        if rank == 1:
            raise RuntimeError("iterator could not resume")

    with pytest.raises(RestoreError, match="rank 1: data: NOT restored") as err:
        guard.restore(guard.load_checkpoint(plan), reposition=reposition)
    assert err.value.loaded

    plan = guard.resume_plan()
    assert plan["target"]["step"] == 10
    assert guard.restore(guard.load_checkpoint(plan), reposition=lambda state: gen.set_state(state["gen"]))["verified"]
    guard.close(report=False)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="gloo unavailable")
def test_ranks_agree_on_local_load_and_reposition_failures_then_fall_back(tmp_path):
    from runguard.audit import read, verify

    saves = {10: "ckpt10.pt", 20: "ckpt20.pt", 30: "ckpt30.pt"}
    mp.spawn(_train, args=(2, _free_port(), str(tmp_path), saves, None), nprocs=2, join=True)
    mp.spawn(_resume_with_local_failures, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    log = tmp_path / "audit.jsonl"
    assert verify(log).ok
    assert [r["step"] for r in read(log) if r["kind"] == "checkpoint_rejected"] == [30, 20]


# -- fixes for what the restart scenarios found -------------------------------------------

def test_a_failed_step_that_updated_half_the_state_is_caught_at_the_next_step(tmp_path):
    """optimizer.step() raises after updating half the tensors and the loop goes on: the
    next step's between-step check compares with the last completed step, not with nothing."""
    import torch.optim.adam as adam_mod
    import torch.optim.adamw as adamw_mod
    from runguard import Config, RunGuard
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    guard = RunGuard(model, opt, Config.small_run(mode="enforce", burn_in=50), audit_path=tmp_path / "a.jsonl")
    gen = torch.Generator().manual_seed(1)
    names = [(m, n) for m, n in ((adam_mod, "_single_tensor_adam"), (adamw_mod, "_single_tensor_adamw"))
             if hasattr(m, n)]
    decisions = []
    for step in range(40):
        x = torch.randn(32, 8, generator=gen)
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        if step == 30:
            saved = [(m, n, getattr(m, n)) for m, n in names]
            for m, n, orig in saved:
                def half(params, grads, a, b, c, steps, *rest, _orig=orig, **kw):
                    k = len(params) // 2
                    _orig(params[:k], grads[:k], a[:k], b[:k], c[:k], steps[:k], *rest, **kw)
                    raise RuntimeError("injected")
                setattr(m, n, half)
            try:
                opt.step()
            except RuntimeError:
                pass                                   # a loop that logs the error and trains on
            finally:
                for m, n, orig in saved:
                    setattr(m, n, orig)
        else:
            opt.step()
        d = guard.step(loss, step)
        decisions.append((d.step, d.action, d.classification))
        if d.halt:
            break
    guard.close(report=False)
    # caught at the very next step (before the fix: only by a replica check, if any); no
    # checkpoint was saved, so enforce mode stops instead of restarting
    assert decisions[-1] == (31, "stop", "optimizer_state_corruption"), decisions[-3:]
    assert all(v.check.startswith("between_") for v in guard.integrity.violations)


def test_rollback_reference_ends_where_the_state_was_last_known_good():
    from runguard.policy import trusted_until
    assert trusted_until({"opened_step": 150, "rollback_before": 100,
                          "classification": "replica_inconsistency"}) == 101
    assert trusted_until({"opened_step": 151, "rollback_before": 150,
                          "classification": "optimizer_state_corruption"}) == 151
    # a divergence's rollback_before only picks a checkpoint: the trajectory is good until onset
    assert trusted_until({"opened_step": 520, "rollback_before": 400, "classification": "divergence"}) == 520


def _hang_worker(rank, world, port, out):
    from runguard import Config, RunGuard
    os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "USE_LIBUV": "0"})
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=6))
    torch.manual_seed(0)
    model = torch.nn.Linear(16, 1)
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
    cfg = Config.small_run(mode="enforce", heartbeat_s=0.5, stall_timeout_s=60.0)
    guard = RunGuard(model, opt, cfg, audit_path=Path(out) / "audit.jsonl")
    gen = torch.Generator().manual_seed(rank)
    rep = None
    try:
        for step in range(40):
            if step == 20 and rank == world - 1:
                import time
                time.sleep(30)                          # hung outside any collective
                os._exit(0)
            loss = ddp(torch.randn(8, 16, generator=gen)).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            guard.step(loss, step)
    except Exception as e:  # noqa: BLE001 - the PG timeout
        rep = guard.record_failure(e)
    (Path(out) / f"rep{rank}.json").write_text(json.dumps(
        {"suspects": rep and rep["suspects"], "diagnosis": rep and rep["diagnosis"]}))
    os._exit(0)


def test_after_a_process_group_timeout_the_failure_report_names_the_hung_rank(tmp_path):
    mp.spawn(_hang_worker, args=(3, _free_port(), str(tmp_path)), nprocs=3, join=True)
    for r in (0, 1):
        rep = json.loads((tmp_path / f"rep{r}.json").read_text())
        assert rep["suspects"] == [2], rep
