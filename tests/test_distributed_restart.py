"""Restarted distributed jobs (gloo, CPU): a rank killed while a checkpoint is being written,
and a restart on another world size. examples/multigpu_faults.py runs the same failures
(and a kill inside optimizer.step, a swallowed failed step, a process-group timeout) on a
GPT under a supervisor; these are the quick versions."""

import io
import json
import os
import socket
import sys
from pathlib import Path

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
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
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
