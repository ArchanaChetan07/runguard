"""Two-process DDP (gloo, CPU): identical decisions on every rank, audit on
rank 0, replica checks catching a silent divergence the per-rank invariants
cannot see."""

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


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, out_dir, scenario):
    from runguard import Config, RunGuard

    os.environ.setdefault("USE_LIBUV", "0")  # Windows builds of torch lack libuv
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    opt = torch.optim.AdamW(ddp.parameters(), lr=3e-3)
    cfg = Config.small_run(burn_in=200, stats_every=5, replica_check_every=50, mode="enforce")
    cfg.policy.require_complete_target = False   # checkpoints kept in memory (on_checkpoint only)
    guard = RunGuard(model, opt, cfg, audit_path=Path(out_dir) / "audit.jsonl")
    w = torch.randn(16, 1, generator=torch.Generator().manual_seed(7))
    gen = torch.Generator().manual_seed(100 + rank)  # each rank its own data
    actions = []
    for step in range(400):
        x = torch.randn(128, 16, generator=gen)
        y = x @ w + 0.3 * torch.randn(128, 1, generator=gen)
        loss = torch.nn.functional.mse_loss(ddp(x), y)
        opt.zero_grad()
        loss.backward()
        if scenario == "replica" and rank == world - 1 and step == 250:
            # silent corruption after the all-reduce, on one rank only: that rank's
            # Adam update is self-consistent, so only the replica check can see it
            list(model.parameters())[0].grad.add_(1e-3)
        opt.step()
        d = guard.step(loss, step)
        actions.append([d.step, d.action, d.incident, d.classification, d.suspect_ranks])
        if d.halt:
            break
    guard.close(report=rank == 0)
    (Path(out_dir) / f"rank{rank}.json").write_text(json.dumps(actions))
    # every rank leaves together: rank 0 hosts the c10d store that the others' heartbeat threads
    # use, and a rank that exits first can abort a peer still shutting down (SIGABRT, "terminate
    # called without an active exception", seen on 2-vCPU CI runners)
    dist.barrier()
    dist.destroy_process_group()


def _run(tmp_path, scenario, world=2):
    mp.spawn(_worker, args=(world, _free_port(), str(tmp_path), scenario), nprocs=world, join=True)
    return [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(world)]


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_ddp_ranks_agree_and_only_rank0_writes(tmp_path):
    from runguard.audit import read, replay, verify
    a0, a1 = _run(tmp_path, "clean")
    assert a0 == a1 and len(a0) == 400
    assert not any(x[1] in ("rollback", "restart") for x in a0)
    assert verify(tmp_path / "audit.jsonl").ok and replay(read(tmp_path / "audit.jsonl")).ok
    rows = [s for r in read(tmp_path / "audit.jsonl") if r["kind"] == "telemetry" for s in r["data"]["steps"]]
    assert sum(r["replica_checked"] for r in rows) == 8 and not any(r["replica_mismatch"] for r in rows)
    assert os.path.exists(tmp_path / "audit.report.md")


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_replica_divergence_names_the_rank(tmp_path):
    from runguard.audit import read, replay
    a0, a1 = _run(tmp_path, "replica")
    assert a0 == a1
    last = a0[-1]
    # 250 is a replica-check step (every 50)
    assert last[0] == 250 and last[1] == "restart" and last[3] == "replica_inconsistency" and last[4] == [1]
    assert replay(read(tmp_path / "audit.jsonl")).ok


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_four_ranks_agree_and_the_corrupted_replica_is_named(tmp_path):
    from runguard.audit import read, replay, verify
    runs = _run(tmp_path, "replica", world=4)
    assert all(r == runs[0] for r in runs)            # every rank reached the same decisions
    last = runs[0][-1]
    assert last[0] == 250 and last[1] == "restart" and last[3] == "replica_inconsistency" and last[4] == [3]
    log = tmp_path / "audit.jsonl"
    assert verify(log).ok and replay(read(log)).ok
    (mm,) = [r["data"] for r in read(log) if r["kind"] == "replica_mismatch"]
    assert list(mm["ranks"]) == ["3"] and mm["ranks"]["3"]["tensors"] == ["0.weight"]
    assert mm["ranks"]["3"]["checksum_differs"] and mm["tensors_checked"] == 4
