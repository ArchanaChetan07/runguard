"""Rank failures and communication stalls, three real processes (gloo, CPU):
a rank that dies, a rank that hangs outside the collective, a rank that is
only briefly slow. The survivors must name the right rank and say what
happened to it; a short delay must not raise anything."""

import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

WORLD, AT = 3, 30


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, out_dir, scenario):
    from datetime import timedelta

    from runguard import Config, RunGuard

    os.environ.setdefault("USE_LIBUV", "0")
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    ddp = torch.nn.parallel.DistributedDataParallel(model)
    opt = torch.optim.AdamW(ddp.parameters(), lr=3e-3)
    cfg = Config.small_run(burn_in=200, heartbeat_s=0.2, stall_timeout_s=2.0, replica_check_every=0)
    guard = RunGuard(model, opt, cfg, audit_path=Path(out_dir) / "audit.jsonl")
    gen = torch.Generator().manual_seed(100 + rank)
    err = None

    def save(failure=None):
        reports = list(guard.liveness.reports) if guard.liveness else []
        (Path(out_dir) / f"rank{rank}.json").write_text(json.dumps({"reports": reports, "failure": failure}))

    if scenario == "dead":
        # what a job would do on a stall / failure report: record, give the peers time to
        # finish their own diagnosis (they read this rank's heartbeat), then abort
        orig = guard.liveness.on_report

        def abort(rep):
            orig(rep)
            if rep["kind"] in ("stall", "failure"):
                save(rep if rep["kind"] == "failure" else None)
                time.sleep(4)
                os._exit(0)
        guard.liveness.on_report = abort
    try:
        for step in range(60):
            if step == AT and rank == 2 and scenario == "dead":
                os._exit(0)                              # the process vanishes mid-run
            if step == AT and rank == 2 and scenario == "hung":
                time.sleep(8)                            # stuck in its own work, outside any collective
            if step == AT and rank == 1 and scenario == "slow":
                time.sleep(0.5)                          # a hiccup well under the stall timeout
            x = torch.randn(64, 16, generator=gen)
            loss = torch.nn.functional.mse_loss(ddp(x), x.sum(1, keepdim=True))
            opt.zero_grad()
            loss.backward()
            opt.step()
            guard.step(loss, step)
    except Exception as e:  # noqa: BLE001 - a collective failed: record it, as a training script would
        err = guard.record_failure(e)
    save(err)
    guard.close(report=False)
    dist.destroy_process_group()


def _run(tmp_path, scenario):
    # a port found free can be taken by another socket before rank 0 binds it (busy machine,
    # Windows error 10048): retry with a new port in a fresh directory
    for attempt in range(3):
        out = tmp_path / f"attempt{attempt}"
        out.mkdir()
        try:
            mp.spawn(_worker, args=(WORLD, _free_port(), str(out), scenario), nprocs=WORLD, join=True)
            break
        except mp.ProcessRaisedException as e:
            if attempt == 2 or not any(m in str(e) for m in ("failed to bind", "10048", "EADDRINUSE")):
                raise
    return {r: json.loads((out / f"rank{r}.json").read_text())
            for r in range(WORLD) if (out / f"rank{r}.json").exists()}


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_dead_rank_is_named_unresponsive(tmp_path):
    out = _run(tmp_path, "dead")
    tmp_path = max(tmp_path.glob("attempt*"))        # the attempt that ran
    assert set(out) == {0, 1}
    for r in (0, 1):
        reps = [x for x in out[r]["reports"] if x["kind"] in ("failure", "stall")]
        assert reps, out[r]
        rep = reps[0]
        assert rep["suspects"] == [2], rep
        assert rep["peers"]["2"]["status"].startswith("unresponsive"), rep["peers"]
        assert rep["peers"][str(1 - r)]["status"].startswith("alive"), rep["peers"]
    # a later RunGuard on the same log moves every rank's reports into the hash chain
    from runguard import Config, RunGuard
    from runguard.audit import read, verify
    g = RunGuard(torch.nn.Linear(2, 1), torch.optim.AdamW(torch.nn.Linear(2, 1).parameters()), Config.small_run(),
                 audit_path=tmp_path / "audit.jsonl")
    g.close(report=False)
    recs = read(tmp_path / "audit.jsonl")
    assert verify(tmp_path / "audit.jsonl").ok
    ranks = {r["data"]["rank"] for r in recs if r["kind"] == "rank_report"}
    assert ranks >= {0, 1}
    assert not list(tmp_path.glob("audit.rank*.failures.jsonl"))


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_hung_rank_is_named_with_its_location(tmp_path):
    out = _run(tmp_path, "hung")
    for r in (0, 1):
        stalls = [x for x in out[r]["reports"] if x["kind"] == "stall"]
        assert stalls, out[r]["reports"]
        rep = stalls[0]
        assert rep["suspects"] == [2], rep
        p2 = rep["peers"]["2"]
        assert p2["status"].startswith("alive") and not p2["in_comm"], p2
        assert any("test_rank_failures.py" in f for f in p2["where"]), p2   # where it is stuck
        assert rep["peers"][str(1 - r)]["in_comm"] is True
        # it recovered: the stall is cleared once steps complete again
        assert any(x["kind"] == "stall_cleared" for x in out[r]["reports"])


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_short_delay_raises_nothing(tmp_path):
    out = _run(tmp_path, "slow")
    assert all(o["reports"] == [] and o["failure"] is None for o in out.values())
