"""RunGuard + TorchFT with REAL TorchFT: replica groups as separate processes, a lighthouse,
the gloo process group, torchft's DDP wrapper, HTTP heal transport. Linux only (TorchFT
publishes no other wheels). One worker per replica group, CPU.

    python examples/torchft_faults.py --scenario normal --out runs/torchft
    scenarios: normal | veto | heal | divergence

normal      two groups train 40 steps; every step commits on both; final weights identical
veto        group 1's parameters are corrupted between steps 20 and 21: both groups veto step
            21 (the flag goes through TorchFT's allreduce); RunGuard decides restart; group 1
            halts for an operator (exit_on_restart off); group 0 trains on alone
heal        the same corruption with exit_on_restart on: group 1 exits with code 75; the runner
            (as a supervisor would) starts it again; TorchFT heals it from group 0; RunGuard
            verifies the heal, and the heal resolves the restart incident; final weights identical
stop        the same corruption without a durable checkpoint: enforce mode decides stop (job-wide),
            and both groups halt at the same committed step
divergence  group 0's RunGuard decides a job-wide rollback (forced): both groups stop at the
            same committed step for an operator

Each process writes its result to <out>/<scenario>/result_g<id>[_<n>].json and its audit log
to <out>/<scenario>/g<id>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def group(gid: int, lighthouse: str, out: str, scenario: str, steps: int, incarnation: int, q):
    os.environ.update({"TORCHFT_LIGHTHOUSE": lighthouse})
    from torchft import Manager, ProcessGroupGloo
    from torchft.ddp import DistributedDataParallel

    from runguard import Config, RunGuard
    from runguard.audit import read, replay, verify
    from runguard.integrations.torchft import TorchFTConfig, TorchFTGuard, TorchFTHalt

    out = Path(out)
    port = _port()
    store = torch.distributed.TCPStore("localhost", port, is_master=True, wait_for_workers=False)  # noqa: F841
    torch.manual_seed(0)                     # identical init in every group (init_sync heals it anyway)
    net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    cfg = Config.small_run(mode="enforce", burn_in=10_000)        # the detector stays quiet here
    guard = RunGuard(net, opt, cfg, audit_path=out / f"g{gid}.jsonl", replica_check=False,
                     skipped_step_is_overflow=False, run_name=f"torchft-{scenario}")
    mgr = Manager(pg=ProcessGroupGloo(), load_state_dict=None, state_dict=None, min_replica_size=1,
                  replica_id=f"g{gid}", rank=0, world_size=1, store_addr="localhost", store_port=port,
                  timeout=timedelta(seconds=10), quorum_timeout=timedelta(seconds=90),
                  connect_timeout=timedelta(seconds=10))
    model = DistributedDataParallel(mgr, net)
    ft = TorchFTGuard(guard, mgr, opt, TorchFTConfig(group_id=f"g{gid}", exit_on_restart=scenario == "heal",
                                                     replica_groups=2,
                                                     lighthouse_min_replicas=int(os.environ["RG_MIN_REPLICAS"])),
                      model=net)
    gen = torch.Generator().manual_seed(1000 + gid)
    w = torch.randn(16, 1, generator=torch.Generator().manual_seed(7))
    res = {"group": gid, "incarnation": incarnation, "committed": [], "states": [], "halt": None,
           "initial_state": ft.state.value}
    target = 60 if scenario == "heal" else None    # heal: both groups stop at the same TorchFT step
    try:
        while (mgr.current_step() < target) if target else (len(res["committed"]) < steps):
            if target and len(res["committed"]) >= 4 * target:
                break
            i = len(res["committed"])
            ft.zero_grad()
            x = torch.randn(32, 16, generator=gen)
            loss = torch.nn.functional.mse_loss(model(x), x @ w)
            loss.backward()
            if scenario in ("veto", "heal", "stop") and gid == 1 and i == 20 and incarnation == 0:
                with torch.no_grad():
                    net[0].weight.view(-1)[0] += 0.5            # after the last commit, before this vote
            if scenario == "divergence" and gid == 0 and i == 25:
                ft.coord.halt_requested = "group g0: RunGuard decided rollback (forced for this test)"
            c = ft.step()
            ft.after_step(loss)                     # may exit (code 75) or raise TorchFTHalt
            res["committed"].append(bool(c))
            if c and i == 10 and scenario in ("veto", "heal") and incarnation == 0:
                path = out / f"g{gid}_ck{i}.pt"     # a durable, complete, hashed checkpoint
                torch.save(ft.capture(path, data_state={"generator": gen.get_state()}), path)
                guard.checkpoint_saved(path)
            res["states"].append(ft.state.value)
            time.sleep(0.05)
    except TorchFTHalt as e:
        res["halt"] = {"reason": e.reason, "state": e.state, "at": len(res["committed"])}
    res["torchft_step"] = mgr.current_step()
    res["params"] = [p.detach().double().sum().item() for p in net.parameters()]
    res["param_sha"] = __import__("hashlib").sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    try:
        guard.close(report=False)
    except Exception as e:  # noqa: BLE001
        res["close_error"] = repr(e)
    log = out / f"g{gid}.jsonl"
    recs = read(log)
    res["verify"], res["replay"] = verify(log).ok, replay(recs).ok
    res["records"] = {k: sum(r["kind"] == k for r in recs) for k in ("heal", "torchft_event", "torchft_state")}
    res["heals"] = [r["data"] for r in recs if r["kind"] == "heal"]
    res["events"] = sorted({r["data"]["kind"] for r in recs if r["kind"] == "torchft_event"})
    res["state_path"] = [r["data"]["to"] for r in recs if r["kind"] == "torchft_state"]
    (out / f"result_g{gid}_{incarnation}.json").write_text(json.dumps(res, indent=1))
    q.put((gid, incarnation, res.get("halt") is None))
    try:
        mgr.shutdown(wait=False)
    except Exception:  # noqa: BLE001
        pass
    os._exit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="normal", choices=["normal", "veto", "heal", "stop", "divergence"])
    ap.add_argument("--out", default="runs/torchft")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--min-replicas", type=int, default=None,
                    help="the lighthouse's min_replicas (default: 2 for heal, 1 otherwise)")
    a = ap.parse_args()
    from torchft._torchft import LighthouseServer

    out = Path(a.out) / a.scenario
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        f.unlink()
    # heal: min_replicas=2, so that the healthy group waits for the restarted one. With 1, the
    # restarted group can form a quorum of its own at step 0 (a split, so no heal) while the other
    # trains on; RunGuard's RECOVERY_REQUESTED state then refuses every commit (fail closed)
    minr = a.min_replicas or (2 if a.scenario == "heal" else 1)
    os.environ["RG_MIN_REPLICAS"] = str(minr)
    lh = LighthouseServer(bind="[::]:0", min_replicas=minr, join_timeout_ms=2000,
                          heartbeat_timeout_ms=2000)
    addr = lh.address()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=group, args=(g, addr, str(out), a.scenario, a.steps, 0, q)) for g in (0, 1)]
    for p in procs:
        p.start()
    if a.scenario == "heal":
        procs[1].join(timeout=300)
        print("group 1 exit code:", procs[1].exitcode)
        if procs[1].exitcode == 75:                     # EXIT_RESTART: the supervisor starts it again
            p2 = ctx.Process(target=group, args=(1, addr, str(out), a.scenario, a.steps, 1, q))
            p2.start()
            procs.append(p2)
    for p in procs:
        p.join(timeout=600)
        if p.is_alive():
            p.kill()
    print("exit codes:", [p.exitcode for p in procs])
    lh.shutdown()
    for f in sorted(out.glob("result_*.json")):
        r = json.loads(f.read_text())
        print(f.name, json.dumps({k: r.get(k) for k in ("initial_state", "halt", "torchft_step", "verify", "replay",
                                                        "events", "state_path", "param_sha", "exited_at")}))
        print("   committed:", "".join("1" if c else "0" for c in r["committed"]))
        for h in r["heals"]:
            print("   heal:", {k: h.get(k) for k in ("verified", "problems", "resolves", "source")})


if __name__ == "__main__":
    main()
