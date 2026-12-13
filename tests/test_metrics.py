"""runguard.metrics: incident costs, restarts and interventions, from the audit log alone."""
import copy
import datetime as dt
import json

import torch

from runguard import Config, RunGuard, cli
from runguard.audit import read
from runguard.metrics import compute


def inmem(c):
    """Checkpoints kept in memory, registered with on_checkpoint(): no complete state, no file
    hash. Enforce mode recovers only to complete, hashed checkpoints (require_complete_target),
    so these tests, about other things, opt out."""
    c.policy.require_complete_target = False
    return c


def _run(tmp_path, mode):
    """A small regression run whose learning rate is blown up at step 600; in enforce mode the
    loop restores the checkpoint RunGuard names and finishes the run."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    w = torch.randn(16, 1)
    log = tmp_path / f"{mode}.jsonl"
    g = RunGuard(model, opt, inmem(Config.small_run(burn_in=300, stats_every=5, mode=mode)), audit_path=log, run_name=mode)
    gen = torch.Generator().manual_seed(1)
    store, step, restored = {}, 0, False
    while step < 1200:
        x = torch.randn(32, 16, generator=gen)
        loss = torch.nn.functional.mse_loss(model(x), x @ w + 0.3 * torch.randn(32, 1, generator=gen))
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        if step == 600 and not restored:
            for grp in opt.param_groups:
                grp["lr"] = 0.5
        opt.step()
        d = g.step(loss, step, grad_norm=gn)
        if d.halt:
            m, o = store[d.rollback_to["path"]]
            model.load_state_dict(m)
            opt.load_state_dict(o)
            for grp in opt.param_groups:
                grp["lr"] = 3e-3
            g.on_resume(d.rollback_to["step"], d.rollback_to["path"])
            step, restored = d.rollback_to["step"] + 1, True
            continue
        if step % 100 == 0 and step > 0:
            g.on_checkpoint(step, f"ckpt/{step}")
            store[f"ckpt/{step}"] = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
        step += 1
    g.close(report=False)
    return log


def test_an_enforced_rollback_is_costed(tmp_path):
    m = compute(read(_run(tmp_path, "enforce")), gpus=8, usd_per_gpu_hour=2.0)
    hard = [i for i in m["incidents"] if i["required_action"]]
    assert len(hard) == 1
    i = hard[0]
    assert i["classification"] == "divergence" and i["action"] == "rollback" and i["enforced"] and i["resumed"]
    assert i["steps_discarded"] == i["decided_step"] - i["target_step"] > 0
    assert i["target_step"] <= i["opened_step"] - 50 and i["restore_verified"]
    assert i["decision_latency_s"] >= 0 and i["recovery_s"] >= 0 and i["wasted_s"] > 0
    s = m["summary"]
    assert s["recovered"] == 1 and s["wasted_s"] == i["wasted_s"]
    # this loop does not restore its data generator, so the restored run sees other batches:
    # the rollback check catches it, and it is the run's one intervention
    assert [x["kind"] for x in m["interventions"]] == ["rollback_mismatch"]
    assert abs(s["est_gpu_hours"] - i["wasted_s"] * 8 / 3600) < 1e-6
    assert s["est_usd"] == round(s["est_gpu_hours"] * 2.0, 2)
    assert s["rollback_checks"] == {"mismatch": 1} and s["process_restarts"] == 0


def test_shadow_mode_reports_what_would_have_been_discarded(tmp_path):
    m = compute(read(_run(tmp_path, "shadow")))
    hard = [i for i in m["incidents"] if i["required_action"]]
    assert hard and not hard[0]["enforced"] and not hard[0]["resumed"]
    assert hard[0]["steps_discarded"] > 0                     # what the rollback would have thrown away
    s = m["summary"]
    assert s["recommended_not_enforced"] == len(hard) and s["recovered"] == 0 and s["wasted_s"] == 0


def _rec(seq, sec, kind, step, data):
    t = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=sec)
    return {"seq": seq, "time": t.isoformat(timespec="milliseconds"), "kind": kind, "step": step, "data": data}


def _ckpt(step):
    return {"record": {"step": step, "path": f"ckpt/{step}"}}


def test_a_crash_restart_counts_the_redone_work_and_an_incident_restart_is_not_counted_twice():
    recs = [
        _rec(0, 0, "header", None, {"world_size": 4, "mode": "enforce"}),
        _rec(1, 10, "checkpoint", 300, _ckpt(300)),
        _rec(2, 20, "telemetry", 400, {"steps": []}),
        # the process dies after step 400; the job restarts 5 s later and resumes from step 300
        _rec(3, 25, "header", None, {"world_size": 4, "mode": "enforce"}),
        _rec(4, 26, "restore", 300, {}),
        _rec(5, 26, "resume", 300, {"record": {"step": 300, "path": "ckpt/300"}, "resolves": [], "verified": True}),
        _rec(6, 30, "checkpoint", 500, _ckpt(500)),
        _rec(7, 40, "decision", 550, {"action": "watch", "incident": 1, "enforced": True}),
        _rec(8, 42, "decision", 560, {"action": "restart", "incident": 1, "enforced": True,
                                      "rollback_to": {"step": 500, "path": "ckpt/500"}}),
        _rec(9, 42, "incident", 560, {"id": 1, "opened_step": 550, "classification": "optimizer_state_corruption",
                                      "action": "restart"}),
        _rec(10, 43, "rank_report", 560, {"kind": "stall", "diagnosis": "rank 3 unresponsive", "suspects": [3]}),
        # the restart is done in a new process
        _rec(11, 50, "header", None, {"world_size": 4, "mode": "enforce"}),
        _rec(12, 51, "resume", 500, {"record": {"step": 500, "path": "ckpt/500"}, "resolves": [1], "verified": True}),
        _rec(13, 60, "close", 700, {"steps": 700}),
    ]
    m = compute(recs)
    crash, rescue = m["summary"]["restarts"]
    assert crash["downtime_s"] == 5.0 and crash["resumed_from_step"] == 300 and crash["steps_redone"] == 100
    assert crash["wasted_s"] == 16.0                              # checkpoint saved at 10 s, resumed at 26 s
    assert rescue["recovery_of_incident"] == 1 and "wasted_s" not in rescue
    (inc,) = [i for i in m["incidents"] if i["required_action"]]
    assert inc["decision_latency_s"] == 2.0 and inc["recovery_s"] == 9.0 and inc["wasted_s"] == 21.0
    assert inc["steps_discarded"] == 60
    s = m["summary"]
    assert s["wasted_s_restarts"] == 16.0 and s["wasted_s_incidents"] == 21.0 and s["wasted_s"] == 37.0
    assert m["gpus"] == 4
    assert abs(s["est_gpu_hours"] - 37.0 * 4 / 3600) < 1e-6
    kinds = [x["kind"] for x in m["interventions"]]
    assert kinds == ["process_restart", "rank_stall", "process_restart"]   # in log order


def test_cli_metrics_writes_json_with_definitions(tmp_path, capsys):
    log = _run(tmp_path, "enforce")
    assert cli.main(["metrics", str(log), "--gpus", "2", "--json", str(tmp_path / "m.json")]) == 0
    out = capsys.readouterr().out
    assert "requiring action 1, recovered 1" in out and "GPU-hours" in out
    m = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
    assert m["gpus"] == 2 and "wasted_s" in m["definitions"] and m["incidents"]
