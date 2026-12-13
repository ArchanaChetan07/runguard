"""Recovery safety (shadow mode, recovery budget, pre-flight checks) and
checkpoint completeness (full-state capture / restore, rollback check)."""


import numpy as np
import torch

from runguard import Config, RunGuard
from runguard.audit import read, replay, verify
from runguard.policy import Monitor, StepInput


def losses(n, seed=0, level=2.0, noise=0.005):
    rng = np.random.default_rng(seed)
    return level * np.exp(noise * rng.standard_normal(n))


def feed(mon, xs, start=0, per_step=None):
    out = []
    for i, x in enumerate(xs):
        s = start + i
        out.append(mon.update(StepInput(s, float(x), **(per_step or {}).get(s, {}))))
    return out


def ckpts(mon, steps):
    for s in steps:
        mon.checkpoint({"step": s, "path": f"ckpt/{s}", "sha256": "x", "verified": True, "complete": True, "file": {"exists": True}})


# -- shadow mode ---------------------------------------------------------------------------

def test_shadow_mode_never_halts_and_scores_unnecessary_rollbacks():
    mon = Monitor(Config.small_run(burn_in=300))          # default mode: shadow
    assert mon.shadow
    ckpts(mon, [500, 800])
    x = losses(1500)
    x[1000:1010] *= 5.0                                   # severe for 10 steps, then back to normal
    ds = feed(mon, x)
    assert not any(d.halt for d in ds)
    d = next(d for d in ds if d.action == "rollback")    # the recommendation is still made and logged
    assert d.classification == "divergence" and d.enforced is False and d.rollback_to["step"] == 800
    (inc,) = mon.incidents
    assert inc.status == "closed" and inc.outcome == "recovered_without_action"
    assert ds[-1].action == "continue" and mon.open is None


def test_shadow_mode_keeps_monitoring_after_a_hard_decision():
    mon = Monitor(Config.small_run(burn_in=300))
    ckpts(mon, [100])
    v = {"step": 0, "check": "between_exp_avg", "param": "w", "expected": 1.0, "observed": 2.0,
         "tolerance": 1e-6, "rank": 0, "error_over_tolerance": 1e6}
    per = {600: {"integrity_checked": True, "violations": [v]}, 900: {"integrity_checked": True, "violations": [v]}}
    ds = feed(mon, losses(1200), per_step=per)
    assert [i.classification for i in mon.incidents] == ["optimizer_state_corruption"] * 2
    assert all(i.outcome == "not_acted_on" for i in mon.incidents)
    assert ds[600].action == "restart" and not ds[600].halt and ds[601].action == "continue"


def test_watch_never_halts_even_when_enforcing():
    mon = Monitor(Config.small_run(burn_in=300, mode="enforce"))
    x = losses(2000)
    x[1000:1003] *= 1.3                                   # a spike that recovers
    ds = feed(mon, x)
    assert any(d.action == "watch" for d in ds)
    assert not any(d.halt for d in ds if d.action in ("watch", "continue"))
    assert not any(d.halt for d in ds)


# -- recovery budget -----------------------------------------------------------------------

def test_repeated_recoveries_escalate_to_stop():
    cfg = Config.small_run(burn_in=300, mode="enforce")
    mon = Monitor(cfg)
    ckpts(mon, [400])
    x = losses(800)
    actions = []
    step = 0
    for attempt in range(3):
        feed(mon, x[step:500], start=step)
        bad = feed(mon, [10.0] * 6, start=500)            # diverges again every time
        actions.append(bad[-1].action)
        mon.resume(400, mon.checkpoints[0])
        step = 401
    assert actions == ["rollback", "rollback", "stop"]
    stop = mon.incidents[-1]
    assert stop.classification == "divergence" and "operator" in stop.reason


# -- full-state checkpoints, pre-flight, rollback check -------------------------------------

class Run:
    """A small deterministic CPU run with dropout (global RNG), a data
    generator (data position), a StepLR scheduler, and an injected LR blow-up."""

    def __init__(self, tmp, mode="enforce", restore_data=True, tamper=False):
        torch.manual_seed(0)
        self.tmp, self.restore_data, self.tamper = tmp, restore_data, tamper
        self.model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Dropout(0.1),
                                         torch.nn.Linear(64, 1))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=3e-3)
        self.sched = torch.optim.lr_scheduler.StepLR(self.opt, step_size=150, gamma=0.7)
        self.w = torch.randn(16, 1, generator=torch.Generator().manual_seed(3))
        self.gen = torch.Generator().manual_seed(1)
        self.guard = RunGuard(self.model, self.opt, Config.small_run(burn_in=150, stats_every=5, mode=mode),
                              audit_path=tmp / "a.jsonl")
        self.blown = False

    def train(self, start, stop, blowup_at=None):
        ds = []
        for step in range(start, stop):
            x = torch.randn(64, 16, generator=self.gen)
            y = x @ self.w + 0.3 * torch.randn(64, 1, generator=self.gen)
            loss = torch.nn.functional.mse_loss(self.model(x), y)
            self.opt.zero_grad()
            loss.backward()
            if step == blowup_at and not self.blown:
                self.blown = True
                for g in self.opt.param_groups:
                    g["lr"] *= 300.0
            self.opt.step()
            self.sched.step()
            d = self.guard.step(loss, step)
            ds.append(d)
            if d.halt:
                break
            if step % 100 == 0 and step > 0:
                path = self.tmp / f"ck{step}.pt"
                torch.save(self.guard.capture(step, path, scheduler=self.sched,
                                              data_state={"gen": self.gen.get_state()}), path)
                self.guard.checkpoint_saved(path)
                if self.tamper and step == 400:
                    with open(path, "r+b") as f:     # silent corruption of the newest checkpoint on disk
                        f.seek(-64, 2)
                        f.write(b"\0" * 8)
        return ds


def test_full_state_rollback_reproduces_the_original_run(tmp_path):
    r = Run(tmp_path)
    ds = r.train(0, 1000, blowup_at=520)
    d = ds[-1]
    assert d.halt and d.classification == "divergence"
    assert d.rollback_to["step"] == 400 and d.rollback_to["complete"] and d.rollback_to["verified"]
    plan = r.guard.plan_recovery()
    assert plan["ok"] and plan["target"]["step"] == 400 and "sha256 matches" in plan["checks"][0]["notes"][0]
    out = r.guard.restore(torch.load(plan["target"]["path"], weights_only=False), scheduler=r.sched)
    assert all(v.startswith("match") for k, v in out["components"].items() if k != "scaler"), out["components"]
    assert out["resume"]["verified"]
    r.gen.set_state(out["data"]["gen"])          # reposition the data
    ds2 = r.train(401, 700)
    assert not any(x.halt for x in ds2)
    (chk,) = r.guard.monitor.rollback_checks
    # every clean loss the original run logged between the checkpoint (400) and the incident (520)
    assert chk["verdict"] == "exact" and chk["compared"] == 120, chk
    r.guard.close()
    recs = read(tmp_path / "a.jsonl")
    assert verify(tmp_path / "a.jsonl").ok and replay(recs).ok
    assert [x["data"]["verdict"] for x in recs if x["kind"] == "rollback_check"] == ["exact"]


def test_rollback_without_the_data_position_is_flagged(tmp_path):
    r = Run(tmp_path)
    ds = r.train(0, 1000, blowup_at=520)
    assert ds[-1].rollback_to["step"] == 400
    plan = r.guard.plan_recovery()
    out = r.guard.restore(torch.load(plan["target"]["path"], weights_only=False), scheduler=r.sched)
    assert out["resume"]["verified"]           # the checkpoint itself is fine ...
    # ... but the data generator is NOT repositioned: the restored run sees different batches
    r.train(401, 700)
    (chk,) = r.guard.monitor.rollback_checks
    assert chk["verdict"] == "mismatch" and "data position" in chk["why"]
    r.guard.close()
    assert replay(read(tmp_path / "a.jsonl")).ok


def test_preflight_rejects_a_checkpoint_changed_on_disk(tmp_path):
    r = Run(tmp_path, tamper=True)
    ds = r.train(0, 1000, blowup_at=520)
    assert ds[-1].rollback_to["step"] == 400
    plan = r.guard.plan_recovery()
    assert plan["ok"] and plan["target"]["step"] == 300
    assert not plan["checks"][0]["ok"] and "changed since" in plan["checks"][0]["why"]
    assert r.guard.decision.rollback_to["step"] == 400            # the decision as made ...
    assert r.guard.monitor.open.rollback_to["step"] == 300         # ... re-targeted after the pre-flight
    r.guard.close()
    recs = read(tmp_path / "a.jsonl")
    assert replay(recs).ok and any(x["kind"] == "checkpoint_rejected" for x in recs)


def test_restore_in_a_new_process_checks_against_the_logged_run(tmp_path):
    r = Run(tmp_path)
    r.train(0, 1000, blowup_at=520)
    target = r.guard.plan_recovery()["target"]
    r.guard.close(report=False)
    # a new process: new objects, the same audit log, RunGuard's state from the checkpoint
    r2 = Run(tmp_path)
    r2.blown = True
    out = r2.guard.restore(torch.load(target["path"], weights_only=False), scheduler=r2.sched)
    r2.gen.set_state(out["data"]["gen"])
    r2.train(401, 700)
    (chk,) = [c for c in r2.guard.monitor.rollback_checks]
    # the reference rebuilt from the log stops where the original run's incident began (520)
    assert chk["verdict"] == "exact" and chk["compared"] == 120, chk
    r2.guard.close()
    assert replay(read(tmp_path / "a.jsonl")).ok


def test_incomplete_checkpoint_is_reported(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.AdamW(model.parameters())
    g = RunGuard(model, opt, Config.small_run(), audit_path=tmp_path / "a.jsonl")
    model(torch.randn(8, 4)).sum().backward()
    opt.step()
    g.step(1.0, 0)
    payload = g.capture(0, tmp_path / "c.pt")                       # no data_state
    rec = g.monitor.checkpoints[-1]
    assert rec["complete"] is False and rec["missing"] == ["data"]
    g.close(report=False)
    assert "data" not in payload and len(payload["rng"]) == 1


def test_restore_after_loading_onto_the_gpu(tmp_path):
    """torch.load(map_location="cuda") moves the RNG and data-position tensors to
    the GPU; restore() must still restore them (they are host state)."""
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    r = Run(tmp_path)
    r.train(0, 1000, blowup_at=520)
    plan = r.guard.plan_recovery()
    out = r.guard.restore(torch.load(plan["target"]["path"], map_location="cuda", weights_only=False),
                          scheduler=r.sched)
    assert out["components"]["rng"] == "match" and out["components"]["data"].startswith("match")
    assert out["data"]["gen"].device.type == "cpu"
    r.gen.set_state(out["data"]["gen"])
    r.train(401, 700)
    assert r.guard.monitor.rollback_checks[-1]["verdict"] == "exact"
    r.guard.close(report=False)


# -- rollback check horizon -------------------------------------------------------------------

def _resumed_monitor(after):
    """A monitor that saw a checkpoint at 400 and the original run's losses after it, then
    is restored to it (a crash-restart: no incident)."""
    mon = Monitor(Config.small_run(mode="enforce"))
    xs = losses(400 + len(after))
    feed(mon, xs[:401])
    ckpts(mon, [400])
    feed(mon, after, start=401)
    mon.resume(400, mon.checkpoints[-1])
    return mon


def test_rollback_check_follows_a_bit_exact_restore_further():
    """The first 20 losses repeat bit for bit, the 53rd does not (a gradient scaler or a
    scheduler milestone that acts later was not restored): mismatch, naming the step."""
    after = list(losses(150, seed=1))
    mon = _resumed_monitor(after)
    replay_ = list(after)
    replay_[52] *= 1.0001
    feed(mon, replay_[:60], start=401)
    (chk,) = mon.rollback_checks
    assert chk["verdict"] == "mismatch" and "from step 453" in chk["why"] and "bit for bit" in chk["why"], chk
    assert chk["compared"] == 53


def test_rollback_check_exact_over_the_extended_window():
    after = list(losses(150, seed=1))
    mon = _resumed_monitor(after)
    feed(mon, after, start=401)
    (chk,) = mon.rollback_checks
    assert chk["verdict"] == "exact" and chk["compared"] == 150


def test_rollback_check_close_is_not_followed_further():
    """Non-deterministic kernels: within tolerance for 20 steps, drifting later. Close,
    decided after 20 steps; the drift is not called a mismatch."""
    after = list(losses(150, seed=1))
    mon = _resumed_monitor(after)
    drift = [x * (1 + 1e-7 * 1.2 ** i) for i, x in enumerate(after)]   # grows to ~1e-3 by step 50
    feed(mon, drift, start=401)
    (chk,) = mon.rollback_checks
    assert chk["verdict"] == "close" and chk["compared"] == 20


def test_rollback_check_interrupted_by_another_restore():
    after = list(losses(150, seed=1))
    mon = _resumed_monitor(after)
    feed(mon, after[:40], start=401)            # still comparing (extended window)
    mon.resume(400, mon.checkpoints[-1])        # restored again
    assert mon.rollback_checks[0]["verdict"] == "exact" and "before the comparison ended" in \
        mon.rollback_checks[0]["why"] and mon.rollback_checks[0]["compared"] == 40


def test_restore_without_a_saved_component_is_flagged_incomplete(tmp_path):
    r = Run(tmp_path)
    r.train(0, 1000, blowup_at=520)
    plan = r.guard.plan_recovery()
    out = r.guard.restore(torch.load(plan["target"]["path"], weights_only=False),   # scheduler not given
                          strict=False)
    assert out["incomplete"] == ["scheduler"], out["components"]
    assert not out["verified"] and not out["strict"]
    r.guard.close(report=False)
    rec = [x for x in read(tmp_path / "a.jsonl") if x["kind"] == "resume"][-1]
    assert rec["data"]["incomplete"] == ["scheduler"]
