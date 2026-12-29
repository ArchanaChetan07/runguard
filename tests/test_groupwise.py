"""Optimizer wrappers that step the base optimizer once per parameter group
(DeepSpeed ZeRO-1/2's _optimizer_step), and the DeepSpeed wrapper's wiring
against a stand-in engine."""

import copy
import math
from unittest.mock import Mock

import pytest
import torch

from runguard import CheckpointError, Config, RunGuard
from runguard.audit import read, replay
from runguard.guard import RestoreError
from runguard.integrations.deepspeed import DeepSpeedGuard, base_optimizer


def inmem(c):
    """Checkpoints kept in memory, registered with on_checkpoint(): no complete state, no file
    hash. Enforce mode recovers only to complete, hashed checkpoints (require_complete_target),
    so these tests, about other things, opt out."""
    c.policy.require_complete_target = False
    return c


class GroupwiseStepper:
    """Steps `optimizer` one parameter group at a time, as ZeRO-1/2 does."""

    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self):
        orig = self.optimizer.param_groups
        try:
            for g in list(orig):
                self.optimizer.param_groups = [g]
                self.optimizer.step()
        finally:
            self.optimizer.param_groups = orig

    def zero_grad(self):
        self.optimizer.zero_grad()


def setup(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    base = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=3e-3)
    return model, base, torch.randn(16, 1)


def loop(guard, model, wrapper, w, steps, corrupt=None):
    gen = torch.Generator().manual_seed(1)
    out = []
    for step in range(steps):
        x = torch.randn(256, 16, generator=gen)
        y = x @ w + 0.3 * torch.randn(256, 1, generator=gen)
        loss = torch.nn.functional.mse_loss(model(x), y)
        wrapper.zero_grad()
        loss.backward()
        if corrupt:
            corrupt(step, wrapper.optimizer)
        wrapper.step()
        out.append(guard.step(loss, step))
        if out[-1].halt:
            break
    return out


def test_groupwise_stepping_is_one_training_step(tmp_path):
    model, base, w = setup()
    g = RunGuard(model, base, inmem(Config.small_run(burn_in=200, stats_every=5, mode="enforce")), audit_path=tmp_path / "a.jsonl")
    ds = loop(g, model, GroupwiseStepper(base), w, 600)
    assert not any(d.halt for d in ds)
    assert g.integrity.n == 600 and g.integrity.checked_steps == 600 and not g.integrity.violations
    assert g.stats.n == 600
    g.close(report=False)
    rows = [s for r in read(tmp_path / "a.jsonl") if r["kind"] == "telemetry" for s in r["data"]["steps"]]
    st = [r["stats"] for r in rows if r["stats"]]
    assert len(st) == 120 and all({"gnorm", "stale", "uratio"} <= set(s) for s in st[2:])


def test_groupwise_between_step_corruption_in_second_group_is_caught(tmp_path):
    model, base, w = setup()
    g = RunGuard(model, base, inmem(Config.small_run(burn_in=200, mode="enforce")), audit_path=tmp_path / "a.jsonl")
    bias = list(model.parameters())[3]  # "2.bias", in the no-decay group

    def corrupt(step, opt):
        if step == 300:
            opt.state[bias]["exp_avg_sq"].mul_(1e-4)

    ds = loop(g, model, GroupwiseStepper(base), w, 600, corrupt)
    assert ds[-1].action == "restart" and ds[-1].step == 300
    assert [(v.check, v.param) for v in g.integrity.violations] == [("between_exp_avg_sq", "2.bias")]
    g.close(report=False)


# -- DeepSpeed wrapper against a stand-in engine ------------------------------------------

class FakeEngine:
    """The slice of deepspeed.DeepSpeedEngine that DeepSpeedGuard uses: ZeRO-2
    style (optimizer wrapper with .optimizer), gradient accumulation, fp16
    overflow skips."""

    def __init__(self, model, base, accum=2):
        self.module = model
        self.optimizer = GroupwiseStepper(base)
        self.accum = accum
        self.micro = 0
        self.global_steps = 0
        self._applied = False
        self._norm = None
        self.overflow_at = set()
        self.saved = {}

    def zero_optimization_stage(self):
        return 0  # stage 0: replicated, names available; the wrapper is still in place

    def backward(self, loss):
        (loss / self.accum).backward()

    def step(self):
        self.micro += 1
        if self.micro % self.accum:
            self._applied = False
            return
        self._norm = float(torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1e9))
        if self.global_steps in self.overflow_at:
            self._applied = False
        else:
            self.optimizer.step()
            self._applied = True
        self.optimizer.zero_grad()
        self.global_steps += 1

    def was_step_applied(self):
        return self._applied

    def get_global_grad_norm(self):
        return self._norm

    def save_checkpoint(self, save_dir, tag=None, client_state=None):
        self.saved[(save_dir, tag)] = (copy.deepcopy(self.module.state_dict()),
                                       copy.deepcopy(self.optimizer.optimizer.state_dict()), self.global_steps,
                                       client_state)
        return True

    def load_checkpoint(self, load_dir, tag=None, **kw):
        m, o, gs, cs = self.saved[(load_dir, tag)]
        self.module.load_state_dict(m)
        self.optimizer.optimizer.load_state_dict(o)
        self.global_steps = gs
        return f"{load_dir}/{tag}", cs


def test_deepspeed_wrapper_boundaries_overflow_and_checkpoints(tmp_path):
    model, base, w = setup()
    eng = FakeEngine(model, base, accum=2)
    eng.overflow_at = {250}
    assert base_optimizer(eng) is base
    guard = DeepSpeedGuard(eng, inmem(Config.small_run(burn_in=200, stats_every=5, mode="enforce")), audit_path=tmp_path / "a.jsonl")
    gen = torch.Generator().manual_seed(1)
    decisions = []
    for micro in range(2 * 400):
        x = torch.randn(128, 16, generator=gen)
        y = x @ w + 0.3 * torch.randn(128, 1, generator=gen)
        loss = torch.nn.functional.mse_loss(model(x), y)
        eng.backward(loss)
        eng.step()
        d = guard.step(loss)
        assert (d is None) == (micro % 2 == 0)
        if d is not None:
            decisions.append(d)
            if eng.global_steps == 300:
                guard.save_checkpoint("ckpt", data_state={"gen": gen.get_state()})
                at300 = gen.get_state()
    assert len(decisions) == 400 and eng.global_steps == 400
    inc = [i for i in guard.incidents if 251 in i.nonfinite_steps]
    assert inc and inc[0].classification == "transient_nonfinite"  # the skipped (overflow) step
    rec = guard.guard.monitor.checkpoints[-1]
    assert rec["step"] == 300 and rec["verified"] and rec["path"].replace("\\", "/") == "ckpt/global_step300"
    eng2_model, eng2_base, _ = setup(seed=3)
    eng2 = FakeEngine(eng2_model, eng2_base)
    eng2.saved = eng.saved
    guard.close(report=False)
    g2 = DeepSpeedGuard(eng2, inmem(Config.small_run(burn_in=200, stats_every=5, mode="enforce")), audit_path=tmp_path / "a.jsonl")
    gen2 = torch.Generator()
    g2.load_checkpoint("ckpt", tag="global_step300", reposition=lambda d: gen2.set_state(d["gen"]))
    assert eng2.global_steps == 300 and torch.equal(gen2.get_state(), at300)
    res = [r for r in read(tmp_path / "a.jsonl") if r["kind"] == "resume"][-1]
    assert res["data"]["verified"]
    comps = res["data"]["components"]
    assert comps["data"].startswith("match (repositioned)") and comps["rng"].startswith("match"), comps
    assert g2.incomplete == [] and res["data"]["incomplete"] == []
    assert any(r["kind"] == "restore" for r in read(tmp_path / "a.jsonl"))
    g2.close(report=False)
    assert replay(read(tmp_path / "a.jsonl")).ok
    assert math.isfinite(decisions[-1].step)

    # strict (enforce mode): a checkpoint whose model state is not what was saved is refused
    m, o, gs, cs = eng.saved[("ckpt", "global_step300")]
    m = {k: v + 1.0 if i == 0 else v for i, (k, v) in enumerate(m.items())}
    eng3_model, eng3_base, _ = setup(seed=4)
    eng3 = FakeEngine(eng3_model, eng3_base)
    eng3.saved = {("ckpt", "global_step300"): (m, o, gs, cs)}
    g3 = DeepSpeedGuard(eng3, inmem(Config.small_run(burn_in=200, stats_every=5, mode="enforce")),
                        audit_path=tmp_path / "a.jsonl")
    with pytest.raises(RestoreError) as e:
        g3.load_checkpoint("ckpt", tag="global_step300", reposition=lambda d: None)
    assert any(x.startswith("model: MISMATCH") for x in e.value.problems) and e.value.loaded
    assert "restore refused" in [r for r in read(tmp_path / "a.jsonl") if r["kind"] == "checkpoint_rejected"][-1][
        "data"]["why"]
    g3.close(report=False)


def test_deepspeed_load_rechecks_recovery_plan_before_calling_engine(tmp_path):
    model, base, _ = setup()
    engine = FakeEngine(model, base, accum=1)
    cfg = Config.small_run(mode="enforce", liveness=False)
    audit = tmp_path / "audit.jsonl"
    save_dir = tmp_path / "checkpoints"
    checkpoint = save_dir / "global_step1" / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"original checkpoint")
    guard = DeepSpeedGuard(engine, cfg, audit_path=audit)
    loss = model(torch.zeros(1, 16)).square().mean()
    engine.backward(loss)
    engine.step()
    guard.step(loss)
    guard.save_checkpoint(str(save_dir), data_state={"offset": 1})
    guard.close(report=False)

    model, base, _ = setup(seed=3)
    restarted_engine = FakeEngine(model, base, accum=1)
    restarted_engine.saved = engine.saved
    restarted_engine.load_checkpoint = Mock(wraps=restarted_engine.load_checkpoint)
    restarted = DeepSpeedGuard(restarted_engine, cfg, audit_path=audit)
    plan = restarted.resume_plan()
    assert plan["ok"]
    reposition = Mock()
    restarted.load_checkpoint(plan=plan, reposition=reposition)
    reposition.assert_called_once_with({"offset": 1})
    restarted_engine.load_checkpoint.assert_called_once_with(str(save_dir), tag="global_step1")
    restarted.close(report=False)

    restarted_engine.load_checkpoint.reset_mock()
    retry = DeepSpeedGuard(restarted_engine, cfg, audit_path=audit)
    plan = retry.resume_plan()
    assert plan["ok"]
    checkpoint.write_bytes(b"changed checkpoint")
    with pytest.raises(CheckpointError, match="changed since they were saved"):
        retry.load_checkpoint(plan=plan)
    with pytest.raises(CheckpointError, match="no usable checkpoint"):
        retry.load_checkpoint(str(save_dir), tag="global_step1")
    restarted_engine.load_checkpoint.assert_not_called()
    retry.close(report=False)


def test_sharded_checkpoint_saved_by_another_rank_still_verifies(tmp_path):
    """DeepSpeed stores client_state from rank 0 only: under ZeRO every other
    rank must verify its own partition against its own fingerprint."""
    model, base, w = setup()
    cfg = inmem(Config.small_run(burn_in=50, mode="enforce"))
    guard = RunGuard(model, base, cfg, audit_path=tmp_path / "a.jsonl", sharded=True)
    loop(guard, model, GroupwiseStepper(base), w, 30)
    path = str(tmp_path / "ck")
    sd = guard.on_checkpoint(29, path)
    saved = copy.deepcopy({"m": model.state_dict(), "o": base.state_dict()})
    assert sd["fingerprints_by_rank"] and len(sd["fingerprints_by_rank"]) == 1
    guard.close(report=False)

    def resume(sd_variant):
        g = RunGuard(model, base, cfg, audit_path=tmp_path / "a.jsonl", sharded=True)
        model.load_state_dict(saved["m"])
        base.load_state_dict(saved["o"])
        g.load_state_dict(sd_variant)
        res = g.on_resume(29, path)
        g.close(report=False)
        return res

    other = copy.deepcopy(sd)  # as if written by rank 3 holding a different partition
    other["rank"] = 3
    other["fingerprint"] = {"tensors": {"x": {"param": [1.0, 1.0]}}, "sha256": "0" * 64}
    assert resume(other)["verified"]
    legacy = copy.deepcopy(other)  # no per-rank list: falls back to the record's per-rank sha256
    legacy["fingerprints_by_rank"] = None
    res = resume(legacy)
    assert res["verified"] and "exact" in res["fingerprint_check"][0]
    assert replay(read(tmp_path / "a.jsonl")).ok
