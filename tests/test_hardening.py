"""Recovery hardening: strict restores, checkpoint loading that checks what it loads, the
RunGuard-state allowlist, audit anchors, replica checksums, integrity levels by optimizer,
recovery targets in enforce mode, and handing a restart to an external supervisor."""

import ast
import hashlib
import json
import os
import pickle
import subprocess
import sys
from importlib.metadata import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from test_safety import Run

from runguard import Config, RunGuard, cli
from runguard import guard as guard_mod
from runguard.audit import check_anchor, read, record_hash, replay, verify
from runguard.guard import EXIT_RESTART, CheckpointError, RestoreError, hash_path, replica_fingerprint
from runguard.state import cuda_rng_mismatch


def _diverged(tmp_path, **kw):
    """A run with complete, hashed checkpoints every 100 steps that diverges at 520:
    the rollback targets the checkpoint at 400."""
    r = Run(tmp_path, **kw)
    ds = r.train(0, 1000, blowup_at=520)
    assert ds[-1].halt and ds[-1].rollback_to["step"] == 400
    return r


def _params(model):
    return [p.detach().clone() for p in model.parameters()]


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _kinds(log, kind):
    return [x for x in read(log) if x["kind"] == kind]


# -- strict restore --------------------------------------------------------------------------

def test_strict_restore_refuses_a_missing_component_before_touching_the_run(tmp_path):
    r = _diverged(tmp_path)
    plan = r.guard.plan_recovery()
    payload = r.guard.load_checkpoint(plan)
    before = _params(r.model)
    with pytest.raises(RestoreError) as e:
        r.guard.restore(payload)                       # enforce mode: strict; the scheduler is not given
    assert any("scheduler" in p for p in e.value.problems) and not e.value.loaded
    assert _same(before, _params(r.model))             # refused before anything was loaded
    inc = r.guard.monitor.open
    assert inc.status == "action_required"             # the incident stays open ...
    assert inc.rollback_to["step"] == 300              # ... re-targeted past the rejected checkpoint
    rej = _kinds(tmp_path / "a.jsonl", "checkpoint_rejected")[-1]["data"]
    assert rej["checkpoint_step"] == 400 and "before loading" in rej["why"]

    plan = r.guard.plan_recovery()                     # the next target restores completely
    out = r.guard.restore(r.guard.load_checkpoint(plan), scheduler=r.sched)
    assert out["strict"] and out["verified"] and out["incomplete"] == []
    assert inc.status == "resolved"
    r.guard.close(report=False)
    assert replay(read(tmp_path / "a.jsonl")).ok


def test_strict_restore_refuses_a_payload_that_differs_from_its_manifest(tmp_path):
    r = _diverged(tmp_path)
    payload = r.guard.load_checkpoint(r.guard.plan_recovery())
    k = next(iter(payload["model"]))
    payload["model"][k] = payload["model"][k] + 1.0    # corrupted after it was hashed and saved
    before = _params(r.model)
    with pytest.raises(RestoreError) as e:
        r.guard.restore(payload, scheduler=r.sched)
    assert any(p.startswith("model: differs from the digest") for p in e.value.problems)
    assert _same(before, _params(r.model))


def test_shadow_restore_is_not_strict_but_reports_what_is_missing(tmp_path):
    r = _diverged(tmp_path, mode="enforce")
    out = r.guard.restore(r.guard.load_checkpoint(r.guard.plan_recovery()), strict=False)
    assert not out["strict"] and not out["verified"] and out["incomplete"] == ["scheduler"]


def test_a_checkpoint_for_another_model_or_other_parameter_groups_is_refused_before_loading(tmp_path):
    r = _diverged(tmp_path)
    payload = r.guard.load_checkpoint(r.guard.plan_recovery())
    other = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Dropout(0.1), torch.nn.Linear(32, 1))
    with pytest.raises(RestoreError) as e:
        r.guard.restore(payload, model=other, scheduler=r.sched)
    assert any(p.startswith("model: shapes differ") for p in e.value.problems) and not e.value.loaded
    ps = list(r.model.parameters())
    regrouped = torch.optim.AdamW([{"params": ps[:2]}, {"params": ps[2:]}], lr=3e-3)
    with pytest.raises(RestoreError) as e:
        r.guard.restore(payload, optimizer=regrouped, scheduler=r.sched)
    assert any("other parameter groups" in p for p in e.value.problems)
    # not strict: reported as not restored, never raised from load_state_dict
    out = r.guard.restore(payload, model=other, scheduler=r.sched, strict=False)
    assert out["components"]["model"].startswith("NOT restored: load_state_dict raised") and "model" in out["incomplete"]


def _cuda_states(n):
    if torch.cuda.is_available():
        return [torch.cuda.get_rng_state()] * n
    return [torch.zeros(16, dtype=torch.uint8)] * n


def test_a_cuda_rng_saved_for_other_devices_is_refused_when_exact(tmp_path):
    n = (torch.cuda.device_count() if torch.cuda.is_available() else 0) + 1
    assert "CUDA RNG saved for" in cuda_rng_mismatch({"cuda": _cuda_states(n)})
    r = _diverged(tmp_path)
    payload = r.guard.load_checkpoint(r.guard.plan_recovery())
    # as if saved on a machine with another number of GPUs: the manifest agrees with the payload
    payload["rng"][0]["cuda"] = _cuda_states(n)
    payload["runguard"]["checkpoint"]["components"]["rng"] = [guard_mod.digest(payload["rng"][0])]
    with pytest.raises(RestoreError) as e:
        r.guard.restore(payload, scheduler=r.sched)
    assert any("CUDA RNG saved for" in p for p in e.value.problems)
    # not strict: restored as far as possible, and reported as a problem, never as a match
    out = r.guard.restore(payload, scheduler=r.sched, strict=False)
    assert out["components"]["rng"].startswith("PARTIAL") and "rng" in out["incomplete"]


# -- loading what was checked ----------------------------------------------------------------

def test_load_checkpoint_refuses_a_file_changed_after_the_preflight(tmp_path):
    r = _diverged(tmp_path)
    plan = r.guard.plan_recovery()
    assert plan["ok"]                                  # the pre-flight passed ...
    with open(plan["target"]["path"], "r+b") as f:     # ... then the file changes before it is loaded
        f.seek(-64, 2)
        f.write(b"\1" * 8)
    with pytest.raises(CheckpointError, match="changed since it was saved"):
        r.guard.load_checkpoint(plan)
    assert r.guard.monitor.open.rollback_to["step"] == 300
    assert "load refused" in _kinds(tmp_path / "a.jsonl", "checkpoint_rejected")[-1]["data"]["why"]


class Custom:
    pass


def test_load_checkpoint_is_weights_only_by_default(tmp_path):
    p = tmp_path / "x.pt"
    torch.save({"model": {"w": torch.ones(2)}, "extra": Custom()}, p)
    g = RunGuard(torch.nn.Linear(2, 1), torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1),
                 Config.small_run(), audit_path=tmp_path / "a.jsonl")
    tgt = {"step": 0, "path": str(p), "file": hash_path(p)}
    with pytest.raises(CheckpointError, match="Custom"):
        g.load_checkpoint(tgt)                         # a global other than numpy's: refused
    assert isinstance(g.load_checkpoint(tgt, weights_only=False)["extra"], Custom)
    with pytest.raises(CheckpointError, match="no file hash"):
        g.load_checkpoint({"step": 0, "path": str(p)})
    g.close(report=False)


# -- RunGuard's own state --------------------------------------------------------------------

class Evil:
    def __reduce__(self):
        return (os.getcwd, ())                         # harmless here; os.system in an attack


def test_runguard_state_cannot_name_arbitrary_globals(tmp_path):
    g = RunGuard(torch.nn.Linear(2, 1), torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1),
                 Config.small_run(), audit_path=tmp_path / "a.jsonl")
    blob = pickle.dumps(Evil())
    with pytest.raises(pickle.UnpicklingError, match="os|nt|posix"):
        g.load_state_dict({"monitor": blob, "monitor_sha256": hashlib.sha256(blob).hexdigest()})
    g.close(report=False)


def test_runguard_state_must_be_the_one_the_log_recorded(tmp_path):
    r = _diverged(tmp_path)
    rg = r.guard.load_checkpoint(r.guard.plan_recovery())["runguard"]
    other = pickle.dumps(r.guard.monitor)              # a valid monitor, but not the one saved at step 400
    r.guard.close(report=False)
    g2 = RunGuard(r.model, r.opt, Config.small_run(mode="enforce"), audit_path=tmp_path / "a.jsonl")
    with pytest.raises(ValueError, match="not the one the audit log recorded"):
        g2.load_state_dict(rg | {"monitor": other, "monitor_sha256": hashlib.sha256(other).hexdigest()})
    g2.load_state_dict(rg)                             # the recorded one loads
    g2.close(report=False)


def _glob(mod, name):                                  # a protocol-4 GLOBAL opcode
    return b"c" + mod.encode() + b"\n" + name.encode() + b"\n"


def test_runguard_state_cannot_reach_other_classes_through_dotted_names(tmp_path):
    # Under protocol 4 pickle resolves dotted names through a module's attributes:
    # runguard.config imports importlib.resources, through which operator.attrgetter
    # (a type, and callable) is reachable. Chained from Monitor.__init__.__globals__
    # it reaches __builtins__ and calls anything.
    from runguard.guard import _load_state
    for mod, name in [("runguard.config", "resources._common.pathlib.attrgetter"),
                      ("runguard.policy", "deque.__class__"), ("runguard.policy", "np.memmap"),
                      ("runguard.policy", "Monitor.__init__"), ("collections", "deque.__class__")]:
        with pytest.raises(pickle.UnpicklingError, match="may not reference"):
            _load_state(b"\x80\x04" + _glob(mod, name) + b".")
    # a name imported into an allowed module is not one of its classes
    with pytest.raises(pickle.UnpicklingError, match="may not reference"):
        _load_state(b"\x80\x04" + _glob("runguard.policy", "deque") + b".")
    g = RunGuard(torch.nn.Linear(2, 1), torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1),
                 Config.small_run(), audit_path=tmp_path / "a.jsonl")
    blob = pickle.dumps(g.monitor, protocol=4)        # the genuine state still loads
    assert type(_load_state(blob)).__name__ == "Monitor"
    g.close(report=False)


def test_runguard_state_the_log_never_recorded_is_refused_when_strict(tmp_path):
    r = _diverged(tmp_path)
    payload = r.guard.load_checkpoint(r.guard.plan_recovery())
    r.guard.close(report=False)
    fresh = tmp_path / "fresh.jsonl"                   # another run's log: no record of this checkpoint
    g = RunGuard(r.model, r.opt, Config.small_run(mode="enforce"), audit_path=fresh)
    with pytest.raises(ValueError, match="no record"):
        g.load_state_dict(payload["runguard"])
    with pytest.raises(RestoreError, match="runguard state: the audit log has no record"):
        g.restore(payload, scheduler=r.sched)
    g.close(report=False)
    g = RunGuard(r.model, r.opt, Config.small_run(), audit_path=tmp_path / "fresh2.jsonl")   # shadow: loads, says so
    g.load_state_dict(payload["runguard"])
    g.close(report=False)
    assert [x["data"]["state_in_log"] for x in _kinds(tmp_path / "fresh2.jsonl", "restore")] == ["unrecorded"]


def test_a_restore_in_a_new_process_keeps_the_checkpoint_usable(tmp_path):
    r = _diverged(tmp_path)
    plan = r.guard.plan_recovery()
    r.guard.close(report=False)                        # the job dies; a new process resumes the log
    r2 = Run(tmp_path)
    out = r2.guard.restore(r2.guard.load_checkpoint(plan), scheduler=r2.sched)
    assert out["verified"]
    rec = next(c for c in r2.guard.monitor.checkpoints if c["step"] == 400)
    assert rec["file"]["exists"]                       # its file hash, from the log: still a target
    assert any(x["data"].get("from_log") for x in _kinds(tmp_path / "a.jsonl", "checkpoint_file"))
    r2.guard.close(report=False)
    assert verify(tmp_path / "a.jsonl").ok and replay(read(tmp_path / "a.jsonl")).ok


def test_a_second_rollback_never_targets_the_abandoned_trajectory(tmp_path):
    # rolled back from 520 to 400, the run passes step 500 again and saves over ck500.pt: the
    # first trajectory's record of it must not be a target (it used to be picked, fail its
    # pre-flight, and have the new record rejected in its place, forever)
    r = _diverged(tmp_path)
    plan = r.guard.plan_recovery()
    r.guard.restore(r.guard.load_checkpoint(plan), scheduler=r.sched)
    assert [c["step"] for c in r.guard.monitor.checkpoints] == [100, 200, 300, 400]
    r.blown = False
    ds = r.train(401, 1000, blowup_at=560)
    assert ds[-1].halt and ds[-1].rollback_to["step"] == 500
    plan = r.guard.plan_recovery()
    assert plan["ok"] and plan["target"]["step"] == 500 and [c["ok"] for c in plan["checks"]] == [True]
    out = r.guard.restore(r.guard.load_checkpoint(plan), scheduler=r.sched)
    assert out["verified"]
    r.guard.close(report=False)
    assert replay(read(tmp_path / "a.jsonl")).ok


def test_a_restarted_process_resumes_the_recovery_the_last_one_decided(tmp_path):
    r = _diverged(tmp_path)
    inc = r.guard.monitor.open
    r.guard.close(report=False)                        # as after exit_for_restart(): nothing restored
    with open(tmp_path / "ck400.pt", "r+b") as f:      # and the decided target is damaged meanwhile
        f.seek(-64, 2)
        f.write(b"" * 8)
    r2 = Run(tmp_path)                                 # the supervisor's restart: a new process, same log
    assert r2.guard.monitor.open is None and not r2.guard.plan_recovery()["ok"]
    plan = r2.guard.resume_plan()
    assert plan["ok"] and plan["target"]["step"] == 300 and plan["restarted_process"]
    assert plan["pending"]["id"] == inc.id and plan["action"] == "rollback"
    assert [c["checkpoint_step"] for c in plan["checks"]] == [400, 300] and not plan["checks"][0]["ok"]
    out = r2.guard.restore(r2.guard.load_checkpoint(plan), scheduler=r2.sched)
    assert out["verified"] and out["resume"]["resolves"] == [inc.id]
    r2.guard.close(report=False)
    log = tmp_path / "a.jsonl"
    assert verify(log).ok and replay(read(log)).ok
    r3 = Run(tmp_path)                                 # nothing pending now: the latest usable checkpoint,
    plan = r3.guard.resume_plan()                      # never the one rejected
    assert plan["ok"] and plan["pending"] is None and plan["target"]["step"] == 300
    r3.guard.close(report=False)


def test_a_restarted_process_keeps_a_stop(tmp_path):
    r = Run(tmp_path)
    r.train(0, 1000, blowup_at=120)                    # before any checkpoint: enforce mode can only stop
    assert r.guard.decision.action == "stop"
    r.guard.close(report=False)
    plan = Run(tmp_path).guard.resume_plan()
    assert not plan["ok"] and "decided stop" in plan["reason"]


def test_a_crash_without_a_decision_resumes_from_the_latest_checkpoint(tmp_path):
    r = Run(tmp_path)
    r.train(0, 450)
    r.guard.close(report=False)
    plan = Run(tmp_path).guard.resume_plan()
    assert plan["ok"] and plan["target"]["step"] == 400 and plan["pending"] is None and plan["action"] == "resume"


@pytest.mark.parametrize("legacy_log", [False, True])
def test_restart_excludes_checkpoint_saved_during_a_closed_incident(tmp_path, monkeypatch, legacy_log):
    r = Run(tmp_path)
    r.train(0, 200)
    step = r.guard.step
    with monkeypatch.context() as m:
        m.setattr(r.guard, "step", lambda loss, i: step(loss + 100, i))
        assert r.train(200, 201)[0].action == "watch"
    inc = r.guard.monitor.open.id
    r.train(201, 295)
    assert r.guard.monitor.open is None
    assert r.guard.monitor.rollback_target(200)["step"] == 100
    r.guard.close(report=False)

    log = tmp_path / "a.jsonl"
    records = read(log)
    record = next(row["data"]["record"] for row in records if row["kind"] == "checkpoint" and row["step"] == 200)
    assert record["during_incident"] == inc
    if legacy_log:
        del record["during_incident"]
        for i, row in enumerate(records):
            if i:
                row["prev"] = records[i - 1]["hash"]
            row["hash"] = record_hash(row)
        log.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    restarted = Run(tmp_path)
    assert restarted.guard.resume_plan()["target"]["step"] == 100
    restarted.guard.close(report=False)
    assert verify(log).ok and replay(read(log)).ok


def test_readme_pytorch_loop_retries_restore_before_another_optimizer_step():
    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    if readme_path.is_file():
        readme = readme_path.read_text(encoding="utf-8")
    else:
        # The wheel stores README.md as its Core Metadata description.
        readme = metadata("runguard-train")["Description"]
    section = readme.split("## Quick start (PyTorch)", 1)[1]
    snippet = section.split("```python\n", 1)[1].split("```", 1)[0]
    loop = next(node for node in ast.parse(snippet).body if isinstance(node, ast.While))
    guard = Mock()
    guard.step.side_effect = [SimpleNamespace(halt=True, action="rollback", reason="divergence"),
                              SimpleNamespace(halt=False)]
    guard.plan_recovery.side_effect = [
        {"ok": True, "action": "rollback", "target": {"step": 1}},
        {"ok": True, "action": "rollback", "target": {"step": 0}},
    ]
    events = []

    def restore(*args, **kwargs):
        events.append("restore")
        if events.count("restore") == 1:
            raise RestoreError(["data reposition failed"], loaded=True)

    guard.restore.side_effect = restore
    optimizer = Mock()
    optimizer.step.side_effect = lambda: events.append("optimizer")
    batches = Mock()
    batches.__next__ = Mock()
    env = {"step": 1, "total_steps": 2, "guard": guard, "optimizer": optimizer, "batches": batches,
           "model": Mock(), "torch": Mock(), "scheduler": Mock(), "scaler": None,
           "CheckpointError": CheckpointError, "RestoreError": RestoreError}
    exec(compile(ast.Module(body=[loop], type_ignores=[]), "README.md", "exec"), env)
    assert events == ["optimizer", "restore", "restore", "optimizer"]


# -- audit anchors ---------------------------------------------------------------------------

def test_a_checkpoint_anchors_the_log_against_a_full_rewrite(tmp_path):
    r = _diverged(tmp_path)
    ck = r.guard.plan_recovery()["target"]["path"]
    anchor = r.guard.load_checkpoint(r.guard.plan_recovery())["runguard"]["audit_anchor"]
    r.guard.close(report=False)
    log = tmp_path / "a.jsonl"
    assert check_anchor(log, anchor["seq"], anchor["hash"])[0]
    assert cli.main(["verify", str(log), "--anchor", ck]) == 0
    # rewrite the whole log consistently (an edited record, every later hash recomputed)
    recs, prev, out = read(log), None, []
    for rec in recs:
        if rec["kind"] == "header":
            rec["data"]["run_name"] = "rewritten"
        if prev is not None:
            rec["prev"] = prev
        rec["hash"] = record_hash(rec)
        prev = rec["hash"]
        out.append(json.dumps(rec, sort_keys=True, separators=(",", ":")))
    fake = tmp_path / "b.jsonl"
    fake.write_text("\n".join(out) + "\n", encoding="utf-8")
    assert verify(fake).ok                             # the chain alone cannot tell ...
    assert not check_anchor(fake, anchor["seq"], anchor["hash"])[0]   # ... the anchor can
    assert cli.main(["verify", str(fake), "--anchor", f"{anchor['seq']}:{anchor['hash']}"]) == 1


# -- replica checksums -----------------------------------------------------------------------

def _rows(*ts):
    return replica_fingerprint([torch.nn.Parameter(t) for t in ts])


def test_replica_checksum_catches_what_sums_miss(monkeypatch):
    a = torch.arange(1000, dtype=torch.float32)
    assert torch.equal(_rows(a), _rows(a.clone()))
    b = a.clone()
    b[[3, 7]] = b[[7, 3]]                              # permuted
    c = a.clone()
    c[10] += 1.0
    c[20] -= 1.0                                       # compensating: the sum is exactly the same
    for x in (b, c):
        ra, rx = _rows(a)[0], _rows(x)[0]
        assert ra[0] == rx[0] and ra[1] != rx[1] and ra[2] != rx[2]
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.float64):   # one bit flip in any dtype
        x = torch.randn(257, generator=torch.Generator().manual_seed(0)).to(dt)
        y = x.clone()
        bits = {8: torch.int64, 4: torch.int32, 2: torch.int16}[x.element_size()]
        y.view(bits)[100] ^= 1
        assert not torch.equal(_rows(x)[0, 1:], _rows(y)[0, 1:]), dt
    # two opposite flips 31 or 62 bits apart differ by a multiple of 2^31 - 1: folded whole,
    # an element would hide them; split into 16-bit limbs, they are two limb changes
    for dt, pairs in ((torch.float32, [(0, 31)]), (torch.float64, [(0, 31), (0, 62), (1, 32), (32, 63)])):
        nb = 8 * torch.tensor([], dtype=dt).element_size()
        bits = {64: torch.int64, 32: torch.int32}[nb]
        bit = lambda k: (1 << k) if k < nb - 1 else -(1 << k)   # noqa: E731 - the sign bit, as a signed value
        for lo, hi in pairs:
            x = torch.randn(64, generator=torch.Generator().manual_seed(2)).to(dt)
            v = x.view(bits)
            v[7] = (v[7] & ~bit(lo)) | bit(hi)                  # bit lo = 0, bit hi = 1
            y = x.clone()
            y.view(bits)[7] ^= bit(lo) | bit(hi)               # lo 0 -> 1, hi 1 -> 0: + 2^lo - 2^hi
            assert not torch.equal(_rows(x)[0, 1:], _rows(y)[0, 1:]), (dt, lo, hi)
    # elements swapped between chunks are caught too (position-dependent chunk multipliers)
    monkeypatch.setattr(guard_mod, "_TABLE", 64)
    monkeypatch.setattr(guard_mod, "_W_CPU", None)
    x = torch.randn(256, generator=torch.Generator().manual_seed(1))
    y = x.clone()
    y[[5, 69]] = y[[69, 5]]
    assert not torch.equal(_rows(x)[0, 1:], _rows(y)[0, 1:])
    # the two checksums' chunk multipliers are never proportional: a change at the same offset
    # of two chunks that cancels in one checksum does not cancel in the other
    P, (b0, b1) = guard_mod._P, guard_mod._B
    m0 = [pow(b0, k + 1, P) for k in range(2000)]
    m1 = [pow(b1, k + 1, P) for k in range(2000)]
    assert all((m0[k] * m1[k2] - m0[k2] * m1[k]) % P for k in range(0, 2000, 7) for k2 in range(k + 1, 2000, 3))
    assert guard_mod._W_CPU.device.type == "cpu"       # nothing is kept on an accelerator


# -- integrity levels ------------------------------------------------------------------------

class Lion(torch.optim.Optimizer):
    """Not a torch optimizer: an update rule RunGuard does not know."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99)):
        super().__init__(params, {"lr": lr, "betas": betas})

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("exp_avg", torch.zeros_like(p))
                p.add_(torch.sign(m * b1 + p.grad * (1 - b1)), alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


OPTIMIZERS = {
    "sgd_momentum": (lambda ps: torch.optim.SGD(ps, lr=1e-2, momentum=0.9), "between_steps"),
    "adafactor": (lambda ps: torch.optim.Adafactor(ps, lr=1e-2), "between_steps"),
    "lion": (lambda ps: Lion(ps, lr=1e-3), "between_steps"),
    "nadam": (lambda ps: torch.optim.NAdam(ps, lr=1e-3), "moment_sums"),
    "adamw_two_groups": (lambda ps: torch.optim.AdamW([{"params": ps[:2], "lr": 1e-3},
                                                       {"params": ps[2:], "lr": 3e-3, "weight_decay": 0.0}]),
                         "update_recomputed"),
}


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_each_optimizer_reports_what_its_checks_cover(tmp_path, name):
    if name == "adafactor" and not hasattr(torch.optim, "Adafactor"):
        pytest.skip("torch.optim.Adafactor needs torch >= 2.5")
    make, level = OPTIMIZERS[name]
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = make(list(model.parameters()))
    g = RunGuard(model, opt, Config.small_run(), audit_path=tmp_path / "a.jsonl")
    gen = torch.Generator().manual_seed(1)
    for step in range(60):
        x = torch.randn(32, 8, generator=gen)
        loss = (model(x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        g.step(loss, step)
        if step == 50:
            g.on_checkpoint(step, "mem")
    assert g.integrity.violations == []                # clean on every optimizer
    hdr = _kinds(tmp_path / "a.jsonl", "header")[0]["data"]
    assert hdr["integrity"]["level"] == level
    ck = _kinds(tmp_path / "a.jsonl", "checkpoint")[0]["data"]
    assert ck["record"]["integrity_level"] == level and ck["integrity"]["level"] == level
    if level == "update_recomputed":                   # sampled: the coverage says how much
        cov = ck["integrity"]
        assert cov["tensors_with_grad"] == 4 and 0 < cov["p_detect_one_step_whole_tensor"] <= 1
        assert cov["tensors_recomputed"] > 0
    # between-step checks hold for every optimizer: a corrupted state tensor is caught
    p = next(iter(model.parameters()))
    st = opt.state[p]
    key = next((k for k, v in st.items() if torch.is_tensor(v) and v.numel() > 1), None)
    if key is not None:
        st[key].view(-1)[0] += 1.0
        x = torch.randn(32, 8, generator=gen)
        loss = (model(x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        g.step(loss, 60)
        assert any(v.check.startswith("between") for v in g.integrity.violations), name
    g.close(report=False)


class AdamW(torch.optim.Optimizer):
    """Named like AdamW, state under other keys (as bitsandbytes' 8-bit AdamW: state1 /
    state2), and a wrong update (lr x 10) that the sampled check would catch."""

    def __init__(self, params, lr=1e-3):
        super().__init__(params, dict(lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                st = self.state[p]
                if not st:
                    st.update(step=0, state1=torch.zeros_like(p), state2=torch.zeros_like(p))
                st["step"] += 1
                st["state1"].mul_(b1).add_(p.grad, alpha=1 - b1)
                st["state2"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.add_(st["state1"] / (st["state2"].sqrt() + g["eps"]), alpha=-10 * g["lr"])


class SkippingAdam(torch.optim.Adam):
    """Skips every other step entirely, as a fused Adam does on AMP overflow."""

    calls = 0

    def step(self, closure=None):
        SkippingAdam.calls += 1
        if SkippingAdam.calls % 2 == 0:
            return None
        return super().step(closure)


def _train_integrity(opt_cls, steps=20, **kw):
    from runguard.integrity import AdamIntegrity
    torch.manual_seed(0)
    model = torch.nn.Sequential(*[torch.nn.Linear(16, 16) for _ in range(4)])
    opt = opt_cls(model.parameters())
    ai = AdamIntegrity(opt, **kw)
    seen = []
    orig = ai._recompute

    def recompute(n, p, *a):
        ok = orig(n, p, *a)
        if ok:
            seen.append((n, id(p)))
        return ok
    ai._recompute = recompute
    for _ in range(steps):
        opt.zero_grad()
        model(torch.randn(8, 16)).pow(2).mean().backward()
        opt.step()
    ai.flush()
    return ai, seen


def test_the_integrity_level_is_what_ran_not_what_the_class_name_promises():
    ai, seen = _train_integrity(AdamW, sample_tensors=2, sample_size=16)
    cov = ai.coverage()
    assert seen == [] and ai.moment_checks == 0       # state1 / state2: nothing could be checked in-step
    assert cov["level"] == "between_steps" and "tensors_recomputed" not in cov
    ai, _ = _train_integrity(lambda ps: torch.optim.AdamW(ps, lr=1e-3), sample_tensors=2, sample_size=0)
    assert ai.level == "moment_sums" and ai.sampled_tensors == 0
    ai, _ = _train_integrity(lambda ps: torch.optim.AdamW(ps, lr=1e-3), sample_tensors=2, sample_size=16)
    assert ai.level == "update_recomputed" and ai.violations == []


def test_skipped_picks_are_not_counted_and_keep_their_turn():
    SkippingAdam.calls = 0
    ai, seen = _train_integrity(lambda ps: SkippingAdam(ps, lr=1e-3), steps=200, sample_tensors=2, sample_size=16)
    cov = ai.coverage()
    assert ai.violations == []
    assert cov["tensors_recomputed"] == len(seen) == 2 * cov["recomputed_steps"] == 200
    assert cov["picks_skipped"] > 0 and cov["elements_recomputed"] == 16 * len(seen)
    # every tensor is recomputed within the stated bound, counted in steps whose sample was recomputed
    steps = sorted({n for n, _ in seen})
    order = {n: i for i, n in enumerate(steps)}
    last: dict = {}
    worst = 0
    for n, pid in seen:
        if pid in last:
            worst = max(worst, order[n] - last[pid])
        last[pid] = order[n]
    assert len(last) == 8 and worst <= cov["persistent_fault_within_recomputed_steps"], worst


def test_the_report_states_coverage_per_checked_step():
    from runguard.report import _coverage, _integrity_method
    cov = {"level": "update_recomputed", "every": 4, "tensors_with_grad": 8, "tensors_per_check": 8,
           "elements_per_tensor": 64, "tensors_recomputed": 80, "p_detect_one_step_whole_tensor": 1.0,
           "persistent_fault_within_recomputed_steps": 1, "picks_skipped": 0}
    text = _coverage(cov)
    assert "p = 1 when it falls on a checked step (0.25 at a random step" in text and "x 4 training steps" in text
    sgd = _integrity_method({"integrity_every": 1}, {"level": "between_steps", "what": "between-step only"})
    assert "recomputed in float64" not in sgd and "sum invariants" not in sgd
    adam = _integrity_method({"integrity_every": 1, "integrity_sample_size": 32, "integrity_sample_tensors": 4},
                             {"level": "update_recomputed", "what": "x"})
    assert "32 random elements of 4 tensors" in adam


# -- enforce mode recovers only to complete, hashed checkpoints -----------------------------

def _blowup_run(tmp_path, mode, save):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    g = RunGuard(model, opt, Config.small_run(burn_in=150, stats_every=5, mode=mode),
                 audit_path=tmp_path / "a.jsonl")
    gen = torch.Generator().manual_seed(1)
    w = torch.randn(16, 1, generator=torch.Generator().manual_seed(3))
    d = None
    for step in range(900):
        x = torch.randn(64, 16, generator=gen)
        loss = torch.nn.functional.mse_loss(model(x), x @ w)
        opt.zero_grad()
        loss.backward()
        if step == 520:
            for grp in opt.param_groups:
                grp["lr"] *= 300.0
        opt.step()
        d = g.step(loss, step)
        if d.action in ("rollback", "restart", "stop"):
            break
        if step % 100 == 0 and step > 0:
            save(g, step, tmp_path / f"ck{step}.pt")
    g.close(report=False)
    return d


def test_enforce_mode_does_not_recover_to_an_incomplete_or_unhashed_checkpoint(tmp_path):
    only_registered = lambda g, s, p: g.on_checkpoint(s, str(p))                       # noqa: E731
    d = _blowup_run(tmp_path / "a", "enforce", only_registered)
    assert d.action == "stop" and d.rollback_to is None and "operator decides" in d.reason

    def captured_not_hashed(g, s, p):
        p.parent.mkdir(exist_ok=True)
        torch.save(g.capture(s, p, data_state={"i": s}), p)                             # no checkpoint_saved()
    d = _blowup_run(tmp_path / "b", "enforce", captured_not_hashed)
    assert d.action == "stop" and d.rollback_to is None

    def complete(g, s, p):
        captured_not_hashed(g, s, p)
        g.checkpoint_saved(p)
    d = _blowup_run(tmp_path / "c", "enforce", complete)
    assert d.action == "rollback" and d.rollback_to["step"] == 400 and d.rollback_to["complete"]
    # shadow mode still names the best checkpoint it has, as a recommendation
    d = _blowup_run(tmp_path / "d", "shadow", only_registered)
    assert d.action == "rollback" and d.rollback_to["step"] == 400 and not d.halt


def test_logs_written_before_these_options_replay_with_the_old_behaviour():
    d = Config.small_run(mode="enforce").to_dict()
    for k in ("replica_checksum", "strict_restore"):
        d.pop(k)
    d["policy"].pop("require_complete_target")
    old = Config.from_dict(d)
    assert old.replica_checksum is False and old.strict_restore is False
    assert old.policy.require_complete_target is False


# -- restarts belong to an external supervisor -----------------------------------------------

def test_exit_for_restart_leaves_a_closed_log_and_a_restart_exit_code(tmp_path):
    code = (
        "import sys, torch\n"
        "from runguard import Config, RunGuard\n"
        "m = torch.nn.Linear(2, 1); o = torch.optim.SGD(m.parameters(), lr=0.1)\n"
        "g = RunGuard(m, o, Config.small_run(), audit_path=sys.argv[1])\n"
        "for s in range(5):\n"
        "    l = m(torch.ones(1, 2)).sum(); o.zero_grad(); l.backward(); o.step(); g.step(l, s)\n"
        "g.exit_for_restart({'kind': 'stall', 'suspects': [1]})\n"
        "print('not reached')\n")
    log = tmp_path / "a.jsonl"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    res = subprocess.run([sys.executable, "-c", code, str(log)], capture_output=True, text=True, env=env,
                         stdin=subprocess.DEVNULL, timeout=120)
    assert res.returncode == EXIT_RESTART, res.stderr
    assert "not reached" not in res.stdout
    assert verify(log).ok
    close = _kinds(log, "close")[-1]["data"]
    assert close["exit_for_restart"] and close["report"]["suspects"] == [1] and close["steps"] == 5
