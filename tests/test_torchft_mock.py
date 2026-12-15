"""TorchFT integration against a MOCKED Manager (no TorchFT installed, one process).

These are unit tests of RunGuard's side of the integration: the optimizer transaction, the
veto and halt exchange, heal verification, the recovery state machine and the audit records.
`FakeManager` is written from TorchFT's API as read in its source (docs/torchft_integration.md)
and copies no TorchFT code; it mimics only behaviour confirmed there:
- `should_commit()` applies a pending heal's state-dict functions before the vote, votes False
  if `report_error()` was called since `start_quorum()`, and increments the step only on True;
- `allreduce()` averages over participants and is a no-op once the Manager has errored.
Peer groups are scripted (their flags, their heal payloads). Nothing here is a real
distributed or multi-process recovery test; those are in docs/distributed_validation.md.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from runguard import Config, RunGuard
from runguard.audit import read, replay, verify
from runguard.integrations.torchft import (RecoveryState, TorchFTConfig, TorchFTGuard, TorchFTHalt,
                                           TorchFTIntegrationError)

S = RecoveryState
pytestmark = pytest.mark.filterwarnings("ignore:RunGuard/TorchFT. quorum safety not checked")


class FakeWork:
    def __init__(self, ok=True):
        self.ok = ok

    def wait(self):
        return self.ok


class FakeManager:
    def __init__(self):
        self._step = 0
        self._errored = None
        self.fns = {}
        self.peer_flags = []        # per allreduce call: list of the other groups' tensors (scripted)
        self.pending = None         # (max_step, {key: user state}) for the next should_commit
        self.votes = []

    def register_state_dict_fn(self, key, load, save):
        assert key not in self.fns
        self.fns[key] = (load, save)

    def start_quorum(self):
        self._errored = None

    def allreduce(self, t):
        if self._errored is not None:
            return FakeWork(True)
        peers = self.peer_flags.pop(0) if self.peer_flags else []
        for p in peers:
            t.add_(torch.as_tensor(p, dtype=t.dtype))
        t.div_(1 + len(peers))
        return FakeWork(True)

    def report_error(self, e):
        self._errored = e

    def errored(self):
        return self._errored

    def should_commit(self, timeout=None):
        if self.pending is not None:
            step, user = self.pending
            self.pending = None
            self._step = step
            for key, (load, _) in self.fns.items():
                if key in user:
                    load(user[key])
        vote = self._errored is None
        self.votes.append(vote)
        if vote:
            self._step += 1
        return vote

    def current_step(self):
        return self._step

    def state_dict(self):
        return {"step": self._step, "batches_committed": self._step}

    def load_state_dict(self, sd):
        self._step = sd["step"]


def _group(tmp_path, name, mode="enforce", seed=0, **ftkw):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = Config.small_run(mode=mode)
    guard = RunGuard(model, opt, cfg, audit_path=tmp_path / f"{name}.jsonl", replica_check=False,
                     skipped_step_is_overflow=False)
    mgr = FakeManager()
    ft = TorchFTGuard(guard, mgr, opt, TorchFTConfig(group_id=name, **ftkw), model=model)
    return ft, model, opt, mgr


def _train(ft, model, steps, gen, before_step=None):
    out = []
    for _ in range(steps):
        ft.zero_grad()
        x = torch.randn(32, 8, generator=gen)
        loss = (model(x) ** 2).mean()
        loss.backward()
        if before_step is not None:
            before_step(ft)
        committed = ft.step()
        d = ft.after_step(loss)
        out.append((committed, d))
    return out


def _kinds(log, kind):
    return [r for r in read(log) if r["kind"] == kind]


def _events(log, kind=None):
    return [r["data"] for r in read(log) if r["kind"] == "torchft_event" and (kind is None or r["data"]["kind"] == kind)]


def _durable_checkpoint(ft, tmp_path, name):
    path = tmp_path / f"{name}.pt"
    payload = ft.capture(path, data_state={"epoch": 0, "position": ft.attempt})   # this replica's data position
    torch.save(payload, path)
    ft.guard.checkpoint_saved(path)
    return path


# -- 1. normal training ---------------------------------------------------------------------

def test_normal_steps_commit_and_the_log_verifies_and_replays(tmp_path):
    ft, model, _, mgr = _group(tmp_path, "g0")
    out = _train(ft, model, 30, torch.Generator().manual_seed(1))
    assert all(c for c, _ in out) and mgr.current_step() == 30
    assert ft.state == S.HEALTHY and ft.guard.integrity.violations == []
    assert ft.heal.manifest is not None and ft.heal.manifest["clean"] and ft.heal.manifest["torchft_step"] == 30
    ft.close(report=False)
    log = tmp_path / "g0.jsonl"
    assert verify(log).ok and replay(read(log)).ok
    (hdr,) = _kinds(log, "torchft_header")
    assert hdr["data"]["group_id"] == "g0" and hdr["data"]["initial_state"] == "HEALTHY"


def test_construction_refuses_settings_that_would_misread_torchft(tmp_path):
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.AdamW(model.parameters())
    g = RunGuard(model, opt, Config.small_run(), audit_path=tmp_path / "a.jsonl", replica_check=False)
    with pytest.raises(TorchFTIntegrationError, match="skipped_step_is_overflow"):
        TorchFTGuard(g, FakeManager(), opt, TorchFTConfig(group_id="g"))
    g.close(report=False)
    g = RunGuard(model, opt, Config.small_run(), audit_path=tmp_path / "b.jsonl", replica_check=False,
                 skipped_step_is_overflow=False)
    with pytest.raises(TorchFTIntegrationError, match="inner torch optimizer"):
        TorchFTGuard(g, FakeManager(), object(), TorchFTConfig(group_id="g"))
    with pytest.raises(ValueError, match="group_id"):
        TorchFTConfig(group_id="")
    g.close(report=False)


# -- 2. a peer vetoes, or commits fail: nothing is mistaken for divergence --------------------

def test_failed_commits_skip_the_update_without_a_false_incident(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g0")
    gen = torch.Generator().manual_seed(2)
    _train(ft, model, 10, gen)
    mgr.peer_flags = [[[1.0, 0.0]]] * 6           # another group vetoes 6 steps in a row
    before = [p.detach().clone() for p in model.parameters()]
    out = _train(ft, model, 6, gen)
    assert [c for c, _ in out] == [False] * 6
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))   # no update applied
    assert all(d.action == "continue" for _, d in out) and ft.guard.monitor.incidents == []
    assert ft.state == S.SUSPECTED                 # 3+ failed commits in a row
    _train(ft, model, 5, gen)
    assert ft.state == S.HEALTHY
    vetoes = _events(tmp_path / "g0.jsonl", "veto")
    assert len(vetoes) == 6 and all(not v["data"]["local"] and v["data"]["any"] for v in vetoes)
    ft.close(report=False)
    assert replay(read(tmp_path / "g0.jsonl")).ok


# -- 3. corruption between steps: caught before the vote, vetoed everywhere ------------------

def test_corruption_between_steps_is_vetoed_before_the_commit(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g0")
    gen = torch.Generator().manual_seed(3)
    _train(ft, model, 60, gen)
    _durable_checkpoint(ft, tmp_path, "ck60")

    def corrupt(ft):
        with torch.no_grad():
            next(iter(model.parameters())).view(-1)[0] += 0.5   # after the last commit, before this vote

    ft.zero_grad()
    loss = (model(torch.randn(32, 8, generator=gen)) ** 2).mean()
    loss.backward()
    corrupt(ft)
    sent = []
    mgr.allreduce = lambda t, _orig=mgr.allreduce: (sent.append(t.clone()), _orig(t))[1]
    committed = ft.step()
    assert not committed and sent[0].tolist() == [1.0, 0.0]          # this group's veto went to the others
    with pytest.raises(TorchFTHalt, match="restart"):                 # exit_on_restart is off: an operator decides
        ft.after_step(loss)
    assert ft.state == S.MANUAL_INTERVENTION
    assert ft.guard.decision.action == "restart" and ft.guard.decision.classification == "optimizer_state_corruption"
    states = [r["data"]["to"] for r in _kinds(tmp_path / "g0.jsonl", "torchft_state")]
    assert states == ["INCIDENT_CONFIRMED", "RECOVERY_REQUESTED", "MANUAL_INTERVENTION"]
    with pytest.raises(TorchFTHalt):
        ft.zero_grad()
    ft.close(report=False)
    assert replay(read(tmp_path / "g0.jsonl")).ok


def test_shadow_mode_records_but_never_vetoes(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g0", mode="shadow")
    gen = torch.Generator().manual_seed(4)
    _train(ft, model, 40, gen)
    flip = {"done": False}

    def corrupt(ft):
        if not flip["done"]:
            flip["done"] = True
            with torch.no_grad():
                next(iter(model.parameters())).view(-1)[0] += 0.5

    out = _train(ft, model, 3, gen, before_step=corrupt)
    assert all(c for c, _ in out)                                  # nothing vetoed
    (pre,) = _events(tmp_path / "g0.jsonl", "precommit")
    assert pre["data"]["acted"] is False and _events(tmp_path / "g0.jsonl", "veto") == []
    assert ft.state != S.MANUAL_INTERVENTION
    ft.close(report=False)


# -- 4. heals: verified, refused, duplicated --------------------------------------------------

def _source(tmp_path):
    src, smodel, _, smgr = _group(tmp_path, "src", seed=11)
    _train(src, smodel, 25, torch.Generator().manual_seed(5))
    return src, smodel, smgr


def test_a_verified_heal_loads_the_peers_state_and_resumes(tmp_path):
    src, smodel, smgr = _source(tmp_path)
    payload = src.heal.state()                    # what TorchFT's transport would carry
    ft, model, opt, mgr = _group(tmp_path, "g1", seed=12)
    gen = torch.Generator().manual_seed(6)
    _train(ft, model, 5, gen)
    assert not all(torch.equal(a, b) for a, b in zip(model.parameters(), smodel.parameters()))
    seen = {}
    real_load = ft.heal.load

    def load(sd):
        real_load(sd)
        seen["params"] = [p.detach().clone() for p in model.parameters()]
    mgr.fns["runguard_state"] = (load, mgr.fns["runguard_state"][1])
    mgr.pending = (payload["manifest"]["torchft_step"], {"runguard_state": payload})
    (committed, d), = _train(ft, model, 1, gen)
    assert committed and all(torch.equal(a, b) for a, b in zip(seen["params"], smodel.parameters()))
    (heal,) = _kinds(tmp_path / "g1.jsonl", "heal")
    assert heal["data"]["verified"] and heal["data"]["problems"] == []
    assert heal["data"]["components"]["model"] == "match" and heal["data"]["components"]["rng"].startswith("not")
    assert ft.state == S.RESUMED
    _train(ft, model, 10, gen)
    assert ft.state == S.HEALTHY and ft.guard.integrity.violations == []
    states = [r["data"]["to"] for r in _kinds(tmp_path / "g1.jsonl", "torchft_state")]
    assert states == ["RECOVERING", "VERIFYING", "RESUMED", "HEALTHY"]
    ft.close(report=False)
    src.close(report=False)
    assert replay(read(tmp_path / "g1.jsonl")).ok


def test_a_tampered_heal_is_refused_and_the_step_does_not_commit(tmp_path):
    src, smodel, smgr = _source(tmp_path)
    payload = src.heal.state()
    payload["model"] = {k: v.clone() for k, v in payload["model"].items()}
    k0 = next(iter(payload["model"]))
    payload["model"][k0].view(-1)[0] += 1e-3      # changed in transit
    ft, model, opt, mgr = _group(tmp_path, "g1", seed=12)
    gen = torch.Generator().manual_seed(7)
    _train(ft, model, 5, gen)
    before = [p.detach().clone() for p in model.parameters()]
    mgr.pending = (payload["manifest"]["torchft_step"], {"runguard_state": payload})
    (committed, _), = _train(ft, model, 1, gen)
    assert not committed and all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    (heal,) = _kinds(tmp_path / "g1.jsonl", "heal")
    assert not heal["data"]["verified"] and "SHA-256 mismatch" in heal["data"]["problems"][0]
    assert ft.state == S.RECOVERING
    # the next steps do not commit on this group's own state; a good heal then resumes it
    (committed, _), = _train(ft, model, 1, gen)
    assert not committed
    good = src.heal.state()
    mgr.pending = (good["manifest"]["torchft_step"], {"runguard_state": good})
    _train(ft, model, 1, gen)                     # healed; vetoed while waiting (async quorum: one more heal)
    mgr.pending = (good["manifest"]["torchft_step"], {"runguard_state": good})
    (committed, _), = _train(ft, model, 1, gen)
    assert committed and ft.state == S.RESUMED
    ft.close(report=False)
    src.close(report=False)
    assert replay(read(tmp_path / "g1.jsonl")).ok


def test_a_heal_from_an_unclean_peer_is_refused(tmp_path):
    src, smodel, smgr = _source(tmp_path)
    payload = src.heal.state()
    payload["manifest"] = dict(payload["manifest"], clean=False)
    ft, model, opt, mgr = _group(tmp_path, "g1", seed=12)
    gen = torch.Generator().manual_seed(8)
    _train(ft, model, 5, gen)
    mgr.pending = (payload["manifest"]["torchft_step"], {"runguard_state": payload})
    (committed, _), = _train(ft, model, 1, gen)
    assert not committed
    assert "had not passed RunGuard's checks" in _kinds(tmp_path / "g1.jsonl", "heal")[0]["data"]["problems"][0]
    ft.close(report=False)
    src.close(report=False)


def test_the_same_heal_delivered_twice_is_recorded_once(tmp_path):
    src, smodel, smgr = _source(tmp_path)
    payload = src.heal.state()
    ft, model, opt, mgr = _group(tmp_path, "g1", seed=12)
    gen = torch.Generator().manual_seed(9)
    _train(ft, model, 5, gen)
    step = payload["manifest"]["torchft_step"]
    mgr._step = step
    ft._in_step = True
    ft.heal.load(payload)
    ft.heal.load(payload)                         # a re-delivered callback
    ft._in_step = False
    assert len(_kinds(tmp_path / "g1.jsonl", "heal")) == 1
    assert len(_events(tmp_path / "g1.jsonl", "heal_duplicate")) == 1
    ft.close(report=False)
    src.close(report=False)


# -- 5. a job-wide decision halts every group at the same committed step ---------------------

def test_a_rollback_decision_halts_every_group_together(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g0")
    gen = torch.Generator().manual_seed(10)
    _train(ft, model, 100, gen)
    _durable_checkpoint(ft, tmp_path, "ck100")
    ft.coord.halt_requested = "group g0: RunGuard decided rollback (test)"   # as after_step sets it
    sent = []
    mgr.allreduce = lambda t, _orig=mgr.allreduce: (sent.append(t.clone()), _orig(t))[1]
    step_before = mgr.current_step()
    ft.zero_grad()
    loss = (model(torch.randn(32, 8, generator=gen)) ** 2).mean()
    loss.backward()
    assert ft.step() is False and sent[0].tolist() == [0.0, 1.0]   # the halt flag reached the exchange
    with pytest.raises(TorchFTHalt, match="rollback"):
        ft.after_step(loss)
    assert mgr.current_step() == step_before and ft.state == S.MANUAL_INTERVENTION
    ft.close(report=False)


def test_a_halt_asked_by_another_group_stops_this_one_without_committing(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g0")
    gen = torch.Generator().manual_seed(11)
    _train(ft, model, 20, gen)
    mgr.peer_flags = [[[0.0, 1.0]]]
    with pytest.raises(TorchFTHalt, match="another replica group"):
        _train(ft, model, 1, gen)
    assert mgr.votes[-1] is False and ft.state == S.MANUAL_INTERVENTION
    ft.close(report=False)


# -- 6. TorchFT raises: recorded, then halt (or exit, when enabled) ---------------------------

def test_a_vote_timeout_is_recorded_and_halts(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g0")
    gen = torch.Generator().manual_seed(12)
    _train(ft, model, 10, gen)

    def boom(timeout=None):
        raise TimeoutError("should_commit timed out")
    mgr.should_commit = boom
    with pytest.raises(TorchFTHalt, match="should_commit"):
        _train(ft, model, 1, gen)
    (err,) = _events(tmp_path / "g0.jsonl", "torchft_error")
    assert "TimeoutError" in err["data"]["error"]
    assert _kinds(tmp_path / "g0.jsonl", "rank_report")
    ft.close(report=False)


# -- 7. a restarted group waits for a heal and resolves the restart incident with it ----------

def test_a_restarted_group_waits_for_a_heal_and_the_heal_resolves_its_restart(tmp_path):
    log = tmp_path / "g1.jsonl"
    ft, model, opt, mgr = _group(tmp_path, "g1", seed=12)
    gen = torch.Generator().manual_seed(13)
    _train(ft, model, 60, gen)
    _durable_checkpoint(ft, tmp_path, "ck60")
    ft.zero_grad()
    loss = (model(torch.randn(32, 8, generator=gen)) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        next(iter(model.parameters())).view(-1)[0] += 0.5
    ft.step()
    with pytest.raises(TorchFTHalt):
        ft.after_step(loss)
    ft.guard.close(report=False)                   # the process ends (an operator restarts the group)
    # a new process of the same group, on the same audit log
    src, smodel, smgr = _source(tmp_path)
    ft2, model2, opt2, mgr2 = _group(tmp_path, "g1", seed=99)
    assert ft2.state == S.RECOVERY_REQUESTED
    (committed, _), = _train(ft2, model2, 1, gen)
    assert not committed                           # never on its own (fresh) state
    payload = src.heal.state()
    mgr2.pending = (payload["manifest"]["torchft_step"], {"runguard_state": payload})
    _train(ft2, model2, 1, gen)
    (heal,) = _kinds(log, "heal")
    assert heal["data"]["verified"] and heal["data"]["resolves"]   # the logged restart incident
    mgr2.pending = (payload["manifest"]["torchft_step"], {"runguard_state": payload})
    (committed, _), = _train(ft2, model2, 1, gen)
    assert committed and ft2.state == S.RESUMED
    ft2.close(report=False)
    src.close(report=False)
    assert verify(log).ok and replay(read(log)).ok


# -- 8. durable checkpoints carry TorchFT's state ----------------------------------------------

def test_durable_checkpoints_only_after_a_commit_and_carry_torchft_state(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g0")
    gen = torch.Generator().manual_seed(14)
    _train(ft, model, 10, gen)
    _durable_checkpoint(ft, tmp_path, "ck10")
    payload = ft.guard.load_checkpoint(ft.guard.monitor.checkpoints[-1])   # hash-checked, weights_only
    assert payload["extra"]["torchft"]["manager"]["step"] == 10
    mgr._step = 3
    ft.restore_manager(payload)
    assert mgr.current_step() == 10
    mgr.peer_flags = [[[1.0, 0.0]]]
    _train(ft, model, 1, gen)                      # vetoed by a peer: not committed
    with pytest.raises(TorchFTIntegrationError, match="committed"):
        ft.capture(tmp_path / "nope.pt")
    ft.close(report=False)


def test_importing_the_integration_does_not_import_torchft():
    code = "import sys, runguard, runguard.integrations.torchft; assert 'torchft' not in sys.modules"
    src = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c", code], check=True, stdin=subprocess.DEVNULL,
                   env={**__import__("os").environ, "PYTHONPATH": src})


# -- 9. quorum safety, trajectory disclosure, the report's TorchFT section ---------------------

def _bare(tmp_path, name="g0", mgr=None, **ftkw):
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.AdamW(model.parameters())
    g = RunGuard(model, opt, Config.small_run(), audit_path=tmp_path / f"{name}.jsonl", replica_check=False,
                 skipped_step_is_overflow=False)
    return g, TorchFTGuard(g, mgr or FakeManager(), opt, TorchFTConfig(group_id=name, **ftkw), model=model)


def test_the_quorum_check_flags_a_minority_quorum(tmp_path):
    mgr = FakeManager()
    mgr._min_replica_size = 1
    with pytest.warns(UserWarning, match="minority"):
        g, ft = _bare(tmp_path, mgr=mgr, replica_groups=4, lighthouse_min_replicas=2)
    q = _kinds(tmp_path / "g0.jsonl", "torchft_header")[0]["data"]["quorum_check"]
    assert q["ok"] is False and any("min_replica_size=1" in p for p in q["problems"])
    g.close(report=False)
    with pytest.raises(TorchFTIntegrationError, match="minority"):
        _bare(tmp_path, "g1", mgr=mgr, replica_groups=4, lighthouse_min_replicas=2, require_safe_quorum=True)
    with pytest.raises(TorchFTIntegrationError, match="not checked"):
        _bare(tmp_path, "g2", require_safe_quorum=True)
    mgr3 = FakeManager()
    mgr3._min_replica_size = 1
    g, ft = _bare(tmp_path, "g3", mgr=mgr3, replica_groups=4, lighthouse_min_replicas=3, require_safe_quorum=True)
    assert ft.quorum["ok"] is True
    g.close(report=False)


def test_a_heal_states_what_it_did_not_restore_and_the_report_shows_it(tmp_path):
    from runguard.report import build_report
    src, smodel, smgr = _source(tmp_path)
    payload = src.heal.state()
    ft, model, opt, mgr = _group(tmp_path, "g1", seed=12)
    gen = torch.Generator().manual_seed(15)
    _train(ft, model, 5, gen)
    mgr.pending = (payload["manifest"]["torchft_step"], {"runguard_state": payload})
    _train(ft, model, 2, gen)
    (heal,) = _kinds(tmp_path / "g1.jsonl", "heal")
    assert any("RNG state is per replica" in t for t in heal["data"]["trajectory"])
    assert any("data-loader position" in t for t in heal["data"]["trajectory"])
    ft.close(report=False)
    src.close(report=False)
    text = build_report(tmp_path / "g1.jsonl")
    assert "## TorchFT" in text and "Quorum: not checked" in text and "RNG state is per replica" in text
    assert "| 6 | src (25) | yes |" in text
    assert replay(read(tmp_path / "g1.jsonl")).ok


def test_a_group_waiting_for_a_heal_in_a_minority_quorum_records_the_split(tmp_path):
    ft, model, opt, mgr = _group(tmp_path, "g1", seed=12, replica_groups=2, lighthouse_min_replicas=1,
                                 heal_wait_steps=5)
    ft.coord.state = S.RECOVERY_REQUESTED          # as in a process restarted to be healed
    mgr.num_participants = lambda: 1               # alone in its quorum: no peer can heal it
    gen = torch.Generator().manual_seed(16)
    out = _train(ft, model, 5, gen)
    assert not any(c for c, _ in out)              # never commits on its own state
    (ev,) = _events(tmp_path / "g1.jsonl", "minority_quorum")
    assert ev["attempt"] == 3 and ev["data"]["participants"] == 1
    with pytest.raises(TorchFTHalt, match="minority quorum"):
        _train(ft, model, 1, gen)
    ft.close(report=False)
