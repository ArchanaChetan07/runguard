import copy
import json

import torch

from runguard import Config, RunGuard, cli
from runguard.audit import read, replay, verify


def inmem(c):
    """Checkpoints kept in memory, registered with on_checkpoint(): no complete state, no file
    hash. Enforce mode recovers only to complete, hashed checkpoints (require_complete_target),
    so these tests, about other things, opt out."""
    c.policy.require_complete_target = False
    return c


def setup(seed=0):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    w = torch.randn(16, 1)
    return model, opt, w


def batch(w, gen):
    x = torch.randn(32, 16, generator=gen)
    return x, x @ w + 0.3 * torch.randn(32, 1, generator=gen)


def cfg(**kw):
    return inmem(Config.small_run(burn_in=300, stats_every=5, **{"mode": "enforce", **kw}))


def train(guard, model, opt, w, steps, start=0, gen=None, before_step=None, ckpt_every=200, store=None):
    gen = gen or torch.Generator().manual_seed(start + 1)
    out = []
    for step in range(start, start + steps):
        x, y = batch(w, gen)
        loss = torch.nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        guard.after_backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        if before_step:
            before_step(step, opt)
        opt.step()
        d = guard.step(loss, step, grad_norm=gn)
        out.append(d)
        if d.halt:
            break
        if store is not None and step % ckpt_every == 0 and step > 0:
            path = f"ckpt/{step}"
            rg = guard.on_checkpoint(step, path)
            store[path] = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), rg)
    return out


def test_clean_run_is_quiet_and_auditable(tmp_path):
    model, opt, w = setup()
    g = RunGuard(model, opt, cfg(), audit_path=tmp_path / "a.jsonl", run_name="clean")
    ds = train(g, model, opt, w, 1500, store={})
    rep = g.close()
    assert not any(d.halt for d in ds)
    # small-batch MSE has heavy-tailed per-step loss: isolated outlier batches are recoverable spikes
    assert {i.classification for i in g.incidents} <= {"benign_fluctuation", "recoverable_spike"}
    assert verify(tmp_path / "a.jsonl").ok
    r = replay(read(tmp_path / "a.jsonl"))
    assert r.ok and r.steps == 1500
    text = rep.read_text()
    assert "hash chain **intact**" in text and "reproduces all" in text
    assert g.integrity.checked_steps == 1500 and not g.integrity.violations


def test_lr_blowup_rolls_back_then_resume_resolves(tmp_path, capsys):
    model, opt, w = setup()
    store = {}
    g = RunGuard(model, opt, cfg(), audit_path=tmp_path / "a.jsonl")

    def blow(step, o):
        if step == 900:
            for grp in o.param_groups:
                grp["lr"] = 0.5

    ds = train(g, model, opt, w, 1500, before_step=blow, store=store)
    d = ds[-1]
    assert d.action == "rollback" and d.classification == "divergence" and d.step >= 900
    assert d.rollback_to["verified"] and d.rollback_to["step"] <= 900 - 50
    log = str(tmp_path / "a.jsonl")
    capsys.readouterr()
    assert cli.main(["status", log]) == 2  # an operator / scheduler sees the pending action
    assert "ACTION REQUIRED" in capsys.readouterr().out
    # act on it: load the checkpoint, undo the cause, resume
    m_sd, o_sd, rg = store[d.rollback_to["path"]]
    model.load_state_dict(m_sd)
    opt.load_state_dict(o_sd)
    for grp in opt.param_groups:
        grp["lr"] = 3e-3
    res = g.on_resume(d.rollback_to["step"], d.rollback_to["path"])
    assert res["verified"] and res["resolves"] == [d.incident]
    ds2 = train(g, model, opt, w, 400, start=d.rollback_to["step"] + 1)
    assert not any(x.halt for x in ds2)
    rep = g.close()
    r = replay(read(tmp_path / "a.jsonl"))
    assert r.ok, (r.first_mismatch, r.logged[:5], r.replayed[:5])
    text = rep.read_text()
    assert "divergence" in text and "resolved" in text
    # status and report give the restored run's current position, not the step of the last decision
    last = d.rollback_to["step"] + 400
    assert cli.main(["status", log]) == 0
    assert capsys.readouterr().out.startswith(f"step {last}: ")  # continue or watch: nothing pending
    assert f"as of step {last}." in text


def test_momentum_corruption_means_restart(tmp_path):
    model, opt, w = setup()
    g = RunGuard(model, opt, cfg(), audit_path=tmp_path / "a.jsonl")
    params = list(model.parameters())

    def corrupt(step, o):
        if step == 700:
            o.state[params[2]]["exp_avg"].mul_(50.0)  # between steps 699 and 700

    ds = train(g, model, opt, w, 1000, before_step=corrupt, store={})
    d = ds[-1]
    assert d.action == "restart" and d.classification == "optimizer_state_corruption" and d.step == 700
    assert d.rollback_to["step"] == 600 and d.rollback_to["verified"]
    assert "2.weight" in d.reason
    g.close()
    assert replay(read(tmp_path / "a.jsonl")).ok


def test_tampering_is_detected(tmp_path):
    model, opt, w = setup()
    g = RunGuard(model, opt, cfg(), audit_path=tmp_path / "a.jsonl")
    train(g, model, opt, w, 400, store={})
    g.close(report=False)
    lines = (tmp_path / "a.jsonl").read_text().splitlines()
    k = next(i for i, l in enumerate(lines) if json.loads(l)["kind"] == "telemetry" and i > 2)
    rec = json.loads(lines[k])
    rec["data"]["steps"][0]["loss"] = 0.0
    lines[k] = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    (tmp_path / "b.jsonl").write_text("\n".join(lines) + "\n")
    v = verify(tmp_path / "b.jsonl")
    assert not v.ok and v.line == k + 1 and "edited" in v.error
    (tmp_path / "c.jsonl").write_text("\n".join(lines[:k] + lines[k + 1:]) + "\n")
    assert not verify(tmp_path / "c.jsonl").ok


def test_restore_in_a_new_process_continues_the_log(tmp_path):
    model, opt, w = setup()
    store = {}
    g = RunGuard(model, opt, cfg(), audit_path=tmp_path / "a.jsonl")

    def blow(step, o):
        if step == 900:
            for grp in o.param_groups:
                grp["lr"] = 0.5

    ds = train(g, model, opt, w, 1500, before_step=blow, store=store)
    d = ds[-1]
    assert d.action == "rollback"
    g.close(report=False)  # the job is killed here

    # new process: fresh model / optimizer / guard on the same log
    model2, opt2, _ = setup(seed=1)
    m_sd, o_sd, rg = store[d.rollback_to["path"]]
    model2.load_state_dict(m_sd)
    opt2.load_state_dict(o_sd)
    g2 = RunGuard(model2, opt2, cfg(), audit_path=tmp_path / "a.jsonl")
    g2.load_state_dict(rg)
    res = g2.on_resume(d.rollback_to["step"], d.rollback_to["path"])
    assert res["verified"] and d.incident in res["resolves"]
    ds2 = train(g2, model2, opt2, w, 300, start=d.rollback_to["step"] + 1)
    assert not any(x.halt for x in ds2)
    assert all(i.id > d.incident for i in g2.incidents[len(g2.incidents) - len(
        [i for i in g2.incidents if i.opened_step > d.rollback_to["step"]]):])
    rep = g2.close()
    assert verify(tmp_path / "a.jsonl").ok
    r = replay(read(tmp_path / "a.jsonl"))
    assert r.ok, (r.first_mismatch, r.error)
    assert "resolved" in rep.read_text()


def test_nonfinite_gradient_poisoning_the_state_is_divergence(tmp_path):
    model, opt, w = setup()
    g = RunGuard(model, opt, cfg(), audit_path=tmp_path / "a.jsonl")
    gen = torch.Generator().manual_seed(1)
    out = []
    for step in range(700):
        x, y = batch(w, gen)
        loss = torch.nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        if step == 500:
            list(model.parameters())[0].grad.view(-1)[0] = float("nan")
        opt.step()
        d = g.step(loss, step)  # no grad_norm: RunGuard checks the gradients itself
        out.append(d)
        if d.halt:
            break
    d = out[-1]
    assert d.step == 500 and d.action == "rollback" and d.classification == "divergence"
    assert "non-finite" in d.reason
    assert not g.integrity.violations or all(v.check == "nonfinite_state" for v in g.integrity.violations)
    g.close(report=False)
    assert replay(read(tmp_path / "a.jsonl")).ok
