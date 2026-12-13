import math

import numpy as np

from runguard.config import Config
from runguard.policy import Monitor, StepInput


def cfg():
    return Config.small_run(burn_in=300, mode="enforce")


def losses(n, seed=0, level=2.0, noise=0.005):
    rng = np.random.default_rng(seed)
    return level * np.exp(noise * rng.standard_normal(n))


def run(mon, loss, start=0, per_step=None):
    """Feed losses; per_step: step -> dict of StepInput overrides."""
    out = []
    for i, x in enumerate(loss):
        s = start + i
        kw = (per_step or {}).get(s, {})
        out.append(mon.update(StepInput(s, float(x), **kw)))
    return out


def with_ckpts(mon, steps):
    for s in steps:
        mon.checkpoint({"step": s, "path": f"ckpt/{s}", "sha256": "x", "verified": True, "complete": True, "file": {"exists": True}})


def test_stationary_run_has_no_incidents():
    mon = Monitor(cfg())
    ds = run(mon, losses(3000))
    assert {d.action for d in ds} == {"continue"} and mon.incidents == []


def test_recoverable_spike_is_watched_then_continued():
    mon = Monitor(cfg())
    x = losses(1500)
    x[1000:1040] *= np.linspace(1.4, 1.0, 40)  # +40%, decays back within 40 steps
    ds = run(mon, x)
    (inc,) = mon.incidents
    assert inc.classification == "recoverable_spike" and inc.status == "closed"
    assert inc.opened_step == 1000 and 0.35 < inc.severity < 0.45
    assert {d.action for d in ds[1000: inc.closed_step]} == {"watch"}
    assert ds[inc.closed_step].action == "continue" and "recoverable_spike" in ds[inc.closed_step].reason
    assert not any(d.halt for d in ds)


def test_divergence_without_recovery_rolls_back_to_checkpoint_before_onset():
    c = cfg()
    mon = Monitor(c)
    with_ckpts(mon, [500, 900, 990])
    x = losses(1600)
    x[1000:] *= 1.25  # never comes back
    ds = run(mon, x)
    (inc,) = mon.incidents
    p = c.policy.patience
    assert ds[1000 + p - 1].action == "watch" and ds[1000 + p].action == "rollback"
    assert inc.classification == "divergence" and inc.status == "action_required"
    # 990 is within rollback_margin (50) of the onset: the target is 900
    assert ds[1000 + p].rollback_to["step"] == 900
    assert all(d.action == "rollback" for d in ds[1000 + p:])  # sticky until resume
    mon.resume(900, mon.checkpoints[1])
    assert inc.status == "resolved" and mon.open is None
    ds2 = run(mon, losses(300, seed=1), start=900)
    assert {d.action for d in ds2} == {"continue"}


def test_severe_sustained_excursion_is_divergence_without_waiting():
    mon = Monitor(cfg())
    x = losses(1200)
    x[1000:] *= 5.0
    ds = run(mon, x)
    # confirmed over confirm_steps (5) losses, so a single outlier batch is not divergence
    # no checkpoint at all: enforce mode does not recover without a complete, hashed one, so "stop"
    assert [d.action for d in ds[1000:1005]] == ["watch"] * 4 + ["stop"]
    assert ds[1004].classification == "divergence"
    assert ds[1004].rollback_to is None and "complete training state" in ds[1004].reason
    assert "operator decides" in ds[1004].reason


def test_isolated_nonfinite_loss_is_transient():
    mon = Monitor(cfg())
    x = losses(1200)
    x[800] = math.nan
    ds = run(mon, x)
    (inc,) = mon.incidents
    assert inc.classification == "transient_nonfinite" and ds[800].action == "watch"
    assert not any(d.halt for d in ds)


def test_persistent_nonfinite_is_divergence():
    mon = Monitor(cfg())
    x = losses(1200)
    x[800:803] = math.inf
    ds = run(mon, x)
    assert [d.action for d in ds[800:803]] == ["watch", "watch", "stop"]   # no checkpoint: stop
    assert ds[802].classification == "divergence"


def test_nonfinite_state_is_divergence():
    mon = Monitor(cfg())
    ds = run(mon, losses(900), per_step={850: {"state_finite": False}})
    assert ds[850].action == "stop" and "non-finite" in ds[850].reason    # no checkpoint: stop
    assert ds[850].classification == "divergence"


def test_integrity_violation_means_restart_on_a_verified_checkpoint():
    mon = Monitor(cfg())
    mon.checkpoint({"step": 400, "path": "a", "sha256": "x", "verified": True, "complete": True, "file": {"exists": True}})
    mon.checkpoint({"step": 600, "path": "b", "sha256": "y", "verified": False, "complete": True, "file": {"exists": True}})
    v = {"step": 700, "check": "in_step_exp_avg", "param": "h.0.w", "expected": 1.0, "observed": 3.0,
         "tolerance": 1e-5, "rank": 3, "error_over_tolerance": 2e5}
    ds = run(mon, losses(800), per_step={700: {"violations": [v], "integrity_checked": True}})
    d = ds[700]
    assert d.action == "restart" and d.classification == "optimizer_state_corruption"
    assert d.suspect_ranks == [3] and d.rollback_to["step"] == 400  # the unverified one is skipped
    assert "rank(s) [3]" in d.reason


def test_replica_mismatch_means_restart():
    mon = Monitor(cfg())
    with_ckpts(mon, [300, 500])
    ds = run(mon, losses(700), per_step={400: {"replica_checked": True}, 600: {"replica_checked": True,
                                                                         "replica_mismatch": [1]}})
    d = ds[600]
    assert d.action == "restart" and d.suspect_ranks == [1] and d.rollback_to["step"] == 300


def test_gradient_alarm_without_loss_excursion_is_benign():
    c = cfg()
    mon = Monitor(c)
    rng = np.random.default_rng(2)
    x = losses(2000)
    stats = {k: np.exp(0.1 * rng.standard_normal(2000)) for k in ("gnorm", "gmax", "stale")}
    for v in stats.values():
        v[1500:1510] *= 30  # a gradient burst moves several statistics; the loss is unaffected
    ds = [mon.update(StepInput(s, float(x[s]), {k: float(v[s]) for k, v in stats.items()})) for s in range(2000)]
    assert mon.n_alarms >= 1
    (inc,) = mon.incidents
    assert inc.trigger == "alarm" and 1500 <= inc.opened_step < 1510
    assert inc.classification == "benign_fluctuation"
    assert not any(d.halt for d in ds)
