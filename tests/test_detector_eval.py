"""The detector evaluation's helpers (examples/detector_eval.py): event counting, the baselines,
the RunGuard replay and threshold tuning, on synthetic series."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
de = pytest.importorskip("detector_eval")


def series(n=3000, shift_at=None, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    loss = np.exp(0.02 * rng.standard_normal(n)) * 2.0
    gnorm = np.exp(0.05 * rng.standard_normal(n)) * 0.5
    if shift_at is not None:
        loss[shift_at:] *= math.exp(shift)
    return loss, gnorm


def test_events_merge_alarms_closer_than_merge():
    assert de.events([1000, 1050, 1200, 1250, 1400]) == 3
    assert de.events([10, 500, 999]) == 0              # before burn-in
    assert de.events([1000, 1099, 1198]) == 2          # measured from the event's first alarm
    assert de.events(list(range(1000, 2000))) == 10     # continuous alarms: one event per MERGE steps


@pytest.mark.parametrize("kind", de.BASELINES)
def test_baselines_catch_a_level_shift_and_stay_quiet_before(kind):
    loss, gnorm = series(shift_at=2000, shift=0.5)     # +25 sigma of the loss noise
    zl, zg, nf, _ = de.zscores(loss, gnorm)
    h = {"mad": 6.0, "ewma": 6.0, "cusum": 20.0, "page_hinkley": 20.0}[kind]
    al = de.baseline_alarms(kind, zl, zg, nf, h)
    assert not [t for t in al if t < 2000]
    assert al and 2000 <= al[0] < 2010


@pytest.mark.parametrize("kind", de.BASELINES)
def test_nonfinite_is_an_alarm_for_every_baseline(kind):
    loss, gnorm = series()
    loss[1500] = float("nan")
    zl, zg, nf, _ = de.zscores(loss, gnorm)
    assert 1500 in de.baseline_alarms(kind, zl, zg, nf, 1e9)


def test_replay_runguard_detects_the_shift_and_a_nonfinite_loss():
    loss, gnorm = series(shift_at=2000, shift=0.5)
    loss[2500] = float("inf")
    ev, mon = de.replay(loss, gnorm)
    assert not [t for t in ev["trigger"] if 1000 <= t < 2000]
    assert ev["trigger"][0] == 2000                       # the loss excursion rule fires at once
    assert 2500 in ev["alarm"]
    assert mon.incidents and mon.incidents[0].opened_step == 2000


def test_zscores_continue_from_a_fork_like_one_pass():
    loss, gnorm = series()
    full = de.zscores(loss, gnorm)
    a = de.zscores(loss[:1700], gnorm[:1700])
    b = de.zscores(loss[1700:], gnorm[1700:], a[3])
    assert np.allclose(np.concatenate([a[0], b[0]]), full[0], equal_nan=True)


def test_tune_returns_the_smallest_threshold_meeting_the_target():
    sc = de.Scorer([de.Series(f"s{i}", *series(seed=i), {}) for i in range(3)])
    for target in (0, 3):
        h = de.tune(sc, "cusum", target)
        assert sc.count("cusum", h) <= target
        assert sc.count("cusum", h * 0.99) > target
