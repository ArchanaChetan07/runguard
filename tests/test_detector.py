import math
import sys
from pathlib import Path

import numpy as np
import pytest

from runguard.detector import Calibrator, ConformalP, EDetector, RobustResidual, SignalSpec

SPIKEWATCH = Path(__file__).resolve().parents[2] / "spikewatch" / "src"


def telemetry(n=6000, seed=0, spike_at=None):
    """Loss every step, optimizer stats every 10 steps (NaN otherwise), heavy-ish tails."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    loss = 3.0 * (1 + t / 2000) ** -0.3 * np.exp(0.01 * rng.standard_t(5, n))
    gnorm = np.exp(0.15 * rng.standard_t(4, n)) * 0.4
    gmax = 1.2 * np.exp(0.1 * rng.standard_normal(n))
    if spike_at is not None:
        loss[spike_at: spike_at + 40] *= np.linspace(1.6, 1.0, 40)
        gnorm[spike_at - 20: spike_at + 10] *= 8
    for x in (gnorm, gmax):
        x[t % 10 != 0] = np.nan
    return {"step": t, "loss": loss, "gnorm": gnorm, "gmax": gmax}


SPECS = [SignalSpec("loss", True, 200, 1000), SignalSpec("gnorm", True, 50, 200), SignalSpec("gmax", True, 50, 200)]


def run_stream(d, cals, threshold, burn_in, seed=0):
    det = EDetector(SPECS, cals, threshold, burn_in, seed=seed)
    out = [det.update(int(s), {k: d[k][i] for k in ("loss", "gnorm", "gmax")}) for i, s in enumerate(d["step"])]
    return np.array([o.log_stat for o in out]), np.flatnonzero([o.alarm for o in out])


def test_residual_and_pvalue_match_batch_formulas():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    rr = RobustResidual(40)
    r = np.array([rr.update(v) for v in x])
    # reference: pandas rolling, as in spikewatch.evalues.robust_residual
    import pandas as pd
    s = pd.Series(x); past = s.shift(1); mp = max(10, 40 // 4)
    med = past.rolling(40, min_periods=mp).median()
    mad = (past - med).abs().rolling(40, min_periods=mp).median()
    ref = (s - med) / (1.4826 * np.maximum(mad, 1e-3 * med.abs() + 1e-12))
    np.testing.assert_allclose(r, ref.to_numpy(), equal_nan=True, rtol=1e-12)
    cp = ConformalP(100, np.random.default_rng(0))
    p = np.array([cp.update(v) for v in r])
    k = np.flatnonzero(np.isfinite(r))  # p needs 100 earlier residuals
    assert np.isnan(p[: k[100]]).all() and np.isfinite(p[k[100]:]).all()
    assert 0 < np.nanmin(p) and np.nanmax(p) < 1


REFERENCE = Path(__file__).resolve().parent / "data" / "spikewatch_batch_reference.npz"


def _equivalence_case():
    d = telemetry(spike_at=4500)
    cal = {"loss": Calibrator((0.01, 0.003, 0.001), (1.0, 1.0, 1.07), (1.45, 1.6, 2.4)),
           "gnorm": Calibrator((0.01, 0.003, 0.001), (1.0, 1.0, 1.0), (2.6, 4.7, 7.6)),
           "gmax": Calibrator()}
    return d, cal


def test_streaming_equals_stored_batch_detector_output():
    """The published batch detector's output on this input, stored in tests/data
    (spikewatch commit d6283b3, src/spikewatch/{evalues,pipeline}.py), so the
    equivalence is checked from a clean checkout without spikewatch."""
    ref = np.load(REFERENCE)
    d, cal = _equivalence_case()
    logR_s, alarms_s = run_stream(d, cal, 500.0, 1500)
    np.testing.assert_allclose(logR_s, ref["logR"], rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(alarms_s, ref["alarms"])
    assert len(alarms_s) and abs(alarms_s - 4480).min() < 60  # the injected event is caught


@pytest.mark.skipif(not SPIKEWATCH.exists(), reason="spikewatch checkout not found")
def test_streaming_equals_published_batch_detector():
    sys.path.insert(0, str(SPIKEWATCH))
    pd = pytest.importorskip("pandas")
    from spikewatch.evalues import SignalSpec as BSpec
    from spikewatch.evalues import StatefulCalibrator
    from spikewatch.pipeline import detect, recalibrate, score
    from spikewatch.evalues import TailCalibrator

    d = telemetry(spike_at=4500)
    cal = {"loss": Calibrator((0.01, 0.003, 0.001), (1.0, 1.0, 1.07), (1.45, 1.6, 2.4)),
           "gnorm": Calibrator((0.01, 0.003, 0.001), (1.0, 1.0, 1.0), (2.6, 4.7, 7.6)),
           "gmax": Calibrator()}
    bcal = {k: StatefulCalibrator(c.betas, c.rho0, c.rho1, c.K) for k, c in cal.items()}
    df = pd.DataFrame(d)
    specs = {s.name: BSpec(s.name, s.log, s.resid_window, s.conf_window) for s in SPECS}
    sc = score(df, [s.name for s in SPECS], TailCalibrator(), burn_in=1500, specs=specs, seed=0)
    sc = recalibrate(sc, bcal)
    logR_b, alarms_b, _ = detect(sc, 500.0)
    logR_s, alarms_s = run_stream(d, cal, 500.0, 1500)
    np.testing.assert_allclose(logR_s, logR_b, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(alarms_s, alarms_b)
    assert len(alarms_s) and abs(alarms_s - 4480).min() < 60  # the injected event is caught
    ref = np.load(REFERENCE)                                   # and the stored reference is still current
    np.testing.assert_allclose(logR_b, ref["logR"], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(alarms_b, ref["alarms"])


def test_false_alarm_rate_is_controlled():
    # stationary telemetry: expected false alarms <= T / c
    d = telemetry(n=20000, seed=3)
    d["loss"] = 2.0 * np.exp(0.01 * np.random.default_rng(4).standard_normal(20000))
    _, alarms = run_stream(d, None, 2000.0, 1500)
    assert len(alarms) <= 2 * 18500 / 2000  # E[false alarms] <= 18500 / 2000 = 9.25


def test_detects_level_shift_quickly():
    d = telemetry(n=5000, seed=5)
    d["loss"][3500:] *= 1.3
    _, alarms = run_stream(d, None, 2000.0, 1500)
    assert any(3500 <= a < 3520 for a in alarms)


def test_missing_and_nonfinite_values_are_neutral():
    det = EDetector(SPECS, None, 100.0, 0)
    for s in range(300):
        o = det.update(s, {"loss": math.inf if s == 250 else 2.0 + 0.01 * math.sin(s), "gnorm": None})
        assert math.isfinite(o.log_stat)
    assert det.streams["gnorm"].n_obs == 0 and det.streams["loss"].n_obs == 299


# -- residual rules (FastRules) ---------------------------------------------------------
def _stream(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return np.exp(0.02 * rng.standard_normal(n)) * 2.0


def _alarms(xs, rules):
    from runguard.detector import FastRules  # noqa: F401
    det = EDetector([SignalSpec("loss", True, 100, 500)], None, 1e12, 1000, seed=0, rules=rules)
    return [(t, o.rule) for t, x in enumerate(xs) for o in [det.update(t, {"loss": float(x)})] if o.alarm]


def test_fast_rule_catches_one_extreme_step_the_e_detector_cannot():
    from runguard.detector import FastRules
    xs = _stream()
    xs[2000] *= 3.0                                     # one step, ~55 sigma
    assert _alarms(xs, None) == []                       # one e-value never reaches the threshold
    assert _alarms(xs, FastRules(fast_sigma=20.0)) == [(2000, "fast")]


def test_cusum_rule_catches_a_mild_sustained_shift_and_restarts():
    from runguard.detector import FastRules
    xs = _stream()
    xs[2000:] *= np.exp(0.03)                            # +1.5 sigma, sustained
    al = _alarms(xs, FastRules(cusum_h=10.0))
    assert al and al[0][1] == "cusum" and 2000 <= al[0][0] < 2030
    assert _alarms(_stream(), FastRules(fast_sigma=20.0, cusum_h=40.0)) == []


def test_rules_are_off_by_default_and_for_configs_from_old_logs():
    from runguard.config import Config
    from runguard.policy import Monitor
    old = Config.small_run().to_dict()
    for k in ("fast_sigma", "cusum_h", "cusum_k", "lr_hold", "lr_jump"):
        old.pop(k)                                       # a config written before the rules existed
    assert Monitor(Config.from_dict(old)).detector.rules is None
    rules = Monitor(Config.small_run()).detector.rules
    assert rules is not None and rules.fast_sigma == 14.40 and rules.cusum_h == 28.29


# -- LR-change hold ----------------------------------------------------------------------
def _run_lr(xs, lrs, rules):
    det = EDetector([SignalSpec("loss", True, 100, 500)], None, 1e12, 1000, seed=0, rules=rules)
    return [t for t, (x, lr) in enumerate(zip(xs, lrs)) if det.update(t, {"loss": float(x)}, float(lr)).alarm], det


def test_lr_hold_holds_a_scheduled_restart_but_not_a_new_peak():
    from runguard.detector import FastRules
    xs = _stream()
    xs[2000:2300] *= np.exp(0.05)                         # the loss rises after the LR change
    restart = np.where(np.arange(len(xs)) < 2000, 0.5, 1.0)   # back up to the peak of step 0..: below max
    restart[:10] = 1.0                                     # the run's peak LR came earlier
    rules = FastRules(cusum_h=10.0)
    assert _run_lr(xs, restart, rules)[0]                  # without a hold: alarms
    held, det = _run_lr(xs, restart, FastRules(cusum_h=10.0, lr_hold=400))
    assert held == [] and det.holds == [10, 2000]      # the early drop to 0.5 is scheduled-looking too
    bad = np.where(np.arange(len(xs)) < 2000, 1.0, 10.0)   # x10: above every earlier value
    alarms, det = _run_lr(xs, bad, FastRules(cusum_h=10.0, lr_hold=400))
    assert alarms and det.holds == []


def test_lr_hold_is_off_by_default_and_for_old_configs():
    from runguard.config import Config
    from runguard.policy import Monitor, StepInput
    old = Config.small_run().to_dict()
    for k in ("fast_sigma", "cusum_h", "cusum_k", "lr_hold", "lr_jump"):
        old.pop(k)
    assert Monitor(Config.from_dict(old)).detector.rules is None
    assert Config.small_run().lr_hold == 200
    d = Config.default()                                   # off: they did not transfer to held-out OLMo
    assert (d.fast_sigma, d.cusum_h, d.lr_hold) == (None, None, None)
    assert Monitor(d).detector.rules is None
    row = StepInput(5, 1.0).to_dict()
    row.pop("lr")                                          # a telemetry row written before StepInput.lr
    assert StepInput(**row).lr is None
