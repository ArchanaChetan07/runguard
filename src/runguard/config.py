"""RunGuard configuration.

Two presets:

  Config.default()     large pretraining runs; detector calibrated on OLMo-1B
                       telemetry, optimizer statistics every 10 steps
  Config.small_run()   small / short runs; calibrated on small GPT runs,
                       statistics every step, shorter windows

Every number here is either a detector calibration fitted on stable telemetry
(calibrations/*.json, with provenance), an error budget you choose
(alarm_window / alarm_alpha), or a policy rule stated in the recovery report.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from importlib import resources

from .detector import Calibrator, SignalSpec

SIGNALS = ("loss", "gnorm", "gmax", "uratio", "stale", "curv")
SIGNAL_DOC = {
    "loss": "training loss, every step",
    "gnorm": "total gradient norm (pre-clipping when available)",
    "gmax": "max over weight matrices of ||g_i|| / median of its own previous 50 logs",
    "uratio": "Adam update-to-weight ratio, lr sqrt(sum ||m_i||^2 / mean v_i) / ||theta||",
    "stale": "Adam second-moment staleness, sum ||g||^2 / sum v (>>1: gradient outruns v)",
    "curv": "d log gnorm per unit relative displacement between consecutive logs",
}


def load_calibration(name: str) -> tuple[dict[str, Calibrator], str]:
    d = json.loads(resources.files("runguard.calibrations").joinpath(f"{name}.json").read_text())
    return {k: Calibrator.from_dict(v) for k, v in d["calibrators"].items()}, d["fitted_on"]


@dataclass
class PolicyConfig:
    """Incident rules (see policy.py). Loss excursions are measured against a
    causal baseline: median / MAD of the previous `baseline_window` losses,
    frozen when an incident opens."""
    baseline_window: int = 200
    min_baseline: int = 100        # losses needed before excursions are measured
    spike_sigma: float = 8.0       # a spike: loss > baseline + max(spike_sigma * sigma, spike_rel * baseline)
    spike_rel: float = 0.05
    band_sigma: float = 3.0        # recovered: `recover_steps` consecutive losses <= baseline + max(band_sigma
    band_rel: float = 0.01         #   * sigma, band_rel * baseline)
    recover_steps: int = 20
    patience: int = 500            # not recovered this many steps after onset -> divergence
    diverge_severity: float = 3.0  # median of the last `confirm_steps` losses this far above baseline
    confirm_steps: int = 5         #   ((loss - baseline) / baseline) -> divergence without waiting
    watch_steps: int = 200         # an alarm with no loss excursion closes as benign after this
    nonfinite_patience: int = 3    # consecutive non-finite losses / gradients before rolling back
    rollback_margin: int = 50      # a rollback checkpoint must precede the incident onset by this
    max_recoveries: int = 2        # automatic recoveries allowed within recovery_window steps; the next
    recovery_window: int = 2000    #   hard decision becomes "stop" (an operator decides)
    repro_steps: int = 20          # rollback check: losses compared after a restore
    repro_extend: int = 200        #   and, if those are bit-exact, up to this many more
    repro_rtol: float = 1e-3       #   relative difference tolerated (non-deterministic kernels)
    require_complete_target: bool = True  # enforce mode: recover only to a checkpoint whose training state is
                                   # complete (capture()) and whose files were hashed (checkpoint_saved());
                                   # without one the decision is "stop" (an operator decides)

    # Defaults: on OLMo-1B's tuning split every major spike (8) recovered, the
    # longest in 191 steps, peak within 14 steps of onset, worst severity 1.01
    # (loss doubled, then recovered). patience 500 and diverge_severity 3.0
    # leave room above those; they are policy, not fitted values.


@dataclass
class Config:
    signals: list[SignalSpec] = field(default_factory=list)
    calibrators: dict[str, Calibrator] = field(default_factory=dict)
    calibration_source: str = ""
    mode: str = "shadow"           # "shadow": recommend and log only (Decision.halt never True);
                                   # "enforce": halt on rollback / restart / stop. Start in shadow mode.
    alarm_window: int = 1000       # error budget: at most alarm_alpha false alarms expected
    alarm_alpha: float = 0.05      #   per alarm_window steps (a design target; see README for measurements)
    burn_in: int = 2000            # steps before the detector may alarm (warmup is not "normal")
    fast_sigma: float | None = None  # one-step rule on the loss / gnorm residual (FastRules); None: off
    cusum_h: float | None = None     # CUSUM rule on the same residuals; None: off. Both off in logs
    cusum_k: float = 0.5             #   written before they existed, so those logs replay unchanged
    lr_hold: int | None = None       # hold detector alarms this many steps after a scheduled-looking LR
    lr_jump: float = 1.05            #   change (FastRules); None: off, as in older logs
    stats_every: int = 10          # optimizer statistics (gnorm..curv) cadence
    integrity_every: int = 1       # optimizer-state invariant checks cadence
    integrity_rtol: float = 1e-5
    integrity_sample_tensors: int = 8   # tensors per checked step whose update is recomputed in float64 (0: off)
    integrity_sample_size: int = 64     # elements per sampled tensor
    replica_check_every: int = 100  # data-parallel replica check cadence (0: off)
    replica_checksum: bool = True  # the replica check also compares an exact checksum of every element's bits,
                                   # not only per-tensor sums (guard.py, replica_fingerprint)
    strict_restore: bool | None = None  # restore() refuses an incomplete or unverified restore and keeps the
                                   # incident open; None: strict in enforce mode only
    heartbeat_every: int = 100     # telemetry flushed to the audit log every this many steps
    liveness: bool = True          # distributed: heartbeat thread, stall / dead-rank diagnosis (liveness.py)
    heartbeat_s: float = 10.0      #   heartbeat period
    stall_timeout_s: float = 300.0  #  no completed step for this long -> diagnose the peers and report
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    seed: int = 0

    def __post_init__(self):
        if self.mode not in ("shadow", "enforce"):
            raise ValueError(f"mode must be 'shadow' or 'enforce', not {self.mode!r}")

    @property
    def threshold(self) -> float:
        return self.alarm_window / self.alarm_alpha

    @classmethod
    def default(cls, **kw) -> "Config":
        cals, src = load_calibration("olmo1b")
        specs = [SignalSpec("loss", True, 200, 2000)] + [
            SignalSpec(s, s != "curv", 100, 1000) for s in SIGNALS[1:]]
        # the residual rules and the LR-change hold, tuned on OLMo-1B steps 10k-250k (the split the
        # calibrators were fitted on) to the design target (results/detector-default/tuning.json,
        # rounded up; docs/detector_default.md)
        kw = {"fast_sigma": 13.41, "cusum_h": 27.66, "lr_hold": 200, **kw}
        return cls(signals=specs, calibrators=cals, calibration_source=src, **kw)

    @classmethod
    def small_run(cls, **kw) -> "Config":
        cals, src = load_calibration("small_gpt")
        specs = [SignalSpec(s, s != "curv", 100, 500) for s in SIGNALS]
        # fast_sigma / cusum_h: the residual rules (detector.FastRules), tuned on the false-alarm study's
        # clean seeds 0-1 to the design target, 0.05 alarm events per 1000 steps
        # (results/detector-v2/tuning.json, rounded up; docs/detector_v2.md)
        # lr_hold: 200 steps (twice the residual window), fixed before evaluation: the calibration runs
        # have no LR change after burn-in to tune it on (docs/detector_lr_hold.md)
        kw = {"burn_in": 1000, "stats_every": 1, "replica_check_every": 50, "fast_sigma": 14.40,
              "cusum_h": 28.29, "lr_hold": 200, **kw}
        if "policy" not in kw:
            kw["policy"] = PolicyConfig(baseline_window=100, min_baseline=50, patience=300, watch_steps=100)
        return cls(signals=specs, calibrators=cals, calibration_source=src, **kw)

    def to_dict(self) -> dict:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["signals"] = [asdict(s) for s in self.signals]
        d["calibrators"] = {k: c.to_dict() for k, c in self.calibrators.items()}
        d["policy"] = asdict(self.policy)
        d["threshold"] = self.threshold
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        d = {k: v for k, v in d.items() if k != "threshold"}
        d.setdefault("mode", "enforce")  # logs written before modes existed were enforcing
        # options added later take the behaviour of the version that wrote the log, so replay is unchanged
        d.setdefault("replica_checksum", False)
        d.setdefault("strict_restore", False)
        d["signals"] = [SignalSpec(**s) for s in d["signals"]]
        d["calibrators"] = {k: Calibrator.from_dict(c) for k, c in d["calibrators"].items()}
        d["policy"] = PolicyConfig(**{"require_complete_target": False, **d["policy"]})
        return cls(**d)
