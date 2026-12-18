"""Streaming e-value anomaly detector for training telemetry.

A step-by-step port of the spikewatch e-detector (batch version:
spikewatch.evalues / spikewatch.detector); tests pin the two to identical
output. Per signal, every quantity is causal:

  1. residual  r_t = (x_t - med(x_{t-w..t-1})) / (1.4826 MAD), on log scale
               for positive signals
  2. p-value   randomized conformal rank of r_t among the previous n residuals
  3. e-value   cluster-aware tail calibrator: e_t = sum_k w_k 1[p_t <= b_k] /
               (b_k rho_k(s_t)), s_t = "a tail event among the previous K"

Signals are averaged (a convex combination of e-values is an e-value, no
independence needed), and a mixture Shiryaev-Roberts statistic

    R_t = mean_lambda (R_{t-1}^lambda + 1)(1 - lambda + lambda e_t)

raises an alarm at R_t >= c and restarts. Theorem (G-rate): if every e_t is a
valid e-value given the past (E[e_t | F_{t-1}] <= 1), E[# false alarms in T
steps] <= T / c; with c = W / alpha, at most alpha per W steps. The premise is
an assumption about the telemetry, not something this code ensures: the
conformal p-value is uniform only if the residuals are exchangeable (drift,
schedule changes and data-mixture shifts break it); consecutive p-values share
their reference window, so validity given the past is approximate; and the
calibrators' rho values are fitted on other runs (calibration.py). The bound
is a design target; measured rates are in README.md and docs/false_alarms.md.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

MAD_TO_SIGMA = 1.4826


class Ring:
    """Fixed-capacity buffer of floats; order-free statistics only."""

    def __init__(self, cap: int):
        self.buf = np.empty(cap)
        self.cap, self.n, self.i = cap, 0, 0

    def append(self, x: float) -> None:
        self.buf[self.i] = x
        self.i = (self.i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def values(self) -> np.ndarray:
        return self.buf[: self.n] if self.n < self.cap else self.buf

    def __len__(self) -> int:
        return self.n


class RobustResidual:
    """Causal robust z-score; centre and scale from the previous `window` observations."""

    def __init__(self, window: int, min_periods: int | None = None):
        self.mp = min_periods or max(10, window // 4)
        self.x = Ring(window)
        self.dev = Ring(window)
        self.last = math.nan

    def update(self, x: float) -> float:
        r = math.nan
        if len(self.x) >= self.mp:
            med = float(np.median(self.x.values()))
            self.dev.append(abs(self.last - med))
            if len(self.dev) >= self.mp:
                mad = float(np.median(self.dev.values()))
                scale = MAD_TO_SIGMA * max(mad, 1e-3 * abs(med) + 1e-12)
                r = (x - med) / scale
        self.x.append(x)
        self.last = x
        return r


class ConformalP:
    """Upper-tail randomized conformal p-value against the previous n residuals."""

    def __init__(self, n: int, rng: np.random.Generator, min_hist: int | None = None):
        self.hist = Ring(n)
        self.min_hist = n if min_hist is None else min_hist
        self.rng = rng

    def update(self, r: float) -> float:
        if not math.isfinite(r):
            return math.nan
        u = self.rng.random()
        p = math.nan
        if len(self.hist) >= self.min_hist:
            h = self.hist.values()
            gt = int(np.count_nonzero(h > r))
            eq = int(np.count_nonzero(h == r))
            p = (gt + u * (eq + 1)) / (len(h) + 1)
        self.hist.append(r)
        return p


@dataclass
class Calibrator:
    """Cluster-aware tail calibrator (spikewatch.evalues.StatefulCalibrator).
    rho0 = rho1 = (1, ...) is the textbook tail calibrator."""

    betas: tuple[float, ...] = (0.01, 0.003, 0.001)
    rho0: tuple[float, ...] = (1.0, 1.0, 1.0)
    rho1: tuple[float, ...] = (1.0, 1.0, 1.0)
    K: int = 5
    weights: tuple[float, ...] | None = None
    _recent: deque = field(default_factory=deque, init=False, repr=False)

    def __post_init__(self):
        if min(self.rho0 + self.rho1) < 1:
            raise ValueError("rho must be >= 1")
        self.weights = self.weights or tuple([1.0 / len(self.betas)] * len(self.betas))
        self._recent = deque(maxlen=self.K)

    def update(self, p: float) -> float:
        if not math.isfinite(p):
            return 1.0  # unobserved: neutral
        state = any(self._recent)
        rho = self.rho1 if state else self.rho0
        e = sum(w * (p <= b) / (b * r) for b, w, r in zip(self.betas, self.weights, rho))
        self._recent.append(p <= max(self.betas))
        return e

    def to_dict(self) -> dict:
        return {"betas": list(self.betas), "rho0": list(self.rho0), "rho1": list(self.rho1), "K": self.K}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(tuple(d["betas"]), tuple(d["rho0"]), tuple(d["rho1"]), int(d.get("K", 5)))


@dataclass
class SignalSpec:
    name: str
    log: bool = True           # residuals on log scale (positive scale quantities)
    resid_window: int = 100    # observations for the robust centre / scale
    conf_window: int = 1000    # observations for the conformal rank
    two_sided: bool = False


class SignalStream:
    def __init__(self, spec: SignalSpec, cal: Calibrator, seed: int):
        self.spec = spec
        self.resid = RobustResidual(spec.resid_window)
        self.conf = ConformalP(spec.conf_window, np.random.default_rng(seed))
        self.cal = cal
        self.r = self.p = math.nan
        self.n_obs = 0

    def update(self, x: float) -> tuple[float, float]:
        """Observed value -> (p-value, calibrated e-value)."""
        self.n_obs += 1
        v = math.log(max(x, 1e-30)) if self.spec.log else x
        r = self.resid.update(v)
        if self.spec.two_sided and math.isfinite(r):
            r = abs(r)
        p = self.conf.update(r)
        self.r, self.p = r, p
        return p, self.cal.update(p)


@dataclass
class DetectorStep:
    step: int
    log_stat: float              # log R_t (mixture Shiryaev-Roberts statistic)
    alarm: bool
    e: float                     # combined e-value
    pvals: dict[str, float]      # this step's p-value per observed signal
    resid: dict[str, float]
    rule: str | None = None      # what raised the alarm: "sr", "fast" or "cusum"


@dataclass
class FastRules:
    """Two rules on the same robust residuals the e-detector uses, beside it (off unless set).

    fast   one step: an alarm when a residual is at least `fast_sigma` (an isolated
           extreme value: one e-value can never lift R_t to the threshold alone)
    cusum  one-sided CUSUM per signal, C_t = max(0, C_(t-1) + r_t - cusum_k); an alarm at
           C_t >= cusum_h (a mild, sustained shift that the conformal p-values absorb)

    Both are thresholds on residuals, not e-values: the G-rate theorem does not cover
    them. Their thresholds were tuned on clean runs to a false-alarm budget
    (docs/detector_v2.md). They watch only `signals`, are silent before burn-in, and
    every alarm (from any rule) restarts the e-detector and the CUSUMs."""
    fast_sigma: float | None = None
    cusum_h: float | None = None
    cusum_k: float = 0.5
    signals: tuple[str, ...] = ("loss", "gnorm")
    # LR-change hold: after the learning rate changes by more than `lr_jump` (a ratio) in one step to a
    # value no higher than the largest it has been, as a schedule does (a decay, a cosine restart, a
    # resumed warmup), every detector alarm is held for `lr_hold` steps while the statistics restart.
    # A jump above every earlier value (a bad config) is not held. Needs the LR (StepInput.lr).
    lr_hold: int | None = None
    lr_jump: float = 1.05

    @property
    def active(self) -> bool:
        return self.fast_sigma is not None or self.cusum_h is not None or self.lr_hold is not None


DEFAULT_LAMBDAS = (0.05, 0.2, 0.5, 0.8)


class EDetector:
    """Mixture Shiryaev-Roberts e-detector over several signal streams."""

    def __init__(self, specs: list[SignalSpec], calibrators: dict[str, Calibrator] | None, threshold: float,
                 burn_in: int, lambdas=DEFAULT_LAMBDAS, weights: dict[str, float] | None = None, seed: int = 0,
                 rules: FastRules | None = None):
        calibrators = calibrators or {}
        # fresh copies: a calibrator carries per-stream state
        self.streams = {s.name: SignalStream(s, Calibrator.from_dict(calibrators.get(s.name, Calibrator()).to_dict()),
                                             seed + i)
                        for i, s in enumerate(specs)}
        self.weights = weights or {s.name: 1.0 for s in specs}
        self.threshold = threshold
        self.log_c = math.log(threshold)
        self.burn_in = burn_in
        self.lam = np.asarray(lambdas, float)
        self.logR = np.full(len(self.lam), -np.inf)
        self.n_alarms = 0
        # per-signal tail history (for explaining an alarm): (step, p) of recent observations
        self.recent_p = {s.name: deque(maxlen=64) for s in specs}
        self.rules = rules if rules is not None and rules.active else None
        self.cusum = {name: 0.0 for name in (self.rules.signals if self.rules else ())}
        self.alarms_by_rule = {"sr": 0, "fast": 0, "cusum": 0}
        self.lr_prev = self.lr_max = None
        self.hold_until = -1            # alarms are held before this step
        self.held = 0                   # alarms held (an LR-change hold was on)
        self.holds: list[int] = []      # steps at which a hold started

    def _lr_update(self, step: int, lr: float | None) -> None:
        rl = self.rules
        if rl is None or rl.lr_hold is None or lr is None or not math.isfinite(lr) or lr <= 0:
            return
        prev, top = self.lr_prev, self.lr_max
        self.lr_prev, self.lr_max = lr, lr if top is None else max(top, lr)
        if prev is None or abs(math.log(lr / prev)) <= math.log(rl.lr_jump):
            return
        if lr <= top * rl.lr_jump:      # back to a level the run has used: a scheduled change
            self.hold_until = step + rl.lr_hold
            self.holds.append(step)

    def update(self, step: int, values: dict[str, float], lr_in: float | None = None) -> DetectorStep:
        """lr_in: the learning rate of this step (only the LR-change hold uses it)."""
        armed = step >= self.burn_in
        num = den = 0.0
        pvals, resid = {}, {}
        for name, st in self.streams.items():
            x = values.get(name)
            if x is None or not math.isfinite(x):
                continue  # not logged this step, or non-finite (a hard trigger elsewhere)
            p, e = st.update(float(x))
            pvals[name], resid[name] = p, st.r
            if math.isfinite(p):
                self.recent_p[name].append((step, p))
            if not armed:
                e = 1.0
            if math.isfinite(p) or not armed:
                w = self.weights.get(name, 1.0)
                num += w * e
                den += w
        e_t = num / den if den > 0 else 1.0
        inc = np.log1p(self.lam * (e_t - 1.0))
        self.logR = np.logaddexp(self.logR, 0.0) + inc
        m = float(np.max(self.logR))
        lr = m + math.log(float(np.mean(np.exp(self.logR - m))))
        self._lr_update(step, lr_in)
        rule = "sr" if lr >= self.log_c else None
        if self.rules is not None and armed:
            rl = self.rules
            for name in rl.signals:
                r = resid.get(name)
                if r is None or not math.isfinite(r):
                    continue
                if rl.cusum_h is not None:
                    self.cusum[name] = max(0.0, self.cusum[name] + r - rl.cusum_k)
                    if rule is None and self.cusum[name] >= rl.cusum_h:
                        rule = "cusum"
                if rule is None and rl.fast_sigma is not None and r >= rl.fast_sigma:
                    rule = "fast"
        if step < self.hold_until:      # an LR-change hold: restart the statistics, raise nothing
            if rule is not None:
                self.held += 1
            rule = None
            self.logR[:] = -np.inf
            for name in self.cusum:
                self.cusum[name] = 0.0
        alarm = rule is not None
        if alarm:
            self.logR[:] = -np.inf
            for name in self.cusum:
                self.cusum[name] = 0.0
            self.n_alarms += 1
            self.alarms_by_rule[rule] += 1
        return DetectorStep(step, lr, alarm, e_t, pvals, resid, rule)

    def explain(self, step: int, lookback: int = 200, beta: float = 0.01) -> dict:
        """Which signals were in their extreme tail recently (evidence for an alarm)."""
        out = {}
        for name, dq in self.recent_p.items():
            recent = [(s, p) for s, p in dq if step - s <= lookback]
            if not recent:
                continue
            tail = [(s, p) for s, p in recent if p <= beta]
            out[name] = {"observations": len(recent), "tail_events": len(tail),
                         "min_p": min(p for _, p in recent),
                         "first_tail_step": tail[0][0] if tail else None,
                         "last_residual_sigma": self.streams[name].r}
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["tail_events"]))
