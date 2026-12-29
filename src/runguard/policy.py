"""Incident tracking and recovery decisions.

`Monitor` turns one step of evidence (a `StepInput`) into a `Decision`. It is
deterministic in its inputs, which the audit log records, so any decision can
be replayed and checked afterwards (`runguard replay`).

Incidents and how they are classified (hard faults first):

  optimizer_state_corruption  an optimizer-state invariant failed (integrity.py):
                              the update or the stored state is not what Adam
                              computes. Suspect hardware / memory.      -> restart
  replica_inconsistency       data-parallel replicas hold different weights.
                              Suspect the odd rank's node.              -> restart
  divergence                  parameters / optimizer state became non-finite, or
                              non-finite loss/gradients persist, or the loss
                              went far above its baseline, or did not return to
                              it within `patience` steps.               -> rollback
  recoverable_spike           the loss left its baseline band by >= spike_sigma
                              sigma and >= spike_rel, then returned to it for
                              `recover_steps` consecutive steps.        -> continue
  transient_nonfinite         isolated non-finite loss / gradients, the optimizer
                              state stayed finite (e.g. AMP skipped the step).
                                                                        -> continue
  benign_fluctuation          the detector alarmed (gradient / optimizer
                              statistics or a small loss anomaly) but no loss
                              excursion followed within `watch_steps`.  -> continue

While an incident is open and undecided the decision is `watch`: keep
training, have the last good checkpoint ready. A `watch` never asks for
anything destructive. `rollback` and `restart` stay in force (every later step
returns them) until `resume()` reports that the run was restored.

Safety rules on top of the classification:

  mode            "shadow" (default): decisions are made, logged and reported
                  but never enforced (`Decision.halt` is False); a would-be
                  rollback whose run recovers on its own is closed as
                  `recovered_without_action`, so shadow runs measure how often
                  a recommendation would have been unnecessary. "enforce":
                  `halt` is True for rollback / restart / stop.
  recovery budget after `max_recoveries` automatic recoveries within
                  `recovery_window` steps, the next hard decision is `stop`
                  (an operator decides) instead of another rollback loop.
  rollback check  after a restore, the first `repro_steps` losses are compared
                  with the ones the original run logged after the same
                  checkpoint (before the incident). Identical (or within
                  `repro_rtol` for non-deterministic kernels) shows the restore
                  was complete; a mismatch means some state (data position,
                  RNG, scheduler) was not restored. Reported, never acted on.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from .config import Config
from .detector import EDetector, FastRules

ACTIONS = ("continue", "watch", "rollback", "restart", "stop")
HALT = ("rollback", "restart", "stop")
HARD = {"optimizer_state_corruption": "restart", "replica_inconsistency": "restart", "divergence": "rollback"}
MAX_EVIDENCE = 50


@dataclass
class StepInput:
    step: int
    loss: float | None
    stats: dict = field(default_factory=dict)          # optimizer statistics logged this step
    grad_finite: bool = True                           # every gradient finite (any rank)
    state_finite: bool = True                          # parameters and optimizer state finite after the step
    integrity_checked: bool = False                    # invariants were checked at this step
    violations: list = field(default_factory=list)     # integrity.Violation.to_dict() of this step (all ranks)
    replica_checked: bool = False
    replica_mismatch: list = field(default_factory=list)  # ranks whose weights differ from rank 0's
    lr: float | None = None                            # learning rate of this step (LR-change hold); not in older logs

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Decision:
    step: int
    action: str                      # continue | watch | rollback | restart | stop
    reason: str
    incident: int | None = None
    classification: str | None = None
    rollback_to: dict | None = None  # checkpoint record, or None
    suspect_ranks: list = field(default_factory=list)
    enforced: bool = True            # False in shadow mode: a recommendation only

    @property
    def halt(self) -> bool:
        """Stop training and act (rollback / restart / stop). Never True in shadow mode."""
        return self.enforced and self.action in HALT

    def to_dict(self) -> dict:
        return asdict(self)


def trusted_until(incident: dict) -> float:
    """The first step whose loss the rollback check may not use as a reference: the
    incident's onset, or earlier when a state fault was found late. A replica check every
    N steps, or an integrity violation, only shows that the state was good up to
    `rollback_before`; losses after it may already come from the faulty state. (For a
    divergence, `rollback_before` only picks a checkpoint before the excursion.)"""
    onset = incident.get("opened_step")
    onset = math.inf if onset is None else int(onset)
    before = incident.get("rollback_before")
    if before is None or incident.get("classification") not in ("replica_inconsistency",
                                                                "optimizer_state_corruption"):
        return onset
    return min(onset, int(before) + 1)


@dataclass
class Incident:
    id: int
    opened_step: int
    trigger: str                     # alarm | loss_excursion | nonfinite | integrity | replica
    baseline: float | None
    sigma: float | None
    phase: str = "watch"             # watch | spike | nonfinite | decided
    status: str = "open"             # open | action_required | closed | resolved
    classification: str | None = None
    action: str = "watch"
    excursion_step: int | None = None
    last_bad_step: int | None = None
    peak_loss: float | None = None
    peak_step: int | None = None
    nonfinite_steps: list = field(default_factory=list)
    recent: list = field(default_factory=list)   # last confirm_steps losses since the excursion
    alarms: int = 0
    last_alarm_step: int | None = None
    decided_step: int | None = None
    closed_step: int | None = None
    reason: str = ""
    rollback_to: dict | None = None
    suspect_ranks: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    reason_core: str = ""            # the classification's reason, without the target
    rollback_before: int | None = None
    verified_only: bool = False
    outcome: str | None = None       # shadow mode: what happened without the action

    @property
    def severity(self) -> float | None:
        if self.peak_loss is None or not self.baseline:
            return None
        return (self.peak_loss - self.baseline) / self.baseline

    def add_evidence(self, item: dict) -> None:
        if len(self.evidence) < MAX_EVIDENCE:
            self.evidence.append(item)

    def to_dict(self) -> dict:
        return asdict(self) | {"severity": self.severity}


class LossBaseline:
    """Median and sigma (1.4826 MAD) of the previous `window` finite losses."""

    def __init__(self, window: int, min_n: int):
        self.buf: deque = deque(maxlen=window)
        self.min_n = min_n

    def stats(self) -> tuple[float, float] | None:
        if len(self.buf) < self.min_n:
            return None
        a = np.fromiter(self.buf, float)
        med = float(np.median(a))
        return med, float(1.4826 * np.median(np.abs(a - med)))

    def add(self, x: float) -> None:
        self.buf.append(x)


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4g}"


class Monitor:
    def __init__(self, config: Config):
        self.cfg = config
        self.pc = config.policy
        rules = FastRules(getattr(config, "fast_sigma", None), getattr(config, "cusum_h", None),
                          getattr(config, "cusum_k", 0.5), lr_hold=getattr(config, "lr_hold", None),
                          lr_jump=getattr(config, "lr_jump", 1.05))
        self.detector = EDetector(config.signals, config.calibrators, config.threshold, config.burn_in,
                                  seed=config.seed, rules=rules)
        self.base = LossBaseline(self.pc.baseline_window, self.pc.min_baseline)
        self.incidents: list[Incident] = []
        self.next_id = 1
        self.open: Incident | None = None
        self.checkpoints: list[dict] = []
        self.nonfinite_run = 0
        self.last_replica_ok: int | None = None
        self.last_integrity_clean: int | None = None
        self.n_steps = 0
        self.n_alarms = 0
        self.last_step: int | None = None
        self.log_stat: float = -math.inf
        self.shadow = getattr(config, "mode", "enforce") == "shadow"
        self.recoveries: list[int] = []            # n_steps at each resume that resolved a hard decision
        self.followups: dict = {}                  # (step, path) -> [(step, loss)] logged after the checkpoint
        self._collecting: list = []
        self.repro: dict | None = None             # rollback check in progress
        self.rollback_checks: list[dict] = []
        self.finished_checks: list = []           # rollback checks completed, not yet logged by the guard

    # -- checkpoints -----------------------------------------------------------
    def checkpoint(self, rec: dict) -> dict:
        """rec: {step, path, sha256, verified, ...}; verified = the saved state
        equals the last checked, violation-free optimizer state.
        Returns the registered record, including its incident marker."""
        rec = dict(rec)
        rec.setdefault("during_incident", self.open.id if self.open is not None else None)
        self.checkpoints.append(rec)
        key = (rec["step"], rec["path"])
        self.followups[key] = []
        self._collecting.append(key)
        return rec

    def _find(self, step, path) -> dict | None:
        return next((c for c in reversed(self.checkpoints) if c["step"] == step and c["path"] == path), None)

    def checkpoint_file(self, step: int, path: str, info: dict) -> None:
        """The checkpoint's files were hashed after saving (`info`: sha256, bytes, files)."""
        c = self._find(step, path)
        if c is not None:
            c["file"] = info

    def reject_checkpoint(self, step: int, path: str, reason: str) -> None:
        """A pre-flight check failed: never use this checkpoint; re-target an open decision.
        The record rejected is the decision's target itself when it is the one named (two
        records can share a step and path when a file is saved again)."""
        inc = self.open
        tgt = inc.rollback_to if inc is not None else None
        c = next((c for c in self.checkpoints if c is tgt), None)             if tgt is not None and (tgt["step"], tgt["path"]) == (step, path) else None
        c = c or self._find(step, path)
        if c is not None:
            c["rejected"] = reason
        if inc is not None and inc.status == "action_required" and inc.rollback_to and \
                (inc.rollback_to["step"], inc.rollback_to["path"]) == (step, path):
            inc.add_evidence({"kind": "checkpoint_rejected", "checkpoint_step": step, "path": path, "why": reason})
            self._set_target(inc)

    @property
    def strict_targets(self) -> bool:
        """Enforce mode recovers only to checkpoints with complete training state and hashed files."""
        return self.pc.require_complete_target and not self.shadow

    def rollback_target(self, before_step: int, require_verified: bool = False) -> dict | None:
        """Latest usable checkpoint at or before `before_step`, preferring verified
        and complete (all training state captured), then verified, then any. In
        enforce mode (`require_complete_target`) only complete checkpoints whose
        files were hashed after saving are usable."""
        ok = [c for c in self.checkpoints if c["step"] <= before_step and c.get("during_incident") is None
              and not c.get("rejected")]
        if self.strict_targets:
            ok = [c for c in ok if c.get("complete") is True and (c.get("file") or {}).get("exists")]
        tiers = [[c for c in ok if c.get("verified") and c.get("complete")], [c for c in ok if c.get("verified")]]
        if not require_verified:
            tiers.append(ok)
        for t in tiers:
            if t:
                return max(t, key=lambda c: c["step"])
        return None

    def set_reference(self, step: int, path: str, losses: list) -> None:
        """Losses the original run logged after checkpoint (step, path): [(step, loss)]."""
        self.followups[(step, path)] = [tuple(x) for x in losses][: self.pc.repro_steps + self.pc.repro_extend]

    def resume(self, step: int, rec: dict | None = None, expect_identical: bool = True) -> Incident | None:
        """The run was restored (rollback / restart) and continues at `step`.
        `expect_identical`: nothing was changed on purpose (data, schedule,
        hyperparameters), so the restored run should repeat the original one."""
        inc = self.open
        if inc is not None:
            if inc.status == "action_required":
                self.recoveries.append(self.n_steps)
            inc.status = "resolved" if inc.status == "action_required" else "closed"
            inc.closed_step = step
            inc.add_evidence({"step": step, "kind": "resumed", "checkpoint": rec})
            if inc.classification is None:
                inc.classification = "interrupted"
            self.open = None
        self.nonfinite_run = 0
        self.last_step = None
        self._collecting = []      # checkpoints of the abandoned trajectory
        # checkpoints saved after `step` belong to the abandoned trajectory: never a target
        # again (the run passes those steps anew and may save over the same files)
        self.checkpoints = [c for c in self.checkpoints if c["step"] <= step]
        if self.repro is not None:  # a check still running when the run was restored again
            self._conclude_repro(interrupted=True)
        self._start_repro(step, rec, inc, expect_identical)
        return inc

    def heal(self, step: int, source: dict | None = None) -> Incident | None:
        """This replica's parameters and optimizer state were replaced by a healthy
        peer's (a TorchFT heal), verified. An open `restart` incident (the replica was
        asked to leave and come back) is resolved; a rollback or stop is not: a peer
        holds the same trajectory, so healing cannot undo a divergence. Nothing is
        compared afterwards, and the checkpoints stay: the state continues the job's
        trajectory at `step`."""
        inc = self.open
        resolved = None
        if inc is not None and inc.status == "action_required" and inc.action == "restart":
            self.recoveries.append(self.n_steps)
            inc.status = "resolved"
            inc.closed_step = step
            inc.add_evidence({"step": step, "kind": "healed", "source": source})
            self.open = None
            resolved = inc
        self.nonfinite_run = 0
        self.last_step = None
        return resolved

    # -- rollback reproducibility -------------------------------------------------
    def _start_repro(self, step: int, rec: dict | None, inc: Incident | None, expect_identical: bool) -> None:
        if rec is None:
            return
        key = (rec["step"], rec["path"])
        onset = trusted_until(inc.to_dict()) if inc is not None and inc.status == "resolved" else math.inf
        ref = [(s, l) for s, l in self.followups.get(key, []) if s < onset and l is not None]
        base = {"checkpoint_step": rec["step"], "path": rec["path"], "resumed_at": step,
                "incident": inc.id if inc is not None else None}
        if not expect_identical:
            self._finish_repro(base | {"verdict": "skipped", "why": "resumed with an intentional change "
                                       "(expect_identical=False): the losses are not expected to repeat"})
        elif not ref:
            self._finish_repro(base | {"verdict": "no_reference", "why": "no losses were logged after this "
                                       "checkpoint before the incident (nothing to compare with)"})
        else:
            ref = ref[: self.pc.repro_steps + self.pc.repro_extend]
            first_end = int(ref[min(self.pc.repro_steps, len(ref)) - 1][0])
            self.repro = base | {"expected": {int(s): float(l) for s, l in ref}, "pairs": [], "first_end": first_end}

    def _repro_update(self, step: int, loss: float | None) -> None:
        """First `repro_steps` losses: exact / close / mismatch. When they are bit-exact
        (a deterministic run), keep comparing up to `repro_extend` more logged losses:
        state that acts later (gradient-scaler growth or backoff, scheduler milestones,
        epoch boundaries) shows only then. A run that is only close is not followed
        further: non-deterministic kernels make trajectories drift apart over time."""
        r = self.repro
        if r is None:
            return
        exp = r["expected"]
        if step in exp and loss is not None:
            r["pairs"].append((step, exp[step], loss))
            if r.get("extended") and loss != exp[step]:
                return self._conclude_repro()
        if not r.get("extended") and step >= r["first_end"]:
            if step < max(exp) and r["pairs"] and all(g == e for _, e, g in r["pairs"]):
                r["extended"], r["first_n"] = True, len(r["pairs"])
                return
            return self._conclude_repro()
        if step >= max(exp):
            self._conclude_repro()

    def _conclude_repro(self, interrupted: bool = False) -> None:
        r = self.repro
        self.repro = None
        pairs = r.pop("pairs")
        r.pop("expected")
        r.pop("first_end")
        extended, first_n = r.pop("extended", False), r.pop("first_n", None)
        rel = [abs(g - e) / max(abs(e), 1e-12) for _, e, g in pairs]
        worst = max(rel) if rel else math.nan
        tail = " (the run restored or stopped before the comparison ended)" if interrupted else ""
        if not pairs:
            v, why = "no_reference", "no comparable steps after the restore" + tail
        elif worst == 0.0:
            v, why = "exact", f"the first {len(pairs)} losses after the restore equal the original run's bit for bit" + tail
        elif extended:
            first = next(s for (s, e, g) in pairs if g != e)
            v, why = "mismatch", (f"the first {first_n} losses after the restore equal the original run's bit for "
                                  f"bit, then they differ from step {first} (relative {worst:.3g}): state that acts "
                                  f"later was not restored (gradient-scaler growth / backoff, scheduler milestones, "
                                  f"data at an epoch boundary)")
        elif worst <= self.pc.repro_rtol:
            v, why = "close", (f"the first {len(pairs)} losses after the restore match the original run within "
                               f"{worst:.2g} (relative; limit {self.pc.repro_rtol:g}): non-deterministic kernels" + tail)
        else:
            first = next(s for (s, e, g), x in zip(pairs, rel) if x > self.pc.repro_rtol)
            v, why = "mismatch", (f"losses after the restore differ from the original run from step {first} "
                                  f"(worst relative difference {worst:.3g}, limit {self.pc.repro_rtol:g}): the "
                                  f"restore did not reproduce the training state. Check that the data position, "
                                  f"RNG, LR scheduler and gradient scaler were saved and restored")
        self._finish_repro(r | {"verdict": v, "why": why, "compared": len(pairs), "worst_rel_diff": worst,
                                "pairs": [list(x) for x in pairs[:5]]})

    def _finish_repro(self, res: dict) -> None:
        self.rollback_checks.append(res)
        self.finished_checks.append(res)
        inc = next((i for i in self.incidents if i.id == res.get("incident")), None)
        if inc is not None:
            inc.add_evidence({"kind": "rollback_check", **res})

    # -- main update -----------------------------------------------------------
    def update(self, inp: StepInput) -> Decision:
        self.n_steps += 1
        self.last_step = inp.step
        loss = inp.loss if inp.loss is not None and math.isfinite(inp.loss) else None
        out = self.detector.update(inp.step, {"loss": loss, **(inp.stats or {})}, inp.lr)
        self.log_stat = out.log_stat
        if out.alarm:
            self.n_alarms += 1
        base = self.base.stats()

        if inp.integrity_checked and not inp.violations:
            self.last_integrity_clean = inp.step
        if inp.replica_checked and not inp.replica_mismatch:
            self.last_replica_ok = inp.step

        for key in list(self._collecting):
            buf = self.followups.get(key)
            if buf is None or len(buf) >= self.pc.repro_steps + self.pc.repro_extend:
                self._collecting.remove(key)
            elif inp.step > key[0]:
                buf.append((inp.step, loss))
        self._repro_update(inp.step, loss)

        nonfinite = inp.loss is not None and loss is None or not inp.grad_finite
        self.nonfinite_run = self.nonfinite_run + 1 if nonfinite else 0

        excursion = False
        if loss is not None and base is not None:
            med, sig = base
            excursion = loss - med > max(self.pc.spike_sigma * sig, self.pc.spike_rel * abs(med))

        inc = self.open
        # 1. open an incident on any trigger
        if inc is None:
            trigger = ("integrity" if inp.violations else "replica" if inp.replica_mismatch else
                       "nonfinite" if nonfinite or not inp.state_finite else
                       "loss_excursion" if excursion else "alarm" if out.alarm else None)
            if trigger is not None:
                inc = Incident(self.next_id, inp.step, trigger,
                               base[0] if base else None, base[1] if base else None)
                self.next_id += 1
                self.incidents.append(inc)
                self.open = inc
        if inc is None:
            if loss is not None:
                self.base.add(loss)
            return Decision(inp.step, "continue", "no incident", enforced=not self.shadow)

        # 2. evidence
        if out.alarm:
            inc.alarms += 1
            inc.last_alarm_step = inp.step
            ev = {"step": inp.step, "kind": "detector_alarm", "log_stat": out.log_stat,
                  "signals": self.detector.explain(inp.step)}
            if out.rule not in (None, "sr"):     # the residual rules (FastRules); absent for the e-detector
                ev["rule"] = out.rule
            inc.add_evidence(ev)
        for v in inp.violations:
            inc.add_evidence({"step": inp.step, "kind": "integrity_violation", **v})
        if inp.replica_mismatch:
            inc.add_evidence({"step": inp.step, "kind": "replica_mismatch", "ranks": list(inp.replica_mismatch)})
        if nonfinite or not inp.state_finite:
            inc.nonfinite_steps.append(inp.step)
            inc.add_evidence({"step": inp.step, "kind": "nonfinite", "loss_finite": loss is not None or inp.loss is None,
                              "grad_finite": inp.grad_finite, "state_finite": inp.state_finite})
        if loss is not None and inc.baseline is not None:
            band = inc.baseline + max(self.pc.band_sigma * (inc.sigma or 0.0), self.pc.band_rel * abs(inc.baseline))
            if excursion and inc.excursion_step is None and inc.status == "open":
                inc.excursion_step = inp.step
                inc.add_evidence({"step": inp.step, "kind": "loss_excursion", "loss": loss,
                                  "baseline": inc.baseline, "sigma": inc.sigma})
                if inc.phase == "watch":
                    inc.phase = "spike"
            if loss > band:
                inc.last_bad_step = inp.step
            if inc.excursion_step is not None:
                inc.recent = (inc.recent + [loss])[-self.pc.confirm_steps:]
            if inc.peak_loss is None or loss > inc.peak_loss:
                inc.peak_loss, inc.peak_step = loss, inp.step

        # 3. decide
        if inc.status == "action_required":
            if self.shadow:
                d = self._shadow_followup(inc, inp)
                if d is not None:
                    return d
            return self._decision(inc, inp.step, pending=True)
        if inp.violations:
            ranks = sorted({int(v.get("rank", 0)) for v in inp.violations})
            first = min(int(v["step"]) for v in inp.violations) if inp.violations else inp.step
            checks = sorted({v["check"] for v in inp.violations})
            names = sorted({v["param"] for v in inp.violations})[:5]
            worst = max(inp.violations, key=lambda v: v.get("error_over_tolerance", 0.0))
            return self._decide(inc, inp.step, "optimizer_state_corruption",
                                f"optimizer-state invariant failed at step {first}: {', '.join(checks)} on "
                                f"{', '.join(names)} (rank {', '.join(map(str, ranks))}); worst |observed - expected| "
                                f"is {worst.get('error_over_tolerance', float('nan')):.3g}x the float tolerance. The "
                                f"state is not what the optimizer computes: suspect hardware or memory corruption",
                                before=min(first - 1, inc.opened_step - 1), suspects=ranks, verified_only=True)
        if inp.replica_mismatch:
            last_ok = self.last_replica_ok if self.last_replica_ok is not None else -1
            return self._decide(inc, inp.step, "replica_inconsistency",
                                f"data-parallel replicas diverged: rank(s) {inp.replica_mismatch} hold weights "
                                f"different from rank 0 (last consistent check at step {last_ok}); suspect that "
                                f"node", before=min(last_ok, inc.opened_step - 1), suspects=list(inp.replica_mismatch),
                                verified_only=True)
        if not inp.state_finite:
            return self._decide(inc, inp.step, "divergence",
                                "parameters or optimizer state became non-finite (the step was applied with "
                                "non-finite values); training cannot continue from this state",
                                before=inc.opened_step - self.pc.rollback_margin)
        if self.nonfinite_run >= self.pc.nonfinite_patience:
            return self._decide(inc, inp.step, "divergence",
                                f"non-finite loss or gradients for {self.nonfinite_run} consecutive steps "
                                f"(limit {self.pc.nonfinite_patience})",
                                before=inc.opened_step - self.pc.rollback_margin)
        if inc.phase == "spike":
            sev = inc.severity
            since = inp.step - inc.excursion_step
            recovered = inc.last_bad_step is not None and inp.step - inc.last_bad_step >= self.pc.recover_steps
            sustained = ((float(np.median(inc.recent)) - inc.baseline) / abs(inc.baseline)
                         if len(inc.recent) >= self.pc.confirm_steps and inc.baseline else None)
            if sustained is not None and sustained > self.pc.diverge_severity:
                return self._decide(inc, inp.step, "divergence",
                                    f"the median of the last {self.pc.confirm_steps} losses is {sustained:.0%} above "
                                    f"the pre-incident baseline {_fmt(inc.baseline)} (limit "
                                    f"{self.pc.diverge_severity:.0%}; peak {_fmt(inc.peak_loss)})",
                                    before=inc.opened_step - self.pc.rollback_margin)
            if recovered:
                return self._close(inc, inp.step, "recoverable_spike",
                                   f"loss rose to {_fmt(inc.peak_loss)} ({sev:.0%} above baseline {_fmt(inc.baseline)}, "
                                   f"{(inc.peak_loss - inc.baseline) / max(inc.sigma or 1e-12, 1e-12):.0f} sigma) at step "
                                   f"{inc.peak_step} and was back in its band for {self.pc.recover_steps} steps "
                                   f"by step {inp.step}")
            if since >= self.pc.patience:
                return self._decide(inc, inp.step, "divergence",
                                    f"loss has not returned to its baseline band ({_fmt(inc.baseline)} + "
                                    f"max({self.pc.band_sigma} sigma, {self.pc.band_rel:.0%})) within "
                                    f"{self.pc.patience} steps of the excursion at step {inc.excursion_step}; last "
                                    f"out-of-band loss at step {inc.last_bad_step}, peak {_fmt(inc.peak_loss)}",
                                    before=inc.opened_step - self.pc.rollback_margin)
            return self._decision(inc, inp.step, note=f"loss excursion since step {inc.excursion_step} "
                                  f"(peak {_fmt(inc.peak_loss)}, {sev:.0%} above baseline); waiting for recovery "
                                  f"({since}/{self.pc.patience} steps)")
        # no loss excursion (yet): a transient (non-finite values, or a detector alarm)
        if self.nonfinite_run > 0:
            return self._decision(inc, inp.step, note=f"non-finite loss/gradients ({self.nonfinite_run} consecutive, "
                                  f"limit {self.pc.nonfinite_patience}); optimizer state still finite")
        quiet_since = max([inc.opened_step, inc.last_alarm_step or -1, *inc.nonfinite_steps[-1:]])
        if inc.nonfinite_steps and inp.step - inc.nonfinite_steps[-1] >= self.pc.recover_steps and (
                inc.alarms == 0 or inp.step - quiet_since >= self.pc.watch_steps):
            return self._close(inc, inp.step, "transient_nonfinite",
                               f"{len(inc.nonfinite_steps)} step(s) with non-finite loss/gradients "
                               f"(first {inc.nonfinite_steps[:5]}) while parameters and optimizer state stayed finite, "
                               f"and no loss excursion followed")
        if not inc.nonfinite_steps and inp.step - quiet_since >= self.pc.watch_steps:
            return self._close(inc, inp.step, "benign_fluctuation",
                               f"{inc.alarms} detector alarm(s) from step {inc.opened_step} with no loss excursion "
                               f"beyond the spike threshold in the {self.pc.watch_steps} steps after the last one")
        return self._decision(inc, inp.step, note=f"{inc.trigger} at step {inc.opened_step}; watching "
                              f"({inp.step - quiet_since}/{self.pc.watch_steps} quiet steps)")

    # -- helpers -----------------------------------------------------------------
    def _decide(self, inc: Incident, step: int, cls: str, reason: str, before: int, suspects=(),
                verified_only: bool = False) -> Decision:
        inc.classification = cls
        inc.action = HARD[cls]
        inc.status = "action_required"
        inc.phase = "decided"
        inc.decided_step = step
        inc.suspect_ranks = list(suspects)
        inc.rollback_before, inc.verified_only = before, verified_only
        recent = [r for r in self.recoveries if self.n_steps - r <= self.pc.recovery_window]
        if len(recent) >= self.pc.max_recoveries:
            inc.action = "stop"
            reason = (f"{reason}. {len(recent)} automatic recoveries in the last {self.pc.recovery_window} steps did "
                      f"not hold (limit {self.pc.max_recoveries}): stop and let an operator investigate instead of "
                      f"recovering again")
        inc.reason_core = reason
        self._set_target(inc)
        return self._decision(inc, step)

    def _set_target(self, inc: Incident) -> None:
        before = inc.rollback_before
        tgt = self.rollback_target(before, require_verified=inc.verified_only)
        if tgt is None and inc.verified_only:
            tgt = self.rollback_target(before)
        inc.rollback_to = tgt
        if tgt is None and self.strict_targets and inc.action in ("rollback", "restart"):
            inc.action = "stop"
            inc.reason = (f"{inc.reason_core}. Stop: no checkpoint at or before step {before} has complete training "
                          f"state and hashed files, and enforce mode recovers to nothing less; an operator decides")
            return
        level = f": {tgt['integrity_level']}" if tgt and tgt.get("verified") and tgt.get("integrity_level") else ""
        where = (f"roll back to the checkpoint at step {tgt['step']} ({tgt['path']}, "
                 f"{'verified' + level if tgt.get('verified') else 'NOT verified'}"
                 f"{', complete' if tgt.get('complete') else ''})" if tgt else
                 f"no usable checkpoint at or before step {before} is known: restart from the earliest available")
        if inc.action == "restart":
            who = f"take the node of suspect rank(s) {list(inc.suspect_ranks)} out of service, " \
                if inc.suspect_ranks else ""
            inc.reason = f"{inc.reason_core}. Restart: {who}{where}."
        elif inc.action == "stop":
            inc.reason = f"{inc.reason_core}. Last usable checkpoint: {where.replace('roll back to ', '')}."
        else:
            inc.reason = f"{inc.reason_core}. {where[0].upper()}{where[1:]}."

    def _shadow_followup(self, inc: Incident, inp: StepInput) -> Decision | None:
        """Shadow mode: the recommendation was not carried out. Close the incident
        when it is clear what happened without it, so monitoring goes on."""
        if inc.classification in ("optimizer_state_corruption", "replica_inconsistency"):
            outcome = "not_acted_on"
            why = (f"shadow mode: the recommended {inc.action} was not carried out; the run continues on the "
                   f"state it has")
        elif (inc.classification == "divergence" and inp.state_finite and inc.last_bad_step is not None
              and inp.step - inc.last_bad_step >= self.pc.recover_steps):
            outcome = "recovered_without_action"
            why = (f"shadow mode: the loss was back in its band for {self.pc.recover_steps} steps by step {inp.step} "
                   f"without the recommended {inc.action}: the recommendation was unnecessary")
        else:
            return None
        inc.outcome = outcome
        inc.status = "closed"
        inc.closed_step = inp.step
        inc.add_evidence({"step": inp.step, "kind": "shadow_outcome", "outcome": outcome})
        self.open = None
        return Decision(inp.step, "continue", f"incident {inc.id} ({inc.classification}) closed: {why}", inc.id,
                        inc.classification, enforced=False)

    def _close(self, inc: Incident, step: int, cls: str, reason: str) -> Decision:
        inc.classification = cls
        inc.action = "continue"
        inc.status = "closed"
        inc.phase = "decided"
        inc.decided_step = inc.closed_step = step
        inc.reason = reason
        self.open = None
        return Decision(step, "continue", f"incident {inc.id} closed: {cls}: {reason}", inc.id, cls,
                        enforced=not self.shadow)

    def _decision(self, inc: Incident, step: int, pending: bool = False, note: str = "") -> Decision:
        if inc.status == "action_required":
            r = inc.reason if not pending else f"(since step {inc.decided_step}) {inc.reason}"
            return Decision(step, inc.action, r, inc.id, inc.classification, inc.rollback_to, inc.suspect_ranks,
                            enforced=not self.shadow)
        return Decision(step, "watch", note, inc.id, None, enforced=not self.shadow)
