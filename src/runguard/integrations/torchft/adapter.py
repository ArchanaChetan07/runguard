"""`TorchFTGuard`: RunGuard and TorchFT in one training loop (mode C).

One RunGuard per replica group, each with its own audit log. Per step:

    ft.zero_grad()                        # Manager.start_quorum(), then the inner zero_grad
    loss = loss_fn(model(x), y)           # model: torchft.ddp.DistributedDataParallel
    loss.backward()
    committed = ft.step()                 # the optimizer transaction, below
    if committed:
        scheduler.step()                  # step the scheduler on committed steps only
    ft.after_step(loss)                   # RunGuard's checks and decision; may exit or halt

`ft.step()` treats the optimizer step as a transaction:

1. pre-update checks: parameters and optimizer state unchanged since the last committed
   step, averaged gradients finite (fail closed: a check that raises counts as failed);
2. the verdict is exchanged with every replica group (`Manager.allreduce` of a [veto, halt]
   flag pair), so that all groups veto together or none does;
3. a veto calls `Manager.report_error()` before the vote, so TorchFT's own vote discards the
   step (TorchFT has no other way to discard one, and none to undo a committed one);
4. `Manager.should_commit()`; the inner optimizer steps only if it returns True;
5. after the update (`after_step`), RunGuard's in-step checks and sampled recomputation run.
   A fault found there cannot un-commit the step: this replica must leave and be healed from
   a peer (`restart`), or every group halts for an operator (`rollback`, `stop`).

What this does not do: recover a failed NCCL collective (TorchFT aborts and rebuilds its
process group; RunGuard only records it), roll back the job (TorchFT keeps no durable
checkpoints and heals copy the newest state, so a rollback is job-wide and manual here),
or compare replicas across groups.
"""

from __future__ import annotations

import warnings

import torch

from .callbacks import HealState
from .config import TorchFTConfig
from .coordinator import RecoveryCoordinator
from .events import HALTED, Event, RecoveryState
from .exceptions import RunGuardVeto, TorchFTHalt, TorchFTIntegrationError
from .state_validator import build_manifest, initial_manifest, precommit_problems, quorum_check

S = RecoveryState
JOB_WIDE = ("rollback", "stop")


def _torchft_info() -> dict:
    from ._compat import torchft_version
    name, ver = torchft_version() or (None, None)
    return {"distribution": name, "version": ver}


class TorchFTGuard:
    """RunGuard around a TorchFT `Manager` for one replica group.

    `guard`: a `RunGuard` built on the *inner* optimizer (TorchFT's OptimizerWrapper takes no
    hooks), with `replica_check=False` and `skipped_step_is_overflow=False`. `optimizer`: that
    inner optimizer; `TorchFTGuard` replaces `torchft.Optimizer`. `model`: the module whose
    state a heal transfers (the one inside torchft's DDP wrapper). `scheduler`: optional,
    transferred and checked with the rest. With `register_state=True` (default) the model,
    optimizer, scheduler and RunGuard's manifest are registered with the Manager under one
    key (`config.state_key`): do not register them again yourself."""

    def __init__(self, guard, manager, optimizer, config: TorchFTConfig, *, model=None, scheduler=None,
                 register_state: bool = True):
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TorchFTIntegrationError(
                f"pass the inner torch optimizer, not {type(optimizer).__name__}: TorchFT's OptimizerWrapper "
                "has no step hooks, so RunGuard could not see the update")
        if guard.opt is not optimizer:
            raise TorchFTIntegrationError("the RunGuard must be built on the same inner optimizer")
        if guard.skipped_is_overflow:
            raise TorchFTIntegrationError(
                "build the RunGuard with skipped_step_is_overflow=False: under TorchFT a step skipped by a failed "
                "commit is not an AMP overflow, and counting it as non-finite would read lost peers as divergence")
        if guard.replica_check:
            raise TorchFTIntegrationError(
                "build the RunGuard with replica_check=False: under TorchFT the replicas are the groups, and "
                "workers inside a group are not kept identical")
        if config.verify_heals and guard.cfg.integrity_every != 1:
            raise TorchFTIntegrationError(
                "verify_heals needs Config.integrity_every = 1: a heal is checked against the state recorded "
                "after the last committed step")
        self.quorum = quorum_check(config, manager)
        if config.require_safe_quorum and not self.quorum["ok"]:
            raise TorchFTIntegrationError("unsafe or unchecked TorchFT quorum: "
                                          + "; ".join(self.quorum["problems"] + self.quorum["notes"]))
        for msg in self.quorum["problems"] + self.quorum["notes"]:
            warnings.warn(f"RunGuard/TorchFT: {msg}", stacklevel=2)
        self.guard, self.manager, self.optimizer, self.cfg = guard, manager, optimizer, config
        self.model = model if model is not None else guard.model
        if self.model is None:
            raise TorchFTIntegrationError("pass the model whose state a heal transfers")
        self.scheduler = scheduler
        self.enforce = guard.cfg.mode == "enforce"
        # RunGuard's step numbers go on from the log: a restored process continues from the
        # restored step (the rollback check compares by step), a restarted one after the last
        self.attempt = int(guard._step) if guard._step >= 0 else self._last_logged_step()
        self.committed: bool | None = None
        self._in_step = False
        self._healed_this_step = False
        self._deferred: list[BaseException] = []
        pending = self._pending_restart()
        self.coord = RecoveryCoordinator(guard, manager, config,
                                         initial=S.RECOVERY_REQUESTED if pending else S.HEALTHY)
        self.heal = HealState(self)
        if not pending:      # a fresh group can serve TorchFT's initial sync; a group waiting for a heal cannot
            self.heal.manifest = initial_manifest(guard, config.group_id, self._torchft_step(), scheduler)
        if register_state:
            manager.register_state_dict_fn(config.state_key, self.heal.load, self.heal.state)
        guard._write("torchft_header", None, {"group_id": config.group_id, "config": config.to_dict(),
                                              "torchft": _torchft_info(), "mode": guard.cfg.mode,
                                              "initial_state": self.coord.state.value,
                                              "quorum_check": self.quorum,
                                              "pending_restart": pending})

    # -- helpers ------------------------------------------------------------------------------
    def _last_logged_step(self) -> int:
        last = 0
        g = self.guard
        if g.audit is not None and g.audit.seq > 0:
            from ...audit import read
            for r in read(g.audit_path):
                if isinstance(r.get("step"), int):
                    last = max(last, r["step"])
        return int(g._gather_obj(last)[0])

    def _pending_restart(self) -> list[int]:
        """Restart incidents the previous process of this group logged and did not resolve:
        it left to be healed, so this process waits for a heal."""
        acts = getattr(self.guard, "_pending_actions", {})
        return [i for i in self.guard._pending_from_log if acts.get(i) == "restart"]

    def _torchft_step(self) -> int | None:
        try:
            return int(self.manager.current_step())
        except Exception:  # noqa: BLE001
            return None

    def _device(self):
        for g in self.optimizer.param_groups:
            for p in g["params"]:
                if p.grad is not None:
                    return p.grad.device
        return next((p.device for g in self.optimizer.param_groups for p in g["params"]), torch.device("cpu"))

    def _report(self, err: BaseException) -> None:
        """`Manager.report_error`, deferred to just before the vote when called outside
        `step()` (a sync-quorum heal runs in `start_quorum()`, and an errored Manager would
        skip this step's collectives, which its peers are waiting for)."""
        if self._in_step:
            self.manager.report_error(err)
        else:
            self._deferred.append(err)

    def _halt(self, reason: str, decision=None):
        self.coord.transition(S.MANUAL_INTERVENTION, reason, self.attempt, self._torchft_step())
        self.coord.record(Event("halt", self.attempt, self._torchft_step(), data={"reason": reason}))
        self.guard._flush()
        raise TorchFTHalt(reason, self.coord.state.value, decision)

    def _torchft_failure(self, exc: BaseException, where: str):
        """A TorchFT call raised (a quorum or vote timeout, too many failed commits): record
        it, then leave for the supervisor (exit_on_restart) or halt for an operator."""
        rep = self.guard.record_failure(exc)
        self.coord.record(Event("torchft_error", self.attempt, self._torchft_step(), key=where,
                                data={"where": where, "error": f"{type(exc).__name__}: {exc}"[:500]}))
        if self.enforce and self.cfg.exit_on_restart:
            self.coord.record(Event("exit", self.attempt, self._torchft_step(), data={"why": where}))
            self.guard.exit_for_restart(report=rep)
        self._halt(f"TorchFT raised in {where}: {type(exc).__name__}")

    @property
    def state(self) -> RecoveryState:
        return self.coord.state

    # -- the training-loop API ------------------------------------------------------------------
    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.coord.state in HALTED:
            raise TorchFTHalt("halted earlier; an operator must restart the job", self.coord.state.value)
        self._healed_this_step = False
        try:
            self.manager.start_quorum()
        except Exception as e:  # noqa: BLE001
            self._torchft_failure(e, "start_quorum")
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> bool:
        """The optimizer transaction (module docstring). Returns whether this step committed."""
        self.attempt += 1
        a, ts = self.attempt, self._torchft_step()
        self._in_step = True
        try:
            try:
                probs = precommit_problems(self.guard, self.optimizer, self.cfg.check_grads)
            except Exception as e:  # noqa: BLE001 - a check that cannot run fails closed
                probs = [f"pre-commit check raised {type(e).__name__}: {e}"]
            act = self.enforce and self.cfg.veto
            veto_local = bool(probs) and act
            halt_local = self.coord.halt_requested is not None
            veto_any, halt_any, exchanged = veto_local, halt_local, None
            if self.cfg.coordinate:
                exchanged = self.coord.exchange(veto_local, halt_local, self._device())
                if exchanged is None:         # TorchFT reported the failure; this group will not commit
                    self.coord.record(Event("exchange_failed", a, ts))
                    veto_any = True
                else:
                    veto_any, halt_any = veto_local or exchanged[0], halt_local or exchanged[1]
            if probs:
                self.coord.record(Event("precommit", a, ts, data={"problems": probs, "acted": act}))
            for err in self._deferred:
                self.manager.report_error(err)
            self._deferred = []
            if self.coord.state in (S.RECOVERY_REQUESTED, S.RECOVERING):
                # this group left to be replaced by a peer's state (or a heal was refused): it must not
                # commit on its own state. Local only: the other groups go on. Under async quorum the
                # heal is applied inside should_commit(), after this, so it costs one more heal.
                self.coord.waiting += 1
                n = self.cfg.replica_groups
                try:
                    part = int(self.manager.num_participants())
                except Exception:  # noqa: BLE001
                    part = None
                # a group being healed does not count as a participant during the heal step itself, so
                # only a wait that goes on (no heal in 3 steps) inside a minority quorum is a split
                if n and part is not None and part <= n // 2 and self.coord.waiting >= 3 and \
                        not self.coord.minority_seen:
                    self.coord.minority_seen = True
                    self.coord.record(Event("minority_quorum", a, ts, key="waiting", data={
                        "participants": part, "replica_groups": n,
                        "why": "waiting to be healed inside a quorum of a minority of the groups: a split; "
                               "no peer can heal it there (see the quorum check in the header)"}))
                if self.coord.waiting > self.cfg.heal_wait_steps:
                    self._halt(f"waited {self.coord.waiting - 1} steps for a peer to heal this group; none did"
                               + (" (it was in a minority quorum: a split)" if n and part is not None and part <= n // 2
                                  else ""))
                self.manager.report_error(RunGuardVeto("waiting to be healed by a peer"))
                self.coord.record(Event("veto", a, ts, data={"reason": "waiting to be healed by a peer",
                                                             "local": True, "any": False, "halt": False,
                                                             "problems": []}))
            else:
                self.coord.waiting = 0
            if veto_any or halt_any:
                why = "halt requested by a replica group" if halt_any else \
                    "RunGuard pre-commit check failed" + (" in this group" if veto_local else " in another group")
                self.manager.report_error(RunGuardVeto(why, probs))
                self.coord.record(Event("veto", a, ts, data={"reason": why, "local": veto_local, "any": veto_any,
                                                             "halt": halt_any, "problems": probs}))
            try:
                committed = bool(self.manager.should_commit())
            except Exception as e:  # noqa: BLE001 - TimeoutError, or RuntimeError after max_retries
                self.committed = False
                self._torchft_failure(e, "should_commit")
            self.committed = committed
            if committed:
                self.optimizer.step()         # RunGuard's hooks see the update
                self.coord.commit_failures = 0
            else:
                self.coord.commit_failures += 1
                err = None
                try:
                    err = self.manager.errored()
                except Exception:  # noqa: BLE001
                    pass
                self.coord.record(Event("commit_failed", a, ts, data={
                    "vetoed": bool(veto_any or halt_any), "consecutive": self.coord.commit_failures,
                    "errored": None if err is None else str(getattr(err, "original_exception", err))[:300]}))
            if halt_any and self.coord.halt_requested is None:
                self.coord.halt_requested = "another replica group asked every group to halt"
            self._halt_now = bool(halt_any)
            return committed
        finally:
            self._in_step = False

    def after_step(self, loss, grad_norm=None):
        """RunGuard's step: the checks after the update, the decision, and what the
        integration does about it. Returns RunGuard's `Decision`. In this mode act on the
        exceptions raised here (`TorchFTHalt`), not on `decision.halt`: a job-wide halt takes
        effect one step later, on every group together."""
        a, ts = self.attempt, self._torchft_step()
        d = self.guard.step(loss, step=a, grad_norm=grad_norm)
        coord = self.coord
        if getattr(self, "_halt_now", False):
            self._halt_now = False
            self._halt(coord.halt_requested or "halt coordinated across replica groups", d)
        if self.committed:
            self.heal.manifest = build_manifest(self.guard, self.cfg.group_id, ts, a, self.scheduler)
        # recovery progress after a heal
        if coord.state == S.VERIFYING and self.committed and d.action in ("continue", "watch"):
            # the update ran on the healed state and passed the in-step checks
            coord.transition(S.RESUMED, "first committed update on the healed state passed RunGuard's checks", a, ts)
        elif coord.state == S.RESUMED and self.committed and d.action == "continue":
            coord.clean_since_heal += 1
            if coord.clean_since_heal >= self.cfg.resumed_after_clean_steps:
                coord.transition(S.HEALTHY, f"{coord.clean_since_heal} clean committed steps since the heal", a, ts)
        # RunGuard's decision
        if d.action in ("rollback", "restart", "stop"):
            if coord.state not in {S.INCIDENT_CONFIRMED, S.RECOVERY_REQUESTED, S.RECOVERING} | HALTED:
                coord.transition(S.INCIDENT_CONFIRMED, f"RunGuard decided {d.action}: {d.reason}", a, ts)
            coord.record(Event("decision", a, ts, key=f"{d.incident}:{d.action}", data=d.to_dict()))
            if d.enforced:
                if d.action in JOB_WIDE:
                    # every group must stop at the same committed step: ask them all, at the next exchange
                    if coord.halt_requested is None:
                        coord.halt_requested = f"group {self.cfg.group_id}: RunGuard decided {d.action} ({d.reason})"
                    if not self.cfg.coordinate:
                        self._halt(coord.halt_requested, d)
                else:  # restart: this replica's state is corrupt; a peer's is not
                    coord.transition(S.RECOVERY_REQUESTED, "this replica must be replaced by a peer's state", a, ts)
                    if self.cfg.exit_on_restart:
                        self.coord.record(Event("exit", a, ts, data={"why": "restart", "incident": d.incident}))
                        self.guard.exit_for_restart(report={"decision": d.to_dict(), "group_id": self.cfg.group_id})
                    self._halt("RunGuard decided restart; automated exit is off (TorchFTConfig.exit_on_restart)", d)
        elif d.action == "watch" and coord.state == S.HEALTHY:
            coord.transition(S.SUSPECTED, d.reason, a, ts)
        elif d.action == "continue" and coord.state in (S.SUSPECTED, S.INCIDENT_CONFIRMED) and \
                self.guard.monitor.open is None and coord.commit_failures < self.cfg.suspect_after_commit_failures:
            coord.transition(S.HEALTHY, "no open incident", a, ts)
        if coord.commit_failures >= self.cfg.suspect_after_commit_failures and coord.state == S.HEALTHY:
            coord.transition(S.SUSPECTED, f"{coord.commit_failures} commits in a row failed", a, ts)
        return d

    # -- durable checkpoints --------------------------------------------------------------------
    def capture(self, path, **kw) -> dict:
        """`RunGuard.capture()` for a durable checkpoint, with TorchFT's own state (step,
        batches committed) and this loop's attempt counter in `extra["torchft"]`. Only after a
        committed step, in a running state: a checkpoint must hold a state every group agrees on."""
        if not self.committed:
            raise TorchFTIntegrationError("checkpoint only right after a committed step")
        if self.coord.state not in (S.HEALTHY, S.SUSPECTED, S.RESUMED):
            raise TorchFTIntegrationError(f"no checkpoint in state {self.coord.state.value}")
        extra = dict(kw.pop("extra", None) or {})
        extra["torchft"] = {"manager": self.manager.state_dict(), "attempt": self.attempt,
                            "group_id": self.cfg.group_id}
        return self.guard.capture(self.attempt, path, model=kw.pop("model", self.model),
                                  optimizer=kw.pop("optimizer", self.optimizer),
                                  scheduler=kw.pop("scheduler", self.scheduler), extra=extra, **kw)

    def restore_manager(self, payload: dict) -> None:
        """After a job-wide restore from a durable checkpoint (`RunGuard.load_checkpoint` +
        `restore` on every group): put TorchFT's step and batches-committed back too."""
        st = ((payload.get("extra") or {}).get("torchft") or {})
        if "manager" not in st:
            raise TorchFTIntegrationError("this checkpoint carries no TorchFT state (not saved by TorchFTGuard.capture)")
        self.manager.load_state_dict(st["manager"])
        self.attempt = int(st.get("attempt", self.attempt))

    def close(self, report: bool = True):
        self.guard._write("torchft_close", self.attempt, {"group_id": self.cfg.group_id, "state": self.coord.state.value,
                                                          "history": self.coord.history[-50:]})
        return self.guard.close(report)
