"""The state-dict functions RunGuard registers with TorchFT's Manager.

Model, optimizer, scheduler and RunGuard's manifest travel under one key, so they are loaded
together and checked together; register nothing else for them. `state()` runs on TorchFT's
quorum thread on the sending replica: it touches no RunGuard object, only the manifest the
main thread cached after the last committed step. `load()` runs on the main thread of the
receiving replica, inside `should_commit()` (async quorum) or `start_quorum()` (sync
quorum); it never raises: a failure is reported to TorchFT, so the step does not commit.
"""

from __future__ import annotations

from .events import Event, RecoveryState
from .exceptions import HealVerificationError
from .state_validator import loaded_problems, manifest_problems, payload_digest

S = RecoveryState
# what a heal does not make equal: stated in every heal record and in the report
TRAJECTORY = [
    "the parameters, optimizer and scheduler state are the peer's at its step; this replica's own updates "
    "since its last committed step are discarded",
    "RNG state is per replica and was not transferred: this replica's random numbers (dropout, sampling) "
    "from here differ from what an uninterrupted run would have drawn",
    "data-loader position is per replica and was not transferred: this replica's batches from here are not "
    "the ones an uninterrupted run would have seen (TorchFT's DistributedSampler is lossy on rejoin)",
    "no rollback check follows: there is no reference run to compare the losses with",
]
NOT_TRANSFERRED = {"rng": "not transferred: per replica by design", "data": "not transferred: per replica by design",
                   "scaler": "not transferred (AMP is out of scope with TorchFT)"}


class HealState:
    def __init__(self, adapter):
        self.a = adapter
        self.manifest: dict | None = None      # replaced whole by the main thread; read by the quorum thread
        self._done: dict = {}                  # (torchft_step, source group, payload sha) -> verified

    # -- sender, quorum thread -------------------------------------------------------------
    def state(self) -> dict:
        a = self.a
        sd = {"model": a.model.state_dict(), "optimizer": a.optimizer.state_dict()}
        if a.scheduler is not None:
            sd["scheduler"] = a.scheduler.state_dict()
        man = self.manifest
        sd["manifest"] = None if man is None else dict(man, payload_sha256=payload_digest(sd))
        return sd

    # -- receiver, main thread ---------------------------------------------------------------
    def load(self, sd: dict) -> None:
        a = self.a
        try:
            self._load(sd)
        except Exception as e:  # noqa: BLE001 - never raise into TorchFT; refuse the heal instead
            import traceback
            tb = traceback.format_exc(limit=8)
            try:
                a.coord.record(Event("heal_error", a.attempt, a._torchft_step(), key=type(e).__name__,
                                     data={"error": f"{type(e).__name__}: {e}"[:500], "traceback": tb[-2000:]}))
            except Exception:  # noqa: BLE001
                pass
            a._report(HealVerificationError([f"heal handling raised {type(e).__name__}: {e}"]))

    def _load(self, sd: dict) -> None:
        a = self.a
        coord, guard = a.coord, a.guard
        man = sd.get("manifest") if isinstance(sd, dict) else None
        step = a._torchft_step()
        received = payload_digest(sd) if isinstance(sd, dict) else None
        key = (step, (man or {}).get("group_id"), received)
        if self._done.get(key):                  # the same heal delivered again: already verified
            coord.record(Event("heal_duplicate", a.attempt, step, key=str(key[1]), data={"payload_sha256": received}))
            return
        coord.transition(S.RECOVERING, f"receiving state from group {(man or {}).get('group_id')}", a.attempt, step)
        probs = manifest_problems(man, received, step) if a.cfg.verify_heals else []
        comps = {}
        if not probs or not a.cfg.verify_heals:
            for name, obj in (("model", a.model), ("optimizer", a.optimizer), ("scheduler", a.scheduler)):
                if obj is None:
                    continue
                if name not in sd:
                    probs.append(f"{name}: the peer sent none")
                    comps[name] = "NOT restored: not sent"
                    continue
                try:
                    obj.load_state_dict(sd[name])
                    comps[name] = "loaded"
                except Exception as e:  # noqa: BLE001
                    probs.append(f"{name}: load_state_dict raised {type(e).__name__}: {e}")
                    comps[name] = "NOT restored: load failed"
            coord.transition(S.VERIFYING, "state loaded; checking it", a.attempt, step)
            if a.cfg.verify_heals and not probs:
                probs += loaded_problems(guard, man, a.scheduler)
                if not probs:
                    comps = {k: "match" for k in comps}
        comps |= NOT_TRANSFERRED
        verified = not probs
        src = None if man is None else {k: man.get(k) for k in ("group_id", "torchft_step", "attempt", "runguard")}
        guard.on_heal(a.attempt, verified=verified, source=src, problems=probs, components=comps,
                      trajectory=TRAJECTORY if verified else [])
        coord.record(Event("heal" if verified else "heal_rejected", a.attempt, step, key=str(key[1]),
                           data={"source": src, "problems": probs, "components": comps, "payload_sha256": received}))
        if verified:
            self._done[key] = True
            coord.heal_failures = 0
            coord.clean_since_heal = 0
            a._healed_this_step = True
            return
        coord.heal_failures += 1
        a._report(HealVerificationError(probs))
        if coord.heal_failures >= a.cfg.max_heal_failures:
            coord.transition(S.FAILED, f"{coord.heal_failures} heals in a row failed verification", a.attempt, step)
        else:
            coord.transition(S.RECOVERING, "heal refused; TorchFT heals this group again at the next quorum",
                             a.attempt, step)
