"""The recovery state machine of one replica group, event de-duplication, and the per-step
exchange that makes a veto or a halt apply to every replica group.

TorchFT's commit vote is local to a replica group: `report_error()` in group A does not stop
group B from committing (manager.py, "Different replica groups may return different
values"). The exchange carries RunGuard's flags as data, through the Manager's own
`allreduce`, so that every group sees the same flags in the same step and acts alike.
"""

from __future__ import annotations

import torch

from .events import HALTED, Event, RecoveryState, allowed

S = RecoveryState


class RecoveryCoordinator:
    def __init__(self, guard, manager, config, initial: RecoveryState = S.HEALTHY):
        self.guard, self.manager, self.cfg = guard, manager, config
        self.state = initial
        self.history: list[dict] = []
        self._seen: set = set()
        self.halt_requested: str | None = None   # why this group asks every group to halt
        self.commit_failures = 0                 # consecutive
        self.heal_failures = 0                   # consecutive failed heal verifications
        self.clean_since_heal = 0
        self.waiting = 0                         # steps spent waiting for a heal
        self.minority_seen = False               # a split was recorded

    # -- audit -------------------------------------------------------------------------
    def record(self, ev: Event) -> bool:
        """Write an event once. A repeated event (same kind, attempt and key: a duplicated
        or re-delivered callback) is not written again; returns False for it."""
        if ev.id in self._seen:
            return False
        self._seen.add(ev.id)
        if len(self._seen) > 10_000:             # keep the set bounded on long runs
            self._seen = {i for i in self._seen if i[1] >= ev.attempt - 100}
        self.guard._write("torchft_event", ev.attempt, ev.to_dict() | {"group_id": self.cfg.group_id,
                                                                       "state": self.state.value})
        return True

    def transition(self, to: RecoveryState, reason: str, attempt: int, torchft_step: int | None = None) -> bool:
        """Move to `to`. A transition the state machine does not allow is not made: the group
        goes to MANUAL_INTERVENTION instead (fail closed) and False is returned."""
        frm = self.state
        if frm == to:
            return True
        ok = allowed(frm, to)
        if not ok:
            reason = f"refused transition {frm.value} -> {to.value} ({reason})"
            to = S.MANUAL_INTERVENTION if frm != S.MANUAL_INTERVENTION else frm
            if frm == to:
                return False
        self.state = to
        rec = {"from": frm.value, "to": to.value, "reason": reason, "torchft_step": torchft_step,
               "group_id": self.cfg.group_id}
        self.history.append(rec | {"attempt": attempt})
        self.guard._write("torchft_state", attempt, rec)
        return ok

    @property
    def halted(self) -> bool:
        return self.state in HALTED

    # -- the cross-group exchange ------------------------------------------------------
    def exchange(self, veto: bool, halt: bool, device) -> tuple[bool, bool] | None:
        """Every replica group contributes [veto, halt]; returns whether any group set each.
        Uses `Manager.allreduce` (an average over the participating groups, so a result
        above 0 means at least one group set the flag). Returns None if the exchange
        failed: TorchFT has then reported the error and this group will not commit."""
        t = torch.tensor([float(veto), float(halt)], dtype=torch.float32, device=device)
        try:
            work = self.manager.allreduce(t)
            ok = work.wait()
        except Exception:  # noqa: BLE001 - a failed exchange must never let the step commit
            return None
        if ok is False:
            return None
        v = t.detach().cpu().tolist()
        return v[0] > 0, v[1] > 0
