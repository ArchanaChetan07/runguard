"""Recovery states of one replica group, the transitions allowed between them, and the
events the integration records. Each event and each state change is a hash-chained record
in the group's audit log (`torchft_event`, `torchft_state`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RecoveryState(str, Enum):
    HEALTHY = "HEALTHY"
    SUSPECTED = "SUSPECTED"                    # a detector alarm, or repeated failed commits
    INCIDENT_CONFIRMED = "INCIDENT_CONFIRMED"  # RunGuard decided rollback / restart / stop
    RECOVERY_REQUESTED = "RECOVERY_REQUESTED"  # this group left (or must leave) to be healed
    RECOVERING = "RECOVERING"                  # a peer's state is being received
    VERIFYING = "VERIFYING"                    # received and loaded; RunGuard's checks running
    RESUMED = "RESUMED"                        # verified; training on, watched closely
    FAILED = "FAILED"                          # recovery failed; stops for an operator
    MANUAL_INTERVENTION = "MANUAL_INTERVENTION"  # halted; an operator decides (terminal here)


S = RecoveryState
# a heal can start from any running state: TorchFT heals a group that fell behind on its own
TRANSITIONS: dict[RecoveryState, set[RecoveryState]] = {
    S.HEALTHY: {S.SUSPECTED, S.INCIDENT_CONFIRMED, S.RECOVERING, S.MANUAL_INTERVENTION},
    S.SUSPECTED: {S.HEALTHY, S.INCIDENT_CONFIRMED, S.RECOVERING, S.MANUAL_INTERVENTION},
    # shadow mode: a recommendation only; the incident may close without any action
    S.INCIDENT_CONFIRMED: {S.HEALTHY, S.SUSPECTED, S.RECOVERY_REQUESTED, S.RECOVERING, S.FAILED,
                           S.MANUAL_INTERVENTION},
    S.RECOVERY_REQUESTED: {S.RECOVERING, S.FAILED, S.MANUAL_INTERVENTION},
    S.RECOVERING: {S.VERIFYING, S.FAILED, S.MANUAL_INTERVENTION},
    S.VERIFYING: {S.RESUMED, S.RECOVERING, S.INCIDENT_CONFIRMED, S.FAILED, S.MANUAL_INTERVENTION},
    S.RESUMED: {S.HEALTHY, S.SUSPECTED, S.INCIDENT_CONFIRMED, S.RECOVERING, S.MANUAL_INTERVENTION},
    S.FAILED: {S.MANUAL_INTERVENTION},
    S.MANUAL_INTERVENTION: set(),
}
HALTED = {S.FAILED, S.MANUAL_INTERVENTION}


def allowed(a: RecoveryState, b: RecoveryState) -> bool:
    return a == b or b in TRANSITIONS[a]


@dataclass
class Event:
    """Something the integration saw. `key` identifies it: an event with the same kind,
    attempt and key is the same event (a repeated or duplicated callback) and is recorded
    once."""

    kind: str          # precommit | veto | commit_failed | heal | heal_rejected | exchange_failed |
    #                    torchft_error | decision | exit | halt
    attempt: int       # the loop's attempt counter (RunGuard's step)
    torchft_step: int | None = None
    key: str = ""
    data: dict = field(default_factory=dict)

    @property
    def id(self) -> tuple:
        return (self.kind, self.attempt, self.key)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "attempt": self.attempt, "torchft_step": self.torchft_step, "key": self.key,
                "data": self.data}
