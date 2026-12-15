"""Configuration of the TorchFT integration (mode C: RunGuard and TorchFT combined).

Mode A is RunGuard alone (`RunGuard(...)`, unchanged); mode B is TorchFT alone (no RunGuard
object). Mode C is opt-in: build a `TorchFTGuard` around a RunGuard and a TorchFT Manager.
What RunGuard *does* follows its own mode: in shadow mode it checks, records and recommends,
and never vetoes a commit, never exits and never halts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TorchFTConfig:
    # A stable id for this replica group, e.g. REPLICA_GROUP_ID. Not the Manager's replica_id:
    # TorchFT appends a fresh uuid to that on every process start.
    group_id: str
    # enforce mode: run the pre-commit checks (state unchanged since the last committed step,
    # finite gradients) and veto the commit when one fails
    veto: bool = True
    # exchange veto and halt flags with every replica group, each step, through the Manager's
    # allreduce (one 2-element tensor): a veto or a halt then applies to every group, never one
    coordinate: bool = True
    # enforce mode: when RunGuard decides `restart` (this replica's state is corrupt), leave the
    # job with exit code 75 so that the supervisor restarts this group and TorchFT heals it from
    # a peer. Off (the default): halt for an operator. Automated recovery is never implicit.
    exit_on_restart: bool = False
    # verify a heal (a peer's state received through TorchFT) before this replica commits on it
    verify_heals: bool = True
    # check the averaged gradients for non-finite values before the commit
    check_grads: bool = True
    # the key RunGuard registers with Manager.register_state_dict_fn (model, optimizer,
    # scheduler and RunGuard's manifest travel together under it, so they load together)
    state_key: str = "runguard_state"
    # consecutive failed commits before the group counts as SUSPECTED
    suspect_after_commit_failures: int = 3
    # failed heal verifications in a row before the group stops for an operator (FAILED)
    max_heal_failures: int = 3
    # clean committed steps after a heal before RESUMED becomes HEALTHY
    resumed_after_clean_steps: int = 10
    # steps a group that left to be healed waits for a peer's state before it halts
    heal_wait_steps: int = 50
    # The quorum check. TorchFT forms a quorum from at least the lighthouse's --min_replicas
    # groups. If that is less than a majority of the job's groups, a minority (one restarted
    # group, typically) can form a quorum of its own: a split, so it is not healed, and with
    # Manager(min_replica_size=1) it could train alone on fresh weights. Give both numbers and
    # RunGuard checks them at start-up (it cannot read the lighthouse's setting itself).
    replica_groups: int | None = None
    lighthouse_min_replicas: int | None = None
    # refuse to start when the quorum check fails or cannot be made (default: warn and record)
    require_safe_quorum: bool = False

    def __post_init__(self):
        if not str(self.group_id):
            raise ValueError("TorchFTConfig.group_id must be a stable, non-empty replica-group id")
        for k in ("suspect_after_commit_failures", "max_heal_failures", "resumed_after_clean_steps", "heal_wait_steps"):
            if int(getattr(self, k)) < 1:
                raise ValueError(f"TorchFTConfig.{k} must be at least 1")
        for k in ("replica_groups", "lighthouse_min_replicas"):
            if getattr(self, k) is not None and int(getattr(self, k)) < 1:
                raise ValueError(f"TorchFTConfig.{k} must be at least 1")

    def to_dict(self) -> dict:
        return asdict(self)
