"""Errors of the TorchFT integration."""

from __future__ import annotations


class TorchFTUnavailable(ImportError):
    """TorchFT is not installed (it is optional, and published for Linux x86_64 / aarch64 only)."""


class TorchFTIntegrationError(RuntimeError):
    """The integration was set up in a way it cannot run safely (raised at construction)."""


class RunGuardVeto(RuntimeError):
    """Passed to `Manager.report_error()`: RunGuard vetoed this step's commit. Every rank of
    the replica group then votes not to commit; with coordination on, every group does."""

    def __init__(self, reason: str, problems: list[str] | None = None):
        super().__init__(reason + ("" if not problems else ": " + "; ".join(problems[:5])))
        self.reason, self.problems = reason, list(problems or [])


class HealVerificationError(RuntimeError):
    """Passed to `Manager.report_error()`: a peer's state received in a heal failed RunGuard's
    checks. The step does not commit and the replica stays behind, to be healed again."""

    def __init__(self, problems: list[str]):
        super().__init__("heal refused: " + "; ".join(problems[:5]))
        self.problems = list(problems)


class TorchFTHalt(RuntimeError):
    """Training must stop here for an operator (manual recovery). Raised on every replica
    group together when a halt was coordinated, or on one group when it cannot recover by
    itself and automated recovery is not enabled. `state` is the recovery state, `decision`
    RunGuard's decision that led here (if any)."""

    def __init__(self, reason: str, state: str, decision=None):
        super().__init__(f"{reason} (state {state})")
        self.reason, self.state, self.decision = reason, state, decision
