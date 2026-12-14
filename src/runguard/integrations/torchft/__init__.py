"""RunGuard + TorchFT (optional; Linux). See `TorchFTGuard` and docs/torchft_integration.md.

Importing this package does not import TorchFT."""

from ._compat import check_versions, require_torchft, torchft_version
from .adapter import TorchFTGuard
from .config import TorchFTConfig
from .events import TRANSITIONS, Event, RecoveryState
from .exceptions import (HealVerificationError, RunGuardVeto, TorchFTHalt, TorchFTIntegrationError,
                         TorchFTUnavailable)

__all__ = ["TorchFTGuard", "TorchFTConfig", "RecoveryState", "TRANSITIONS", "Event", "TorchFTHalt",
           "TorchFTIntegrationError", "TorchFTUnavailable", "RunGuardVeto", "HealVerificationError",
           "check_versions", "require_torchft", "torchft_version"]
