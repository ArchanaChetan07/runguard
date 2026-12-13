"""RunGuard: detect, diagnose and recover failing training runs."""

__version__ = "0.1.1"

from .config import Config, PolicyConfig  # noqa: E402
from .guard import EXIT_RESTART, CheckpointError, RestoreError, RunGuard, RunGuardHalt  # noqa: E402
from .policy import Decision  # noqa: E402

__all__ = ["Config", "PolicyConfig", "RunGuard", "RunGuardHalt", "Decision", "CheckpointError", "RestoreError",
           "EXIT_RESTART", "__version__"]
