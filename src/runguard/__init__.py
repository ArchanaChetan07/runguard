"""RunGuard: detect, diagnose and recover failing training runs."""

__version__ = "0.1.0"

from .config import Config, PolicyConfig  # noqa: E402
from .guard import RunGuard, RunGuardHalt  # noqa: E402
from .policy import Decision  # noqa: E402

__all__ = ["Config", "PolicyConfig", "RunGuard", "RunGuardHalt", "Decision", "__version__"]
