"""TorchFT is optional. Nothing in this package imports it at module load, so
`import runguard` and `import runguard.integrations.torchft` work without it (and on
Windows and macOS, for which TorchFT publishes no wheels)."""

from __future__ import annotations

import importlib
import importlib.metadata as md

from .exceptions import TorchFTUnavailable

# Tested with (docs/torchft_integration.md, "Supported configurations"). Other versions are not
# refused, but `check_versions()` says so.
TESTED = {"torchft-nightly": ("2026.12.11",), "torchft": ()}
MIN_TORCH = (2, 7)


def torchft_version() -> tuple[str, str] | None:
    """(distribution, version) of the installed TorchFT, or None."""
    for dist in ("torchft", "torchft-nightly"):
        try:
            return dist, md.version(dist)
        except md.PackageNotFoundError:
            continue
    return None


def require_torchft():
    """Import and return the `torchft` module, or raise `TorchFTUnavailable` with how to get it."""
    try:
        return importlib.import_module("torchft")
    except ImportError as e:
        raise TorchFTUnavailable(
            "TorchFT is not installed. It is optional and Linux-only: "
            "pip install 'runguard-train[torchft]' (see docs/torchft_integration.md)") from e


def check_versions() -> list[str]:
    """Warnings about the installed TorchFT and torch (empty if none). Not raised: the
    integration takes a Manager you built, and works with any that has the API it uses."""
    import torch

    out = []
    tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if tv < MIN_TORCH:
        out.append(f"torch {torch.__version__}: TorchFT needs torch >= {MIN_TORCH[0]}.{MIN_TORCH[1]}")
    got = torchft_version()
    if got is None:
        out.append("TorchFT is not installed")
        return out
    dist, ver = got
    if ver not in TESTED.get(dist, ()):
        out.append(f"{dist} {ver} has not been tested with RunGuard (tested: "
                   + ", ".join(f"{d} {v}" for d, vs in TESTED.items() for v in vs) + ")")
    if dist == "torchft" and ver.startswith("0.3.1"):
        out.append("torchft 0.3.1 unpickles heal payloads with weights_only=False over unauthenticated HTTP: "
                   "run it only on a trusted network")
    return out
