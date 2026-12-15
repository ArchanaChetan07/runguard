"""What produced a result: source version, environment, hardware, command, data.

Every experiment in examples/ writes `provenance()` into its JSON output, so a
number in results/ can be traced to the exact source that produced it:

  source.commit         git commit of the checkout (None outside git, or when git could not
                        run: source.git_error then says why)
  source.trees          git tree id of src/, examples/, scripts/, tests/,
                        pyproject.toml at that commit
  source.dirty          tracked files modified relative to the commit
  source.content_sha256 SHA-256 over every source file actually on disk (LF line
                        endings, so a Windows and a Linux checkout of one commit agree);
                        `python scripts/check_provenance.py` recomputes it

Paths are reported relative to the repository (`<repo>/...`) or the home
directory (`~/...`), never as absolute paths.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKED = ("src", "examples", "scripts", "tests", "pyproject.toml")
SOURCE_SUFFIXES = {".py", ".json", ".toml", ".sh", ".ps1", ".cfg", ".txt", ".npz"}
DEFAULT_CORPUS = ROOT / "data" / "enwik8"
STARTED = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean_path(s) -> str:
    """A path or command-line argument without the user's absolute paths."""
    s = str(s)
    for base, name in ((ROOT, "<repo>"), (Path.home(), "~")):
        for form in {str(base), str(base).replace("\\", "/"), base.as_posix()}:
            s = s.replace(form, name)
    return s


GIT_ERRORS: list[str] = []      # why a git query failed, recorded in source()["git_error"]


def _git(*args) -> str | None:
    """Run git in the checkout. stdin is never inherited: a run can outlive the terminal that started
    it, and on Windows a process whose stdin handle has gone stale cannot start another process."""
    try:
        r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=30,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        GIT_ERRORS.append(f"git {args[0]}: {type(e).__name__}: {e}")
        return None
    if r.returncode != 0:
        GIT_ERRORS.append(f"git {args[0]}: exit {r.returncode}: {r.stderr.strip()[:200]}")
        return None
    return r.stdout.strip()


def source_files() -> list[Path]:
    out = []
    for t in TRACKED:
        p = ROOT / t
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            out += [f for f in p.rglob("*") if f.is_file() and f.suffix in SOURCE_SUFFIXES
                    and "__pycache__" not in f.parts and not any(x.endswith(".egg-info") for x in f.parts)]
    return sorted(out, key=lambda f: f.relative_to(ROOT).as_posix())


def content_sha256() -> str:
    """SHA-256 over (relative path, SHA-256 of the file with LF line endings) of every source file."""
    h = hashlib.sha256()
    for f in source_files():
        body = f.read_bytes().replace(b"\r\n", b"\n")
        h.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + hashlib.sha256(body).hexdigest().encode() + b"\n")
    return h.hexdigest()


def source() -> dict:
    commit = _git("rev-parse", "HEAD")
    out = {"commit": commit, "trees": None, "dirty": None, "content_sha256": content_sha256()}
    if commit:
        out["trees"] = {t: _git("rev-parse", f"HEAD:{t}") for t in TRACKED}
        # Python's bytecode caches are not source (content_sha256 skips them too); without
        # PYTHONDONTWRITEBYTECODE, importing this module creates one and the checkout looked modified
        st = _git("status", "--porcelain", "--untracked-files=normal", "--", *TRACKED,
                  ":(exclude,glob)**/__pycache__/**", ":(exclude,glob)**/*.pyc")
        out["dirty"] = None if st is None else bool(st)
        out["describe"] = _git("describe", "--tags", "--always", "--dirty")
    else:
        out["git_error"] = GIT_ERRORS[-1] if GIT_ERRORS else "not a git checkout"
    return out


def environment() -> dict:
    import numpy
    import torch
    env = {"python": sys.version.split()[0], "os": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor() or None, "cpu_count": os.cpu_count(),
           "torch": torch.__version__, "numpy": numpy.__version__, "torch_cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
           "torch_threads": torch.get_num_threads(),
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    ds = sys.modules.get("deepspeed")
    if ds is not None:
        env["deepspeed"] = getattr(ds, "__version__", None)
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        env["gpu_driver"] = nvidia_smi("driver_version")
    return env


def nvidia_smi(*fields) -> str | None:
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def provenance(**extra) -> dict:
    return {"source": source(), "environment": environment(), "started_utc": STARTED,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": [clean_path(Path(sys.argv[0]).as_posix())] + [clean_path(x) for x in sys.argv[1:]], **extra}


def load_corpus(path: str | None = None, max_bytes: int = 40_000_000):
    """The first `max_bytes` of a byte corpus, as a uint8 tensor, plus what was
    read (name, bytes, SHA-256 of exactly those bytes). Default: enwik8
    (`python examples/get_corpus.py` downloads it)."""
    import torch
    p = Path(path) if path else DEFAULT_CORPUS
    if not p.exists():
        raise SystemExit(f"corpus {clean_path(p)} not found: run `python examples/get_corpus.py` (enwik8, "
                         f"a 36 MB download) or pass --corpus FILE")
    raw = p.read_bytes()[:max_bytes]
    info = {"name": p.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8), info
