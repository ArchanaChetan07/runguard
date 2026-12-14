"""Tamper-evident audit log, and replay of the decisions it records.

One JSON object per line. Each record carries the SHA-256 of the previous
record, and its own hash covers its content plus that link:

    hash_i = sha256(canonical({seq, time, kind, step, data, prev = hash_{i-1}}))

so editing, inserting, dropping or reordering any record breaks every later
hash (`verify`). The head hash summarizes the whole log; record it elsewhere
(a ticket, the checkpoint metadata) to pin the log's content.

The log holds every input the decision policy saw (`telemetry` batches,
`checkpoint` and `resume` events, `restore` of a saved monitor) and every
decision it made (`decision`, `incident`). `replay` re-runs the policy on the
logged inputs and checks it reaches the same decisions: the report's
recommendations can be re-derived by anyone holding the log.

Record kinds: header, telemetry, decision, incident, checkpoint, resume,
restore, note, close.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import threading
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

GENESIS = "0" * 64


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    raise TypeError(f"not JSON serializable: {type(o)}")


def canonical(obj) -> bytes:
    """Deterministic JSON: sorted keys, no whitespace, floats by repr (NaN / Infinity kept)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default, allow_nan=True).encode()


def record_hash(rec: dict) -> str:
    return hashlib.sha256(canonical({k: v for k, v in rec.items() if k != "hash"})).hexdigest()


@dataclass
class VerifyResult:
    ok: bool
    records: int
    head: str
    error: str = ""
    line: int | None = None


def open_log(path):
    """Open an audit log for reading. A published or archived log may be gzipped (`.jsonl.gz`); its
    records, and so its hash chain, are the same once decompressed."""
    if str(path).endswith(".gz"):
        import gzip
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def sibling(path, suffix: str) -> Path:
    """A file next to the log with another suffix: run.jsonl / run.jsonl.gz -> run<suffix>."""
    p = Path(path)
    if p.suffix == ".gz":
        p = p.with_suffix("")
    return p.with_suffix(suffix)


def read(path) -> list[dict]:
    with open_log(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_step(records: list[dict]) -> int | None:
    """The training step the log has reached: that of its newest record with a
    step (decisions are logged only when they change; telemetry, heartbeats
    and the close record keep moving). After a rollback this is the restored
    run's position, not the highest step ever seen."""
    for r in reversed(records):
        if isinstance(r.get("step"), int):
            return r["step"]
    return None


def verify(path) -> VerifyResult:
    prev, n = GENESIS, 0
    try:
        with open_log(path) as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    return VerifyResult(False, n, prev, f"line {i} is not valid JSON ({e.msg})", i)
                if rec.get("seq") != n:
                    return VerifyResult(False, n, prev, f"line {i}: sequence number {rec.get('seq')}, expected {n}", i)
                if rec.get("prev") != prev:
                    return VerifyResult(False, n, prev, f"line {i}: link to the previous record does not match "
                                                        f"(a record was removed, inserted or reordered)", i)
                if record_hash(rec) != rec.get("hash"):
                    return VerifyResult(False, n, prev, f"line {i}: content does not match its hash (edited)", i)
                prev, n = rec["hash"], n + 1
    except FileNotFoundError:
        return VerifyResult(False, 0, GENESIS, f"{path} not found")
    return VerifyResult(True, n, prev)


def check_anchor(path, seq: int, hash_: str) -> tuple[bool, str]:
    """Is record `seq` of the log the one an anchor recorded? A hash chain alone shows only
    that the log is internally consistent: someone able to rewrite the whole file can
    recompute every hash. An anchor kept elsewhere (each checkpoint stores one; or a head
    hash copied out of the job) pins every record up to `seq`: matching it means none of
    them was changed, removed or reordered since, because each hash covers its predecessor."""
    with open_log(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("seq") == seq:
                if rec.get("hash") == hash_:
                    return True, f"record {seq} matches the anchor: records 0..{seq} are the ones anchored"
                return False, f"record {seq} does not match the anchor: the log was rewritten up to there"
    return False, f"the log has no record {seq}: it was truncated, or the anchor is from another log"


class AuditLog:
    """Append-only writer. Re-opening an existing log verifies it and continues its chain."""

    def __init__(self, path, fsync: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        if self.path.exists() and self.path.stat().st_size > 0:
            v = verify(self.path)
            if not v.ok:
                raise ValueError(f"existing audit log {self.path} fails verification: {v.error}")
            self.seq, self.head = v.records, v.head
        else:
            self.seq, self.head = 0, GENESIS
        self._f = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()   # the liveness thread writes stall reports

    def write(self, kind: str, step: int | None, data: dict) -> dict:
        with self._lock:
            return self._write(kind, step, data)

    def _write(self, kind: str, step: int | None, data: dict) -> dict:
        rec = {"seq": self.seq, "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds"),
               "kind": kind, "step": step, "data": data, "prev": self.head}
        # normalise through JSON once so the hash is of exactly what is stored
        rec = json.loads(canonical(rec))
        rec["hash"] = record_hash(rec)
        self._f.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), allow_nan=True) + "\n")
        self._f.flush()
        if self.fsync:
            os.fsync(self._f.fileno())
        self.seq += 1
        self.head = rec["hash"]
        return rec

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


# -- replay ------------------------------------------------------------------------

def decision_key(d) -> tuple:
    return (d.action, d.incident, d.classification)


@dataclass
class ReplayResult:
    ok: bool
    steps: int
    logged: list = field(default_factory=list)      # (step, action, incident, classification)
    replayed: list = field(default_factory=list)
    first_mismatch: int | None = None
    error: str = ""


def replay(records: list[dict]) -> ReplayResult:
    """Re-run the decision policy on the inputs recorded in an audit log."""
    from .config import Config
    from .policy import Monitor, StepInput

    hdr = next((r for r in records if r["kind"] == "header"), None)
    if hdr is None:
        return ReplayResult(False, 0, error="no header record")
    cfg = Config.from_dict(hdr["data"]["config"])
    mon = Monitor(cfg)
    snapshots: dict = {}
    logged = [(r["step"], r["data"]["action"], r["data"]["incident"], r["data"]["classification"])
              for r in records if r["kind"] == "decision"]
    out, prev, steps = [], None, 0
    seen_header, max_logged = False, 0
    for r in records:
        k, d = r["kind"], r["data"]
        if k == "incident":
            max_logged = max(max_logged, int(d["id"]))
        if k == "header":
            if seen_header:
                # a new process continued the log: its monitor started fresh (until a restore
                # loads a saved one), with incident ids going on from the last logged one
                mon = Monitor(Config.from_dict(d["config"]))
                mon.next_id = int(d.get("first_incident_id", 1))
                prev = None
            seen_header = True
        elif k == "telemetry":
            for s in d["steps"]:
                dec = mon.update(StepInput(**s))
                steps += 1
                key = decision_key(dec)
                if key != prev:
                    out.append((dec.step, *key))
                    prev = key
        elif k == "checkpoint":
            mon.checkpoint(d["record"])
            snapshots[(d["record"]["step"], d["record"]["path"])] = copy.deepcopy(mon)
        elif k == "restore":
            key = (d["checkpoint_step"], d["checkpoint_path"])
            if key not in snapshots:
                return ReplayResult(False, steps, logged, out, error=f"restore of an unknown checkpoint {key}")
            # as load_state_dict(): ids go on from the last incident the log holds
            mon = copy.deepcopy(snapshots[key])
            mon.next_id = max(mon.next_id, max_logged + 1)
            if d.get("reference"):
                mon.set_reference(d["checkpoint_step"], d["checkpoint_path"], d["reference"])
            prev = None
        elif k == "resume":
            mon.resume(int(r["step"]), d.get("record"), d.get("expect_identical", True))
            prev = None
        elif k == "heal":
            if d.get("verified"):
                mon.heal(int(r["step"]), d.get("source"))
            prev = None
        elif k == "checkpoint_file":
            mon.checkpoint_file(d["checkpoint_step"], d["path"], d["file"])
        elif k == "checkpoint_rejected":
            mon.reject_checkpoint(d["checkpoint_step"], d["path"], d["why"])
    ok = out == logged
    first = None
    if not ok:
        first = next((i for i, (a, b) in enumerate(zip(out, logged)) if a != b), min(len(out), len(logged)))
    return ReplayResult(ok, steps, logged, out, first)


def is_finite_number(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
