"""Rank liveness: dead ranks, hung ranks, stalled collectives.

When a rank dies or hangs, the others block inside a collective (DDP's
gradient all-reduce, ZeRO's reduce-scatter, RunGuard's own all-reduce) and
nothing in the training loop runs again until the process group times out.
So the evidence has to be gathered off the training thread:

  heartbeat   every rank's daemon thread publishes a beat counter, its last
              completed step and where the training thread is (its innermost
              Python frames, and whether it is inside a communication call or
              backward) to the c10d store every `heartbeat_s` seconds. The
              thread keeps beating while the training thread is blocked.
              On a GPU it also reports whether the training stream has
              unfinished work: with an asynchronous backend (NCCL) a collective
              returns at once and the training thread blocks later, at the next
              host synchronisation, so a rank stuck behind a collective shows as
              pending GPU work, not in its Python frames (found on two GPUs with
              NCCL; with gloo the thread blocks inside the call). Either counts
              as waiting.
  stall       when this rank has not completed a step for `stall_timeout_s`,
              it reads every peer twice, `2.5 * heartbeat_s` apart, and
              classifies them by whether their counter advanced (no clock
              comparison across nodes):
                unresponsive     no beat: the process died, or its host / network
                                 is partitioned
                alive, behind    beating but stuck at an earlier step: hung in
                                 compute / I/O, or a straggler
                alive, elsewhere at this rank's step but not in a communication
                                 call while the others are: hung outside the
                                 collective everyone waits in
                alive, waiting   in a communication call, or blocked on pending
                                 GPU work, at this rank's step
              suspects = the unresponsive ranks, else the ones behind, else the
              ones elsewhere (a rank that finds the others waiting and itself
              not names itself).
  failure     `RunGuard.record_failure(exc)` runs the same diagnosis when a
              collective raised (e.g. a peer's connection closed).

Reports go to `<audit>.rank<r>.failures.jsonl` on every rank (rank 0 may be
the one that died) and, on rank 0, into the audit log. The next RunGuard
started on the same audit log moves every rank's reports into the hash chain.
Nothing is killed or restarted automatically: the recommendation (restart
without the suspect nodes, from the last verified checkpoint) is for the
operator or the job scheduler.
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import torch


COMM_MARKERS = ("torch/distributed", "torch/autograd", "torch/nn/parallel", "deepspeed/comm",
                "deepspeed/runtime/zero", "torch/_tensor.py")


WAIT_BEATS = 2      # heartbeats in a row in communication that count as having waited in it


def where(thread_id: int | None, depth: int = 3) -> tuple[list[str], bool]:
    """The innermost Python frames of a thread, and whether it is inside a
    communication / backward call (where a blocked collective shows up)."""
    frame = sys._current_frames().get(thread_id) if thread_id is not None else None
    frames, in_comm = [], False
    while frame is not None:
        fn = frame.f_code.co_filename.replace("\\", "/")
        if any(m in fn for m in COMM_MARKERS):
            in_comm = True
        own = fn.endswith("runguard/liveness.py") or (fn.endswith("runguard/guard.py")
                                                      and frame.f_code.co_name == "record_failure")
        if len(frames) < depth and not own:   # RunGuard's own diagnosis frames say nothing
            frames.append(f"{'/'.join(fn.split('/')[-2:])}:{frame.f_lineno} {frame.f_code.co_name}")
        frame = frame.f_back
    return frames, in_comm


def default_store():
    """A dedicated client of the job's c10d store (MASTER_ADDR / MASTER_PORT),
    else the default process group's store, else None."""
    import torch.distributed as dist
    addr, port = os.environ.get("MASTER_ADDR"), os.environ.get("MASTER_PORT")
    if addr and port:
        try:
            kw = {"use_libuv": False} if os.name == "nt" else {}
            return dist.TCPStore(addr, int(port), is_master=False, timeout=timedelta(seconds=10),
                                 wait_for_workers=False, **kw)
        except Exception:  # noqa: BLE001 - fall back to the process group's store
            pass
    try:
        from torch.distributed.distributed_c10d import _get_default_store
        return _get_default_store()
    except Exception:  # noqa: BLE001
        return None


class Liveness:
    def __init__(self, rank: int, world: int, store, run_key: str, sidecar: Path, heartbeat_s: float = 10.0,
                 stall_timeout_s: float = 300.0, on_report=None, device=None):
        self.rank, self.world, self.store = rank, world, store
        self.device = torch.device(device) if device is not None else None
        if self.device is not None and self.device.type != "cuda":
            self.device = None
        self._stream = None             # the training thread's CUDA stream, captured at each step
        self.prefix = f"runguard/{run_key}"
        self.sidecar = Path(sidecar)
        self.heartbeat_s, self.stall_timeout_s = heartbeat_s, stall_timeout_s
        self.on_report = on_report     # runs in the heartbeat thread: it must not block (a rank that
        #                                stops beating looks dead to its peers)
        self.beat = 0
        self.last_step: int | None = None
        self.last_progress = time.monotonic()
        self.stalled_since_step: int | None = None
        # blocked in communication for WAIT_BEATS heartbeats in a row since the last completed
        # step: kept after the collective times out, raises or is aborted, so a diagnosis made
        # then still tells the ranks that waited from the one they waited for
        self._wait_run = 0
        self.waited = False
        self.train_thread = threading.get_ident()
        self.reports: list[dict] = []
        self.host = socket.gethostname()
        self._lock = threading.Lock()
        self._pub_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"runguard-liveness-{rank}", daemon=True)
        self._thread.start()

    # -- training thread ----------------------------------------------------------
    def progress(self, step: int) -> dict | None:
        """A step completed. Returns a 'stall_cleared' report if a stall was reported."""
        if self.device is not None:
            try:
                self._stream = torch.cuda.current_stream(self.device)
            except Exception:  # noqa: BLE001
                self._stream = None
        with self._lock:
            self.last_step, self.last_progress = int(step), time.monotonic()
            self.train_thread = threading.get_ident()
            self._wait_run, self.waited = 0, False
            cleared = self.stalled_since_step
            self.stalled_since_step = None
        if cleared is not None:
            return self._emit({"kind": "stall_cleared", "rank": self.rank, "step": int(step),
                               "stalled_after_step": cleared})
        return None

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2 * self.heartbeat_s + 1)

    # -- heartbeat thread -------------------------------------------------------
    def gpu_pending(self) -> bool | None:
        """Unfinished work on the training thread's CUDA stream (non-blocking
        query), or None off the GPU / before the first step."""
        st = self._stream
        if st is None:
            return None
        try:
            return not st.query()
        except Exception:  # noqa: BLE001 - a faulted device must not stop the heartbeat
            return None

    def _key(self, r: int) -> str:
        return f"{self.prefix}/hb/{r}"

    def _publish(self) -> None:
        with self._pub_lock:
            self.beat += 1
            frames, in_comm = where(self.train_thread)
            gpu = self.gpu_pending()
            with self._lock:
                self._wait_run = self._wait_run + 1 if (in_comm or gpu) else 0
                if self._wait_run >= WAIT_BEATS:
                    self.waited = True
                waited = self.waited
            try:
                self.store.set(self._key(self.rank), json.dumps({
                    "beat": self.beat, "step": self.last_step, "host": self.host, "pid": os.getpid(),
                    "where": frames, "in_comm": in_comm or bool(gpu), "in_call": in_comm, "gpu_pending": gpu,
                    "waited": waited}))
            except Exception:  # noqa: BLE001 - the store may be gone with its host
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._publish()
            with self._lock:
                stalled = (self.last_step is not None and self.stalled_since_step is None
                           and time.monotonic() - self.last_progress > self.stall_timeout_s)
                if stalled:
                    self.stalled_since_step = self.last_step
            if stalled:
                self.diagnose("stall")
            self._stop.wait(self.heartbeat_s)

    def _read(self) -> dict:
        out = {}
        for r in range(self.world):
            k = self._key(r)
            try:
                if not self.store.check([k]):
                    out[r] = None
                    continue
                out[r] = json.loads(self.store.get(k))
            except Exception as e:  # noqa: BLE001
                out[r] = {"error": f"{type(e).__name__}: {e}"}
        return out

    def diagnose(self, kind: str, error: str | None = None) -> dict:
        """Classify every peer (two reads of the store, 2.5 heartbeats apart) and emit a report."""
        first = self._read()
        end = time.monotonic() + 2.5 * self.heartbeat_s
        while time.monotonic() < end:   # keep beating: peers may be diagnosing this rank at the same time
            self._publish()
            time.sleep(min(self.heartbeat_s, max(0.0, end - time.monotonic())))
        second = self._read()
        me = self.last_step
        my_frames, my_call = where(self.train_thread)
        my_gpu = self.gpu_pending()
        my_comm = my_call or bool(my_gpu) or self.waited
        peers, unresponsive, behind, elsewhere = {}, [], [], []
        store_down = all(isinstance(v, dict) and "error" in v for v in second.values())
        for r in range(self.world):
            a, b = first.get(r), second.get(r)
            if r == self.rank:
                peers[r] = {"status": "self", "step": me, "where": my_frames, "in_comm": my_comm,
                            "gpu_pending": my_gpu}
                continue
            if store_down:
                peers[r] = {"status": "unknown (store unreachable)"}
                continue
            if b is None or "error" in (b or {}):
                peers[r] = {"status": "unresponsive (no heartbeat ever)"}
                unresponsive.append(r)
                continue
            alive = a is not None and "beat" in a and b["beat"] > a["beat"]
            st = b.get("step")
            info = {"step": st, "host": b.get("host"), "where": b.get("where"), "in_comm": b.get("in_comm"),
                    "gpu_pending": b.get("gpu_pending"), "waited": b.get("waited")}
            if not alive:
                peers[r] = {"status": "unresponsive (heartbeat stopped)", **info}
                unresponsive.append(r)
            elif me is not None and st is not None and st < me:
                peers[r] = {"status": f"alive, behind at step {st}", **info}
                behind.append(r)
            elif me is not None and st is not None and st > me:
                peers[r] = {"status": f"alive, ahead at step {st}", **info}
            elif not b.get("in_comm") and b.get("waited"):
                # it waited in the collective, which then timed out, raised or was aborted
                peers[r] = {"status": "alive, at the same step; was blocked in a communication call that has "
                                      "since timed out or been aborted", **info, "in_comm": True}
            elif not b.get("in_comm"):
                peers[r] = {"status": "alive, at the same step but not in a communication call", **info}
                elsewhere.append(r)
            elif b.get("in_call", True):
                peers[r] = {"status": "alive, waiting in a communication call at the same step", **info}
            else:
                peers[r] = {"status": "alive, blocked on unfinished GPU work at the same step (an asynchronous "
                                      "collective)", **info}
        # "elsewhere" only incriminates a rank when the others are blocked in communication
        waiting = [r for r, v in peers.items() if r != self.rank and v.get("in_comm")] + ([self.rank] if my_comm else [])
        if not waiting:
            elsewhere = []
        elif not my_comm and me is not None and not unresponsive and not behind and \
                all(v.get("in_comm") for r, v in peers.items() if r != self.rank and "step" in v):
            # every peer waits and this rank does not: this rank is the one they wait for
            elsewhere = [self.rank] + elsewhere
        suspects = unresponsive or behind or elsewhere
        if store_down:
            why = ("the c10d store is unreachable: its host (rank 0 or the rendezvous agent) is down or "
                   "partitioned")
        elif unresponsive:
            why = (f"rank(s) {unresponsive} stopped responding (process died or its host / network is partitioned)")
        elif behind:
            why = (f"rank(s) {behind} are alive but stuck at an earlier step (hung in compute, I/O or a "
                   f"collective of their own, or a straggler)")
        elif elsewhere:
            locs = "; ".join(f"rank {r}: {(peers[r].get('where') or ['?'])[0]}" for r in elsewhere)
            why = (f"rank(s) {elsewhere} are alive but not in the collective the others are blocked in "
                   f"(hung in compute / I/O): {locs}")
        elif waiting:
            why = ("every rank is alive and at this step and waits in communication or on unfinished GPU work: "
                   "a collective is stalled (network or communication library) or a GPU kernel hangs")
        elif kind == "failure":
            why = ("every rank is alive and none is blocked in communication: the error was raised by this "
                   "rank's own code, not caused by a peer")
        else:
            why = ("every rank is alive at this step and none is in a communication call: the whole job is "
                   "stalled outside communication (data loading, checkpoint I/O, or a hang on every rank)")
        rep = {"kind": kind, "rank": self.rank, "host": self.host, "step": me,
               "stalled_for_s": round(time.monotonic() - self.last_progress, 1), "error": error,
               "peers": {str(k): v for k, v in peers.items()}, "suspects": suspects, "diagnosis": why,
               "recommendation": ("restart the job" + (f" without the node(s) of rank(s) {suspects}" if suspects else "")
                                  + " from the last verified checkpoint")}
        return self._emit(rep)

    def _emit(self, rep: dict) -> dict:
        rep = {"time": time.time(), **rep}
        self.reports.append(rep)
        try:
            self.sidecar.parent.mkdir(parents=True, exist_ok=True)
            with open(self.sidecar, "a", encoding="utf-8") as f:
                f.write(json.dumps(rep) + "\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            pass
        if self.on_report is not None:
            try:
                self.on_report(rep)
            except Exception:  # noqa: BLE001 - a callback must not kill the heartbeat
                pass
        return rep
