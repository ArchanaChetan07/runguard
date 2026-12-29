"""RunGuard: the training-loop facade.

    guard = RunGuard(model, optimizer, Config.default(), audit_path="runs/x/runguard.jsonl")
    for step, batch in enumerate(loader):
        loss = model(batch).loss
        loss.backward()
        guard.after_backward()                 # optional: pre-clipping gradient statistics
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); optimizer.zero_grad()
        d = guard.step(loss, step, grad_norm=gn)
        if d.halt:                             # rollback / restart: d.reason, d.rollback_to
            ...
        if step % 1000 == 0:
            torch.save({..., "runguard": guard.on_checkpoint(step, path)}, path)
    guard.close()                              # writes the recovery report

Checkpoints with everything a rollback needs (model, optimizer, scheduler,
scaler, every rank's RNG and data position) and verified restores:

        ckpt = guard.capture(step, path, scheduler=sched, scaler=scaler, data_state=loader_state)
        torch.save(ckpt, path); guard.checkpoint_saved(path)      # hashes the file
        ...
        if d.halt:
            plan = guard.plan_recovery()                           # pre-flight: file hash, completeness
            out = guard.restore(torch.load(plan["target"]["path"]), scheduler=sched, scaler=scaler)
            loader.load_state_dict(out["data"])                    # this rank's data position

New runs start in shadow mode (Config.mode): decisions are logged and
reported, `d.halt` stays False. Switch to mode="enforce" once the shadow
record on your workload is clean.

Call `step()` once per optimizer step, on every rank. Under
torch.distributed every rank feeds the same all-reduced evidence to its own
policy, so all ranks reach the same decision without a broadcast; rank 0
writes the audit log and the report.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import os
import pickle
from pathlib import Path

import torch

from . import __version__
from .audit import AuditLog, canonical, read
from .config import Config
from .integrity import AdamIntegrity, compare_fingerprints
from .liveness import Liveness, default_store
from .policy import Decision, Monitor, StepInput, trusted_until
from .state import COMPONENTS, REQUIRED, capture_rng, cuda_rng_mismatch, digest, restore_rng, to_cpu
from .telemetry import OptimStats

# Exit code for `exit_for_restart()`: EX_TEMPFAIL, "try again". Any non-zero exit makes torchrun
# (--max-restarts), Slurm (--requeue) or a Kubernetes Job restart the job; RunGuard restarts nothing.
EXIT_RESTART = 75


class RunGuardHalt(RuntimeError):
    def __init__(self, decision: Decision):
        super().__init__(f"RunGuard: {decision.action} at step {decision.step}: {decision.reason}")
        self.decision = decision


class RestoreError(RuntimeError):
    """A strict restore was refused: `problems` lists why. The checkpoint is rejected
    and the open incident re-targeted; run `plan_recovery()` again, or stop. If the
    refusal came after loading, the in-memory state is partly overwritten: restore
    another checkpoint before training on."""

    def __init__(self, problems: list[str], components: dict | None = None, loaded: bool = False):
        super().__init__("restore refused: " + "; ".join(problems))
        self.problems, self.components, self.loaded = problems, components, loaded


class CheckpointError(RuntimeError):
    """A checkpoint file failed `load_checkpoint()`'s checks."""


# -- RunGuard's own state in a checkpoint: unpickled with an allowlist ---------------------
_STATE_CLASSES = {"runguard.config", "runguard.detector", "runguard.policy"}
_STATE_GLOBALS = {("collections", "deque"), ("numpy", "dtype"), ("numpy", "ndarray"),
                  ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
                  ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
                  ("numpy.random._pickle", "__bit_generator_ctor"), ("numpy.random._pickle", "__generator_ctor"),
                  ("numpy.random._pickle", "__randomstate_ctor"),
                  # numpy >= 2 pickles a Generator / RandomState with its bit generator's class and seed
                  ("numpy.random._pcg64", "PCG64"), ("numpy.random._pcg64", "PCG64DXSM"),
                  ("numpy.random._mt19937", "MT19937"), ("numpy.random._philox", "Philox"),
                  ("numpy.random._sfc64", "SFC64"), ("numpy.random.bit_generator", "SeedSequence"),
                  ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence")}


class _StateUnpickler(pickle.Unpickler):
    """Allows only RunGuard's own state classes, deque and numpy arrays / generators: a
    pickle that names any other global (os.system, builtins.eval, ...) is refused before
    anything runs.

    Names are looked up as top-level attributes only. `pickle.Unpickler.find_class`
    follows dotted names under protocol 4, so `runguard.config` + `resources.x.y`
    would reach classes defined anywhere; and a class is accepted only if it is
    defined in the module it is named under (`__module__`, `__qualname__`)."""

    def find_class(self, module, name):
        if "." in name:
            raise pickle.UnpicklingError(f"RunGuard state may not reference {module}.{name}")
        if (module, name) in _STATE_GLOBALS:
            return getattr(importlib.import_module(module), name)
        if module in _STATE_CLASSES:
            obj = getattr(importlib.import_module(module), name, None)
            if isinstance(obj, type) and obj.__module__ == module and obj.__qualname__ == name:
                return obj
        raise pickle.UnpicklingError(f"RunGuard state may not reference {module}.{name}")


def _load_state(blob: bytes):
    return _StateUnpickler(io.BytesIO(blob)).load()


# -- checkpoint files: what is hashed is what is loaded -------------------------------------
_NUMPY_GLOBALS = ("numpy.core.multiarray._reconstruct", "numpy._core.multiarray._reconstruct",
                  "numpy.ndarray", "numpy.dtype")


def _resolve(qualname: str):
    mod, _, name = qualname.rpartition(".")
    return getattr(importlib.import_module(mod), name)


def _torch_load_weights_only(data: bytes, map_location):
    """torch.load(weights_only=True), allowing only numpy's array and dtype globals
    (capture() stores the NumPy RNG state); anything else is refused."""
    ser = torch.serialization
    if not (hasattr(ser, "get_unsafe_globals_in_checkpoint") and hasattr(ser, "safe_globals")):
        raise CheckpointError("weights_only loading of a RunGuard checkpoint needs torch >= 2.5; pass "
                              "weights_only=False only if you trust the file's source")
    unsafe = ser.get_unsafe_globals_in_checkpoint(io.BytesIO(data))
    other = [g for g in unsafe if g not in _NUMPY_GLOBALS and not g.startswith("numpy.dtypes.")]
    if other:
        raise CheckpointError(f"the checkpoint references {other}, which weights_only loading does not allow; "
                              f"load it with weights_only=False only if you trust its source")
    with ser.safe_globals([_resolve(g) for g in unsafe] + _numpy_dtype_classes()):
        return torch.load(io.BytesIO(data), map_location=map_location, weights_only=True)


def _numpy_dtype_classes() -> list:
    """NumPy's dtype classes (numpy.dtypes, NumPy >= 1.25): unpickling an array builds one,
    and weights_only loading checks it without listing it as a global."""
    try:
        import numpy.dtypes as nd
    except ImportError:
        return []
    import numpy as np
    return [c for c in vars(nd).values() if isinstance(c, type) and issubclass(c, np.dtype)]


# -- replica check -------------------------------------------------------------------------
_P = 2_147_483_647      # 2^31 - 1, prime: the checksums are sums mod P
_TABLE = 1 << 20        # weights per checksum: one per 16-bit limb position within a chunk
_W_CPU: torch.Tensor | None = None
# chunk multipliers m_j(k) = _B[j]^(k+1) mod P. 7 is a primitive root of P, so each m_j never
# repeats within (P-1)/2 chunks, and _B[1] / _B[0] = 7^8 has order (P-1)/2: the two checksums'
# multipliers are never proportional for two chunks, so they stay independent across chunks
_B = (pow(7, 5, _P), pow(7, 13, _P))


def _weight_table() -> torch.Tensor:
    """[2, _TABLE] int64 pseudo-random weights in [1, P), the same on every rank; kept on
    the CPU (8 MiB per checksum) and copied to a device only for the duration of a check."""
    global _W_CPU
    if _W_CPU is None:
        g = torch.Generator(device="cpu").manual_seed(0x5EED_C0DE)
        _W_CPU = torch.randint(1, _P, (2, _TABLE), generator=g, dtype=torch.int64)
    return _W_CPU


def _limbs(c: torch.Tensor) -> torch.Tensor:
    """Each element's raw bits as 16-bit limbs (int64 values < 2^16 < P), element-major."""
    es = c.element_size()
    if es == 1:
        return c.view(torch.uint8).to(torch.int64)
    if es == 2:
        return c.view(torch.int16).to(torch.int64) & 0xFFFF
    b = c.view(torch.int32).to(torch.int64) if es == 4 else c.view(torch.int64)
    return torch.stack([(b >> sh) & 0xFFFF for sh in range(0, 8 * es, 16)], dim=1).reshape(-1)


def replica_fingerprint(params, checksum: bool = True) -> torch.Tensor:
    """Per parameter tensor: [float64 sum, checksum 1, checksum 2]; with checksum=False
    the sum only. Each element's raw bits are split into 16-bit limbs, and checksum j =
    sum over chunks k of m_j(k) * sum_o w_j(o) * limb(k, o) mod P, with pseudo-random
    weights w_j (independent per checksum, the same on every rank) and per-checksum chunk
    multipliers m_j: exact integer arithmetic, so it does not depend on reduction order.

    What it guarantees: identical tensors give identical rows. A change confined to one
    16-bit limb of one element (every single bit flip; any change of one bf16 / fp16
    element) changes both checksums, always: the limb changes by less than P and no
    weight or multiplier is 0 mod P. Other changes (several limbs or elements, swaps,
    compensating pairs) are missed only if they cancel in both sums mod P: about 1 in
    2^62 for changes unrelated to the weights. The float64 sum alone misses permutations
    and changes that cancel, or that are below float64 resolution.

    Memory: the weight table is copied to the device for the call (16 MiB) and dropped;
    each chunk needs about 3 x 8 MiB of int64 temporaries. The float64 sum is taken chunk
    by chunk too, so nothing the size of a tensor is allocated."""
    rows = []
    dev_w: dict = {}
    for p in params:
        x = p.detach()
        if x.is_complex():
            x = torch.view_as_real(x)
        x = x.reshape(-1)
        per = _TABLE // max(1, x.element_size() // 2)          # elements per chunk
        # summed chunk by chunk: a whole-tensor float64 sum would materialise a float64 copy
        s = sum((x[i:i + per].sum(dtype=torch.float64) for i in range(per, x.numel(), per)),
                x[:per].sum(dtype=torch.float64)).reshape(1)
        if not checksum:
            rows.append(s)
            continue
        key = str(x.device)
        if key not in dev_w:
            dev_w[key] = _weight_table().to(x.device)
        w = dev_w[key]
        acc = torch.zeros(2, dtype=torch.int64, device=x.device)
        m = [1, 1]
        for start in range(0, x.numel(), per):
            r = _limbs(x[start:start + per])
            m = [m[j] * _B[j] % _P for j in range(2)]
            part = []
            for j in range(2):
                t = r * w[j, :r.numel()]                         # < 2^47
                t.remainder_(_P)                                 # < P each: the sum stays below 2^51
                part.append(t.sum() % _P)
            acc = (acc + torch.stack(part) * torch.tensor(m, dtype=torch.int64, device=x.device)) % _P
        rows.append(torch.cat([s, acc.to(torch.float64)]))
    width = 3 if checksum else 1
    return torch.stack(rows) if rows else torch.zeros((0, width), dtype=torch.float64)


def restore_problems(components: dict | None) -> list[str]:
    """Components a restore did not bring back as saved: not restored, not saved
    although the run has one, or a digest mismatch. Empty means complete."""
    ok = ("match", "not saved", "loaded")
    return sorted(k for k, v in (components or {}).items() if not str(v).startswith(ok))


def _shape_mismatch(name: str, saved, obj) -> str | None:
    """Whether a saved model or optimizer state fits the object it is restored into:
    the model's parameter and buffer names and shapes, the optimizer's parameter
    groups and the number of parameters in each. None if it fits (or cannot be told)."""
    try:
        now = obj.state_dict()
    except Exception:  # noqa: BLE001
        return None
    if name == "model" and isinstance(saved, dict):
        a, b = set(saved), set(now)
        if a != b:
            return (f"saved for another model: {len(a - b)} saved entries the model lacks, {len(b - a)} model entries "
                    f"not saved (e.g. {sorted(a ^ b)[:3]})")
        bad = [k for k in a if torch.is_tensor(saved[k]) and torch.is_tensor(now[k]) and saved[k].shape != now[k].shape]
        if bad:
            return f"shapes differ from the model's for {len(bad)} entries (e.g. {sorted(bad)[:3]})"
    if name == "optimizer" and isinstance(saved, dict) and "param_groups" in saved and "param_groups" in now:
        sg = [len(g.get("params", [])) for g in saved["param_groups"]]
        ng = [len(g.get("params", [])) for g in now["param_groups"]]
        if sg != ng:
            return f"saved for other parameter groups: {sg} parameters per group, the optimizer has {ng}"
    return None


def hash_path(path) -> dict:
    """SHA-256 of a checkpoint file, or of every file under a checkpoint directory."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else []
    if not files:
        return {"exists": False, "sha256": None, "bytes": 0, "files": 0}
    top, total = hashlib.sha256(), 0
    for f in files:
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
                total += len(chunk)
        rel = f.name if p.is_file() else f.relative_to(p).as_posix()
        top.update(f"{rel}\0{h.hexdigest()}\n".encode())
    return {"exists": True, "sha256": top.hexdigest(), "bytes": total, "files": len(files)}


def _same_path(a, b) -> bool:
    return a is not None and b is not None and (str(a) == str(b) or Path(a) == Path(b))


def _dist():
    d = torch.distributed
    if d.is_available() and d.is_initialized() and d.get_world_size() > 1:
        return d
    return None


VEC = ("loss_sum", "loss_n", "loss_nonfinite", "grad_nonfinite", "state_nonfinite", "n_violations", "checked",
       "stats", "G2", "G2_pre", "V", "LMV", "P2", "gmax", "grad_norm", "stepped")


class RunGuard:
    def __init__(self, model: torch.nn.Module | None, optimizer, config: Config | None = None,
                 audit_path: str | Path = "runguard/audit.jsonl", report_path: str | Path | None = None,
                 names: dict | None = None, run_name: str | None = None, meta: dict | None = None,
                 sharded: bool = False, replica_check: bool | None = None, on_decision=None,
                 raise_on_halt: bool = False, skipped_step_is_overflow: bool = True, process_group=None):
        self.cfg = config or Config.default()
        self.model = model
        self.opt = optimizer
        self.dist = _dist()
        self.pg = process_group
        self.rank = self.dist.get_rank(self.pg) if self.dist else 0
        self.world = self.dist.get_world_size(self.pg) if self.dist else 1
        self.sharded = sharded
        if names is None and model is not None:
            names = {id(p): n for n, p in model.named_parameters()}
        self.names = names or {}
        self.integrity = AdamIntegrity(optimizer, self.names, every=self.cfg.integrity_every,
                                       rtol=self.cfg.integrity_rtol, rank=self.rank, seed=self.cfg.seed,
                                       sample_tensors=self.cfg.integrity_sample_tensors,
                                       sample_size=self.cfg.integrity_sample_size)
        self.integrity.step_boundary()  # training steps are delimited by step(), not by optimizer.step() calls
        self.stats = OptimStats(optimizer, every=self.cfg.stats_every, sharded=sharded)
        self.monitor = Monitor(self.cfg)
        self.replica_check = (self.world > 1 and model is not None) if replica_check is None else replica_check
        self.on_decision = on_decision
        self.raise_on_halt = raise_on_halt
        self.skipped_is_overflow = skipped_step_is_overflow
        self.audit_path = Path(audit_path)
        self.report_path = Path(report_path) if report_path else self.audit_path.with_suffix(".report.md")
        self.audit = AuditLog(self.audit_path) if self.rank == 0 else None
        self._buf: list[dict] = []
        self._prev_key = None
        self._nv = 0
        self._checked = 0
        self._step = -1
        self._fps: dict = {}          # (step, path) -> local fingerprint, last few checkpoints
        self.decision: Decision | None = None
        self.closed = False
        self._pending_from_log = self._read_pending() if self.audit is not None and self.audit.seq > 0 else []
        self.liveness: Liveness | None = None
        # continuing a log (a new process of the same run): incident ids go on from the last one
        self.monitor.next_id = self._max_logged_incident() + 1
        self._write("header", None, {
            "runguard": __version__, "torch": torch.__version__, "run_name": run_name, "meta": meta or {},
            "world_size": self.world, "sharded": sharded, "replica_check": self.replica_check,
            "optimizer": type(optimizer).__name__, "in_step_invariants": self.integrity.in_step_supported,
            "integrity": self.integrity.coverage(),
            "replica_check_method": ("sum + bit-exact limb checksums" if self.cfg.replica_checksum else "sum")
            if self.replica_check else None,
            "mode": self.cfg.mode, "strict_restore": self._strict(None),
            "continues_log": self.audit is not None and self.audit.seq > 0,
            "first_incident_id": self.monitor.next_id,
            "config": self.cfg.to_dict()})
        self._ingest_rank_reports()
        if self.dist and self.cfg.liveness:
            store = default_store()
            key = self._gather_obj(os.urandom(6).hex())[0]   # one key per job attempt, shared by all ranks
            if store is not None:
                dev = next((q.device for q in self.model.parameters()), None)
                self.liveness = Liveness(self.rank, self.world, store, key, self._sidecar(self.rank),
                                         self.cfg.heartbeat_s, self.cfg.stall_timeout_s, self._on_rank_report,
                                         device=dev)

    # -- rank failures (liveness.py) ------------------------------------------------
    def _sidecar(self, rank) -> Path:
        return self.audit_path.with_name(f"{self.audit_path.stem}.rank{rank}.failures.jsonl")

    def _on_rank_report(self, rep: dict) -> None:
        self._write("rank_report", rep.get("step"), rep)

    def _ingest_rank_reports(self) -> None:
        """Move reports every rank wrote beside the log (a previous attempt that
        died or hung) into the hash chain."""
        if self.audit is None:
            return
        seen = {(r["data"].get("rank"), r["data"].get("time")) for r in read(self.audit_path)
                if r["kind"] == "rank_report"}
        for f in sorted(self.audit_path.parent.glob(f"{self.audit_path.stem}.rank*.failures.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    rep = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (rep.get("rank"), rep.get("time")) not in seen:
                    self._write("rank_report", rep.get("step"), rep | {"ingested_from": f.name})
            f.rename(f.with_suffix(f".ingested{self.audit.seq}"))

    def record_failure(self, exc: BaseException | None = None) -> dict:
        """Call when a collective (or anything in the step) raised: diagnoses the
        peers like a stall and records the report (audit log on rank 0, the
        rank's failure file everywhere). Returns the report."""
        err = None if exc is None else f"{type(exc).__name__}: {str(exc).splitlines()[0][:300] if str(exc) else ''}"
        if self.liveness is not None:
            return self.liveness.diagnose("failure", error=err)
        rep = {"kind": "failure", "rank": self.rank, "step": self._step, "error": err,
               "diagnosis": "no liveness information (single process or liveness disabled)"}
        self._on_rank_report(rep)
        return rep

    # -- audit helpers -------------------------------------------------------------
    def _write(self, kind: str, step, data: dict) -> None:
        if self.audit is not None:
            self.audit.write(kind, step, data)

    def _flush(self) -> None:
        if self._buf:
            self._write("telemetry", self._buf[-1]["step"], {"steps": self._buf})
            self._buf = []

    def _read_pending(self) -> list[int]:
        last: dict = {}
        self._pending_actions: dict = {}
        for r in read(self.audit_path):
            if r["kind"] == "incident":
                last[r["data"]["id"]] = r["data"]["status"]
                self._pending_actions[r["data"]["id"]] = r["data"].get("action")
            elif r["kind"] in ("resume", "heal"):
                for i in r["data"].get("resolves", []):
                    last[i] = "resolved"
        return [i for i, s in last.items() if s == "action_required"]

    # -- distributed ---------------------------------------------------------------
    def _device(self):
        if self.dist and self.dist.get_backend(self.pg) == "nccl":
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def _reduce(self, vec: list[float]) -> list[float]:
        if not self.dist:
            return vec
        t = torch.tensor(vec, dtype=torch.float64, device=self._device())
        self.dist.all_reduce(t, group=self.pg)
        return t.cpu().tolist()

    def _gather_obj(self, obj) -> list:
        if not self.dist:
            return [obj]
        out = [None] * self.world
        self.dist.all_gather_object(out, obj, group=self.pg)
        return out

    def _param_sums(self) -> torch.Tensor:
        ps = [p for p in self.model.parameters()]
        return torch.stack([p.detach().sum(dtype=torch.float64) for p in ps]) if ps else torch.zeros(0, dtype=torch.float64)

    def _replica_mismatch(self) -> list[int]:
        """Ranks whose parameters differ from rank 0's (replica_fingerprint: per-tensor
        sums, and with `replica_checksum` exact checksums of every element's bits). A
        mismatch is logged with the tensors that differ and in what."""
        params = list(self.model.parameters())
        local = replica_fingerprint(params, self.cfg.replica_checksum).to(self._device())
        bufs = [torch.empty_like(local) for _ in range(self.world)]
        self.dist.all_gather(bufs, local, group=self.pg)
        ref = bufs[0]
        bad, detail = [], {}
        names = [self.names.get(id(q), f"param{i}") for i, q in enumerate(params)]
        for r, b in enumerate(bufs[1:], 1):
            same = (b == ref) | (torch.isnan(b) & torch.isnan(ref))
            if not bool(same.all()):
                bad.append(r)
                rows = (~same).any(dim=1).nonzero().flatten().tolist()
                detail[str(r)] = {"tensors": [names[i] for i in rows[:20]], "n_tensors": len(rows),
                                  "sum_differs": bool((~same[:, 0]).any()),
                                  "checksum_differs": bool((~same[:, 1:]).any()) if same.shape[1] > 1 else None}
        if bad:
            self._flush()
            self._write("replica_mismatch", self._step, {
                "reference_rank": 0, "ranks": detail, "tensors_checked": len(params),
                "method": "sum + bit-exact checksums" if self.cfg.replica_checksum else "sum only: misses "
                          "permuted elements and changes that cancel"})
        return bad

    # -- training-loop API ---------------------------------------------------------------
    def after_backward(self) -> None:
        """Optional, after backward and before clipping: pre-clip per-tensor gradient norms."""
        self.stats.capture_grads()

    def _current_lr(self) -> float | None:
        """The first parameter group's learning rate, for the detector's LR-change hold; None when the
        hold is off (then nothing new is logged) or the optimizer has no `lr`."""
        if getattr(self.cfg, "lr_hold", None) is None:
            return None
        try:
            lr = self.opt.param_groups[0]["lr"]
            return float(lr.item() if hasattr(lr, "item") else lr)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None

    def step(self, loss, step: int | None = None, grad_norm=None) -> Decision:
        if self.closed:
            raise RuntimeError("RunGuard is closed")
        step = self._step + 1 if step is None else int(step)
        self._step = step
        self.integrity.step_boundary()
        self.stats.step_boundary()
        if torch.is_tensor(loss):
            loss = float(loss.detach().float().mean().item())
        loss = None if loss is None else float(loss)
        if torch.is_tensor(grad_norm):
            grad_norm = float(grad_norm.detach().float().item())
        self.stats.external_grad_norm = grad_norm is not None
        self.integrity.flush()  # the step's sums: one host sync
        stepped, grad_finite = self.stats.take_step_flags()
        if grad_norm is not None:
            grad_finite = math.isfinite(grad_norm)
        if not stepped and self.skipped_is_overflow:
            grad_finite = False  # the optimizer skipped the step (AMP overflow)
        if not stepped:
            self.integrity.check_idle()  # the state must be untouched while no step runs
        new_v = self.integrity.violations[self._nv:]
        self._nv = len(self.integrity.violations)
        checked = self.integrity.checked_steps > self._checked
        self._checked = self.integrity.checked_steps
        P = self.stats.partials
        state_finite = self.integrity.state_finite if checked else True

        vec = dict.fromkeys(VEC, 0.0)
        if loss is not None and math.isfinite(loss):
            vec["loss_sum"], vec["loss_n"] = loss, 1.0
        elif loss is not None:
            vec["loss_nonfinite"] = 1.0
        vec["grad_nonfinite"] = float(grad_finite is False)
        vec["state_nonfinite"] = float(state_finite is False)
        vec["n_violations"] = float(len(new_v))
        vec["checked"] = float(checked)
        vec["stepped"] = float(stepped)
        if P is not None:
            vec["stats"] = 1.0
            for k in ("G2", "G2_pre", "V", "LMV", "P2"):
                vec[k] = P.get(k, math.nan)
            gm = self.stats.local_gmax()
            vec["gmax"] = gm if gm is not None else math.nan
        vec["grad_norm"] = grad_norm if grad_norm is not None else math.nan
        red = dict(zip(VEC, self._reduce([vec[k] for k in VEC])))
        w = self.world

        if red["loss_n"] > 0 and red["loss_nonfinite"] == 0:
            loss_in = red["loss_sum"] / red["loss_n"]
        elif red["loss_nonfinite"] > 0:
            loss_in = math.nan
        else:
            loss_in = None
        stats_out = {}
        if red["stats"] > 0:
            scale = 1.0 if self.sharded else 1.0 / red["stats"]  # replicated: identical values, average
            parts = {k: red[k] * scale for k in ("G2", "G2_pre", "V", "LMV", "P2")}
            gmax = None if math.isnan(red["gmax"]) else red["gmax"] / red["stats"]
            gn = red["grad_norm"] / w if math.isfinite(red["grad_norm"]) else None
            stats_out = self.stats.finish(step, parts, gmax, gnorm_override=gn)
        else:
            self.stats.finish(step, None)
        violations = []
        if red["n_violations"] > 0:
            for rank_v in self._gather_obj([v.to_dict() for v in new_v]):
                for v in rank_v:
                    violations.append(v | {"optimizer_call": v["step"], "step": step})
        mismatch, replica_checked = [], False
        if self.replica_check and self.dist and self.cfg.replica_check_every and step % self.cfg.replica_check_every == 0:
            mismatch, replica_checked = self._replica_mismatch(), True

        inp = StepInput(step, loss_in, stats_out, grad_finite=red["grad_nonfinite"] == 0,
                        state_finite=red["state_nonfinite"] == 0, integrity_checked=red["checked"] > 0,
                        violations=violations, replica_checked=replica_checked, replica_mismatch=mismatch,
                        lr=self._current_lr())
        # feed the policy exactly what the audit log stores, so replay is bit-exact
        row = json.loads(canonical(inp.to_dict()))
        d = self.monitor.update(StepInput(**row))
        self._buf.append(row)
        self._log_rollback_check()
        key = (d.action, d.incident, d.classification)
        if key != self._prev_key:
            self._flush()
            self._write("decision", step, d.to_dict())
            inc = next((i for i in self.monitor.incidents if i.id == d.incident), None)
            if inc is not None:
                self._write("incident", step, inc.to_dict())
            self._prev_key = key
        if len(self._buf) >= self.cfg.heartbeat_every:
            self._flush()
        self.decision = d
        if self.liveness is not None:
            self.liveness.progress(step)
        if self.on_decision is not None and d.action != "continue":
            self.on_decision(d)
        if self.raise_on_halt and d.halt:
            raise RunGuardHalt(d)
        return d

    # -- checkpoints -------------------------------------------------------------------
    def _log_rollback_check(self) -> None:
        done, self.monitor.finished_checks = self.monitor.finished_checks, []
        if done:
            self._flush()
        for res in done:
            self._write("rollback_check", res.get("resumed_at"), res)

    def on_checkpoint(self, step: int, path: str, manifest: dict | None = None) -> dict:
        """Register a checkpoint just saved (or about to be saved) at `step`.
        Returns RunGuard's state, to store inside the checkpoint. `capture()`
        calls this with the manifest of the full training state."""
        fp = self.integrity.fingerprint()
        match = self.integrity.matches_recorded(fp)
        clean = self.integrity.last_clean_step == self.integrity.n and not self.integrity.violations[self._nv:]
        local = {"sha256": fp["sha256"], "matches_last_checked_state": match, "clean": bool(clean)}
        if self.sharded:  # each rank holds a different partition; frameworks often save rank 0's state only
            local["fingerprint"] = fp
        allr = self._gather_obj(local)
        verified = all(r["matches_last_checked_state"] is True and r["clean"] for r in allr)
        cov = self.integrity.coverage()
        rec = {"step": int(step), "path": str(path), "sha256": [r["sha256"] for r in allr], "verified": verified,
               "why": "saved state equals the last integrity-checked, violation-free optimizer state on every rank"
               if verified else "integrity check at this step not clean or not run (integrity_every > 1?)",
               "integrity_level": cov["level"]}
        if manifest is not None:
            rec.update({"complete": manifest["complete"], "missing": manifest["missing"],
                        "components": manifest["components"]})
        self._fps[(int(step), str(path))] = fp
        while len(self._fps) > 5:
            self._fps.pop(next(iter(self._fps)))
        rec = dict(self.monitor.checkpoint(rec))
        by_rank = [r["fingerprint"] for r in allr] if self.sharded else None
        state = self.state_dict(rec, fp, by_rank)
        hashes = self._gather_obj(state["monitor_sha256"])
        self._flush()
        # the log records every rank's RunGuard-state hash: load_state_dict() accepts only state the log knows
        self._write("checkpoint", step, {"record": rec, "monitor_sha256": hashes, "integrity": cov})
        state["audit_anchor"] = self._gather_obj(self._anchor())[0]
        return state

    def _anchor(self) -> dict | None:
        """The audit log's last record (rank 0): stored in each checkpoint, so a copy of the
        checkpoint kept elsewhere pins the log up to there (`runguard verify --anchor`)."""
        if self.audit is None or self.audit.seq == 0:
            return None
        return {"seq": self.audit.seq - 1, "hash": self.audit.head}

    def capture(self, step: int, path, *, model=None, optimizer=None, scheduler=None, scaler=None,
                data_state=None, extra=None) -> dict:
        """The full training state as one checkpoint payload (call on every rank;
        save it on rank 0, or wherever your checkpoints go):

          model, optimizer, scheduler, scaler   state dicts (those given)
          rng                                   every rank's Python / NumPy / torch / CUDA RNG state
          data                                  every rank's `data_state` (dataloader position,
                                                sampler epoch, your own data generators' states)
          runguard                              RunGuard's state + manifest: a SHA-256 digest of
                                                every component and the required ones missing

        The checkpoint record notes whether it is complete (model, optimizer,
        rng and data all present); rollback targets prefer complete ones."""
        model = self.model if model is None else model
        optimizer = self.opt if optimizer is None else optimizer
        comps = {}
        for name, obj in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
            if obj is not None:
                comps[name] = obj.state_dict()
        rng = capture_rng()
        local = {k: digest(v) for k, v in comps.items()}
        local["rng"] = digest(rng)
        if data_state is not None:
            local["data"] = digest(data_state)
        per = self._gather_obj({"rng": rng, "data": data_state, "digests": local})
        payload = dict(comps)
        payload["rng"] = [x["rng"] for x in per]
        have_data = all(x["data"] is not None for x in per)
        if any(x["data"] is not None for x in per):
            payload["data"] = [x["data"] for x in per]
        supplied = set(comps) | {"rng"} | ({"data"} if have_data else set())
        missing = [c for c in REQUIRED if c not in supplied]
        manifest = {"complete": not missing, "missing": missing,
                    "components": {k: [x["digests"].get(k) for x in per] for k in COMPONENTS
                                   if any(k in x["digests"] for x in per)}}
        payload.update({"step": int(step), "world_size": self.world, "extra": extra})
        payload["runguard"] = self.on_checkpoint(step, str(path), manifest=manifest)
        return payload

    def checkpoint_saved(self, path, step: int | None = None) -> dict:
        """After the checkpoint is on disk (call on every rank): hash its file(s)
        so a later recovery can check that the checkpoint was not changed or
        truncated before loading it. Rank 0 hashes; a directory is hashed whole."""
        info = hash_path(path) if self.rank == 0 else None
        info = self._gather_obj(info)[0]
        rec = next((c for c in reversed(self.monitor.checkpoints) if _same_path(c["path"], path)
                    and (step is None or c["step"] == step)), None)
        if rec is None:
            raise ValueError(f"no checkpoint registered at {path}: call capture() / on_checkpoint() first")
        self.monitor.checkpoint_file(rec["step"], rec["path"], info)
        self._flush()
        self._write("checkpoint_file", rec["step"], {"checkpoint_step": rec["step"], "path": rec["path"], "file": info})
        return info

    def _preflight(self, tgt: dict) -> dict:
        res = None
        if self.rank == 0:
            notes, ok, why = [], True, ""
            f = tgt.get("file")
            if f is not None:
                try:
                    now = hash_path(tgt["path"])
                except OSError as e:
                    ok, why = False, f"cannot read checkpoint: {type(e).__name__}: {e}"
                else:
                    if not now["exists"]:
                        ok, why = False, "checkpoint file(s) not found"
                    elif now["sha256"] != f["sha256"]:
                        ok, why = False, (f"checkpoint file(s) changed since they were saved "
                                          f"(sha256 {now['sha256'][:12]} != {f['sha256'][:12]}, "
                                          f"{now['bytes']} vs {f['bytes']} bytes)")
                    else:
                        notes.append(f"file sha256 matches ({f['files']} file(s), {f['bytes']} bytes)")
            elif not os.path.exists(tgt["path"]):
                ok, why = False, "checkpoint file(s) not found"
            else:
                notes.append("no file hash recorded (call checkpoint_saved() after saving): contents not checked")
            notes.append("optimizer state verified at save" if tgt.get("verified") else
                         "optimizer state NOT verified at save")
            if tgt.get("complete") is True:
                notes.append("complete training state (model, optimizer, rng, data)")
            elif tgt.get("complete") is False:
                notes.append(f"incomplete: {', '.join(tgt.get('missing', []))} not saved")
            else:
                notes.append("completeness unknown (saved without capture())")
            res = {"checkpoint_step": tgt["step"], "path": tgt["path"], "ok": ok, "why": why, "notes": notes}
        return self._gather_obj(res)[0]

    def plan_recovery(self, decision: Decision | None = None) -> dict:
        """Before acting on a rollback / restart / stop (call on every rank):
        check the target checkpoint's files against the hash taken when it was
        saved; a target that fails is rejected and the next usable one checked.
        Returns {"ok", "action", "target", "checks", "enforced"}; logged."""
        inc = self.monitor.open
        if inc is None or inc.status != "action_required":
            return {"ok": False, "action": None, "target": None, "checks": [], "reason": "no pending recovery"}
        checks = []
        for _ in range(len(self.monitor.checkpoints) + 1):   # each failed target is rejected: this ends
            tgt = inc.rollback_to
            if tgt is None or tgt.get("rejected"):
                plan = {"ok": False, "target": None, "reason": "no usable checkpoint left: an operator must decide"}
                break
            res = self._preflight(tgt)
            checks.append(res)
            if res["ok"]:
                plan = {"ok": True, "target": tgt, "reason": ""}
                break
            self.monitor.reject_checkpoint(tgt["step"], tgt["path"], res["why"])
            self._flush()
            self._write("checkpoint_rejected", tgt["step"], {"checkpoint_step": tgt["step"], "path": tgt["path"],
                                                              "why": res["why"]})
        else:
            plan = {"ok": False, "target": None, "reason": "no usable checkpoint left: an operator must decide"}
        plan.update({"incident": inc.id, "action": inc.action, "classification": inc.classification,
                     "checks": checks, "enforced": not self.monitor.shadow})
        self._flush()
        self._write("recovery_plan", self._step, plan)
        return plan

    def resume_plan(self) -> dict:
        """In a restarted process (after `exit_for_restart()`, a crash or a preemption),
        before `load_checkpoint()` / `restore()` (call on every rank): what to resume
        from, read from the audit log this RunGuard continues, since a new process has
        no open incident for `plan_recovery()` to act on.

        A rollback or restart the previous process decided but did not complete is
        honoured: its target, or the next earlier checkpoint if that one fails. A `stop`
        it decided stays a stop. Otherwise the latest checkpoint. Candidates are checked
        as in `plan_recovery()` (files re-hashed; a changed one is rejected and the next
        tried); in enforce mode only complete checkpoints with hashed files are
        candidates. Returns {"ok", "target", "checks", "reason", "pending"}; logged as a
        recovery plan."""
        info = None
        if self.rank == 0 and self.audit is not None:
            info = self._log_targets()
        info = self._gather_obj(info)[0] or {"candidates": [], "pending": None}
        pending, checks, plan = info["pending"], [], None
        if pending is not None and pending["action"] == "stop":
            plan = {"ok": False, "target": None,
                    "reason": f"the previous process decided stop (incident {pending['id']}): an operator decides"}
        else:
            for tgt in info["candidates"]:
                res = self._preflight(tgt)
                checks.append(res)
                if res["ok"]:
                    plan = {"ok": True, "target": tgt, "reason": ""}
                    break
                self._reject(tgt["step"], tgt["path"], res["why"])
            if plan is None:
                plan = {"ok": False, "target": None, "reason": (
                    "no usable checkpoint in the audit log" + (
                        " (enforce mode resumes only from complete checkpoints with hashed files)"
                        if self.monitor.strict_targets else "") + ": an operator must decide")}
        plan.update({"incident": pending["id"] if pending else None,
                     "action": pending["action"] if pending else "resume",
                     "classification": pending.get("classification") if pending else None,
                     "checks": checks, "enforced": not self.monitor.shadow, "pending": pending,
                     "restarted_process": True})
        self._flush()
        self._write("recovery_plan", self._step, plan)
        return plan

    def _log_targets(self) -> dict:
        """From the audit log: its checkpoints (with file hashes, minus rejected ones) and
        the recovery the last process decided but did not complete."""
        ckpts, snaps, incidents, resolved = [], {}, {}, set()
        find = lambda s, pth: next((c for c in reversed(ckpts) if c["step"] == s and _same_path(c["path"], pth)),  # noqa: E731
                                   None)
        active_incident = None
        for r in read(self.audit_path):
            k, d = r["kind"], r["data"]
            if k == "header":
                active_incident = None
            elif k == "checkpoint":
                record = dict(d["record"])
                # Older logs omitted the marker even though the live policy set it.
                record.setdefault("during_incident", active_incident)
                ckpts.append(record)
                snaps[(d["record"]["step"], str(d["record"]["path"]))] = list(ckpts)
            elif k == "checkpoint_file" and find(d["checkpoint_step"], d["path"]) is not None:
                find(d["checkpoint_step"], d["path"])["file"] = d["file"]
            elif k == "checkpoint_rejected" and find(d["checkpoint_step"], d["path"]) is not None:
                find(d["checkpoint_step"], d["path"])["rejected"] = d["why"]
            elif k == "incident":
                incidents[d["id"]] = d
                if d["status"] in ("open", "action_required"):
                    active_incident = d["id"]
                elif active_incident == d["id"]:
                    active_incident = None
            elif k == "restore":          # the monitor as it was when that checkpoint was saved
                ckpts = list(snaps.get((d["checkpoint_step"], str(d["checkpoint_path"])), ckpts))
            elif k == "resume":           # later checkpoints belong to the abandoned trajectory
                active_incident = None
                resolved.update(d.get("resolves", []))
                ckpts = [c for c in ckpts if c["step"] <= r["step"]]
            elif k == "heal":             # a verified heal resolves a restart; checkpoints stay
                resolved.update(d.get("resolves", []))
                if active_incident in d.get("resolves", []):
                    active_incident = None
        pending = max((i for i in incidents.values() if i["status"] == "action_required" and i["id"] not in resolved
                       and i["action"] in ("rollback", "restart", "stop")), key=lambda i: i["id"], default=None)
        before = math.inf
        if pending is not None:
            before = (pending.get("rollback_to") or {}).get("step", -1)
        ok = [c for c in ckpts if c["step"] <= before and c.get("during_incident") is None and not c.get("rejected")]
        if self.monitor.strict_targets:
            ok = [c for c in ok if c.get("complete") is True and (c.get("file") or {}).get("exists")]
        tier = lambda c: 0 if c.get("verified") and c.get("complete") else 1 if c.get("verified") else 2  # noqa: E731
        ok.sort(key=lambda c: (tier(c), -c["step"]))
        keep = ("id", "action", "classification", "opened_step", "reason", "rollback_to")
        return {"candidates": ok, "pending": {k: pending.get(k) for k in keep} if pending else None}

    def _strict(self, strict: bool | None) -> bool:
        if strict is not None:
            return bool(strict)
        if self.cfg.strict_restore is not None:
            return bool(self.cfg.strict_restore)
        return self.cfg.mode == "enforce"

    def load_checkpoint(self, target: dict, *, map_location="cpu", weights_only: bool = True,
                        require_hash: bool = True) -> dict:
        """Load a single-file checkpoint for `restore()` (call on every rank), so that
        what was checked is what is loaded: the file is read once, those bytes are
        checked against the hash `checkpoint_saved()` recorded, and the same bytes are
        unpickled. A file swapped or changed after `plan_recovery()`'s pre-flight
        (a symlink re-pointed, a partial copy) is refused instead of loaded.

        `target`: the plan from `plan_recovery()` or a checkpoint record. With
        `weights_only` (the default) nothing but tensors, containers and NumPy arrays
        can be unpickled; `weights_only=False` is arbitrary code execution for a
        malicious file: use it only for checkpoints you trust. The whole file is held
        in memory while it is unpickled. A refusal rejects the checkpoint and re-targets
        the open incident, on every rank. A checkpoint directory (DeepSpeed) is loaded
        by its framework: the pre-flight hash is its check."""
        tgt = target if "path" in target else target.get("target")
        if tgt is None:
            raise CheckpointError(f"no checkpoint to load: {target.get('reason', 'no target')}")
        err, obj = None, None
        try:
            p = Path(tgt["path"])
            if not p.is_file():
                raise CheckpointError(f"{p} is not a checkpoint file (directories are loaded by their framework)")
            data = p.read_bytes()
            f = tgt.get("file") or {}
            if f.get("sha256"):
                inner = hashlib.sha256(data).hexdigest()
                if hashlib.sha256(f"{p.name}\0{inner}\n".encode()).hexdigest() != f["sha256"]:
                    raise CheckpointError(f"checkpoint file changed since it was saved ({len(data)} bytes now, "
                                          f"{f.get('bytes')} when saved)")
            elif require_hash:
                raise CheckpointError("no file hash was recorded for this checkpoint (call checkpoint_saved() after "
                                      "saving), so its contents cannot be checked")
            obj = _torch_load_weights_only(data, map_location) if weights_only else \
                torch.load(io.BytesIO(data), map_location=map_location, weights_only=False)
            if not isinstance(obj, dict):
                raise CheckpointError("expected a RunGuard checkpoint dictionary")
            del data
        except CheckpointError as e:
            err = str(e)
        except Exception as e:  # noqa: BLE001 - I/O and deserialization can fail on just one rank
            err = f"{type(e).__name__}: {e}"
        errs = self._agree([err] if err is not None else [])
        if errs:
            why = "load refused: " + "; ".join(errs)
            self._reject(tgt["step"], tgt["path"], why)
            raise CheckpointError(why)
        return obj

    def _reject(self, step, path, why: str) -> None:
        self.monitor.reject_checkpoint(step, path, why)
        self._flush()
        self._write("checkpoint_rejected", step, {"checkpoint_step": step, "path": path, "why": why})

    def _payload_problems(self, payload: dict, objs: dict, saved: dict, same_world: bool,
                          expect_identical: bool) -> list[str]:
        """Why this payload cannot be restored completely and exactly, found before
        anything is loaded: a missing or unrestorable component, another world size or
        CUDA device topology, or a component that differs from the manifest digest
        recorded when it was saved (corrupted or edited)."""
        probs = []
        idx = lambda ds: self.rank if len(ds) == self.world else 0   # noqa: E731
        for name, obj in objs.items():
            if name not in payload:
                if obj is not None:
                    probs.append(f"{name}: the run has one, the checkpoint does not")
            elif obj is None:
                probs.append(f"{name}: saved, but no object was given to restore it into")
            elif saved.get(name) and digest(payload[name]) != saved[name][idx(saved[name])]:
                probs.append(f"{name}: differs from the digest recorded when it was saved")
            else:
                why = _shape_mismatch(name, payload[name], obj)
                if why:
                    probs.append(f"{name}: {why}")
        if payload.get("world_size", self.world) != self.world:
            probs.append(f"world size: saved with {payload.get('world_size')} ranks, running on {self.world} "
                         f"(per-rank RNG and data positions cannot be mapped)")
        for name in ("rng", "data"):
            if name not in payload:
                probs.append(f"{name}: not saved")
            elif same_world:
                st = payload[name][self.rank]
                if saved.get(name) and digest(to_cpu(st)) != saved[name][idx(saved[name])]:
                    probs.append(f"{name}: differs from the digest recorded when it was saved")
                if name == "rng" and expect_identical:
                    why = cuda_rng_mismatch(st)
                    if why:
                        probs.append(f"rng: {why}; the restored run could not repeat the original")
        return probs

    def _agree(self, probs: list[str]) -> list[str]:
        """Every rank's problems, on every rank: all refuse together or none does."""
        everyone = self._gather_obj(probs)
        if self.world == 1:
            return probs
        return [f"rank {r}: {x}" for r, ps in enumerate(everyone) for x in ps]

    def restore(self, payload: dict, path=None, *, model=None, optimizer=None, scheduler=None, scaler=None,
                reposition=None, expect_identical: bool = True, load_monitor: bool | None = None,
                strict: bool | None = None) -> dict:
        """Load a `capture()` payload (call on every rank): every component given,
        this rank's RNG; verify each against its digest; then `on_resume()`.
        Returns {"data": this rank's data_state, "components": checks, "incomplete": [...],
        "verified": bool, "strict": bool, "resume": ...}.

        Strict (default in enforce mode, `Config.strict_restore`): the restore must be
        complete and verified before the incident it answers is closed. Checked before
        loading: every component the run has is in the checkpoint and has an object to
        go into, the world size and CUDA device topology match, and every component
        equals its manifest digest. Checked after loading: every component reads back
        as saved, and the optimizer state matches the fingerprint taken at save. Any
        problem on any rank: the checkpoint is rejected, the incident re-targeted, and
        `RestoreError` raised on every rank. Not strict: the restore goes ahead and the
        problems are reported in `incomplete` (shadow mode's default).

        A data pipeline is restored only as far as `data_state` captures it (sampler
        position, epoch, your generators' states): RunGuard cannot see inside it. The
        rollback check (the losses after the restore against the original run's) is
        the end-to-end test of whether it was complete.

        `reposition(data_state)`, if given, is called before the RNG is restored:
        repositioning a data pipeline can consume the global RNG (a torch DataLoader
        created without `generator=` draws its base seed from it on every
        `iter()`), and done after the restore that draw would shift every later
        dropout mask. Without it, reposition the data yourself from the returned
        `data` before training resumes, in a way that does not touch the global RNG.
        `expect_identical=False` if you changed something on purpose (the
        rollback check is then skipped, and a CUDA RNG topology change is accepted)."""
        strict = self._strict(strict)
        rg = payload.get("runguard") or {}
        rec = rg.get("checkpoint") or {}
        step = int(payload.get("step", rec.get("step")))
        path = str(path) if path is not None else rec.get("path")
        model = self.model if model is None else model
        optimizer = self.opt if optimizer is None else optimizer
        objs = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "scaler": scaler}
        saved = rec.get("components") or {}
        same_world = payload.get("world_size", self.world) == self.world
        if load_monitor is None:
            load_monitor = self.monitor.n_steps == 0
        if strict:
            probs = self._payload_problems(payload, objs, saved, same_world, expect_identical)
            if load_monitor and rg:
                status, problem, _ = self._state_in_log(rg)
                if status in ("mismatch", "unrecorded"):
                    probs.append(f"runguard state: {problem}")
            pre = self._agree(probs)
            if pre:
                self._reject(step, path, "restore refused before loading: " + "; ".join(pre))
                raise RestoreError(pre)

        def check(name, obj) -> str:
            ds = saved.get(name)
            if not ds:
                return "loaded (no digest saved)"
            mine = ds[self.rank if len(ds) == self.world else 0]
            return "match" if digest(obj) == mine else "MISMATCH: differs from what was saved"

        out, callback_failures = {}, []
        for name, obj in objs.items():
            if name not in payload:
                out[name] = "not saved" if obj is None else "NOT SAVED: the run has one, the checkpoint does not"
            elif obj is None:
                out[name] = "saved, not restored (no object given)"
            else:
                try:
                    obj.load_state_dict(payload[name])
                except Exception as e:  # noqa: BLE001 - reported per component; strict mode refuses below
                    out[name] = f"NOT restored: load_state_dict raised {type(e).__name__}: {str(e)[:300]}"
                    continue
                out[name] = check(name, obj.state_dict())
        data_state = None
        if "data" in payload:
            if same_world:
                data_state = to_cpu(payload["data"][self.rank])
                out["data"] = check("data", data_state) + (" (repositioned)" if reposition is not None else
                                                           " (returned to the caller to reposition the data)")
                if reposition is not None:
                    try:
                        reposition(data_state)   # before the RNG: repositioning may draw from it
                    except Exception as e:  # noqa: BLE001 - report through the post-restore agreement
                        out["data"] = f"NOT restored: reposition raised {type(e).__name__}: {e}"
                        callback_failures.append("data")
            else:
                out["data"] = f"NOT restored: saved for {payload.get('world_size')} ranks, running on {self.world}"
        else:
            out["data"] = "NOT SAVED: the data position after the restore is not the original one"
        if "rng" in payload:
            if same_world:
                st = payload["rng"][self.rank]
                try:
                    probs = restore_rng(st)
                    base = check("rng", st)
                    if probs and expect_identical:
                        out["rng"] = f"PARTIAL ({base}): {'; '.join(probs)}"
                    else:
                        out["rng"] = base + (f" ({'; '.join(probs)}; accepted: expect_identical=False)" if probs else "")
                except Exception as e:  # noqa: BLE001 - report through the post-restore agreement
                    out["rng"] = f"NOT restored: restore_rng raised {type(e).__name__}: {e}"
                    callback_failures.append("rng")
            else:
                out["rng"] = f"NOT restored: saved for {payload.get('world_size')} ranks, running on {self.world}"
        else:
            out["rng"] = "NOT SAVED"
        fp_check = self._fingerprint_check(rec, self._saved_fingerprint(rg, rec))
        problems = restore_problems(out) + ([] if fp_check.startswith("loaded state matches") else ["fingerprint"])
        post = self._agree([f"{k}: {out.get(k, fp_check)}" for k in (problems if strict else callback_failures)])
        if post:
            self._reject(step, path, "restore refused after loading: " + "; ".join(post))
            raise RestoreError(post, out, loaded=True)
        if load_monitor and rg:
            self.load_state_dict(rg, require_logged=strict)
        res = self.on_resume(step, path, expect_identical=expect_identical, components=out, _check=fp_check)
        return {"data": data_state, "components": out, "incomplete": restore_problems(out),
                "verified": res["verified"] and not restore_problems(out), "strict": strict, "resume": res}

    def _saved_fingerprint(self, rg: dict, rec: dict) -> dict | None:
        """This rank's optimizer-state fingerprint taken when checkpoint `rec` was saved:
        from memory, or from the RunGuard state stored in the checkpoint."""
        if rec and (rec.get("step"), rec.get("path")) in self._fps:
            return self._fps[(rec["step"], rec["path"])]
        by_rank = rg.get("fingerprints_by_rank")
        if by_rank and rg.get("world_size", len(by_rank)) == self.world and self.rank < len(by_rank):
            return by_rank[self.rank]
        if rg.get("rank", self.rank) == self.rank or not self.sharded:
            return rg.get("fingerprint")   # this rank's own, or replicas (identical state)
        return None                        # another rank's partition: the per-rank sha256 in the record

    def _fingerprint_check(self, rec: dict | None, saved: dict | None) -> str:
        fp_now = self.integrity.fingerprint()
        if saved is not None:
            diff = compare_fingerprints(saved["tensors"], fp_now["tensors"])
            return "loaded state matches the saved fingerprint" if not diff else \
                f"loaded state differs from the saved fingerprint in {len(diff)} tensors: {diff[:5]}"
        if rec and self.rank < len(rec.get("sha256", [])):
            return ("loaded state matches the saved fingerprint (exact)" if rec["sha256"][self.rank] == fp_now["sha256"]
                    else "loaded state's fingerprint differs from the saved one (exact sha256 compare)")
        return "no fingerprint recorded for this checkpoint"

    def state_dict(self, checkpoint: dict | None = None, fingerprint: dict | None = None,
                   fingerprints_by_rank: list | None = None) -> dict:
        """RunGuard's state for a checkpoint. Under sharding it carries every
        rank's fingerprint, so a checkpoint whose client state was saved by one
        rank (DeepSpeed) still verifies each rank's partition."""
        blob = pickle.dumps(self.monitor)
        return {"version": __version__, "monitor": blob, "monitor_sha256": hashlib.sha256(blob).hexdigest(),
                "checkpoint": checkpoint, "fingerprint": fingerprint, "fingerprints_by_rank": fingerprints_by_rank,
                "rank": self.rank, "world_size": self.world}

    def _state_in_log(self, sd: dict) -> tuple[str, str | None, dict]:
        """Whether RunGuard state `sd` is the one the audit log recorded for its checkpoint.
        Returns (status, problem, the log's record); status is "recorded", "no_log" (no
        audit log to ask), "unrecorded" (the log has no record of it: another run's
        checkpoint, a fresh log) or "mismatch" (not what the log recorded, or not its own
        hash). Collective: call on every rank."""
        rec = sd.get("checkpoint") or {}
        mine = (self.audit is not None,
                self._checkpoint_from_log(rec.get("step"), rec.get("path")) if rec else None) \
            if self.rank == 0 else None
        has_log, logged = self._gather_obj(mine)[0]
        logged = logged or {}
        if hashlib.sha256(sd["monitor"]).hexdigest() != sd["monitor_sha256"]:
            return "mismatch", "RunGuard state does not match its own hash", {}
        known = logged.get("monitor_sha256")
        if not has_log:
            return "no_log", None, logged
        if not known:
            return "unrecorded", (f"the audit log has no record of the RunGuard state for checkpoint step "
                                  f"{rec.get('step')}: it was not saved by this run"), logged
        if sd["monitor_sha256"] not in known:
            return "mismatch", (f"RunGuard state in this checkpoint is not the one the audit log recorded for it "
                                f"(step {rec.get('step')})"), logged
        return "recorded", None, logged

    def load_state_dict(self, sd: dict, *, require_logged: bool | None = None) -> None:
        """Restore the policy / detector saved with a checkpoint (new process).

        The state is a pickle, so it is loaded only if (1) it matches its own hash,
        (2) the audit log recorded that hash for this checkpoint, and (3) it references
        nothing but RunGuard's own state classes, deque and NumPy arrays
        (`_StateUnpickler`), so a crafted pickle cannot run code. A state the log
        recorded differently is always refused. A state the log has no record of
        (another run's checkpoint, a fresh log) is refused when `require_logged`
        (default: strict restore, i.e. enforce mode), else loaded and logged as such.
        Without an audit log (2) cannot be checked. The checkpoint file itself is a
        torch pickle: load it with `load_checkpoint()` (weights_only)."""
        require_logged = self._strict(None) if require_logged is None else require_logged
        status, problem, logged = self._state_in_log(sd)
        if status == "mismatch" or (status == "unrecorded" and require_logged):
            raise ValueError(problem + ": refusing to load it")
        rec = sd.get("checkpoint") or {}
        mon = _load_state(sd["monitor"])
        known_id = max([i.id for i in self.monitor.incidents] + [0])
        mon.next_id = max(mon.next_id, known_id + 1, self._max_logged_incident() + 1)
        self.monitor = mon
        fp = self._saved_fingerprint(sd, rec)
        if fp is not None and rec:
            self._fps[(rec["step"], rec["path"])] = fp
        ref = None
        if rec:
            ref = self._reference_from_log(rec["step"], rec["path"]) if self.rank == 0 else None
            ref = self._gather_obj(ref)[0]
            if ref:
                self.monitor.set_reference(rec["step"], rec["path"], ref)
        self._prev_key = None
        self._flush()
        self._write("restore", rec.get("step"), {"checkpoint_step": rec.get("step"), "checkpoint_path": rec.get("path"),
                                                  "monitor_sha256": sd["monitor_sha256"], "state_in_log": status,
                                                  "reference": ref})
        # the state was pickled before the file was hashed: re-attach the hash the log holds, so
        # this checkpoint stays a usable (hashed) recovery target in the new process
        info = logged.get("file")
        if rec and info:
            self.monitor.checkpoint_file(rec["step"], rec["path"], info)
            self._write("checkpoint_file", rec["step"], {"checkpoint_step": rec["step"], "path": rec["path"],
                                                         "file": info, "from_log": True})

    def _checkpoint_from_log(self, step, path) -> dict | None:
        """What the audit log recorded for checkpoint (step, path): RunGuard-state hashes and file hash."""
        if self.audit is None:
            return None
        out = None
        for r in read(self.audit_path):
            d = r["data"]
            if r["kind"] == "checkpoint" and d["record"]["step"] == step and _same_path(d["record"]["path"], path):
                out = {"monitor_sha256": d.get("monitor_sha256"), "file": None}
            elif out is not None and r["kind"] == "checkpoint_file" and d["checkpoint_step"] == step and \
                    _same_path(d["path"], path):
                out["file"] = d["file"]
        return out

    def _reference_from_log(self, step: int, path: str) -> list | None:
        """The losses logged after checkpoint (step, path) in the run that saved
        it (until that run restored or resumed elsewhere): the rollback check's
        reference when the restore happens in a new process."""
        if self.audit is None:
            return None
        out, active, onset = [], False, math.inf
        for r in read(self.audit_path):
            if r["kind"] == "checkpoint" and r["data"]["record"]["step"] == step and \
                    _same_path(r["data"]["record"]["path"], path):
                out, active, onset = [], True, math.inf
            elif r["kind"] in ("restore", "resume"):
                active = False
            elif active and r["kind"] == "telemetry":
                out += [(s["step"], s["loss"]) for s in r["data"]["steps"] if s["step"] > step]
            elif active and r["kind"] == "incident" and r["data"].get("action") in ("rollback", "restart", "stop"):
                # the trajectory went wrong from here (or from the last step known good, when the
                # fault was found late): only the losses before it are a reference
                onset = min(onset, trusted_until(r["data"]))
        out = [(s, l) for s, l in out if l is not None and math.isfinite(l) and s < onset]
        return out[: self.cfg.policy.repro_steps + self.cfg.policy.repro_extend] or None

    def _max_logged_incident(self) -> int:
        m = 0
        if self.audit is not None:
            for r in read(self.audit_path):
                if r["kind"] == "incident":
                    m = max(m, int(r["data"]["id"]))
        if self.dist:
            m = max(self._gather_obj(m))
        return m

    def on_resume(self, step: int, path: str | None = None, expect_identical: bool = True,
                  components: dict | None = None, _check: str | None = None) -> dict:
        """After loading model + optimizer from a checkpoint: verify the loaded
        state against the fingerprint taken when it was saved, close the
        incident that asked for it, and start the rollback check (the next
        losses against the original run's). `restore()` calls this, after its
        own checks; called directly, nothing is refused: `verified` reports it."""
        rec = next((c for c in reversed(self.monitor.checkpoints) if path is not None and c["path"] == str(path)), None)
        check = _check if _check is not None else \
            self._fingerprint_check(rec, self._fps.get((rec["step"], rec["path"])) if rec else None)
        checks = self._gather_obj(check)
        ok = all(c.startswith("loaded state matches") for c in checks)
        self.integrity.reset()  # the state was rewritten by the restore: not a between-step change
        resolved = self.monitor.resume(int(step), rec, expect_identical)
        resolves = sorted({*([resolved.id] if resolved is not None else []), *self._pending_from_log})
        self._pending_from_log = []
        self.stats.reset_history()
        self._prev_key = None
        self._step = int(step)
        self._flush()
        data = {"record": rec, "path": None if path is None else str(path), "fingerprint_check": checks,
                "verified": ok, "resolves": resolves, "expect_identical": bool(expect_identical),
                "components": components, "incomplete": restore_problems(components) if components else None}
        self._write("resume", int(step), data)
        if resolved is not None:
            self._write("incident", int(step), resolved.to_dict())
        self._log_rollback_check()
        return data

    def on_heal(self, step: int, *, verified: bool, source: dict | None = None, problems: list | None = None,
                components: dict | None = None, trajectory: list | None = None) -> dict:
        """This replica's state was replaced by a peer's (a TorchFT heal), not loaded
        from a checkpoint of its own. The integrity reference is dropped (the parameters
        changed outside an optimizer step). If the heal was `verified`, a pending
        `restart` (the replica left to be healed: an incident of this process or one
        the previous process logged) is resolved; a pending rollback or stop is not.
        No rollback check follows. Writes a `heal` record. Not a collective: call it on
        the healed rank, from the main thread."""
        self.integrity.reset()
        self.stats.reset_history()
        resolved = self.monitor.heal(int(step), source) if verified else None
        resolves = [resolved.id] if resolved is not None else []
        if verified:
            acts = getattr(self, "_pending_actions", {})
            restart = [i for i in self._pending_from_log if acts.get(i) == "restart"]
            resolves = sorted({*resolves, *restart})
            self._pending_from_log = [i for i in self._pending_from_log if i not in restart]
        self._prev_key = None
        self._flush()
        data = {"verified": bool(verified), "source": source, "problems": list(problems or []), "resolves": resolves,
                "components": components, "trajectory": list(trajectory or [])}
        self._write("heal", int(step), data)
        if resolved is not None:
            self._write("incident", int(step), resolved.to_dict())
        return data

    # -- end -------------------------------------------------------------------------------
    def _summary(self) -> dict:
        mon = self.monitor
        return {"steps": mon.n_steps, "alarms": mon.n_alarms, "incidents": len(mon.incidents),
                "open_incident": mon.open.id if mon.open else None,
                "final_action": self.decision.action if self.decision else None,
                "integrity_checked_steps": self.integrity.checked_steps,
                "integrity_violations": len(self.integrity.violations),
                "integrity": self.integrity.coverage()}

    def exit_for_restart(self, report: dict | None = None, code: int = EXIT_RESTART) -> None:
        """End this process so that an external supervisor restarts the job: torchrun
        (`--max-restarts`), Slurm (`--requeue`), a Kubernetes Job, TorchElastic.

        RunGuard diagnoses a dead or hung rank (liveness.py) but cannot make a process
        group whose collective is blocked usable again, and it restarts nothing. This
        flushes the audit log, records why (`report`, e.g. a stall or failure report),
        and calls `os._exit(code)`: no Python cleanup, because a normal exit can block
        forever in the process group's destructor. The restarted job, on the same audit
        log, resumes with `resume_plan()` / `load_checkpoint()` / `restore()`."""
        try:
            self._flush()
            self._write("close", self._step, self._summary() | {"exit_for_restart": True, "exit_code": int(code),
                                                                 "report": report})
            if self.audit is not None:
                self.audit.close()
        finally:
            os._exit(int(code))

    def close(self, report: bool = True) -> Path | None:
        if self.closed:
            return None
        self._flush()
        self._write("close", self._step, self._summary())
        if self.liveness is not None:
            self.liveness.stop()
        self.integrity.remove()
        self.stats.remove()
        self.closed = True
        out = None
        if self.audit is not None:
            self.audit.close()
            if report:
                from .report import write_report
                out = write_report(self.audit_path, self.report_path)
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def incidents(self):
        return self.monitor.incidents
