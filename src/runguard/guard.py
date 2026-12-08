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
from .policy import Decision, Monitor, StepInput
from .state import COMPONENTS, REQUIRED, capture_rng, digest, restore_rng, to_cpu
from .telemetry import OptimStats


class RunGuardHalt(RuntimeError):
    def __init__(self, decision: Decision):
        super().__init__(f"RunGuard: {decision.action} at step {decision.step}: {decision.reason}")
        self.decision = decision


def restore_problems(components: dict | None) -> list[str]:
    """Components a restore did not bring back as saved: not restored, not saved
    although the run has one, or a digest mismatch. Empty means complete."""
    ok = ("match", "not saved", "loaded")
    return sorted(k for k, v in (components or {}).items() if not str(v).startswith(ok))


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
        self._write("header", None, {
            "runguard": __version__, "torch": torch.__version__, "run_name": run_name, "meta": meta or {},
            "world_size": self.world, "sharded": sharded, "replica_check": self.replica_check,
            "optimizer": type(optimizer).__name__, "in_step_invariants": self.integrity.in_step_supported,
            "mode": self.cfg.mode,
            "continues_log": self.audit is not None and self.audit.seq > 0,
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
        for r in read(self.audit_path):
            if r["kind"] == "incident":
                last[r["data"]["id"]] = r["data"]["status"]
            elif r["kind"] == "resume":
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
        local = self._param_sums().to(self._device())
        bufs = [torch.empty_like(local) for _ in range(self.world)]
        self.dist.all_gather(bufs, local, group=self.pg)
        ref = bufs[0]
        bad = []
        for r, b in enumerate(bufs[1:], 1):
            same = (b == ref) | (torch.isnan(b) & torch.isnan(ref))
            if not bool(same.all()):
                bad.append(r)
        return bad

    # -- training-loop API ---------------------------------------------------------------
    def after_backward(self) -> None:
        """Optional, after backward and before clipping: pre-clip per-tensor gradient norms."""
        self.stats.capture_grads()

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
                        violations=violations, replica_checked=replica_checked, replica_mismatch=mismatch)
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
        rec = {"step": int(step), "path": str(path), "sha256": [r["sha256"] for r in allr], "verified": verified,
               "why": "saved state equals the last integrity-checked, violation-free optimizer state on every rank"
               if verified else "integrity check at this step not clean or not run (integrity_every > 1?)"}
        if manifest is not None:
            rec.update({"complete": manifest["complete"], "missing": manifest["missing"],
                        "components": manifest["components"]})
        self._fps[(int(step), str(path))] = fp
        while len(self._fps) > 5:
            self._fps.pop(next(iter(self._fps)))
        self.monitor.checkpoint(rec)
        self._flush()
        self._write("checkpoint", step, {"record": rec})
        by_rank = [r["fingerprint"] for r in allr] if self.sharded else None
        return self.state_dict(rec, fp, by_rank)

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
                now = hash_path(tgt["path"])
                if not now["exists"]:
                    ok, why = False, "checkpoint file(s) not found"
                elif now["sha256"] != f["sha256"]:
                    ok, why = False, (f"checkpoint file(s) changed since they were saved (sha256 {now['sha256'][:12]} "
                                      f"!= {f['sha256'][:12]}, {now['bytes']} vs {f['bytes']} bytes)")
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
        while True:
            tgt = inc.rollback_to
            if tgt is None:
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
        plan.update({"incident": inc.id, "action": inc.action, "classification": inc.classification,
                     "checks": checks, "enforced": not self.monitor.shadow})
        self._flush()
        self._write("recovery_plan", self._step, plan)
        return plan

    def restore(self, payload: dict, path=None, *, model=None, optimizer=None, scheduler=None, scaler=None,
                reposition=None, expect_identical: bool = True, load_monitor: bool | None = None) -> dict:
        """Load a `capture()` payload (call on every rank): every component given,
        this rank's RNG; verify each against its digest; then `on_resume()`.
        Returns {"data": this rank's data_state, "components": checks, "resume": ...}.

        `reposition(data_state)`, if given, is called before the RNG is restored:
        repositioning a data pipeline can consume the global RNG (a torch DataLoader
        created without `generator=` draws its base seed from it on every
        `iter()`), and done after the restore that draw would shift every later
        dropout mask. Without it, reposition the data yourself from the returned
        `data` before training resumes, in a way that does not touch the global RNG.
        `expect_identical=False` if you changed something on purpose (the
        rollback check is then skipped)."""
        rg = payload.get("runguard") or {}
        rec = rg.get("checkpoint") or {}
        step = int(payload.get("step", rec.get("step")))
        path = str(path) if path is not None else rec.get("path")
        model = self.model if model is None else model
        optimizer = self.opt if optimizer is None else optimizer
        saved = rec.get("components") or {}
        same_world = payload.get("world_size", self.world) == self.world

        def check(name, obj) -> str:
            ds = saved.get(name)
            if not ds:
                return "loaded (no digest saved)"
            idx = self.rank if len(ds) == self.world else 0
            return "match" if digest(obj) == ds[idx] else "MISMATCH: differs from what was saved"

        out = {}
        for name, obj in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
            if name not in payload:
                out[name] = "not saved" if obj is None else "NOT SAVED: the run has one, the checkpoint does not"
            elif obj is None:
                out[name] = "saved, not restored (no object given)"
            else:
                obj.load_state_dict(payload[name])
                out[name] = check(name, obj.state_dict())
        data_state = None
        if "data" in payload:
            if same_world:
                data_state = to_cpu(payload["data"][self.rank])
                if reposition is not None:
                    reposition(data_state)       # before the RNG: repositioning may draw from it
                out["data"] = check("data", data_state) + (" (repositioned)" if reposition is not None else
                                                           " (returned to the caller to reposition the data)")
            else:
                out["data"] = f"NOT restored: saved for {payload.get('world_size')} ranks, running on {self.world}"
        else:
            out["data"] = "NOT SAVED: the data position after the restore is not the original one"
        if "rng" in payload:
            if same_world:
                st = payload["rng"][self.rank]
                notes = restore_rng(st)
                out["rng"] = check("rng", st) + (f" ({'; '.join(notes)})" if notes else "")
            else:
                out["rng"] = f"NOT restored: saved for {payload.get('world_size')} ranks, running on {self.world}"
        else:
            out["rng"] = "NOT SAVED"
        if load_monitor is None:
            load_monitor = self.monitor.n_steps == 0
        if load_monitor and rg:
            self.load_state_dict(rg)
        res = self.on_resume(step, path, expect_identical=expect_identical, components=out)
        return {"data": data_state, "components": out, "incomplete": restore_problems(out), "resume": res}

    def state_dict(self, checkpoint: dict | None = None, fingerprint: dict | None = None,
                   fingerprints_by_rank: list | None = None) -> dict:
        """RunGuard's state for a checkpoint. Under sharding it carries every
        rank's fingerprint, so a checkpoint whose client state was saved by one
        rank (DeepSpeed) still verifies each rank's partition."""
        blob = pickle.dumps(self.monitor)
        return {"version": __version__, "monitor": blob, "monitor_sha256": hashlib.sha256(blob).hexdigest(),
                "checkpoint": checkpoint, "fingerprint": fingerprint, "fingerprints_by_rank": fingerprints_by_rank,
                "rank": self.rank, "world_size": self.world}

    def load_state_dict(self, sd: dict) -> None:
        """Restore the policy / detector saved with a checkpoint (new process).
        Only load state you saved yourself: it is a pickle."""
        if hashlib.sha256(sd["monitor"]).hexdigest() != sd["monitor_sha256"]:
            raise ValueError("RunGuard state does not match its hash")
        mon = pickle.loads(sd["monitor"])
        known = max([i.id for i in self.monitor.incidents] + [0])
        logged = self._max_logged_incident()
        mon.next_id = max(mon.next_id, known + 1, logged + 1)
        self.monitor = mon
        rec = sd.get("checkpoint") or {}
        by_rank = sd.get("fingerprints_by_rank")
        if by_rank and sd.get("world_size", len(by_rank)) == self.world and self.rank < len(by_rank):
            fp = by_rank[self.rank]
        elif sd.get("rank", self.rank) == self.rank or not self.sharded:
            fp = sd.get("fingerprint")  # this rank's own, or replicas (identical state)
        else:
            fp = None  # another rank's partition: fall back to the per-rank sha256 in the record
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
                                                  "monitor_sha256": sd["monitor_sha256"], "reference": ref})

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
                # the trajectory went wrong from here: only the losses before it are a reference
                onset = min(onset, int(r["data"]["opened_step"]))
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
                  components: dict | None = None) -> dict:
        """After loading model + optimizer from a checkpoint: verify the loaded
        state against the fingerprint taken when it was saved, close the
        incident that asked for it, and start the rollback check (the next
        losses against the original run's). `restore()` calls this."""
        rec = next((c for c in reversed(self.monitor.checkpoints) if path is not None and c["path"] == str(path)), None)
        fp_now = self.integrity.fingerprint()
        check = "no fingerprint recorded for this checkpoint"
        saved = self._fps.get((rec["step"], rec["path"])) if rec else None
        if saved is not None:
            diff = compare_fingerprints(saved["tensors"], fp_now["tensors"])
            check = "loaded state matches the saved fingerprint" if not diff else \
                f"loaded state differs from the saved fingerprint in {len(diff)} tensors: {diff[:5]}"
        elif rec is not None and self.rank < len(rec.get("sha256", [])):
            check = ("loaded state matches the saved fingerprint (exact)" if rec["sha256"][self.rank] == fp_now["sha256"]
                     else "loaded state's fingerprint differs from the saved one (exact sha256 compare)")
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

    # -- end -------------------------------------------------------------------------------
    def close(self, report: bool = True) -> Path | None:
        if self.closed:
            return None
        self._flush()
        mon = self.monitor
        summary = {"steps": mon.n_steps, "alarms": mon.n_alarms, "incidents": len(mon.incidents),
                   "open_incident": mon.open.id if mon.open else None,
                   "final_action": self.decision.action if self.decision else None,
                   "integrity_checked_steps": self.integrity.checked_steps,
                   "integrity_violations": len(self.integrity.violations)}
        self._write("close", self._step, summary)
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
