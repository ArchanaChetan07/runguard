"""DeepSpeed integration.

    engine, *_ = deepspeed.initialize(model=model, config=ds_config, ...)
    guard = DeepSpeedGuard(engine, Config.default(), audit_path="runs/x/runguard.jsonl")
    for batch in loader:
        loss = engine(batch)
        engine.backward(loss)
        engine.step()
        d = guard.step(loss)             # None between accumulation boundaries
        if d is not None and d.halt:
            ...                          # guard.load_checkpoint(plan=guard.plan_recovery())
        if engine.global_steps % 1000 == 0 and guard.at_boundary:
            guard.save_checkpoint(save_dir, data_state=loader_state)   # + every rank's RNG and data position
    guard.close()

Recovering (every rank): `plan = guard.plan_recovery()` checks the target's
files against the hash taken at save time; `guard.load_checkpoint(plan=plan)`
rechecks the target and loads through DeepSpeed, restores this rank's RNG, verifies model /
optimizer partition / scheduler digests, and leaves this rank's data position
in `guard.data_state`.

What is monitored where:

  ZeRO 0 (no partitioning)   integrity on the full optimizer state, all statistics
  ZeRO 1 / 2                 each rank checks the invariants of its own partition
                             of the fp32 master weights and Adam moments; partial
                             sums (gnorm^2, sum v, ...) are all-reduced; gmax is
                             not available (per-tensor norms need whole tensors);
                             replica checks compare the (replicated) module weights
  ZeRO 3                     as 1/2 but no replica checks (weights are partitioned)

The gradient norm is DeepSpeed's own pre-clipping global norm
(`engine.get_global_grad_norm()`). A step DeepSpeed skips on fp16 overflow is
recorded as non-finite gradients.
"""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..guard import CheckpointError, RestoreError, RunGuard, _same_path, restore_problems
from ..policy import Decision
from ..state import capture_rng, digest, restore_rng, to_cpu


def base_optimizer(engine):
    """The optimizer that holds the Adam state (unwrap ZeRO / fp16 / bf16 wrappers)."""
    opt = engine.optimizer
    seen = set()
    while hasattr(opt, "optimizer") and id(opt) not in seen:
        seen.add(id(opt))
        inner = opt.optimizer
        if inner is None or not hasattr(inner, "state"):
            break
        opt = inner
    return opt


class DeepSpeedGuard:
    def __init__(self, engine, config: Config | None = None, audit_path="runguard/audit.jsonl", **kw):
        self.engine = engine
        stage = int(engine.zero_optimization_stage()) if hasattr(engine, "zero_optimization_stage") else 0
        base = base_optimizer(engine)
        sharded = stage >= 1
        names = None if sharded else {id(p): n for n, p in engine.module.named_parameters()}
        meta = {"framework": "deepspeed", "zero_stage": stage,
                "optimizer_wrapper": type(engine.optimizer).__name__, **kw.pop("meta", {})}
        self.guard = RunGuard(engine.module, base, config, audit_path=audit_path, names=names, sharded=sharded,
                              replica_check=kw.pop("replica_check", None if stage < 3 else False), meta=meta, **kw)
        self._last_global = engine.global_steps
        self._losses: list[float] = []
        self.at_boundary = False
        self.decision: Decision | None = None
        self.data_state = None
        self.incomplete: list | None = None
        self.base = base

    def step(self, loss) -> Decision | None:
        """Call after every `engine.step()`. Returns a decision at optimizer
        boundaries (the mean loss of the accumulated micro-batches), else None."""
        import torch
        if torch.is_tensor(loss):
            loss = float(loss.detach().float().mean().item())
        self._losses.append(loss)
        e = self.engine
        self.at_boundary = e.global_steps != self._last_global
        if not self.at_boundary:
            return None
        self._last_global = e.global_steps
        fin = [x for x in self._losses if x is not None]
        mean = sum(fin) / len(fin) if fin else None
        self._losses = []
        gn = None
        if e.was_step_applied():
            try:
                gn = e.get_global_grad_norm()
            except Exception:  # noqa: BLE001 - a norm is optional evidence
                gn = None
            gn = None if gn is None or (isinstance(gn, (int, float)) and gn < 0) else gn
        self.decision = self.guard.step(mean, e.global_steps, grad_norm=gn)
        return self.decision

    def _digests(self) -> dict:
        e = self.engine
        d = {"model": digest(e.module.state_dict()), "optimizer": digest(self.base.state_dict())}
        if getattr(e, "lr_scheduler", None) is not None and hasattr(e.lr_scheduler, "state_dict"):
            d["scheduler"] = digest(e.lr_scheduler.state_dict())
        return d

    def save_checkpoint(self, save_dir, tag=None, client_state=None, data_state=None, **kw):
        """engine.save_checkpoint plus, in client_state, RunGuard's state, every
        rank's RNG and `data_state` (dataloader position) and the digests of
        the model, this rank's optimizer partition and the scheduler. Call on
        every rank. The saved directory is then hashed for pre-flight checks."""
        e = self.engine
        g = self.guard
        tag = tag if tag is not None else f"global_step{e.global_steps}"
        path = str(Path(save_dir) / str(tag))
        rng = capture_rng()
        local = self._digests() | {"rng": digest(rng)}
        if data_state is not None:
            local["data"] = digest(data_state)
        per = g._gather_obj({"rng": rng, "data": data_state, "digests": local})
        missing = [] if all(x["data"] is not None for x in per) else ["data"]
        manifest = {"complete": not missing, "missing": missing,
                    "components": {k: [x["digests"].get(k) for x in per]
                                   for k in ("model", "optimizer", "scheduler", "rng", "data")
                                   if any(k in x["digests"] for x in per)}}
        cs = dict(client_state or {})
        cs["runguard"] = g.on_checkpoint(e.global_steps, path, manifest=manifest)
        cs["runguard_rng"] = [x["rng"] for x in per]
        cs["runguard_data"] = [x["data"] for x in per]
        cs["runguard_world_size"] = g.world
        out = e.save_checkpoint(save_dir, tag=tag, client_state=cs, **kw)
        if g.dist:
            g.dist.barrier(group=g.pg)
        g.checkpoint_saved(path)
        return out

    def plan_recovery(self) -> dict:
        return self.guard.plan_recovery()

    def resume_plan(self) -> dict:
        return self.guard.resume_plan()

    def load_checkpoint(self, load_dir=None, tag=None, restore_monitor: bool | None = None,
                        expect_identical: bool = True, reposition=None, strict: bool | None = None, *,
                        plan: dict | None = None, **kw):
        """Load through DeepSpeed (every rank), restore this rank's RNG, verify
        the loaded model / optimizer partition / scheduler / RNG / data position
        against their saved digests and the optimizer fingerprint, close the
        incident that asked for the restore and start the rollback check. This
        rank's data position is left in `self.data_state`; pass
        `reposition=loader.load_state_dict` to have it applied before the RNG is
        restored (a DataLoader draws its base seed from the global RNG when its
        iterator is created). Components not brought back as saved are listed
        in `self.incomplete`. `restore_monitor` (default: only in a fresh
        process) also restores RunGuard's detector / policy state.

        Pass `plan` from `plan_recovery()` or `resume_plan()` to load its exact
        target after rechecking the files. When complete recovery targets are
        required, a legacy path/tag call must match the current recovery target.

        Strict (default in enforce mode, as `RunGuard.restore`): a component not
        brought back as saved, or an optimizer partition that does not match its
        fingerprint, on any rank, rejects the checkpoint, keeps the incident open and
        raises `RestoreError` on every rank. DeepSpeed loads before anything can be
        checked, so the in-memory state is then partly overwritten: load another
        checkpoint (`plan_recovery()` names it) or stop."""
        e = self.engine
        g = self.guard
        if plan is not None and (load_dir is not None or tag is not None):
            raise ValueError("pass either plan or load_dir/tag")
        if plan is None and g.monitor.strict_targets:
            plan = g.plan_recovery() if g.monitor.n_steps else g.resume_plan()
        target = None
        if plan is not None:
            target = plan.get("target")
            if not plan.get("ok") or plan.get("action") == "stop" or target is None:
                raise CheckpointError(plan.get("reason") or "no usable checkpoint in the recovery plan")
            path = Path(target["path"])
            if load_dir is not None and (not _same_path(load_dir, path.parent) or
                                         (tag is not None and tag != path.name)):
                raise CheckpointError(f"requested checkpoint differs from the recovery target {path}")
            if g.monitor.strict_targets and (target.get("complete") is not True or
                                              not (target.get("file") or {}).get("sha256")):
                raise CheckpointError("enforce mode requires a complete checkpoint with hashed files")
            preflight = g._preflight(target)
            if not preflight["ok"]:
                g._reject(target["step"], target["path"], preflight["why"])
                raise CheckpointError(preflight["why"])
            load_dir, tag = str(path.parent), path.name
        elif load_dir is None:
            raise ValueError("pass a recovery plan or a DeepSpeed checkpoint directory")

        path, client_state, load_problem = None, None, []
        try:
            path, client_state = e.load_checkpoint(load_dir, tag=tag, **kw)
            if path is None and target is not None:
                load_problem = ["DeepSpeed did not load the recovery target"]
        except Exception as exc:  # noqa: BLE001 - agree on errors that DeepSpeed returns to the caller
            if target is None:
                raise
            load_problem = [f"DeepSpeed load raised {type(exc).__name__}: {exc}"]
        if target is not None:
            problems = g._agree(load_problem)
            if problems:
                why = "load refused: " + "; ".join(problems)
                g._reject(target["step"], target["path"], why)
                raise CheckpointError(why)
        elif path is None:
            return path, client_state
        tag = tag if tag is not None else Path(path).name
        cs = client_state or {}
        if restore_monitor is None:
            restore_monitor = g.monitor.n_steps == 0
        sd = cs.get("runguard")
        strict = g._strict(strict)
        if restore_monitor and sd is not None:
            if strict:
                status, problem, _ = g._state_in_log(sd)
                probs = g._agree([f"runguard state: {problem}"] if status in ("mismatch", "unrecorded") else [])
                if probs:
                    rec = sd.get("checkpoint") or {}
                    g._reject(rec.get("step", e.global_steps), rec.get("path", str(Path(load_dir) / str(tag))),
                              "restore refused after loading: " + "; ".join(probs))
                    raise RestoreError(probs, None, loaded=True)
        saved = ((sd or {}).get("checkpoint") or {}).get("components") or {}
        now = self._digests()
        comps = {}
        for k in ("model", "optimizer", "scheduler"):
            ds = saved.get(k)
            if k not in now:
                comps[k] = "not saved" if not ds else "NOT restored: no scheduler on the engine"
            elif not ds:
                comps[k] = "loaded (no digest saved)"
            else:
                comps[k] = "match" if now[k] == ds[g.rank if len(ds) == g.world else 0] else \
                    "MISMATCH: differs from what was saved"
        def check(k, obj) -> str:
            ds = saved.get(k)
            if not ds:
                return "loaded (no digest saved)"
            mine = ds[g.rank if len(ds) == g.world else 0]
            return "match" if digest(obj) == mine else "MISMATCH: differs from what was saved"

        self.data_state = None
        callback_failures = []
        same_world = cs.get("runguard_world_size", g.world) == g.world
        if cs.get("runguard_data") and same_world and cs["runguard_data"][g.rank] is not None:
            self.data_state = to_cpu(cs["runguard_data"][g.rank])
            comps["data"] = check("data", self.data_state) + (
                " (repositioned)" if reposition is not None else " (returned in guard.data_state)")
            if reposition is not None:
                try:
                    reposition(self.data_state)  # before the RNG: repositioning may draw from it
                except Exception as exc:  # noqa: BLE001 - report through the post-restore agreement
                    comps["data"] = f"NOT restored: reposition raised {type(exc).__name__}: {exc}"
                    callback_failures.append("data")
        elif not same_world:
            comps["data"] = f"NOT restored: saved for {cs.get('runguard_world_size')} ranks, running on {g.world}"
        else:
            comps["data"] = "NOT SAVED: the data position after the restore is not the original one"
        if cs.get("runguard_rng") and same_world:
            st = to_cpu(cs["runguard_rng"][g.rank])
            try:
                probs = restore_rng(st)
                base = check("rng", st)
                comps["rng"] = (f"PARTIAL ({base}): {'; '.join(probs)}" if probs and expect_identical else
                                base + (f" ({'; '.join(probs)}; accepted: expect_identical=False)" if probs else ""))
            except Exception as exc:  # noqa: BLE001 - report through the post-restore agreement
                comps["rng"] = f"NOT restored: restore_rng raised {type(exc).__name__}: {exc}"
                callback_failures.append("rng")
        elif not same_world:
            comps["rng"] = f"NOT restored: saved for {cs.get('runguard_world_size')} ranks, running on {g.world}"
        else:
            comps["rng"] = "NOT SAVED"
        self.incomplete = restore_problems(comps)
        rec = (sd or {}).get("checkpoint") or {}
        fp_check = g._fingerprint_check(rec, g._saved_fingerprint(sd or {}, rec))
        where = str(Path(load_dir) / str(tag))
        problems = [f"{k}: {comps[k]}" for k in (self.incomplete if strict else callback_failures)]
        if strict and not fp_check.startswith("loaded state matches"):
            problems.append(f"fingerprint: {fp_check}")
        agreed = g._agree(problems)
        if agreed:
            g._reject(rec.get("step", e.global_steps), rec.get("path", where),
                      "restore refused after loading: " + "; ".join(agreed))
            raise RestoreError(agreed, comps, loaded=True)
        if restore_monitor and sd is not None:
            g.load_state_dict(sd, require_logged=strict)
        g.on_resume(e.global_steps, where, expect_identical=expect_identical, components=comps, _check=fp_check)
        self._last_global = e.global_steps
        self._losses = []
        return path, client_state

    def close(self, report: bool = True):
        return self.guard.close(report)

    @property
    def incidents(self):
        return self.guard.incidents
