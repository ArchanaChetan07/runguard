"""What RunGuard checks around a TorchFT commit and a TorchFT heal.

Before the commit vote (pre-commit): the parameters and optimizer state are exactly what the
last committed step left (`AdamIntegrity.precheck`), and the averaged gradients are finite.
These can veto the step, because the update has not happened yet.

After a heal (a peer's state received through TorchFT's checkpoint transport): the peer's
manifest says its state passed RunGuard's checks at the step it was sent for; the payload
received is bit for bit the payload the peer sent; and the state loaded into this replica
matches the peer's fingerprint. A heal moves only what is registered: RNG and data position
are per replica by design and are reported as not transferred.
"""

from __future__ import annotations

import math

import torch

from ...integrity import compare_fingerprints
from ...state import digest

MANIFEST_FORMAT = 1


def precommit_problems(guard, optimizer, check_grads: bool = True) -> list[str]:
    """Problems found before the commit vote. Raises nothing it can avoid; a caller that
    catches an exception here must treat it as a problem (fail closed)."""
    probs = [f"{v.check} on {v.param}: expected {v.expected:.6g}, found {v.observed:.6g}"
             for v in guard.integrity.precheck()]
    if check_grads:
        by_dev: dict = {}
        with torch.no_grad():
            for g in optimizer.param_groups:
                for p in g["params"]:
                    if p.grad is not None and not p.grad.is_sparse:
                        by_dev.setdefault(p.grad.device, []).append(p)
            bad = []
            for ps in by_dev.values():                 # one host sync per device
                ok = torch.stack([torch.isfinite(p.grad).all() for p in ps]).cpu().tolist()
                bad += [guard.integrity.name(p) for p, good in zip(ps, ok) if not good]
        if bad:
            probs.append(f"non-finite averaged gradient in {len(bad)} tensors (e.g. {bad[:3]})")
    return probs


def build_manifest(guard, group_id: str, torchft_step: int | None, attempt: int, scheduler=None) -> dict | None:
    """What a peer healing from this replica must find: the sums of every parameter and
    optimizer-state tensor recorded after the last committed step (no extra pass over the
    tensors: `AdamIntegrity` recorded them), whether that step passed every check, and the
    scheduler's digest. None when nothing was recorded for the current step."""
    ai = guard.integrity
    ai.flush()
    if not ai._post or max(e["t"] for e in ai._post.values()) != ai.n:
        return None
    tensors = {ai.name(e["p"]): {key[0]: [e[key], e[(key[0], "A")]] for key in e
                                 if isinstance(key, tuple) and key[1] == "S"}
               for e in ai._post.values()}
    mon = guard.monitor
    open_action = mon.open is not None and mon.open.status == "action_required"
    clean = ai.last_clean_step == ai.n and not open_action and ai.state_finite is not False
    return {"format": MANIFEST_FORMAT, "group_id": str(group_id), "torchft_step": torchft_step, "attempt": attempt,
            "optimizer_step": ai.n, "clean": bool(clean), "tensors": tensors,
            "scheduler_sha256": digest(scheduler.state_dict()) if scheduler is not None else None,
            "runguard": _version()}


def initial_manifest(guard, group_id: str, torchft_step: int | None, scheduler=None) -> dict:
    """The manifest before the first committed step: the initial state's fingerprint (one pass
    over the tensors, at start-up). TorchFT's initial sync (`init_sync`) heals the other groups
    from this state at step 0; nothing has run on it yet, so there is nothing to have failed."""
    fp = guard.integrity.fingerprint()
    return {"format": MANIFEST_FORMAT, "group_id": str(group_id), "torchft_step": torchft_step, "attempt": 0,
            "optimizer_step": guard.integrity.n, "clean": True, "initial": True, "tensors": fp["tensors"],
            "scheduler_sha256": digest(scheduler.state_dict()) if scheduler is not None else None,
            "runguard": _version()}


def _version() -> str:
    from ... import __version__
    return __version__


def payload_digest(sd: dict) -> str:
    """SHA-256 over everything a heal transfers except the manifest itself."""
    return digest({k: v for k, v in sd.items() if k != "manifest"})


def manifest_problems(manifest: dict | None, received_sha256: str | None, torchft_step: int | None) -> list[str]:
    """Checks on the peer's manifest and on the bytes received, before anything is loaded."""
    if not isinstance(manifest, dict):
        return ["the peer sent no RunGuard manifest (is RunGuard running on every replica group?)"]
    probs = []
    if manifest.get("format") != MANIFEST_FORMAT:
        probs.append(f"manifest format {manifest.get('format')!r}, expected {MANIFEST_FORMAT}")
    if not manifest.get("clean"):
        probs.append(f"the peer's state at its step {manifest.get('torchft_step')} had not passed RunGuard's checks")
    if not manifest.get("tensors"):
        probs.append("the peer's manifest has no fingerprint for its step")
    if torchft_step is not None and manifest.get("torchft_step") is not None and \
            int(manifest["torchft_step"]) != int(torchft_step):
        probs.append(f"the peer's manifest is for step {manifest['torchft_step']}, the heal is to step {torchft_step}")
    if manifest.get("payload_sha256") is None:
        probs.append("the peer did not hash what it sent")
    elif received_sha256 != manifest["payload_sha256"]:
        probs.append("the state received differs from the state the peer sent (payload SHA-256 mismatch)")
    return probs


def loaded_problems(guard, manifest: dict, scheduler=None) -> list[str]:
    """After loading: this replica's parameters and optimizer state match the peer's
    fingerprint, and its scheduler matches the peer's digest."""
    fp = guard.integrity.fingerprint()
    diff = compare_fingerprints(manifest.get("tensors") or {}, fp["tensors"])
    probs = [] if not diff else [f"loaded state differs from the peer's fingerprint in {len(diff)} tensors: {diff[:5]}"]
    extra = sorted(set(fp["tensors"]) - set(manifest.get("tensors") or {}))
    if extra:
        probs.append(f"{len(extra)} tensors of this replica are missing from the peer's fingerprint: {extra[:5]}")
    want = manifest.get("scheduler_sha256")
    if want is not None:
        have = digest(scheduler.state_dict()) if scheduler is not None else None
        if have != want:
            probs.append("scheduler state differs from the peer's")
    for name, keys in fp["tensors"].items():
        for k, (s, _) in keys.items():
            if not math.isfinite(s):
                probs.append(f"non-finite {k} in {name} after the heal")
                return probs
    return probs


def quorum_check(config, manager) -> dict:
    """Can a minority of the replica groups form a quorum of its own? From the job's group
    count and the lighthouse's --min_replicas (both given in TorchFTConfig: RunGuard cannot
    read the lighthouse's setting), and the Manager's min_replica_size (the fewest participants
    a step may commit with). Returns {"ok": bool | None, "problems": [...], "notes": [...], ...};
    ok is None when the check could not be made."""
    n, lmin = config.replica_groups, config.lighthouse_min_replicas
    mmin = getattr(manager, "_min_replica_size", None)
    out = {"replica_groups": n, "lighthouse_min_replicas": lmin, "manager_min_replica_size": mmin,
           "ok": None, "problems": [], "notes": []}
    if n is None or lmin is None:
        out["notes"].append("quorum safety not checked: set TorchFTConfig.replica_groups and "
                            "lighthouse_min_replicas (the lighthouse's --min_replicas)")
        return out
    majority = n // 2 + 1
    if lmin > n:
        out["problems"].append(f"the lighthouse needs {lmin} groups for a quorum but the job has {n}: no quorum can "
                               "ever form")
    elif lmin < majority:
        out["problems"].append(
            f"the lighthouse's --min_replicas={lmin} lets a minority of the {n} groups (as few as {lmin}) form a "
            f"quorum of its own: a restarted group can split off instead of being healed. Use --min_replicas >= "
            f"{majority} (a majority); the job then waits while more than half the groups are down")
        if mmin is not None and int(mmin) >= majority:
            out["notes"].append(f"Manager(min_replica_size={mmin}) still keeps a minority quorum from committing")
        elif mmin is not None:
            out["problems"].append(f"and Manager(min_replica_size={mmin}) lets such a minority commit steps")
    out["ok"] = not out["problems"]
    return out
