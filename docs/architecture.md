# RunGuard architecture

This document explains how RunGuard is built: its components, what each one keeps and computes,
how a training step flows through them, and the formats they write. The README says what
RunGuard does and why; [`sampling.md`](sampling.md) gives the integrity guarantees and blind
spots, and [`performance.md`](performance.md) gives the cost. Names in `code` are the source's own
(`src/runguard/`).

## Contents

1. [Overview](#1-overview)
2. [One training step](#2-one-training-step)
3. [Detector](#3-detector)
4. [Integrity engine](#4-integrity-engine)
5. [Checkpoint manager](#5-checkpoint-manager)
6. [Recovery state machine](#6-recovery-state-machine)
7. [Verification engine](#7-verification-engine)
8. [Audit-log format](#8-audit-log-format)
9. [Rank liveness](#9-rank-liveness)
10. [Design rules and their limits](#10-design-rules-and-their-limits)

## 1. Overview

RunGuard is a library that runs inside the training process, on every rank. It has no server,
no database, and no network service of its own. Its only outputs are the `Decision` that `step()`
returns, the checkpoint payloads that `capture()` builds, and files: the audit log, per-rank
failure reports, and the report and dashboard derived from the log.

```mermaid
flowchart LR
    subgraph train["Training loop (every rank)"]
        TL["model / optimizer / scheduler / scaler"]
    end
    TL -- "optimizer pre/post step hooks" --> INT["Integrity engine<br/>integrity.py"]
    TL -- "optimizer hooks, gradients" --> TEL["Telemetry<br/>telemetry.py"]
    TL -- "guard.step(loss)" --> G["RunGuard<br/>guard.py"]
    INT -- "violations, fingerprints" --> G
    TEL -- "partial sums" --> G
    G -- "StepInput" --> POL["Policy: Monitor<br/>policy.py"]
    POL -- "signals" --> DET["Detector: EDetector<br/>detector.py"]
    DET -- "alarm, log R_t" --> POL
    POL -- "Decision" --> G
    G -- "capture / restore" --> CK["Checkpoint manager<br/>guard.py + state.py"]
    G -- "records (rank 0)" --> LOG[("Audit log<br/>audit.py")]
    LIV["Liveness thread<br/>liveness.py"] -- "rank reports" --> G
    LOG --> V["Verification:<br/>verify / replay / status"]
    LOG --> R["report.py / dashboard.py"]
```

| Module | Holds | Deterministic in its inputs? |
|---|---|---|
| `detector.py` `EDetector` | per-signal rolling windows, conformal histories, Shiryaev-Roberts state | yes (seeded) |
| `telemetry.py` `OptimStats` | per-tensor gradient-norm history, statistic partial sums | yes |
| `integrity.py` `AdamIntegrity` | the reference sums of every parameter and state tensor after the last recorded step, in host memory | yes |
| `policy.py` `Monitor` | detector, loss baseline, incidents, checkpoint records, recovery budget, rollback-check state | **yes: this is what replay relies on** |
| `state.py` | nothing: digests, RNG capture and restore | yes |
| `guard.py` `RunGuard` | wiring: hooks, collectives, checkpoints, the audit writer | — |
| `liveness.py` `Liveness` | heartbeat thread, peer diagnosis | no (wall clock) |
| `audit.py` | the hash-chained writer, `verify`, `replay` | yes |
| `report.py`, `dashboard.py`, `metrics.py` | nothing: Markdown report, HTML dashboard, and incident costs (`runguard metrics`), all derived from the log alone | yes |
| `config.py` | every threshold; the presets `Config.default()` and `Config.small_run()` | — |
| `integrations/deepspeed.py` | `DeepSpeedGuard`: the same, wired to a DeepSpeed engine | — |

## 2. One training step

`RunGuard.step(loss, step, grad_norm)` is called once per optimizer step, on every rank, after
`optimizer.step()`. The optimizer hooks have already run during that step.

```mermaid
sequenceDiagram
    participant L as Training loop
    participant I as Integrity hooks
    participant G as RunGuard.step
    participant D as Other ranks
    participant M as Monitor
    participant A as Audit log (rank 0)
    L->>I: optimizer.step() (pre hook: snapshot sums of params, state, grads)
    I-->>I: post hook: snapshot sums after the update (still on the GPU)
    L->>G: step(loss, step, grad_norm)
    G->>I: flush(): one host sync, run the checks
    G->>D: all_reduce of one float64 vector (16 values)
    opt a violation on any rank
        G->>D: all_gather_object(violations)
    end
    opt every replica_check_every steps (DDP)
        G->>D: all_gather(per-parameter float64 sums)
    end
    G->>M: update(StepInput), round-tripped through canonical JSON
    M-->>G: Decision
    G->>A: telemetry batch, and decision and incident records when the decision changes
    G-->>L: Decision (halt only in enforce mode)
```

Step by step (`guard.py`, `step()`):

1. **Boundary.** `integrity.step_boundary()` and `stats.step_boundary()` close the step. Several
   `optimizer.step()` calls between two boundaries count as one training step, because ZeRO-1/2
   steps the base optimizer once per parameter group.
2. **Integrity.** `integrity.flush()` copies the step's sums to the host (one synchronisation per
   device) and runs the checks (§4). If the optimizer did not step (AMP skipped it on overflow),
   `check_idle()` requires every tensor to be unchanged, and the step's gradients count as
   non-finite.
3. **One collective.** Each rank fills a 16-value vector (`VEC`): loss sum and count, the
   non-finite flags, violation and check counts, and the statistic partial sums (`G2`, `G2_pre`,
   `V`, `LMV`, `P2`, `gmax`, `grad_norm`). One `all_reduce` makes the step's inputs global. Under
   ZeRO the partial sums add up; replicated values are averaged.
4. **Extra collectives, only when needed.** Violations are gathered from every rank only when one
   rank has any. Replica fingerprints are gathered every `replica_check_every` steps (default 100):
   per tensor, a float64 sum and two exact checksums (mod 2^31 − 1, over each element's raw bits
   split into 16-bit limbs, position-weighted, with independent weights and chunk multipliers per
   checksum). A change confined to one limb of one element (any single bit flip) always changes
   both; other changes, such as a compensating or swapped pair, escape with probability about 2^-62. A mismatch writes a `replica_mismatch` record naming ranks and tensors.
5. **Policy.** The inputs become a `StepInput`, which is serialised to canonical JSON and parsed
   back *before* the policy sees it. The policy therefore sees exactly the bytes the audit log
   stores, and replay is bit-exact. `Monitor.update()` returns a `Decision`.
6. **Audit.** The `StepInput` row is buffered. The buffer is written as one `telemetry` record
   every `heartbeat_every` steps (default 100), and before any other record, so the log stays in
   step order. A `decision` record, and the incident's current state, are written only when
   `(action, incident, classification)` changes.
7. **Return.** The liveness thread gets the step number, an optional `on_decision` callback runs,
   and `raise_on_halt=True` turns a halting decision into a `RunGuardHalt` exception.

Only rank 0 writes the audit log. Every rank computes the same `Decision`, because the policy's
inputs are identical after the collective.

## 3. Detector

`detector.py`, `EDetector`: a streaming port of the
[spikewatch](https://github.com/ArchanaChetan07/LLM-Training-Loss-Spike-Detection) e-detector. A
test pins it to the batch implementation to within 1e-9.

**Signals** (`config.SIGNALS`):
- `loss`, every step.
- `gnorm`, `gmax`, `uratio`, `stale` and `curv`, every `stats_every` steps (10 by default, 1 in
  `small_run()`), from `telemetry.py`. Their definitions are those of the OLMo telemetry the
  default calibration was fitted on; `config.SIGNAL_DOC` lists them.

**Per signal, all causal:**

| Stage | Class | Computes |
|---|---|---|
| residual | `RobustResidual` | `(x_t − median of the previous w) / (1.4826 · MAD)`, on a log scale for positive signals |
| p-value | `ConformalP` | the randomised conformal rank of the residual among the previous n residuals |
| e-value | `Calibrator` | a cluster-aware tail calibrator: `e_t = Σ_k w_k · 1[p_t ≤ b_k] / (b_k · ρ_k(s_t))`, where `s_t` says whether a tail event occurred among the previous K |

**Combination.** The signals' e-values are averaged; a convex combination of e-values is an
e-value without any independence assumption. A mixture Shiryaev-Roberts statistic
`R_t = mean_λ (R_{t−1}^λ + 1)(1 − λ + λ e_t)` alarms at `R_t ≥ c` and restarts.

**Threshold.** `c = alarm_window / alarm_alpha` (default 1000 / 0.05 = 20,000). Under the null
(telemetry in its normal regime) the expected number of false alarms in T steps is at most T / c.
No alarm is raised during `burn_in` (2000 steps by default).

**Fitted values.** Only the calibrators' ρ values are fitted, on stable stretches of OLMo-1B
pretraining (`calibrations/olmo1b.json`) or of small GPT runs (`small_gpt.json`); each file
records what it was fitted on. Everything else is either an error budget you choose or a rule.

**Explanation.** `explain(step)` returns each signal's contribution near an alarm. It is stored
in the incident's evidence, so the report can say which signals drove the alarm.

The detector only *raises incidents*. What an incident means is decided by the policy (§6). The
false-alarm rate measured on real runs is in [`false_alarms.md`](false_alarms.md).

## 4. Integrity engine

`integrity.py`, `AdamIntegrity`. It checks that the optimizer state is what the optimizer's own
update rule produces. It uses no learned thresholds, and every tolerance is float rounding.

**Mechanism.** It registers `optimizer.register_step_pre_hook` and `register_step_post_hook`
(plus a `load_state_dict` post hook that resets it). Around a checked step it takes a `_Snap` of
every parameter, state tensor (`exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`, …) and gradient. A
snapshot stores per-tensor reductions, a signed sum and a sum of magnitudes in float64, computed
on the tensor's device. Nothing is copied to the host until `flush()`, so a step costs one
synchronisation per device.

**Reference state.** After each recorded step, the post-step sums go into `_post`: Python floats
in host memory, keyed by parameter. They are recorded only after that step's checks ran. Every
later expectation is built from this reference, never from the state being checked.

| Check | Runs on | Catches | Violation name |
|---|---|---|---|
| **between steps** | every checked step | a parameter or state tensor changed between the last step's end and this step's start (memory corruption, a stray write) | `between_<key>` |
| **idle** | steps the optimizer skipped | anything changed although no step ran | `between_<key>` |
| **in-step identities** | Adam family | `Σm' = β1·Σm + (1−β1)·Σg` and `Σv' = β2·Σv + (1−β2)·Σg²` fail beyond the rounding tolerance (`integrity_rtol`, 1e-5 of the summed magnitudes), or the state became non-finite | `in_step_exp_avg`, `in_step_exp_avg_sq`, `nonfinite_state` |
| **sampled update recomputation** | Adam / AdamW update rules | at `sample_size` (64) random elements of `sample_tensors` (8) tensors per checked step, θ', m', v' (and max v') recomputed in float64 from the pre-step values disagree with what the optimizer wrote | `in_step_update_sample` |

**Sampling.** Tensors are taken in a shuffled round-robin, so each is covered once every
⌈N / k⌉ checked steps. Elements are drawn uniformly with replacement from a private
`torch.Generator`, so the training RNG is untouched. A one-step fault corrupting a fraction f of
one tensor is caught with probability `(k/N)(1 − (1−f)^s)`. [`sampling.md`](sampling.md) gives
the guarantees, the measured detection rates and the blind spots.

**AMP and fused optimizers.**
- With `GradScaler` and a fused optimizer, PyTorch passes the scale to the kernel instead of
  unscaling the gradients, so the expected values use `g / grad_scale`.
- Fused Adam on PyTorch ≥ 2.10 computes with float32 betas. A step is accepted if it is
  consistent with either the float64 or the float32 coefficients, within the unchanged rounding
  tolerance (v0.1.1).

**Fingerprints.** `fingerprint()` returns the sums of every tensor and a SHA-256 over them.
`matches_recorded(fp)` says whether the state now equals the state recorded after the last
*checked* step. The checkpoint manager uses both (§5).

**Scope and levels.**
- The between-step check works for any optimizer. The in-step checks need a known update rule:
  torch Adam, AdamW, NAdam, RAdam and Adamax (m only); DeepSpeed FusedAdam, DeepSpeedCPUAdam and
  FusedLamb.
- What a run gets is its **integrity level**, written in the header, in every checkpoint record
  and in the report: `update_recomputed` (between steps, moment sums, sampled update
  recomputation: Adam / AdamW), `moment_sums` (no recomputation: NAdam, RAdam, Adamax) or
  `between_steps` (any other optimizer: SGD, Adafactor, Lion, ...).
- `coverage()` reports what the sampled check covered: tensors with gradients (N), tensors per
  check (k), elements per tensor (s), tensor and element recomputations so far, the probability
  k / N of catching a one-step fault on one whole tensor, and the 2⌈N / k⌉ − 1 checked-step bound
  for a persistent one. It is logged in the header, with each checkpoint and at close.
- The gradient is an input. A gradient corrupted before the optimizer step is visible to the
  replica check and the detector, not to these invariants.

## 5. Checkpoint manager

RunGuard does not write checkpoints. It builds the payload, records what it contains, hashes the
files you wrote, and checks everything again before and after a restore. The code is in
`guard.py` (`capture`, `on_checkpoint`, `checkpoint_saved`, `plan_recovery`, `resume_plan`,
`load_checkpoint`, `restore`, `on_resume`, `exit_for_restart`) and `state.py` (`digest`,
`capture_rng`, `restore_rng`, `cuda_rng_mismatch`).

**Payload** (`capture()`, called on every rank):

| Key | Content |
|---|---|
| `model`, `optimizer`, `scheduler`, `scaler` | `state_dict()` of each object given |
| `rng` | every rank's Python, NumPy, torch CPU and CUDA RNG state (list, by rank) |
| `data` | every rank's `data_state`: data-loader position, sampler epoch, your generators (list, by rank) |
| `step`, `world_size`, `extra` | position, the world size it was saved for, anything of yours |
| `runguard` | `state_dict()`: the pickled `Monitor` with its SHA-256, the checkpoint record, this rank's fingerprint (every rank's under sharding), and `audit_anchor`: the audit log's head (`seq`, `hash`) when the checkpoint was registered |

**Component digests.** `state.digest(obj)` is a SHA-256 over a nested structure: for each tensor,
its dtype, shape and exact bytes; for each dict, its keys sorted. Every rank's digest of every
component goes into the checkpoint record's `components`. A checkpoint is **complete** when
`model`, `optimizer`, `rng` and `data` (`state.REQUIRED`) are all present; otherwise `missing`
lists what is absent.

**Checkpoint record** (`on_checkpoint()`, logged as a `checkpoint` record):

```json
{"step": 2000, "path": "runs/demo/ckpt/step002000.pt",
 "sha256": ["<optimizer fingerprint, rank 0>", "..."],
 "verified": true, "why": "saved state equals the last integrity-checked, violation-free ...",
 "integrity_level": "update_recomputed",
 "complete": true, "missing": [], "components": {"model": ["<digest per rank>"], "...": []}}
```

The `checkpoint` log record wraps it: `{"record": ..., "monitor_sha256": [per rank], "integrity":
coverage}`. `monitor_sha256` is the SHA-256 of the pickled `Monitor` in the payload, so a restore
can refuse RunGuard state that is not the state saved with that checkpoint.

`verified` means that, on every rank, the saved optimizer state equals the state the integrity
checks last confirmed, and that step had no violation. A checkpoint saved after a corruption, or
on a step that was not checked, is therefore never verified. It is verified *to the optimizer's
integrity level* (§4): for an optimizer at `between_steps`, verified means unchanged since the
last step, not that the step computed the right update.

**File hash** (`checkpoint_saved(path)`, logged as `checkpoint_file`). Rank 0 hashes the file, or
every file under a checkpoint directory (`hash_path`: SHA-256 per file, combined with the
relative paths), and records the total bytes and file count.

**Choosing a target** (`Monitor.rollback_target`). The target is the latest checkpoint at or
before the incident's limit, saved outside any incident and not rejected. Tiers, in order:
verified and complete; verified; any. In enforce mode (`require_complete_target`, default on)
only complete checkpoints with a file hash are targets at all; with none, the decision is `stop`.
Checkpoints saved after the step a run was restored to belong to the abandoned trajectory and are
dropped (the run passes those steps again, and may save over the same files). Corruption and replica incidents take only verified
checkpoints before the first violation (or the last consistent replica check), falling back to
any checkpoint if none is verified. A divergence rollback needs a checkpoint at least
`rollback_margin` (50) steps before the incident opened.

**Pre-flight** (`plan_recovery()`, logged as `recovery_plan`). Before anything is loaded, rank 0
re-hashes the target. If the files are missing or their hash differs, the target is rejected
(`checkpoint_rejected`) and the next one is checked, until one passes or none is left (then
"an operator must decide").

**In a restarted process** (`resume_plan()`, logged as `recovery_plan` with
`restarted_process: true`). A new process has no open incident. Rank 0 rebuilds the
checkpoints, their file hashes, rejections and restores from the audit log it continues. If the
last process decided a rollback or restart and did not restore, its target is honoured (or the
next earlier checkpoint); a `stop` stays a stop; otherwise the newest usable checkpoint is chosen.
Candidates get the same pre-flight.

**Loading** (`load_checkpoint()`, single-file checkpoints). The file is read once; those bytes
are checked against the recorded file hash and then unpickled. A file swapped between the
pre-flight and the load (a re-pointed symlink, a partial copy) is refused, not loaded. Unpickling
is `weights_only` (tensors, containers, NumPy arrays and dtypes) unless the caller passes
`weights_only=False`. A refusal on any rank rejects the checkpoint on every rank. Checkpoint
directories (DeepSpeed) are loaded by their framework; the pre-flight hash is their check.

**Restore** (`restore()`, then `on_resume()`, logged as `restore` and `resume`):
0. Strict mode (enforce mode, or `strict=True`): before anything is loaded, refuse a missing
   component, one the run has but the checkpoint lacks, a digest mismatch with the manifest,
   another world size, or a CUDA RNG saved for another device count. Every rank's problems are
   gathered, so all ranks refuse together.
1. Load each component and recompute its digest after loading: `match`, `MISMATCH`, or
   `NOT SAVED` / `not restored` with the reason.
2. Reposition the data through `reposition(data_state)` *before* restoring the RNG, because
   creating a `DataLoader` iterator draws from the global RNG.
3. Restore this rank's RNG, refusing if the world size differs. A CUDA RNG that can be restored
   only in part is reported `PARTIAL`, a problem, never a match.
4. Compare the loaded optimizer state with the fingerprint taken at save time, on every rank. In
   strict mode, anything not brought back as saved (steps 1 to 4) refuses the restore here, before
   RunGuard's own state is loaded or the incident closed.
5. Load RunGuard's own state, in a new process: its SHA-256 must be one the audit log recorded for
   this checkpoint (state the log has no record of is refused in strict mode, and loaded with
   `state_in_log: "unrecorded"` otherwise), and it is unpickled through an exact allowlist: classes
   defined in RunGuard's own state modules, named without dots, plus NumPy arrays and
   `collections.deque`. In strict mode the state check runs with the pre-load checks.
6. Close the incident that asked for the restore and start the rollback check (§7).

A strict refusal rejects the checkpoint (`checkpoint_rejected`), keeps the incident open,
re-targets it and raises `RestoreError` (`problems`, `components`, `loaded`). After a refusal at
step 4 the run's state is partly overwritten, so the caller loads the next target or stops.

**Restarts** (`exit_for_restart()`). RunGuard restarts nothing. This writes a `close` record
with `exit_for_restart: true` and the reason, closes the log and calls `os._exit(75)`, so that an
external supervisor (torchrun, Slurm, Kubernetes, TorchElastic) restarts the job. `os._exit`
skips Python cleanup, which can block forever in a process group's destructor after a peer died.

Every component that was saved but did not come back as saved is listed in `incomplete`.
`DeepSpeedGuard.save_checkpoint` / `load_checkpoint` do the same through DeepSpeed's own
checkpointing. DeepSpeed saves `client_state` from rank 0 only, so every rank's fingerprint,
RNG and data position travel in it, indexed by rank.

## 6. Recovery state machine

`policy.py`, `Monitor.update(StepInput) → Decision`. At most one incident is open at a time.

**Decisions.** `continue`, `watch`, `rollback`, `restart`, `stop`. `Decision.halt` is true only in
enforce mode and only for the last three. In shadow mode (the default) every decision is made and
logged, and `halt` is never true.

**Incident lifecycle** (`Incident.status`):

```mermaid
stateDiagram-v2
    [*] --> open: trigger (integrity · replica · nonfinite · loss_excursion · alarm)
    open --> closed: recoverable_spike · transient_nonfinite · benign_fluctuation (continue)
    open --> action_required: corruption / replica → restart · divergence → rollback<br/>(→ stop when the recovery budget is spent)
    action_required --> resolved: resume() after the restore
    action_required --> action_required: checkpoint rejected (pre-flight, load or strict restore) → next earlier target, or stop
    action_required --> closed: shadow mode, not acted on (not_acted_on · recovered_without_action)
    open --> closed: resume() while undecided (classification interrupted)
    closed --> [*]
    resolved --> [*]
```

**Opening.** The first trigger that holds, checked in this order:
1. an integrity violation;
2. a replica mismatch;
3. non-finite loss, gradients or state;
4. a loss excursion: `loss > baseline + max(spike_sigma·σ, spike_rel·|baseline|)`, with
   defaults 8σ and 5%;
5. a detector alarm.

The baseline is the median and MAD-σ of the previous `baseline_window` (200) finite losses. It is
frozen at that moment, so the incident is judged against the state before it.

**Evidence.** While open, every alarm (with `explain()`), violation, replica mismatch, non-finite
step and the first excursion is appended to the incident's `evidence`; the first 50 items are
kept.

**Deciding.** Hard faults first; the first rule that holds wins:

| Rule | Classification | Status → action |
|---|---|---|
| any integrity violation | `optimizer_state_corruption` | action_required → `restart`, suspect ranks named, verified target before the first violation |
| replica mismatch | `replica_inconsistency` | action_required → `restart`, odd ranks named |
| parameters or state non-finite | `divergence` | action_required → `rollback` |
| `nonfinite_patience` (3) consecutive non-finite steps | `divergence` | action_required → `rollback` |
| median of the last `confirm_steps` (5) losses > baseline · (1 + `diverge_severity`) | `divergence` | action_required → `rollback` |
| loss back in its band for `recover_steps` (20) consecutive steps | `recoverable_spike` | closed → `continue` |
| `patience` (500) steps since the excursion without recovery | `divergence` | action_required → `rollback` |
| 20 steps since the last non-finite step, the state stayed finite, and no alarm in the last 200 steps | `transient_nonfinite` | closed → `continue` |
| alarms only, `watch_steps` (200) quiet steps | `benign_fluctuation` | closed → `continue` |
| otherwise | — | stays open → `watch` |

**Recovery budget.** If `max_recoveries` (2) recoveries already happened within
`recovery_window` (2000) steps, a new hard decision becomes `stop`: an operator investigates
instead of the run looping through rollbacks.

**Persistence.** A hard decision is returned on every step until `resume()` reports the restore.
Re-targeting happens only when a pre-flight rejects the target.

**Shadow follow-up.** In shadow mode the recommendation is not carried out, so the incident must
close for monitoring to go on:
- corruption and replica incidents close as `not_acted_on`;
- a divergence whose loss comes back into its band for 20 steps closes as
  `recovered_without_action`, which counts a recommendation that would have been unnecessary.

**Why rules, not a model.** The rules and their defaults are stated policy, printed in every
recovery report. On OLMo-1B's tuning split every major spike (8) recovered, the longest in 191
steps and the worst at 2× baseline; `patience = 500` and the 4× sustained limit leave margin
above both.

## 7. Verification engine

There are seven checks, each re-derived from recorded data, never taken on trust:

| Check | Where | Question | On failure |
|---|---|---|---|
| hash chain | `audit.verify`, `runguard verify` | was any record edited, inserted, removed or reordered? | exit 1, first bad line |
| replay | `audit.replay`, `runguard replay` | do the logged inputs, fed to a fresh `Monitor`, produce the logged decisions? | exit 1, first differing decision |
| pre-flight | `plan_recovery` | are the target checkpoint's files the ones hashed at save time? | target rejected, next one tried |
| load | `load_checkpoint` | are the bytes being unpickled the bytes hashed at save time? | checkpoint rejected, `CheckpointError` |
| restore | `restore`, `on_resume` | does every loaded component match its saved digest, and the optimizer its saved fingerprint, on every rank? | strict: checkpoint rejected, `RestoreError`; otherwise `incomplete` lists it and the `resume` record says `verified: false` |
| anchor | `audit.check_anchor`, `runguard verify --anchor` | is record `seq` of this log the one a checkpoint (or you) recorded? | exit 1: the log was rewritten from that point |
| rollback check | `Monitor._repro_*` | do the losses after the restore repeat the original run's? | `rollback_check` verdict `mismatch`, reported |

**Replay.**
1. Rebuild the `Config` from the header and start a fresh `Monitor`.
2. Feed it every `telemetry` row in order. Apply `checkpoint`, `checkpoint_file` and
   `checkpoint_rejected` records as they come; keep a deep copy of the monitor at every
   checkpoint.
3. On a `restore` record, return to that copy, which is what loading the pickled monitor did in
   the run. On a `resume` record, call `Monitor.resume()`.
4. Compare the sequence of `(step, action, incident, classification)` changes with the logged
   `decision` records.

Replay checks that the decisions follow from the inputs. It cannot check that the inputs were
measured correctly; that is the job of the integrity engine, the restore checks and the
published experiments.

**Rollback check.**
- *Reference.* The losses the original run logged after the restored checkpoint, up to the
  incident that caused the rollback. After a restore in a new process, they are read back from
  the audit log.
- *First comparison.* The first `repro_steps` (20) losses after the restore are compared:
  `exact` (bit for bit), `close` (within `repro_rtol` = 1e-3: non-deterministic kernels), or
  `mismatch`.
- *Extension.* When the first 20 are exact, the comparison goes on for up to `repro_extend` (200)
  more steps, because some state acts only later (gradient-scaler growth, scheduler milestones,
  epoch boundaries).
- It is reported, never acted on.

**Published results.** `scripts/check_provenance.py` applies the same idea to `results/`: every
result file records its commit, git trees and a source hash, and the script checks them against
the checkout ([`reproducing.md`](reproducing.md)).

## 8. Audit-log format

**File.** `runguard.jsonl`: UTF-8, one JSON object per line, keys sorted, no whitespace. NaN and
Infinity are kept as JSON extensions, because a non-finite loss is evidence. Logs may be
archived gzipped (`.jsonl.gz`); the records, and so the chain, are unchanged.

**Record.**

```json
{"data":{...},"hash":"<64 hex>","kind":"decision","prev":"<64 hex>","seq":17,"step":1595,"time":"2026-12-08T20:21:03.118+00:00"}
```

| Field | Meaning |
|---|---|
| `seq` | 0, 1, 2, … with no gaps |
| `time` | UTC, milliseconds; informational, not used by replay |
| `kind` | record type (table below) |
| `step` | the training step it refers to, or `null` (header) |
| `data` | the payload |
| `prev` | the previous record's `hash`; `"0" × 64` for the first |
| `hash` | `sha256(canonical({seq, time, kind, step, data, prev}))` |

`canonical` is `json.dumps(sort_keys=True, separators=(",", ":"), allow_nan=True)`. The writer
round-trips every record through it before hashing, so the hash covers exactly the stored bytes.
An existing log is verified when reopened and then continued; a log that fails verification is
never appended to.

**Record kinds** (all written by `guard.py`):

| Kind | When | `data` |
|---|---|---|
| `header` | a `RunGuard` starts (again after each new process) | versions, world size, optimizer, mode, the full `Config` (enough to replay), whether this continues an earlier log |
| `telemetry` | every `heartbeat_every` steps, and before any other record | `steps`: a list of `StepInput` rows: `step`, `loss`, `stats`, `grad_finite`, `state_finite`, `integrity_checked`, `violations`, `replica_checked`, `replica_mismatch` |
| `replica_mismatch` | a replica check found ranks whose parameters differ from rank 0's | per rank: the tensors, how many, and whether the sum or only the checksums differ; tensors checked |
| `decision` | the decision's `(action, incident, classification)` changed | the `Decision`: action, reason, incident, classification, `rollback_to`, suspect ranks, `enforced` |
| `incident` | with each decision change about an incident, and when a restore resolves it | the incident: trigger, frozen baseline, status, classification, steps, peak, evidence, shadow outcome |
| `checkpoint` | `capture()` / `on_checkpoint()` | `record` (§5), `monitor_sha256` per rank, `integrity` coverage |
| `checkpoint_file` | `checkpoint_saved()` | file SHA-256, bytes, file count |
| `checkpoint_rejected` | a pre-flight, a load or a strict restore failed | checkpoint, why |
| `recovery_plan` | `plan_recovery()`, `resume_plan()` | ok, action, target, per-target checks, `enforced`; from `resume_plan()` also `restarted_process` and the pending incident |
| `restore` | the monitor was loaded from a checkpoint (new process) | checkpoint, monitor SHA-256, whether the log had recorded it (`state_in_log`: recorded / unrecorded / no_log), the loss reference for the rollback check |
| `resume` | after any restore | component results, fingerprint check per rank, `verified`, resolved incidents, `incomplete` |
| `rollback_check` | a rollback check concluded | verdict, why, steps compared, worst relative difference, first pairs |
| `rank_report` | a stall or failure diagnosis: rank 0's own at once; every rank's per-rank file is moved in by the next `RunGuard` on this log (`ingested_from`) | diagnosis, suspects, peers' states, recommendation |
| `close` | `close()`, `exit_for_restart()` | steps, alarms, incidents, final action, integrity counts and coverage; `exit_for_restart`, `exit_code`, `report` when ended for a restart |

**Side files.**
- `runguard.rank<r>.failures.jsonl`: per-rank liveness reports. They are not chained, because
  rank 0 may be the rank that died; the next `RunGuard` on the same log moves them into the chain
  as `rank_report` records.
- `runguard.report.md` (+ `.png`) and the dashboard HTML: derived from the log alone, and can be
  regenerated at any time.

**Anchors.** A hash chain shows that records were not edited one at a time; a writer can still
rewrite the whole file and recompute every hash. Each checkpoint stores the head of the log when
it was registered (`audit_anchor`), and `runguard verify` prints the current head. Compared with
a head kept elsewhere (`runguard verify LOG --anchor SEQ:HASH` or `--anchor CHECKPOINT`), a
rewrite is detected from that record on. The anchor is as trustworthy as the place it is kept.

**Not in the log.** No model weights, tensors or checkpoint contents: only hashes, sums and
scalar statistics. The log does record host names (in rank reports) and file paths, so review it
before sharing.

## 9. Rank liveness

`liveness.py`, enabled when `torch.distributed` is initialised (`Config.liveness`):

- **Heartbeat.** A daemon thread per rank writes to the job's c10d store every `heartbeat_s`
  (10 s): a beat counter, the last completed step, the training thread's innermost Python frames,
  whether it is inside a communication call, and, on a GPU, whether the training stream has
  unfinished work. With NCCL a collective returns at once and the rank blocks later, so pending
  GPU work counts as "waiting".
- **Stall.** After `stall_timeout_s` (300 s) without a completed step, a rank reads every peer
  twice, 2.5 heartbeats apart, and classifies each one by whether its counter advanced. No clocks
  are compared across nodes. The classes are: *unresponsive*; *alive, behind*; *alive, elsewhere*
  (not in the collective the others wait in); *alive, waiting*. The suspects are the unresponsive
  ranks, else those behind, else those elsewhere.
- **Failure.** `record_failure(exc)` runs the same diagnosis when a collective raises.
- **Action.** None. The report recommends restarting without the suspects, from the last
  verified checkpoint; the scheduler or an operator acts.

## 10. Design rules and their limits

| Rule | Consequence | Limit |
|---|---|---|
| Every expectation comes from state RunGuard recorded itself, after a step that passed | a corruption cannot certify itself | the first step after a restore has no reference: `reset()` starts a new one |
| Policy is a pure function of logged inputs | anyone holding the log can re-derive every decision | the inputs themselves are trusted as measured |
| Shadow mode by default | adopting RunGuard cannot stop a run | in shadow mode nothing is recovered automatically |
| Hash chain over every record | edits, insertions, deletions and reordering are detected | tamper-evident, not tamper-proof: someone who rewrites the whole log recomputes every hash. Pin the head hash (`verify` prints it) somewhere else, e.g. a ticket or the next checkpoint |
| One all-reduce per step, more only when needed | bounded collective cost | every-step checking still costs +32% to +131% on a fast GPU at small scale; `integrity_every=10` costs at most 3% ([`performance.md`](performance.md)) |
| Nothing is killed or restarted by RunGuard | no new failure mode in the training job | recovery in enforce mode is the loop's code, shown in the README |
| The pickled monitor travels in the checkpoint | a new process continues the same incidents and budget | load only checkpoints you saved: a pickle runs code |
| Single process group, one node tested | — | multi-node and ZeRO-3 are not validated |
