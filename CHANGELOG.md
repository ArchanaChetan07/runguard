# Changelog

## Unreleased

- **LR-change hold** (`Config.lr_hold`, `lr_jump`; docs/detector_lr_hold.md). After the learning rate
  moves by more than 5% in one step to a value no higher than the run's largest, detector alarms are held
  for `lr_hold` steps while the statistics restart. A jump above every earlier value is not held, and
  the excursion, non-finite and integrity triggers stay on. `small_run()` enables it with 200 steps;
  the guard records `StepInput.lr` when it is on. On the drift runs, in-loop alarms fell from 60 to 35,
  with detection on the 216 injected faults unchanged at 88%.
- **`Config.default()` keeps the residual rules off** (docs/detector_default.md). They were tuned on
  OLMo-1B steps 10k-250k (13.41 / 27.66) and scored once on held-out OLMo. False alarms rose 13x on
  OLMo-7B and 23x on OLMo-1.7-7B, so they are not shipped there.

## v0.2.0 (2026-12-17)

### Detector: fast-path and CUSUM rules (docs/detector_v2.md)

- `FastRules` (`Config.fast_sigma`, `cusum_h`, `cusum_k`): a one-step rule and a one-sided CUSUM on the
  loss and gradient-norm residuals, beside the e-detector. Off by default and in configs from older
  logs, which replay unchanged. `Config.small_run()` enables them at 14.40 and 28.29, tuned on the
  false-alarm study's seeds 0-1 to the design target.
- Measured (`results/detector-v2/`): 88% of 216 injected faults detected at the design-target
  thresholds (62% before; CUSUM and Page-Hinkley 88%); false alarms on clean runs rose from about 0.005
  to 0.05 per 1000 steps, and under drift from 10 to 60 alarms; no would-be halt from any of them.
  New corruption study: gradient faults and optimizer-state faults evaluated separately.

### Distributed restarts

`examples/multigpu_faults.py` gains six scenarios that end in a supervisor restart: a kill
mid-`torch.save`, a kill inside `optimizer.step()`, a failed step swallowed on one rank, a hang
with the process-group timeout first or RunGuard first, and a restart on another world size. They
pass over gloo (2 and 4 ranks, `--spawn` and `torchrun --max-restarts`) and, before the fixes
below, on 4 × A100 with NVLink over NCCL ([`results/distributed-restarts/`](results/distributed-restarts/README.md)).
They found:

- **Fixed:** a step whose `optimizer.step()` raised after updating part of the state passed the
  integrity checks (only a replica check caught it, up to 50 steps later). The next between-step
  check now compares with the last completed step.
- **Fixed:** after a process-group timeout (or an NCCL communicator abort) the failure / stall
  report named no suspect. Liveness now remembers that a rank waited in communication since its
  last step, and names the hung rank.
- **Fixed:** after a fault found late, the rollback check's reference included the faulty steps,
  and an exact restore was reported as a mismatch; it now ends at the last known-good step.
- `Liveness.on_report` runs in the heartbeat thread and must not block (documented).

### TorchFT: production-readiness follow-ups (external review)

- **Quorum check:** `TorchFTConfig(replica_groups=, lighthouse_min_replicas=)`. At start-up RunGuard
  warns, and records in the header, when a minority of the groups could form a quorum of its own (a
  restarted group then splits off instead of being healed). `require_safe_quorum=True` refuses to start
  on an unsafe or unchecked quorum. A group waiting to be healed inside a minority quorum records
  `minority_quorum`.
- **Heals state what they did not restore:** every verified heal record carries a `trajectory` list (own
  updates discarded, RNG and data-loader position not transferred, no rollback check), and the report has
  a TorchFT section: quorum check, recovery states, vetoes, failed commits, halts, and each heal.
- **Docs:** `docs/torchft_integration.md`: peer healing vs job-wide rollback from a durable checkpoint
  (and how to do the latter), quorum configuration, what is and is not checked, security. README: a
  TorchFT section and a limitation. TorchFT integration is not autonomous fault recovery.

### TorchFT integration and container image

Validated with real TorchFT (`torchft-nightly 2026.12.11`) on CPU over gloo, two replica groups as
separate processes on one machine; not yet on GPUs (NCCL), multi-node, or with more than one worker
per replica group ([`docs/distributed_validation.md`](docs/distributed_validation.md)). The container
image was built and smoke-tested locally; it is published to GHCR only from a release.

- **`runguard.integrations.torchft`** (optional, Linux; importing it does not import TorchFT):
  `TorchFTGuard` runs RunGuard alongside a TorchFT `Manager`, one RunGuard and one audit log per
  replica group. Each step is an optimizer transaction: pre-update checks (state unchanged since
  the last committed step, finite averaged gradients), a veto exchanged with every replica group
  through the Manager's allreduce, `report_error()` before the vote, then TorchFT's own vote. A
  heal (a peer's state received through TorchFT) is checked before this replica commits on it:
  the peer's manifest, a SHA-256 of the payload, and the loaded state against the peer's
  fingerprint. A recovery state machine (HEALTHY ... MANUAL_INTERVENTION) is recorded in the log.
  Exiting for a heal is opt-in (`exit_on_restart`); a job-wide rollback or stop halts every group
  together for an operator.
- **Core:** `AdamIntegrity.precheck()` (the between-step comparison, before a commit vote);
  `RunGuard.on_heal()` and `Monitor.heal()` (a verified heal resolves a pending `restart`, not a
  rollback or stop); `heal` records replay. A new process that continues an audit log numbers
  incidents on from the last logged one (`first_incident_id` in its header), and replay starts a
  fresh policy state at each header, as the new process does. All published logs still replay.
- **Container image and CI:** a `Dockerfile` (CPU torch, non-root, pinned base digest, volumes for
  audit logs and checkpoints, health check), `.github/workflows/tests.yml` (lint, tests on two
  Python / torch versions, the wheel tested from a clean virtual environment), and
  `publish-ghcr.yml` (release tag or manual run: tests, build, smoke test, push with SBOM and
  provenance, immutable tags). The PyPI workflow now runs the tests first.
- **Tests:** `tests/test_torchft_mock.py` (15 tests, mocked Manager, one process) and
  `examples/torchft_faults.py` (real TorchFT: normal, veto, heal, stop, divergence).

### Code-review changes

Changes from an external code review. RunGuard offers strong failure detection and recovery
planning; it is not a fully autonomous distributed fault-tolerance system, and the docs now say so.

- **Enforce mode recovers only to complete, hashed checkpoints** (`PolicyConfig.require_complete_target`,
  default on). A checkpoint without full training state (`capture()`) or without a file hash
  (`checkpoint_saved()`) is no longer a rollback or restart target; with none left the decision is
  `stop`. Behaviour change: loops that registered in-memory checkpoints with `on_checkpoint()` in
  enforce mode now stop instead of rolling back to them.
- **Strict restore** (default in enforce mode; `strict=` or `Config.strict_restore`). `restore()` and
  `DeepSpeedGuard.load_checkpoint()` refuse a missing component, a digest mismatch, another world size,
  a CUDA RNG saved for another device count, a component not restored as saved, or an optimizer
  fingerprint mismatch, on every rank together. The checkpoint is rejected and logged, the incident
  stays open and is re-targeted, and `RestoreError` is raised. A partial CUDA RNG restore is a
  problem, never a match (`state.cuda_rng_mismatch`).
- **`load_checkpoint()`** reads a checkpoint file once, checks the bytes against the hash recorded at
  save, and unpickles those bytes, `weights_only` by default. A file changed between the pre-flight
  and the load is refused.
- **RunGuard's own state** in a checkpoint is unpickled through an exact allowlist of its classes
  (top-level names only: protocol-4 dotted names could otherwise reach any class), and its SHA-256
  must match the one the audit log recorded for that checkpoint. State the log has no record of is
  refused in strict mode (`load_state_dict(require_logged=)`), and logged as `unrecorded` otherwise.
- **Restarts belong to a supervisor:** `exit_for_restart()` closes the audit log and exits with code
  75 (`EXIT_RESTART`) for torchrun / Slurm / Kubernetes to restart the job; `resume_plan()` tells the
  restarted process what to resume from, read from the audit log (a recovery the last process
  decided is honoured, a stop stays a stop).
- **Fixed:** after an in-process rollback, checkpoints of the abandoned trajectory stayed registered;
  when the run saved over the same file, `plan_recovery()` could loop forever (pre-flight failed on
  the stale record, the rejection marked the new one). They are now dropped at the restore, and the
  plan loop is bounded.
- **Integrity levels follow what ran:** a level is lowered when its checks could not run (an
  optimizer named like Adam with state under other keys, `integrity_sample_size=0`). Sampled picks
  that could not be recomputed (AMP-skipped steps) are no longer counted as recomputations and keep
  their turn; the persistent-fault bound is stated in steps whose sample was recomputed
  (`persistent_fault_within_recomputed_steps`). The report states per-checked-step probabilities
  and divides by `integrity_every` for a fault at a random step; its Method text follows the level.
- **Replica checks** compare a float64 sum and two exact position-weighted checksums (mod 2^31 - 1,
  over each element's raw bits in 16-bit limbs, independent weights and chunk multipliers per
  checksum) per tensor: a change within one limb of one element (any bit flip) is always caught,
  other changes such as a compensating or swapped pair escape with probability about 2^-62. The
  weight table lives on the CPU and is copied to the device only for the check, and the float64
  sum is taken chunk by chunk: about 52 MiB of temporaries for 160 MiB of parameters, none kept
  (measured on a T1000). A mismatch writes a `replica_mismatch` record naming ranks and tensors.
  `replica_checksum=False` restores sum-only checks.
- **Integrity coverage is reported:** the integrity level (`update_recomputed`, `moment_sums`,
  `between_steps`) and the sampled check's coverage (tensors and elements recomputed, one-step
  detection probability, persistent-fault bound) in the header, every checkpoint record, the close
  record and the report. Tested clean with SGD momentum, Adafactor, a Lion implementation, NAdam and
  AdamW with two parameter groups.
- **Audit anchors:** each checkpoint stores the log's head; `runguard verify` prints the head and
  checks `--anchor SEQ:HASH` or `--anchor CHECKPOINT`, which detects a log rewritten whole.
- **Metrics:** `wasted_gpu_hours` / `wasted_usd` renamed `est_gpu_hours` / `est_usd`, defined and
  labelled as estimates (steps x median step time x GPUs), not measured utilisation.
- **Detector claims:** the false-alarm bound is stated as a theorem whose premise (valid e-values:
  exchangeable residuals, an estimated calibrator, overlapping windows) a training run need not
  meet; measured rates are given per million steps and per hour; drift tests and baseline
  comparisons are listed as not yet done.
- **Tests:** 4 ranks over gloo; strict refusals before and after loading; a file changed after the
  pre-flight; malicious pickles; monitor-hash mismatch; replica checksums per dtype; every
  optimizer level; `exit_for_restart` exit code and log; anchors against a rewritten log; restarted
  processes.
- **Replay compatibility:** logs written before these options replay with the old behaviour
  (`Config.from_dict` defaults them off); all 71 published logs verify and replay unchanged.

- **Packaging:** distribution name `runguard-train`; SPDX license metadata, classifiers and project
  links; a GitHub Actions workflow publishes each GitHub release to PyPI through Trusted Publishing,
  after `twine check` and a check that the tag matches the version.
- **`runguard metrics`:** per incident, the decision latency, steps discarded, recovery time and
  estimated GPU-hours (optionally in dollars); crash restarts and the work they redid; every event that
  needed a person or the scheduler. Computed from the audit log alone, with stated definitions, for
  pilots (`src/runguard/metrics.py`).
- **Docs:** `docs/architecture.md` (components, per-step data flow, incident state machine,
  audit-log format) and `docs/independent_reproduction.md` (fault detection and recovery reproduced
  from a fresh clone, with pass criteria and a tamper test), plus a GitHub issue template for
  reproduction reports.
- **Release preparation:** Apache-2.0 `LICENSE` file (the license `pyproject.toml` already declared); the
  spikewatch link points to its public repository.
- **Dashboard:** `runguard dashboard LOG -o run.html [--watch N]`, a self-contained HTML page built
  from the audit log (`docs/dashboard_demo.html`, served live by GitHub Pages at
  https://archanachetan07.github.io/runguard/dashboard_demo.html).
- **Gzipped logs:** every `runguard` command reads `.jsonl.gz`; default output names drop the `.gz`.
  A missing log is a usage error (exit 2) instead of a traceback.
- **Provenance:** `examples/_provenance.py` starts `git` and `nvidia-smi` with stdin closed (on
  Windows a run that outlives its terminal could not start them and recorded no commit), and records
  why in `source.git_error` when git cannot run.
- **Docs:** check each release's results at its own tag. The `v0.1.1` docs say to run
  `check_provenance.py results`, which at `v0.1.1` reports `results/v0.1.0` as BAD, correctly: those
  were computed with the code before the fix.
- **Tests:** `scripts/check_provenance.py` is tested end to end on a throwaway repository; the
  data-position rollback test also checks the rollback and the restore; unused code removed.

## v0.1.1 (2026-12-09)

- **Fixed:** false integrity violations with PyTorch ≥ 2.10's fused Adam / AdamW, which computes
  with float32 betas. A step is accepted when it matches either the float64 or the float32
  coefficients exactly; the tolerance is unchanged, so a fault must be inconsistent with both.
  Validated from fresh clones on both machines: 0 false violations in 90 configurations, the same
  detections as before, 72 tests passing (`results/v0.1.1/`).
- `scripts/check_provenance.py` accepts a release that changes only the version string.

## v0.1.0 (2026-12-09)

The first release whose every published number was reproduced from a fresh `git clone` on two
machines (`results/v0.1.0/`, `docs/reproducing.md`).

- **Detects** loss and gradient anomalies (a streaming e-detector), Adam optimizer-state
  corruption (exact between-step checks, sum invariants, sampled update recomputation), replica
  mismatch, and dead or hung ranks.
- **Decides** continue / watch / rollback / restart / stop with a stated rule-based policy;
  shadow mode by default.
- **Recovers** from full-state checkpoints (model, optimizer, scheduler, AMP scaler, every rank's
  RNG, data position) with per-component digests, a pre-flight re-hash, and a check of the
  restored run against the original.
- **Audits** every decision in a hash-chained JSONL log: `runguard verify | replay | report | status`.
- **DeepSpeed** ZeRO 0 / 1 / 2 through `DeepSpeedGuard`.

Validated: NCCL on 2 GPUs (spawn and torchrun), gloo on Linux and Windows, DeepSpeed ZeRO 0/1/2 on
GPU and CPU, 58 integrity configurations on torch 2.6, a false-alarm study of 342,000 monitored
steps, step-time overhead on two GPUs.

Known issue: with PyTorch ≥ 2.10, fused Adam / AdamW with float32 optimizer state raises false
integrity violations (7 of 32 CUDA configurations on torch 2.11). Use `fused=False` or shadow
mode with this release.
