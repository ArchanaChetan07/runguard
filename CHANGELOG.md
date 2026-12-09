# Changelog

## Unreleased

- **Packaging:** distribution name `runguard-train`; SPDX license metadata, classifiers and project
  links; a GitHub Actions workflow publishes each GitHub release to PyPI through Trusted Publishing,
  after `twine check` and a check that the tag matches the version.
- **`runguard metrics`:** per incident, the decision latency, steps discarded, recovery time and
  wasted GPU-hours (optionally in dollars); crash restarts and the work they redid; every event that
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
