# Changelog

## Unreleased

- **Dashboard:** `runguard dashboard LOG -o run.html [--watch N]`, a self-contained HTML page built
  from the audit log (`docs/dashboard_demo.html`).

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
