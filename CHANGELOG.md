# Changelog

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
