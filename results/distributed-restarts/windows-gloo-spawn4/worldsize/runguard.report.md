# RunGuard recovery report: mg-worldsize

> **Current recommendation: CONTINUE** (continue training) as of step -1.

## Audit trail

- Log: `runguard.jsonl`, 13 records, hash chain **intact**
- Head hash: `cc96a96f5f1a2278d12d4aa9099e80a9f79fc3f424bb16aa2de1f32629a37de8`
- Replay: the policy re-run on the 120 logged steps **reproduces all 1 logged decisions**.
- Check it yourself: `runguard verify <log>` and `runguard replay <log>`.

## Run

| | |
|---|---|
| RunGuard / torch | 0.1.1 / 2.6.0+cu124 |
| Mode | enforce (the loop acts on rollback / restart / stop) |
| Optimizer | AdamW (integrity level `update_recomputed`: between-step exact checks, in-step moment-sum identities, and the Adam / AdamW update recomputed in float64 on sampled elements (sampled: see coverage)) |
| World size | 4 (replicated; replica checks: sum + bit-exact limb checksums) |
| Steps monitored | 120 (steps 0 to 119) |
| Detector alarms | 0 |
| Incidents | 0: none |
| Checkpoints registered | 1 (1 verified, 1 complete, 1 hashed on disk, 1 rejected) |
| Restores | 0; rollback checks: none |
| Rank reports | 0 |
| Integrity | 0 steps checked, 0 violations; level `update_recomputed` |

Run metadata: attempt=0, backend=gloo, device=cpu, world=4

![loss and incidents](runguard.report.png)

## Incidents

None. No detector alarm, loss excursion, non-finite value or integrity violation.

## Checkpoints

| step | path | optimizer state verified | complete | file sha256 | pre-flight |
|---|---|---|---|---|---|
| 100 | `runs\gloo_spawn4\worldsize\ckpt100.pt` | yes | yes | `e99d6cff6c6959fd` | **rejected**: restore refused before loading: rank 0: world size: saved with 4 ranks, running on 2 (per-rank RNG and data positions cannot be mapped); rank 1: world size: saved with 4 ranks, running on 2 (per-rank RNG and data positions cannot be mapped) |

Verified: the state saved equals the optimizer state the integrity checks last confirmed, on every rank. Complete: model, optimizer, every rank's RNG and data position were saved (`capture`). The file hash is taken after saving (`checkpoint_saved`) and checked again before a recovery loads it. Rollback and restart targets prefer verified, complete checkpoints; in enforce mode only complete, hashed ones are used. What verified covers depends on the optimizer's integrity level (above).

## Recovery plans (pre-flight)

- step -1: resume for incident #None (None): target step 100 `runs\gloo_spawn4\worldsize\ckpt100.pt`
  - `runs\gloo_spawn4\worldsize\ckpt100.pt`: ok; file sha256 matches (1 file(s), 10525690 bytes); optimizer state verified at save; complete training state (model, optimizer, rng, data)
- step -1: resume for incident #None (None): **no target**: no usable checkpoint in the audit log (enforce mode resumes only from complete checkpoints with hashed files): an operator must decide

## Decision timeline

| step | decision | incident | classification |
|---|---|---|---|
| 0 | continue | - | - |

## Method

- **Detector**: e-detector (conformal p-values, calibrated tail e-values, mixture Shiryaev-Roberts) over loss, gnorm, gmax, uratio, stale, curv. Alarm threshold 2e+04 = 1000 / 0.05: the design target is at most 0.05 false alarms per 1000 steps. That bound is a theorem for valid e-values; it assumes exchangeable residuals and a calibration that matches the run, neither of which a training run guarantees (README: what the detector assumes). Calibration: 29 small byte-level GPT runs, stable controls (spikewatch results/small_eval.json); measured false-alarm rates are in the README. Armed after step 150.
- **Optimizer-state integrity**, checked every 1 step(s): the state must be unchanged between steps and while AMP skips a step; Adam sum invariants (sum m' = b1 sum m + (1-b1) sum g, same for v with g^2, accumulated in float64) at every checked step; and the update itself recomputed in float64 at 64 random elements of 8 tensors per checked step (round robin), from the step's own hyperparameters. Expected values come from the state recorded after the last verified step, not from the state being checked. Tolerances are float rounding bounds (rtol 1e-05), not learned. This run's optimizer is covered at level `update_recomputed`: between-step exact checks, in-step moment-sum identities, and the Adam / AdamW update recomputed in float64 on sampled elements (sampled: see coverage).
- **Recovery safety**: in shadow mode nothing is acted on. In enforce mode only rollback / restart / stop halt the loop (watch never does); the target checkpoint's files are re-hashed before loading and a changed one is rejected; after 2 recoveries within 2000 steps the next hard decision is stop; after a restore the first 20 losses are compared with the original run's, and when they are bit-exact up to 200 more (rollback check); a restore that leaves a saved component out is flagged incomplete. Enforce mode recovers only to checkpoints with complete training state and a file hash (otherwise: stop), and restores strictly: a missing or mismatched component, another world size or CUDA device count rejects the checkpoint instead of continuing.
- **Spike vs divergence**: a loss excursion opens at > max(8.0 sigma, 0.05 x baseline) over the median of the previous 100 losses. Recovered = 20 consecutive losses back within max(3.0 sigma, 0.01 x baseline) -> continue. Divergence = no recovery within 300 steps, the median of 5 consecutive losses more than 3.0 x baseline above it, non-finite state, or 3 consecutive non-finite steps -> rollback to a checkpoint at least 50 steps before the incident opened. Alarms without a loss excursion close as benign after 100 quiet steps.
- **Hardware suspicion** (restart): integrity violations, or replicas holding different weights (checked every 50 steps).
- These rules are policy, stated here so the recommendation can be checked; they are not a learned classifier.
