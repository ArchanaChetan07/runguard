# RunGuard recovery report: mg-partialstep

> **Current recommendation: CONTINUE** (continue training) as of step 299.

## Audit trail

- Log: `runguard.jsonl`, 24 records, hash chain **intact**
- Head hash: `6e2580c4fe9df77bbc51d3c3303581d8b58201e602aa430d72673a80313e1b48`
- Replay: the policy re-run on the 350 logged steps **reproduces all 3 logged decisions**.
- Check it yourself: `runguard verify <log>` and `runguard replay <log>`.

## Run

| | |
|---|---|
| RunGuard / torch | 0.1.1 / 2.6.0+cu124 |
| Mode | enforce (the loop acts on rollback / restart / stop) |
| Optimizer | AdamW (integrity level `update_recomputed`: between-step exact checks, in-step moment-sum identities, and the Adam / AdamW update recomputed in float64 on sampled elements (sampled: see coverage)) |
| World size | 2 (replicated; replica checks: sum + bit-exact limb checksums) |
| Steps monitored | 350 (steps 0 to 299) |
| Detector alarms | 0 |
| Incidents | 1: 1 replica_inconsistency |
| Checkpoints registered | 1 (1 verified, 1 complete, 2 hashed on disk, 0 rejected) |
| Restores | 1; rollback checks: 1 mismatch |
| Rank reports | 0 |
| Integrity | 199 steps checked, 0 violations; level `update_recomputed`; update recomputed for 8 of 37 tensors per checked step, 64 elements each (1,592 tensor recomputations); a one-step fault on one whole tensor is caught with p = 0.216 when it falls on a checked step; a persistent one within 9 steps whose sample was recomputed |

Replica mismatches (parameters that differ from rank 0's):

- step 150: rank 1: 19 tensor(s) (`blocks.2.ln1.weight`, `blocks.2.ln1.bias`, `blocks.2.ln2.weight`, `blocks.2.ln2.bias`, `blocks.2.qkv.weight`, ...); sum and checksums differ

Run metadata: attempt=0, backend=gloo, device=cpu, world=2

![loss and incidents](runguard.report.png)

## Incidents

### #1 replica_inconsistency: data-parallel replicas disagree

| | |
|---|---|
| Trigger | replica at step 150 |
| Recommendation | **restart** (stop, replace the suspect node, restart from a checkpoint) |
| Status | resolved: run restored to step 100 |
| Rollback target | step 100, `runs\gloo_spawn2\partialstep\ckpt100.pt` (verified) |
| Suspect ranks | [1] |

**Why.** data-parallel replicas diverged: rank(s) [1] hold weights different from rank 0 (last consistent check at step 100); suspect that node. Restart: take the node of suspect rank(s) [1] out of service, roll back to the checkpoint at step 100 (runs\gloo_spawn2\partialstep\ckpt100.pt, verified: update_recomputed, complete).

## Checkpoints

| step | path | optimizer state verified | complete | file sha256 | pre-flight |
|---|---|---|---|---|---|
| 100 | `runs\gloo_spawn2\partialstep\ckpt100.pt` | yes | yes | `a266c2898b8a1e3e` | - |

Verified: the state saved equals the optimizer state the integrity checks last confirmed, on every rank. Complete: model, optimizer, every rank's RNG and data position were saved (`capture`). The file hash is taken after saving (`checkpoint_saved`) and checked again before a recovery loads it. Rollback and restart targets prefer verified, complete checkpoints; in enforce mode only complete, hashed ones are used. What verified covers depends on the optimizer's integrity level (above).

## Recovery plans (pre-flight)

- step -1: restart for incident #1 (replica_inconsistency): target step 100 `runs\gloo_spawn2\partialstep\ckpt100.pt`
  - `runs\gloo_spawn2\partialstep\ckpt100.pt`: ok; file sha256 matches (1 file(s), 10485250 bytes); optimizer state verified at save; complete training state (model, optimizer, rng, data)

## Restores

- step 100: from `runs\gloo_spawn2\partialstep\ckpt100.pt`; loaded state matches its saved fingerprint; resolves incident(s) [1]
  - data: match (returned to the caller to reposition the data)
  - model: match
  - optimizer: match
  - rng: match
  - scaler: not saved
  - scheduler: not saved
- rollback check, restore of step 100 at 100: **mismatch** (21 losses, worst relative difference 3.16e-05). the first 20 losses after the restore equal the original run's bit for bit, then they differ from step 121 (relative 3.16e-05): state that acts later was not restored (gradient-scaler growth / backoff, scheduler milestones, data at an epoch boundary)

## Decision timeline

| step | decision | incident | classification |
|---|---|---|---|
| 0 | continue | - | - |
| 150 | restart | 1 | replica_inconsistency |
| 100 | *RunGuard state restored (new process)* | | |
| 100 | *restored from `runs\gloo_spawn2\partialstep\ckpt100.pt`* | [1] | |
| 101 | continue | - | - |

## Method

- **Detector**: e-detector (conformal p-values, calibrated tail e-values, mixture Shiryaev-Roberts) over loss, gnorm, gmax, uratio, stale, curv. Alarm threshold 2e+04 = 1000 / 0.05: the design target is at most 0.05 false alarms per 1000 steps. That bound is a theorem for valid e-values; it assumes exchangeable residuals and a calibration that matches the run, neither of which a training run guarantees (README: what the detector assumes). Calibration: 29 small byte-level GPT runs, stable controls (spikewatch results/small_eval.json); measured false-alarm rates are in the README. Armed after step 150.
- **Optimizer-state integrity**, checked every 1 step(s): the state must be unchanged between steps and while AMP skips a step; Adam sum invariants (sum m' = b1 sum m + (1-b1) sum g, same for v with g^2, accumulated in float64) at every checked step; and the update itself recomputed in float64 at 64 random elements of 8 tensors per checked step (round robin), from the step's own hyperparameters. Expected values come from the state recorded after the last verified step, not from the state being checked. Tolerances are float rounding bounds (rtol 1e-05), not learned. This run's optimizer is covered at level `update_recomputed`: between-step exact checks, in-step moment-sum identities, and the Adam / AdamW update recomputed in float64 on sampled elements (sampled: see coverage).
- **Recovery safety**: in shadow mode nothing is acted on. In enforce mode only rollback / restart / stop halt the loop (watch never does); the target checkpoint's files are re-hashed before loading and a changed one is rejected; after 2 recoveries within 2000 steps the next hard decision is stop; after a restore the first 20 losses are compared with the original run's, and when they are bit-exact up to 200 more (rollback check); a restore that leaves a saved component out is flagged incomplete. Enforce mode recovers only to checkpoints with complete training state and a file hash (otherwise: stop), and restores strictly: a missing or mismatched component, another world size or CUDA device count rejects the checkpoint instead of continuing.
- **Spike vs divergence**: a loss excursion opens at > max(8.0 sigma, 0.05 x baseline) over the median of the previous 100 losses. Recovered = 20 consecutive losses back within max(3.0 sigma, 0.01 x baseline) -> continue. Divergence = no recovery within 300 steps, the median of 5 consecutive losses more than 3.0 x baseline above it, non-finite state, or 3 consecutive non-finite steps -> rollback to a checkpoint at least 50 steps before the incident opened. Alarms without a loss excursion close as benign after 100 quiet steps.
- **Hardware suspicion** (restart): integrity violations, or replicas holding different weights (checked every 50 steps).
- These rules are policy, stated here so the recommendation can be checked; they are not a learned classifier.
