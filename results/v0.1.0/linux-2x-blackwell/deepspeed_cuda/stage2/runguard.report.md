# RunGuard recovery report

> **Current recommendation: CONTINUE** (continue training) as of step 300.

## Audit trail

- Log: `runguard.jsonl`, 17 records, hash chain **intact**
- Head hash: `471c79bb37930c754a0e1a4a164eda6e7daf82eddead2d876d23af5a73646000`
- Replay: the policy re-run on the 400 logged steps **reproduces all 2 logged decisions**.
- Check it yourself: `runguard verify <log>` and `runguard replay <log>`.

## Run

| | |
|---|---|
| RunGuard / torch | 0.1.0 / 2.11.0+cu128 |
| Mode | enforce (the loop acts on rollback / restart / stop) |
| Optimizer | AdamW (in-step invariants: yes) |
| World size | 2 (sharded optimizer; replica checks: on) |
| Steps monitored | 400 (steps 1 to 300) |
| Detector alarms | 0 |
| Incidents | 0: none |
| Checkpoints registered | 1 (1 verified, 1 complete, 1 hashed on disk, 0 rejected) |
| Restores | 1; rollback checks: 1 exact |
| Rank reports | 0 |
| Integrity | 100 steps checked, 0 violations |

Run metadata: framework=deepspeed, optimizer_wrapper=DeepSpeedZeroOptimizer, zero_stage=2

## Incidents

None. No detector alarm, loss excursion, non-finite value or integrity violation.

## Checkpoints

| step | path | optimizer state verified | complete | file sha256 | pre-flight |
|---|---|---|---|---|---|
| 200 | `<repo>/runs/repro/deepspeed_cuda/stage2/ckpt/global_step200` | yes | yes | `2ea347801dd66e3b` | - |

Verified: the state saved equals the optimizer state the integrity checks last confirmed, on every rank. Complete: model, optimizer, every rank's RNG and data position were saved (`capture`). The file hash is taken after saving (`checkpoint_saved`) and checked again before a recovery loads it. Rollback and restart targets prefer verified, complete checkpoints.

## Restores

- step 200: from `<repo>/runs/repro/deepspeed_cuda/stage2/ckpt/global_step200`; loaded state matches its saved fingerprint; resolves incident(s) -
  - data: match (repositioned)
  - model: match
  - optimizer: match
  - rng: match
  - scheduler: not saved
- rollback check, restore of step 200 at 200: **exact** (100 losses, worst relative difference 0). the first 100 losses after the restore equal the original run's bit for bit

## Decision timeline

| step | decision | incident | classification |
|---|---|---|---|
| 1 | continue | - | - |
| 200 | *RunGuard state restored (new process)* | | |
| 200 | *restored from `<repo>/runs/repro/deepspeed_cuda/stage2/ckpt/global_step200`* | - | |
| 201 | continue | - | - |

## Method

- **Detector**: anytime-valid e-detector (conformal p-values, calibrated tail e-values, mixture Shiryaev-Roberts) over loss, gnorm, gmax, uratio, stale, curv. Alarm threshold 2e+04 = 1000 / 0.05: the design target is at most 0.05 false alarms per 1000 steps, which holds when the calibration matches the run. Calibration: 29 small byte-level GPT runs, stable controls (spikewatch results/small_eval.json); measured false-alarm rates are in the README. Armed after step 200.
- **Optimizer-state integrity**: Adam sum invariants (sum m' = b1 sum m + (1-b1) sum g, same for v with g^2, accumulated in float64) checked every 1 step(s); the state must be unchanged between steps and while AMP skips a step; and the update itself recomputed in float64 at 64 random elements of 8 random tensors per checked step, from the step's own hyperparameters. Expected values come from the state recorded after the last verified step, not from the state being checked. Tolerances are float rounding bounds (rtol 1e-05), not learned.
- **Recovery safety**: in shadow mode nothing is acted on. In enforce mode only rollback / restart / stop halt the loop (watch never does); the target checkpoint's files are re-hashed before loading and a changed one is rejected; after 2 recoveries within 2000 steps the next hard decision is stop; after a restore the first 20 losses are compared with the original run's, and when they are bit-exact up to 200 more (rollback check); a restore that leaves a saved component out is flagged incomplete.
- **Spike vs divergence**: a loss excursion opens at > max(8.0 sigma, 0.05 x baseline) over the median of the previous 100 losses. Recovered = 20 consecutive losses back within max(3.0 sigma, 0.01 x baseline) -> continue. Divergence = no recovery within 300 steps, the median of 5 consecutive losses more than 3.0 x baseline above it, non-finite state, or 3 consecutive non-finite steps -> rollback to a checkpoint at least 50 steps before the incident opened. Alarms without a loss excursion close as benign after 100 quiet steps.
- **Hardware suspicion** (restart): integrity violations, or replicas holding different weights (checked every 50 steps).
- These rules are policy, stated here so the recommendation can be checked; they are not a learned classifier.
