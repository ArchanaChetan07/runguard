# RunGuard recovery report: demo-gpt

> **Current recommendation: CONTINUE** (continue training) as of step 3999.

## Audit trail

- Log: `runguard.jsonl`, 123 records, hash chain **intact**
- Head hash: `346fc72b299c6402ebcc6136f54434df3d536d0c0b1e81aadc1b70380ed036d2`
- Replay: the policy re-run on the 4751 logged steps **reproduces all 9 logged decisions**.
- Check it yourself: `runguard verify <log>` and `runguard replay <log>`.

## Run

| | |
|---|---|
| RunGuard / torch | 0.1.0 / 2.6.0+cu124 |
| Mode | enforce (the loop acts on rollback / restart / stop) |
| Optimizer | AdamW (in-step invariants: yes) |
| World size | 1 (replicated; replica checks: off) |
| Steps monitored | 4751 (steps 0 to 3999) |
| Detector alarms | 2 |
| Incidents | 3: 1 recoverable_spike, 1 divergence, 1 optimizer_state_corruption |
| Checkpoints registered | 17 (17 verified, 17 complete, 17 hashed on disk, 0 rejected) |
| Restores | 2; rollback checks: 2 close |
| Rank reports | 0 |
| Integrity | 4751 steps checked, 1 violations |

Run metadata: device=cuda, model=byte GPT d=128 L=4

![loss and incidents](runguard.report.png)

## Incidents

### #1 recoverable_spike: loss spike that recovered on its own

| | |
|---|---|
| Trigger | loss_excursion at step 1500 |
| Recommendation | **continue** (continue training) |
| Status | closed at step 1595 |
| Loss | baseline 1.922 (sigma 0.08488); excursion at step 1500; peak 5.475 at step 1500 (severity 1.85 x baseline) |

**Why.** loss rose to 5.475 (185% above baseline 1.922, 42 sigma) at step 1500 and was back in its band for 20 steps by step 1595

Detector alarms (signals with tail events in the 200 steps before):

- step 1503: log R = 10.9; curv (1 tail, min p 0.0015), gmax (6 tail, min p 0.0019), gnorm (6 tail, min p 0.00063), loss (5 tail, min p 0.00031), stale (4 tail, min p 0.0011), uratio (7 tail, min p 7.6e-05)

### #2 divergence: training diverged

| | |
|---|---|
| Trigger | loss_excursion at step 2201 |
| Recommendation | **rollback** (stop and roll back) |
| Status | resolved: run restored to step 2000 |
| Loss | baseline 1.808 (sigma 0.08961); excursion at step 2201; peak 5.374 at step 2203 (severity 1.97 x baseline) |
| Rollback target | step 2000, `runs\repro\demo\ckpt\step002000.pt` (verified) |

**Why.** loss has not returned to its baseline band (1.808 + max(3.0 sigma, 1%)) within 300 steps of the excursion at step 2201; last out-of-band loss at step 2501, peak 5.374. Roll back to the checkpoint at step 2000 (runs\repro\demo\ckpt\step002000.pt, verified, complete).

Detector alarms (signals with tail events in the 200 steps before):

- step 2202: log R = 10.2; gmax (2 tail, min p 0.0017), gnorm (2 tail, min p 0.00024), loss (3 tail, min p 0.00021), stale (3 tail, min p 0.00019), uratio (3 tail, min p 0.0015)

### #3 optimizer_state_corruption: optimizer state corrupted (invariant violated)

| | |
|---|---|
| Trigger | integrity at step 3000 |
| Recommendation | **restart** (stop, replace the suspect node, restart from a checkpoint) |
| Status | resolved: run restored to step 2750 |
| Rollback target | step 2750, `runs\repro\demo\ckpt\step002750.pt` (verified) |
| Suspect ranks | [0] |

**Why.** optimizer-state invariant failed at step 3000: between_exp_avg on blocks.1.qkv.weight (rank 0); worst |observed - expected| is 9.87e+45x the float tolerance. The state is not what the optimizer computes: suspect hardware or memory corruption. Restart: take the node of suspect rank(s) [0] out of service, roll back to the checkpoint at step 2750 (runs\repro\demo\ckpt\step002750.pt, verified, complete).

| step | rank | check | tensor | expected | observed | x tolerance |
|---|---|---|---|---|---|---|
| 3000 | 0 | between_exp_avg | blocks.1.qkv.weight | 0.0055962455 | 1.4768285e+34 | 9.87e+45 |

## Checkpoints

| step | path | optimizer state verified | complete | file sha256 | pre-flight |
|---|---|---|---|---|---|
| 250 | `runs\repro\demo\ckpt\step000250.pt` | yes | yes | `39a164d1b79a8a43` | - |
| 500 | `runs\repro\demo\ckpt\step000500.pt` | yes | yes | `846de3739d765257` | - |
| 750 | `runs\repro\demo\ckpt\step000750.pt` | yes | yes | `a0c5012d4eb25996` | - |
| 1000 | `runs\repro\demo\ckpt\step001000.pt` | yes | yes | `c3a7e5dfaed13647` | - |
| 1250 | `runs\repro\demo\ckpt\step001250.pt` | yes | yes | `74c30f6083d36609` | - |
| 1500 | `runs\repro\demo\ckpt\step001500.pt` | yes | yes | `d841ef004fe2c0d8` | - |
| 1750 | `runs\repro\demo\ckpt\step001750.pt` | yes | yes | `b5e0123360214bd3` | - |
| 2000 | `runs\repro\demo\ckpt\step002000.pt` | yes | yes | `061e57e6124ad6e5` | - |
| 2250 | `runs\repro\demo\ckpt\step002250.pt` | yes | yes | `021b92dd2ac60450` | - |
| 2500 | `runs\repro\demo\ckpt\step002500.pt` | yes | yes | `fd30cba9304edeaf` | - |
| 2250 | `runs\repro\demo\ckpt\step002250.pt` | yes | yes | `021b92dd2ac60450` | - |
| 2500 | `runs\repro\demo\ckpt\step002500.pt` | yes | yes | `fd30cba9304edeaf` | - |
| 2750 | `runs\repro\demo\ckpt\step002750.pt` | yes | yes | `cbf467df3e2ba942` | - |
| 3000 | `runs\repro\demo\ckpt\step003000.pt` | yes | yes | `c4f8d8020f840b50` | - |
| 3250 | `runs\repro\demo\ckpt\step003250.pt` | yes | yes | `4d0a8831e0936c93` | - |
| 3500 | `runs\repro\demo\ckpt\step003500.pt` | yes | yes | `963851623d8c02d6` | - |
| 3750 | `runs\repro\demo\ckpt\step003750.pt` | yes | yes | `39817d1d22364afd` | - |

Verified: the state saved equals the optimizer state the integrity checks last confirmed, on every rank. Complete: model, optimizer, every rank's RNG and data position were saved (`capture`). The file hash is taken after saving (`checkpoint_saved`) and checked again before a recovery loads it. Rollback and restart targets prefer verified, complete checkpoints.

## Recovery plans (pre-flight)

- step 2501: rollback for incident #2 (divergence): target step 2000 `runs\repro\demo\ckpt\step002000.pt`
  - `runs\repro\demo\ckpt\step002000.pt`: ok; file sha256 matches (1 file(s), 10620885 bytes); optimizer state verified at save; complete training state (model, optimizer, rng, data)
- step 3000: restart for incident #3 (optimizer_state_corruption): target step 2750 `runs\repro\demo\ckpt\step002750.pt`
  - `runs\repro\demo\ckpt\step002750.pt`: ok; file sha256 matches (1 file(s), 10638805 bytes); optimizer state verified at save; complete training state (model, optimizer, rng, data)

## Restores

- step 2000: from `runs\repro\demo\ckpt\step002000.pt`; loaded state matches its saved fingerprint; resolves incident(s) [2]
  - data: match (returned to the caller to reposition the data)
  - model: match
  - optimizer: match
  - rng: match
  - scaler: not saved
  - scheduler: not saved
- step 2750: from `runs\repro\demo\ckpt\step002750.pt`; loaded state matches its saved fingerprint; resolves incident(s) [3]
  - data: match (returned to the caller to reposition the data)
  - model: match
  - optimizer: match
  - rng: match
  - scaler: not saved
  - scheduler: not saved
- rollback check, restore of step 2000 at 2000: **close** (20 losses, worst relative difference 1.19e-07). the first 20 losses after the restore match the original run within 1.2e-07 (relative; limit 0.001): non-deterministic kernels
- rollback check, restore of step 2750 at 2750: **close** (20 losses, worst relative difference 2.06e-07). the first 20 losses after the restore match the original run within 2.1e-07 (relative; limit 0.001): non-deterministic kernels

## Decision timeline

| step | decision | incident | classification |
|---|---|---|---|
| 0 | continue | - | - |
| 1500 | watch | 1 | - |
| 1595 | continue | 1 | recoverable_spike |
| 1596 | continue | - | - |
| 2201 | watch | 2 | - |
| 2501 | rollback | 2 | divergence |
| 2000 | *restored from `runs\repro\demo\ckpt\step002000.pt`* | [2] | |
| 2001 | continue | - | - |
| 3000 | restart | 3 | optimizer_state_corruption |
| 2750 | *restored from `runs\repro\demo\ckpt\step002750.pt`* | [3] | |
| 2751 | continue | - | - |

## Method

- **Detector**: anytime-valid e-detector (conformal p-values, calibrated tail e-values, mixture Shiryaev-Roberts) over loss, gnorm, gmax, uratio, stale, curv. Alarm threshold 2e+04 = 1000 / 0.05: the design target is at most 0.05 false alarms per 1000 steps, which holds when the calibration matches the run. Calibration: 29 small byte-level GPT runs, stable controls (spikewatch results/small_eval.json); measured false-alarm rates are in the README. Armed after step 800.
- **Optimizer-state integrity**: Adam sum invariants (sum m' = b1 sum m + (1-b1) sum g, same for v with g^2, accumulated in float64) checked every 1 step(s); the state must be unchanged between steps and while AMP skips a step; and the update itself recomputed in float64 at 64 random elements of 8 random tensors per checked step, from the step's own hyperparameters. Expected values come from the state recorded after the last verified step, not from the state being checked. Tolerances are float rounding bounds (rtol 1e-05), not learned.
- **Recovery safety**: in shadow mode nothing is acted on. In enforce mode only rollback / restart / stop halt the loop (watch never does); the target checkpoint's files are re-hashed before loading and a changed one is rejected; after 2 recoveries within 2000 steps the next hard decision is stop; after a restore the first 20 losses are compared with the original run's, and when they are bit-exact up to 200 more (rollback check); a restore that leaves a saved component out is flagged incomplete.
- **Spike vs divergence**: a loss excursion opens at > max(8.0 sigma, 0.05 x baseline) over the median of the previous 100 losses. Recovered = 20 consecutive losses back within max(3.0 sigma, 0.01 x baseline) -> continue. Divergence = no recovery within 300 steps, the median of 5 consecutive losses more than 3.0 x baseline above it, non-finite state, or 3 consecutive non-finite steps -> rollback to a checkpoint at least 50 steps before the incident opened. Alarms without a loss excursion close as benign after 100 quiet steps.
- **Hardware suspicion** (restart): integrity violations, or replicas holding different weights (checked every 50 steps).
- These rules are policy, stated here so the recommendation can be checked; they are not a learned classifier.
