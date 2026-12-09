# RunGuard recovery report: mg-bitflip

> **Action required: RESTART** (incident #1, optimizer_state_corruption, decided at step 151). optimizer-state invariant failed at step 151: between_exp_avg on blocks.1.qkv.weight (rank 1); worst |observed - expected| is 3.82e+44x the float tolerance. The state is not what the optimizer computes: suspect hardware or memory corruption. Restart: take the node of suspect rank(s) [1] out of service, no usable checkpoint at or before step 150 is known: restart from the earliest available.

## Audit trail

- Log: `runguard.jsonl`, 8 records, hash chain **intact**
- Head hash: `3304993da4fd33a4b701ca596dfd43b5018539e479517f32d6cb37f827621604`
- Replay: the policy re-run on the 152 logged steps **reproduces all 2 logged decisions**.
- Check it yourself: `runguard verify <log>` and `runguard replay <log>`.

## Run

| | |
|---|---|
| RunGuard / torch | 0.1.0 / 2.6.0+cu124 |
| Mode | enforce (the loop acts on rollback / restart / stop) |
| Optimizer | AdamW (in-step invariants: yes) |
| World size | 2 (replicated; replica checks: on) |
| Steps monitored | 152 (steps 0 to 151) |
| Detector alarms | 0 |
| Incidents | 1: 1 optimizer_state_corruption |
| Checkpoints registered | 0 (0 verified, 0 complete, 0 hashed on disk, 0 rejected) |
| Restores | 0; rollback checks: none |
| Rank reports | 0 |
| Integrity | 152 steps checked, 0 violations |

Run metadata: backend=gloo, device=cuda:0, world=2

![loss and incidents](runguard.report.png)

## Incidents

### #1 optimizer_state_corruption: optimizer state corrupted (invariant violated)

| | |
|---|---|
| Trigger | integrity at step 151 |
| Recommendation | **restart** (stop, replace the suspect node, restart from a checkpoint) |
| Status | **action required** |
| Suspect ranks | [1] |

**Why.** optimizer-state invariant failed at step 151: between_exp_avg on blocks.1.qkv.weight (rank 1); worst |observed - expected| is 3.82e+44x the float tolerance. The state is not what the optimizer computes: suspect hardware or memory corruption. Restart: take the node of suspect rank(s) [1] out of service, no usable checkpoint at or before step 150 is known: restart from the earliest available.

| step | rank | check | tensor | expected | observed | x tolerance |
|---|---|---|---|---|---|---|
| 151 | 1 | between_exp_avg | blocks.1.qkv.weight | -8.2017442e-07 | -1.5438274e+31 | 3.82e+44 |

## Checkpoints

None registered (`RunGuard.on_checkpoint`). Rollback decisions cannot name a target.

## Decision timeline

| step | decision | incident | classification |
|---|---|---|---|
| 0 | continue | - | - |
| 151 | restart | 1 | optimizer_state_corruption |

## Method

- **Detector**: anytime-valid e-detector (conformal p-values, calibrated tail e-values, mixture Shiryaev-Roberts) over loss, gnorm, gmax, uratio, stale, curv. Alarm threshold 2e+04 = 1000 / 0.05: the design target is at most 0.05 false alarms per 1000 steps, which holds when the calibration matches the run. Calibration: 29 small byte-level GPT runs, stable controls (spikewatch results/small_eval.json); measured false-alarm rates are in the README. Armed after step 150.
- **Optimizer-state integrity**: Adam sum invariants (sum m' = b1 sum m + (1-b1) sum g, same for v with g^2, accumulated in float64) checked every 1 step(s); the state must be unchanged between steps and while AMP skips a step; and the update itself recomputed in float64 at 64 random elements of 8 random tensors per checked step, from the step's own hyperparameters. Expected values come from the state recorded after the last verified step, not from the state being checked. Tolerances are float rounding bounds (rtol 1e-05), not learned.
- **Recovery safety**: in shadow mode nothing is acted on. In enforce mode only rollback / restart / stop halt the loop (watch never does); the target checkpoint's files are re-hashed before loading and a changed one is rejected; after 2 recoveries within 2000 steps the next hard decision is stop; after a restore the first 20 losses are compared with the original run's, and when they are bit-exact up to 200 more (rollback check); a restore that leaves a saved component out is flagged incomplete.
- **Spike vs divergence**: a loss excursion opens at > max(8.0 sigma, 0.05 x baseline) over the median of the previous 100 losses. Recovered = 20 consecutive losses back within max(3.0 sigma, 0.01 x baseline) -> continue. Divergence = no recovery within 300 steps, the median of 5 consecutive losses more than 3.0 x baseline above it, non-finite state, or 3 consecutive non-finite steps -> rollback to a checkpoint at least 50 steps before the incident opened. Alarms without a loss excursion close as benign after 100 quiet steps.
- **Hardware suspicion** (restart): integrity violations, or replicas holding different weights (checked every 50 steps).
- These rules are policy, stated here so the recommendation can be checked; they are not a learned classifier.
