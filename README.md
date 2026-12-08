# RunGuard

**Detect, diagnose and recover failing PyTorch / DeepSpeed training runs, with an auditable recovery report.**

RunGuard sits in the training loop and, every step, answers one question: *continue, roll back,
restart, or stop for an operator?* It explains each answer with the evidence behind it, names the
checkpoint to return to, and writes everything to a tamper-evident log from which anyone can
re-derive the decisions. It starts in **shadow mode**: it recommends, and the loop acts on nothing
until you switch it to enforce.

| Requirement | How RunGuard does it |
|---|---|
| Integrates with PyTorch and DeepSpeed | optimizer hooks; `RunGuard(model, optimizer)` or `DeepSpeedGuard(engine)`; DDP and ZeRO 0-2 tested |
| Detects loss divergence and anomalous gradient behaviour | anytime-valid e-detector over loss, grad norm, per-tensor grad max, Adam update ratio, second-moment staleness, curvature |
| Detects optimizer-state corruption | Adam invariants inside and between steps, a float64 recomputation of the update at sampled elements, replica checksums across data-parallel ranks; no learned thresholds |
| Distinguishes recoverable spikes from divergence | incident tracker: excursion vs. frozen pre-incident baseline; recovery band, patience, sustained-severity and non-finite rules |
| Recommends rollback, restart or continue | `step()` returns a `Decision` (continue / watch / rollback / restart / stop) with reason, target checkpoint, suspect ranks |
| Produces an auditable recovery report | hash-chained JSONL audit log + Markdown report; `runguard verify` / `runguard replay` re-check it |

## Production readiness: status of the five review items

| # | Item | Status |
|---|---|---|
| 1 | Checkpoint completeness | **Done.** Full-state checkpoints (model, optimizer, scheduler, AMP scaler, every rank's RNG, data position) with per-component SHA-256 digests; file hash + pre-flight before loading; a restore that leaves a saved component out is flagged; the losses after a restore are compared with the original run's. A run that crashes and is restored in a new process ends **bitwise identical** to an uninterrupted run (weights and optimizer state, CPU and CUDA), and leaving out any one component is caught. |
| 2 | Adam integrity checks | **Done; 58 configurations on CPU and CUDA (11,600 clean steps): 0 false violations.** Expected values come from state recorded after the last verified step, never from the state under test. Detection probability of the sampled check measured against theory. Limits below (non-Adam update rules, bf16 weights, sampling). |
| 3 | False-positive rate | **Measured, not a guarantee.** 18 clean 20,000-step runs, 6 architectures, CPU and CUDA (342,000 monitored steps): 1 detector alarm (0.003 per 1000 steps, 95% CI up to 0.016), closed as benign without a halt; 0 would-be rollbacks; 0 integrity violations in 360,000 checked steps. On held-out OLMo pretraining the same detector ran *above* target (4.7% of windows). The 0.05 / 1000 steps figure stays a *design target*. |
| 4 | Distributed GPU testing | **Partly done.** Dead rank, hung rank, corrupted rank and silent gradient divergence pass with real processes (gloo, CPU and one GPU) and under DeepSpeed. **Not yet run on a multi-GPU node with NCCL**; `examples/multigpu_faults.py` is ready for it. |
| 5 | Recovery safety | **Done.** Shadow mode by default; `watch` never halts; enforce mode re-hashes the target before loading, rejects changed checkpoints, escalates to `stop` after 2 recoveries in 2000 steps, and checks the restored run against the original. |

Details and evidence for each are in [Results](#results).

## Quick start (PyTorch)

```python
from runguard import Config, RunGuard

guard = RunGuard(model, optimizer, Config.default(),            # mode="shadow" by default
                 audit_path="runs/exp1/runguard.jsonl")
step = 0
while step < total_steps:
    loss = model(next(batches))
    loss.backward()
    guard.after_backward()                                       # optional: pre-clipping gradient stats
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(); scheduler.step(); optimizer.zero_grad()
    d = guard.step(loss, step, grad_norm=gn)
    if d.halt:                                                   # only in enforce mode: rollback / restart / stop
        plan = guard.plan_recovery()                             # re-hashes the target before anything is loaded
        if d.action == "stop" or not plan["ok"]:
            raise SystemExit(d.reason)                           # an operator decides
        payload = torch.load(plan["target"]["path"], map_location="cpu", weights_only=False)
        r = guard.restore(payload, scheduler=scheduler, scaler=scaler,   # every component checked
                          reposition=batches.load_state_dict)            # data first, then the RNG
        if r["incomplete"]:
            print("restore incomplete:", r["incomplete"])        # a saved component was not restored
        step = plan["target"]["step"] + 1
        continue
    if step % 1000 == 0:
        torch.save(guard.capture(step, path, scheduler=scheduler, scaler=scaler,
                                 data_state=batches.state_dict()), path)
        guard.checkpoint_saved(path)                             # hash the file for the pre-flight check
    step += 1
guard.close()                                                    # writes runs/exp1/runguard.report.md
```

Run it in shadow mode first, read the report (what it *would* have done, and whether each
recommendation turned out necessary), then pass `Config.default(mode="enforce")`.
`Config.small_run()` is the preset for short / small runs. Call `guard.step()` once per optimizer
step, on every rank. `capture()` is the full-state checkpoint; `on_checkpoint()` remains for
checkpoints you save yourself, which RunGuard then marks as of unknown completeness.

## Quick start (DeepSpeed)

```python
from runguard.integrations.deepspeed import DeepSpeedGuard

guard = DeepSpeedGuard(engine, Config.default(mode="enforce"), audit_path="runs/exp1/runguard.jsonl")
for batch in loader:
    loss = engine(batch); engine.backward(loss); engine.step()
    d = guard.step(loss)                       # None between gradient-accumulation boundaries
    if d is not None and d.halt:
        plan = guard.plan_recovery()
        guard.load_checkpoint(save_dir, tag=Path(plan["target"]["path"]).name,
                              reposition=loader.load_state_dict)   # data first, then the RNG
        assert not guard.incomplete, guard.incomplete
    if guard.at_boundary and engine.global_steps % 1000 == 0:
        guard.save_checkpoint(save_dir, data_state=loader.state_dict())
```

The base optimizer under ZeRO's wrapper is found and hooked; each rank checks its own partition of
the fp32 master weights and Adam moments; partial sums are all-reduced; DeepSpeed's pre-clipping
global gradient norm is used; a step skipped on fp16 overflow is recorded as non-finite gradients.
`save_checkpoint` adds every rank's RNG, data position and component digests to `client_state`
(DeepSpeed saves it from rank 0 only) and hashes the checkpoint directory; `load_checkpoint` checks
model, optimizer partition, scheduler, RNG and data position against those digests on every rank
and lists what did not come back as saved in `guard.incomplete`.

## How it decides

**1. Detection (anomalous loss / gradients).** Per signal: a causal robust residual
(median / MAD), a conformal p-value against its own recent history, a cluster-aware tail e-value;
the signals are averaged and fed to a mixture Shiryaev-Roberts statistic. The alarm threshold is
`alarm_window / alarm_alpha` (default 1000 / 0.05). The design target is at most 0.05 false alarms
per 1000 steps; it holds when the calibration matches the run, and the measured rates are below.
Only the tail calibrators are fitted (on stable stretches of OLMo-1B pretraining, or of small GPT
runs for `small_run()`); provenance is in `src/runguard/calibrations/`. The detector is a
streaming port of [spikewatch](../spikewatch) and is tested to reproduce it to 1e-9.

**2. Optimizer-state integrity (corruption).** Three checks, each against state RunGuard recorded
itself, in host memory, after the last step that passed (never against the state being checked):

- *Between steps*: every parameter and state tensor is bit-for-bit what the previous step left
  (per-tensor sums and float64 norms). This also runs on steps AMP skips on overflow, where nothing
  may change.
- *Inside the step*: Adam's moment updates are linear, so `sum m' = b1 sum m + (1-b1) sum g` and
  `sum v' = b2 sum v + (1-b2) sum g^2` hold exactly in real arithmetic; RunGuard checks them with
  float64 accumulation and a tolerance from float rounding.
- *The update itself*: at 64 random elements of 8 tensors per checked step (the tensors in a
  shuffled round-robin, so each is covered once every ceil(N / 8) steps), the step is
  recomputed in float64 from the pre-step values (theta, g, m, v, max v) and the hyperparameters the
  step ran with (captured before it, so a scheduler changing the learning rate afterwards is not a
  violation): m', v', max v' and theta' must match within dtype-rounding bounds. This catches faults
  that leave the moments consistent (a wrong learning rate, a corrupted weight write).

With AMP the expected values use the unscaled gradient (`g / grad_scale` for fused optimizers that
unscale internally). The gradient itself is an input, not something RunGuard can verify on one
rank: across data-parallel ranks the replicas' weights are compared every `replica_check_every`
steps, which catches a gradient corrupted after the all-reduce on one rank.

**3. Incidents and decisions.** Any alarm, loss excursion, non-finite value or violation opens an
incident; the loss baseline (median / MAD of the previous 200 losses) is frozen at that moment.

| Classification | Rule | Decision |
|---|---|---|
| `optimizer_state_corruption` | an invariant failed | **restart**: suspect node named, verified checkpoint before the violation |
| `replica_inconsistency` | replicas hold different weights | **restart**: odd rank named |
| `divergence` | non-finite parameters / state; or 3 consecutive non-finite steps; or the median of 5 consecutive losses > 4x baseline; or no recovery within `patience` (500) steps | **rollback** to a checkpoint >= 50 steps before the incident opened |
| `recoverable_spike` | loss > baseline + max(8 sigma, 5%), then 20 consecutive steps back within max(3 sigma, 1%) | continue |
| `transient_nonfinite` | isolated non-finite loss / gradients, state stayed finite | continue |
| `benign_fluctuation` | detector alarm, no loss excursion within 200 quiet steps | continue |
| any hard decision after `max_recoveries` (2) recoveries within `recovery_window` (2000) steps | | **stop**: an operator decides |

While an incident is undecided the decision is `watch`, which never halts. Hard decisions stay in
force until a restore. These are stated policy, not a learned classifier: on OLMo-1B's tuning split
every major spike (8) recovered, the longest in 191 steps and the worst at 2x baseline loss, so
`patience = 500` and the 4x sustained limit leave margin above both.

**4. Recovery (enforce mode).** `plan_recovery()` re-hashes the target checkpoint's files and
compares them with the hash taken when it was saved; a changed or missing checkpoint is rejected,
logged, and the next usable one checked (targets prefer *verified* and *complete* checkpoints:
verified = the saved optimizer state equals the state the integrity checks last confirmed, on
every rank; complete = model, optimizer, every rank's RNG and data position were saved).
`restore()` loads each component, recomputes its digest and compares it with the saved one,
repositions the data (`reposition=`, before the RNG: creating a `DataLoader` iterator draws from
the global RNG), restores this rank's RNG, and lists any saved component it did not restore as
`incomplete`. The **rollback check** then compares the losses after the restore with the losses
the original run logged after that checkpoint (up to the incident that caused the rollback):
`exact` (bit for bit), `close` (within 1e-3 relative over the first 20: non-deterministic kernels),
or `mismatch` (something was not restored). When the first 20 are bit-exact the comparison goes
on for up to 200 more logged steps, because some state acts only later (a gradient scaler's growth
or backoff, a scheduler milestone, an epoch boundary). It is reported, not acted on.

**5. Rank liveness.** Each rank's daemon thread publishes a heartbeat to the job's c10d store:
a beat counter, its last completed step, and where its training thread is (innermost Python
frames, and whether it is inside a communication call). When a rank makes no progress for
`stall_timeout_s`, or a collective raises (`guard.record_failure(exc)`), it reads every peer twice
and classifies them: *unresponsive* (process died, host or network partitioned), *alive but behind*
(hung in compute / I/O, or a straggler), *alive but not in the collective the others wait in*
(with its location), or *alive and waiting* (the collective itself is stalled). Reports go to a
per-rank file (rank 0 may be the one that died) and into the audit log. Nothing is killed: the
recommendation (restart without the suspect node, from the last verified checkpoint) is for the
operator or the scheduler.

## The audit trail

Every input the policy saw (loss, statistics, violations, replica checks, checkpoints and their
file hashes, recovery plans, rejected checkpoints, restores, rollback checks, rank reports) and
every decision it made goes into `runguard.jsonl`. Each record carries the SHA-256 of the previous
one, so an edit, insertion, deletion or reordering breaks the chain.

```
runguard verify runs/exp1/runguard.jsonl    # hash chain intact?                 (exit 1 if not)
runguard replay runs/exp1/runguard.jsonl    # re-run the policy: same decisions? (exit 1 if not)
runguard report runs/exp1/runguard.jsonl    # (re)write the Markdown report + PNG
runguard status runs/exp1/runguard.jsonl    # current recommendation; exit 2 if action is required;
                                            # warns on rollback-check mismatches, rejected
                                            # checkpoints, rank stalls / failures
```

The report (built from the log alone) leads with the mode and the current recommendation, then
the audit status, every incident with its evidence and (in shadow mode) its outcome, checkpoints
with completeness and file hashes, recovery plans, restores with per-component digest checks and
rollback checks, rank reports, the decision timeline and the method.

## Results

All numbers below were produced by the code in this repository, on a Windows workstation with one
NVIDIA T1000 (8 GB) and WSL2 for DeepSpeed.

**Tests** (`pytest`, 66 passed, about 1.5-2.5 minutes on CPU): bit-exact equivalence with the batch detector, every policy branch, Adam-family optimizers with no false violations, corruption inside, between and during AMP-skipped steps, round-robin sampling covering every tensor once per cycle, a scheduler changing the learning rate after the step, ZeRO-style per-group stepping, a DeepSpeed-style engine restore with every component's digest matched, sharded checkpoints saved by one rank, tamper detection, replay across rollbacks and new processes, full-state rollbacks (exact, mismatch, tampered, new process, GPU-mapped, a missing component flagged incomplete), the extended rollback check (followed past the first 20 losses when bit-exact, stopped when only close, concluded when interrupted by another restore), shadow mode, the recovery budget, two-process DDP and three-process rank failures (dead, hung, briefly slow) over gloo.

### 1. Checkpoint completeness

| Where | What was restored | Rollback check |
|---|---|---|
| `tests/test_safety.py`, CPU, dropout + StepLR + data generator | model, optimizer, scheduler, RNG, data position: all digests match | **exact** (120/120 losses bit for bit), also in a new process and after `map_location="cuda"` |
| same, data position deliberately not restored | | **mismatch**, naming the data position as a likely cause |
| same, newest checkpoint silently overwritten on disk | pre-flight rejects it (sha256 changed), plan re-targets the previous one | |
| `examples/multigpu_faults.py`, 2 processes, gloo, one GPU | model, optimizer, RNG, data on both ranks: match | **exact** on both ranks |
| `examples/deepspeed_check.py`, DeepSpeed 0.20.1, ZeRO 0 / 1 / 2, 2 ranks, reloaded in a fresh guard | model, optimizer partition, RNG, data position: digests match on both ranks, nothing incomplete; 1 / 3 / 3 checkpoint files hashed | **exact** over all 100 steps after the restore, every stage, both ranks |
| `examples/demo_gpt.py`, GPU, two real recoveries | model, optimizer, RNG, data: match; pre-flight sha256 ok | **close**: 2.4e-7 and 2.5e-7 relative (non-deterministic GPU kernels) |

**Continuity across a crash** (`examples/continuity_check.py`): an MLP with dropout, a torch
`DataLoader` shuffling every epoch from a seeded sampler, a warmup + cosine schedule, a
`GradScaler` whose scale changes every 50 steps (fp16 on CUDA, bf16 autocast on CPU), gradient
accumulation 2 and deterministic algorithms; 600 steps. A second process saves a full-state
checkpoint at step 300 (mid-epoch) and dies at step 420 without shutting down; a third process
restores it through RunGuard and trains to 600. Compared with one uninterrupted run:

| Resume | CPU: final state / first differing loss / RunGuard | CUDA: final state / first differing loss / RunGuard |
|---|---|---|
| full restore | **bitwise equal** / none / exact (100 losses) | **bitwise equal** / none / exact (104 losses) |
| data repositioned after the RNG restore | differs / 301 / mismatch | equal / none / exact (dropout uses the CUDA generator) |
| RNG not restored | differs / 301 / mismatch, `incomplete: rng` | differs / 301 / mismatch, `incomplete: rng` |
| data position not restored | differs / 301 / mismatch | differs / 301 / mismatch |
| scheduler not restored | differs / 303 / mismatch, `incomplete: scheduler` | differs / 303 / mismatch, `incomplete: scheduler` |
| gradient scaler not restored | equal / none / exact, `incomplete: scaler` | differs / 353 / mismatch (after 52 bit-exact steps), `incomplete: scaler` |

Every omission that changes the run is caught, and every omitted component is named at restore
time. Two bugs this check found are fixed: the data had to be repositioned before the RNG
restore (now `restore(reposition=...)`), and a 20-step rollback check missed the scaler (the run
diverged at step 353), hence the extended window for bit-exact restores.

A restore onto a different world size restores model and optimizer but not the per-rank RNG and
data positions, and says so. What RunGuard cannot capture for you: a `DataLoader`'s position
unless you pass it (`data_state`, e.g. a stateful loader's `state_dict()`), and communicator state
(NCCL communicators are recreated on restart; nothing in them needs restoring).

### 2. Adam integrity checks

`examples/validate_integrity.py`: for every configuration, 200 clean steps (every violation is a
false positive), then one run per injected fault, which counts as detected if a violation is
raised at the faulty step itself. Faults on a 512x512 weight: one exponent bit of a momentum
element; one second-moment element x1000; an exponent bit, a high mantissa bit and the lowest
mantissa bit of a weight (between steps); the step writing the momentum x(1+1e-3) and x(1+1e-6),
the weights x(1+1e-4), or using twice the learning rate (inside the step).

| optimizer | precision | configurations | clean violations / checked steps | `m_expbit_between` | `v_x1000_between` | `p_expbit_between` | `p_mantissa_between` | `p_lsb_between` | `m_scale_inside_1e-3` | `m_scale_inside_1e-6` | `p_scale_inside_1e-4` | `lr_x2_inside` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Adam, AdamW | amp_bf16 | 8 (cpu, cuda) | 0 / 1,600 | yes | yes | yes | yes | no | yes | yes | yes | yes |
| Adam, AdamW | amp_fp16 | 6 (cuda) | 0 / 1,200 | yes | yes | yes | yes | no | yes | yes | yes | yes |
| Adam, AdamW | bf16_params | 8 (cpu, cuda) | 0 / 1,600 | yes | yes | yes | yes | yes | no | no | no | yes |
| Adam, AdamW | fp32 | 22 (cpu, cuda) | 0 / 4,400 | yes | yes | yes | yes | no | yes | yes | yes | yes |
| Adamax | fp32 | 4 (cpu, cuda) | 0 / 800 | yes | yes | yes | yes | no | yes | no | no | no |
| NAdam | fp32 | 6 (cpu, cuda) | 0 / 1,200 | yes | yes | yes | yes | no | yes | no | no | no |
| RAdam | fp32 | 4 (cpu, cuda) | 0 / 800 | yes | yes | yes | yes | no | no | no | no | no |

`yes`: a violation at the faulty step itself. Every configuration ran 200 clean steps with every
step checked. The one-ulp flip of the lowest mantissa bit is below every check except with bf16
weights (where one ulp is large). With bf16 weights the in-step tolerance is wide (see
Limitations), so small in-step faults go unseen; the between-step checks stay exact. NAdam,
RAdam and Adamax have no update recomputation, and a whole-tensor 1e-3 momentum fault inside the
step sits at the sum invariants' tolerance: caught for NAdam and Adamax (NAdam at 1.3x the
tolerance), just missed for RAdam; smaller faults are not seen. With fp16 AMP, a weight
corrupted so badly that every later step overflows is still caught: the optimizer skips those
steps, and a skipped step must leave the state unchanged. The `p_scale_inside_1e-4` fault (one
tensor, one step) is caught here because that tensor was among the 8 recomputed at that step; how
often that happens in general is measured in the next table.

**Sampling: how often is a fault inside one step caught?** (`examples/sampling_detection.py`,
CPU, AdamW, every step checked.) A fault between steps is caught by exact checks whatever its
size. A fault *inside* a step that leaves the moments consistent (the step writes slightly wrong
weights) is visible only to the update recomputation: 8 tensors per step in a shuffled
round-robin, 64 random elements in each. For a one-step fault on a fraction f of one of N tensors,
P(caught) = (k / N) (1 - (1 - f)^s). Measured with the weight write x(1 + 1e-3), a fault every
third step, 400 faults per row, against that formula:

| model (tensors) | one-step fault on | measured (95% CI) | theory |
|---|---|---|---|
| net9 (9) | whole tensor | 354/400 = 0.885 (0.850-0.915) | 0.889 |
| net9 (9) | 1% of its elements | 183/400 = 0.458 (0.408-0.508) | 0.468 |
| net9 (9) | one element | 55/400 = 0.138 (0.105-0.175) | 0.153 |
| gpt37 (37) | whole tensor | 81/400 = 0.203 (0.164-0.245) | 0.216 |
| gpt37 (37) | 1% of its elements | 38/400 = 0.095 (0.068-0.128) | 0.094 |
| gpt37 (37) | one element | 23/400 = 0.058 (0.037-0.085) | 0.041 |
| gpt101 (101) | whole tensor | 34/400 = 0.085 (0.060-0.117) | 0.079 |
| gpt101 (101) | 1% of its elements | 16/400 = 0.040 (0.023-0.064) | 0.035 |
| gpt101 (101) | one element | 7/400 = 0.018 (0.007-0.036) | 0.016 |

A fault that persists on one tensor (the same wrong write every step from a random start, 100
trials per model) is caught when its turn comes:

| model (tensors) | round-robin cycle | steps to detection: mean (theory) | max (bound) | missed |
|---|---|---|---|---|
| net9 (9) | 2 steps | 1.07 (1.06) | 2 (3) | 0/100 |
| gpt37 (37) | 5 steps | 3.04 (2.81) | 8 (9) | 0/100 |
| gpt101 (101) | 13 steps | 7.14 (6.81) | 21 (25) | 0/100 |

A one-element momentum fault inside the step (exponent bit flipped) was caught 100/100, 100/100, 100/100 times on the
three models by the sum invariants, without sampling. What this means at scale (same formula,
k = 8, not measured):

| model | tensors N | whole tensor, one step: 8/N | persistent, one tensor: mean / worst steps |
|---|---|---|---|
| GPT-2 124M | 148 | 5.4% | 10 / 37 |
| Llama-2 7B | 291 | 2.7% | 19 / 73 |
| Llama-2 70B | 723 | 1.1% | 46 / 181 |

So the recomputation is a **persistent-fault** detector with a hard latency bound (a broken
kernel, a wrong learning rate, a bad memory region rewritten every step), not a per-step
guarantee: a single corrupted write of one tensor in one step of a 7B model is caught 2.7% of the
time, and a single wrong element essentially never (64 samples of 16.8M). Raising
`integrity_sample_tensors` buys coverage linearly at a cost (Overhead below). Under ZeRO-1/2 each
rank's optimizer holds a few flat partitions instead of hundreds of tensors, so every partition
is sampled every step and the element fraction f decides (a whole 4096x4096 matrix is ~2% of a
7B model's partition on 8 GPUs: about 70% per step).

### 3. False-positive rate

`examples/false_alarms.py`: clean runs of 20,000 steps, nothing injected, RunGuard in shadow mode
with `Config.small_run()` (calibrated on small byte-level GPT runs), integrity checks every step
and a checkpoint registered every 1000 steps. Every alarm, incident, would-be rollback, integrity
violation and unverified checkpoint is a false positive. `examples/fa_summary.py` builds the table
(rates per 1000 steps after the 1000-step burn-in, exact 95% Poisson / binomial intervals).

| arch | runs (device) | monitored steps | alarms | per 1k steps (95% CI) | windows with incident (95% CI) | would-halt | integrity violations / checked steps | checkpoints verified |
|---|---|---|---|---|---|---|---|---|
| convnet | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (8.5M elements recomputed) | 57/57 |
| gpt_adam999 | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (10.2M elements recomputed) | 57/57 |
| gpt_postln | 3 (cpu, cuda) | 57,000 | 1 | 0.018 (0.000-0.098) | 1/57 (0.000-0.094) | 0 | 0 / 60,000 (10.2M elements recomputed) | 57/57 |
| gpt_preln | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (10.2M elements recomputed) | 57/57 |
| lstm | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (10.2M elements recomputed) | 57/57 |
| mlp | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (6.4M elements recomputed) | 57/57 |
| ALL | 18 (cpu, cuda) | 342,000 | 1 | 0.003 (0.000-0.016) | 1/342 (0.000-0.016) | 0 | 0 / 360,000 (55.9M elements recomputed) | 342/342 |

The 12 CPU runs (seeds 0 and 1) used a snapshot of the code from before the sampled update
recomputation existed (integrity: sum invariants and between-step checks); the 6 CUDA runs (seed
2) used the final code, recomputing 55.9M elements over 120,000 steps without a single violation.
The one alarm (Post-LN GPT, CUDA, step 18,201) put the run on `watch`; no loss excursion followed
and the incident closed as `benign_fluctuation` 100 steps later. No run produced a would-be
rollback, restart or stop, and every registered checkpoint was verified.

What this does and does not establish:

- It is consistent with the 0.05 / 1000-step target (the upper 95% bound on the window rate is
  1.6%), across architectures the `small_run()` calibration was not fitted on (LSTM, ConvNet,
  MLP).
- It does not validate the target in general. These are small models on stationary data; real
  pretraining has data-dependent loss spikes, and on spikewatch's pre-registered held-out OLMo
  evaluation the same detector reached 4.7% pooled window false alarms (5.6% on OLMo-1.7-7B)
  against a 5% target. Measure on stable stretches of your own runs, in shadow mode, before
  relying on the rate.
- A false alarm costs little by design: an alarm alone only opens `watch`, which never halts; a
  hard decision needs a loss excursion, a non-finite value or an integrity violation.

### 4. Distributed: rank failures and communication disruptions

`examples/multigpu_faults.py` (byte-level GPT under DDP, 300 steps, enforce mode, replica check
every 50 steps, heartbeat 1 s, stall timeout 15 s), run locally as 2 processes over gloo on one
GPU, and `tests/test_rank_failures.py` (3 processes, gloo, CPU):

| Scenario | Expected | Result |
|---|---|---|
| clean | no violation; identical decisions on every rank; checkpoint restored with every digest matching; rollback check exact or close | **pass**: rollback check exact on both ranks |
| bit flip in rank 1's Adam momentum after step 150 | restart at 151 naming rank 1, on every rank | **pass** |
| gradient on rank 1 perturbed by 1e-3 after the all-reduce | replica check at 150 names rank 1 | **pass** |
| rank 1 exits at step 100 | every survivor reports it unresponsive | **pass** (also with 3 ranks: both survivors name rank 2) |
| rank 1 hangs 45 s outside any collective | every survivor reports it alive, not in the collective, with its file and line | **pass**, then `stall_cleared` when it resumes |
| a rank 0.5 s late (3 ranks) | nothing reported | **pass** |

The same corruption under DeepSpeed (momentum x50 on rank 1's partition) gives restart at step 151
naming rank 1 on both ranks for ZeRO 0, 1 and 2.

**Not yet done:** a multi-GPU node with NCCL. NCCL changes how failures surface (its watchdog and
async error handling abort the process group; a hung kernel looks different from a hung Python
thread), so the gloo results do not transfer automatically. On such a node:

```
torchrun --nproc_per_node=8 examples/multigpu_faults.py --backend nccl --scenario <clean|bitflip|gradient|dead|hung> --out runs/mg
```

### 5. Recovery safety

`tests/test_safety.py`: in shadow mode a divergence and a corruption never halt the loop; the
divergence that recovers by itself is closed as `recovered_without_action` (the recommendation
would have been unnecessary), the corruption as `not_acted_on`, and monitoring continues; a
`watch` never halts, even in enforce mode; repeated recoveries escalate to `stop`; a tampered
checkpoint is rejected before loading.

### GPU demo

`examples/demo_gpt.py`: a 0.87M-parameter byte-level GPT, 4000 steps on the T1000, enforce mode,
full-state checkpoints every 250 steps (report: `runs/demo/runguard.report.md`):

| Injected failure | RunGuard | Recovery |
|---|---|---|
| step 1500: 20 batches of shuffled bytes | recoverable spike; back in band within 20 steps | continued |
| step 2200: learning rate set 30x too high | divergence at step 2501: the loss stayed out of its band (peak 7.04, baseline 1.38) for the 300-step patience | pre-flight ok, restored verified complete checkpoint 2000, every component matched; rollback check close (2.4e-7) |
| step 3000: one exponent bit flips in Adam momentum | corruption at step 3000: `exp_avg` of `blocks.1.qkv.weight` changed between steps, 1.4e45x the float tolerance | restart from checkpoint 2750, every component matched; rollback check close (2.5e-7) |

4751 steps were run (751 repeated after the restores) in 136 s. All 17 checkpoints were verified,
complete and hashed. `runguard verify` confirms the 123-record chain and `runguard replay`
reproduces all 9 decisions. The divergence was called by the patience rule rather than the 4x
severity rule, because the loss plateaued about 2x above baseline: see Limitations.

### Overhead

`examples/overhead.py`, NVIDIA T1000 (8 GB), otherwise idle machine, median step time over
interleaved blocks of every condition (byte-level GPT, batch 16 x 128 tokens):

| Model | step without RunGuard | integrity every 10 steps | every step, no update recomputation | every step (default) |
|---|---|---|---|---|
| 4.9M parameters (d=256, L=6) | 48.9 ms | +1% | +20% | +24% |
| 25.5M parameters (d=512, L=8) | 224.5 ms | +0% | +16% | +17% |

The checks read the parameters, gradients and Adam state about 2.5 times per checked step
(memory-bound, fused float64 norms, one host sync); the sampled recomputation adds a roughly
constant 1.5-2 ms per checked step, so its share falls as models grow. Under ZeRO each rank checks
only its 1/N of the state. `integrity_every = 10` costs about 1% here; the price is coverage: only
every tenth step and the gap just before it are verified (the state is recorded one step before
each checked step), so a one-off corruption at any other time is folded into later legitimate
updates and missed by the invariants (it may still show as a loss or gradient anomaly), and the
round-robin bound for a persistent fault grows to `integrity_every * (2 ceil(N / 8) - 1)` steps.
A persistent fault is still caught; a transient one is caught about 1 / `integrity_every` as
often.
These are a small GPU's numbers; measure on your hardware with `examples/overhead.py`.

## Limitations (read before relying on it)

- **The false-alarm rate is a target, not a guarantee.** It holds when the calibration matches the
  run. On spikewatch's pre-registered held-out OLMo evaluation the same detector reached 4.7%
  pooled window false alarms (5.6% on the worst series) against the 5% target, and flagged only 9
  of 71 spikes before onset: it is a detector, not a predictor. Calibrate on stable stretches of
  your own runs before trusting the rate.
- **Spike vs. divergence is a rule, not a learned model.** A divergence whose loss plateaus
  between 1x and 4x baseline is only called after `patience` steps (300 in `small_run()`): that is
  the price of not calling a slow-recovering spike a divergence.
- **Update recomputation covers Adam / AdamW** (`torch.optim`, fused / foreach / for-loop,
  AMSGrad, `maximize`, DeepSpeed FusedAdam / CPUAdam). NAdam, RAdam and Adamax get the sum
  invariants and between-step checks only, which miss small faults inside the step. Other
  optimizers get between-step checks only.
- **bf16 weights** widen the in-step tolerance to a multiple of bf16 rounding (about 12% relative
  on the recomputed update), so small in-step faults are invisible; the between-step checks stay
  exact.
- **A one-off fault inside a single step is mostly missed on large models.** The update
  recomputation covers 8 tensors per step: a one-step fault on one tensor is caught with
  probability 8 / N (2.7% for a 7B model), on one element essentially never. Faults that persist
  are caught within 2 ceil(N / 8) - 1 steps. Faults between steps and moment corruption are caught
  by exact checks. The lowest mantissa bit of one weight (one ulp) is below every check.
- The rollback check follows a restore for up to 220 steps only when the first 20 are bit-exact;
  with non-deterministic kernels it stops at 20 (`close`), so state that acts later is then
  covered only by the restore's component check (`incomplete`).
- Telemetry is buffered (written every 100 steps): a process that dies loses at most that many
  steps of loss history; decisions, checkpoints and restores are written immediately.
- Anything that legitimately rewrites parameters or optimizer state outside `optimizer.step()`
  (EMA swaps, weight surgery, loading weights) must be followed by `guard.on_resume()` or
  `guard.restore()`, or it is reported as corruption.
- Replica checks require bitwise-identical replicas (true for DDP / ZeRO-1/2 on homogeneous
  hardware); they are off for ZeRO-3. FSDP and ZeRO-3 are untested.
- Liveness needs a reachable c10d store; when the store's host is the one that failed, every peer
  is reported as unknown.
- `RunGuard.state_dict()` and checkpoint payloads are pickles: only load what you saved yourself.
- The audit log grows by roughly 200 bytes per step.

## Layout

```
src/runguard/
  detector.py      streaming e-detector (residual, conformal p-value, calibrator, mixture SR)
  integrity.py     Adam invariants, sampled update recomputation, fingerprints
  telemetry.py     gradient / optimizer statistics from hooks
  policy.py        incidents, classification, decisions, recovery budget, rollback check
  state.py         full training state: digests, RNG capture / restore
  liveness.py      heartbeats, stall and failure diagnosis
  guard.py         RunGuard: hooks, distributed reduction, checkpoints, recovery, audit
  audit.py         hash-chained log, verify, replay
  report.py        Markdown report (+ PNG)
  cli.py           runguard verify | replay | report | status
  integrations/deepspeed.py
  calibrations/    detector calibrations with provenance
examples/          demo_gpt.py              GPU demo: spike, divergence, bit flip, two recoveries
                   continuity_check.py      crash + resume in a new process vs an uninterrupted run
                   validate_integrity.py    integrity matrix (optimizers x precision x faults, CPU / CUDA)
                   sampling_detection.py    measured vs predicted detection under sampling
                   false_alarms.py          long clean runs in shadow mode; fa_summary.py aggregates them
                   overhead.py              step-time overhead
                   multigpu_faults.py       DDP rank failures (gloo now; NCCL via torchrun)
                   deepspeed_check.py       ZeRO 0 / 1 / 2 under DeepSpeed
```
