# RunGuard

**Detect, diagnose and recover failing PyTorch / DeepSpeed training runs, with an auditable recovery report.**

RunGuard sits in the training loop and, every step, answers one question: *continue, roll back,
restart, or stop for an operator?* It explains each answer with the evidence behind it, names the
checkpoint to return to, and writes everything to a tamper-evident log from which anyone can
re-derive the decisions. It starts in **shadow mode**: it recommends, and the loop acts on nothing
until you switch it to enforce.

**What it is, and what it is not.** RunGuard offers strong failure detection and recovery
planning. It should not be described as a fully autonomous distributed fault-tolerance system:

- *It restarts nothing.* It diagnoses a dead or hung rank, but a process group whose collective is
  blocked cannot be repaired from inside the job. `guard.exit_for_restart()` closes the audit log
  and exits with code 75. An external supervisor restarts the job: torchrun `--max-restarts`, Slurm
  `--requeue`, a Kubernetes Job, TorchElastic. The new process continues the same audit log and
  asks `guard.resume_plan()` what to resume from.
- *Recovery is refused rather than approximated.* In enforce mode it recovers only to checkpoints
  with complete training state and a file hash, and a restore that cannot bring every component
  back exactly is refused (strict restore, below).
- *Elastic world sizes are not supported.* A checkpoint saved on N ranks restores on N ranks.
- *Its detector's false-alarm bound is a theorem about a model of the telemetry, not a property
  of your run* ([assumptions](#what-the-detector-guarantees-and-what-it-assumes)). Rates are
  measured, on the runs listed.
- *Distributed validation covers one node.*
  - NCCL on 2 GPUs (PCIe), and on 4 × A100 with NVLink.
  - 2 and 4 ranks over gloo on CPU.
  - Restarts by a supervisor after a kill mid-save, a kill or failure mid-step, a hang, and a
    process-group timeout ([results](results/distributed-restarts/README.md)).

  Multi-node runs are untested.

| Requirement | How RunGuard does it |
|---|---|
| Integrates with PyTorch and DeepSpeed | optimizer hooks; `RunGuard(model, optimizer)` or `DeepSpeedGuard(engine)`; DDP and ZeRO 0-2 tested |
| Detects loss divergence and anomalous gradient behaviour | e-detector (conformal p-values, mixture Shiryaev-Roberts) over loss, grad norm, per-tensor grad max, Adam update ratio, second-moment staleness, curvature |
| Detects optimizer-state corruption | exact checks between steps for any optimizer; for Adam also invariants inside the step and a float64 recomputation of the update at sampled elements (coverage reported per run); replica checksums across data-parallel ranks; no learned thresholds |
| Distinguishes recoverable spikes from divergence | incident tracker: excursion vs. frozen pre-incident baseline; recovery band, patience, sustained-severity and non-finite rules |
| Recommends rollback, restart or continue | `step()` returns a `Decision` (continue / watch / rollback / restart / stop) with reason, target checkpoint, suspect ranks; restarting the job is left to its supervisor |
| Produces an auditable recovery report | hash-chained JSONL audit log + Markdown report; `runguard verify` / `runguard replay` re-check it |

## Production readiness: status of the five review items

| # | Item | Status |
|---|---|---|
| 1 | Checkpoint completeness | **Done.** Full-state checkpoints (model, optimizer, scheduler, AMP scaler, every rank's RNG, data position) with per-component SHA-256 digests; file hash + pre-flight before loading; a restore that leaves a saved component out is flagged; the losses after a restore are compared with the original run's. A run that crashes and is restored in a new process ends **bitwise identical** to an uninterrupted run (weights and optimizer state, CPU and CUDA), and leaving out any one component is caught. |
| 2 | Adam integrity checks | **Done; 0 false violations in 58 configurations on CPU and CUDA with torch 2.6 (11,600 clean steps) and in 32 CUDA configurations with torch 2.11 (6,400).** `v0.1.0` raised false violations with fused Adam on torch ≥ 2.10; `v0.1.1` fixes it. Expected values come from state recorded after the last verified step, never from the state under test. Detection probability of the sampled check measured against theory. Limits below (non-Adam update rules, bf16 weights, sampling). |
| 3 | False-positive rate | **Measured, not a guarantee.** 18 clean 20,000-step runs, 6 architectures, CPU and CUDA (342,000 monitored steps), from a fresh clone: 2 detector alarms (0.006 per 1000 steps, 95% CI 0.001 to 0.021), both closed as benign without a halt; 0 would-be rollbacks; 0 integrity violations in 360,000 checked steps. On held-out OLMo pretraining the same detector ran *above* target (4.7% of windows). The 0.05 / 1000 steps figure stays a *design target*. |
| 4 | Distributed GPU testing | **Done on one node; multi-node untested.** Dead rank, hung rank, corrupted rank, silent gradient divergence and a full recovery (restart from a checkpoint, train on, identical weights on every rank) pass over **NCCL on 2 × RTX PRO 4000 Blackwell** (PCIe; `spawn` and `torchrun`) and on **4 × A100 SXM4 with NVLink**, and over gloo on Linux and Windows (2 and 4 ranks). DeepSpeed ZeRO 0/1/2 passes on 2 GPUs over NCCL and on CPU. Restarts by a supervisor ([results/distributed-restarts](results/distributed-restarts/README.md)) also pass: a kill mid-`torch.save` (the torn file is rejected by the pre-flight), a kill inside `optimizer.step()`, a hang, and a restart on another world size (refused). They run on 4 × A100 and over gloo, under `--spawn` and `torchrun --max-restarts`. They found two bugs, now fixed: a swallowed one-rank failed step passed the integrity checks, and after a process-group timeout the failure report named nobody. The fixed code ran over gloo only. |
| 5 | Recovery safety | **Done.** Shadow mode by default; `watch` never halts; enforce mode re-hashes the target before loading, rejects changed checkpoints, escalates to `stop` after 2 recoveries in 2000 steps, and checks the restored run against the original. Since `v0.2.0`: enforce mode recovers only to complete, hashed checkpoints (`stop` otherwise); restores are strict; `load_checkpoint()` unpickles exactly the bytes it checked, tensors only. |

Details and evidence for each are in [Results](#results).

### Release status

| Priority | Work | Status |
|---|---|---|
| P0 | Freeze and tag exact tested source | **Done.** Tags `v0.1.0` and `v0.1.1` each hold the exact source their published results were computed with. Every result file records commit, git trees, a source hash, environment and command line; `scripts/check_provenance.py` verifies them. |
| P0 | Publish complete false-alarm methodology | **Done.** [`docs/false_alarms.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/false_alarms.md): runs, data (enwik8, hash-checked), configuration fixed before the runs, counting rules, statistics, calibration overlap, raw data (audit logs, per-step loss and gradient norm), limitations. |
| P0 | Document sampling guarantees and blind spots | **Done.** [`docs/sampling.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/sampling.md): what each check covers, the deterministic and probabilistic guarantees with formulas, 10 blind spots, a catch matrix, measured detection against the formulas. |
| P1 | Validate two-GPU NCCL recovery | **Done** (above, item 4). NCCL exposed a liveness bug, fixed before the freeze: an asynchronous collective returns at once and the rank blocks later, so a waiting rank looked idle. |
| P1 | Independent fresh-clone reproduction | **Fresh-clone reproduction done by the author, on two machines** (Windows + T1000; Linux + 2 × Blackwell), from `git clone`. **Reproduction by outside engineers: open.** [`docs/independent_reproduction.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/independent_reproduction.md) is the guide for it, tested as written on a fresh clone. It found two real problems: a test reference file hidden by `.gitignore`, and false integrity violations with PyTorch ≥ 2.10's fused Adam, fixed in `v0.1.1` and re-validated on both machines. [`docs/reproducing.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/reproducing.md), [`results/`](https://github.com/ArchanaChetan07/runguard/blob/master/results/README.md). |
| P1 | Publish performance methodology and raw measurements | **Done.** [`docs/performance.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/performance.md): procedure, statistics, every timed step, two GPUs. Every-step checking costs +17 to +27% on a T1000 but **+32 to +131% on a Blackwell GPU**; every 10 steps costs at most 3%. |
| P2 | Add a simple dashboard | **Done, after the release tags** (a source change, so the tagged source stays the tested one). `runguard dashboard LOG -o run.html [--watch 10]` writes one self-contained HTML page built from the audit log alone: status, audit verification, loss and gradient-norm charts with incidents, restores and checkpoints, and every table. Example: [the GPU demo's dashboard](https://archanachetan07.github.io/runguard/dashboard_demo.html) (source: [`docs/dashboard_demo.html`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/dashboard_demo.html)). |

## Install

```
pip install runguard-train                 # then `import runguard`, and the `runguard` command
pip install "runguard-train[deepspeed]"    # with DeepSpeed (ZeRO 0-2)
pip install "runguard-train[report]"       # matplotlib, for the plot in `runguard report`
```

The PyPI name is `runguard-train` because `runguard` on PyPI is an unrelated project. Don't
install both: they share the import name `runguard`. Needs Python 3.10+ and PyTorch 2.1+. To
reproduce the published results, install from a clone at the release's tag instead
([`docs/reproducing.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/reproducing.md)).

## Quick start (PyTorch)

```python
from runguard import CheckpointError, Config, RestoreError, RunGuard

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
        if d.action == "restart":                                # suspect hardware: replace the node
            guard.exit_for_restart()                             # exit 75; your supervisor restarts the job
        if d.action == "stop":
            raise SystemExit(d.reason)
        while True:                                              # stay in recovery until a restore succeeds
            plan = guard.plan_recovery()
            if not plan["ok"] or plan["action"] == "stop":
                raise SystemExit(plan["reason"] or d.reason)
            try:
                guard.restore(guard.load_checkpoint(plan), scheduler=scheduler, scaler=scaler,
                              reposition=batches.load_state_dict)
            except (CheckpointError, RestoreError):
                continue                                         # try an earlier checkpoint
            break
        step = plan["target"]["step"] + 1
        continue
    if step % 1000 == 0:
        torch.save(guard.capture(step, path, scheduler=scheduler, scaler=scaler,
                                 data_state=batches.state_dict()), path)
        guard.checkpoint_saved(path)                             # hash the file for the pre-flight check
    step += 1
guard.close()                                                    # writes runs/exp1/runguard.report.md
```

After a restart (from `exit_for_restart()`, a crash or a preemption), the new process builds its
`RunGuard` on the same `audit_path` and resumes before training:

```python
while True:
    plan = guard.resume_plan()      # pending recovery or newest usable checkpoint, from the audit log
    if not plan["ok"]:
        raise SystemExit(plan["reason"])
    try:
        guard.restore(guard.load_checkpoint(plan), scheduler=scheduler, scaler=scaler,
                      reposition=batches.load_state_dict)
    except (CheckpointError, RestoreError):
        continue
    break
step = plan["target"]["step"] + 1
```

Run it in shadow mode first, read the report (what it *would* have done, and whether each
recommendation turned out necessary), then pass `Config.default(mode="enforce")`.
`Config.small_run()` is the preset for short / small runs. Call `guard.step()` once per optimizer
step, on every rank. `capture()` is the full-state checkpoint; `on_checkpoint()` remains for
checkpoints you save yourself, which RunGuard then marks as of unknown completeness.

## Quick start (DeepSpeed)

```python
from runguard import CheckpointError, Config, RestoreError
from runguard.integrations.deepspeed import DeepSpeedGuard

guard = DeepSpeedGuard(engine, Config.default(mode="enforce"), audit_path="runs/exp1/runguard.jsonl")
while engine.global_steps < total_steps:
    batch = next(loader)                      # a stateful batch iterator
    loss = engine(batch); engine.backward(loss); engine.step()
    d = guard.step(loss)                       # None between gradient-accumulation boundaries
    if d is not None and d.halt:
        if d.action == "restart":
            guard.guard.exit_for_restart()
        if d.action == "stop":
            raise SystemExit(d.reason)
        while True:
            plan = guard.plan_recovery()
            if not plan["ok"] or plan["action"] == "stop":
                raise SystemExit(plan["reason"] or d.reason)
            try:
                guard.load_checkpoint(plan=plan, reposition=loader.load_state_dict)
            except (CheckpointError, RestoreError):
                continue
            break
        continue
    if guard.at_boundary and engine.global_steps % 1000 == 0:
        guard.save_checkpoint(save_dir, data_state=loader.state_dict())
```

The base optimizer under ZeRO's wrapper is found and hooked; each rank checks its own partition of
the fp32 master weights and Adam moments; partial sums are all-reduced; DeepSpeed's pre-clipping
global gradient norm is used; a step skipped on fp16 overflow is recorded as non-finite gradients.
`save_checkpoint` adds every rank's RNG, data position and component digests to `client_state`
(DeepSpeed saves it from rank 0 only) and hashes the checkpoint directory; `load_checkpoint` checks
model, optimizer partition, scheduler, RNG and data position against those digests on every rank
and lists what did not come back as saved in `guard.incomplete`. In enforce mode it is strict: any
difference, on any rank, rejects the checkpoint and raises `RestoreError` on every rank. DeepSpeed
loads the directory after checking its file hash and verifies restored components afterward. If
component verification fails, the in-memory state may be partially overwritten. Stay in the
recovery loop until an earlier checkpoint restores successfully, or stop. After a supervisor
restart, use `guard.resume_plan()` to select the target from the audit log.

## With TorchFT (optional, Linux)

`runguard.integrations.torchft.TorchFTGuard` runs RunGuard in each TorchFT replica group. Each step is a
transaction: pre-update checks, a veto exchanged with every group, then TorchFT's commit vote. A peer's
state received in a heal is verified before the group commits on it. Validated with real TorchFT on CPU
over gloo, two groups on one machine; GPUs, NCCL and multi-node are not tested. It is not autonomous
fault recovery:

- TorchFT heals copy a peer's *current* state, so a rollback is job-wide, from a durable checkpoint, by an
  operator.
- A heal does not transfer RNG or data-loader state, so the run after it differs from an uninterrupted
  one, and every heal record says so.
- A failed collective is TorchFT's to rebuild.
- Quorum safety depends on the lighthouse's `--min_replicas`. RunGuard checks it at start-up, if you give
  it the numbers.

Details: [`docs/torchft_integration.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/torchft_integration.md),
results: [`docs/distributed_validation.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/distributed_validation.md).

## How it decides

[`docs/architecture.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/architecture.md) describes the components, the per-step data
flow, the incident state machine and the audit-log format in detail.

**1. Detection (anomalous loss / gradients).** Per signal: a causal robust residual
(median / MAD), a conformal p-value against its own recent history, a cluster-aware tail e-value;
the signals are averaged and fed to a mixture Shiryaev-Roberts statistic. The alarm threshold is
`alarm_window / alarm_alpha` (default 1000 / 0.05). The design target is at most 0.05 false alarms
per 1000 steps; it holds when the calibration matches the run, and the measured rates are below.
Only the tail calibrators are fitted (on stable stretches of OLMo-1B pretraining, or of small GPT
runs for `small_run()`); provenance is in `src/runguard/calibrations/`. The detector is a
streaming port of [spikewatch](https://github.com/ArchanaChetan07/LLM-Training-Loss-Spike-Detection) and is tested to reproduce it to 1e-9.

#### What the detector guarantees, and what it assumes

*Theory.* If every per-step e-value is valid given the past (its expected value, conditional on
everything before it, is at most 1), the mixture Shiryaev-Roberts statistic raises at most T / c
false alarms in expectation over T steps. The threshold c = `alarm_window / alarm_alpha` turns
that into at most `alarm_alpha` per `alarm_window` steps. Averaging the signals keeps that
property exactly (a mean of valid e-values is a valid e-value; no independence needed). What a
training run need not satisfy is the premise. Three assumptions:

- **Exchangeability.** A conformal p-value is uniform when the current residual and the previous
  n are exchangeable. Trends, learning-rate schedule changes, warm-up, data-mixture changes and
  evaluation pauses break it. The robust detrending (median / MAD over a sliding window) reduces
  the effect; it does not remove it.
- **Conditional validity across overlapping windows.** Consecutive p-values share most of their
  reference window, so they are dependent. The theorem needs validity conditional on the past,
  which a sliding-window conformal p-value has only approximately.
- **An estimated calibrator.** The tail calibrator's rates (how much likelier a tail event is
  right after another) are fitted on other runs (OLMo-1B, small GPTs). Its e-values are valid on
  your run only to the extent those rates hold there.

So "0.05 false alarms per 1000 steps" is a design target derived from the theorem. It is not an
anytime-valid property of your run.

*Measured.*
- 2 alarms in 342,000 clean steps across 6 architectures: 5.8 per million steps (95% CI 0.7 to
  21). At one step per second that is one false alarm per 48 hours (13 hours to 16 days).
- On spikewatch's held-out OLMo evaluation: 4.7% of windows, 5.6% on the worst series.

Details are in [Results](#3-false-positive-rate).

*Measured since: drift and baselines* ([docs/detector_evaluation.md](docs/detector_evaluation.md), small
models on one workstation). The numbers are reported whichever detector they favour.
- Under deliberate drift (LR step decay, cosine restarts, a long warmup, data-mixture shifts, label-noise
  ramps; 324,000 steps), RunGuard raised 31 false alarms per million steps (95% CI 15 to 57), with no
  would-be halt. Cosine restarts and an abrupt mixture shift each ran at 74 per million, above the
  50-per-million target (their intervals include it).
- At matched false-alarm rates on loss and gradient norm, over 216 injected faults: CUSUM and
  Page-Hinkley detected 80%, RunGuard's detector 62%, its whole policy 75%, EWMA 59% and a rolling MAD
  threshold 39%. The largest gap is a 3x learning rate: CUSUM caught 75%, RunGuard 17%. At the same
  thresholds, CUSUM raised twice RunGuard's false alarms under drift, mostly at LR restarts.

*Since then: residual rules* ([docs/detector_v2.md](docs/detector_v2.md)). The figures above are for the
detector as published. `Config.small_run()` now adds two rules on the same loss and gradient-norm
residuals: a one-step fast path (an isolated extreme step, which one e-value cannot flag) and a CUSUM
(a mild sustained shift). They were tuned on the calibration seeds only, to the 0.05-per-1000 design
target. The rules are thresholds, not e-values: the theorem above does not cover them.
- At the design-target thresholds, over the same 216 faults: RunGuard's detector with the rules detected
  88% (89% with the policy), CUSUM 88%, Page-Hinkley 88%, the published detector 62%.
- The cost is false alarms. On clean runs with all six signals, the rate rose from about 0.005 to about
  0.05 per 1000 steps. Under drift, in-loop alarms rose from 10 to 60, mostly CUSUM alarms at LR
  restarts. That is as drift-sensitive as CUSUM. None of these became a would-be halt.
- Gradient corruption (one-step spikes, bit flips, a sustained 10x) was caught in all 36 runs;
  optimizer-state corruption in all 24, by the integrity checks at delay 0.
- *LR-change hold* ([docs/detector_lr_hold.md](docs/detector_lr_hold.md)). After a scheduled-looking
  learning-rate change (a decay, a restart: back to a level the run has used), `small_run()` holds
  detector alarms for 200 steps. A jump above every earlier LR, as from a bad config, is not held. On
  the drift runs, in-loop alarms fell from 60 to 35 (cosine restarts: 31 to 6). Detection on the 216
  faults stayed at 88%. Data-mixture shifts and label-noise drift still alarm as before.
- `Config.default()` (OLMo-calibrated) keeps the rules and the hold off. Tuned on OLMo-1B, they raised
  false alarms 13 to 23 times on held-out OLMo-7B and OLMo-1.7-7B
  ([docs/detector_default.md](docs/detector_default.md)). Logs written before the rules replay unchanged.

*Not measured yet.* Rates at production step times and model sizes. The per-hour figures in the
evaluation convert measured per-step rates.

Calibrate and measure on stable stretches of your own runs, in shadow mode, before relying on a
rate.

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

*How each optimizer is covered* (`integrity_level` in the header, every checkpoint record and the
report):

| Level | Optimizers | What is checked |
|---|---|---|
| `update_recomputed` | Adam / AdamW (`torch.optim`, fused / foreach / for-loop, AMSGrad, `maximize`), DeepSpeed FusedAdam / CPUAdam | between steps, moment sums, and the update recomputed on samples |
| `moment_sums` | NAdam, RAdam, Adamax | between steps and moment sums; the update itself is not recomputed |
| `between_steps` | anything else (SGD, Adafactor, Lion, ...) | between steps only: corruption at rest is caught, a wrong update is not |

The level starts from the optimizer's class and is lowered to what actually ran: an optimizer named
like Adam that keeps its state under other keys (bitsandbytes' 8-bit AdamW: `state1` / `state2`)
reports `between_steps`. Between-step checks cover floating-point state tensors (and the
parameters); quantized integer state, such as bitsandbytes' 8-bit moments, is not covered.

A checkpoint marked *verified* is verified to that level only. The sampled recomputation reports
its coverage with every result: tensors per check, elements per tensor, the probability of
catching a one-step fault on one whole tensor (k / N), and the bound for a persistent one
([`docs/sampling.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/sampling.md)).

*Replica checks* compare, per tensor, a float64 sum and two exact checksums. Each element's raw
bits are split into 16-bit limbs; each checksum is a modular sum, mod 2^31 - 1, of every limb
times a pseudo-random weight that depends on its position (independent weights and chunk
multipliers per checksum). Consequences:

- Any change confined to one 16-bit limb of one element changes both checksums, always: every
  single bit flip, and any change to one bf16 / fp16 element.
- Other changes (several bits across limbs, swapped or compensating elements, which leave a sum
  unchanged) change them except with probability about 2^-62 per tensor, for changes unrelated
  to the weights. This is a checksum against faults, not a defence against someone who knows the
  weights (they are fixed and public).
- Memory: the 16 MiB weight table is copied to the device only for the check; each chunk needs
  about 24 MiB of temporaries.
- Replicas must be bitwise identical (true for DDP and ZeRO-1/2 on homogeneous hardware).

Set `replica_checksum=False` to compare sums only, as `v0.1.x` did.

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
In enforce mode only checkpoints with complete training state and a file hash are targets; with
none, the decision is `stop`. `load_checkpoint()` reads the file once, checks those bytes against
the hash taken at save, and unpickles the same bytes. A file swapped or changed between the
pre-flight and the load is therefore refused, not loaded. It unpickles tensors, containers and
NumPy arrays only (`weights_only`). Pass `weights_only=False` only for checkpoints you trust: a
pickle can run arbitrary code.

`restore()` loads each component, recomputes its digest and compares it with the saved one,
repositions the data (`reposition=`, before the RNG: creating a `DataLoader` iterator draws from
the global RNG), restores this rank's RNG, and lists any saved component it did not restore as
`incomplete`. In enforce mode (or with `strict=True`) it is **strict**, and every rank refuses
together.

Before anything is loaded, it refuses:
- a missing component;
- a component the run has but the checkpoint lacks;
- a digest mismatch;
- another world size;
- a CUDA RNG saved for another number of devices.

After loading, it refuses:
- a component not brought back as saved;
- an optimizer state that does not match its fingerprint.

A refusal rejects the checkpoint (logged), keeps the incident open, re-targets it to the next
earlier checkpoint, and raises `RestoreError`. A partial CUDA RNG restore is a problem, never a
match. RunGuard's own state in a checkpoint is unpickled through an exact allowlist of its own
classes (no dotted names). Its hash must be the one the audit log recorded for that checkpoint; state
the log has no record of (another run's checkpoint, a fresh log) is refused in strict mode and
loaded, logged as `unrecorded`, otherwise. The **rollback check** then compares the losses after the restore with the losses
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

A chain can be rewritten whole: edit a record and recompute every later hash. Each checkpoint
therefore stores the log's head at that moment (`audit_anchor`: sequence number and hash), and
`verify` prints the current head. Keep the head somewhere the log's writer cannot change (the
checkpoint store, a ticket, a commit), and check against it:

```
runguard verify runs/exp1/runguard.jsonl    # hash chain intact?                 (exit 1 if not)
runguard verify runs/exp1/runguard.jsonl --anchor 1234:9f2c...   # and record 1234 has this hash
runguard verify runs/exp1/runguard.jsonl --anchor ckpt/step1000.pt   # the head that checkpoint saw
runguard replay runs/exp1/runguard.jsonl    # re-run the policy: same decisions? (exit 1 if not)
runguard report runs/exp1/runguard.jsonl    # (re)write the Markdown report + PNG
runguard status runs/exp1/runguard.jsonl    # current recommendation; exit 2 if action is required;
                                            # warns on rollback-check mismatches, rejected
                                            # checkpoints, rank stalls / failures
runguard dashboard runs/exp1/runguard.jsonl -o run.html   # one HTML page; --watch 10 rewrites
                                                          # it every 10 s while the run is live
runguard metrics runs/exp1/runguard.jsonl --gpus 64 --usd-per-gpu-hour 2.5
        # per incident: decision latency, steps discarded, recovery time, estimated GPU-hours
        # (steps x step time x GPUs: an estimate, not measured utilisation); crash restarts and
        # the work they redid; every event that needed a person
```

Every command also reads a gzipped log (`runguard.jsonl.gz`, as published in `results/`); in the
tagged releases, decompress it first.

The report (built from the log alone) leads with the mode and the current recommendation, then
the audit status, every incident with its evidence and (in shadow mode) its outcome, checkpoints
with completeness and file hashes, recovery plans, restores with per-component digest checks and
rollback checks, rank reports, the decision timeline and the method.

The dashboard is one HTML file with no external resources, built from the log alone, so it can be
attached to an incident ticket. It shows:
- the current recommendation and whether the hash chain verifies (and, once the log is closed,
  whether replay reproduces every decision);
- loss and gradient norm, with the rolled-back stretches greyed out, incident bands, restores
  and verified checkpoints;
- incidents, restores, recovery plans and rank reports as tables.

The charts have a keyboard-driven crosshair and a table view, and follow the system light or dark
theme. [The GPU demo's dashboard](https://archanachetan07.github.io/runguard/dashboard_demo.html) is live on GitHub Pages; its file is
[`docs/dashboard_demo.html`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/dashboard_demo.html).

## Results

Every number below comes from a file in [`results/v0.1.0/`](https://github.com/ArchanaChetan07/runguard/blob/master/results/README.md) (and `results/v0.1.1/`
for the fix), produced from a fresh `git clone` of the tagged source on two machines:
- **Windows:** a workstation with one NVIDIA T1000 (8 GB, Turing), torch 2.6;
- **Linux:** a rented instance with two NVIDIA RTX PRO 4000 Blackwell (24 GB, PCIe), torch 2.11,
  NCCL 2.28.9, DeepSpeed 0.20.2.

[`docs/reproducing.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/reproducing.md) has the commands. At a release's tag,
`scripts/check_provenance.py results/<release>` checks that each of its files came from that code.

**Tests** (`pytest`, 72 passed and 1 skipped on both machines at `v0.1.1`, 69 at `v0.1.0`; 1.2 to 3.3 minutes; the skipped test needs a spikewatch checkout next to this one): bit-exact equivalence with the batch detector, every policy branch, Adam-family optimizers with no false violations, corruption inside, between and during AMP-skipped steps, round-robin sampling covering every tensor once per cycle, a scheduler changing the learning rate after the step, ZeRO-style per-group stepping, a DeepSpeed-style engine restore with every component's digest matched, sharded checkpoints saved by one rank, tamper detection, replay across rollbacks and new processes, full-state rollbacks (exact, mismatch, tampered, new process, GPU-mapped, a missing component flagged incomplete), the extended rollback check (followed past the first 20 losses when bit-exact, stopped when only close, concluded when interrupted by another restore), shadow mode, the recovery budget, two-process DDP and three-process rank failures (dead, hung, briefly slow) over gloo.

### 1. Checkpoint completeness

| Where | What was restored | Rollback check |
|---|---|---|
| `tests/test_safety.py`, CPU, dropout + StepLR + data generator | model, optimizer, scheduler, RNG, data position: all digests match | **exact** (120/120 losses bit for bit), also in a new process and after `map_location="cuda"` |
| same, data position deliberately not restored | | **mismatch**, naming the data position as a likely cause |
| same, newest checkpoint silently overwritten on disk | pre-flight rejects it (sha256 changed), plan re-targets the previous one | |
| `examples/multigpu_faults.py`, 2 ranks: NCCL on 2 Blackwell GPUs; gloo on Linux and on Windows (one T1000) | model, optimizer, RNG, data on both ranks: match | **exact** on both ranks, every backend |
| `examples/deepspeed_check.py`, DeepSpeed 0.20.2, ZeRO 0 / 1 / 2, 2 ranks (2 GPUs over NCCL, and CPU over gloo), reloaded in a fresh guard | model, optimizer partition, RNG, data position: digests match on both ranks, nothing incomplete; 1 / 3 / 3 checkpoint files hashed | **exact** over all 100 steps after the restore, every stage, both ranks |
| `examples/demo_gpt.py`, GPU, two real recoveries | model, optimizer, RNG, data: match; pre-flight sha256 ok | **close**: 1.2e-7 and 2.1e-7 relative (non-deterministic GPU kernels) |

**Continuity across a crash** (`examples/continuity_check.py`): an MLP with dropout, a torch
`DataLoader` shuffling every epoch from a seeded sampler, a warmup + cosine schedule, a
`GradScaler` whose scale changes every 50 steps (fp16 on CUDA, bf16 autocast on CPU), gradient
accumulation 2 and deterministic algorithms; 600 steps. A second process saves a full-state
checkpoint at step 300 (mid-epoch) and dies at step 420 without shutting down; a third process
restores it through RunGuard and trains to 600. Compared with one uninterrupted run, on the
Windows CPU, the T1000 and a Blackwell GPU (`continuity_*/summary.json` in `results/v0.1.0/`):

| Resume | CPU (Windows): final state / first differing loss / RunGuard | CUDA, T1000: final state / first differing loss / RunGuard | CUDA, Blackwell: final state / first differing loss / RunGuard |
|---|---|---|---|
| full restore | **bitwise equal** / none / exact (100 losses) | **bitwise equal** / none / exact (104 losses) | **bitwise equal** / none / exact (86 losses) |
| data repositioned after the RNG restore | differs / 301 / mismatch | **bitwise equal** / none / exact (104 losses) | **bitwise equal** / none / exact (86 losses) |
| RNG not saved | differs / 301 / mismatch, `incomplete: rng` | differs / 301 / mismatch, `incomplete: rng` | differs / 301 / mismatch, `incomplete: rng` |
| data position not restored | differs / 301 / mismatch | differs / 301 / mismatch | differs / 301 / mismatch |
| scheduler not restored | differs / 303 / mismatch, `incomplete: scheduler` | differs / 303 / mismatch, `incomplete: scheduler` | differs / 303 / mismatch, `incomplete: scheduler` |
| gradient scaler not restored | **bitwise equal** / none / exact (100 losses), `incomplete: scaler` | differs / 353 / mismatch (53 losses), `incomplete: scaler` | differs / 352 / mismatch (52 losses), `incomplete: scaler` |

Every omission that changes the run is caught, and every omitted component is named at restore
time. Two omissions are harmless on one device only: on CUDA, dropout draws from the CUDA
generator, which the data loader does not touch, so the RNG order does not matter; on CPU, bf16
autocast uses no gradient scaler. The rollback check compares the first 20 logged losses after
the restore with the original run's; when those are bit-exact it goes on for up to 200 more.

Two bugs this check found are fixed: the data had to be repositioned before the RNG
restore (now `restore(reposition=...)`), and a 20-step rollback check missed the scaler (the run
diverged at step 352 or 353), hence the extended window for bit-exact restores.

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
the weights x(1+1e-4), or using twice the learning rate (inside the step). The table is the
Windows machine (torch 2.6): 26 configurations on CPU and 32 on the T1000
(`results/v0.1.0/windows-t1000/integrity_{cpu,cuda}.json`).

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

**The same 32 CUDA configurations on the Linux machine** (torch 2.11, Blackwell;
`results/v0.1.0/linux-2x-blackwell/integrity_cuda.json`): 25 give the same detection matrix,
fault by fault, and 0 false violations. The 7 that use fused Adam or AdamW with float32 optimizer
state (fp32, AMP bf16, AMP fp16) raise 187 to 909 false violations in 200 clean steps. Their
fault runs say nothing, because a false violation comes before the fault. The cause is a change
in PyTorch's fused kernel, described under [Limitations](#limitations-read-before-relying-on-it);
the two fused configurations with bf16 weights stayed clean. With `v0.1.1` all 32 are clean on both
machines, and the detection matrix is the same on both, fault by fault (`results/v0.1.1/`).

**Sampling: how often is a fault inside one step caught?** (`examples/sampling_detection.py`,
CPU, AdamW, every step checked; `results/v0.1.0/windows-t1000/sampling.json`.) A fault between steps is caught by exact checks whatever its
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
| convnet | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (25.6M elements recomputed) | 57/57 |
| gpt_adam999 | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| gpt_postln | 3 (cpu, cuda) | 57,000 | 1 | 0.018 (0.000-0.098) | 1/57 (0.000-0.094) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| gpt_preln | 3 (cpu, cuda) | 57,000 | 1 | 0.018 (0.000-0.098) | 1/57 (0.000-0.094) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| lstm | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| mlp | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (19.3M elements recomputed) | 57/57 |
| ALL | 18 (cpu, cuda) | 342,000 | 2 | 0.006 (0.001-0.021) | 2/342 (0.001-0.021) | 0 | 0 / 360,000 (167.7M elements recomputed) | 342/342 |

Raw data, per run: the audit log, every step's loss and gradient norm, and the counts
(`results/v0.1.0/windows-t1000/fa/`); method in [`docs/false_alarms.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/false_alarms.md).
There were two alarms, both detector alarms with no loss excursion behind them:
- Post-LN GPT, CPU, step 16,521;
- Pre-LN GPT, CUDA, step 1,011.

Each put the run on `watch` for 100 steps, with the loss peaking 11% and 7% above its baseline,
and closed as `benign_fluctuation`. No run produced a would-be rollback, restart or stop. 167.7M
recomputed optimizer elements raised no integrity violation, and every registered checkpoint was
verified. Three of the CPU runs, re-run, are bitwise identical to the published ones, alarm
included (`results/v0.1.0/windows-t1000/fa_rerun/`).

What this does and does not establish:

- It is consistent with the 0.05 / 1000-step target (the upper 95% bound on the window rate is
  2.1%), across architectures the `small_run()` calibration was not fitted on (LSTM, ConvNet,
  MLP).
- It does not validate the target in general. These are small models on stationary data; real
  pretraining has data-dependent loss spikes, and on spikewatch's pre-registered held-out OLMo
  evaluation the same detector reached 4.7% pooled window false alarms (5.6% on OLMo-1.7-7B)
  against a 5% target. Measure on stable stretches of your own runs, in shadow mode, before
  relying on the rate.
- A false alarm costs little by design: an alarm alone only opens `watch`, which never halts; a
  hard decision needs a loss excursion, a non-finite value or an integrity violation.

### 4. Distributed: rank failures and communication disruptions

`examples/multigpu_faults.py`: a byte-level GPT under DDP, 2 ranks, 300 steps, enforce mode,
replica check every 50 steps, heartbeat 1 s, stall timeout 15 s. Run from fresh clones on:
- Linux, 2 × RTX PRO 4000 Blackwell over **NCCL** 2.28.9, launched two ways (results in
  `results/v0.1.0/linux-2x-blackwell/`):
  - with `torch.multiprocessing.spawn`;
  - with one `torchrun --standalone --nproc_per_node=2` job per scenario;
- the same machine over gloo;
- Windows, 2 processes over gloo sharing one T1000 (`results/v0.1.0/windows-t1000/distributed/`).

`tests/test_rank_failures.py` adds 3 processes over gloo on the CPU.

| Scenario | Expected | NCCL, spawn | NCCL, torchrun | gloo, Linux | gloo, Windows |
|---|---|---|---|---|---|
| clean | no violation; identical decisions on every rank; checkpoint restored with every digest matching | pass (rollback check exact on both ranks) | pass | pass | pass (rollback check exact on both ranks) |
| bit flip in rank 1's Adam momentum after step 150 | restart at 151 naming rank 1, on every rank | pass | pass | pass | pass |
| rank 1's gradient perturbed by 1e-3 after the all-reduce | replica check at 150 names rank 1 | pass | pass | pass | pass |
| recover: the bit flip, then act on it | restart naming rank 1; plan targets the verified checkpoint of step 100; restore complete on both ranks; rollback check exact or close; training continues to step 300 with identical weights on both ranks | pass (exact, identical weights) | pass | pass | pass (exact, identical weights) |
| rank 1 exits at step 100 | every survivor reports it unresponsive | pass | pass | pass | pass |
| rank 1 hangs 45 s outside any collective | every survivor reports it alive, not in the collective, with its file and line | pass | pass | pass | pass |
| a rank 0.5 s late (3 ranks, gloo, CPU test) | nothing reported | | | pass | |

The same momentum corruption under DeepSpeed (×50 on rank 1's partition) gives restart at step
151 naming rank 1 on both ranks. This holds for ZeRO 0, 1 and 2, on 2 GPUs over NCCL and on CPU
(DeepSpeed 0.20.2).

**What NCCL changed.** The first NCCL run passed every scenario except `hung`, which it reported
as *"every rank is alive and none is in a communication call: the whole job is stalled"*.
NCCL collectives are asynchronous. Rank 0's `all_reduce` returned at once, and the rank blocked
later, in the next synchronisation with the GPU, so the liveness check saw it outside any
collective. Two changes fixed this before the freeze:
- liveness also counts unfinished work on the rank's CUDA stream (a non-blocking `query()`) as
  waiting;
- a rank that is the only one not waiting is named as the suspect.

With them, `hung` passes over NCCL under both launchers, and over gloo.

**Restarts** ([`results/distributed-restarts/`](results/distributed-restarts/README.md)). Six more
scenarios end in a supervisor restart (torchrun `--max-restarts`, or the script's own loop with
`--spawn`). The fault happens in the first attempt only; the restarted job resumes through
`resume_plan()`, `load_checkpoint()` and the strict `restore()` on the same audit log. Results
are from fresh clones: before the fixes (`58f8ffe`, gloo; `97fdb26`, NCCL on 4 × A100 with
NVLink) and after them (`d3b8150`, gloo).

| Scenario | Expected | before: gloo 2 / 4 ranks | before: NCCL 4 × A100 | after: gloo 2 / 4 ranks |
|---|---|---|---|---|
| rank 0 killed half-way through `torch.save` of an overwritten `latest.pt` | the pre-flight rejects the torn file; the plan falls back to the previous checkpoint; training finishes with identical weights | pass / pass | pass | pass / pass |
| rank W-1 killed inside `optimizer.step()` | restart, resume, finish | pass / pass | pass | pass / pass |
| `optimizer.step()` raises half-way on rank W-1, and the loop swallows it | restart naming W-1, exit 75, the restart plan honoured | **fail** / caught 30 steps late | caught 30 steps late | pass, caught at the next step |
| rank W-1 hangs, PG timeout (20 s) below RunGuard's stall timeout | every survivor that reports names W-1 | **fail** / **fail** | watchdog kills the process (modes 1, 3, default): pass; mode 2: **fail** | pass / pass |
| the same hang, stall timeout (15 s) below the PG timeout | survivors name W-1 within about 18 s, exit 75, resume | pass / pass | pass | pass / pass |
| restart on half the ranks | `RestoreError` (world size) before loading, on every rank | pass / pass | pass | pass / pass |

The restart scenarios found two bugs, fixed in `d3b8150`:
- **A failed optimizer step swallowed on one rank passed the integrity checks.** The step
  recorded no state, so the next between-step check was skipped. Now the check compares with
  the last completed step, and the fault is caught at the next step. The rollback check's
  reference for a late-found fault now ends at the last known-good step; before, it compared
  against the corrupted steps and called an exact restore a `mismatch`.
- **After a process-group timeout, the failure report named nobody.** By then no survivor was
  inside the collective. Each rank now records that it waited in communication since its last
  step, and the hung rank is named. Under NCCL with `TORCH_NCCL_ASYNC_ERROR_HANDLING` 1 or 3
  (and the default), the watchdog ends the process before RunGuard reports. Restart and resume
  work either way.

Also found:
- After a hard kill, RunGuard's rollback check has no reference: losses since the last
  telemetry flush are lost.
- With more than 2 ranks, a restore in a new process is close but not bit-exact. This is
  PyTorch: DDP's first step after the restart uses its initial bucket layout. One zero-loss
  backward before the first real step makes it exact.

**Not covered.**
- More than one node. A two-agent torchrun run on one machine, with NCCL forced onto its
  socket transport, was tried but not published (see the results README).
- The fixed code (`d3b8150`) on GPUs: the 4 × A100 results predate the fixes.

### 5. Recovery safety

`tests/test_safety.py`: in shadow mode a divergence and a corruption never halt the loop; the
divergence that recovers by itself is closed as `recovered_without_action` (the recommendation
would have been unnecessary), the corruption as `not_acted_on`, and monitoring continues; a
`watch` never halts, even in enforce mode; repeated recoveries escalate to `stop`; a tampered
checkpoint is rejected before loading.

### GPU demo

`examples/demo_gpt.py`: a 0.87M-parameter byte-level GPT on enwik8, 4000 steps on the T1000,
enforce mode, full-state checkpoints every 250 steps (`results/v0.1.0/windows-t1000/demo/`, with
its audit log and report):

| Injected failure | RunGuard | Recovery |
|---|---|---|
| step 1500: 20 batches of shuffled bytes | recoverable spike (peak 5.48, baseline 1.92); back in its band by step 1595 | continued |
| step 2200: learning rate set 30x too high | divergence at step 2501: the loss stayed out of its band (peak 5.37, baseline 1.81) for the 300-step patience | pre-flight ok, restored verified complete checkpoint 2000, every component matched; rollback check close (1.2e-7) |
| step 3000: one exponent bit flips in Adam momentum | corruption at step 3000: `exp_avg` of `blocks.1.qkv.weight` changed between steps, 9.9e45x the float tolerance | restart from checkpoint 2750, every component matched; rollback check close (2.1e-7) |

4751 steps were run (751 repeated after the restores) in 365 s, sharing the GPU with other
stages. All 17 checkpoints were verified, complete and hashed. `runguard verify` confirms the
123-record chain and `runguard replay` reproduces all 9 decisions. The divergence was called by
the patience rule rather than the 4x severity rule, because the loss plateaued at about 1.8x
baseline (median 3.25 over steps 2300-2500): see Limitations.

### Overhead

`examples/overhead.py`: median step time over 8 interleaved blocks of every condition, with
95% block-bootstrap intervals. Byte-level GPT, batch 16 × 128 tokens, fp32 AdamW. Full method,
every timed step and the caveats are in [`docs/performance.md`](https://github.com/ArchanaChetan07/runguard/blob/master/docs/performance.md).

| GPU | model | step without RunGuard | integrity every 10 steps | every step, no recomputation | every step (default) |
|---|---|---|---|---|---|
| T1000 (Turing, 8 GB) | 4.9M (d=256, L=6) | 50.9 ms | +1.3% | +21.3% | +26.6% |
| T1000 | 25.5M (d=512, L=8) | 225.2 ms | +2.7% | +16.5% | +17.0% |
| RTX PRO 4000 Blackwell | 4.9M | 6.5 ms | +0.4% | +82.8% | **+130.8%** |
| RTX PRO 4000 Blackwell | 25.5M | 26.8 ms | +0.6% | +24.6% | **+32.1%** |

**On a fast GPU, checking every step is expensive.** RunGuard launches a few small kernels per
optimizer tensor and synchronises with the host once per checked step. On the Blackwell GPU that
costs a fixed 8.6 ms per step on both models: it more than doubles a 6.5 ms step.
- **Every step.** Use it where the run is slow per step, or the cost is accepted.
- **`integrity_every = 10`.** It costs at most 3% on both GPUs. The price is coverage: only every
  tenth step, and the gap just before it, is verified. The state is recorded one step before
  each checked step. A one-off corruption at any other time is folded into later legitimate
  updates and missed by the invariants, though it may still show as a loss or gradient anomaly.
  The round-robin bound for a persistent fault grows to `integrity_every * (2 ceil(N / 8) - 1)`
  steps. A persistent fault is still caught; a transient one is caught about
  1 / `integrity_every` as often.
- **Model size.** The cost depends on the number of tensors and elements, not on compute per
  step. A large model with long steps pays a smaller fraction, but that was not measured.
- **ZeRO.** Each rank checks only its 1/N of the state.

Measure on your own hardware with `examples/overhead.py`.

## Limitations (read before relying on it)

- **With TorchFT:** a rollback is job-wide and manual, because TorchFT heals copy current state. Heals
  do not restore RNG or data-loader state. A quorum split is detected and refused, not prevented: set the
  lighthouse's `--min_replicas` to a majority of the groups. Tested on CPU over gloo only.
- **Fused Adam on PyTorch ≥ 2.10 needs `v0.1.1`.** PyTorch's fused Adam / AdamW kernel now
  computes with float32 betas, and `1 − float32(0.999)` differs from `1 − 0.999` by 1.3e-5
  relative, above the in-step tolerance. `v0.1.0` therefore flagged correct steps: 187–909 false
  violations in 200 steps on torch 2.11, in every fused configuration with float32 state.
  `v0.1.1` accepts a step that matches either the float64 or the float32 coefficients exactly;
  the tolerance is unchanged (`results/README.md`).
- **Every-step checking is expensive on fast GPUs.** +32% to +131% per step on an RTX PRO 4000
  Blackwell, against +17% to +27% on a T1000; every 10 steps costs at most 3%
  (`docs/performance.md`).
- **The false-alarm rate is a target, not a guarantee.** It holds when the calibration matches the
  run. On spikewatch's pre-registered held-out OLMo evaluation the same detector reached 4.7%
  pooled window false alarms (5.6% on the worst series) against the 5% target, and flagged only 9
  of 71 spikes before onset: it is a detector, not a predictor. Calibrate on stable stretches of
  your own runs before trusting the rate.
- **Spike vs. divergence is a rule, not a learned model.** A divergence whose loss plateaus
  between 1x and 4x baseline is only called after `patience` steps (300 in `small_run()`): that is
  the price of not calling a slow-recovering spike a divergence.
- **RunGuard is not a fault-tolerance runtime.** It decides and plans; a supervisor restarts
  (`exit_for_restart()`, exit code 75). Restarting with another world size is refused.
- **Update recomputation covers Adam / AdamW** (`torch.optim`, fused / foreach / for-loop,
  AMSGrad, `maximize`, DeepSpeed FusedAdam / CPUAdam). NAdam, RAdam and Adamax get the sum
  invariants and between-step checks only, which miss small faults inside the step. Other
  optimizers (SGD, Adafactor, Lion, ...) get between-step checks only (tested with SGD momentum,
  Adafactor, a Lion implementation and AdamW with two parameter groups). The level is in every
  report.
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
- NCCL was tested on one node: 2 GPUs over PCIe, and 4 × A100 with NVLink. Multi-node runs are
  untested. Kill and failure points (mid-save, mid-step, process-group timeout) are tested on 4 ×
  A100 and over gloo (`results/distributed-restarts/`). The fixes they led to have been run
  over gloo only.
- Keep `stall_timeout_s` below the process-group timeout. Under NCCL, the watchdog may end the
  process before RunGuard reports anything (`TORCH_NCCL_ASYNC_ERROR_HANDLING` 1 or 3, and the
  default). A restarted job resumes either way.
- Liveness needs a reachable c10d store; when the store's host is the one that failed, every peer
  is reported as unknown.
- **Audit logs identify the machine.** They record checkpoint paths as given (absolute paths
  include the home directory) and, in liveness reports, each rank's host name: that is what lets a
  report say which node to take out of service. The log is hash-chained, so neither can be removed
  afterwards. Pass relative checkpoint paths, and review a log before sharing it outside your team.
- **Checkpoints are pickles.** `load_checkpoint()` loads tensors only and checks the file's bytes
  first; `torch.load(..., weights_only=False)` on a checkpoint you did not write can run arbitrary
  code. RunGuard's own state is unpickled through an exact allowlist of its classes and must match
  the hash the audit log recorded (strict mode refuses state the log never recorded; without an audit
  log that check cannot run). A file hash protects against changes after saving, not against a writer who can
  also rewrite the audit log: keep an anchor outside it (`verify --anchor`).
- **GPU-hour figures are estimates** (steps x median step time x GPUs), not measured utilisation.
- The audit log grows by roughly 200 bytes per step.

## Layout

```
src/runguard/
  config.py        Config, PolicyConfig: every threshold; Config.default(), Config.small_run()
  detector.py      streaming e-detector (residual, conformal p-value, calibrator, mixture SR)
  integrity.py     Adam invariants, sampled update recomputation, fingerprints
  telemetry.py     gradient / optimizer statistics from hooks
  policy.py        incidents, classification, decisions, recovery budget, rollback check
  state.py         full training state: digests, RNG capture / restore
  liveness.py      heartbeats, stall and failure diagnosis
  guard.py         RunGuard: hooks, distributed reduction, checkpoints, recovery, audit
  audit.py         hash-chained log, verify, replay
  report.py        Markdown report (+ PNG)
  dashboard.py     self-contained HTML dashboard
  metrics.py       incident and restart costs, interventions (`runguard metrics`)
  cli.py           runguard verify | replay | report | status | dashboard | metrics
  integrations/deepspeed.py
  calibrations/    detector calibrations with provenance
examples/          demo_gpt.py              GPU demo: spike, divergence, bit flip, two recoveries
                   continuity_check.py      crash + resume in a new process vs an uninterrupted run
                   validate_integrity.py    integrity matrix (optimizers x precision x faults, CPU / CUDA)
                   sampling_detection.py    measured vs predicted detection under sampling
                   false_alarms.py          long clean runs in shadow mode; fa_summary.py aggregates them
                   overhead.py              step-time overhead
                   multigpu_faults.py       DDP rank failures and recovery (gloo, NCCL; spawn or torchrun)
                   deepspeed_check.py       ZeRO 0 / 1 / 2 under DeepSpeed
                   get_corpus.py            downloads enwik8 (SHA-256 checked) for the text models
                   _provenance.py           source, environment and command recorded in every result
scripts/           reproduce.py             every stage from a clean checkout; --summary, --compare
                   check_provenance.py      were these results produced by this code?
docs/              architecture.md, false_alarms.md, sampling.md, performance.md, reproducing.md,
                   independent_reproduction.md (a 15-minute check for outside engineers)
results/           every published number, by release and machine (results/README.md)
CHANGELOG.md       what each release changed
```

## License

Apache License 2.0: see [`LICENSE`](https://github.com/ArchanaChetan07/runguard/blob/master/LICENSE).
