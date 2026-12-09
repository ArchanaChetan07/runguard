# False-alarm study: methodology

This is the complete method behind the false-alarm numbers in the README:
- what was run;
- what was counted;
- how the rates and intervals were computed;
- what was decided before the runs;
- where every raw number is;
- what the study does not show.

The source that produced the results is tag `v0.1.0`. Every result file records its
commit and a hash of the source, and `python scripts/check_provenance.py`
verifies that.

## Question

On training runs where nothing is wrong, how often does RunGuard:

1. raise a **detector alarm**;
2. open an **incident**, for any trigger (alarm, loss excursion, non-finite
   values, integrity violation, replica mismatch);
3. **recommend a halt** (rollback, restart or stop);
4. report an **integrity violation**;
5. fail to **verify a checkpoint**?

Nothing is injected into these runs, so every event of each kind counts as a
false positive. This is conservative: a genuine optimization instability (for
example a real loss spike in a Post-LN transformer) is counted as a false alarm
too.

## Runs

The runs are 6 architectures × 3 seeds. Seeds 0 and 1 run on the CPU, seed 2
on CUDA (NVIDIA T1000). Each run is 20,000 optimizer steps, fp32, batch size
fixed, one process. Every model uses:
- AdamW with weight decay 0.1;
- 500 warmup steps, then cosine decay to 10% of the peak learning rate;
- gradient clipping at 1.0.

| arch | model | data | peak lr | betas |
|---|---|---|---|---|
| `gpt_preln` | byte-level GPT, Pre-LN, d=128, 4 layers, 4 heads, T=128, batch 16 | enwik8 | 3e-3 | (0.9, 0.95) |
| `gpt_postln` | the same with Post-LN blocks | enwik8 | 1e-3 | (0.9, 0.95) |
| `gpt_adam999` | Pre-LN GPT | enwik8 | 1e-3 | (0.9, 0.999) |
| `lstm` | 2-layer byte-level LSTM, embedding 128, hidden 256, T=128, batch 16 | enwik8 | 3e-3 | (0.9, 0.95) |
| `convnet` | 3 conv + BatchNorm layers, 10-class classification, batch 64 | Gaussian 3×16×16 inputs labelled by a fixed random teacher | 1e-3 | (0.9, 0.999) |
| `mlp` | 3-layer MLP regression, batch 128 | Gaussian inputs, fixed random teacher + noise 0.1 | 1e-3 | (0.9, 0.999) |

**Data.** The text models read random 129-byte windows from the first
40,000,000 bytes of enwik8, the first 10⁸ bytes of an English Wikipedia dump
and the standard byte-level LM benchmark (`python examples/get_corpus.py`).
Every run records the SHA-256 of exactly those bytes. Batches are drawn on the
host from a generator seeded with `10000 + seed`, then moved to the device, so
a CPU run and a CUDA run with the same seed see the same data stream. The
model is initialised from `torch.manual_seed(seed)`.

**RunGuard configuration.** `Config.small_run(seed=seed)` in **shadow mode**:
RunGuard records what it would recommend and the loop never acts.

| setting | value | meaning |
|---|---|---|
| `alarm_window`, `alarm_alpha` | 1000, 0.05 | detector threshold c = 1000 / 0.05 = 20,000 |
| `burn_in` | 1000 | the detector cannot alarm before step 1000 |
| `stats_every` | 1 | optimizer statistics every step |
| signals | loss, gnorm, gmax, uratio, stale, curv | residual window 100, conformal history 500 |
| calibration | `small_gpt` | tail calibrators fitted on 29 stable small byte-level GPT runs from spikewatch (`src/runguard/calibrations/small_gpt.json`) |
| policy | baseline window 100, watch 100 steps, patience 300 | `PolicyConfig` in `small_run` |
| `integrity_every` | 1 | every step: sums of every tensor, plus 8 × 64 elements recomputed |
| checkpoints | every 1000 steps | the optimizer fingerprint is recorded and verified against the state (no file is written) |

**Fixed before the runs.** Nothing in the configuration was tuned on these
runs. The architectures, seeds (0, 1, 2), step count and configuration were
set before the first run, and `scripts/reproduce.py` runs exactly that list.
No run was dropped, restarted or excluded: every run started is in the table.

**Calibration overlap.** The detector's calibrators were fitted on small
byte-level GPT runs (spikewatch), on a different corpus: Python source code.
The three GPT architectures are therefore *in family* for the calibration,
though not in its data. The LSTM, ConvNet and MLP runs are out of family.
Read the per-architecture rows with that in mind.

## What is counted

Each run's `summary.json` gives the following counts:

| count | definition |
|---|---|
| `alarms` | detector alarms: the mixture Shiryaev-Roberts statistic reached the threshold (then restarts) |
| `incidents` | incidents opened, with step, trigger, final classification and final recommendation |
| `would_halt` | distinct incidents whose recommendation was rollback, restart or stop at any point (shadow mode: recorded, not acted on) |
| `integrity_violations` | violations of any integrity check (see `docs/sampling.md`) |
| `integrity_checked_steps` | steps the integrity checks ran on (every step) |
| `checkpoints`, `checkpoints_verified` | fingerprints recorded / verified against the optimizer state |

**Monitored steps** are the steps after burn-in: 19,000 per run. The detector
is silent during burn-in by design, so those steps are excluded from the
denominators.

## Statistics

`examples/fa_summary.py` computes the following.

- **Alarm rate** = alarms / monitored steps × 1000, with an exact (Garwood)
  95% Poisson interval. This treats alarms as Poisson events and pools runs.
  With zero alarms the upper limit is 3.69 / monitored steps × 1000. The
  study's size alone therefore bounds what it can show: about 0.011 per 1000
  steps for 342,000 monitored steps with no alarm at all.
- **Window rate**: the fraction of 1000-step windows after burn-in (19 per run,
  aligned to the end of burn-in) in which an incident opened, with a
  Clopper–Pearson 95% interval. This is the unit RunGuard's target is stated
  in: at most α = 0.05 false alarms expected per 1000 steps. Windows within a
  run are treated as independent, which they are not quite, so the interval is
  optimistic.
- **Every other count is reported as a raw count.**

**The detector's guarantee and what it rests on.** Under the null that the
telemetry stays in its normal regime and the calibrators are valid, the
expected number of false alarms in T steps is at most T / c (`detector.py`):
here 0.05 per 1000 steps. The study measures whether that holds on these runs.
It does not prove it holds elsewhere.

## Raw data

All of the raw data is under `results/` (see `results/README.md` for the
exact paths and the commit that produced them):

- `results/v0.1.0/windows-t1000/fa/<arch>_s<seed>/runguard.jsonl.gz`: the complete hash-chained audit log
  of the run (configuration, telemetry every 100 steps, every decision,
  incident, checkpoint record). `runguard verify` and `runguard replay` read it
  as it is on `master`; the tagged releases (`v0.1.0`, `v0.1.1`) need it decompressed first.
- `results/v0.1.0/windows-t1000/fa/<arch>_s<seed>/summary.json`: the counts above, the corpus hash and the
  provenance.
- `results/v0.1.0/windows-t1000/fa/<arch>_s<seed>/series.npz`: the loss and pre-clipping gradient norm of
  every step.
- `results/v0.1.0/windows-t1000/fa/summary.json`, `.../fa/summary.md`: the aggregate tables.
- `results/v0.1.0/windows-t1000/fa_rerun/`: the determinism check (below).

## Reproducing

```
python examples/get_corpus.py
python scripts/reproduce.py --out runs/repro --only fa       # about 3.5 h on a 16-core CPU + one GPU
python scripts/reproduce.py --compare runs/repro results
```

A single run:
`python examples/false_alarms.py --arch gpt_postln --seed 2 --device cuda --out runs/fa`.

The CPU runs are bitwise deterministic for a given machine and library build.
GPU kernels are not bitwise deterministic, so CUDA runs can differ in
low-order bits from run to run.

## Results

From `results/v0.1.0/windows-t1000/fa/summary.md` (fresh clone of `dc1de2b`; the 18 runs took
3.4 hours, 6 CPU runs at a time beside one CUDA run). Rates are per 1000 monitored steps, with
exact 95% intervals.

| arch | runs (device) | monitored steps | alarms | per 1k steps (95% CI) | windows with incident (95% CI) | would-halt | integrity violations / checked steps | checkpoints verified |
|---|---|---|---|---|---|---|---|---|
| convnet | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (25.6M elements recomputed) | 57/57 |
| gpt_adam999 | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| gpt_postln | 3 (cpu, cuda) | 57,000 | 1 | 0.018 (0.000-0.098) | 1/57 (0.000-0.094) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| gpt_preln | 3 (cpu, cuda) | 57,000 | 1 | 0.018 (0.000-0.098) | 1/57 (0.000-0.094) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| lstm | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (30.7M elements recomputed) | 57/57 |
| mlp | 3 (cpu, cuda) | 57,000 | 0 | 0.000 (0.000-0.065) | 0/57 (0.000-0.063) | 0 | 0 / 60,000 (19.3M elements recomputed) | 57/57 |
| ALL | 18 (cpu, cuda) | 342,000 | 2 | 0.006 (0.001-0.021) | 2/342 (0.001-0.021) | 0 | 0 / 360,000 (167.7M elements recomputed) | 342/342 |

**The two alarms.** Both were detector alarms with no loss excursion behind them:

| run | step | what happened |
|---|---|---|
| `gpt_postln`, seed 0, CPU | 16,521 | `watch` for 100 steps; the loss peaked 11% above its baseline; closed as `benign_fluctuation` at 16,621 |
| `gpt_preln`, seed 2, CUDA | 1,011 | 11 steps after burn-in; `watch` for 100 steps; the loss peaked 7% above its baseline; closed as `benign_fluctuation` at 1,111 |

Neither would have halted training: `watch` never halts, and a hard decision needs a loss
excursion, a non-finite value or an integrity violation.

**Against the target.** The pooled alarm rate is 0.006 per 1000 steps (95% CI 0.001 to 0.021)
and incidents opened in 2 of 342 windows (95% CI 0.1% to 2.1%), against the design target of
0.05 per 1000 steps (5% of windows). The upper bound of each interval is below the target. That
makes the result *consistent with* the target on these runs; it does not validate it in general
(next section).

**Everything else was clean:**
- 0 would-be rollbacks, restarts or stops;
- 0 integrity violations in 360,000 checked steps, with 167.7M optimizer elements recomputed
  (8 tensors × 64 elements per step, on every step of every run);
- 342 of 342 checkpoint fingerprints verified.

**Earlier runs.** A development build ran the same study before the freeze and recorded one
alarm (Post-LN GPT, CUDA, step 18,201). Those runs are not part of these results: 12 of them used
code from before the sampled update recomputation existed.

**Determinism, checked.** Three CPU runs were re-run from the same fresh clone on the same
machine: `mlp` and `convnet` seed 0, and `gpt_postln` seed 0, the run with an alarm. All three
are bitwise identical to the published runs:
- the loss and gradient norm of all 20,000 steps;
- every count;
- every audit record apart from the wall-clock times in the header and close.

The Post-LN alarm recurs at step 16,521 and closes the same way. The CPU results are therefore
a property of the code, the data and the seed, not of one execution
(`results/v0.1.0/windows-t1000/fa_rerun/comparison.json`). The CUDA runs can differ in
low-order bits from run to run and were not re-run.

**The summary step.** The stage's last step, `examples/fa_summary.py`, exited with an error and no
output in the original run, after all 18 runs had finished with exit status 0, so
`manifest/fa.json` records the stage as failed. The summary reads only the 18 finished run
directories. It was re-run by hand with the same command, and its output is
`fa/summary_rerun.log`. Every per-run `summary.json` and audit log is the original.

## What this study does not show

- **Scale.** The models have 57k to 1.02M parameters, and runs are
  20,000 steps. Large-model pretraining has data-dependent loss spikes that
  these runs do not have. On spikewatch's pre-registered, held-out OLMo
  evaluation, the same detector reached 4.7% pooled window false alarms (5.6%
  on the worst series), *above* the 5% target. The 0.05 per 1000 steps figure
  therefore remains a design target, not a validated property.
- **Breadth.**
  - one machine;
  - one GPU model;
  - fp32 only (no AMP);
  - no data parallelism;
  - one corpus per model family;
  - three seeds per architecture.
- **Independence.** Runs of one architecture share code, data source and
  hyperparameters; pooled intervals treat them as independent.
- **Thresholds in production.** Shadow mode shows what RunGuard *would* do.
  The cost of a false rollback in enforce mode depends on the checkpoint
  interval and is not measured here.
