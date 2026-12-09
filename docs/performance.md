# Performance overhead: methodology and raw measurements

This page covers:
- what RunGuard's per-step overhead was measured on;
- exactly how it was measured;
- how the intervals are computed;
- where every timed step is.

The source is tag `v0.1.0`. The raw data is `results/v0.1.0/windows-t1000/overhead.json` and
`results/v0.1.0/linux-2x-blackwell/overhead.json`.

## What is measured

The wall-clock time of one complete training step, with and without RunGuard,
on the same model, data and optimizer, in the same process.

| condition | RunGuard configuration |
|---|---|
| `off` | no RunGuard |
| `every 10` | `Config.default(integrity_every=10, stats_every=10)` |
| `every 1, no sampling` | `Config.default(integrity_every=1, stats_every=10, integrity_sample_tensors=0)`: the exact sums on every step, without the sampled recomputation |
| `every 1 (default)` | `Config.default(integrity_every=1, stats_every=10)`: sums plus 8 tensors × 64 elements recomputed every step |

The detector, policy and audit log run in every RunGuard condition. Telemetry
goes to the audit log every 100 steps.

**Models.** Byte-level GPTs (`examples/demo_gpt.py`): T = 128, batch 16, 8
heads, AdamW (lr 1e-3, PyTorch's default implementation: `foreach` on CUDA), gradient clipping at 1.0,
fp32, fixed input batch.

| model | d | layers | parameters | tensors with gradients |
|---|---|---|---|---|
| small | 256 | 6 | 4.9M | 53 |
| medium | 512 | 8 | 25.5M | 69 |

## Procedure (`examples/overhead.py`)

1. **Warm-up.** 30 untimed steps without RunGuard (cuDNN / cuBLAS heuristics,
   allocator).
2. **Blocks.** 8 rounds. Each round runs every condition for 40 steps. The
   order of conditions is rotated from round to round, so slow drift in the
   machine (clocks, temperature, background load) affects all conditions alike.
   A fresh RunGuard is attached at the start of each block and closed at its
   end.
3. **Dropped steps.** The first 3 steps of every block (hook installation,
   first-step allocation): 37 timed steps per block, 296 per condition.
4. **Timer.** `time.perf_counter()` from before the forward pass to after
   `guard.step(...)`, with `torch.cuda.synchronize()` immediately before
   starting and before stopping. The loop converts the loss to a Python float
   every step, as most training loops do for logging. RunGuard's single host
   synchronisation per step is therefore measured on top of a loop that
   already synchronises.
5. **Statistic.** Overhead = median(condition) / median(off) − 1, over all
   timed steps of the condition.
6. **Interval.** 95% percentile bootstrap. 10,000 resamples draw blocks with
   replacement; the same blocks are resampled for the condition and for `off`.
   Blocks, not single steps, are treated as the independent unit, because
   consecutive steps share machine state.

**Machine state.** `nvidia-smi` GPU utilisation and memory are recorded before
and after.
- **T1000.** The GPU also drives the desktop display. The run was the first
  stage of `scripts/reproduce.py`, and nothing else of the reproduction ran at
  the same time. Ordinary desktop applications stayed open.
- **Blackwell.** The run came after the other stages had finished, on GPU 0,
  with GPU 1 idle:
  `CUDA_VISIBLE_DEVICES=0 python examples/overhead.py --device cuda`.

## Results

Brackets are 95% block-bootstrap intervals. Each condition has 296 timed steps.

**NVIDIA T1000** (8 GB, Turing; Windows 11, torch 2.6.0+cu124; the GPU also
drives the desktop): `results/v0.1.0/windows-t1000/overhead.json`

| model | step without RunGuard (median) | `every 10` | `every 1, no sampling` | `every 1 (default)` |
|---|---|---|---|---|
| small, 4.9M | 50.9 ms | +1.3% [+0.6, +4.2] | +21.3% [+20.6, +24.9] | +26.6% [+25.8, +31.2] |
| medium, 25.5M | 225.2 ms | +2.7% [+0.6, +4.7] | +16.5% [+15.9, +21.4] | +17.0% [+16.2, +17.4] |

**NVIDIA RTX PRO 4000 Blackwell** (24 GB; Ubuntu 24.04, torch 2.11.0+cu128; one
GPU, the second idle): `results/v0.1.0/linux-2x-blackwell/overhead.json`

| model | step without RunGuard (median) | `every 10` | `every 1, no sampling` | `every 1 (default)` |
|---|---|---|---|---|
| small, 4.9M | 6.5 ms | +0.4% [−0.4, +20.8] | +82.8% [+80.6, +88.1] | **+130.8%** [+124.6, +134.4] |
| medium, 25.5M | 26.8 ms | +0.6% [−0.2, +0.9] | +24.6% [+23.8, +25.4] | **+32.1%** [+31.1, +32.6] |

**Time added per step**, as the median with RunGuard minus the median without:

| condition | T1000 small | T1000 medium | Blackwell small | Blackwell medium |
|---|---|---|---|---|
| `every 10` | 0.6 ms | 6.2 ms | 0.0 ms | 0.2 ms |
| `every 1, no sampling` | 10.8 ms | 37.2 ms | 5.4 ms | 6.6 ms |
| `every 1 (default)` | 13.6 ms | 38.3 ms | 8.6 ms | 8.6 ms |

**Raw data.** `raw_seconds` in each file holds every timed step, by model,
condition and block (8 blocks × 37 steps). The file also records:
- the configuration;
- `nvidia-smi` utilisation and memory before and after;
- the provenance.

**One irregular block.** On the Blackwell GPU, the first block of the small model
ran slower under *every* condition: 9.0 ms without RunGuard, against
6.4–6.6 ms in the later blocks. The GPU had probably not reached its full clock
after the 30-step warm-up. The upper end of the `every 10` interval (+20.8%)
comes from that block. The other seven blocks lie between −2% and +2%. The
block was kept, since nothing was excluded after the fact.

## Reading the numbers

- **On a fast GPU, checking every step is expensive.** On the Blackwell GPU,
  every-step checking adds about 8.6 ms per step whatever the model size, and
  this is a fixed cost. RunGuard launches several small kernels per optimizer
  tensor (sums, norms, statistics) and synchronises with the host once.
  Against a 6.5 ms step that more than doubles the step time (+131%). Against
  a 27 ms step it adds a third (+32%).
- **On a slow GPU, the cost tracks the work.** On the T1000 the reductions
  themselves take time, and the added time grows with the model: 13.6 ms
  against 38.3 ms. The relative cost is 17–27%.
- **What this means for large models.** The added time depends on the number
  of tensors (kernel launches) and of elements (reductions), not on the
  compute per step. A model whose step takes seconds would pay a smaller
  relative cost. That was not measured, and these two small models do not
  show how the cost grows to hundreds of tensors and billions of parameters.
- **`every 10` is the setting for throughput-sensitive runs.** It costs at
  most 3% on both GPUs, and is within the noise on the Blackwell. As
  `docs/sampling.md` explains, the integrity checks do not see faults on the
  9 unchecked steps in 10. The detector, liveness and checkpoint verification
  are unaffected.
- **The sampled recomputation is the smaller part.** Compare
  `every 1, no sampling` with `every 1 (default)`. It adds 1.2–2.7 ms on the
  T1000, where the sums cost 10.8–37.2 ms. On the Blackwell it adds 2.0–3.1 ms
  next to 5.4–6.6 ms for the sums, more than a third of the total on the small
  model.

## Limitations

- **Two GPUs, two small models.**
  - The GPUs are a T1000 (Turing, 8 GB) and an RTX PRO 4000 Blackwell (24 GB),
    both workstation parts.
  - Data-centre GPUs (H100, B200) have shorter steps still.
  - The fixed per-step cost would then be a larger fraction, unless the model
    is large.

  Measure on your own hardware and model size:
  `python examples/overhead.py --device cuda --configs 1024x24`.
- **No distributed overhead.** Data-parallel runs add the all-reduce of a few
  scalars per step (and a replica checksum every 100 steps). These were not
  timed.
- **fp32 only.** Neither AMP nor DeepSpeed was timed. The ZeRO partitioned
  path performs the same reductions on each rank's partition.
