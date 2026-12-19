# Published results

Every number in the README and in `docs/` comes from a file here. Each file was
produced from a **fresh `git clone`** of a commit, not from a development
directory. Each records its source (commit, git trees, a hash of every source
file, whether the checkout was modified), its environment and its command line.

| folder | source | what |
|---|---|---|
| `v0.1.0/` | tag `v0.1.0`: the code of commit `dc1de2b` | the full reproduction on two machines |
| `v0.1.1/` | tag `v0.1.1`: `v0.1.0` + the float32-coefficient fix (`62b3f5c`, merged) + version 0.1.1 | the integrity matrix and test suite re-run with the fix, on both machines |
| `detector-lr-hold/` | `evaluation.json`: fresh clone of `063632b` | the LR-change hold replayed on the published runs; `docs/detector_lr_hold.md` |
| `detector-default/` | `tuning.json`: fresh clone of `0223a9e`; `evaluation.json`: fresh clone of `e3e1797` | the residual rules tuned on OLMo-1B's calibration split, then scored once on held-out OLMo (not shipped); `docs/detector_default.md` |
| `detector-v2/` | `tuning.json`: fresh clone of `f498f5e`; `windows-t1000/corruption/`: fresh clone of `a9763da`; `evaluation.json`: fresh clone of `804653e` | the residual rules: tuning on the calibration seeds, 60 gradient / optimizer-state corruption runs, the comparison with and without the rules; `docs/detector_v2.md` |
| `distributed-restarts/` | commits `58f8ffe` / `97fdb26` (before the fixes), `d3b8150` and `0e16544` (after) | failures that end in a supervisor restart (kill mid-save, kill or failure mid-step, hang, PG timeout, another world size): gloo on CPU (2 and 4 ranks, `--spawn` and `torchrun`), NCCL on 4 × A100 with NVLink; two bugs found and fixed ([README](distributed-restarts/README.md)) |
| `detector-eval/` | commit `56115b0` (`v0.1.1` + the review fixes `7257703` + the evaluation scripts) | the detector under drift and against simple baselines: 42 drift runs, 36 fault-injection runs, `evaluation.json`; `docs/detector_evaluation.md` |

Check a folder against the source it claims:

```
git checkout v0.1.0 && python scripts/check_provenance.py results/v0.1.0
git checkout v0.1.1 && python scripts/check_provenance.py results/v0.1.1
git checkout 56115b0 && python scripts/check_provenance.py results/detector-eval
```

## Machines

| folder | machine | OS / software | GPUs |
|---|---|---|---|
| `*/windows-t1000/` | workstation, Intel Core i7-13700 (16 cores, 24 threads), 32 GB | Windows 11, Python 3.11.5, torch 2.6.0+cu124, cuDNN 9.1, NumPy 1.26.4 | 1 × NVIDIA T1000 8 GB (Turing), driver 596.51, also driving the display |
| `*/linux-2x-blackwell/` | rented cloud instance, AMD Threadripper PRO 5945WX (24 threads), 125 GiB | Ubuntu 24.04, Python 3.12.16, torch 2.11.0+cu128, cuDNN 9.19, NCCL 2.28.9, DeepSpeed 0.20.2 | 2 × NVIDIA RTX PRO 4000 Blackwell 24 GB, driver 595.91.07, PCIe (no NVLink) |

`*/environment.txt` holds each machine's record (Linux also has `gpus.csv`). Each
JSON file's `provenance.environment` holds the Python, torch, CUDA, cuDNN, GPU
and driver versions of its own run.

## v0.1.0: the full reproduction

Commits involved, all on the way to the tag:

| commit | what changed | effect on results |
|---|---|---|
| `dc1de2b` | the code every v0.1.0 result was computed with (three Windows stages ran at `4673a50`, which has the same code) | |
| `a5cbbcd` | adds `tests/data/spikewatch_batch_reference.npz`, which `.gitignore` had hidden | tests only |
| `4673a50` | `scripts/`: relative output paths; the "same code" rule in `check_provenance.py` | scripts only |
| `92d12f8` | `scripts/`: `check_provenance.py` accepts a record without git state when its source hash is that of a clean checkout it accepts; `reproduce.py` never lets a child process inherit stdin | scripts only |
| `v0.1.0` | this folder and `docs/` | none |

`git diff --stat dc1de2b v0.1.0 -- src examples pyproject.toml` is empty.

### `windows-t1000/` (fresh clones of `dc1de2b`, and of `4673a50` for three stages)

| path | stage | from | result |
|---|---|---|---|
| `overhead.json` | step-time overhead on the T1000 | `dc1de2b` | `docs/performance.md` |
| `logs/tests.log` | pytest at `dc1de2b` | `dc1de2b` | 1 failed: the test reference file was missing from the clone (fixed in `a5cbbcd`) |
| `tests_fix/` | pytest on a fresh clone of `a5cbbcd` | `a5cbbcd` | 69 passed, 1 skipped |
| `integrity_cpu.json`, `integrity_cuda.json` | integrity matrix, 26 CPU and 32 CUDA configurations | `dc1de2b` | 0 false violations in 11,600 clean checked steps; fused Adam is clean on torch 2.6 |
| `sampling.json` | detection probability of the sampled update recomputation | `dc1de2b` | matches the formulas: every formula value lies inside the measured 95% interval; `docs/sampling.md` |
| `fa/` | false-alarm study: 18 runs of 20,000 steps, each with its audit log (gzipped), per-step loss and gradient norm (`series.npz`) and summary; `fa/summary.json` and `fa/summary.md` hold the tables | `dc1de2b` | 2 alarms in 342,000 monitored steps, both closed as benign; 0 would-be halts; 0 integrity violations; `docs/false_alarms.md`. The stage's final summary step exited with an error after all 18 runs had finished, so `manifest/fa.json` says failed; the summary was re-run by hand with the same command (`fa/summary_rerun.log`) |
| `fa_rerun/` | three CPU false-alarm runs (`mlp`, `convnet`, `gpt_postln`, seed 0) re-run and compared with `fa/` | `dc1de2b` | bitwise identical: every step's loss and gradient norm, every count, every audit record (`comparison.json`) |
| `continuity_cpu/`, `continuity_cuda/` | crash, restore in a new process, compare with an uninterrupted run, 6 variants | `4673a50` | all as expected; the full restore is bitwise equal |
| `distributed/` | 6 fault scenarios, 2 ranks over gloo sharing the T1000 | `4673a50` | 6/6 pass. The audit logs of `dead` and `hung` are left out (`OMITTED.txt`): their liveness reports record the machine's host name, which identifies its owner, and a hash-chained log cannot be edited. Their per-rank reports are included with the host shown as `<host>` |
| `demo/` | GPT run with a loss spike, a divergence and a corrupted optimizer state; audit log and report | `4673a50` | each handled as intended; `runguard verify` and `replay` pass |
| `logs/`, `manifest/` | every stage's log, and its command, exit status, duration and provenance | | |

The `dc1de2b` run also ran continuity, distributed and the demo, with the same outcomes. Its
audit logs recorded checkpoint paths under the home directory, and a hash-chained log cannot be
edited, so those three stages were re-run from `4673a50`, which passes relative paths. Only the
re-runs are published. `4673a50` changes `scripts/` only.

**Six files have no git state.** Five of the CPU false-alarm runs (seed 1 of `gpt_adam999`,
`gpt_postln`, `gpt_preln`, `lstm`, `mlp`) and `manifest/fa.json` record `commit: null`. They finished
after the terminal that had started the stage closed. On Windows a process whose stdin handle is
no longer valid cannot start another process, so the runs trained to the end but could not run
`git` to record the commit. The summary step failed the same way. Their source hash (SHA-256 of
every source file, computed without git) is exactly that of the clean `dc1de2b` checkout, and
`check_provenance.py` accepts them on that ground and lists them. `reproduce.py` no longer lets
a child inherit stdin (`92d12f8`), and `examples/_provenance.py` does the same after the release.
Run long stages detached from the terminal (`nohup`, `tmux`, `Start-Process`).

### `linux-2x-blackwell/` (fresh clone of `dc1de2b`)

| path | stage | result |
|---|---|---|
| `nccl/` | 6 fault scenarios, 2 ranks over NCCL, started with `torch.multiprocessing.spawn` | 6/6 pass |
| `nccl_torchrun/` | the same 6, each started by `torchrun --standalone --nproc_per_node=2` | 6/6 pass |
| `distributed/` | the same 6 over gloo, one rank per GPU | 6/6 pass |
| `deepspeed_cuda/` | DeepSpeed ZeRO 0 / 1 / 2, clean and with rank 1's momentum corrupted, 2 GPUs over NCCL | 6/6 pass |
| `deepspeed/` | the same on CPU over gloo | 6/6 pass |
| `integrity_cuda.json` | integrity matrix, 32 CUDA configurations | **7 fused-Adam configurations raise false violations** (see below); the other 25 are clean |
| `continuity_cuda/` | crash, restore in a new process, compare with an uninterrupted run, 6 variants | all as expected; the full restore is bitwise equal |
| `overhead.json` | step-time overhead on GPU 0 | `docs/performance.md` |
| `logs/tests.log` | pytest at `dc1de2b` | 2 failed: the test reference file was missing from the clone (fixed in `a5cbbcd`), and `pandas` had not been installed |
| `tests_fix/` | pytest on a fresh clone of `a5cbbcd` | 69 passed, 1 skipped |
| `logs/`, `manifest/` | every stage's log, and its command, exit status, duration and provenance | |

The `nccl_torchrun/` scenarios were launched by the loop in `docs/reproducing.md`, not
by `scripts/reproduce.py`. Its `summary.json` holds the judge's verdict for each.

## Known issue found by the reproduction: fused Adam on PyTorch ≥ 2.10

On the Linux machine (torch 2.11), 7 of the 9 configurations using
`torch.optim.Adam` or `AdamW` with `fused=True` raised in-step violations on
clean steps: 187–909 in 200 steps. These are every fused configuration with
float32 optimizer state: fp32, AMP bf16 and AMP fp16. The two with bf16
parameters and state have a wider tolerance and stayed clean. All 9 are clean on
the Windows machine (torch 2.6).

PyTorch's fused kernel now computes with float32 betas. `1 − float32(0.999)`
differs from `1 − 0.999` by 1.29 × 10⁻⁵ relative, which is above the 10⁻⁵
in-step tolerance, and the first violation exceeded the tolerance by exactly
that factor (1.287). A direct comparison on the same machine:
- fused AdamW matches the float32 coefficients to 4 × 10⁻¹⁰;
- it misses the float64 coefficients by 1.3 × 10⁻⁵;
- the `foreach` and for-loop paths match float64.

In v0.1.0, use `fused=False`, or keep RunGuard in shadow mode, with PyTorch
≥ 2.10. **v0.1.1 fixes it.**

## v0.1.1: the fix and its validation

The fix: a step is accepted when it matches either the float64 or the
float32 coefficients exactly, and the tolerance is unchanged. It touches only
`src/runguard/integrity.py` and its tests. The integrity matrix and the test
suite were re-run from a fresh clone of the fix commit on both machines.

Both machines ran a fresh clone of `62b3f5c`, the fix commit itself. It was branched from `4673a50`,
validated, then merged after `v0.1.0`. At `v0.1.1`, `check_provenance.py` reports *same code apart
from the version string in src, pyproject.toml*, differing otherwise only in `scripts` (`92d12f8`
and the version rule). `git diff 62b3f5c v0.1.1 -- src examples pyproject.toml` shows only the
version lines.

| path | stage | result |
|---|---|---|
| `windows-t1000/integrity_cpu.json`, `integrity_cuda.json` | integrity matrix, 26 CPU and 32 CUDA configurations, torch 2.6 | 0 false violations in 11,600 clean checked steps; the detection matrix is identical to `v0.1.0`'s, fault by fault |
| `windows-t1000/logs/tests.log` | pytest | 72 passed, 1 skipped |
| `linux-2x-blackwell/integrity_cuda.json` | integrity matrix, 32 CUDA configurations, torch 2.11 | **0 false violations in 6,400 clean checked steps** (`v0.1.0`: 3,815, from the 7 fused configurations); the detection matrix is identical to the Windows one, fault by fault |
| `linux-2x-blackwell/logs/tests.log` | pytest | 72 passed, 1 skipped |
| `*/logs/`, `*/manifest/` | every stage's log, and its command, exit status, duration and provenance | |

The fix adds three test cases. One checks that a step computed with float32 coefficients passes,
and is flagged when only the float64 coefficients are accepted. Two check that a momentum fault and
a second-moment fault inside such a step are still caught.

## detector-eval: drift and baselines

Fresh clone of `56115b0` on the Windows T1000 workstation, enwik8 checked against the SHA-256 of
`v0.1.0`. `python examples/detector_eval.py runs` trained every run (`windows-t1000/logs/driver.log`;
none failed), then `analyze` wrote `evaluation.json` in the same clone. `docs/detector_evaluation.md` is
rendered from that JSON by `python examples/detector_eval.py report`. The report template changed after
`56115b0`; the code that computes results did not, so check this folder at `56115b0`.

| path | what |
|---|---|
| `windows-t1000/drift/<arch>_<scenario>_s0/` | 7 scenarios x 6 architectures, 10,000 steps, RunGuard in shadow mode: audit log (gzipped; all 42 verify and replay), per-step series (loss, gradient norm, LR, mixture share, noise), summary |
| `windows-t1000/faults/<arch>_s<seed>/` | seeds 100-105: a clean trunk and 7 continuations from the fork (clean, 3 corrupted-shard sizes, 3 LR multipliers); per-step series and summary |
| `windows-t1000/logs/` | each run's log, the driver's log and the analysis log |
| `evaluation.json` | every number in `docs/detector_evaluation.md` |

## detector-v2: the residual rules

Three stages, each from a fresh clone of its commit. `scripts/check_provenance.py results/detector-v2`
groups the files by the commit that produced them; at each commit, its own group must be OK:

| files | produced at | what changed after it |
|---|---|---|
| `tuning.json` | `f498f5e` | `a9763da` sets the tuned thresholds as `small_run()` defaults |
| `windows-t1000/corruption/` (60 runs) | `a9763da` | `804653e` fixes the analysis to replay logs at the shipped thresholds |
| `evaluation.json` | `804653e` | only the report template, after it |

Seven corruption runs were killed with their console on the first attempt
(`windows-t1000/corruption/logs/driver_interrupted.log`) and re-run from the start; nothing was
dropped.
