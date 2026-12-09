# Reproducing the published results

Every number in the README and `docs/` comes from `results/`. Every file
there was produced from a **fresh clone** of the tagged source, on two
machines, by the commands below. This page covers:
- how to run those commands yourself;
- how to compare your numbers with the published ones;
- how to check that the published files came from this code.

## What was run, and where

| machine | OS | GPUs | stages | from |
|---|---|---|---|---|
| workstation | Windows 11, Python 3.11, torch 2.6.0+cu124 | 1 × NVIDIA T1000 (8 GB, Turing) | overhead, tests, integrity (CPU, CUDA), sampling, continuity (CPU, CUDA), distributed (gloo, 2 ranks on one GPU), GPU demo, false-alarm study | fresh clone of `dc1de2b`; continuity, distributed and demo re-run from a fresh clone of `4673a50` (below) |
| rented cloud instance | Linux (Ubuntu 24.04), Python 3.12, torch 2.11.0+cu128, NCCL 2.28.9, DeepSpeed 0.20.2 | 2 × NVIDIA RTX PRO 4000 Blackwell (24 GB), connected over PCIe (no NVLink) | tests, NCCL (spawn and torchrun), DeepSpeed ZeRO 0/1/2 (CPU and 2 GPUs), distributed (gloo), integrity and continuity on CUDA, overhead | fresh clone of `dc1de2b` |

Each result file records the following in its `provenance` block:
- the commit and git tree ids;
- whether the checkout was modified;
- a hash of every source file;
- Python, torch, CUDA, cuDNN and GPU versions, plus the driver;
- the full command line.

`results/README.md` lists every file with the machine that produced it.

**Tag `v0.1.0` and commit `dc1de2b`.** The results were produced at
`dc1de2b`. The tag adds:
- one test data file that `.gitignore` had hidden (`a5cbbcd`, see below);
- changes to `scripts/` (`4673a50` and `92d12f8`, see below);
- the results and the documentation.

`git diff --stat dc1de2b v0.1.0 -- src examples pyproject.toml` is empty: the
code that computes every number is byte-for-byte the code that produced it.

## Setup

```
git clone <repository> runguard && cd runguard
git checkout v0.1.0
python -m pip install -e ".[test,report]"     # pandas and pytest are in the test extra
python examples/get_corpus.py                 # enwik8, 36 MB download, SHA-256 checked
```

The corpus is the first 10⁸ bytes of an English Wikipedia dump (Matt Mahoney's
enwik8). The text models read its first 40,000,000 bytes. Their SHA-256 is
`dbfcd76b5b479957414650c12340899b9e557f882ba1a4c9407b96b7be0afb0c`, and every
result that used them records it.

Extra steps for the distributed and DeepSpeed stages (Linux):

- **DeepSpeed.** `pip install deepspeed` (the results used 0.20.2). The CPU stage builds
  DeepSpeed's CPU Adam extension on first use, which needs a C++ compiler. Set
  `TORCH_EXTENSIONS_DIR` to a private directory if other jobs share the machine.
- **Blackwell GPUs** need a torch build for CUDA 12.8 or newer
  (`pip install torch --index-url https://download.pytorch.org/whl/cu128`).

## Running

```
python scripts/reproduce.py --out runs/repro        # every stage this machine can run
python scripts/reproduce.py --out runs/repro --only tests,integrity_cpu,continuity_cpu
```

A stage that needs missing hardware or a missing package is skipped and
reported as skipped. Run `overhead` first and alone: it measures time.
Each stage writes the following under `--out`:
- its results;
- its log, as `logs/<stage>.log`;
- `manifest/<stage>.json`, holding the command, exit status, duration and provenance.

| stage | what | time (T1000 workstation) | time (2 × Blackwell) |
|---|---|---|---|
| `overhead` | `examples/overhead.py`, 2 models × 4 conditions × 8 blocks | 7 min | 1 min |
| `tests` | the pytest suite | 1.5 min | 1.2 min |
| `integrity_cpu`, `integrity_cuda` | `examples/validate_integrity.py`: 26 / 32 optimizer configurations (CPU / CUDA), each with 200 clean steps and 9 injected faults | 17 min (CPU), 7.6 min (CUDA) | 2.3 min (CUDA) |
| `sampling` | `examples/sampling_detection.py` | 37 min | – |
| `continuity_cpu`, `continuity_cuda` | `examples/continuity_check.py`: crash, restore, compare with an uninterrupted run, 6 variants | 4.0 min (CPU), 5.3 min (CUDA) | 1.4 min (CUDA) |
| `demo` | `examples/demo_gpt.py`: a GPT run with a loss spike, a divergence and a corrupted optimizer state | 6.3 min | – |
| `distributed` | `examples/multigpu_faults.py`, 2 ranks, gloo, 6 scenarios | 4.2 min | 1.1 min |
| `nccl` | the same over NCCL on 2 GPUs | – | 1.4 min |
| `deepspeed`, `deepspeed_cuda` | `examples/deepspeed_check.py`, ZeRO 0 / 1 / 2, clean and corrupted, 2 ranks | – | 1.2 min / 0.8 min |
| `fa` | `examples/false_alarms.py`, 6 architectures × 3 seeds × 20,000 steps, then `examples/fa_summary.py` | 3.4 h (6 CPU runs in parallel beside one CUDA run) | – |

**The NCCL scenarios under torchrun.** The `nccl` stage starts its two ranks
with `torch.multiprocessing.spawn`. On the Linux machine, the six scenarios were
also launched the way a cluster job starts them: one `torchrun` per scenario,
then the same pass/fail judge.

```
for sc in clean bitflip gradient recover dead hung; do
  timeout 600 torchrun --standalone --nproc_per_node=2 examples/multigpu_faults.py \
      --backend nccl --device cuda --scenario $sc --out runs/repro/nccl_torchrun
done
python -c "import sys; sys.path.insert(0, 'examples'); from multigpu_faults import judge; \
  [print(sc, *judge(sc, f'runs/repro/nccl_torchrun/{sc}', 2)) for sc in \
   ('clean', 'bitflip', 'gradient', 'recover', 'dead', 'hung')]"
```

In the `dead` and `hung` scenarios the job is meant to fail: one rank is
killed or stopped. torchrun's own exit status there reflects that, and the
judge reads what the surviving rank reported.

## Comparing with the published results

```
python scripts/reproduce.py --summary runs/repro                 # SUMMARY.md: the tables
python scripts/reproduce.py --compare runs/repro results/v0.1.0/<machine>
```

`--compare` lists the key metrics of both runs side by side. These include:
- pass / fail per scenario;
- false violations;
- detection counts;
- rollback verdicts;
- alarm and incident counts;
- overhead medians.

**What should match exactly.** Pass/fail, false violations (0), the detection
matrix, continuity verdicts, the DeepSpeed and multi-process scenarios, and the
false-alarm counts of the CPU runs on the same platform. CPU runs are bitwise
deterministic for a given machine, library build and thread count.

**What may differ.** Timings, and anything downstream of GPU kernels:
- CUDA false-alarm runs;
- the demo's loss values;
- `close` rather than `exact` rollback verdicts on GPU, where kernels are not
  bitwise deterministic.

## Checking where a result came from

Check each release's results at that release's tag:

```
git checkout v0.1.0 && python scripts/check_provenance.py results/v0.1.0
git checkout v0.1.1 && python scripts/check_provenance.py results/v0.1.1
```

A release's results were produced by that release's code. A later commit that changes `src/`
(the v0.1.1 fix, or anything on `master` since) correctly reports them as **BAD**, so do not check
all of `results/` at once.

The checker groups every result file by the commit and source hash it records, then
compares each group with your checkout:
- **identical source**: the hash of every source file matches;
- **same source hash**: a record without git state (see below) whose source hash is
  that of your checkout or of a clean checkout accepted above;
- **same code**: produced from an unmodified checkout of a commit whose `src/`,
  `examples/` and `pyproject.toml` trees are identical to yours (the trees
  that differ are listed);
- **BAD**: anything else.

On `v0.1.0`:
- the files produced at `dc1de2b` report *same code*, differing only in `scripts` and
  `tests`;
- those produced at `4673a50` report *same code*, differing only in `scripts`;
- six Windows files without git state report *same source hash as the clean checkout
  of `dc1de2b`*, and are listed.

## What the fresh clones caught

The first fresh-clone run failed two tests on both machines. They were run
from a clean `git clone`, not from the development directory.
- **The cause.** The `data/` rule in `.gitignore`, meant for the downloaded
  corpus, also matched `tests/data/`. The stored detector reference
  (`tests/data/spikewatch_batch_reference.npz`) had therefore never been
  committed.
- **The fix.** Commit `a5cbbcd` anchors the rule (`/data/`) and adds the file.
- **The result.** A fresh clone of it passes the suite on both machines
  (`results/v0.1.0/*/tests_fix/`).

That commit changes nothing under `src/`, `examples/` or `scripts/`. On the Linux machine a second
test also failed at first, because `pandas` (in the `test` extra) had not been installed.

**Fused Adam on PyTorch ≥ 2.10.** On the Linux machine (torch 2.11), 7 of the 32 CUDA integrity
configurations raised false violations on clean steps: every `fused=True` Adam or AdamW with
float32 optimizer state. PyTorch's fused kernel now computes with float32 betas, and
`1 − float32(0.999)` differs from `1 − 0.999` by 1.29 × 10⁻⁵ relative, above the 10⁻⁵ in-step
tolerance. The same configurations are clean on torch 2.6. This is a known issue of `v0.1.0`; the
fix and its validation on both machines are tag `v0.1.1` (`results/v0.1.1/`).

**Machine paths in the audit logs.** At `dc1de2b`, `reproduce.py` passed absolute output paths,
so each audit log recorded its checkpoint files under the user's home directory. The logs are
hash-chained, so the paths cannot be removed without breaking `runguard verify`. `4673a50`
passes paths relative to the checkout instead. On the Windows machine, the four stages whose logs
had such paths (continuity on CPU and CUDA, distributed, demo) were re-run from a fresh clone of
`4673a50`, and only those runs are published. The Linux logs record `/root/...` paths, which say
nothing about anyone, and are published as produced.

**Lost git state.** Six Windows files record no commit (`results/README.md` lists
them). They were written after the terminal that started the stage had closed. On
Windows a process whose stdin handle is no longer valid cannot start another process,
so `git` could not run; training was unaffected. Their source hash matches the clean
`dc1de2b` checkout exactly. `92d12f8` makes `reproduce.py` start every child with
stdin closed, and teaches `check_provenance.py` the source-hash rule.

**Times.** The Windows times were measured with the false-alarm study running alongside, so they
are upper bounds.
