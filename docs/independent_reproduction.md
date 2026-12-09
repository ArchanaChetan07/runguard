# Independent reproduction: fault detection and recovery

This guide is for an engineer who has not worked on RunGuard and reproduces its central claims
alone, from a clean clone. It takes **5 to 15 minutes on a CPU-only machine**, plus
**2 to 7 minutes** for the optional GPU scenario. No step needs the author's help. If one does,
that is a finding: report it.

## What you are testing

| # | Claim | Scenario |
|---|---|---|
| C1 | A crash followed by a restore from a RunGuard checkpoint, in a new process, continues **bit for bit** like a run that never crashed | `continuity_cpu`, variant `full` |
| C2 | Leaving out one piece of training state (RNG, data position, LR scheduler) is **detected after the restore**, not silently accepted | `continuity_cpu`, the other variants |
| C3 | A flipped bit in one rank's optimizer state is detected, classified as corruption, and the **faulty rank is named** | `distributed`, `bitflip` |
| C4 | A gradient corrupted on one rank after the all-reduce is detected as a **replica inconsistency** | `distributed`, `gradient` |
| C5 | A killed rank and a hung rank are **told apart**, and the culprit is named | `distributed`, `dead`, `hung` |
| C6 | After corruption, the run is **restored from a verified checkpoint** and continues correctly | `distributed`, `recover` |
| C7 | Every decision is in a **hash-chained log** that detects edits, and **replaying** the logged inputs reproduces every decision | your own logs, steps 5 and 6 |
| C8 *(GPU)* | On a real GPT run, a loss spike is left alone, a divergence is rolled back, and a corrupted optimizer state leads to a restart | `demo` |

## Requirements

- Python 3.10 or newer, and PyTorch 2.1 or newer (CPU builds work).
- Linux, macOS or Windows. The `distributed` stage runs two local processes over gloo.
- About 2 GB of free disk space.
- **For C8 only:** one NVIDIA GPU with CUDA, and a 36 MB download (enwik8, checked by SHA-256).

## Steps

**1. Clone the release and install it in a fresh environment.**

```
git clone https://github.com/ArchanaChetan07/runguard runguard
cd runguard
git checkout v0.1.1
python -m venv .venv
```

Activate the environment: `source .venv/bin/activate` on Linux / macOS, `.venv\Scripts\activate`
on Windows. Then install the package with its test and report extras:

```
python -m pip install -e ".[test,report]"
```

If `pip` installs a CUDA build of PyTorch you do not need, install the CPU build first, from
https://pytorch.org.

**2. Check that you have the released source.**

```
python scripts/check_provenance.py results/v0.1.1
```

Expected: `all results were produced by the code in this checkout`.

**3. Run the CPU scenarios** (5 to 15 minutes):

```
python scripts/reproduce.py --out runs/kit --only tests,continuity_cpu,distributed
```

Each stage prints a line such as `[continuity_cpu] ok in 74 s`, and the run ends with
`done: 3 stages, failed: none`. Each stage writes its outputs under `runs/kit/`, its log to
`runs/kit/logs/<stage>.log`, and its record to `runs/kit/manifest/<stage>.json`.

**4. *(Optional, GPU)* Run the GPT demo** (2 to 7 minutes on a small GPU):

```
python examples/get_corpus.py
python scripts/reproduce.py --out runs/kit --only demo
```

**5. Check the outcomes** against the table under [Expected results](#expected-results). The
release's own comparison tool lines them up with the published run:

```
python scripts/reproduce.py --summary runs/kit
python scripts/reproduce.py --compare runs/kit results/v0.1.0/windows-t1000
```

The published continuity, distributed and demo results were produced by `v0.1.0`. Those
code paths are the same in `v0.1.1`, whose only change accepts fused Adam on PyTorch ≥ 2.10.
Metrics from stages you did not run appear on one side only; that is expected.

**6. Audit one of your own logs, and try to tamper with it.** Use the log of the `recover`
scenario.

```
runguard verify runs/kit/distributed/recover/runguard.jsonl
runguard replay runs/kit/distributed/recover/runguard.jsonl
runguard report runs/kit/distributed/recover/runguard.jsonl
```

Expected:
- `verify` prints `OK: … records, hash chain intact`.
- `replay` prints `OK: … logged decisions reproduced`.
- `report` writes `runguard.report.md` next to the log. Read it: it should explain the
  corruption, the named rank, the restore and the rollback check.

Now change one word of the `restart` decision in a copy of the log, and check that verification
fails:

```
python -c "import sys; t = open(sys.argv[1], encoding='utf-8').read(); open('tampered.jsonl', 'w', encoding='utf-8').write(t.replace('restart', 'RESTART', 1))" runs/kit/distributed/recover/runguard.jsonl
runguard verify tampered.jsonl
```

Expected: `BROKEN: line … content does not match its hash (edited)`, with exit status 1. Try any
other edit you like: delete a line, swap two lines, change a loss value.

## Expected results

These outcomes are deterministic on CPU. They should match the published run exactly.

| Scenario | Expected outcome | Claim |
|---|---|---|
| `tests` | `pytest`: 72 passed, 1 skipped (it needs a sibling spikewatch checkout) | — |
| `continuity_cpu.full` | weights identical, rollback check `exact`, no component missing | C1 |
| `continuity_cpu.no_rng` | not identical; rollback check `mismatch`; the restore reports `rng: NOT SAVED` | C2 |
| `continuity_cpu.no_data` | not identical; rollback check `mismatch` | C2 |
| `continuity_cpu.no_scheduler` | not identical; rollback check `mismatch`; the restore reports the scheduler as saved but not restored | C2 |
| `continuity_cpu.rng_before_data` | not identical; rollback check `mismatch` (the data was repositioned after the RNG, which shifts it) | C2 |
| `continuity_cpu.no_scaler` | identical; rollback check `exact`; the restore reports the scaler as saved but not restored. This is expected: the scaler's scale never changes in this short run, so omitting it has no effect, and the restore report still flags it | C2 |
| `distributed.clean` | PASS: no incident, both ranks agree | — |
| `distributed.bitflip` | PASS: `restart`, `optimizer_state_corruption`, suspect rank `[1]` | C3 |
| `distributed.gradient` | PASS: `restart`, `replica_inconsistency`, suspect rank `[1]` | C4 |
| `distributed.dead` | PASS: rank 1 "stopped responding" | C5 |
| `distributed.hung` | PASS: rank 1 "alive but not in the collective the others are blocked in", with its code location | C5 |
| `distributed.recover` | PASS: restart planned, checkpoint verified, restored, rollback check `exact` on both ranks | C6 |
| `demo` *(GPU)* | 3 incidents: step 1500 `recoverable_spike` → continue; about step 2201 `divergence` → rollback; step 3000 `optimizer_state_corruption` → restart. Both rollback checks `exact` or `close`; 17 of 17 checkpoints verified | C8 |

**What may differ, and is not a failure:**
- `tests` in the `--compare` output: the published `v0.1.0` Windows run recorded one failed
  test, a data file that `.gitignore` had kept out of the repository. It was fixed in `a5cbbcd`,
  and the passing re-run is in `results/v0.1.0/windows-t1000/tests_fix/`. `v0.1.1` should give
  72 passed, 1 skipped;
- run times;
- on a GPU, the demo's loss values in the low digits, and `close` instead of `exact`;
- on another operating system or PyTorch version, CPU loss values (the pass/fail outcomes
  above should still hold).

## What to report

Whatever the outcome, open an issue with the **Reproduction report** template, or send the same
information to the author. Include:

1. Your platform: OS, Python, PyTorch, CPU / GPU. `runs/kit/manifest/tests.json` records all of
   them.
2. The status of every stage: `python scripts/reproduce.py --summary runs/kit`.
3. The `--compare` output.
4. Step 6's verification output, including the tampered log.
5. Every place you had to do something this guide does not say, or where it was wrong or
   unclear. This is the most useful part of the report.
6. How long it took.

**Before attaching logs, read them.** The audit logs and manifests record your machine's host
name, paths under the repository and your package versions. Attach the summary and comparison
output, which hold none of that, unless you are happy to share the logs.

## If something fails

Do not fix the code. Report:
- the failing stage;
- the last 50 lines of `runs/kit/logs/<stage>.log`;
- what you tried.

A reproduction that fails with a clear report is as valuable as one that passes.
