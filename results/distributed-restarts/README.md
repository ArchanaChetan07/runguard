# Distributed restarts: failures that end in a supervisor restart

Every restart scenario injects its fault in the first attempt only. The restarted job continues
the same audit log and resumes through `resume_plan()`, `load_checkpoint()` and the strict
`restore()`. Its judge also requires that the audit log verify and replay, and that each rank's
losses after the restart repeat the first attempt's up to the fault: bit for bit, or within 1e-3
over the first 20 steps (RunGuard's own rollback-check rule).

Every file was produced from a fresh clone of the commit it records. Check a folder against its
commit, for example `git worktree add --detach ../rg-d3b8150 d3b8150` and then, in that tree,
`python scripts/check_provenance.py <this repo>/results/distributed-restarts/after-fixes`.

| folder | commit | what |
|---|---|---|
| `windows-gloo-spawn2/`, `windows-gloo-spawn4/`, `linux-wsl-gloo-torchrun4/` | `58f8ffe` | **before the fixes**: gloo on CPU; 2 RunGuard failures found (below) |
| `gpu-4xa100-nvlink/` | `97fdb26` (same `src/` and `examples/` as `58f8ffe`) | **before the fixes**: NCCL on 4 × A100 SXM4 with NVLink, all scenarios with `--spawn`, and the PG timeout under each `TORCH_NCCL_ASYNC_ERROR_HANDLING` |
| `after-fixes/` | `d3b8150`; torchrun `dead` and `hung` at `0e16544` | **after the fixes**: gloo on CPU, the same three setups |

Machines:
- Windows 11, torch 2.6.0, i7-13700. Runs use `--spawn 2` or `--spawn 4`; the script restarts
  the ranks as torchrun `--max-restarts` would.
- WSL2 Ubuntu on the same PC, torch 2.10.0+cpu, `OMP_NUM_THREADS=1`. Runs use
  `torchrun --standalone --nproc_per_node=4 --max-restarts=1`; worldsize is a second launch on 2
  ranks with `--attempt 1`.
- A rented 4 × A100-SXM4-40GB node, all four GPUs connected by 12-link NVLink (`env/topo.txt`),
  AMD EPYC 7532, torch 2.11.0+cu130, NCCL 2.28.9.

## Results

| scenario | expected | before: spawn 2 / spawn 4 / torchrun 4 (CPU) | before: NCCL, 4 × A100 | after: spawn 2 / spawn 4 / torchrun 4 (CPU) |
|---|---|---|---|---|
| clean, bitflip, gradient, recover, hung (the v0.1.0 scenarios) | as in the README | pass / pass / pass | pass | pass / pass / pass |
| dead | every survivor names the dead rank | pass / pass / **fail (harness)** | pass | pass / pass / pass |
| **savekill**: rank 0 killed half-way through `torch.save` of `latest.pt` (overwriting the step-150 file) at step 200 | `torch.load` of the file fails; step 200 (never hashed) is no candidate; the pre-flight rejects step 150 ("changed since saved"); the plan falls back to step 100; complete restore; step 300 with identical weights | pass / pass / pass | pass (killed: exit -9) | pass / pass / pass |
| **stepkill**: rank W-1 killed inside `optimizer.step()` after AdamW updated 18 of 37 tensors | restart; resume from step 100; as above | pass / pass / pass | pass | pass / pass / pass |
| **partialstep**: the same half step raises on rank W-1 and the loop swallows it | a restart naming W-1 on every rank, exit 75, restart, the restart plan honoured | **fail** / pass\* / pass\* | pass\* | pass / pass / pass, **caught at step 121** |
| **timeout**: rank W-1 hangs; PG timeout 20 s, RunGuard stall timeout 80 s | every survivor that reports names W-1; exit 75; resume | **fail** / **fail** / **fail** | pass with the default handling and with 1 and 3 (the NCCL watchdog takes the process down, exit -6, nothing is reported); **fail** with 2 | pass / pass / pass |
| **hangrestart**: the same hang; stall timeout 15 s, PG timeout 120 s | every survivor's stall report names W-1 before the PG timeout; exit 75; resume | pass / pass / pass | pass (18.5 s) | pass\*\* / pass / pass |
| **worldsize**: a checkpoint restored on half as many ranks | `RestoreError` naming the world size on every rank, before loading; state untouched; nothing left to resume from | pass / pass / pass | pass | pass / pass / pass |

\* Detected only at step 150, by the replica check, 30 steps late. These runs passed only
because the scenario's judge accepted any step up to 150 (finding 1).

\*\* The first run failed: rank 0 of the restarted attempt raised `RuntimeError: bad allocation`
(host memory, with other jobs running on the PC), and its own report named it. The rerun, in
`after-fixes/windows-gloo-spawn2/rerun-hangrestart/`, passed.

## What was wrong, and the fixes (`d3b8150`)

1. **A failed optimizer step swallowed on one rank passed the integrity checks.** A step whose
   `optimizer.step()` raised records no state. The next between-step check had nothing to
   compare with and was skipped. Only the replica check caught the half-applied update, 30 steps
   later.
   - Then the rollback check went wrong too. It compared against the original run up to the
     detection step, which included the corrupted steps.
   - With 2 ranks the restored run is bit-exact, so the check followed it past step 120 and
     reported `mismatch`, blaming the restore. The restore was in fact exact.
   - *Fix:* the between-step check now compares with the state after the last step that
     completed, so the update is caught at the next step (121). For a fault found late, the
     rollback check's reference ends at the incident's last known-good step
     (`policy.trusted_until`).
2. **After a process-group timeout the report named nobody**, and blamed the reporting rank's
   own code. By then no survivor was inside the collective:
   - gloo raises;
   - under NCCL with `TORCH_NCCL_ASYNC_ERROR_HANDLING=2`, the watchdog aborts the communicator,
     and at 80 s the stall report said "the whole job is stalled outside communication".

   *Fix:* each rank's heartbeat records that it waited in communication (2 heartbeats in a row)
   since its last step, and the diagnosis counts that as waiting. The hung rank is named. The
   NCCL mode-2 case has not been re-run on a GPU since the fix.
3. **Harness:**
   - Survivors of `dead` slept inside the liveness callback, which runs in the heartbeat thread,
     so they stopped beating. They also left before a slower survivor, whose error came 7.5 s
     later, had finished its own diagnosis.
   - Under torchrun the attempt number and the store prefix came from
     `TORCHELASTIC_RESTART_COUNT`, which only the agent whose worker failed increments.
   - A restarted attempt raised `ImportError` while NCCL dumped debug information.

   All three are fixed in the example. `liveness.py` now says that `on_report` must not block.

## Still open, or not RunGuard

- **After a hard kill, RunGuard's own rollback check has no reference** (`stepkill`:
  `no_reference`). Telemetry is flushed every 100 steps (`heartbeat_every`), so the losses since
  the last flush die with the process. The harness's comparison is exact (2 ranks) or close (4).
- **With more than 2 ranks, a restore in a new process is not bit-exact** (8.6e-8 relative in the
  first 20 steps). This is PyTorch. The restarted process's first DDP step all-reduces with DDP's
  initial bucket layout, and with more than 2 ranks the summation order changes the last bits.
  A pure-PyTorch repro gives the same first differing steps; one zero-loss backward on a dummy
  batch before the first real step makes it bitwise identical.
- **torch 2.10, Linux, CPU:** with more than one OpenMP thread per rank, DDP replicas differed
  after one AdamW step from identical all-reduced gradients. RunGuard's replica check flagged it
  at step 0, correctly. These runs use one thread per rank.
- **Not run:**
  - The fixed code (`d3b8150`) was not re-run on the GPU node, which became unreachable during
    that run.
  - The torchrun runs on the GPU node (4 GPUs, and 2 simulated nodes of 2 GPUs, NCCL forced onto
    its socket transport) used intermediate commits, and their files were not retrieved. They are
    not published. What they showed: every scenario passed under torchrun on 4 GPUs (`d8ea640`).
    The simulated 2-node runs passed `clean`, `recover` and `hangrestart`; a single killed process
    broke the two-agent restart, which the attempt-number fix in `d3b8150` addresses.
  - Real multi-node (two machines) has not been run.

Audit logs that record a host name are left out (`OMITTED.txt` in each folder). Every one was
verified and replayed by its judge before being removed.
