# Distributed restarts: failures that end in a supervisor restart

Source: commit `58f8ffe` (`examples/multigpu_faults.py`), run from fresh clones of it.
`python scripts/check_provenance.py results/distributed-restarts` checks every summary against
the source. CPU only, gloo; **no GPU and no NCCL here**, and one machine (no multi-node).

| folder | launcher | ranks | machine |
|---|---|---|---|
| `windows-gloo-spawn2/` | `--spawn 2` (the script restarts the ranks as torchrun `--max-restarts` would) | 2 | Windows 11, torch 2.6.0, i7-13700 |
| `windows-gloo-spawn4/` | `--spawn 4` | 4 | the same |
| `linux-wsl-gloo-torchrun4/` | `torchrun --standalone --nproc_per_node=4 --max-restarts=1` (worldsize: a second launch on 2 ranks with `--attempt 1`) | 4 | WSL2 Ubuntu on the same machine, torch 2.10.0+cpu, `OMP_NUM_THREADS=1` |

Every restart scenario injects its fault in the first attempt only. The restarted job continues
the same audit log and resumes through `resume_plan()`, `load_checkpoint()` and the strict
`restore()`. Its judge also requires that the audit log verify and replay, and that each rank's
losses after the restart repeat the first attempt's up to the fault: bit for bit, or within
1e-3 over the first 20 steps (RunGuard's own rollback-check rule).

| scenario | expected | spawn, 2 ranks | spawn, 4 ranks | torchrun, 4 ranks |
|---|---|---|---|---|
| clean, bitflip, gradient, recover, hung (the v0.1.0 scenarios) | as in the README | pass | pass | pass |
| dead | every survivor names the dead rank | pass | pass | **fail (harness)**: rank 0 named rank 3; rank 1 diagnosed later, after rank 0 had already exited, and named ranks 0, 2, 3 |
| **savekill**: rank 0 killed half-way through `torch.save` of `latest.pt` (overwriting the step-150 file) at step 200 | `torch.load` of the file fails; step 200 (never hashed) is no candidate; the pre-flight rejects step 150 ("changed since saved"); the plan falls back to step 100; complete restore; step 300 with identical weights | pass (repeat exact over 100 steps) | pass (repeat close, 8.6e-8) | pass |
| **stepkill**: rank W-1 killed inside `optimizer.step()` after AdamW updated 18 of 37 tensors | restart; resume from step 100; as above | pass | pass | pass |
| **partialstep**: the same half step raises on rank W-1 and the loop swallows it | a restart naming W-1 on every rank, then exit 75, restart, the restart plan honoured | **fail**: see finding 1 | pass | pass |
| **timeout**: rank W-1 hangs; PG timeout 20 s, RunGuard stall timeout 80 s | every survivor's failure report names W-1; exit 75; resume | **fail**: see finding 2 | **fail** | **fail** |
| **hangrestart**: the same hang; stall timeout 15 s, PG timeout 120 s | every survivor's stall report names W-1 before the PG timeout; exit 75; resume | pass (18.2 s) | pass (18.0 s) | pass |
| **worldsize**: a 4-rank (or 2-rank) checkpoint restored on half as many ranks | `RestoreError` naming the world size on every rank, before loading; state untouched; nothing left to resume from | pass (2 to 1) | pass (4 to 2) | pass (4 to 2) |

## Findings

1. **A failed optimizer step swallowed on one rank passes the integrity checks.** The half-applied
   update in `partialstep` was caught only by the replica check, 30 steps later (step 150). The
   between-step check compares a step with the state recorded after the step before it, and a
   step whose `optimizer.step()` raised records none, so the check of step 121 is skipped. After
   the restart, RunGuard's rollback check compares against the original run up to the detection
   step, which includes the 29 corrupted steps. With 2 ranks the restored run is bit-exact, so the
   check follows it past step 120 and reports `mismatch`, blaming the restore ("state that acts
   later was not restored"). The harness shows the restore was exact up to the fault. With 4 ranks
   the run is only close, the check stops at 20 steps, and it passes.
2. **After a process-group timeout, the failure report blames the wrong party.** In `timeout`
   (gloo), every survivor's collective raised after 20 s and `record_failure()` reported 2.5 s
   later: *"every rank is alive and none is blocked in communication: the error was raised by
   this rank's own code"*, with no suspects. By then the reporting rank is no longer inside the
   collective, so the "alive but not in the collective" rule cannot name the hung rank. The
   restart and resume still worked. With RunGuard's stall timeout below the PG timeout
   (`hangrestart`), the hung rank is named every time.
3. **After a hard kill, RunGuard's own rollback check has no reference** (`stepkill`:
   `no_reference`). Telemetry is flushed every 100 steps, so the losses since the last flush died
   with the process. The harness's comparison was exact (2 ranks) or close (4 ranks).
4. **With more than 2 ranks, a restore in a new process is not bit-exact** (worst relative
   difference 8.6e-8 in the first 20 steps). This is PyTorch, not RunGuard. The restarted
   process's first DDP step all-reduces with DDP's initial bucket layout, before DDP rebuilds its
   buckets, and with more than 2 ranks the summation order changes the last bits. A pure-PyTorch
   repro gives the same first differing steps (104, 106, 124). One zero-loss backward on a dummy
   batch before the first real step makes it bitwise identical on all 4 ranks.
5. **Environment hazards met on the way (torch 2.10, Linux, CPU):**
   - With more than one OpenMP thread per rank, the all-reduced gradients were identical on
     every rank, but after one AdamW step `wte.weight` differed between ranks. RunGuard's
     replica check flagged it at step 0, correctly. The runs here use one thread per rank.
   - A torchrun-restarted gloo attempt failed to connect, because it read the dead attempt's
     peer addresses from torchrun's store. It happens without RunGuard too. The example gives
     each attempt its own store prefix.

Audit logs that record a host name are left out (`OMITTED.txt` in each folder). Every one was
verified and replayed by its judge before being removed.
