# Distributed validation: what has been tested, and how

Every result here says what kind of test produced it. A mocked test is never reported as a
distributed recovery test.

| Kind | What it means |
|---|---|
| unit | one process, no process group |
| mocked TorchFT | one process; a fake `Manager` written from TorchFT's API (`tests/test_torchft_mock.py`) |
| real multi-process | separate OS processes with a real process group (gloo), on one machine |
| real multi-GPU | separate processes on separate GPUs (NCCL) |
| multi-node | processes on more than one machine |

## RunGuard alone

See the README ("Status") and `results/`: real multi-GPU on one node (2 GPUs, NCCL, v0.1.0),
real multi-process over gloo with 2 and 4 ranks. Supervisor restarts (real multi-process, gloo,
CPU, 2 and 4 ranks, `--spawn` and `torchrun --max-restarts`): a kill mid-save, a kill or failure
mid-step, a hang, a process-group timeout and another world size, with two open failures
(`results/distributed-restarts/README.md`); NCCL on 4 × A100 SXM4 with NVLink, the same scenarios,
before the two fixes they led to. Not tested: multi-node; the fixed code on GPUs.

## RunGuard + TorchFT (branch `torchft-ghcr`)

### Mocked TorchFT: `tests/test_torchft_mock.py`, 15 tests

Normal commits; a peer's veto; repeated failed commits without a false incident; corruption
between steps vetoed before the vote; shadow mode never vetoes; a verified heal; a tampered
heal refused; a heal from an unclean peer refused; a duplicated heal recorded once; a job-wide
halt and a halt asked by another group; a vote timeout; a restarted group waiting for a heal;
durable checkpoints with TorchFT state; importing the integration does not import TorchFT.

### Real multi-process: `examples/torchft_faults.py`

Setup (2026-12-14): WSL2 Ubuntu on Windows, CPU only, torch 2.10.0+cpu, `torchft-nightly
2026.12.11`, an in-process `LighthouseServer`, two replica groups as separate processes with one
worker each, `ProcessGroupGloo`, `torchft.ddp.DistributedDataParallel`, AdamW, HTTP heal transport
(`weights_only=True`), async quorum, RunGuard in enforce mode with one audit log per group.

| Scenario | What happened | Audit logs |
|---|---|---|
| normal | TorchFT's initial sync healed group 1 from group 0 (verified, against group 0's initial manifest); 40 of 40 steps committed on both; final weights bit-identical (SHA-256 of all parameters) | both verify and replay |
| veto | group 1's weights corrupted between steps 20 and 21: group 1's pre-commit check failed, the veto went through TorchFT's allreduce, step 21 committed on neither group; RunGuard decided `restart`; group 1 halted (exit_on_restart off); group 0 trained on alone to step 39 | both verify and replay |
| heal | the same corruption with exit_on_restart on: group 1 exited with code 75, was started again by the runner (as a supervisor would), waited in RECOVERY_REQUESTED without committing, was healed by TorchFT from group 0, RunGuard verified the heal (manifest, payload SHA-256, fingerprint) and the heal resolved the restart incident; both groups then trained to step 60 with bit-identical weights. Repeated: identical result in each of 2 runs | both verify and replay |
| stop | the same corruption without a durable checkpoint: enforce mode decided `stop` (job-wide); both groups halted at TorchFT step 20, neither committed past it | both verify and replay |
| divergence | group 0 asked for a job-wide rollback (forced): both groups halted at step 25 with identical weights | both verify and replay |

Found on the way, and handled:
- **Initial sync before any manifest.** TorchFT heals non-primary groups at step 0, before any
  committed step; RunGuard first refused that heal (no manifest). Each group now publishes the
  fingerprint of its initial state.
- **A restarted replica can form a quorum of its own.** With the lighthouse's
  `min_replicas=1`, the restarted group formed its own quorum at step 0 while the other group
  went on: a split, so no heal. RunGuard's RECOVERY_REQUESTED state refused every commit (40 in
  a row), so the group never trained on its fresh weights. Configure `min_replicas` so that a
  lone restarted group cannot form a quorum (2 for two groups).

Not tested: real multi-GPU (NCCL) with TorchFT, multi-node, more than one worker per replica
group, FSDP/HSDP, AMP, LocalSGD/DiLoCo, a failure during a heal transfer, a lighthouse failure.
