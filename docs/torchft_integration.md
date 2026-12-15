# RunGuard with TorchFT

`runguard.integrations.torchft` runs RunGuard alongside [TorchFT](https://github.com/meta-pytorch/torchft)
(BSD-3-Clause, Meta Platforms and contributors), which keeps data-parallel training going while replica
groups fail and rejoin. It is optional and Linux-only: TorchFT publishes no other wheels. Importing it does
not import TorchFT, so `import runguard` keeps working everywhere.

**What it is not.** It does not make the job an autonomous fault-recovery system. TorchFT heals a
replica group by copying a healthy peer's *current* state, in memory. RunGuard checks that copy, and every
commit, and decides when a group must leave or when every group must stop. It cannot:

- **roll the job back** (see [Peer healing is not rollback](#peer-healing-is-not-rollback));
- **repair a failed collective:** a failed NCCL or gloo collective is TorchFT's to abort and rebuild; RunGuard
  records it;
- **prevent a quorum split:** it checks the configuration and refuses to commit on a split, but the
  lighthouse decides the quorum ([Quorum configuration](#quorum-configuration)).

Validation, and what has not been tested: [`distributed_validation.md`](distributed_validation.md).

## Modes

| Mode | What runs |
|---|---|
| A | RunGuard alone (`RunGuard(...)`), unchanged |
| B | TorchFT alone |
| C | both, opt-in: a `TorchFTGuard` around a RunGuard and a TorchFT `Manager`, one per replica group |

In mode C, what RunGuard *does* follows its own mode. In shadow mode it checks, records and recommends,
and never vetoes, exits or halts. In enforce mode it acts as below.

## Install

```
pip install "runguard-train[torchft]"     # Linux; pins torchft-nightly 2026.12.11, the version tested
```

`torchft 0.3.1` (the latest release) fails at import with `opentelemetry-sdk >= 1.46`. Its HTTP heal
transport also unpickles with `weights_only=False`. Run it only on a trusted network, or use the nightly.

## A training loop

```python
from runguard import Config, RunGuard
from runguard.integrations.torchft import TorchFTConfig, TorchFTGuard, TorchFTHalt

manager = torchft.Manager(pg=torchft.ProcessGroupGloo(), load_state_dict=None, state_dict=None,
                          min_replica_size=2, replica_id=f"g{group}", ...)
model = torchft.ddp.DistributedDataParallel(manager, net)
opt = torch.optim.AdamW(net.parameters())                  # the inner optimizer: not torchft.Optimizer
guard = RunGuard(net, opt, Config.default(mode="enforce"), audit_path=f"audit/g{group}.jsonl",
                 replica_check=False, skipped_step_is_overflow=False)
ft = TorchFTGuard(guard, manager, opt, TorchFTConfig(group_id=f"g{group}", replica_groups=4,
                  lighthouse_min_replicas=3, exit_on_restart=True), model=net, scheduler=sched)
try:
    for x, y in data:
        ft.zero_grad()                     # start_quorum(), then the inner zero_grad
        loss = loss_fn(model(x), y)
        loss.backward()
        if ft.step():                      # the optimizer transaction; True if it committed
            sched.step()                   # schedulers step on committed steps only
        ft.after_step(loss)                # checks + decision; may exit (75) or raise TorchFTHalt
except TorchFTHalt as h:
    ...                                    # an operator decides; see h.reason, h.decision
```

- Build the RunGuard on the **inner** optimizer, with `replica_check=False` and
  `skipped_step_is_overflow=False`. `TorchFTGuard` refuses anything else.
- Act on `TorchFTHalt`, not on `decision.halt`: a job-wide halt takes effect one step later, on every group
  together.
- `TorchFTGuard` registers model, optimizer, scheduler and RunGuard's manifest with the Manager under one key
  (`runguard_state`). Do not register them yourself.
- Use a stable `group_id` (for example the replica-group index), not the Manager's `replica_id`: TorchFT
  appends a fresh uuid to that on every start.

## Each step is a transaction

1. **Before the update.** RunGuard checks that the parameters and optimizer state are exactly what the last
   committed step left, and that the averaged gradients are finite. A check that raises counts as failed.
2. **The verdict goes to every group** through the Manager's own allreduce, as a [veto, halt] flag pair. All
   groups veto together, or none does.
3. **A veto** calls `Manager.report_error()` before the vote, and TorchFT's vote discards the step. TorchFT
   has no other way to discard a step, and none to undo one.
4. **`should_commit()`.** The inner optimizer steps only if it returns True.
5. **After the update** (`after_step`): the in-step checks and the sampled recomputation of the update.
   A fault found here cannot un-commit the step. If it is this replica's own fault (`restart`), the group
   leaves and is healed from a peer, with `exit_on_restart=True`; otherwise it halts for an operator. If
   it is every replica's (`rollback`, `stop`), every group halts.

## Recovery states

`HEALTHY → SUSPECTED → INCIDENT_CONFIRMED → RECOVERY_REQUESTED → RECOVERING → VERIFYING → RESUMED → HEALTHY`,
plus `FAILED` and `MANUAL_INTERVENTION` (a halt; terminal in that process). The allowed transitions are in
`events.TRANSITIONS`. Any other transition fails closed, to `MANUAL_INTERVENTION`. Each transition and
event is a hash-chained record in the group's audit log. The report has a TorchFT section.

## Heals: what is checked, and what is not restored

The source sends its state together with a manifest: the sums of every parameter and optimizer-state
tensor recorded after its last committed step, whether that step passed RunGuard's checks, and a SHA-256
of the exact payload. The receiving group then checks, before it commits on the state:

- the peer's step passed RunGuard's checks;
- the payload received is bit for bit the payload sent;
- the state loaded matches the peer's fingerprint;
- the scheduler matches.

If any check fails, it refuses the heal (`report_error`) and waits to be healed again. It never commits on
its own state while waiting.

A verified heal still does not reproduce the run that would have happened without the failure. Each heal
record (`trajectory`) and the report say so:

- the replica's own updates since its last committed step are discarded;
- **RNG state is not transferred** (it is per replica): random numbers from here differ;
- **the data-loader position is not transferred** (also per replica, and TorchFT's `DistributedSampler`
  drops batches on rejoin): the batches differ;
- no rollback check follows, because there is no reference run to compare against.

## Peer healing is not rollback

| | Peer healing (TorchFT) | Job-wide rollback (durable checkpoint) |
|---|---|---|
| fixes | one group whose own state is bad (`restart`) | a state every group shares (`rollback`: divergence, a bad learning rate everywhere) |
| source | a healthy peer's current state, in memory | a checkpoint on disk, saved earlier |
| needs | at least one healthy group at the newest step | a complete, hashed durable checkpoint (enforce mode refuses anything less) |
| who | automatic: TorchFT, verified by RunGuard | an operator: every group stops together (`TorchFTHalt`) |

Healing cannot undo a divergence: every group holds the same diverged trajectory, and a group restored to
an older step is behind, so TorchFT heals it straight back to the newest state. To roll back:

1. Every group halts at the same committed step. RunGuard coordinates this; the deciding group's
   `TorchFTHalt.decision.rollback_to` names the checkpoint.
2. Stop the job, every group.
3. In every group, start a fresh process on its own audit log. Load the **same** checkpoint:
   `guard.load_checkpoint()` and the strict `guard.restore()`.
4. Call `ft.restore_manager(payload)` so that TorchFT's step and batches committed match the checkpoint.
5. Restart training.

Save durable checkpoints with `ft.capture(path, data_state=...)` after a committed step: it stores
TorchFT's own state and refuses an uncommitted step. Then `torch.save` the payload and call
`guard.checkpoint_saved(path)`. In enforce mode, a `restart` also needs one: with no complete, hashed
checkpoint to fall back on, the decision is `stop`.

## Quorum configuration

TorchFT forms a quorum from at least the lighthouse's `--min_replicas` replica groups. If that is less than
a majority of the job's groups, a minority can form a quorum of its own. A restarted group then splits off
instead of being healed, and with `Manager(min_replica_size=1)` it could train alone on fresh weights.
This happened in our real runs with `--min_replicas=1`. RunGuard refused every commit of the split group,
which waited in `RECOVERY_REQUESTED`.

- Set `--min_replicas` to a majority (`groups // 2 + 1`). The cost: the job waits while more than half the
  groups are down.
- Tell RunGuard both numbers (`replica_groups`, `lighthouse_min_replicas`). It cannot read the lighthouse's
  setting itself. It checks them at start-up, warns and records the result in the header. With
  `require_safe_quorum=True` it refuses to start on an unsafe or unchecked quorum.
- At run time, a group waiting to be healed inside a minority quorum records `minority_quorum`. After
  `heal_wait_steps` without a heal, it halts.

## Security

- Heals travel over TorchFT's checkpoint transport. The HTTP transport is unauthenticated and plaintext,
  on all interfaces. RunGuard checks *what* arrived, not *who* sent it: run TorchFT on a trusted network.
- Durable checkpoints load through `load_checkpoint()`: hash-checked and `weights_only`.
- Automated recovery that discards a group's progress (exiting to be healed) is off unless
  `exit_on_restart=True`. A halt for an operator is the default.

## Supported configurations

Tested: Linux (WSL2), CPU, gloo, `torchft-nightly 2026.12.11`, torch 2.10, two replica groups with one
worker each, `torchft.ddp.DistributedDataParallel`, AdamW, async quorum, the HTTP transport.

Not tested: NCCL / GPUs, more than one worker per group, FSDP/HSDP, AMP, LocalSGD/DiLoCo, multi-node, a
failure during a heal transfer, a lighthouse failure.
