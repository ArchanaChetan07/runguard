# Integrity checks: guarantees and blind spots

This document states exactly what RunGuard's optimizer-integrity checks
(`src/runguard/integrity.py`) can and cannot detect, which parts are
deterministic and which are probabilistic, and how the probabilities were
measured. Everything here refers to the source at tag `v0.1.0`.

## The three layers

| layer | compares | covers, per checked step | tolerance | optimizers |
|---|---|---|---|---|
| **between-step** | float64 signed sum *S* and L1 norm *A* of every parameter and optimizer-state tensor, before the step, with the values recorded right after the previous step | **every** tensor | \|ΔS\|, \|ΔA\| ≤ 10⁻¹² · A | any optimizer (floating-point state tensors with more than one element, plus `exp_avg` / `exp_avg_sq`) |
| **in-step sum identities** | Σm′ = β₁Σm + (1−β₁)Σg and Σv′ = β₂Σv + (1−β₂)Σg², per tensor, in float64, with the gradient read before the step | **every** tensor with a gradient | max(10⁻⁵, 64 ε_state) of the summed magnitudes | Adam family: torch Adam, AdamW, NAdam, RAdam, Adamax (m only); DeepSpeed FusedAdam, DeepSpeedCPUAdam, FusedLamb |
| **sampled recomputation** | θ′, m′, v′ (and max v′ for AMSGrad) recomputed in float64 from θ, g, m, v and the step's hyperparameters captured before the step | *k* = `integrity_sample_tensors` (8) tensors × *s* = `integrity_sample_size` (64) elements | 8 ε_state (moments); 16 ε_param (\|θ\| + \|Δ\|) + 16 ε_state \|Δ\| (parameter) | the Adam / AdamW update: torch Adam, AdamW (for / foreach / fused, AMSGrad, `maximize`, AMP `grad_scale`), DeepSpeed FusedAdam(W), DeepSpeedCPUAdam |

**Which steps are checked.** With `integrity_every = K` (default 1), optimizer
step *n* is checked when *n* mod *K* = 0, and its post-step state is recorded
when *n* mod *K* = 0 or (*n*+1) mod *K* = 0. The between-step check at step *n*
compares against the record of step *n*−1. With *K* = 1, every step and every
gap between steps is covered. With *K* > 1, only the checked step and the gap
just before it are covered (see blind spot 1).

**How the sample is drawn.** The *N* tensors that have a gradient at the step
are visited in a shuffled round-robin. Each checked step takes the next *k* from
a queue holding a random permutation of the *N* tensors, so every tensor is
recomputed exactly once per cycle of ⌈*N*/*k*⌉ checked steps, in a fresh random
order each cycle. Within a tensor of *M* elements, min(*s*, *M*) indices are
drawn uniformly **with replacement**. Both choices come from a private
generator (seed `seed · 1000003 + rank`), so the training RNG is untouched.

**Where the expected values come from.** The reference for the between-step
check is the post-step record. It is kept in host memory and recorded only
after that step passed its own checks. The in-step expectation is built from
the pre-step sums, which must first equal that reference bit for bit. Nothing
is learned from the run, and no threshold depends on the data.

## Deterministic guarantees

With `integrity_every = 1`:

1. **Between steps.** Any change to a parameter or optimizer-state tensor
   between two optimizer steps is reported at the next step if it moves the
   tensor's float64 signed sum or L1 norm by more than 10⁻¹² of its L1 norm.
   This covers every exponent-bit flip, NaN / Inf, a zeroed or rescaled tensor
   (or block), and a sign flip of any element with \|x\| > 5·10⁻¹³ · A.
   Steps that AMP skipped on overflow are covered too (`check_idle`).
2. **Moments inside the step.** Any corruption of *m* or *v* during the step is
   reported at that step if its effect on the tensor's sum exceeds the
   tolerance: 10⁻⁵ of the summed magnitudes for fp32 state. A single exponent
   flip in one momentum element (×2¹²⁸) is far above it and is always caught.
   A small relative error is not always above it. Scaling a whole momentum
   tensor by 1 + 10⁻³ shifts the sum by 10⁻³ · |Σm′|, and that can be below
   10⁻⁵ of Σ|m′| when signs cancel. The measured result: caught in every
   fp32 / AMP Adam, AdamW, NAdam and Adamax configuration, missed in RAdam.
3. **Faults that hit every tensor** are reported at the first checked step,
   whenever the error exceeds the tolerance at the sampled elements. Examples:
   a wrong learning rate, scale, bias correction or update kernel. The
   recomputation covers *k* tensors at every checked step, so it cannot miss a
   fault present in all of them.

## Probabilistic guarantees (sampled recomputation)

Notation:

- *N*: tensors with a gradient at the step.
- *k*, *s*: tensors per checked step and elements drawn per tensor.
- *M*: elements of the faulty tensor.
- *f*: fraction of its elements that are wrong by more than the tolerance.

- **A fault confined to one step and one tensor** is caught with probability

  P = (*k*/*N*) · (1 − (1 − *f*)^min(*s*, *M*))  for *N* > *k*, and
  P = 1 − (1 − *f*)^min(*s*, *M*) for *N* ≤ *k*.

  The first factor assumes the fault step is independent of the round-robin
  phase. For one wrong element, *f* = 1/*M*, so P ≈ (*k*/*N*) · *s*/*M*: about
  10⁻⁵ for one element of a 10⁶-element tensor among 37 tensors. Single-element
  faults in large tensors are the sums' job (guarantees 1 and 2), not the
  sample's. The sample is the only layer that checks the **parameter update
  θ′**, so a one-step fault in θ′ of an unsampled tensor is not caught by the
  integrity checks at all (blind spot 3).
- **A fault that recurs at every step on one tensor** (a bad kernel path, a
  failing memory region) is caught within 2⌈*N*/*k*⌉ − 1 checked steps if
  *f* = 1. The tensor is visited once per cycle, and a fault starting just after
  its visit waits at most the rest of that cycle plus one more. For *f* < 1, each
  visit succeeds with probability *q* = 1 − (1 − *f*)^min(*s*, *M*). After *c*
  completed cycles there have been at least *c* visits, so P(still missed) ≤
  (1 − *q*)^*c*.
- With `integrity_every = K`, multiply step counts by *K*. Faults on unchecked
  steps are not seen at all.

**Reported with every result.** A run's coverage is not left to these formulas:
`AdamIntegrity.coverage()` is written in the audit log's header, with every
checkpoint and at close, and the report prints it. It gives:
- the level (`update_recomputed`, `moment_sums` or `between_steps`);
- *N*, *k* and *s* as they were in this run;
- the tensor and element recomputations that ran (`tensors_recomputed`,
  `elements_recomputed`), and `picks_skipped`: picks that could not be
  recomputed (the optimizer skipped the tensor on AMP overflow, a non-finite
  value). A skipped pick is not counted and keeps its turn: it is picked first
  at the next sampled step;
- `p_detect_one_step_whole_tensor` (*k*/*N*, the *f* = 1 case above, for a fault
  on a checked step; divide by *K* for a fault at a random step);
- `persistent_fault_within_recomputed_steps` (2⌈*N*/*k*⌉ − 1), counted in steps
  whose sample was recomputed: steps skipped entirely (AMP overflow) do not
  count. Logs written before v0.2.0 call it `persistent_fault_within_checked_steps`
  and counted every checked step, which overstated it when steps were skipped.

The level is lowered to what actually ran. An optimizer named like Adam that
keeps its state under other keys (bitsandbytes' 8-bit AdamW uses `state1` /
`state2`) reaches neither the sampled recomputation nor the moment-sum
identities, and is reported at `between_steps`. With `integrity_sample_size = 0`
or `integrity_sample_tensors = 0` the level is `moment_sums` at most. For
optimizers below `update_recomputed` the sampled check does not run: their
coverage is the deterministic guarantees only.

### Measured against the formulas

`examples/sampling_detection.py` injects each fault at a random step into a
random tensor and counts detections. Its output is in `results/` (see
`results/README.md` for the exact files and the commit that produced them).

### Measured

From `results/v0.1.0/windows-t1000/sampling.json` (fresh clone of `dc1de2b`, Windows, CPU; CPU runs are deterministic, so a re-run on the same platform gives the same counts). The intervals are exact 95% binomial intervals; every formula value lies inside its interval.

*k* = 8 tensors, *s* = 64 elements per checked step; every step checked; CPU, AdamW.

**One-step faults** (the step writes the weights × (1 + 10⁻³) on a fraction of one tensor; a fault every third step, 400 per row):

| model (tensors *N*) | fault on | detected | rate (95% CI) | formula |
|---|---|---|---|---|
| net9 (9) | whole tensor | 354/400 | 0.885 (0.850–0.915) | 0.889 |
| net9 (9) | 1% of its elements | 183/400 | 0.458 (0.408–0.508) | 0.468 |
| net9 (9) | one element | 55/400 | 0.138 (0.105–0.175) | 0.153 |
| gpt37 (37) | whole tensor | 81/400 | 0.203 (0.164–0.245) | 0.216 |
| gpt37 (37) | 1% of its elements | 38/400 | 0.095 (0.068–0.128) | 0.094 |
| gpt37 (37) | one element | 23/400 | 0.058 (0.037–0.085) | 0.041 |
| gpt101 (101) | whole tensor | 34/400 | 0.085 (0.060–0.117) | 0.079 |
| gpt101 (101) | 1% of its elements | 16/400 | 0.040 (0.023–0.064) | 0.035 |
| gpt101 (101) | one element | 7/400 | 0.018 (0.007–0.036) | 0.016 |

**Persistent faults** (the same wrong write every step on one tensor, from a random start; 100 trials per model):

| model (tensors *N*) | round-robin cycle | checked steps to detection: mean (formula) | max (bound 2⌈N/k⌉ − 1) | missed |
|---|---|---|---|---|
| net9 (9) | 2 steps | 1.07 (1.06) | 2 (3) | 0/100 |
| gpt37 (37) | 5 steps | 3.04 (2.81) | 8 (9) | 0/100 |
| gpt101 (101) | 13 steps | 7.14 (6.81) | 21 (25) | 0/100 |

**One momentum element corrupted inside the step** (exponent bit flipped): caught 100/100 (net9), 100/100 (gpt37), 100/100 (gpt101) by the in-step sum identity, independently of the sample.

## Blind spots: what these checks do not detect

1. **Unchecked steps and gaps when `integrity_every` > 1.** A fault inside an
   unchecked step, or between two steps neither of which is checked, becomes
   part of the next post-step record. It is never reported by these checks,
   now or later. Use `integrity_every = 1` where the overhead is acceptable.
   In `docs/performance.md` it costs +17% to +27% per step on a T1000 and +32%
   to +131% on an RTX PRO 4000 Blackwell, where the steps are short. Every 10
   steps costs at most 3%.
2. **Corrupted gradients.** The gradient is an input to the optimizer.
   Corruption before `optimizer.step()` passes every identity, whether in the
   backward pass, the all-reduce or the data. Two other parts of RunGuard see
   it, not these checks:
   - The **replica check**, when only some data-parallel ranks hold the wrong
     gradient.
   - The **detector**, when the loss or gradient statistics move.

   A gradient that is wrong identically on every rank (a corrupted batch, a
   consistently wrong all-reduce) is invisible to both, unless it moves the
   statistics.
3. **A one-step fault in the parameter update of an unsampled tensor.** The
   sums cover m and v, not θ′. The recomputation covers θ′ only for the *k*
   sampled tensors. The next post-step record then holds the wrong θ′ as its
   reference.
4. **Errors below the tolerances.** This covers:
   - one-ulp and low-mantissa flips in parameters between steps (measured:
     the `p_lsb_between` fault is missed by every fp32-parameter
     configuration, and caught only with bf16 parameters, where one ulp is
     large);
   - in-step errors below 10⁻⁵ relative in the sums;
   - in-step errors below 8–16 ε at the sampled elements.
5. **Low-precision state or parameters.**
   - With bf16 parameters, the optimizer state is bf16 too. The recomputation
     tolerance is then 16 ε_bf16 ≈ 6% of the element, and the sum tolerance
     about 50%, so small in-step faults are missed. Measured, in the
     `bf16_params` rows of the integrity matrix: m × (1 + 10⁻³),
     m × (1 + 10⁻⁶) and θ × (1 + 10⁻⁴) inside the step are all missed, while
     every between-step fault and the doubled learning rate are caught.
   - With bf16 / fp16 optimizer state, the in-step sum tolerance is 64 ε:
     about 50% (bf16) or 6% (fp16) of the summed magnitudes, so only gross
     errors are caught.
6. **Optimizers without recomputation.**
   - NAdam, RAdam, Adamax and LAMB get the sum identities and the between-step
     check, but nothing checks their parameter update.
   - SGD and every other optimizer get the between-step check only.
7. **Sum-preserving corruption between steps.** A permutation of elements
   within a tensor, or any change that keeps both the signed sum and the L1
   norm within 10⁻¹², is not seen by the between-step check.
8. **State the optimizer does not own.** The integrity checks never look at:
   - model buffers (BatchNorm running statistics);
   - parameters with sparse gradients (skipped);
   - scalar state such as the `step` counter;
   - the gradient scaler, learning-rate scheduler and data position.

   These are covered only when a checkpoint is taken and restored, by their
   SHA-256 digests.
9. **ZeRO.**
   - Under ZeRO-1/2, the base optimizer sees one flat fp32 partition per
     parameter group. *N* is then the number of groups (often 1–2), so every
     partition is recomputed at every step. Faults covering the whole
     partition are always caught; one-element faults practically never are by
     the sample (the sums still apply).
   - The bf16 / fp16 model copy used in the forward pass is checked only by
     the replica check, which ZeRO-3 does not have.
10. **Not an adversarial control.** The sample comes from a fixed-seed private
    generator. A fault process correlated with the round-robin schedule, or
    anyone who knows the seed, can avoid it. These checks target accidental
    corruption (hardware faults, kernel bugs, memory errors), not tampering.

## What catches what

| fault | between-step sums | in-step sums | sampled recomputation | elsewhere in RunGuard |
|---|---|---|---|---|
| bit flip / scaling in m, v or θ between steps | **yes** (above 10⁻¹² · A) | n/a | n/a | — |
| one-ulp change of θ between steps | usually no | n/a | n/a | — |
| corrupted m or v inside the step (one element, large) | n/a | **yes** | with P above | — |
| corrupted θ′ inside the step, one tensor | n/a | no | with P above | detector, if the loss moves |
| wrong lr / scale / kernel for every tensor | n/a | if it changes m, v | **yes**, first checked step | detector |
| fault recurring every step on one tensor | n/a | if in m, v | within 2⌈N/k⌉ − 1 checked steps | — |
| gradient corrupted on one data-parallel rank | n/a | no | no | replica check |
| gradient corrupted on every rank / bad data | n/a | no | no | detector (statistical) |
| fault on an unchecked step (`integrity_every` > 1) | no | no | no | detector (statistical) |
| scheduler, scaler, data position, buffers | no | no | no | digests at checkpoint and restore |

## Choosing k and s

The cost grows with *k · s* (elements gathered and recomputed) and with the
number of sampled tensors (kernel launches). With the default *k* = 8 and
*s* = 64, it added 1.2–3.1 ms per checked step on the two GPUs measured, on
top of 5.4–37 ms for the sums (`docs/performance.md`).

- For a one-step, whole-tensor detection probability *p* at *N* tensors, take
  *k* ≥ *p* · *N*.
- For a persistent-fault latency of at most *L* checked steps, take
  *k* ≥ 2*N* / (*L* + 1).

For example, a 12-layer GPT with *N* = 101 needs *k* = 51 for *p* = 0.5, and
*k* = 8 bounds the persistent-fault latency at 25 checked steps.
