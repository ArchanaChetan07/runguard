"""Optimizer-state integrity: exact invariants, no learned thresholds.

Adam's state update is linear in its inputs, elementwise:

    m_t = beta1 m_{t-1} + (1 - beta1) g_t
    v_t = beta2 v_{t-1} + (1 - beta2) g_t^2

so the same holds for the sums over a tensor:

    sum m_t = beta1 sum m_{t-1} + (1 - beta1) sum g_t
    sum v_t = beta2 sum v_{t-1} + (1 - beta2) sum g_t^2

RunGuard computes these sums right before and right after every optimizer
step it checks (signed sums in float64), and verifies:

  in-step        the identities above: catches a corrupted update (a faulty
                 kernel, a silent data corruption inside the optimizer step)
  between-step   every state tensor (and the parameter itself) is exactly what
                 the previous step left: catches corruption in memory between
                 steps, or anything else that touches state it should not

Tolerances are float rounding only (rtol ~1e-5 of the summed magnitudes for
fp32 state), so a clean run raises nothing; a flipped exponent bit or a
scaled tensor is many orders of magnitude outside. This is algorithm-based
fault tolerance (Huang & Abraham 1984) applied to the optimizer.

The sums cover the moments, not the parameter update itself
(theta' = theta - lr m_hat / (sqrt(v_hat) + eps), nonlinear). For the Adam /
AdamW update rule (torch, DeepSpeed FusedAdam / CPUAdam) RunGuard also
recomputes the whole update independently, in float64, on a sample of
elements: `sample_tensors` (k) tensors per checked step, taken in a shuffled
round-robin over the N tensors with a gradient (each tensor once per cycle of
ceil(N / k) checked steps), and `sample_size` (s) elements of each, drawn
uniformly with replacement; both from a private generator, so training
randomness is untouched:
  in_step_update_sample   the optimizer wrote theta' / m' / v' that the
                          update rule does not produce from theta, m, v, g
A fault in one step that corrupts a fraction f of one tensor's elements is
caught with probability (k / N) (1 - (1 - f)^s); one that recurs every step is
caught within 2 ceil(N / k) - 1 checked steps (f = 1); a fault that hits every
tensor (a wrong kernel, learning rate or scale) at the first checked step.
docs/sampling.md states the guarantees and what is not covered.

Where the expected values come from: the reference after each step is kept
in host memory (Python floats), recorded only after that step passed its
checks; the next step's pre-step state must equal it bit for bit before its
in-step expectation is built from it. The gradient is an input the
optimizer cannot verify: corruption before the optimizer step (backward,
all-reduce) is visible to the replica check (data parallel, after the
all-reduce) and the detector, not to these invariants.

AMP: with `torch.amp.GradScaler` and a fused optimizer, PyTorch does not
unscale the gradients but passes the scale to the kernel (`grad_scale` /
`found_inf` on the optimizer); the expected values use the unscaled gradient.

The in-step identities are applied to the Adam family whose state update is
known (torch Adam / AdamW / NAdam / RAdam / Adamax (m only), DeepSpeed
FusedAdam / DeepSpeedCPUAdam / FusedLamb). Between-step checks apply to any
optimizer. A step whose state step counter did not advance (skipped on
overflow) is not checked.

Cost: norms use fused multi-tensor kernels (torch._foreach_norm); signed sums
use one kernel per large tensor and one concatenation per dtype for the small
ones. Nothing is copied to the host inside the optimizer step: the sums stay
on the device until `flush()` (RunGuard calls it once per training step, so
one host sync per step; standalone use flushes after every step).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

ADAM_FAMILY = {"Adam", "AdamW", "NAdam", "RAdam", "Adamax", "FusedAdam", "DeepSpeedCPUAdam", "FusedLamb",
               "FusedAdamW", "ZenFlowCPUAdam"}

# What a clean integrity result means, by optimizer (AdamIntegrity.level). Reported with every result:
# a clean result at a weaker level is not the same claim as at a stronger one.
LEVELS = {
    "update_recomputed": "between-step exact checks, in-step moment-sum identities, and the Adam / AdamW update "
                         "recomputed in float64 on sampled elements (sampled: see coverage)",
    "moment_sums": "between-step exact checks and in-step moment-sum identities; the parameter update itself "
                   "is not recomputed",
    "between_steps": "between-step exact checks only: nothing verifies what the optimizer step computed "
                     "(optimizer without a known update rule)",
}
NONNEG = {"exp_avg_sq", "max_exp_avg_sq", "exp_inf"}   # sum = L1 norm: no signed-sum kernel needed
BIG = 1 << 16   # tensors at least this large get their own signed-sum kernel; smaller ones are batched


@dataclass
class Violation:
    step: int            # optimizer step count (training steps; see AdamIntegrity.step_boundary)
    check: str           # in_step_exp_avg | in_step_exp_avg_sq | between_<state key> | between_param | nonfinite_state
    param: str
    expected: float
    observed: float
    tolerance: float
    rank: int = 0

    @property
    def rel_error(self) -> float:
        return abs(self.observed - self.expected) / max(self.tolerance, 1e-300)

    def to_dict(self) -> dict:
        return asdict(self) | {"error_over_tolerance": self.rel_error}


def _f(x) -> float:
    return float(x.item()) if torch.is_tensor(x) else float(x)


def _coefficients(b1: float, b2: float) -> tuple:
    """The (beta1, beta2) an optimizer kernel may compute with: as given (float64), or rounded to
    float32. PyTorch's fused Adam / AdamW computes in float32 since about 2.10 (2.6 still used the
    float64 values); its foreach and for-loop paths use float64. 1 - float32(0.999) differs from
    1 - 0.999 by 1.3e-5 relative, above the in-step tolerance, so a step is accepted when it matches
    either set exactly; the tolerance is not widened."""
    return ((b1, b2), (float(np.float32(b1)), float(np.float32(b2))))


def _signed_sums(ts: list[torch.Tensor]) -> torch.Tensor:
    """float64 sum of each tensor (same device), few kernels."""
    dev = ts[0].device
    big = [i for i, t in enumerate(ts) if t.numel() >= BIG]
    small: dict = {}
    for i, t in enumerate(ts):
        if t.numel() < BIG:
            small.setdefault(t.dtype, []).append(i)
    parts, order = [], []
    if big:
        parts.append(torch.stack([ts[i].detach().sum(dtype=torch.float64) for i in big]))
        order += big
    for idx in small.values():
        buf = torch.cat([ts[i].detach().reshape(-1) for i in idx]).to(torch.float64)
        lens = torch.tensor([ts[i].numel() for i in idx], device=dev)
        parts.append(torch.segment_reduce(buf, "sum", lengths=lens, unsafe=True, initial=0.0))
        order += idx
    out = torch.cat(parts)
    inv = torch.empty(len(order), dtype=torch.long)
    inv[torch.tensor(order)] = torch.arange(len(order))
    return out[inv.to(dev)]


def _norms(ts: list[torch.Tensor], ord: int) -> torch.Tensor:
    """L1 / L2 norm of each tensor (same device), fused, accumulated in float64.

    float32 accumulation is not accurate enough for the invariants: on CPU its
    relative error grows with the tensor size (1.5e-4 at 4M elements, above the
    1e-5 tolerance; found on clean CPU runs), and DeepSpeed's ZeRO-Offload keeps
    the fp32 master weights and Adam moments on the CPU."""
    out = [None] * len(ts)
    by_dtype: dict = {}
    for i, t in enumerate(ts):
        by_dtype.setdefault(t.dtype, []).append(i)
    for dt, idx in by_dtype.items():
        ns = torch._foreach_norm([ts[i].detach() for i in idx], ord, dtype=torch.float64)
        for i, n in zip(idx, ns):
            out[i] = n
    return torch.stack(out)


class _Snap:
    """Sums of a set of tensors, kept on their devices until fetched."""

    def __init__(self):
        self.entries: list = []         # (p, group, key) per reduced tensor
        self.blocks: list = []          # (entry indices, S, A, Q or None) per device
        self.steps: dict = {}           # id(p) -> step counter before the update (tensor clone or float)
        self.samples = None             # pre: [(p, group, idx, rows)]; post: [rows or None]

    def add(self, items: list, with_q: bool = False, mult=None) -> None:
        """items: (p, group, key, tensor); mult: a 0-dim tensor every sum is
        multiplied by (the inverse AMP grad scale), or None"""
        by_dev: dict = {}
        for it in items:
            by_dev.setdefault(it[3].device, []).append(it)
        for dev, its in by_dev.items():
            ts = [t for *_, t in its]
            A = _norms(ts, 1)
            sgn = [i for i, it in enumerate(its) if it[2] not in NONNEG]
            S = A.clone()
            if sgn:
                S[torch.tensor(sgn, device=dev)] = _signed_sums([ts[i] for i in sgn])
            Q = _norms(ts, 2) ** 2 if with_q else None
            if mult is not None:
                m = mult.to(device=dev, dtype=torch.float64)
                S, A = S * m, A * m
                Q = Q * m * m if Q is not None else None
            base = len(self.entries)
            self.entries += [(p, g, k) for p, g, k, _ in its]
            self.blocks.append((list(range(base, base + len(its))), S, A, Q))

    def fetch(self) -> dict:
        out: dict = {}
        for idx, S, A, Q in self.blocks:
            vals = torch.stack([S, A] + ([Q] if Q is not None else [])).cpu().tolist()
            for j, i in enumerate(idx):
                p, group, k = self.entries[i]
                e = out.setdefault(id(p), {"p": p, "group": group})
                e[(k, "S")], e[(k, "A")] = vals[0][j], vals[1][j]
                if Q is not None:
                    e[(k, "Q")] = vals[2][j]
        for pid, s in self.steps.items():
            if pid in out:
                out[pid]["step"] = _f(s)
        return out


class AdamIntegrity:
    """Attach to an optimizer; violations accumulate in `.violations`."""

    def __init__(self, optimizer, names: dict[int, str] | None = None, every: int = 1, rtol: float = 1e-5,
                 check_params: bool = True, rank: int = 0, sample_tensors: int = 8, sample_size: int = 64,
                 seed: int = 0):
        self.opt = optimizer
        self.names = names or {}
        self.k = max(1, int(every))
        self.rtol = rtol
        self.check_params = check_params
        self.rank = rank
        self.n = 0                      # training steps seen (optimizer steps, see step_boundary)
        self.violations: list[Violation] = []
        self.nonfinite_grad_steps: list[int] = []
        self.checked_steps = 0
        self.last_clean_step: int | None = None
        self.state_finite: bool | None = None   # params + state all finite after the last recorded step
        self.grad_sq_total = math.nan   # sum g^2 over checked tensors at the last checked step (for 'stale')
        self.v_total = math.nan         # sum v after it
        self._post: dict[int, dict] = {}
        self._pending: list = []        # [n, check, record, pre _Snap | None, post _Snap | None] per step() call
        self._raised: set[int] = set()  # steps whose optimizer.step() raised (post hooks never ran)
        self._mode = (False, False)
        self._depth = 0                 # nested step() calls (a subclass calling super().step()) count once
        self.step_mode = "call"         # each step() call is a training step, until step_boundary() is used
        self._boundary = True
        self._index: dict[int, tuple[int, int]] = {}
        self._step_state: dict = {}     # n -> {"clean_before", "violations", "gsq", "vsum", "finite"}
        self._last_checked: int | None = None
        self._prechecked: int | None = None   # optimizer step whose recorded state precheck() compared
        # the optimizer's class or a base class (subclasses of AdamW etc. keep its update rule)
        self._classes = {c.__name__ for c in type(optimizer).__mro__}
        self.in_step_supported = bool(self._classes & ADAM_FAMILY)
        self.update_rule = self._update_rule()
        self.sample_tensors, self.sample_size, self.seed = sample_tensors, sample_size, seed
        self._gens: dict = {}           # device -> private torch.Generator for the samples
        self.sampled_elements = 0
        self.sampled_tensors = 0        # tensor recomputations that ran, in total
        self.sample_picks = 0           # tensors picked for recomputation (a pick can be skipped)
        self.recomputed_steps = 0       # checked steps on which at least one sampled tensor was recomputed
        self.moment_checks = 0          # tensor checks of the in-step moment-sum identities that ran
        self.n_candidates = 0           # tensors with a gradient at the last sampled step (N)
        self.last_sampled: list = []
        self._queue: list = []          # param ids still to sample in this cycle
        self.cycles = 0
        self._hooks = [optimizer.register_step_pre_hook(self._pre_hook),
                       optimizer.register_step_post_hook(self._post_hook)]
        if hasattr(optimizer, "register_load_state_dict_post_hook"):
            self._hooks.append(optimizer.register_load_state_dict_post_hook(lambda opt: self.reset()))

    # -- what a result covers ------------------------------------------------------
    @property
    def level(self) -> str:
        """What the checks cover: chosen from the optimizer's class and the sample sizes,
        then lowered to what actually ran. An optimizer named like Adam that keeps its
        state under other keys (bitsandbytes' state1 / state2) gets neither the sampled
        recomputation nor the moment-sum identities, and is reported as such."""
        ran = self.checked_steps > 0
        if self.update_rule is not None and self.sample_tensors > 0 and self.sample_size > 0 and \
                not (ran and self.sample_picks and not self.sampled_tensors):
            return "update_recomputed"
        if self.in_step_supported and not (ran and not self.moment_checks):
            return "moment_sums"
        return "between_steps"

    def coverage(self) -> dict:
        """What the integrity checks cover so far: the level, and for the sampled
        recomputation the sample sizes and detection probabilities (docs/sampling.md)."""
        out = {"level": self.level, "what": LEVELS[self.level], "every": self.k,
               "checked_steps": self.checked_steps}
        n, k = self.n_candidates, min(self.sample_tensors, self.n_candidates)
        if self.level == "update_recomputed" and n and k:
            cycle = math.ceil(n / k)
            out.update({
                "tensors_with_grad": n, "tensors_per_check": k, "elements_per_tensor": self.sample_size,
                "tensors_recomputed": self.sampled_tensors, "elements_recomputed": self.sampled_elements,
                "picks_skipped": self.sample_picks - self.sampled_tensors, "recomputed_steps": self.recomputed_steps,
                "p_detect_one_step_whole_tensor": k / n,
                "p_detect_one_step": "(k / N) * (1 - (1 - f)^s): a fault in one step on a fraction f of one tensor",
                "persistent_fault_within_recomputed_steps": 2 * cycle - 1})
        return out

    # -- bookkeeping -----------------------------------------------------------
    def reset(self) -> None:
        """Forget the recorded state (after loading a checkpoint or resetting the optimizer)."""
        self.flush()
        self._post.clear()
        self._raised.clear()
        self._depth = 0
        self._prechecked = None

    def outside_step(self) -> None:
        """Call between optimizer steps: clears the nesting depth left by a step()
        that raised (its post hooks never ran). Such a step may have updated part of the
        state; the next between-step check compares against the state recorded after the
        last step that completed, so a partial update shows as a change between steps."""
        self._depth = 0
        self._raised.update(c[0] for c in self._pending if c[4] is None)
        self._pending = [c for c in self._pending if c[4] is not None]

    def step_boundary(self) -> None:
        """Mark a training-step boundary (RunGuard calls this once per step).

        From the first call on, every optimizer.step() call until the next
        boundary belongs to one training step: ZeRO-1/2, for one, steps the
        base optimizer once per parameter group."""
        self.outside_step()
        self.step_mode = "external"
        self._boundary = True

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()

    def _where(self, p) -> tuple[int, int]:
        """Stable (group, index) of a parameter, from the full param_groups
        (wrappers may show the optimizer one group at a time)."""
        if id(p) not in self._index:
            for gi, g in enumerate(self.opt.param_groups):
                for pi, q in enumerate(g["params"]):
                    self._index.setdefault(id(q), (gi, pi))
            self._index.setdefault(id(p), (len(self.opt.param_groups), len(self._index)))
        return self._index[id(p)]

    def name(self, p, gi: int | None = None, pi: int | None = None) -> str:
        if id(p) in self.names:
            return self.names[id(p)]
        gi, pi = self._where(p)
        return f"group{gi}.param{pi}"

    def _coupled_wd(self, group) -> float | None:
        """L2 weight decay added to the gradient before the moment updates
        (0 when decoupled); None if it cannot be determined."""
        wd = float(group.get("weight_decay", 0.0) or 0.0)
        if wd == 0.0:
            return 0.0
        cls = self._classes
        if cls & {"AdamW", "FusedAdamW"} or group.get("decoupled_weight_decay", False):
            return 0.0
        mode = getattr(self.opt, "adam_w_mode", getattr(self.opt, "adamw_mode", None))
        if mode is None and "adam_w_mode" in group:
            mode = group["adam_w_mode"]
        if mode is not None:
            return 0.0 if mode else wd
        if cls & {"Adam", "NAdam", "RAdam", "Adamax"}:
            return wd
        return None

    def _update_rule(self) -> str | None:
        """'adam' when the optimizer applies the Adam / AdamW update this module recomputes."""
        cls = self._classes
        if cls & {"NAdam", "RAdam", "Adamax", "FusedLamb"}:
            return None
        if cls & {"Adam", "AdamW", "FusedAdam", "FusedAdamW", "DeepSpeedCPUAdam"}:
            return "adam"
        return None

    def _gen(self, dev) -> torch.Generator:
        key = str(dev)
        if key not in self._gens:
            self._gens[key] = torch.Generator(device=dev).manual_seed(self.seed * 1_000_003 + self.rank)
        return self._gens[key]

    def _sample_pre(self, opt, inv_scale):
        """Pre-step values of theta, g, m, v (, max v) at random elements of a few tensors."""
        if self.update_rule is None or self.sample_tensors <= 0 or self.sample_size <= 0:
            return None
        cand = [(p, g) for g in opt.param_groups for p in g["params"]
                if p.grad is not None and not p.grad.is_sparse and p.numel() > 0]
        if not cand:
            return None
        self.n_candidates = len(cand)
        # shuffled round-robin: every tensor is recomputed exactly once per cycle of
        # ceil(N / sample_tensors) checked steps, in a fresh random order each cycle. A fault
        # confined to one step and one tensor is caught with probability sample_tensors / N;
        # one that persists is caught within one cycle (two if it starts mid-cycle), never later.
        g0 = self._gen("cpu")
        where = {id(p): i for i, (p, _) in enumerate(cand)}
        pick: list = []
        deferred: list = []   # already picked this step (a new cycle began): keep its turn for later
        for _ in range(2):
            while self._queue and len(pick) < self.sample_tensors:
                pid = self._queue.pop()
                i = where.get(pid)          # None: no gradient this step, nothing to recompute
                if i is not None:
                    (deferred.append(pid) if i in pick else pick.append(i))
            if len(pick) >= min(self.sample_tensors, len(cand)):
                break
            self._queue = [id(cand[i][0]) for i in torch.randperm(len(cand), generator=g0).tolist()]
            self.cycles += 1
        self._queue = deferred + self._queue
        self.last_sampled = [cand[i][0] for i in pick]   # which tensors this step's recomputation covers
        self.sample_picks += len(pick)
        out = []
        with torch.no_grad():
            for i in pick:
                p, group = cand[i]
                st = opt.state[p] if p in opt.state else {}
                idx = torch.randint(0, p.numel(), (min(self.sample_size, p.numel()),), generator=self._gen(p.device),
                                    device=p.device)
                flat = lambda t: t.detach().reshape(-1)[idx].to(torch.float64)  # noqa: E731
                zeros = torch.zeros(idx.numel(), dtype=torch.float64, device=p.device)
                g = flat(p.grad)
                if inv_scale is not None:
                    g = g * inv_scale.to(device=p.device, dtype=torch.float64)
                rows = [flat(p), g, flat(st["exp_avg"]) if "exp_avg" in st else zeros,
                        flat(st["exp_avg_sq"]) if "exp_avg_sq" in st else zeros,
                        flat(st["max_exp_avg_sq"]) if "max_exp_avg_sq" in st else zeros]
                # the hyperparameters this step runs with: a scheduler may change them right after it
                hp = {k: (_f(group[k]) if k in group and not isinstance(group[k], (tuple, list)) else group.get(k))
                      for k in ("lr", "eps", "weight_decay", "amsgrad", "maximize", "bias_correction")}
                hp["betas"] = tuple(_f(b) for b in group["betas"])
                hp["coupled"] = self._coupled_wd(group)
                out.append((p, group, idx, torch.stack(rows), hp))
        return out

    def _sample_post(self, opt, pre):
        if not pre:
            return None
        out = []
        with torch.no_grad():
            for p, group, idx, _, _ in pre:
                st = opt.state[p] if p in opt.state else {}
                if "exp_avg" not in st or "exp_avg_sq" not in st:
                    out.append(None)
                    continue
                flat = lambda t: t.detach().reshape(-1)[idx].to(torch.float64)  # noqa: E731
                mx = flat(st["max_exp_avg_sq"]) if "max_exp_avg_sq" in st else torch.zeros_like(idx, dtype=torch.float64)
                gstep = _f(group["step"]) if "step" in group else None   # DeepSpeed FusedAdam: per group
                out.append((torch.stack([flat(p), flat(st["exp_avg"]), flat(st["exp_avg_sq"]), mx]), gstep))
        return out

    def _state_tensors(self, p, st) -> dict[str, torch.Tensor]:
        out = {k: v for k, v in st.items() if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 1
               or (k in ("exp_avg", "exp_avg_sq") and torch.is_tensor(v))}
        if self.check_params:
            out["param"] = p
        return out

    @staticmethod
    def _inv_grad_scale(opt):
        """1 / the AMP scale a fused optimizer will divide the gradients by (GradScaler
        sets `grad_scale` on the optimizer instead of unscaling), or None."""
        sc = getattr(opt, "grad_scale", None)
        if sc is None:
            return None
        return (1.0 / sc.detach().to(torch.float64)) if torch.is_tensor(sc) else torch.tensor(1.0 / float(sc),
                                                                                             dtype=torch.float64)

    def _snapshot(self, opt, grads: bool) -> _Snap:
        snap = _Snap()
        items, gitems, gcoupled = [], [], []
        inv = self._inv_grad_scale(opt) if grads else None
        with torch.no_grad():
            for group in opt.param_groups:
                wd = self._coupled_wd(group) if (grads and self.in_step_supported) else None
                for p in group["params"]:
                    st = opt.state[p] if p in opt.state else {}
                    items += [(p, group, k, t) for k, t in self._state_tensors(p, st).items()]
                    s = st.get("step", 0.0)
                    snap.steps[id(p)] = s.detach().clone() if torch.is_tensor(s) else float(s)
                    if not grads or p.grad is None or wd is None or p.grad.is_sparse:
                        continue
                    g = p.grad.detach()
                    if group.get("maximize", False):
                        g = -g
                    if wd:
                        if inv is not None:  # rare: fused coupled-decay Adam + GradScaler; unscale a copy
                            g = g * inv.to(device=g.device, dtype=g.dtype)
                        gcoupled.append((p, group, "grad", g.add(p.detach(), alpha=wd)))
                    else:
                        gitems.append((p, group, "grad", g))
            if items:
                snap.add(items)
            if gitems:
                snap.add(gitems, with_q=True, mult=inv)
            if gcoupled:
                snap.add(gcoupled, with_q=True)
            if grads and self.in_step_supported:
                snap.samples = self._sample_pre(opt, inv)
        return snap

    # -- hooks -----------------------------------------------------------------
    def _begin_step(self) -> None:
        self.n += 1
        check = self.n % self.k == 0
        record = check or (self.n + 1) % self.k == 0
        self._mode = (check, record)

    def _pre_hook(self, opt, args, kwargs):
        self._depth += 1
        if self._depth > 1:
            return  # an inner step() of the same optimizer: checked as part of the outer one
        if self.step_mode == "call" or self._boundary or self.n == 0:
            self._boundary = False
            self._begin_step()
        check, record = self._mode
        self._pending.append([self.n, check, record, self._snapshot(opt, grads=True) if check else None, None])

    def _post_hook(self, opt, args, kwargs):
        self._depth = max(0, self._depth - 1)
        if self._depth > 0 or not self._pending or self._pending[-1][4] is not None:
            return
        call = self._pending[-1]
        call[4] = self._snapshot(opt, grads=False) if (call[1] or call[2]) else False
        if call[4] and call[3] is not None and call[3].samples:
            call[4].samples = self._sample_post(opt, call[3].samples)
        if self.step_mode == "call":
            self.flush()

    # -- resolution (host side) -------------------------------------------------
    def flush(self) -> None:
        """Fetch pending sums (one sync per device) and run the checks."""
        calls = [c for c in self._pending if c[4] is not None]
        self._pending = [c for c in self._pending if c[4] is None]
        for n, check, record, pre_s, post_s in calls:
            st = self._step_state.setdefault(n, {"clean_before": self.last_clean_step, "violations": 0,
                                                 "gsq": 0.0, "vsum": 0.0, "finite": None})
            pre = pre_s.fetch() if pre_s else {}
            post = post_s.fetch() if post_s else {}
            if check and self._prechecked != n - 1:    # precheck() already compared this state
                ref = n - 1
                while ref in self._raised:              # skip steps whose optimizer.step() raised
                    ref -= 1
                self._between(n, pre, st, ref_step=ref)
            if post:
                fin = all(math.isfinite(v) for e in post.values() for k, v in e.items() if isinstance(k, tuple))
                st["finite"] = fin if st["finite"] is None else (st["finite"] and fin)
                self.state_finite = st["finite"]
            if check:
                self._in_step(n, pre, post, st)
                if pre_s and post_s and pre_s.samples and post_s.samples:
                    self._check_samples(n, pre_s.samples, post_s.samples, pre, post, st)
                if self._last_checked != n:
                    self.checked_steps += 1
                    self._last_checked = n
                self.grad_sq_total, self.v_total = (st["gsq"], st["vsum"]) if st["vsum"] > 0 else (math.nan, math.nan)
                if st["violations"] == 0:
                    self.last_clean_step = n
            if record and post:
                for pid, e in post.items():
                    self._post[pid] = {"t": n, "p": e["p"], **{k: v for k, v in e.items() if isinstance(k, tuple)}}
        for n in [k for k in self._step_state if k < self.n - 2]:
            del self._step_state[n]
        last = {e["t"] for e in self._post.values()}
        self._raised = {r for r in self._raised if not last or r > min(last)}

    def _violate(self, v: Violation, st: dict) -> None:
        self.violations.append(v)
        st["violations"] += 1
        self.last_clean_step = st["clean_before"]

    def _between(self, n: int, pre: dict, st: dict, ref_step: int | None = None) -> None:
        ref_step = n - 1 if ref_step is None else ref_step
        for pid, e in pre.items():
            prev = self._post.get(pid)
            if prev is None or prev["t"] != ref_step:
                continue
            for key in prev:
                if not isinstance(key, tuple) or key[1] != "S" or key not in e:
                    continue
                k = key[0]
                tol = 1e-12 * prev[(k, "A")] + 1e-300
                for kk in ("S", "A"):
                    if abs(e[(k, kk)] - prev[(k, kk)]) > tol or (
                            math.isfinite(prev[(k, kk)]) and not math.isfinite(e[(k, kk)])):
                        self._violate(Violation(n, f"between_{k}", self.name(e["p"]), prev[(k, kk)], e[(k, kk)],
                                                tol, self.rank), st)
                        break

    def _in_step(self, n: int, pre: dict, post: dict, st: dict) -> None:
        for pid, e in post.items():
            q = pre.get(pid)
            p = e["p"]
            ost = self.opt.state[p] if p in self.opt.state else {}
            if q is None or ("grad", "S") not in q or ("exp_avg", "S") not in e:
                continue
            if "step" in ost and e.get("step") != q.get("step", 0.0) + 1:
                continue  # the optimizer skipped this tensor (e.g. on overflow)
            b1, b2 = (_f(b) for b in e["group"]["betas"])
            coef = _coefficients(b1, b2)
            gS, gA, gQ = q[("grad", "S")], q[("grad", "A")], q[("grad", "Q")]
            name = self.name(p)
            if not (math.isfinite(gS) and math.isfinite(gQ)):
                if self.nonfinite_grad_steps[-1:] != [n]:
                    self.nonfinite_grad_steps.append(n)
                continue
            self.moment_checks += 1
            dt = ost["exp_avg"].dtype if "exp_avg" in ost else torch.float32
            rt = max(self.rtol, 64 * torch.finfo(dt).eps)
            mS, mA = q.get(("exp_avg", "S"), 0.0), q.get(("exp_avg", "A"), 0.0)
            exp_m = b1 * mS + (1 - b1) * gS
            tol_m = rt * (b1 * mA + (1 - b1) * gA) + 1e-30
            obs_m = e[("exp_avg", "S")]
            if not math.isfinite(obs_m):
                self._violate(Violation(n, "nonfinite_state", name, exp_m, obs_m, tol_m, self.rank), st)
                continue
            if min(abs(obs_m - (c1 * mS + (1 - c1) * gS)) for c1, _ in coef) > tol_m:
                self._violate(Violation(n, "in_step_exp_avg", name, exp_m, obs_m, tol_m, self.rank), st)
            if ("exp_avg_sq", "S") in e:
                vS = q.get(("exp_avg_sq", "S"), 0.0)
                exp_v = b2 * vS + (1 - b2) * gQ
                tol_v = rt * exp_v + 1e-30
                obs_v = e[("exp_avg_sq", "S")]
                if not math.isfinite(obs_v):
                    self._violate(Violation(n, "nonfinite_state", name, exp_v, obs_v, tol_v, self.rank), st)
                elif min(abs(obs_v - (c2 * vS + (1 - c2) * gQ)) for _, c2 in coef) > tol_v:
                    self._violate(Violation(n, "in_step_exp_avg_sq", name, exp_v, obs_v, tol_v, self.rank), st)
                st["gsq"] += gQ
                st["vsum"] += obs_v

    def _check_samples(self, n: int, pre_samples, post_samples, pre: dict, post: dict, st: dict) -> None:
        """Recompute the Adam / AdamW update in float64 at the sampled elements. A pick
        that cannot be recomputed (the optimizer skipped the tensor, a non-finite value,
        state under unknown keys) is not counted and keeps its turn in the cycle."""
        done = 0
        for (p, group, idx, rows, hp), post_item in zip(pre_samples, post_samples):
            if not self._recompute(n, p, idx, rows, hp, post_item, pre, post, st):
                if id(p) not in self._queue:
                    self._queue.append(id(p))       # popped first at the next sampled step
                continue
            done += 1
            self.sampled_tensors += 1
            self.sampled_elements += idx.numel()
        if done:
            self.recomputed_steps += 1

    def _recompute(self, n, p, idx, rows, hp, post_item, pre, post, st) -> bool:
        """One sampled tensor; False if it could not be recomputed."""
        if post_item is None:
            return False
        post_rows, gstep = post_item
        e, q = post.get(id(p)), pre.get(id(p))
        ost = self.opt.state[p] if p in self.opt.state else {}
        if "step" in ost and e is not None and q is not None:
            t = e.get("step")
            if t is None or t != q.get("step", 0.0) + 1:
                return False  # the optimizer skipped this tensor (e.g. AMP overflow)
        elif gstep is not None:
            t = gstep  # DeepSpeed FusedAdam keeps the step per group
        else:
            return False
        th, g, m, v, mx = rows.cpu().numpy()
        th2, m2, v2, mx2 = post_rows.cpu().numpy()
        if not (math.isfinite(g.sum()) and math.isfinite(th.sum())):
            return False
        b1, b2 = hp["betas"]
        lr, eps = hp["lr"], hp["eps"] if hp["eps"] is not None else 1e-8
        wd = hp["weight_decay"] or 0.0
        coupled = hp["coupled"]
        if coupled is None or lr is None:
            return False
        decoupled = wd if coupled == 0.0 else 0.0
        if hp["maximize"]:
            g = -g
        gmag = np.abs(g)
        if coupled:
            # torch forms g + wd theta in the state dtype first: its rounding scales with
            # |g| + |wd theta|, not with the (possibly cancelling) sum
            gmag = gmag + np.abs(coupled * th)
            g = g + coupled * th
        dt = p.dtype if p.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64) else torch.float32
        sdt = ost["exp_avg"].dtype if "exp_avg" in ost else dt
        ep, es = torch.finfo(dt).eps, torch.finfo(sdt).eps
        bc = True if hp["bias_correction"] is None else bool(hp["bias_correction"])
        vv = v2
        if hp["amsgrad"]:
            mx_exp = np.maximum(mx, v2)
            bad = np.abs(mx2 - mx_exp) > 8 * es * mx_exp + 1e-30
            if bad.any():
                j = int(np.argmax(bad))
                self._violate(Violation(n, "in_step_update_sample", f"{self.name(p)}.max_exp_avg_sq[{int(idx[j])}]",
                                        float(mx_exp[j]), float(mx2[j]), float(8 * es * mx_exp[j]), self.rank), st)
                return False
            vv = mx2
        failure = None
        for c1, c2 in _coefficients(b1, b2):   # a correct step matches one set of coefficients entirely
            m_exp = c1 * m + (1 - c1) * g
            v_exp = c2 * v + (1 - c2) * g * g
            tol_m = 8 * es * (np.abs(c1 * m) + (1 - c1) * gmag) + 1e-30
            tol_v = 8 * es * (c2 * v + (1 - c2) * gmag * gmag) + 1e-30
            bc1 = 1 - c1 ** t if bc else 1.0
            bc2 = 1 - c2 ** t if bc else 1.0
            denom = np.sqrt(vv) / math.sqrt(bc2) + eps
            delta = (lr / bc1) * m2 / denom
            th_exp = th * (1 - lr * decoupled) - delta
            tol_t = 16 * ep * (np.abs(th) + np.abs(delta)) + 16 * es * np.abs(delta) + 1e-30
            bad_here = None
            for name, obs, exp, tol in (("exp_avg", m2, m_exp, tol_m), ("exp_avg_sq", v2, v_exp, tol_v),
                                        ("param", th2, th_exp, tol_t)):
                err = np.abs(obs - exp)
                bad = ~(err <= tol)
                if bad.any():
                    j = int(np.argmax(np.where(bad, err / tol, -1.0)))
                    bad_here = Violation(n, "in_step_update_sample", f"{self.name(p)}.{name}[{int(idx[j])}]",
                                         float(exp[j]), float(obs[j]), float(tol[j]), self.rank)
                    break
            if bad_here is None:
                failure = None
                break
            failure = failure or bad_here   # report it against the float64 coefficients
        if failure is not None:
            self._violate(failure, st)
        return True

    def precheck(self) -> list[Violation]:
        """Before an optimizer step that may or may not run (a commit vote, as in
        TorchFT): the parameters and optimizer state must still be exactly what the last
        recorded step left. The comparison the pre-step hook makes, done early so that a
        failure can veto the step; neither that hook nor `check_idle()` repeats it for
        this state. Returns the new violations (also kept in `violations`)."""
        self.flush()
        if not self._post or max(e["t"] for e in self._post.values()) != self.n:
            return []
        before = len(self.violations)
        now = self._snapshot(self.opt, grads=False).fetch()
        st = {"clean_before": self.last_clean_step, "violations": 0}
        self._between(self.n + 1, now, st, ref_step=self.n)
        self._prechecked = self.n
        return self.violations[before:]

    def check_idle(self) -> int:
        """A training step ran without an optimizer step (AMP skipped it on
        overflow): the state must still be exactly what the last step left.
        Without this, corruption that makes every later step overflow would
        never be checked. Returns the number of new violations."""
        self.flush()
        if not self._post or max(e["t"] for e in self._post.values()) != self.n:
            return 0
        if self._prechecked == self.n:
            return 0                                  # precheck() compared this state already
        before = len(self.violations)
        now = self._snapshot(self.opt, grads=False).fetch()
        st = {"clean_before": self.last_clean_step, "violations": 0}
        self._between(self.n + 1, {pid: e for pid, e in now.items()}, st, ref_step=self.n)
        return len(self.violations) - before

    # -- checkpoints -------------------------------------------------------------
    def fingerprint(self) -> dict:
        """Sums of every parameter and state tensor, now; with a digest."""
        self.flush()
        snap = self._snapshot(self.opt, grads=False)
        got = snap.fetch()
        fp: dict = {}
        for e in got.values():
            name = self.name(e["p"])
            for key in e:
                if isinstance(key, tuple) and key[1] == "S":
                    fp.setdefault(name, {})[key[0]] = [e[key], e[(key[0], "A")]]
        fp = {k: dict(sorted(v.items())) for k, v in sorted(fp.items())}
        digest = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
        return {"tensors": fp, "sha256": digest, "optimizer_step": self.n}

    def matches_recorded(self, fp: dict) -> bool | None:
        """Does a fingerprint taken now equal the state recorded after the last
        checked step? None if nothing was recorded at the current step."""
        self.flush()
        if not self._post or max(e["t"] for e in self._post.values()) != self.n:
            return None
        rec = {self.name(e["p"]): {key[0]: [e[key], e[(key[0], "A")]] for key in e
                                   if isinstance(key, tuple) and key[1] == "S"}
               for e in self._post.values()}
        return compare_fingerprints(rec, fp["tensors"]) == []


def compare_fingerprints(a: dict, b: dict, rtol: float = 1e-12) -> list[str]:
    """Names of tensors whose sums differ between two fingerprints ('tensors' dicts)."""
    bad = []
    for name, keys in a.items():
        for k, (s, ab) in keys.items():
            if name not in b or k not in b[name]:
                bad.append(f"{name}.{k}")
                continue
            s2, ab2 = b[name][k]
            tol = rtol * max(ab, ab2) + 1e-300
            if abs(s - s2) > tol or abs(ab - ab2) > tol:
                bad.append(f"{name}.{k}")
    return bad
