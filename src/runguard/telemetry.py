"""Gradient and optimizer statistics, computed from the live optimizer.

Every `every` training steps (the cadence the detector was calibrated at,
10 for OLMo-style runs) this computes, over the weight matrices (ndim >= 2):

  gnorm   sqrt(sum_i ||g_i||^2); pre-clipping if `capture_grads()` ran after
          backward (or the caller passes the pre-clip norm), else the
          gradients the optimizer sees
  gmax    max_i ||g_i|| / median of tensor i's previous 50 logged norms
  stale   sum_i ||g_i||^2 / sum_i sum(v_i), v Adam's exp_avg_sq before the
          update (Molybog et al. 2023: >> 1 when the gradient outruns v)
  uratio  sqrt(sum_i lr_i^2 ||m_i||^2 / mean(v_i)) / ||theta||, after the update
  curv    d log gnorm / (mean uratio of the two logs * step gap)

the definitions of the OLMo telemetry the default calibration was fitted on
(spikewatch.olmo). All are built from sums over tensors, so with a sharded
optimizer (ZeRO) each rank computes partial sums and `RunGuard` all-reduces
them; gmax needs whole tensors and is skipped when sharded.

Every step it also records whether all gradients are finite (one fused norm
over the gradients, skipped when the caller passes the gradient norm).

Several optimizer.step() calls between two `step_boundary()` calls form one
training step (ZeRO-1/2 steps the base optimizer once per parameter group);
their partial sums add up.
"""

from __future__ import annotations

import math
import statistics

import torch


def _norms64(ts) -> list[float]:
    if not ts:
        return []
    return torch.stack([torch.linalg.vector_norm(t.detach(), dtype=torch.float64) for t in ts]).cpu().tolist()


class OptimStats:
    def __init__(self, optimizer, every: int = 10, gmax_window: int = 50, sharded: bool = False):
        self.opt = optimizer
        self.every = max(1, int(every))
        self.gmax_window = gmax_window
        self.sharded = sharded
        self.n = 0                      # training steps seen (with at least one optimizer step)
        self._pre_clip: dict[int, float] | None = None
        self._hist: dict[int, list[float]] = {}
        self.partials: dict[str, float] | None = None   # this step's partial sums (stats steps only)
        self.gmax: float | None = None
        self.grad_finite: bool | None = None
        self.stepped = False
        self.external_grad_norm = False
        self._prev_gnorm: float | None = None
        self._prev_u: float | None = None
        self._prev_step: int | None = None
        self._boundary = True
        self._depth = 0
        self._call_mats: list = []
        self._finite_flags: list = []
        self._ratios: list[float] = []
        self._hooks = [optimizer.register_step_pre_hook(self._pre), optimizer.register_step_post_hook(self._post)]

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()

    def step_boundary(self) -> None:
        self._depth = 0
        self._boundary = True

    def reset_history(self) -> None:
        self._prev_gnorm = self._prev_u = self._prev_step = None

    def _is_matrix(self, p) -> bool:
        return p.ndim >= 2 or self.sharded  # sharded: flat partitions, shapes unknown

    def is_stats_step(self, n: int | None = None) -> bool:
        n = self.n + 1 if n is None else n
        return n % self.every == 0

    def capture_grads(self) -> None:
        """Per-tensor gradient norms before clipping (call after backward)."""
        if not self.is_stats_step() or self.sharded:
            return
        ps = [p for g in self.opt.param_groups for p in g["params"] if self._is_matrix(p) and p.grad is not None]
        self._pre_clip = dict(zip(map(id, ps), _norms64([p.grad for p in ps])))

    def _begin(self) -> None:
        self._boundary = False
        self.n += 1
        self.stepped = True
        self.grad_finite = None if self.external_grad_norm else True
        self._finite_flags = []
        self._ratios = []
        self.partials = ({"G2": 0.0, "G2_pre": 0.0, "V": 0.0, "LMV": 0.0, "P2": 0.0}
                         if self.is_stats_step(self.n) else None)

    def _pre(self, opt, args, kwargs):
        self._depth += 1
        if self._depth > 1:
            return
        if self._boundary:
            self._begin()
        grads = [p.grad for g in opt.param_groups for p in g["params"] if p.grad is not None]
        if not self.external_grad_norm and grads:
            ns = torch._foreach_norm([t.detach() for t in grads])
            ok = torch.isfinite(torch.stack([n.float() for n in ns])).all()  # stays on the device
            self._finite_flags.append(ok)
        self._call_mats = []
        if self.partials is None:
            return
        mats, vs = [], []
        for group in opt.param_groups:
            for p in group["params"]:
                if not self._is_matrix(p) or p.grad is None:
                    continue
                v = opt.state.get(p, {}).get("exp_avg_sq")
                mats.append((p, group))
                vs.append(v.detach().sum(dtype=torch.float64) if v is not None else None)
        g_now = _norms64([p.grad for p, _ in mats])
        sc = getattr(opt, "grad_scale", None)  # fused optimizer + GradScaler: the gradients are still scaled
        if sc is not None and g_now:
            inv = 1.0 / float(sc)
            g_now = [g * inv for g in g_now]
        v_now = [float(x) for x in torch.stack([x for x in vs if x is not None]).cpu().tolist()] if any(
            x is not None for x in vs) else []
        P = self.partials
        P["G2"] += sum(g * g for g in g_now)
        P["V"] += sum(v_now) if len(v_now) == len(vs) else math.nan
        pre = self._pre_clip or {}
        for (p, _), g in zip(mats, g_now):
            gp = pre.get(id(p), g)
            P["G2_pre"] += gp * gp
            if self.sharded:
                continue
            h = self._hist.setdefault(id(p), [])
            if not math.isfinite(gp):
                self._ratios.append(math.inf)
                continue
            if len(h) >= 10:
                self._ratios.append(gp / max(statistics.median(h), 1e-30))
            h.append(gp)
            if len(h) > self.gmax_window:
                h.pop(0)
        self._call_mats = mats

    def _post(self, opt, args, kwargs):
        self._depth = max(0, self._depth - 1)
        if self._depth > 0 or self.partials is None or not self._call_mats:
            return
        vals, lrs = [], []
        for p, group in self._call_mats:
            st = opt.state.get(p, {})
            m, v = st.get("exp_avg"), st.get("exp_avg_sq")
            if m is None or v is None:
                continue
            lr = group.get("lr", 0.0)
            lrs.append(float(lr.item() if torch.is_tensor(lr) else lr))
            vals += [torch.linalg.vector_norm(m.detach(), dtype=torch.float64) ** 2,
                     v.detach().mean(dtype=torch.float64), torch.linalg.vector_norm(p.detach(), dtype=torch.float64) ** 2]
        if not vals:
            return
        got = torch.stack([x.to(vals[0].device) for x in vals]).cpu().tolist()
        P = self.partials
        for lr, m2, vm, p2 in zip(lrs, got[0::3], got[1::3], got[2::3]):
            P["LMV"] += lr * lr * m2 / max(vm, 1e-30)
            P["P2"] += p2
        self._call_mats = []

    def local_gmax(self) -> float | None:
        return max(self._ratios) if self._ratios else None

    def finish(self, step: int, partials: dict | None, gmax: float | None = None,
               gnorm_override: float | None = None) -> dict:
        """Signals for this step from (possibly all-reduced) partial sums; {} off the cadence."""
        P = partials
        self.partials = None
        self._pre_clip = None
        if P is None:
            return {}
        out = {}
        g2 = P.get("G2_pre", P["G2"])
        gnorm = gnorm_override if gnorm_override is not None else (math.sqrt(g2) if g2 >= 0 else math.nan)
        out["gnorm"] = gnorm
        if gmax is not None:
            out["gmax"] = gmax
        if P["V"] > 0:
            out["stale"] = P["G2"] / P["V"]
        u = None
        if P["P2"] > 0 and P["LMV"] > 0 and math.isfinite(P["LMV"]):
            u = math.sqrt(P["LMV"]) / math.sqrt(P["P2"])
            out["uratio"] = u
        if (u is not None and self._prev_u is not None and self._prev_gnorm and math.isfinite(gnorm) and gnorm > 0
                and self._prev_step is not None):
            disp = (u + self._prev_u) / 2 * max(step - self._prev_step, 1)
            out["curv"] = (math.log(gnorm) - math.log(self._prev_gnorm)) / max(disp, 1e-12)
        if math.isfinite(gnorm) and gnorm > 0:
            self._prev_gnorm, self._prev_u, self._prev_step = gnorm, u, step
        return out

    def take_step_flags(self) -> tuple[bool, bool | None]:
        """(an optimizer step ran since the last call, gradients finite)"""
        s, f = self.stepped, self.grad_finite
        if f is not None and self._finite_flags:
            f = bool(torch.stack([x.to("cpu") for x in self._finite_flags]).all())
        self.stepped, self.grad_finite, self._finite_flags = False, None, []
        return s, f
