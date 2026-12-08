"""How likely is a fault inside an optimizer step to be caught? Theory vs measurement.

    python examples/sampling_detection.py --out runs/sampling_detection.json

A fault *between* steps (memory corruption of a resting tensor) is caught by exact
checks, whatever its size above one ulp. A fault *inside* a step that leaves the
moments consistent (the step writes slightly wrong weights) is visible only to the
sampled float64 recomputation of the update: k = 8 tensors per step (shuffled
round-robin), s = 64 random elements in each. For a one-step fault on a fraction f
of one tensor's elements, chosen uniformly among the N tensors:

    P(detect) = (k / N) * (1 - (1 - f)^s)          (indices drawn with replacement)

A fault that persists on one tensor is caught when that tensor's turn comes: within
one round-robin cycle of ceil(N / k) steps, two if it starts mid-cycle.

Measured here on three models, CPU, AdamW, integrity every step:
  transient   a fault every 3rd step: the step's weight write for a random tensor is
              x (1 + 1e-3) on all its elements, on 1% of them, or on one element
  persistent  a random tensor's weights are written x (1 + 1e-3) on every step from a
              random start until detected: steps to detection
  momentum    one exponent bit of one momentum element flips inside the step: the sum
              invariants catch it without sampling (contrast)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402
from demo_gpt import GPT  # noqa: E402
from runguard.integrity import AdamIntegrity  # noqa: E402
from validate_integrity import Net  # noqa: E402

K, S = 8, 64


def clopper(k, n):
    from scipy.stats import beta
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


class Faulty(torch.optim.AdamW):
    plan = None   # (param, flat indices or None for all, kind) applied inside the next step

    def step(self, closure=None):
        out = super().step(closure)
        if self.plan is not None:
            p, idx, kind = self.plan
            with torch.no_grad():
                if kind == "w_scale":
                    flat = p.view(-1)
                    if idx is None:
                        flat.mul_(1 + 1e-3)
                    else:   # an index write: flat[idx].mul_() would scale a copy
                        flat[idx] = flat[idx] * (1 + 1e-3)
                elif kind == "m_expbit":
                    m = self.state[p]["exp_avg"].view(-1)
                    m[idx[0]: idx[0] + 1].view(torch.int32).bitwise_xor_(1 << 30)
            self.plan = None
        return out


def make(name, seed):
    torch.manual_seed(seed)
    if name == "net9":
        model = Net()
        teacher = Net()

        def loss_fn(gen):
            idx = torch.randint(0, 512, (32, 8), generator=gen)
            with torch.no_grad():
                y = teacher(idx)
            return ((model(idx) - y) ** 2).mean()
    else:
        L = {"gpt37": 4, "gpt101": 12}[name]
        model = GPT(d=128, L=L, h=4, T=64)

        def loss_fn(gen):
            xy = torch.randint(0, 256, (8, 65), generator=gen)
            return F.cross_entropy(model(xy[:, :-1]).reshape(-1, 256), xy[:, 1:].reshape(-1))
    opt = Faulty(model.parameters(), lr=1e-3, weight_decay=0.1)
    names = {id(p): n for n, p in model.named_parameters()}
    integ = AdamIntegrity(opt, names, every=1, sample_tensors=K, sample_size=S, seed=seed)
    return model, opt, integ, loss_fn


def train_step(model, opt, integ, loss_fn, gen):
    opt.zero_grad(set_to_none=True)
    loss_fn(gen).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    before = len(integ.violations)
    opt.step()
    integ.flush()
    return integ.violations[before:]


def transient(name, frac, faults, seed=0):
    model, opt, integ, loss_fn = make(name, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    rng = torch.Generator().manual_seed(seed + 2)
    params = [p for p in model.parameters()]
    N = len(params)
    for _ in range(5):
        train_step(model, opt, integ, loss_fn, gen)
    hits = sampled = theory = 0.0
    det = 0
    for t in range(faults * 3):
        fault = t % 3 == 0
        if fault:
            p = params[int(torch.randint(0, N, (1,), generator=rng))]
            n = p.numel()
            if frac == "all":
                idx, f = None, 1.0
            elif frac == "one":
                idx, f = torch.randint(0, n, (1,), generator=rng), 1 / n
            else:
                m = max(1, round(float(frac) * n))
                idx, f = torch.randperm(n, generator=rng)[:m], m / n
            opt.plan = (p, idx, "w_scale")
            theory += (K / N) * (1 - (1 - f) ** min(S, n))
        new = train_step(model, opt, integ, loss_fn, gen)
        if fault:
            was = any(q is p for q in integ.last_sampled)
            sampled += was
            if new:
                det += 1
        elif new:
            raise RuntimeError(f"false violation at a clean step: {new[0]}")
    lo, hi = clopper(det, faults)
    return {"model": name, "tensors": N, "fault": f"w_scale x(1+1e-3), {frac}", "faults": faults,
            "detected": det, "rate": det / faults, "ci95": [lo, hi], "theory": theory / faults,
            "target_sampled_rate": sampled / faults}


def persistent(name, trials, seed=0):
    model, opt, integ, loss_fn = make(name, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    rng = torch.Generator().manual_seed(seed + 3)
    params = [p for p in model.parameters()]
    N = len(params)
    cycle = math.ceil(N / K)
    for _ in range(5):
        train_step(model, opt, integ, loss_fn, gen)
    lat = []
    for _ in range(trials):
        for _ in range(int(torch.randint(0, cycle + 1, (1,), generator=rng))):   # random phase
            train_step(model, opt, integ, loss_fn, gen)
        p = params[int(torch.randint(0, N, (1,), generator=rng))]
        for k in range(1, 4 * cycle + 1):
            opt.plan = (p, None, "w_scale")
            if train_step(model, opt, integ, loss_fn, gen):
                lat.append(k)
                break
        else:
            lat.append(None)
    got = [x for x in lat if x is not None]
    return {"model": name, "tensors": N, "cycle_steps": cycle, "bound_steps": 2 * cycle - 1, "trials": trials,
            "missed": len(lat) - len(got), "mean_steps": sum(got) / len(got) if got else None,
            "max_steps": max(got) if got else None, "theory_mean_steps": (N / K + 1) / 2 if N > K else 1.0}


def momentum(name, faults, seed=0):
    model, opt, integ, loss_fn = make(name, seed)
    gen = torch.Generator().manual_seed(seed + 1)
    rng = torch.Generator().manual_seed(seed + 4)
    params = [p for p in model.parameters()]
    for _ in range(5):
        train_step(model, opt, integ, loss_fn, gen)
    det = 0
    checks = set()
    for _ in range(faults):
        p = params[int(torch.randint(0, len(params), (1,), generator=rng))]
        opt.plan = (p, [int(torch.randint(0, p.numel(), (1,), generator=rng))], "m_expbit")
        new = train_step(model, opt, integ, loss_fn, gen)
        det += bool(new)
        checks |= {v.check for v in new}
        # the flipped element is now a huge momentum: put it back so the next fault starts clean
        st = opt.state[p]["exp_avg"]
        with torch.no_grad():
            st.copy_(torch.nan_to_num(st, posinf=0.0, neginf=0.0).clamp_(-1, 1))
        integ.reset()
        train_step(model, opt, integ, loss_fn, gen)
    lo, hi = clopper(det, faults)
    return {"model": name, "fault": "one momentum element, exponent bit 30, inside the step", "faults": faults,
            "detected": det, "rate": det / faults, "ci95": [lo, hi], "checks": sorted(checks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faults", type=int, default=400)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--models", default="net9,gpt37,gpt101")
    ap.add_argument("--out", default="runs/sampling_detection.json")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    res = {"k": K, "s": S, "transient": [], "persistent": [], "momentum": []}
    t0 = time.time()
    for name in a.models.split(","):
        for frac in ("all", "0.01", "one"):
            r = transient(name, frac, a.faults)
            res["transient"].append(r)
            print(f"{name} transient {frac:5s}: {r['detected']}/{r['faults']} = {r['rate']:.3f} "
                  f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}], theory {r['theory']:.3f}, target sampled "
                  f"{r['target_sampled_rate']:.3f}  {time.time() - t0:.0f}s", flush=True)
        r = persistent(name, a.trials)
        res["persistent"].append(r)
        print(f"{name} persistent: mean {r['mean_steps']:.2f} steps (theory {r['theory_mean_steps']:.2f}), max "
              f"{r['max_steps']} (bound {r['bound_steps']}), missed {r['missed']}/{r['trials']}  "
              f"{time.time() - t0:.0f}s", flush=True)
        r = momentum(name, a.faults // 4)
        res["momentum"].append(r)
        print(f"{name} momentum one element: {r['detected']}/{r['faults']} {r['checks']}  {time.time() - t0:.0f}s",
              flush=True)
    res["provenance"] = provenance()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
