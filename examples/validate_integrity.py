"""Validation matrix for the optimizer-state integrity checks.

    python examples/validate_integrity.py --device cuda --out runs/integrity_matrix.json

For every configuration (optimizer x implementation x precision x gradient
accumulation x weight decay, on CPU and CUDA):

  clean    200 training steps with nothing injected: every violation is a
           false positive
  faults   one short run per fault, injected after optimizer step 50; detected
           if a violation is raised at step 51 (between steps) or 51 (inside the
           step that runs at 51)

Faults (on the 512x512 matrix fc2.weight unless noted):
  m_expbit_between      one exponent bit of one exp_avg element flips (between steps)
  v_x1000_between       one exp_avg_sq element x1000 (between steps)
  p_expbit_between      one exponent bit of one weight flips (between steps)
  p_mantissa_between    mantissa bit 16 of one weight flips (relative change 2^-7)
  p_lsb_between         the lowest mantissa bit of one weight flips (one ulp: the floor)
  m_scale_inside_1e-3   the step writes exp_avg x (1 + 1e-3) for the whole tensor
  m_scale_inside_1e-6   ... x (1 + 1e-6)
  p_scale_inside_1e-4   the step writes the weights x (1 + 1e-4) (moments correct)
  lr_x2_inside          the step applies twice the learning rate (moments correct)

The in-step sum invariants see moment corruption; the sampled recomputation of
the update (8 tensors x 64 elements per step) sees parameter-update faults
(wrong lr, corrupted weights) that leave the moments intact, in the tensors it
samples: a one-step fault confined to one tensor is caught with probability
min(1, 8 / number of tensors) (8/9 here). The log marks such a miss "s".
With AMP fp16, a corruption that makes every later step overflow is caught by
check_idle(): the optimizer skips the step, so the state must be unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import provenance  # noqa: E402
from runguard.integrity import AdamIntegrity  # noqa: E402


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(512, 64)
        self.fc1 = nn.Linear(64, 512)
        self.ln = nn.LayerNorm(512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 1)

    def forward(self, idx):
        x = self.emb(idx).mean(1)
        x = torch.nn.functional.gelu(self.ln(self.fc1(x)))
        return self.fc3(torch.nn.functional.gelu(self.fc2(x)))


FAULTS = ["m_expbit_between", "v_x1000_between", "p_expbit_between", "p_mantissa_between", "p_lsb_between",
          "m_scale_inside_1e-3", "m_scale_inside_1e-6", "p_scale_inside_1e-4", "lr_x2_inside"]
INJECT = 50


def flip(t: torch.Tensor, k: int, bit: int) -> None:
    v = t.detach().view(-1)[k: k + 1]
    if t.dtype == torch.float32:
        v.view(torch.int32).bitwise_xor_(1 << bit)
    elif t.dtype in (torch.bfloat16, torch.float16):
        v.view(torch.int16).bitwise_xor_(1 << bit)
    else:
        v.view(torch.int64).bitwise_xor_(1 << bit)


def expbit(dt):   # an exponent bit that makes a small number huge
    return {torch.float32: 30, torch.bfloat16: 14, torch.float16: 14, torch.float64: 62}[dt]


def mantbit(dt, which):
    lsb, hi = {torch.float32: (0, 16), torch.bfloat16: (0, 4), torch.float16: (0, 7), torch.float64: (0, 45)}[dt]
    return lsb if which == "lsb" else hi


def make_opt(cfg, params):
    cls = getattr(torch.optim, cfg["opt"])
    kw = {"lr": cfg.get("lr", 1e-3), "weight_decay": cfg.get("wd", 0.1)}
    if cfg["impl"] == "for":
        kw["foreach"] = False
    elif cfg["impl"] == "foreach":
        kw["foreach"] = True
    elif cfg["impl"] == "fused":
        kw["fused"] = True
    kw.update(cfg.get("extra", {}))
    inside = cfg.get("_inside")

    class Faulty(cls):
        n = 0

        def step(self, closure=None):
            Faulty.n += 1
            hit = inside is not None and Faulty.n == INJECT + 1
            if hit and inside == "lr_x2_inside":
                saved = [g["lr"] for g in self.param_groups]
                for g in self.param_groups:
                    g["lr"] = g["lr"] * 2
            out = super().step(closure)
            if hit:
                w = cfg["_target"]
                st = self.state[w]
                if inside == "lr_x2_inside":
                    for g, lr in zip(self.param_groups, saved):
                        g["lr"] = lr
                elif inside.startswith("m_scale_inside"):
                    st["exp_avg"].mul_(1 + float(inside.rsplit("_", 1)[1]))
                elif inside.startswith("p_scale_inside"):
                    w.data.mul_(1 + float(inside.rsplit("_", 1)[1]))
            return out

    return Faulty(params, **kw)


def run(cfg, steps, fault=None, seed=0):
    dev = torch.device(cfg["device"])
    torch.manual_seed(seed)
    model = Net().to(dev)
    if cfg["prec"] == "bf16_params":
        model = model.to(torch.bfloat16)
    teacher = Net().to(dev)
    names = {id(p): n for n, p in model.named_parameters()}
    c = dict(cfg)
    c["_target"] = model.fc2.weight
    c["_inside"] = fault if fault and fault.endswith("inside") or (fault and "_inside_" in fault) else None
    opt = make_opt(c, model.parameters())
    integ = AdamIntegrity(opt, names, every=1, seed=seed)
    scaler = torch.amp.GradScaler(cfg["device"], init_scale=2.0 ** 14) if cfg["prec"] == "amp_fp16" else None
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    accum = cfg.get("accum", 2)
    first_bad = None
    target_sampled = None
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            idx = torch.randint(0, 512, (64, 8), generator=gen).to(dev)
            with torch.no_grad():
                y = teacher(idx).float()
            ctx = (torch.autocast(cfg["device"], dtype=torch.float16 if cfg["prec"] == "amp_fp16" else torch.bfloat16)
                   if cfg["prec"] in ("amp_fp16", "amp_bf16") else torch.autocast(cfg["device"], enabled=False))
            with ctx:
                loss = ((model(idx).float() - y) ** 2).mean() / accum
            (scaler.scale(loss) if scaler else loss).backward()
        if scaler is not None:
            if cfg.get("unscale", True):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            n0 = integ.n
            scaler.step(opt)
            scaler.update()
            if integ.n == n0:          # skipped on overflow (RunGuard.step does the same)
                integ.check_idle()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step == INJECT + 1:   # was the faulted tensor among the ones recomputed at the faulty step?
            target_sampled = (None if integ.update_rule is None else   # no recomputation for this update rule
                              any(p is model.fc2.weight for p in integ.last_sampled))
        if fault and step == INJECT and not c["_inside"]:
            w = model.fc2.weight
            st = opt.state[w]
            with torch.no_grad():
                if fault == "m_expbit_between":
                    flip(st["exp_avg"], 1234, expbit(st["exp_avg"].dtype))
                elif fault == "v_x1000_between":  # Adamax keeps exp_inf instead
                    st["exp_avg_sq" if "exp_avg_sq" in st else "exp_inf"].view(-1)[1234] *= 1000
                elif fault == "p_expbit_between":
                    flip(w, 1234, expbit(w.dtype))
                elif fault == "p_mantissa_between":
                    flip(w, 1234, mantbit(w.dtype, "hi"))
                elif fault == "p_lsb_between":
                    flip(w, 1234, mantbit(w.dtype, "lsb"))
        if integ.violations and first_bad is None:
            first_bad = integ.violations[0]
    integ.flush()
    vs = integ.violations
    return {"violations": len(vs), "checked": integ.checked_steps, "sampled": integ.sampled_elements,
            "target_sampled": target_sampled,
            "first": None if not vs else {"step": vs[0].step, "check": vs[0].check, "param": vs[0].param,
                                          "x_tol": round(vs[0].rel_error, 3)},
            "checks": sorted({v.check for v in vs})}


def configs(device):
    out = []
    fused_ok = {"Adam", "AdamW"}
    for opt in ["Adam", "AdamW", "NAdam", "RAdam", "Adamax"]:
        for impl in ["for", "foreach"] + (["fused"] if opt in fused_ok else []):
            out.append({"opt": opt, "impl": impl, "prec": "fp32"})
    out += [{"opt": "Adam", "impl": "foreach", "prec": "fp32", "extra": {"amsgrad": True}},
            {"opt": "AdamW", "impl": "foreach", "prec": "fp32", "extra": {"maximize": True}},
            {"opt": "Adam", "impl": "foreach", "prec": "fp32", "wd": 0.0},
            {"opt": "NAdam", "impl": "foreach", "prec": "fp32", "extra": {"decoupled_weight_decay": True}},
            {"opt": "AdamW", "impl": "foreach", "prec": "fp32", "accum": 1},
            {"opt": "AdamW", "impl": "foreach", "prec": "fp32", "accum": 8}]
    precs = ["amp_bf16", "bf16_params"] + (["amp_fp16"] if device == "cuda" else [])
    for prec in precs:
        for opt in ["Adam", "AdamW"]:
            for impl in ["foreach", "fused"]:
                out.append({"opt": opt, "impl": impl, "prec": prec})
    if device == "cuda":
        out += [{"opt": "AdamW", "impl": "fused", "prec": "amp_fp16", "unscale": False},
                {"opt": "AdamW", "impl": "foreach", "prec": "amp_fp16", "unscale": False}]
    for c in out:
        c["device"] = device
        c["name"] = (f"{device}/{c['opt']}/{c['impl']}/{c['prec']}" + "".join(f"/{k}={v}" for k, v in c.get(
            "extra", {}).items()) + (f"/wd={c['wd']}" if "wd" in c else "") + (f"/accum={c['accum']}" if "accum" in c
            else "") + ("/no_unscale" if c.get("unscale") is False else ""))
    return out


def summarize(paths) -> str:
    """Markdown table of one or more result files: configurations with the same
    outcome are grouped; x detected at the faulty step, . missed, s missed while
    the faulted tensor was not in that step's sample."""
    groups: dict = {}
    for path in paths:
        d = json.loads(Path(path).read_text())
        for row in d["results"]:
            if "unsupported" in row:
                continue
            dev, opt, impl, prec, *rest = row["config"].split("/")
            sampled_rule = opt in ("Adam", "AdamW")
            pat = "".join("x" if r["detected"] else ("s" if r.get("target_sampled") is False and sampled_rule else ".")
                          for r in (row["faults"][f] for f in d["faults"]))
            fam = "Adam, AdamW" if sampled_rule else opt
            key = (fam, prec, pat)
            g = groups.setdefault(key, {"configs": [], "clean": 0, "steps": 0})
            g["configs"].append("/".join([dev, opt, impl] + rest))
            g["clean"] += row["clean"]["violations"]
            g["steps"] += row["clean"]["checked"]
    hdr = ("| optimizer | precision | configurations | clean violations / checked steps | "
           + " | ".join(f"`{f}`" for f in FAULTS) + " |")
    out = [hdr, "|" + "---|" * (4 + len(FAULTS))]
    for (fam, prec, pat), g in sorted(groups.items(), key=lambda kv: (kv[0][0] != "Adam, AdamW", kv[0][1], kv[0][0])):
        devs = sorted({c.split("/")[0] for c in g["configs"]})
        fam = ", ".join(sorted({c.split("/")[1] for c in g["configs"]}))
        out.append(f"| {fam} | {prec} | {len(g['configs'])} ({', '.join(devs)}) | {g['clean']} / {g['steps']:,} | "
                   + " | ".join({"x": "yes", ".": "no", "s": "not sampled"}[c] for c in pat) + " |")
    return chr(10).join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize", nargs="+", metavar="RESULTS_JSON", help="print the Markdown table and exit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--clean-steps", type=int, default=200)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="runs/integrity_matrix.json")
    a = ap.parse_args()
    if a.summarize:
        print(summarize(a.summarize))
        return
    torch.set_num_threads(a.threads)
    results = []
    t0 = time.time()
    for cfg in configs(a.device):
        row = {"config": cfg["name"]}
        try:
            row["clean"] = run(cfg, a.clean_steps)
        except (RuntimeError, ValueError) as e:  # an implementation this build does not support
            row["unsupported"] = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
            results.append(row)
            print(f"{cfg['name']}: unsupported ({row['unsupported']})", flush=True)
            continue
        row["faults"] = {}
        for f in FAULTS:
            r = run(cfg, INJECT + 3, fault=f)
            r["detected"] = r["first"] is not None and r["first"]["step"] in (INJECT + 1,)
            r["false_before"] = r["first"] is not None and r["first"]["step"] <= INJECT
            row["faults"][f] = r
        results.append(row)
        # x detected; . missed; s missed while the faulted tensor was not in that step's sample
        det = "".join("x" if r["detected"] else ("s" if r["target_sampled"] is False else ".")
                      for r in (row["faults"][f] for f in FAULTS))
        print(f"{cfg['name']}: clean violations {row['clean']['violations']} / {row['clean']['checked']} steps, "
              f"faults [{det}] {time.time() - t0:.0f}s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"device": a.device, "clean_steps": a.clean_steps, "faults": FAULTS,
                                       "results": results, "provenance": provenance()}, indent=1))


if __name__ == "__main__":
    main()
