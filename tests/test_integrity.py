import copy

import pytest
import torch

from runguard.integrity import AdamIntegrity, compare_fingerprints


def model_and_data(seed=0):
    torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4))
    frozen = torch.nn.Parameter(torch.randn(3))  # in the optimizer, never gets a gradient
    x, y = torch.randn(64, 16), torch.randn(64, 4)
    return m, frozen, x, y


def train(opt_factory, steps=150, corrupt=None, every=1, clip=0.5):
    m, frozen, x, y = model_and_data()
    params = list(m.parameters()) + [frozen]
    opt = opt_factory(params)
    names = {id(p): n for n, p in m.named_parameters()} | {id(frozen): "frozen"}
    guard = AdamIntegrity(opt, names, every=every)
    for step in range(1, steps + 1):
        i = torch.randint(0, 64, (16,))
        loss = ((m(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
        if corrupt is not None:
            corrupt(step, opt, params)
        opt.step()
    return guard


OPTIMIZERS = {
    "adam": lambda ps: torch.optim.Adam(ps, lr=1e-2),
    "adam_l2_wd": lambda ps: torch.optim.Adam(ps, lr=1e-2, weight_decay=0.1),
    "adamw": lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95)),
    "adamw_foreach_off": lambda ps: torch.optim.AdamW(ps, lr=1e-2, foreach=False),
    "adam_amsgrad_maximize": lambda ps: torch.optim.Adam(ps, lr=1e-3, amsgrad=True, maximize=True),
    "nadam": lambda ps: torch.optim.NAdam(ps, lr=1e-2, weight_decay=0.01),
    "radam": lambda ps: torch.optim.RAdam(ps, lr=1e-2),
    "adamax": lambda ps: torch.optim.Adamax(ps, lr=1e-2),
}


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_clean_training_raises_nothing(name):
    g = train(OPTIMIZERS[name])
    assert g.violations == [] and g.checked_steps == 150 and g.last_clean_step == 150


def test_sgd_gets_between_step_checks_only():
    g = train(lambda ps: torch.optim.SGD(ps, lr=1e-2, momentum=0.9))
    assert g.violations == [] and not g.in_step_supported


def state_of(opt, params, i=0):
    return opt.state[params[i]]


@pytest.mark.parametrize("what,check", [
    (lambda st, p: st["exp_avg"].mul_(50.0), "between_exp_avg"),                       # momentum x M
    (lambda st, p: st["exp_avg_sq"].div_(1e4), "between_exp_avg_sq"),                   # second moment shrunk
    (lambda st, p: st["exp_avg"].view(-1)[:1].view(torch.int32).bitwise_xor_(1 << 28), "between_exp_avg"),
    (lambda st, p: p.data.view(-1)[:1].view(torch.int32).bitwise_xor_(1 << 29), "between_param"),
])
def test_corruption_between_steps_is_caught_at_that_step(what, check):
    def corrupt(step, opt, params):
        if step == 80:
            with torch.no_grad():
                what(state_of(opt, params), params[0])
    g = train(OPTIMIZERS["adamw"], corrupt=corrupt)
    assert g.violations and {v.step for v in g.violations} == {80}
    assert g.violations[0].check == check and g.violations[0].param == "0.weight"
    assert g.last_clean_step == 150  # later steps are consistent again (with the corrupted state)


class FaultyAdamW(torch.optim.AdamW):
    """A faulty optimizer kernel: corrupts momentum inside step 60."""
    calls = 0

    def step(self, closure=None):
        out = super().step(closure)
        FaultyAdamW.calls += 1
        if FaultyAdamW.calls == 60:
            p = self.param_groups[0]["params"][2]
            self.state[p]["exp_avg"].mul_(3.0)
        return out


def test_corruption_inside_the_step_is_caught():
    # torch wraps step() with the hook runner per class on first use; an AdamW made
    # first means FaultyAdamW.step -> super().step() runs the hooks twice (nested)
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))])
    FaultyAdamW.calls = 0
    g = train(lambda ps: FaultyAdamW(ps, lr=1e-2))
    # the sum invariant, and the sampled recomputation of the update when it sampled 2.weight
    assert {(v.step, v.check, v.param.split(".exp_avg[")[0]) for v in g.violations} <= {
        (60, "in_step_exp_avg", "2.weight"), (60, "in_step_update_sample", "2.weight")}
    assert (60, "in_step_exp_avg", "2.weight") in [(v.step, v.check, v.param) for v in g.violations]
    assert g.checked_steps == 150


def test_step_that_raises_does_not_wedge_the_checker():
    m, frozen, x, y = model_and_data()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    g = AdamIntegrity(opt)
    boom = opt.register_step_pre_hook(lambda *a: (_ for _ in ()).throw(RuntimeError("oom")))
    loss = ((m(x) - y) ** 2).mean(); loss.backward()
    with pytest.raises(RuntimeError):
        opt.step()
    boom.remove()
    g.outside_step()
    for _ in range(5):
        opt.zero_grad(); ((m(x) - y) ** 2).mean().backward(); opt.step()
    assert g.violations == [] and g.checked_steps == 5


def test_check_every_k_steps():
    def corrupt(step, opt, params):
        if step == 40:  # between steps 39 and 40; checked at step 40 (every=10)
            state_of(opt, params)["exp_avg"].mul_(10)
    g = train(OPTIMIZERS["adam"], corrupt=corrupt, every=10)
    assert g.checked_steps == 15 and [v.step for v in g.violations] == [40]


def test_loading_a_checkpoint_is_not_corruption_and_fingerprints_match():
    m, frozen, x, y = model_and_data()
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=1e-2)
    g = AdamIntegrity(opt)
    snap = None
    for step in range(1, 61):
        loss = ((m(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step == 30:
            fp30 = g.fingerprint()
            assert g.matches_recorded(fp30) is True
            snap = (copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict()))
    m.load_state_dict(snap[0]); opt.load_state_dict(snap[1])   # roll back to step 30
    assert compare_fingerprints(fp30["tensors"], g.fingerprint()["tensors"]) == []
    for _ in range(10):
        loss = ((m(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert g.violations == []
    opt.state[params[0]]["exp_avg"].mul_(2)
    assert compare_fingerprints(fp30["tensors"], g.fingerprint()["tensors"]) != []


def test_nonfinite_gradient_is_not_reported_as_state_corruption():
    def corrupt(step, opt, params):
        if step == 50:
            params[0].grad.view(-1)[0] = float("inf")
    g = train(lambda ps: torch.optim.AdamW(ps, lr=1e-2), corrupt=corrupt, clip=1e9)
    assert 50 in g.nonfinite_grad_steps
    assert all(v.check != "in_step_exp_avg" for v in g.violations)


def test_scheduler_changing_lr_after_each_step_is_not_a_violation():
    """The sampled update recomputation must use the lr the step ran with, not
    the one a scheduler set right after it."""
    m, frozen, x, y = model_and_data()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
    g = AdamIntegrity(opt, sample_tensors=8, sample_size=64)
    for _ in range(40):
        opt.zero_grad(); ((m(x) - y) ** 2).mean().backward(); opt.step(); sched.step()
    g.flush()
    assert g.violations == [] and g.sampled_elements > 0


def test_corruption_during_skipped_steps_is_caught():
    """AMP skips optimizer.step() on overflow; corruption that keeps every later
    step overflowing must still be checked (RunGuard.step calls check_idle)."""
    m, frozen, x, y = model_and_data()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    g = AdamIntegrity(opt)
    for _ in range(5):
        opt.zero_grad(); ((m(x) - y) ** 2).mean().backward(); opt.step()
    assert g.check_idle() == 0                                     # untouched: fine
    with torch.no_grad():
        m[0].weight.view(-1)[3:4].view(torch.int32).bitwise_xor_(1 << 30)
    assert g.check_idle() == 1 and g.violations[-1].check == "between_param"


def test_sampling_covers_every_tensor_once_per_cycle():
    """Shuffled round-robin: with N tensors and k per step, every tensor's update is
    recomputed exactly once in each block of N/k steps (bounded latency for a fault
    that persists)."""
    torch.manual_seed(0)
    m = torch.nn.Sequential(*[torch.nn.Linear(8, 8) for _ in range(6)])   # 12 tensors
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    g = AdamIntegrity(opt, sample_tensors=4, sample_size=4)
    seen = []
    x = torch.randn(16, 8)
    for _ in range(12):
        opt.zero_grad(); m(x).pow(2).mean().backward(); opt.step()
        seen.append({id(p) for p in g.last_sampled})
    g.flush()
    for c in range(4):                                      # 4 cycles of 3 steps
        block = seen[3 * c: 3 * c + 3]
        assert all(len(b) == 4 for b in block)
        assert set().union(*block) == {id(p) for p in m.parameters()}
    assert not g.violations


class Fp32CoefficientAdamW(torch.optim.AdamW):
    """AdamW computing with float32 betas, as torch's fused AdamW does from about 2.10 (found on
    torch 2.11 + CUDA, where the float64 expectation was off by 1.3e-5 relative: 1 - float32(0.999)
    is not 1 - 0.999). `fault(call, opt)`, if set, runs at the end of every step."""
    fault = None
    calls = 0

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            b1, b2 = (torch.tensor(b, dtype=torch.float32) for b in group["betas"])
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] += 1
                g = p.grad
                p.mul_(1 - lr * wd)
                st["exp_avg"].mul_(b1).add_(g * (1 - b1))
                st["exp_avg_sq"].mul_(b2).add_(g * g * (1 - b2))
                bc1, bc2 = 1 - b1 ** st["step"], 1 - b2 ** st["step"]
                p.addcdiv_(st["exp_avg"], st["exp_avg_sq"].sqrt() / bc2.sqrt() + eps, value=float(-lr / bc1))
        Fp32CoefficientAdamW.calls += 1
        if Fp32CoefficientAdamW.fault is not None:
            Fp32CoefficientAdamW.fault(Fp32CoefficientAdamW.calls, self)


def fp32_adamw(ps):
    return Fp32CoefficientAdamW(ps, lr=1e-2, weight_decay=0.1)   # betas (0.9, 0.999)


def test_float32_coefficients_are_a_correct_step(monkeypatch):
    Fp32CoefficientAdamW.fault, Fp32CoefficientAdamW.calls = None, 0
    g = train(fp32_adamw)
    assert g.violations == [] and g.checked_steps == 150 and g.sampled_elements > 0
    # the test can tell: accepting only the float64 coefficients flags these correct steps
    import runguard.integrity as integrity
    monkeypatch.setattr(integrity, "_coefficients", lambda b1, b2: ((b1, b2),))
    flagged = train(fp32_adamw).violations
    assert len(flagged) > 10 and {v.check for v in flagged} <= {"in_step_exp_avg_sq", "in_step_update_sample"}


@pytest.mark.parametrize("fault,check", [
    (lambda st: st["exp_avg"].mul_(3.0), "in_step_exp_avg"),
    (lambda st: st["exp_avg_sq"].mul_(1 + 1e-4), "in_step_exp_avg_sq"),   # 8x the float32 / float64 gap
])
def test_faults_inside_the_step_are_still_caught_with_float32_coefficients(fault, check):
    def corrupt(call, opt):
        if call == 60:
            fault(opt.state[opt.param_groups[0]["params"][2]])
    Fp32CoefficientAdamW.fault, Fp32CoefficientAdamW.calls = corrupt, 0
    try:
        g = train(fp32_adamw)
    finally:
        Fp32CoefficientAdamW.fault = None
    assert (60, check, "2.weight") in [(v.step, v.check, v.param) for v in g.violations]
    assert {v.step for v in g.violations} == {60}
