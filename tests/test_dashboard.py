import copy
import json
import re

import pytest
import torch

from runguard import Config, RunGuard, cli
from runguard.dashboard import collect, watch, write_dashboard


def inmem(c):
    """Checkpoints kept in memory, registered with on_checkpoint(): no complete state, no file
    hash. Enforce mode recovers only to complete, hashed checkpoints (require_complete_target),
    so these tests, about other things, opt out."""
    c.policy.require_complete_target = False
    return c


EVIL = 'x</script><img src=x onerror=alert(1)>'


def _run(tmp_path, name="dash", steps=1500, blow=600, close=True):
    """A run with one rollback: lr blow-up at step `blow`, restore, re-run to the end."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    w = torch.randn(16, 1)
    log = tmp_path / "a.jsonl"
    g = RunGuard(model, opt, inmem(Config.small_run(burn_in=300, stats_every=5, mode="enforce")), audit_path=log,
                 run_name=name)
    gen = torch.Generator().manual_seed(1)
    store, step, restored = {}, 0, False
    while step < steps:
        x = torch.randn(32, 16, generator=gen)
        loss = torch.nn.functional.mse_loss(model(x), x @ w + 0.3 * torch.randn(32, 1, generator=gen))
        opt.zero_grad()
        loss.backward()
        g.after_backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9)
        if step == blow and not restored:
            for grp in opt.param_groups:
                grp["lr"] = 0.5
        opt.step()
        d = g.step(loss, step, grad_norm=gn)
        if d.halt:
            m, o = store[d.rollback_to["path"]]
            model.load_state_dict(m)
            opt.load_state_dict(o)
            for grp in opt.param_groups:
                grp["lr"] = 3e-3
            g.on_resume(d.rollback_to["step"], d.rollback_to["path"])
            step, restored = d.rollback_to["step"] + 1, True
            continue
        if step % 100 == 0 and step > 0:
            g.on_checkpoint(step, f"ckpt/{step}")
            store[f"ckpt/{step}"] = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()))
        step += 1
    if close:
        g.close(report=False)
    else:
        g._flush()
    return log


def _data(page: str) -> dict:
    m = re.search(r'<script type="application/json" id="rg-data">(.*?)</script>', page, re.S)
    return json.loads(m.group(1))


@pytest.fixture(scope="module")
def rollback_log(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("dash"), name=EVIL)


def test_dashboard_separates_the_kept_run_from_rolled_back_steps(rollback_log, tmp_path):
    log = rollback_log
    out = write_dashboard(log, tmp_path / "d.html")
    page = out.read_text(encoding="utf-8")
    d = _data(page)
    c = collect(log)
    restore = c["resumes"][0]["step"]
    # every step from the restore point on appears twice: once rolled back, once kept
    rolled = [s for s, k in zip(d["step"], d["kept"]) if not k]
    assert rolled and min(rolled) == restore + 1
    kept = [s for s, k in zip(d["step"], d["kept"]) if k]
    assert kept == sorted(kept) and kept[-1] == 1499 and len(set(kept)) == len(kept)
    assert len(d["step"]) == len(kept) + len(rolled)
    # the rollback incident is shaded, and its events sit on the rolled-back segment (before the restore)
    band = next(b for b in d["bands"] if b["level"] == "serious")
    assert band["start"] >= 600 and band["label"].endswith("rollback")
    decided = [e for e in d["events"] if e[2].startswith("recommendation: rollback")]
    assert decided and decided[0][1] == 0
    assert any(e[2].startswith("restored") and e[1] == 1 for e in d["events"])
    # tiles and tables
    assert "Verified" in page and "replay reproduces all" in page
    assert "Healthy: continue training" in page
    assert "divergence" in page and "Restores" in page and "complete" in page
    # light and dark palettes, a hover layer and a table view are all in the page
    assert "--series-1: #257de0" in page and "--series-1: #338ced" in page
    assert "pointermove" in page and "Table view" in page


def test_dashboard_escapes_untrusted_text(rollback_log, tmp_path):
    page = write_dashboard(rollback_log, tmp_path / "d.html").read_text(encoding="utf-8")
    assert "<img src=x" not in page
    assert page.count("</script>") == 2   # the data block and the code block
    assert "&lt;/script&gt;&lt;img" in page


def test_watch_reloads_until_the_log_is_closed(rollback_log, tmp_path):
    log = _run(tmp_path, steps=200, blow=None, close=False)
    out = watch(log, tmp_path / "w.html", every=5, max_iter=1)
    page = out.read_text(encoding="utf-8")
    assert '<meta http-equiv="refresh" content="5">' in page and "live: the log is not closed yet" in page
    assert "decisions are replayed when the log closes" in page   # replay is skipped while the run is live
    assert cli.main(["dashboard", str(rollback_log), "-o", str(tmp_path / "c.html"), "--watch", "1"]) == 0
    closed_page = (tmp_path / "c.html").read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' not in closed_page and "replay reproduces all" in closed_page


def test_every_command_reads_a_gzipped_log(rollback_log, tmp_path, capsys):
    """Published logs are gzipped (results/**/runguard.jsonl.gz): each command reads them as they are,
    and default output names drop the .gz."""
    import gzip
    import shutil
    gz = tmp_path / "runguard.jsonl.gz"
    with open(rollback_log, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    assert cli.main(["verify", str(gz)]) == 0
    assert cli.main(["replay", str(gz)]) == 0
    assert cli.main(["status", str(gz)]) == 0
    assert cli.main(["dashboard", str(gz)]) == 0 and (tmp_path / "runguard.html").is_file()
    assert cli.main(["report", str(gz)]) == 0 and (tmp_path / "runguard.report.md").is_file()
    assert not list(tmp_path.glob("*.gz.*")) and not list(tmp_path.glob("*.jsonl.html"))
    plain, packed = collect(rollback_log), collect(gz)
    assert packed["verify"] == plain["verify"] and packed["replay"] == plain["replay"]
    assert packed["rows"] == plain["rows"] and packed["decisions"] == plain["decisions"]


def test_a_missing_log_is_a_usage_error(tmp_path, capsys):
    for cmd in ("verify", "replay", "report", "status", "dashboard"):
        with pytest.raises(SystemExit) as e:
            cli.main([cmd, str(tmp_path / "nope.jsonl")])
        assert e.value.code == 2
        assert "no such audit log" in capsys.readouterr().err
