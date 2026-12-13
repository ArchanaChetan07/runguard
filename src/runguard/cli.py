"""runguard verify | replay | report | status | dashboard | metrics <audit.jsonl | audit.jsonl.gz>

  verify   check the hash chain (exit 1 if broken); --anchor checks it against a hash kept elsewhere
  replay   re-run the decision policy on the logged inputs; exit 1 unless it
           reproduces every logged decision
  report   (re)write the Markdown recovery report (+ PNG if matplotlib)
  status   current recommendation and open incident (exit 2 if action is required),
           plus warnings: rollback-check mismatches, rejected checkpoints, rank stalls / failures
  dashboard  one self-contained HTML page: status, loss / gradient-norm charts with
           incidents, restores and checkpoints, and every table (--watch N: rewrite
           every N seconds until the run closes)
  metrics  what each incident cost (decision latency, discarded steps, recovery time,
           estimated GPU-hours) and every event that needed a person (runguard/metrics.py)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .audit import check_anchor, latest_step, read, replay, verify


def _anchor(spec: str) -> tuple[int, str]:
    """SEQ:HASH, or a checkpoint file whose RunGuard state holds the anchor."""
    seq, sep, h = spec.partition(":")
    if sep and seq.isdigit() and len(h) == 64:
        return int(seq), h
    from pathlib import Path

    from .guard import _torch_load_weights_only
    payload = _torch_load_weights_only(Path(spec).read_bytes(), "cpu")
    anchor = (payload.get("runguard") or {}).get("audit_anchor")
    if not anchor:
        raise ValueError(f"{spec}: no audit anchor in this checkpoint (saved before RunGuard stored one?)")
    return int(anchor["seq"]), anchor["hash"]


def _verify(a) -> int:
    v = verify(a.log)
    if not v.ok:
        print(f"BROKEN: {v.error}", file=sys.stderr)
        return 1
    print(f"OK: {v.records} records, hash chain intact, head {v.records - 1}:{v.head}")
    failed = False
    for spec in a.anchor or []:
        seq, h = _anchor(spec)
        ok, why = check_anchor(a.log, seq, h)
        print(("anchor OK: " if ok else "ANCHOR MISMATCH: ") + why, file=sys.stdout if ok else sys.stderr)
        failed |= not ok
    if not a.anchor:
        print("(the chain shows the log is consistent, not that it was never rewritten whole: keep the head "
              "elsewhere and check it later with --anchor SEQ:HASH, or --anchor CHECKPOINT)")
    return 1 if failed else 0


def _replay(a) -> int:
    v = verify(a.log)
    if not v.ok:
        print(f"refusing to replay a log that fails verification: {v.error}", file=sys.stderr)
        return 1
    r = replay(read(a.log))
    if r.ok:
        print(f"OK: {r.steps} steps replayed, all {len(r.logged)} logged decisions reproduced")
        return 0
    print(f"MISMATCH{': ' + r.error if r.error else ''}", file=sys.stderr)
    if r.first_mismatch is not None:
        i = r.first_mismatch
        print(f"  decision #{i}: logged {r.logged[i] if i < len(r.logged) else None}, "
              f"replayed {r.replayed[i] if i < len(r.replayed) else None}", file=sys.stderr)
    return 1


def _report(a) -> int:
    from .report import write_report
    out = write_report(a.log, a.out, plot=not a.no_plot)
    print(out)
    return 0


def _status(a) -> int:
    recs = read(a.log)
    dec = [r for r in recs if r["kind"] == "decision"]
    resumed = {i for r in recs if r["kind"] == "resume" for i in r["data"].get("resolves", [])}
    if not dec:
        print("no decisions logged yet")
        return 0
    d = dec[-1]["data"]
    hard = d["action"] in ("rollback", "restart", "stop") and d["incident"] not in resumed
    shadow = d.get("enforced") is False
    pending = hard and not shadow
    at = latest_step(recs)
    print(f"step {at if at is not None else d['step']}: {d['action'].upper()}"
          + (f" (incident #{d['incident']}, {d['classification'] or 'open'})" if d["incident"] else "")
          + (" - ACTION REQUIRED" if pending else "")
          + (" - shadow mode: would act, not acted on" if hard and shadow else ""))
    if hard:
        print(f"  decided at step {d['step']}: {d['reason']}")
    for r in recs:   # anything a human should look at, whatever the current recommendation
        if r["kind"] == "rollback_check" and r["data"].get("verdict") == "mismatch":
            print(f"  WARNING: rollback check after restoring step {r['data'].get('checkpoint_step')}: "
                  f"{r['data'].get('why')}")
        elif r["kind"] == "resume" and r["data"].get("incomplete"):
            bad = r["data"]["incomplete"]
            print(f"  WARNING: restore of step {r['step']} incomplete: "
                  + "; ".join(f"{k}: {r['data']['components'][k]}" for k in bad))
        elif r["kind"] == "checkpoint_rejected":
            print(f"  WARNING: checkpoint {r['data'].get('path')} rejected: {r['data'].get('why')}")
        elif r["kind"] == "rank_report" and r["data"].get("kind") in ("stall", "failure"):
            print(f"  WARNING: rank {r['data'].get('rank')} {r['data'].get('kind')} at step "
                  f"{r['data'].get('step')}: {r['data'].get('diagnosis')}")
    return 2 if pending else 0


def _dashboard(a) -> int:
    from .dashboard import watch, write_dashboard
    out = watch(a.log, a.out, every=a.watch) if a.watch else write_dashboard(a.log, a.out)
    print(out)
    return 0


def _metrics(a) -> int:
    from .metrics import format_text, from_log, write_json
    m = from_log(a.log, gpus=a.gpus, usd_per_gpu_hour=a.usd_per_gpu_hour)
    print(format_text(m))
    if a.json:
        print(write_json(m, a.json))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="runguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from runguard import __version__
    ap.add_argument("--version", action="version", version=f"runguard {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("verify", _verify), ("replay", _replay), ("status", _status)):
        p = sub.add_parser(name)
        p.add_argument("log")
        if name == "verify":
            p.add_argument("--anchor", action="append", metavar="SEQ:HASH | CHECKPOINT",
                           help="also check the log against an anchor kept outside it: a head printed earlier, "
                                "or a checkpoint file (each stores the log's hash when it was saved)")
        p.set_defaults(fn=fn)
    p = sub.add_parser("report")
    p.add_argument("log")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--no-plot", action="store_true")
    p.set_defaults(fn=_report)
    p = sub.add_parser("dashboard")
    p.add_argument("log")
    p.add_argument("-o", "--out", default=None, help="HTML file (default: the log's name with .html)")
    p.add_argument("--watch", type=float, default=None, metavar="SECONDS",
                   help="rewrite the page every SECONDS until the log is closed; the page reloads itself")
    p.set_defaults(fn=_dashboard)
    p = sub.add_parser("metrics")
    p.add_argument("log")
    p.add_argument("--gpus", type=int, default=None, help="GPUs the run used (default: its world size)")
    p.add_argument("--usd-per-gpu-hour", type=float, default=None, help="price, to report the estimated cost of the lost GPU time")
    p.add_argument("--json", default=None, metavar="FILE", help="also write every metric and definition as JSON")
    p.set_defaults(fn=_metrics)
    a = ap.parse_args(argv)
    if not Path(a.log).is_file():
        ap.error(f"no such audit log: {a.log}")   # exit 2, like any usage error
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
