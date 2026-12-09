"""Reproduce every published result from a clean checkout.

    git clone <repository> runguard && cd runguard
    python -m pip install -e ".[test,report]"
    python examples/get_corpus.py                      # enwik8 (36 MB download), for the text models
    python scripts/reproduce.py --out runs/repro       # every stage this machine can run
    python scripts/reproduce.py --out runs/repro --only tests,integrity_cpu,continuity_cpu
    python scripts/reproduce.py --summary runs/repro   # results tables (Markdown) from a finished run
    python scripts/reproduce.py --compare runs/repro results   # agreement with the published results

Stages (skipped when the hardware or package is missing):

  tests            pytest, the whole suite
  overhead         examples/overhead.py (CUDA; run first, on an otherwise idle machine)
  integrity_cpu    examples/validate_integrity.py --device cpu
  integrity_cuda   examples/validate_integrity.py --device cuda
  sampling         examples/sampling_detection.py
  continuity_cpu   examples/continuity_check.py --device cpu
  continuity_cuda  examples/continuity_check.py --device cuda
  demo             examples/demo_gpt.py (CUDA)
  distributed      examples/multigpu_faults.py, 2 local ranks over gloo, every scenario
  nccl             examples/multigpu_faults.py, 2 GPUs over NCCL, every scenario (Linux, >= 2 GPUs)
  deepspeed        examples/deepspeed_check.py, ZeRO 0 / 1 / 2, clean and corrupted, CPU / gloo
                   (Linux, deepspeed installed)
  deepspeed_cuda   the same on 2 GPUs over NCCL (Linux, >= 2 GPUs, deepspeed installed)
  fa               examples/false_alarms.py, 6 architectures x (seeds 0, 1 on CPU + seed 2 on CUDA),
                   20,000 steps each, then examples/fa_summary.py (hours: --fa-steps for a shorter check)

Each stage writes its outputs under --out, its log to <out>/logs/<stage>.log
and <out>/manifest/<stage>.json (command, exit code, duration, provenance).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from _provenance import clean_path, provenance  # noqa: E402

PY = sys.executable
STAGES = ("tests", "overhead", "integrity_cpu", "integrity_cuda", "sampling", "continuity_cpu", "continuity_cuda",
          "demo", "distributed", "nccl", "deepspeed", "deepspeed_cuda", "fa")
ARCHS = ("convnet", "gpt_adam999", "gpt_postln", "gpt_preln", "lstm", "mlp")


def has_cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def two_gpus_nccl() -> bool:
    import torch
    import torch.distributed as dist
    return platform.system() == "Linux" and torch.cuda.device_count() >= 2 and dist.is_nccl_available()


def has_deepspeed() -> bool:
    return platform.system() == "Linux" and importlib.util.find_spec("deepspeed") is not None


def ex(name, *args) -> list[str]:
    return [PY, str(ROOT / "examples" / name), *map(str, args)]


def commands(stage: str, out: Path, a) -> list[list[str]] | None:
    """The commands of a stage, or None if this machine cannot run it."""
    cuda = has_cuda()
    if stage == "tests":
        return [[PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:warnings", "-rfE"]]
    if stage == "overhead":
        return [ex("overhead.py", "--device", "cuda", "--out", out / "overhead.json")] if cuda else None
    if stage.startswith("integrity_"):
        dev = stage.split("_")[1]
        return [ex("validate_integrity.py", "--device", dev, "--out", out / f"{stage}.json")] \
            if dev == "cpu" or cuda else None
    if stage == "sampling":
        return [ex("sampling_detection.py", "--out", out / "sampling.json")]
    if stage.startswith("continuity_"):
        dev = stage.split("_")[1]
        return [ex("continuity_check.py", "--device", dev, "--out", out / stage)] if dev == "cpu" or cuda else None
    if stage == "demo":
        return [ex("demo_gpt.py", "--device", "cuda", "--out", out / "demo") + (["--corpus", a.corpus]
                                                                               if a.corpus else [])] if cuda else None
    if stage == "distributed":
        return [ex("multigpu_faults.py", "--spawn", 2, "--backend", "gloo", "--device", "cuda" if cuda else "cpu",
                   "--scenario", "all", "--out", out / "distributed")]
    if stage == "nccl":
        return [ex("multigpu_faults.py", "--spawn", 2, "--backend", "nccl", "--device", "cuda", "--scenario", "all",
                   "--out", out / "nccl")] if two_gpus_nccl() else None
    if stage in ("deepspeed", "deepspeed_cuda"):
        dev = "cuda" if stage == "deepspeed_cuda" else "cpu"
        if not has_deepspeed() or (dev == "cuda" and not two_gpus_nccl()):
            return None
        return [ex("deepspeed_check.py", "--stage", st, *(["--corrupt"] if c else []), "--device", dev,
                   "--out", out / stage) for st in (0, 1, 2) for c in (False, True)]
    raise ValueError(stage)


def _run(cmd, f) -> int:
    """Run one command with its output appended to the open log `f`; return its exit status.

    stdin is never inherited: a stage can outlive the terminal that started it, and on Windows a
    child that inherits a stale console handle cannot be created at all. A command that cannot be
    started is logged and counts as failed (-1) rather than stopping the other stages."""
    f.flush()
    try:
        return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    except OSError as e:
        f.write(f"could not start {cmd[0]}: {e}\n")
        f.flush()
        return -1


def run_stage(stage: str, out: Path, a) -> dict:
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "manifest").mkdir(parents=True, exist_ok=True)
    rec = {"stage": stage, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.time()
    log = out / "logs" / f"{stage}.log"
    if stage == "fa":
        rec |= run_fa(out, a, log)
    else:
        cmds = commands(stage, out, a)
        if cmds is None:
            rec |= {"skipped": "not available on this machine"}
            print(f"[{stage}] skipped: not available on this machine", flush=True)
        else:
            rec["commands"] = [[clean_path(x) for x in c] for c in cmds]
            codes = []
            with open(log, "w", encoding="utf-8") as f:
                for c in cmds:
                    print(f"[{stage}] {' '.join(clean_path(x) for x in c[1:])}", flush=True)
                    f.write(f"$ {' '.join(clean_path(x) for x in c)}\n")
                    f.flush()
                    codes.append(_run(c, f))
            rec["returncodes"] = codes
            rec["ok"] = all(x == 0 for x in codes)
    rec["seconds"] = round(time.time() - t0)
    rec["log"] = clean_path(log)
    rec["provenance"] = provenance()
    (out / "manifest" / f"{stage}.json").write_text(json.dumps(rec, indent=1))
    print(f"[{stage}] {'skipped' if 'skipped' in rec else ('ok' if rec.get('ok') else 'FAILED')} "
          f"in {rec['seconds']} s", flush=True)
    return rec


def run_fa(out: Path, a, log: Path) -> dict:
    """CPU runs in parallel (2 threads each), CUDA runs one at a time beside them."""
    fa = out / "fa"
    fa.mkdir(parents=True, exist_ok=True)
    seeds_cpu = [int(s) for s in a.fa_cpu_seeds.split(",") if s != ""]
    seeds_cuda = [int(s) for s in a.fa_cuda_seeds.split(",") if s != ""] if has_cuda() else []
    archs = a.fa_archs.split(",")
    corpus = ["--corpus", a.corpus] if a.corpus else []

    def cmd(arch, seed, dev):
        return ex("false_alarms.py", "--arch", arch, "--seed", seed, "--steps", a.fa_steps, "--device", dev,
                  "--threads", 2, "--out", fa, *corpus)
    cpu_q = [(arch, s, "cpu") for s in seeds_cpu for arch in archs]
    gpu_q = [(arch, s, "cuda") for s in seeds_cuda for arch in archs]
    running: list = []
    done: list = []
    with open(log, "w", encoding="utf-8") as lf:
        def start(job):
            arch, seed, dev = job
            f = open(fa / f"{arch}_s{seed}.log", "w", encoding="utf-8")
            c = cmd(arch, seed, dev)
            lf.write(f"$ {' '.join(clean_path(x) for x in c)}\n")
            lf.flush()
            running.append((job, subprocess.Popen(c, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL), f))
        while cpu_q or gpu_q or running:
            n_cpu = sum(1 for j, *_ in running if j[2] == "cpu")
            n_gpu = sum(1 for j, *_ in running if j[2] == "cuda")
            while cpu_q and n_cpu < a.fa_jobs:
                start(cpu_q.pop(0))
                n_cpu += 1
            if gpu_q and n_gpu == 0:
                start(gpu_q.pop(0))
            time.sleep(5)
            for item in list(running):
                job, p, f = item
                if p.poll() is not None:
                    f.close()
                    running.remove(item)
                    done.append({"run": f"{job[0]}_s{job[1]}", "device": job[2], "returncode": p.returncode})
                    lf.write(f"{job[0]} s{job[1]} {job[2]}: exit {p.returncode}\n")
                    lf.flush()
                    print(f"[fa] {job[0]} s{job[1]} {job[2]}: exit {p.returncode} ({len(done)} done)", flush=True)
        c = ex("fa_summary.py", "--runs", fa, "--out", fa / "summary")
        lf.write(f"$ {' '.join(clean_path(x) for x in c)}\n")
        lf.flush()
        code = _run(c, lf)
        lf.write(f"fa_summary: exit {code}\n")
    return {"runs": done, "summary_returncode": code, "ok": all(d["returncode"] == 0 for d in done) and code == 0,
            "fa_steps": a.fa_steps}


# -- summary and comparison ------------------------------------------------------
def _load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def key_metrics(d: Path) -> dict:
    """The headline numbers of a results directory, flat, for comparison."""
    m: dict = {}
    log = d / "logs" / "tests.log"
    if log.exists():
        tail = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if " in " in ln]
        m["tests"] = tail[-1].split(" in ")[0].strip("= ") if tail else None
    for dev in ("cpu", "cuda"):
        r = _load(d / f"integrity_{dev}.json")
        if r:
            m[f"integrity_{dev}.configs"] = len(r["results"])
            m[f"integrity_{dev}.clean_violations"] = sum(x["clean"]["violations"] for x in r["results"]
                                                         if "clean" in x)
            for x in r["results"]:
                if "faults" in x:
                    m[f"integrity.{x['config']}"] = "".join("x" if x["faults"][f]["detected"] else "."
                                                            for f in r["faults"])
    s = _load(d / "sampling.json")
    if s:
        for t in s["transient"]:
            m[f"sampling.{t['model']}.{t['fault'].split(', ')[-1]}"] = f"{t['detected']}/{t['faults']}"
        for t in s["persistent"]:
            m[f"sampling.{t['model']}.persistent"] = f"mean {t['mean_steps']:.2f} max {t['max_steps']} " \
                                                     f"(bound {t['bound_steps']})"
        for t in s["momentum"]:
            m[f"sampling.{t['model']}.momentum"] = f"{t['detected']}/{t['faults']}"
    for dev in ("cpu", "cuda"):
        c = _load(d / f"continuity_{dev}" / "summary.json")
        if c:
            for v in c["variants"]:
                rc = (v.get("rollback_check") or {}).get("verdict")
                inc = sorted(k for k, x in v["components"].items()
                             if not str(x).startswith(("match", "not saved", "loaded")))
                m[f"continuity_{dev}.{v['variant']}"] = (f"identical={v['weights_bitwise_equal']}, "
                                                         f"rollback={rc}, incomplete={inc}")
    dm = _load(d / "demo" / "summary.json")
    if dm:
        m["demo.incidents"] = "; ".join(f"{i['opened']} {i['classification']} -> {i['action']}" for i in dm["incidents"])
        m["demo.rollback_checks"] = ", ".join(str(c["verdict"]) for c in dm["rollback_checks"])
        m["demo.checkpoints_verified"] = f"{dm['checkpoints_verified']}/{dm['checkpoints']}"
    for name in ("distributed", "nccl"):
        di = _load(d / name / "summary.json")
        if di:
            for r in di["results"]:
                m[f"{name}.{r['scenario']}"] = "PASS" if r["ok"] else "FAIL"
    for name in ("deepspeed", "deepspeed_cuda"):
        for f in sorted((d / name).glob("*/summary.json")) if (d / name).exists() else []:
            r = _load(f)
            m[f"{name}.{f.parent.name}"] = "PASS" if r["ok"] else "FAIL"
    fa = _load(d / "fa" / "summary.json")
    if fa:
        for arch, t in fa.items():
            m[f"fa.{arch}"] = (f"{t['monitored_steps']} steps, {t['alarms']} alarms, {t['would_halt']} would-halt, "
                               f"{t['integrity_violations']} violations")
    ov = _load(d / "overhead.json")
    if ov:
        for mod in ov["models"]:
            for c, row in mod["rows"].items():
                if c != "off":
                    m[f"overhead.{mod['params'] / 1e6:.1f}M.{c}"] = f"{row['overhead'] * 100:+.1f}%"
    return m


def compare(a: Path, b: Path) -> int:
    ma, mb = key_metrics(a), key_metrics(b)
    keys = sorted(set(ma) | set(mb))
    same = diff = 0
    lines = [f"| metric | {a.as_posix()} | {b.as_posix()} | |", "|---|---|---|---|"]
    for k in keys:
        x, y = ma.get(k), mb.get(k)
        mark = "" if x is None or y is None else ("same" if x == y else "DIFFERENT")
        same += mark == "same"
        diff += mark == "DIFFERENT"
        lines.append(f"| {k} | {x} | {y} | {mark} |")
    print("\n".join(lines))
    print(f"\n{same} metrics identical, {diff} different, {len(keys) - same - diff} present on one side only")
    return 0


def summary(d: Path) -> str:
    """Markdown tables of a results directory."""
    out = [f"# Results in {d.as_posix()}", ""]
    man = {p.stem: _load(p) for p in sorted((d / "manifest").glob("*.json"))} if (d / "manifest").exists() else {}
    if man:
        any_p = next(iter(man.values()))["provenance"]
        src, env = any_p["source"], any_p["environment"]
        out += [f"Source: commit `{src['commit']}` ({src.get('describe')}), dirty={src['dirty']}, content sha256 "
                f"`{src['content_sha256'][:16]}...`; Python {env['python']}, torch {env['torch']}, "
                f"{', '.join(env.get('gpus', [])) or 'no GPU'}, {env['os']}", "",
                "| stage | status | seconds |", "|---|---|---|"]
        for k, r in man.items():
            st = "skipped" if "skipped" in r else ("ok" if r.get("ok") else "FAILED")
            out.append(f"| {k} | {st} | {r['seconds']} |")
        out.append("")
    for k, v in key_metrics(d).items():
        out.append(f"- {k}: {v}")
    integ = [p for p in (d / "integrity_cpu.json", d / "integrity_cuda.json") if p.exists()]
    if integ:
        r = subprocess.run(ex("validate_integrity.py", "--summarize", *integ), cwd=ROOT, capture_output=True,
                           text=True, stdin=subprocess.DEVNULL)
        out += ["", "## Integrity matrix", "", r.stdout.strip()]
    if (d / "fa" / "summary.md").exists():
        out += ["", "## False alarms", "", (d / "fa" / "summary.md").read_text().strip()]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/repro")
    ap.add_argument("--only", default=None, help="comma-separated stages")
    ap.add_argument("--skip", default="", help="comma-separated stages")
    ap.add_argument("--corpus", default=None, help="byte corpus (default: data/enwik8)")
    ap.add_argument("--fa-steps", type=int, default=20_000)
    ap.add_argument("--fa-archs", default=",".join(ARCHS))
    ap.add_argument("--fa-cpu-seeds", default="0,1")
    ap.add_argument("--fa-cuda-seeds", default="2")
    ap.add_argument("--fa-jobs", type=int, default=6, help="CPU false-alarm runs at once (2 threads each)")
    ap.add_argument("--summary", metavar="DIR", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None)
    a = ap.parse_args()
    if a.compare:
        return compare(Path(a.compare[0]), Path(a.compare[1]))
    if a.summary:
        md = summary(Path(a.summary))
        (Path(a.summary) / "SUMMARY.md").write_text(md, encoding="utf-8")
        print(md)
        return 0
    out = Path(a.out).resolve()
    if out.is_relative_to(ROOT):
        # run from the repository and pass paths relative to it: the checkpoint paths the audit logs record
        # are then `runs/...`, not this machine's directories, so the logs can be published as they are
        os.chdir(ROOT)
        out = out.relative_to(ROOT)
    stages = a.only.split(",") if a.only else list(STAGES)
    stages = [s for s in stages if s not in a.skip.split(",")]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f"unknown stages {bad}; choose from {STAGES}")
    recs = [run_stage(s, out, a) for s in stages]
    failed = [r["stage"] for r in recs if "skipped" not in r and not r.get("ok")]
    print(f"done: {len(recs)} stages, failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
