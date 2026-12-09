"""Check that published results were produced by the source in this checkout.

    python scripts/check_provenance.py [results]

Every JSON file under the directory that carries a `provenance` record is
grouped by the commit and source hash it was produced by, and each group is
compared with this checkout:

  OK, identical source   the source hash (SHA-256 over src/, examples/,
                         scripts/, tests/ and pyproject.toml, LF line endings,
                         recomputed from the files on disk) is this checkout's
  OK, same code          produced from an unmodified checkout of another commit
                         whose src/, examples/ and pyproject.toml git trees are
                         identical to this commit's. Those hold everything that
                         computes a result; scripts/ (the stage runner and this
                         checker) and tests/ do not, and every result records
                         the full command line that produced it. The trees that
                         do differ are listed. A release that changes only the
                         version string still counts as the same code: every
                         line `git diff` shows between the two trees must be a
                         `__version__ = "..."` or `version = "..."` assignment
                         (this needs the producing commit in the history)
  OK, same source hash   the record has no git state (the run could not start
                         `git`, e.g. after the terminal that launched it closed),
                         but its source hash is this checkout's, or that of a
                         clean checkout accepted above. The hash covers every
                         source file on disk, so the code is identical
  BAD                    anything else, or a modified (dirty) checkout

Exit status 1 if any group is BAD.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from _provenance import content_sha256, source  # noqa: E402

CODE = ("src", "examples", "pyproject.toml")   # what computes a result
VERSION_LINE = re.compile(r'^[+-]\s*(__version__|version)\s*=\s*"[^"]*"\s*$')


def version_only(old: str, new: str) -> bool:
    """True when git can show the difference between two trees (or blobs) and every changed line is a
    version assignment. False when the objects are not in this repository."""
    r = subprocess.run(["git", "-C", str(ROOT), "diff", "-U0", "--no-color", "--no-ext-diff", old, new],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode != 0:
        return False
    changed = [ln for ln in r.stdout.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    return bool(changed) and all(VERSION_LINE.match(ln) for ln in changed)


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    here = content_sha256()
    src = source()
    print(f"this checkout: commit {src['commit']} ({src.get('describe')}), source sha256 {here}")
    if src.get("dirty"):
        print("  note: this checkout has uncommitted changes; trees are compared with its commit")
    head = src.get("trees") or {}
    groups = defaultdict(list)
    trees = {}
    for f in sorted(d.rglob("*.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        p = r.get("provenance") if isinstance(r, dict) else None
        if not p:
            continue
        s = p["source"]
        key = (s.get("commit"), s["content_sha256"], s.get("dirty"))
        groups[key].append(f.relative_to(d).as_posix())
        trees.setdefault(key, s.get("trees") or {})
    if not groups:
        print(f"no results with provenance under {d}")
        return 1
    bad = 0
    verdicts = {}
    clean_ok = {}       # source hash -> commit, for clean checkouts accepted on their git state
    for key in sorted(groups, key=lambda k: k[0] is None):      # records with git state first
        commit, sha, dirty = key
        t = trees[key]
        if commit is None:
            if sha == here:
                verdict = "OK, same source hash as this checkout (git state not recorded)"
            elif sha in clean_ok:
                verdict = f"OK, same source hash as the clean checkout of {clean_ok[sha][:7]} (git state not recorded)"
            else:
                verdict = "BAD"
        elif sha == here and dirty is False:
            verdict = "OK, identical source"
        elif (dirty is False and bool(head) and all(t.get(k) and head.get(k) for k in CODE)
              and all(t[k] == head[k] or version_only(t[k], head[k]) for k in CODE)):
            versioned = [k for k in CODE if t[k] != head[k]]
            diff = [k for k in head if t.get(k) != head.get(k) and k not in versioned]
            verdict = "OK, same code"
            if versioned:
                verdict += f" apart from the version string in {', '.join(versioned)}"
            if diff:
                verdict += f" ({'otherwise ' if versioned else ''}differs only in {', '.join(diff)})"
        else:
            verdict = "BAD"
        if commit is not None and dirty is False and verdict.startswith("OK"):
            clean_ok[sha] = commit
        verdicts[key] = verdict
    for key, files in groups.items():
        commit, sha, dirty = key
        verdict = verdicts[key]
        ok = verdict.startswith("OK")
        bad += not ok
        print(f"{verdict}: commit {commit}, source sha256 {sha[:16]}..., dirty={dirty}: {len(files)} result files")
        if not ok or commit is None:
            for x in files[:10]:
                print(f"      {x}")
    print("all results were produced by the code in this checkout" if not bad else
          f"{bad} group(s) of results were not produced by this code, unmodified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
