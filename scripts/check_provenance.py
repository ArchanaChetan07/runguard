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
                         do differ are listed
  BAD                    anything else, or a modified (dirty) checkout

Exit status 1 if any group is BAD.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from _provenance import content_sha256, source  # noqa: E402

CODE = ("src", "examples", "pyproject.toml")   # what computes a result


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
    for (commit, sha, dirty), files in groups.items():
        t = trees[(commit, sha, dirty)]
        same_code = dirty is False and bool(head) and all(t.get(k) and t.get(k) == head.get(k) for k in CODE)
        if sha == here and dirty is False:
            verdict = "OK, identical source"
        elif same_code:
            diff = [k for k in head if t.get(k) != head.get(k)]
            verdict = "OK, same code" + (f" (differs only in {', '.join(diff)})" if diff else "")
        else:
            verdict = "BAD"
        ok = verdict.startswith("OK")
        bad += not ok
        print(f"{verdict}: commit {commit}, source sha256 {sha[:16]}..., dirty={dirty}: {len(files)} result files")
        if not ok:
            for x in files[:10]:
                print(f"      {x}")
    print("all results were produced by the code in this checkout" if not bad else
          f"{bad} group(s) of results were not produced by this code, unmodified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
