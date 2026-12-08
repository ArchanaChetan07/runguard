"""Check that published results were produced by the source in this checkout.

    python scripts/check_provenance.py [results]

Every JSON file under the directory that carries a `provenance` record is
listed with the commit and source hash it was produced by. The source hash
(SHA-256 over src/, examples/, scripts/, tests/ and pyproject.toml, LF line
endings) is recomputed from the files on disk: a result whose hash differs was
produced by different code. Exit status 1 if any does, or any was produced from
a modified (dirty) checkout.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from _provenance import content_sha256, source  # noqa: E402


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    here = content_sha256()
    src = source()
    print(f"this checkout: commit {src['commit']} ({src.get('describe')}), source sha256 {here}")
    groups = defaultdict(list)
    for f in sorted(d.rglob("*.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        p = r.get("provenance") if isinstance(r, dict) else None
        if not p:
            continue
        s = p["source"]
        groups[(s.get("commit"), s["content_sha256"], s.get("dirty"))].append(f.relative_to(d).as_posix())
    if not groups:
        print(f"no results with provenance under {d}")
        return 1
    bad = 0
    for (commit, sha, dirty), files in groups.items():
        ok = sha == here and dirty is False
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} commit {commit}, source sha256 {sha[:16]}..., dirty={dirty}: "
              f"{len(files)} result files")
        if not ok:
            for x in files[:10]:
                print(f"      {x}")
    print("all results were produced by the source in this checkout" if not bad else
          f"{bad} group(s) of results were not produced by this exact, unmodified source")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
