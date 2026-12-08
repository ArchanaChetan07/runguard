"""Download the byte-level corpus the text experiments use: enwik8.

    python examples/get_corpus.py [--expect SHA256]

enwik8 is the first 10^8 bytes of an English Wikipedia XML dump (Hutter
Prize; CC BY-SA), the standard byte-level language-modelling benchmark.
Written to data/enwik8 (not tracked by git). The experiments use its first
40,000,000 bytes and record their SHA-256 in every result, so a different file
can never pass for this one; `--expect` checks the whole file's SHA-256
(results/README.md lists the value the published results were produced with).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URLS = ("https://mattmahoney.net/dc/enwik8.zip", "http://mattmahoney.net/dc/enwik8.zip")
SIZE = 100_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", default=None, help="SHA-256 the extracted file must have")
    ap.add_argument("--out", default=str(ROOT / "data" / "enwik8"))
    a = ap.parse_args()
    out = Path(a.out)
    if not out.exists():
        blob, err = None, None
        for url in URLS:
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    blob = r.read()
                print(f"downloaded {url} ({len(blob) / 1e6:.1f} MB)")
                break
            except OSError as e:
                err = e
        if blob is None:
            raise SystemExit(f"download failed: {err}")
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            data = z.read("enwik8")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    data = out.read_bytes()
    full = hashlib.sha256(data).hexdigest()
    used = hashlib.sha256(data[:40_000_000]).hexdigest()
    print(f"{out.name}: {len(data):,} bytes, sha256 {full}; first 40,000,000 bytes sha256 {used}")
    if len(data) != SIZE:
        raise SystemExit(f"expected {SIZE:,} bytes")
    if a.expect and a.expect != full:
        raise SystemExit(f"sha256 mismatch: expected {a.expect}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
