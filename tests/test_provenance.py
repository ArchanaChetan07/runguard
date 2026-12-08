import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import _provenance as pv  # noqa: E402


def test_source_hash_ignores_line_endings_and_tracks_content(tmp_path, monkeypatch):
    for d in ("src", "examples"):
        (tmp_path / d).mkdir()
    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (tmp_path / "examples" / "b.py").write_bytes(b"print(1)\n")
    monkeypatch.setattr(pv, "ROOT", tmp_path)
    h_crlf = pv.content_sha256()
    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\ny = 2\n")
    assert pv.content_sha256() == h_crlf                       # Windows and Linux checkouts agree
    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\ny = 3\n")
    assert pv.content_sha256() != h_crlf                       # any change to the source shows


def test_provenance_hides_absolute_paths():
    p = pv.provenance()
    text = json.dumps(p)
    assert str(Path.home()) not in text and Path.home().as_posix() not in text
    assert p["source"]["content_sha256"] and p["environment"]["torch"]
    assert pv.clean_path(str(ROOT / "runs" / "x")).startswith("<repo>")


def test_corpus_hash_covers_exactly_the_bytes_used(tmp_path):
    f = tmp_path / "c.bin"
    f.write_bytes(bytes(range(256)) * 10)
    data, info = pv.load_corpus(str(f), max_bytes=1000)
    assert len(data) == 1000 and info["bytes"] == 1000
    import hashlib
    assert info["sha256"] == hashlib.sha256(f.read_bytes()[:1000]).hexdigest()
