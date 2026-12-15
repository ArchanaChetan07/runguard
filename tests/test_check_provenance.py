"""scripts/check_provenance.py, end to end, on a throwaway git repository.

Each case writes a result file the way the examples do (examples/_provenance.py), changes the
checkout, and runs the checker as a user would."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GIT = shutil.which("git")
pytestmark = pytest.mark.skipif(GIT is None, reason="git is not installed")


def git(repo, *args):
    return subprocess.run([GIT, "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
                          check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()


def write(repo, rel, text):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def commit(repo, msg):
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", msg)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    write(r, "src/pkg/__init__.py", '__version__ = "1.0.0"\n\n\ndef f():\n    return 1\n')
    write(r, "pyproject.toml", '[project]\nname = "pkg"\nversion = "1.0.0"\n')
    write(r, "tests/test_x.py", "def test_x():\n    pass\n")
    write(r, ".gitignore", "__pycache__/\n")            # as in the real repository
    (r / "examples").mkdir()
    (r / "scripts").mkdir()
    shutil.copy(ROOT / "examples" / "_provenance.py", r / "examples")
    shutil.copy(ROOT / "scripts" / "check_provenance.py", r / "scripts")
    git(r, "init", "-q")
    commit(r, "a")
    return r


def record(repo, out: Path) -> dict:
    """A result file with the provenance a run in `repo` would record."""
    code = ("import json, sys; sys.path.insert(0, 'examples'); import _provenance as p; "
            "print(json.dumps({'provenance': {'source': p.source()}}))")
    rec = json.loads(subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True,
                                    check=True, stdin=subprocess.DEVNULL).stdout)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def check(repo, results):
    r = subprocess.run([sys.executable, "scripts/check_provenance.py", str(results)], cwd=repo,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout


def test_identical_source(repo, tmp_path):
    record(repo, tmp_path / "res" / "a.json")
    code, out = check(repo, tmp_path / "res")
    assert code == 0 and "OK, identical source" in out


def test_a_scripts_or_tests_change_is_the_same_code(repo, tmp_path):
    record(repo, tmp_path / "res" / "a.json")
    write(repo, "scripts/extra.py", "x = 1\n")
    write(repo, "tests/test_x.py", "def test_x():\n    assert True\n")
    commit(repo, "scripts and tests")
    code, out = check(repo, tmp_path / "res")
    assert code == 0 and "OK, same code (differs only in scripts, tests)" in out


def test_a_version_bump_is_the_same_code(repo, tmp_path):
    record(repo, tmp_path / "res" / "a.json")
    write(repo, "src/pkg/__init__.py", '__version__ = "1.0.1"\n\n\ndef f():\n    return 1\n')
    write(repo, "pyproject.toml", '[project]\nname = "pkg"\nversion = "1.0.1"\n')
    commit(repo, "release 1.0.1")
    code, out = check(repo, tmp_path / "res")
    assert code == 0 and "OK, same code apart from the version string in src, pyproject.toml" in out


def test_a_code_change_is_rejected(repo, tmp_path):
    record(repo, tmp_path / "res" / "a.json")
    write(repo, "src/pkg/__init__.py", '__version__ = "1.0.0"\n\n\ndef f():\n    return 2\n')
    commit(repo, "change f")
    code, out = check(repo, tmp_path / "res")
    assert code == 1 and out.count("BAD") == 1


def test_a_code_change_hidden_behind_a_version_bump_is_rejected(repo, tmp_path):
    record(repo, tmp_path / "res" / "a.json")
    write(repo, "src/pkg/__init__.py", '__version__ = "1.0.1"\n\n\ndef f():\n    return 2\n')
    commit(repo, "release 1.0.1 and change f")
    code, out = check(repo, tmp_path / "res")
    assert code == 1 and "BAD" in out


def test_a_record_from_a_modified_checkout_is_rejected(repo, tmp_path):
    write(repo, "src/pkg/__init__.py", '__version__ = "1.0.0"\n\n\ndef f():\n    return 3\n')
    rec = record(repo, tmp_path / "res" / "a.json")
    assert rec["provenance"]["source"]["dirty"] is True
    git(repo, "checkout", "--", "src")
    code, out = check(repo, tmp_path / "res")
    assert code == 1 and "BAD" in out


def test_a_record_without_git_state_needs_a_matching_source_hash(repo, tmp_path):
    rec = record(repo, tmp_path / "res" / "clean.json")
    lost = {"provenance": {"source": {"commit": None, "trees": None, "dirty": None,
                                      "content_sha256": rec["provenance"]["source"]["content_sha256"]}}}
    (tmp_path / "res" / "lost.json").write_text(json.dumps(lost), encoding="utf-8")
    code, out = check(repo, tmp_path / "res")
    assert code == 0 and "OK, same source hash as this checkout (git state not recorded)" in out

    # after a release: accepted through the clean record of the same source, and listed
    write(repo, "scripts/extra.py", "x = 1\n")
    commit(repo, "scripts")
    code, out = check(repo, tmp_path / "res")
    assert code == 0 and "OK, same source hash as the clean checkout of" in out and "lost.json" in out

    # alone, nothing vouches for it
    (tmp_path / "res" / "clean.json").unlink()
    code, out = check(repo, tmp_path / "res")
    assert code == 1 and "BAD" in out

    # nor does a source hash that matches nothing
    lost["provenance"]["source"]["content_sha256"] = "0" * 64
    (tmp_path / "res" / "lost.json").write_text(json.dumps(lost), encoding="utf-8")
    record(repo, tmp_path / "res" / "clean.json")
    code, out = check(repo, tmp_path / "res")
    assert code == 1 and "BAD" in out
