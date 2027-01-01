"""The check of change log fragments (.github/check_changelog_fragments.py)
with this repository's style, and that the template renders what it assumes"""

import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SCRIPT = os.path.join(".github", "check_changelog_fragments.py")

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(ROOT, SCRIPT)),
    reason="not run from a source tree")


def check(root, *args):
    return subprocess.run([sys.executable, SCRIPT, *args], cwd=root,
                          capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    """A copy of what the check reads, without the fragments"""
    os.makedirs(tmp_path / ".github")
    os.makedirs(tmp_path / "changelog.d")
    shutil.copy(os.path.join(ROOT, SCRIPT), tmp_path / SCRIPT)
    for name in ("pyproject.toml", "CHANGELOG.md", "changelog.d/template.md.j2",
                 "changelog.d/README.md"):
        shutil.copy(os.path.join(ROOT, name), tmp_path / name)
    return tmp_path


def test_fragments_of_this_repository_pass():
    result = check(ROOT)
    assert result.returncode == 0, result.stderr


def test_released_entries_keep_the_rule():
    """The change log itself: every bullet within 200 characters, every line
    within 100 columns"""
    with open(os.path.join(ROOT, "CHANGELOG.md")) as fh:
        lines = fh.read().split("\n")
    bullets = []
    for line in lines:
        if line.startswith("- "):
            bullets.append(line)
        elif line.startswith("  ") and line.strip() and bullets:
            bullets[-1] += " " + line.strip()
    assert len(bullets) > 200
    assert [b for b in bullets if len(b) > 200] == []
    assert [line for line in lines if len(line) > 100] == []
    assert [b for b in bullets if b.endswith(".")] == []


def test_length_limit_counts_the_prefix(repo):
    # "- ENH: " is 7 of the 200 characters
    for length, passes in ((193, True), (194, False)):
        text = ("word " * 40)[:length - 1] + "x"
        assert len(text) == length
        (repo / "changelog.d" / "entry.enh.md").write_text(text + "\n")
        result = check(repo)
        assert (result.returncode == 0) == passes, result.stderr
        if not passes:
            assert "entry.enh.md: 201 characters" in result.stderr
            assert "keep it to about 200" in result.stderr


def test_line_breaks_in_the_file_do_not_count(repo):
    half = ("word " * 20)[:96]
    (repo / "changelog.d" / "entry.bug.md").write_text(
        f"{half}\n   {half}\n")
    assert check(repo).returncode == 0
    (repo / "changelog.d" / "entry.bug.md").write_text(
        f"{half}\n{half}\nmore\n")
    assert "198 characters" not in check(repo).stderr
    assert "205 characters" in check(repo).stderr


@pytest.mark.parametrize("text, complaint", [
    ("- A bullet", "no bullet or type prefix"),
    ("ENH: A prefix", "no bullet or type prefix"),
    ("Ends with a period.", "no trailing period"),
    ("One paragraph\n\nand another", "one bullet is one paragraph"),
    ("", "is empty")])
def test_form_of_a_fragment(repo, text, complaint):
    (repo / "changelog.d" / "entry.enh.md").write_text(text + "\n")
    result = check(repo)
    assert result.returncode == 1 and complaint in result.stderr


def test_unknown_type_is_refused(repo):
    (repo / "changelog.d" / "entry.feature.md").write_text("Something\n")
    assert "name it <name>.<type>.md" in check(repo).stderr


def test_template_wraps_as_the_check_assumes(repo):
    """The limit is on what ends up in the change log: the template joins
    the lines of a fragment and wraps the bullet at 100 columns"""
    pytest.importorskip("towncrier")
    half = ("word " * 20)[:96]
    (repo / "changelog.d" / "entry.enh.md").write_text(f"{half}\n{half}\n")
    assert check(repo).returncode == 0
    result = subprocess.run(
        [sys.executable, "-m", "towncrier", "build", "--draft", "--version",
         "9.9.9", "--date", "01Jan27"], cwd=repo, capture_output=True,
        text=True)
    assert result.returncode == 0, result.stderr
    bullet = [line for line in result.stdout.splitlines()
              if line.startswith(("- ENH: ", "  "))]
    assert len(bullet) == 3 and bullet[0].startswith("- ENH: word word")
    assert max(len(line) for line in bullet) <= 100
    assert " ".join(line.strip() for line in bullet) == f"- ENH: {half} {half}"
