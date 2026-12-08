"""Tests for the course's grading framework (mlgrade.py, check.py, tools/linkcheck.py).

Run with:  ~/ml-env/bin/python -m pytest tools/tests -q
"""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import check  # noqa: E402
import linkcheck  # noqa: E402
import mlgrade  # noqa: E402

STUB = '''
def double(x):
    """Return 2 * x."""
    raise NotImplementedError("double")
'''
SOLUTION = '''
def double(x):
    return 2 * x
'''
GOOD_TEST = '''
from mlgrade import load
ex = load(__file__)

def test_double():
    assert ex.double(3) == 6
'''
WEAK_TEST = '''
from mlgrade import load
ex = load(__file__)

def test_has_double():
    assert callable(ex.double)
'''


def make_course(tmp_path: Path) -> Path:
    """Build a tiny course tree with the real framework files copied in."""
    for name in ("mlgrade.py", "conftest.py", "pytest.ini"):
        shutil.copy(ROOT / name, tmp_path / name)
    return tmp_path


def add_week(root: Path, week: str, test_src: str, solution_src: str | None = SOLUTION) -> Path:
    week_dir = root / "weeks" / week
    week_dir.mkdir(parents=True)
    (week_dir / "exercises.py").write_text(STUB)
    (week_dir / "test_exercises.py").write_text(test_src)
    if solution_src is not None:
        sol_dir = root / "solutions" / "weeks" / week
        sol_dir.mkdir(parents=True)
        (sol_dir / "exercises.py").write_text(solution_src)
    return week_dir


# --- mlgrade -----------------------------------------------------------------

def test_load_uses_your_file_by_default(tmp_path, monkeypatch):
    root = make_course(tmp_path)
    week_dir = add_week(root, "w01", GOOD_TEST)
    monkeypatch.delenv("ML_SOLUTIONS", raising=False)
    mod = mlgrade.load(week_dir / "test_exercises.py", root=root)
    with pytest.raises(NotImplementedError):
        mod.double(2)


def test_load_uses_solution_when_flag_set(tmp_path, monkeypatch):
    root = make_course(tmp_path)
    week_dir = add_week(root, "w01", GOOD_TEST)
    monkeypatch.setenv("ML_SOLUTIONS", "1")
    mod = mlgrade.load(week_dir / "test_exercises.py", root=root)
    assert mod.double(2) == 4


def test_load_named_module(tmp_path, monkeypatch):
    root = make_course(tmp_path)
    week_dir = add_week(root, "w01", GOOD_TEST)
    (week_dir / "debug_shift.py").write_text("def f():\n    return 1\n")
    monkeypatch.delenv("ML_SOLUTIONS", raising=False)
    assert mlgrade.load(week_dir / "test_exercises.py", "debug_shift", root=root).f() == 1


def test_load_missing_solution_is_clear(tmp_path, monkeypatch):
    root = make_course(tmp_path)
    week_dir = add_week(root, "w01", GOOD_TEST, solution_src=None)
    monkeypatch.setenv("ML_SOLUTIONS", "1")
    with pytest.raises(FileNotFoundError, match="solutions"):
        mlgrade.load(week_dir / "test_exercises.py", root=root)


# --- check.py ------------------------------------------------------------------

def test_order_key_sorts_weeks_then_hardware_then_exams():
    names = ["hw", "e2", "h1", "w10", "w02", "e1", "w01", "h8"]
    ordered = sorted((Path(n) for n in names), key=check.order_key)
    assert [p.name for p in ordered] == ["w01", "w02", "w10", "h1", "h8", "e1", "e2", "hw"]


def test_parse_junit_counts(tmp_path):
    xml = tmp_path / "r.xml"
    xml.write_text(
        '<testsuites><testsuite name="pytest" errors="1" failures="2" skipped="3" tests="10"/></testsuites>'
    )
    r = check.parse_junit(xml, "weeks/w01")
    assert (r.tests, r.failed, r.errors, r.skipped, r.passed, r.ran) == (10, 2, 1, 3, 4, 7)


def test_parse_junit_missing_file_is_an_error(tmp_path):
    r = check.parse_junit(tmp_path / "nope.xml", "weeks/w01")
    assert r.errors == 1


def test_gate_labels():
    assert check.gate(check.Result("t", tests=0)) == "not built"
    assert check.gate(check.Result("t", tests=4)) == "✅"
    assert check.gate(check.Result("t", tests=4, skipped=1)) == "🟡 run GPU tests"
    assert check.gate(check.Result("t", tests=4, failed=1)) == "⛔"


def test_verify_accepts_a_good_week(tmp_path):
    root = make_course(tmp_path)
    add_week(root, "w01", GOOD_TEST)
    assert check.verify([root / "weeks" / "w01"], root=root) == []


def test_verify_flags_test_that_passes_on_stub(tmp_path):
    root = make_course(tmp_path)
    add_week(root, "w01", WEAK_TEST)
    problems = check.verify([root / "weeks" / "w01"], root=root)
    assert any("pass against the blank stubs" in p for p in problems)


def test_verify_flags_wrong_solution(tmp_path):
    root = make_course(tmp_path)
    add_week(root, "w01", GOOD_TEST, solution_src="def double(x):\n    return x\n")
    problems = check.verify([root / "weeks" / "w01"], root=root)
    assert any("fail against solutions" in p for p in problems)


def test_verify_flags_missing_solution_file(tmp_path):
    root = make_course(tmp_path)
    add_week(root, "w01", GOOD_TEST, solution_src=None)
    problems = check.verify([root / "weeks" / "w01"], root=root)
    assert any("no solution" in p for p in problems)


def test_discover_finds_only_dirs_with_tests(tmp_path):
    root = make_course(tmp_path)
    add_week(root, "w02", GOOD_TEST)
    add_week(root, "w01", GOOD_TEST)
    (root / "weeks" / "w03").mkdir()
    assert [p.name for p in check.discover_targets(root)] == ["w01", "w02"]


# --- linkcheck -----------------------------------------------------------------

def test_extract_urls_strips_markdown_and_punctuation():
    text = "See [paper](https://arxiv.org/abs/1706.03762), and https://example.com/a. Also <https://x.org/b>."
    assert linkcheck.extract_urls(text) == [
        "https://arxiv.org/abs/1706.03762",
        "https://example.com/a",
        "https://x.org/b",
    ]


@pytest.mark.parametrize(
    "url,internal",
    [
        ("https://w.amazon.com/bin/view/X", True),
        ("https://broadcast.amazon.com/videos/1", True),
        ("https://portal.mlu.aws.dev/courses/reasn/", True),
        ("https://foo.corp.amazon.com/x", True),
        ("https://atoz.amazon.work/m/learn", True),
        ("https://docs.aws.amazon.com/neuron/", False),
        ("https://aws.amazon.com/ec2/", False),
        ("https://www.amazon.science/publications/x", False),
        ("https://arxiv.org/abs/2005.11401", False),
    ],
)
def test_is_internal(url, internal):
    assert linkcheck.is_internal(url) is internal


def test_markdown_files_include_manifests(tmp_path):
    (tmp_path / "README.md").write_text("x")
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "other.json").write_text("{}")
    names = sorted(f.name for f in linkcheck.markdown_files([str(tmp_path)]))
    assert names == ["README.md", "manifest.json"]
