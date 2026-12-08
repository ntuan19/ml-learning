#!/usr/bin/env python3
"""Progress table and gate status for the whole course.

    python check.py                    # your progress on every week and exam
    python check.py weeks/w07          # just one week
    python check.py --solutions        # the same table, run against the reference solutions
    python check.py --verify weeks/w07 # authoring check: solutions all pass, stubs all fail

Gate legend:
    ✅              every test ran and passed
    🟡 run GPU tests every test that ran passed, but some were skipped (need a GPU)
    ⛔              something failed
    not built       no tests yet
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFIX_ORDER = {"w": 0, "h": 1, "e": 2, "hw": 3}


@dataclass
class Result:
    target: str
    tests: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0

    @property
    def passed(self) -> int:
        return self.tests - self.failed - self.errors - self.skipped

    @property
    def ran(self) -> int:
        return self.tests - self.skipped


def order_key(path: Path):
    m = re.fullmatch(r"([a-z]+?)(\d*)", path.name)
    if not m:
        return (9, 0, path.name)
    prefix, num = m.groups()
    return (PREFIX_ORDER.get(prefix, 9), int(num) if num else 0, path.name)


def discover_targets(root: Path = ROOT) -> list[Path]:
    found = []
    for parent in ("weeks", "exams"):
        base = root / parent
        if base.is_dir():
            found += [d for d in base.iterdir() if d.is_dir() and any(d.glob("test_*.py"))]
    return sorted(found, key=lambda p: (0 if p.parent.name == "weeks" else 1, order_key(p)))


def parse_junit(xml_path: Path, target: str) -> Result:
    result = Result(target)
    if not Path(xml_path).exists():
        result.errors = 1
        return result
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    for s in suites:
        result.tests += int(s.get("tests", 0))
        result.failed += int(s.get("failures", 0))
        result.errors += int(s.get("errors", 0))
        result.skipped += int(s.get("skipped", 0))
    return result


def run_pytest(target: Path, solutions: bool, root: Path = ROOT) -> Result:
    env = dict(os.environ)
    env.pop("ML_SOLUTIONS", None)
    if solutions:
        env["ML_SOLUTIONS"] = "1"
    rel = str(Path(target).resolve().relative_to(Path(root).resolve()))
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "report.xml"
        subprocess.run(
            [sys.executable, "-m", "pytest", rel, "-q", f"--junitxml={xml}"],
            cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return parse_junit(xml, rel)


def gate(r: Result) -> str:
    if r.tests == 0 and not r.errors:
        return "not built"
    if r.failed or r.errors or r.passed < r.ran:
        return "⛔"
    if r.skipped:
        return "🟡 run GPU tests"
    return "✅"


def missing_solutions(target: Path, root: Path = ROOT) -> list[str]:
    target = Path(target).resolve()
    sol_dir = Path(root).resolve() / "solutions" / target.relative_to(Path(root).resolve())
    return [
        f.name for f in sorted(target.glob("*.py"))
        if not f.name.startswith("test_") and not (sol_dir / f.name).exists()
    ]


def verify(targets: list[Path], root: Path = ROOT) -> list[str]:
    problems = []
    for t in targets:
        label = str(Path(t).resolve().relative_to(Path(root).resolve()))
        for name in missing_solutions(t, root):
            problems.append(f"{label}: no solution file for {name}")
        sol = run_pytest(t, solutions=True, root=root)
        stub = run_pytest(t, solutions=False, root=root)
        if sol.tests == 0:
            problems.append(f"{label}: no tests collected")
        if sol.failed or sol.errors:
            problems.append(f"{label}: {sol.failed + sol.errors} test(s) fail against solutions")
        if stub.passed:
            problems.append(f"{label}: {stub.passed} test(s) pass against the blank stubs, so they don't test the work")
        if sol.skipped:
            print(f"note: {label}: {sol.skipped} GPU/Neuron test(s) not verified on this machine")
    return problems


def print_table(results: list[Result]) -> None:
    width = max([len(r.target) for r in results] + [6])
    print(f"{'target':<{width}}  {'passed':>9}  {'skipped':>7}  gate")
    for r in results:
        score = f"{r.passed}/{r.ran}" if r.tests else "-"
        print(f"{r.target:<{width}}  {score:>9}  {r.skipped:>7}  {gate(r)}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", help="week or exam folders (default: all)")
    ap.add_argument("--solutions", action="store_true", help="grade the reference solutions instead of your files")
    ap.add_argument("--verify", action="store_true", help="authoring check: solutions pass, stubs fail")
    args = ap.parse_args(argv)
    targets = [Path(t) for t in args.targets] or discover_targets()
    if args.verify:
        problems = verify(targets)
        for p in problems:
            print(f"PROBLEM  {p}")
        print("verify: OK" if not problems else f"verify: {len(problems)} problem(s)")
        return 1 if problems else 0
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
        results = list(pool.map(lambda t: run_pytest(t, args.solutions), targets))
    print_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
