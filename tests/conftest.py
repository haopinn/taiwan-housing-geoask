"""On pull requests, skip tests the change cannot affect: all but DOC_TESTS for documentation, else only dbt builds.

CI sets SKIP_UNAFFECTED_TESTS=true for pull requests only, so pushes to main and local runs test everything.
"""
import ast
import os
import subprocess
from functools import cache
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
# Test files that run real dbt builds. One missing here is never skipped, only slow.
DBT_TESTS = ("test_analysis_query.py", "test_demo.py", "test_parquet_dbt_pipeline.py", "test_rent_deals.py",
             "test_silver_build.py")
DOC_TESTS = ("test_analysis_page.py",)   # test files that read docs/ or a Markdown file
UNRELATED = ("docs/", "research/", "evals/", "systemd/", ".agents/")


@cache
def _imports(path: Path) -> list[Path]:
    """The repository files a Python file imports, function-level imports included."""
    found = []
    package = path.relative_to(ROOT).parent.parts
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else ()
            module = ".".join([*base, *filter(None, [node.module])])
            names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        for name in names:
            relative = name.replace(".", "/") + ".py"
            found += [p for p in (ROOT / relative, TESTS / relative) if p.is_file()][:1]
    return found


@cache
def modules(test_file: str) -> set[str]:
    """Every repository file a test file runs: itself, this conftest and all they import, as repository paths."""
    seen, todo = set(), [TESTS / test_file, Path(__file__).resolve()]
    while todo:
        path = todo.pop()
        if path not in seen:
            seen.add(path)
            todo.extend(_imports(path))
    return {path.relative_to(ROOT).as_posix() for path in seen}


def affects(path: str, used: set[str]) -> bool:
    """Whether a changed file can change a dbt test that runs the files in `used`. Unknown kinds of file can."""
    if path.startswith("dbt/"):
        return True
    if path.startswith("app/") and "app/p0b.py" in used:   # the served app also reads its templates and static files
        return True
    if path.endswith(".py"):
        return path in used or path.endswith("/__init__.py")   # a package runs its __init__ for any submodule
    return not path.endswith(".md") and not path.startswith((*UNRELATED, "app/"))


def is_documentation(path: str) -> bool:
    return path.startswith("docs/") or (path.endswith(".md") and not path.startswith("dbt/"))   # dbt parses its Markdown


def skip_reason(test_file: str, changed: list[str]) -> str | None:
    """Why a pull request with these changed files skips a test file; None when it runs."""
    if changed and all(map(is_documentation, changed)):
        return None if test_file in DOC_TESTS else "this pull request only changes documentation"
    if test_file not in DBT_TESTS or any(affects(path, modules(test_file)) for path in changed):
        return None
    return "this pull request does not touch what this dbt test file runs"


def changed_files(repo: Path) -> list[str]:
    """What the pull request changes: CI checks out its merge commit, whose first parent is the base branch."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout
    git("rev-parse", "--verify", "HEAD^2")   # not a merge commit: fail instead of comparing with the wrong parent
    return git("diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD").split("\0")[:-1]


def pytest_collection_modifyitems(items):
    if os.environ.get("SKIP_UNAFFECTED_TESTS") != "true":
        return
    changed = changed_files(ROOT)
    reasons = {name: skip_reason(name, changed) for name in {item.path.name for item in items}}
    for item in items:
        if reasons[item.path.name]:
            item.add_marker(pytest.mark.skip(reason=reasons[item.path.name]))
