"""On pull requests that only change documentation (docs/ or a Markdown file at the root), run only the tests that read it (DOC_TESTS).

CI sets SKIP_UNAFFECTED_TESTS=true for pull requests only. Other pull requests, pushes to main and local runs test everything.
"""
import os
import subprocess
from pathlib import Path

import pytest

DOC_TESTS = ("test_docs.py",)   # test files that read docs/ or a Markdown file at the repository root


def is_documentation(path: str) -> bool:
    return path.startswith("docs/") or (path.endswith(".md") and "/" not in path)   # Markdown in a folder may be code


def skip_reason(test_file: str, changed: list[str]) -> str | None:
    """Why a pull request with these changed files skips a test file; None when it runs."""
    if changed and all(map(is_documentation, changed)) and test_file not in DOC_TESTS:
        return "this pull request only changes documentation"
    return None


def changed_files(repo: Path) -> list[str]:
    """What the pull request changes: CI checks out its merge commit, whose first parent is the base branch."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout
    git("rev-parse", "--verify", "HEAD^2")   # not a merge commit: fail instead of comparing with the wrong parent
    return git("diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD").split("\0")[:-1]


def pytest_collection_modifyitems(items):
    if os.environ.get("SKIP_UNAFFECTED_TESTS") != "true":
        return
    changed = changed_files(Path(__file__).resolve().parent.parent)
    for item in items:
        if reason := skip_reason(item.path.name, changed):
            item.add_marker(pytest.mark.skip(reason=reason))
