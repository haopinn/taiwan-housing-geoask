"""Which tests a pull request runs (tests/conftest.py). Wrongly skipping one hides a broken change until main."""
import subprocess
from pathlib import Path

import pytest

from conftest import DOC_TESTS, changed_files, skip_reason

EVERY = {path.name for path in Path(__file__).parent.glob("test_*.py")}


def running(changed):
    return {name for name in EVERY if skip_reason(name, changed) is None}


@pytest.mark.parametrize("changed", [["docs/north-star.md"], ["README.md", "AGENTS.md"], ["docs/images/map.gif"],
                                     ["research/notes.md", "docs/decision-log.md"]])
def test_a_documentation_change_runs_only_the_tests_that_read_documentation(changed):
    assert running(changed) == set(DOC_TESTS)


@pytest.mark.parametrize("changed", [
    ["scripts/fetch_news_rss.py"], ["app/static/p0b.js"], ["systemd/house-pricing-news-rss.timer"],
    ["dbt/models/docs.md"],                                # dbt parses Markdown doc blocks
    ["tests/test_analysis_page.py"], ["tests/conftest.py"], ["uv.lock"], [".github/workflows/ci.yml"], ["a_new.kind"],
    ["docs/north-star.md", "a_new_folder/code.py"],        # one file that is not documentation is enough
    [],
])
def test_any_other_change_runs_every_test(changed):
    assert running(changed) == EVERY


def test_changed_files_are_the_pull_requests_own_changes(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *args], cwd=tmp_path, check=True,
                       capture_output=True)

    def commit(name, text):
        (tmp_path / name).write_text(text, encoding="utf-8")
        git("add", "-A")
        git("commit", "-m", name)

    git("init", "-b", "main")
    commit("old.py", "x = 1\n" * 20)
    git("checkout", "-b", "pr")
    git("mv", "old.py", "new.py")
    commit("說明.md", "text")
    git("checkout", "main")
    commit("only_on_main.py", "")
    with pytest.raises(subprocess.CalledProcessError):     # no merge commit: refuse to guess what the PR changed
        changed_files(tmp_path)
    git("merge", "--no-ff", "-m", "merge", "pr")
    assert sorted(changed_files(tmp_path)) == ["new.py", "old.py", "說明.md"]
