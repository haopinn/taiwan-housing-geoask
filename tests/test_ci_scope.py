"""Which tests a pull request runs (tests/conftest.py). Wrongly skipping one hides a broken change until main."""
import subprocess
from pathlib import Path

import pytest

from conftest import DBT_TESTS, changed_files, skip_reason

EVERY = {path.name for path in Path(__file__).parent.glob("test_*.py")}
ALL = set(DBT_TESTS)
DEMO = {"test_demo.py"}
SILVER = ALL - {"test_parquet_dbt_pipeline.py"}   # the pipeline test builds one release and never imports Silver


def running(changed):
    return {name for name in EVERY if skip_reason(name, changed) is None}


@pytest.mark.parametrize(("changed", "expected"), [
    (["scripts/fetch_news_rss.py", "tests/test_news_rss.py", "systemd/house-pricing-news-rss.timer"], set()),
    (["evals/text_to_sql/cases.yaml", "research/plot.png", ".agents/skills/x/run.sh"], set()),
    (["app/p0b.py"], DEMO),
    (["app/static/p0b.js"], DEMO),
    (["app/a_new_module.py"], DEMO),
    (["scripts/demo.py"], DEMO),
    (["scripts/build_silver.py"], SILVER),
    (["app/analysis_query.py"], SILVER),
    (["tests/test_p0b_data.py"], SILVER),                 # a helper the other test files import
    (["scripts/__init__.py"], ALL),
    (["scripts/run_lvr_pipeline.py"], {"test_parquet_dbt_pipeline.py"}),
    (["scripts/prepare_lvr_parquet.py"], ALL),
    (["dbt/macros/silver_candidates.sql"], ALL),
    (["dbt/models/docs.md"], ALL),                        # dbt parses Markdown doc blocks
    (["dbt/models/a_python_model.py"], ALL),
    (["tests/conftest.py"], ALL),
    (["tests/silver_golden.json"], ALL),
    (["uv.lock"], ALL),
    (["pyproject.toml"], ALL),
    ([".github/workflows/ci.yml"], ALL),
    (["a_new.kind"], ALL),
    (["docs/north-star.md", "dbt/dbt_project.yml"], ALL),  # one relevant file is enough
    (["docs/north-star.md", "scripts/fetch_news_rss.py"], set()),
    ([], set()),
])
def test_a_change_runs_the_dbt_tests_it_can_affect_and_every_other_test(changed, expected):
    assert running(changed) == EVERY - ALL | expected


@pytest.mark.parametrize("changed", [["docs/north-star.md"], ["README.md", "AGENTS.md"], ["docs/images/map.gif"],
                                     ["research/notes.md", "docs/decision-log.md"]])
def test_a_documentation_change_runs_only_the_tests_that_read_documentation(changed):
    assert running(changed) == {"test_analysis_page.py"}


@pytest.mark.parametrize("name", DBT_TESTS)
def test_changing_a_dbt_test_file_runs_that_file(name):
    assert name in running([f"tests/{name}"])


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
