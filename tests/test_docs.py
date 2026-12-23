"""文件與 CI｜公開文件之間的連結沒有斷；每一份自動產生的頁面，CI 都會檢查、上傳並回寫。

Links between the public documents: a file that moved or was deleted must not leave a dead link behind.
"""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "research").glob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_relative_links_point_at_existing_files(page):
    targets = re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf-8"))
    dead = [t for t in targets if not re.match(r"[a-z]+:", t) and not (page.parent / t).exists()]
    assert not dead


def test_ci_checks_uploads_and_commits_every_generated_page():
    generated = sorted(page.name for page in (ROOT / "docs").glob("*.md") if "<!-- Generated." in page.read_text(encoding="utf-8"))
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    generate, upload, commit = [step for step in workflow["jobs"]["lineage"]["steps"] if "docs/" in str(step)]
    # a page missing from the first list can go stale without failing CI
    for text, pattern in ((generate["run"], r"docs/([\w-]+\.md)"), (upload["with"]["path"], r"docs/([\w-]+\.md)"),
                          (commit["run"], r"--rawfile \w+ docs/(\S+)"), (commit["run"], r'path: "docs/([^"]+)"')):
        assert sorted(re.findall(pattern, text)) == generated
