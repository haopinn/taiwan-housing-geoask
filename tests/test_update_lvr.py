"""資料進來｜每天抓新一期時，同一期只採一份（季包、補件後的前期檔、當期檔依序優先）；重跑不重抓，壞的一期不影響其他期，也不會洗掉原本能用的清單。"""
from __future__ import annotations

import io
import json
import re
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pytest
from hypothesis import example, given, strategies as st

from app import analysis_history
from scripts import update_lvr
from scripts.pin_valuation_data import _archive_index
from scripts.update_lvr import CURRENT_URL, PAST_URL, chosen, published_on, season_of, update
from test_parquet_dbt_pipeline import make_fixture_zip

FIRST, PAST = "first", "past"  # the package as first served, and the one re-served later with late records


def version(kind, at="2026-12-25T00:00:00+00:00"):
    return {"source_url": PAST_URL + "x" if kind == PAST else CURRENT_URL, "downloaded_at_utc": at, "release_id": f"{kind}-{at}"}


Q4 = [date(2026, month, day) for month in (10, 11, 12) for day in (1, 11, 21)]
NEXT = date(2027, 1, 1)


@pytest.mark.parametrize("held, seasons, expected", [
    ({Q4[-1]: [FIRST]}, [], {Q4[-1]: FIRST}),
    ({Q4[5]: [FIRST, PAST]}, [], {Q4[5]: PAST}),
    ({day: [PAST] for day in Q4}, ["115S4"], {}),
    ({**{day: [PAST] for day in Q4}, NEXT: [FIRST]}, ["115S4"], {NEXT: FIRST}),
])
def test_each_period_is_read_from_one_package(held, seasons, expected):
    picked = chosen({day: [version(kind) for kind in kinds] for day, kinds in held.items()}, seasons)
    assert {day: versions[0]["source_url"].startswith(PAST_URL) for day, versions in picked.items()} == {
        day: kind == PAST for day, kind in expected.items()}


DAYS = st.builds(date, st.integers(2026, 2028), st.integers(1, 12), st.sampled_from([1, 11, 21]))
VERSIONS = st.lists(st.builds(version, st.sampled_from([FIRST, PAST]),
                              st.integers(10, 28).map(lambda day: f"2026-12-{day}T00:00:00+00:00")), max_size=4)


@given(st.dictionaries(DAYS, VERSIONS, max_size=12),
       st.sets(st.sampled_from([f"{year}S{quarter}" for year in (115, 116, 117) for quarter in (1, 2, 3, 4)])))
@example({Q4[0]: [version(FIRST, "2026-12-28T00:00:00+00:00"), version(PAST, "2026-12-10T00:00:00+00:00")]}, set())
@example({Q4[0]: [version(PAST)]}, {"115S4"})
def test_a_period_is_never_lost_nor_read_twice(held, seasons):
    picked = chosen(held, seasons)
    for day, versions in held.items():
        quarter = f"{day.year - 1911}S{1 + (day.month - 1) // 3}"
        assert (day in picked) == (bool(versions) and quarter not in seasons)  # the season package, or its releases
        if day in picked and any(v["source_url"].startswith(PAST_URL) for v in versions):
            assert picked[day][0]["source_url"].startswith(PAST_URL)            # late records win, whenever fetched
    assert set(picked) <= set(held) and list(picked) == sorted(picked)
    backwards = {day: versions[::-1] for day, versions in reversed(held.items())}
    assert {d: v[0]["release_id"] for d, v in chosen(backwards, seasons).items()} == {
        d: v[0]["release_id"] for d, v in picked.items()}


class Register:
    """The official site: two list pages, the newest package and the packages behind the lists."""

    def __init__(self, tmp_path):
        make_fixture_zip(tmp_path / "base.zip")
        self.base = (tmp_path / "base.zip").read_bytes()
        self.past, self.seasons, self.downloads = {}, {}, []
        self.newest = (self.package("newest", "115年12月1日"), "Mon, 21 Dec 2026 00:00:47 GMT")
        self.pages = {"DownloadSeason_ajax_list": "前季下載", "DownloadHistory_ajax_list": "前期下載"}

    def package(self, note: str, registered_from: str = "") -> bytes:
        payload = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(self.base)) as base, zipfile.ZipFile(payload, "w") as archive:
            for name in base.namelist():
                archive.writestr(name, base.read(name) if name != "build_time.xml" else
                                 f"<lvr_time>登記日期 {registered_from}至 115年12月10日之買賣案件</lvr_time>")
            archive.writestr("note", note)  # not in the Manifest: only makes the bytes differ
        return payload.getvalue()

    def urlopen(self, request, timeout):
        url, headers = request.full_url, {"Content-Type": "application/octet-stream"}
        name = url.rsplit("/", 1)[-1]
        if name in self.pages:
            options = "".join(f'<option value="{season}">' for season in ["115S3", *self.seasons])
            links = "".join(f"downloadLast('{stamp}');" for stamp in self.past)
            body = (self.pages[name] + (options if "Season" in name else links)).encode()
        elif url == CURRENT_URL:
            body, stamp = self.newest
            headers = {"Content-Type": "application/zip", "Last-Modified": stamp}
        else:
            body = self.past[url.removeprefix(PAST_URL)] if url.startswith(PAST_URL) else self.seasons[
                re.search(r"season=(\w+)", url)[1]]
        if name not in self.pages and request.get_method() == "GET":
            self.downloads.append(url)
        response = io.BytesIO(b"" if request.get_method() == "HEAD" else body)
        response.status, response.headers = 200, headers
        return response


@pytest.fixture
def register(tmp_path, monkeypatch):
    site = Register(tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", site.urlopen)
    return site


@pytest.fixture
def run(tmp_path):
    raw, parquet = tmp_path / "raw", tmp_path / "parquet"

    def once():
        failed = update(raw, parquet)
        listing = json.loads((parquet / "recent_releases.json").read_text())
        assert all((parquet / path).is_file() for paths in listing.values() for path in paths)
        periods = {market: [re.search(r"(?:published|season)=([^/]+)", path)[1] for path in paths]
                   for market, paths in listing.items()}
        assert periods["sales"] == periods["presale"] == periods["rent"]
        return failed, periods["sales"], listing
    once.raw, once.parquet = raw, parquet
    return once


def test_a_second_run_downloads_nothing(register, run, monkeypatch):
    register.past = {"20261201": register.package("1201"), "20261211": register.package("1211")}
    first = run()
    assert first[:2] == ([], ["2026-12-01", "2026-12-11", "2026-12-21"]) and len(register.downloads) == 3
    register.downloads.clear()
    assert run() == first and register.downloads == []
    monkeypatch.setattr(analysis_history, "SOURCE_ROOT", run.parquet)  # the list is in the format the build reads
    assert [len(paths) for paths in analysis_history.history_inputs(run.parquet / "recent_releases.json")] == [3, 3, 3]


def test_late_records_then_the_season_package_replace_what_was_served_first(register, run):
    _, _, served_first = run()
    register.past = {"20261221": register.package("with late records")}
    register.newest = (register.package("january", "115年12月11日"), "Fri, 01 Jan 2027 00:00:30 GMT")
    failed, periods, with_late_records = run()
    assert (failed, periods) == ([], ["2026-12-21", "2027-01-01"])
    assert with_late_records["sales"][0] != served_first["sales"][0]
    register.seasons = {"115S4": register.package("season")}
    failed, periods, listing = run()
    assert (failed, periods) == ([], ["115S4", "2027-01-01"])
    assert listing["sales"][0].startswith("sales_history/season=115S4/")  # where the pinned lists expect it later
    assert len(list(run.raw.glob("recent/*/*.zip"))) == 3  # nothing is deleted


def test_the_newest_package_is_fetched_again_when_it_is_reissued(register, run):
    run()
    register.newest = (register.package("reissued", "115年12月1日"), "Tue, 22 Dec 2026 03:00:00 GMT")
    register.downloads.clear()
    assert run()[:2] == ([], ["2026-12-21"]) and register.downloads == [CURRENT_URL]


def test_the_file_date_does_not_decide_the_period(register, run):
    """The build refuses the same archive twice, so a touched file must not become a second release."""
    first = run()
    register.newest = (register.newest[0], "Fri, 01 Jan 2027 02:00:00 GMT")
    assert run() == first
    assert len(_archive_index(run.raw.rglob("sha256-*.zip"))) == 1
    register.newest = (register.package("january", "115年12月11日"), "Thu, 31 Dec 2026 15:50:00 GMT")  # out ten minutes early
    assert run()[:2] == ([], ["2026-12-21", "2027-01-01"])


def test_a_newest_package_without_its_period_is_refused(register, run):
    run()
    register.newest = (register.package("no period"), "Fri, 01 Jan 2027 00:00:30 GMT")
    failed, periods, _ = run()
    assert failed == ["newest release: ValueError"] and periods == ["2026-12-21"]


@given(DAYS)
def test_a_release_comes_out_ten_days_after_the_period_it_covers(day):
    """Registrations of the 1st-10th come out on the 21st, of the 11th-20th on the 1st, of the 21st-end on the 11th."""
    last = {21: day.replace(day=10), 1: day - timedelta(days=1), 11: day.replace(day=1) - timedelta(days=1)}[day.day]
    start = last.replace(day={21: 1, 1: 11, 11: 21}[day.day])
    assert published_on(f"登記日期 {start.year - 1911}年{start.month}月{start.day}日至") == day


def test_a_bad_release_is_skipped_and_retried(register, run):
    register.past = {"20261201": b"not a zip", "20261211": register.package("1211")}
    failed, periods, _ = run()
    assert failed == ["2026-12-01: ArchiveValidationError"] and periods == ["2026-12-11", "2026-12-21"]
    register.past["20261201"] = register.package("1201")
    assert run()[:2] == ([], ["2026-12-01", "2026-12-11", "2026-12-21"])


def test_a_past_package_that_cannot_be_converted_leaves_the_first_one_in_use(register, run, monkeypatch):
    _, _, served_first = run()
    register.past = {"20261221": register.package("changed columns")}
    convert = update_lvr.convert_archive_to_parquet

    def refuse_new(archive, *args, **options):
        if archive.stem not in served_first["sales"][0]:
            raise ValueError("source header changed")
        return convert(archive, *args, **options)
    monkeypatch.setattr(update_lvr, "convert_archive_to_parquet", refuse_new)
    failed, _, listing = run()
    assert failed == ["2026-12-21: ValueError"] and listing == served_first


@pytest.mark.parametrize("page", ["DownloadSeason_ajax_list", "DownloadHistory_ajax_list"])
def test_a_changed_list_page_keeps_the_old_list(register, run, page):
    run()
    before = (run.parquet / "recent_releases.json").read_bytes()
    register.pages[page] = "maintenance"
    with pytest.raises(RuntimeError):
        update(run.raw, run.parquet)
    assert (run.parquet / "recent_releases.json").read_bytes() == before


def test_the_exit_code_says_whether_everything_arrived(monkeypatch, capsys):
    monkeypatch.setattr(update_lvr, "update", lambda: [])
    assert update_lvr.main() == 0
    monkeypatch.setattr(update_lvr, "update", lambda: ["2026-12-01: URLError"])
    assert update_lvr.main() == 1

    def unreachable():
        raise urllib.error.URLError("https://example.test/secret")
    monkeypatch.setattr(update_lvr, "update", unreachable)
    assert update_lvr.main() == 1
    assert capsys.readouterr().err.splitlines() == ["FAILED 2026-12-01: URLError", "FAILED official lists: URLError"]


def test_season_of_follows_the_register():
    assert {season_of(day) for day in Q4} == {"115S4"} and season_of(NEXT) == "116S1" and season_of(date(2026, 9, 21)) == "115S3"
