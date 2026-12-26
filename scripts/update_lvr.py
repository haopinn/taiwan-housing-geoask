"""Download the LVR releases published since the pinned season packages and list the files the app's build reads.

    uv run --locked python -m scripts.update_lvr

The register publishes on the 1st, 11th and 21st. It serves the newest package at one address, moves it to a list of past
packages with late records added, and replaces a quarter's nine packages with one season package. The app reads each period
once: the season package, else the past package, else the one first served. Older versions stay on disk, unread.
A release that fails is skipped and the run exits 1; the list then keeps the version that worked before.
Training does not read this list: a new season joins it by hand, after the model is verified on it.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
import zipfile
from collections.abc import Iterable
from datetime import date, datetime, timedelta
from pathlib import Path

from scripts.backfill_lvr_sales import backfill
from scripts.download_lvr_sales import _atomic_write_json, download_latest
from scripts.geocode_moa_locations import RECENT_RELEASES, SOURCE_ROOT
from scripts.pin_valuation_data import RAW_ROOT
from scripts.prepare_lvr_parquet import convert_archive_to_parquet

SITE = "https://plvr.land.moi.gov.tw/"
CURRENT_URL = SITE + "opendata/lvr_landcsv.zip"
PAST_URL = SITE + "DownloadHistory?type=history&fileName="
LAST_PINNED_SEASON = "115S3"  # the version-controlled lists and p0b_history.json end here
MARKETS = ("sales", "presale", "rent")  # also the converter's cohort names


def season_of(published: date) -> str:
    """The season package that replaces a release: 115S4 holds the nine published from 10-01 to 12-21 of 2026."""
    return f"{published.year - 1911}S{(published.month + 2) // 3}"


def published_on(build_time: str) -> date:
    """The day a package came out, from the sales registrations its build_time.xml says it covers (1st-10th: the 21st)."""
    found = re.search(r"登記日期\s*(\d{3})年(\d{1,2})月(1|11|21)日", build_time)
    if not found:
        raise ValueError("no registration period")
    first, day = date(int(found[1]) + 1911, int(found[2]), 1), int(found[3])
    return first.replace(day=21) if day == 1 else (first + timedelta(days=31)).replace(day=day - 10)


def chosen(held: dict[date, list[dict]], seasons: Iterable[str]) -> dict[date, list[dict]]:
    """Releases no held season covers, oldest first, each with its versions in the order to try them."""
    covered = set(seasons)
    return {published: sorted(held[published], reverse=True,
                              key=lambda meta: (meta["source_url"].startswith(PAST_URL), meta["downloaded_at_utc"]))
            for published in sorted(held) if held[published] and season_of(published) not in covered}


def _open(url: str, method: str = "GET"):
    request = urllib.request.Request(url, method=method, headers={"User-Agent": "house-pricing-data-poc/0.1"})
    return urllib.request.urlopen(request, timeout=60)


def _listed(page: str, heading: str, pattern: str) -> list[str]:
    with _open(SITE + page) as response:
        text = response.read().decode("utf-8")
    if heading not in text:
        raise RuntimeError(f"{page} changed")
    return sorted(set(re.findall(pattern, text)))


def _versions(folder: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) | {"archive": path.with_suffix(".zip")}
            for path in sorted(folder.glob("sha256-*.json"))]


def _convert(archive: Path, parquet_root: Path, folder: str) -> dict[str, str]:
    """The three markets of one archive, as paths below the Parquet root. `folder` has {} where the market goes."""
    outputs = {market: Path(convert_archive_to_parquet(archive, parquet_root / folder.format(market), cohort=market)["output_dir"])
               for market in MARKETS}
    return {market: (output / "main.parquet").relative_to(parquet_root).as_posix() for market, output in outputs.items()}


def update(raw_root: Path = RAW_ROOT, parquet_root: Path = SOURCE_ROOT) -> list[str]:
    """Fetch what is new, then rewrite the list. Returns the releases that failed, without addresses or URLs."""
    failed, inputs, seasons = [], {market: [] for market in MARKETS}, []

    def attempt(label: str, step):
        try:
            return step()
        except Exception as error:  # one bad release must not hold back the others
            failed.append(f"{label}: {type(error).__name__}")
            return None

    def add(label: str, paths: dict[str, str]) -> None:
        print(f"{label}: ready", flush=True)
        for market, path in paths.items():
            inputs[market].append(path)

    def fetch_season(season: str) -> dict[str, str]:
        raw = raw_root / "sales_history" / f"season={season}"
        if not _versions(raw):
            backfill(season, season, raw_root / "sales_history", parquet_root / "sales_history")
        latest = max(_versions(raw), key=lambda meta: meta["downloaded_at_utc"])
        return _convert(latest["archive"], parquet_root, f"{{}}_history/{raw.name}")

    def fetch_current() -> None:
        with _open(CURRENT_URL, "HEAD") as response:
            stamp = response.headers["Last-Modified"]
        if all(meta["response_headers"]["last_modified"] != stamp for meta in _versions(newest)):
            download_latest(CURRENT_URL, newest, regular_sales_only=True)

    def period(meta: dict) -> date:
        with zipfile.ZipFile(meta["archive"]) as archive:
            return published_on(archive.read("build_time.xml").decode("utf-8"))

    recent = raw_root / "recent"
    newest = recent / "newest"  # one folder for all of them: the build refuses the same archive in two places
    available = _listed("DownloadSeason_ajax_list", "前季下載", r'<option value="(1\d{2}S[1-4])"')
    if not available:
        raise RuntimeError("no seasons listed")
    past = _listed("DownloadHistory_ajax_list", "前期下載", r"downloadLast\('(\d{8})'\)")
    for season in (s for s in available if s > LAST_PINNED_SEASON):
        if paths := attempt(season, lambda: fetch_season(season)):
            seasons.append(season)
            add(season, paths)
    for stamp in past:
        published = datetime.strptime(stamp, "%Y%m%d").date()
        folder = recent / f"published={published}"
        if (season_of(published) > LAST_PINNED_SEASON and season_of(published) not in seasons
                and not any(meta["source_url"].startswith(PAST_URL) for meta in _versions(folder))):
            attempt(str(published), lambda: download_latest(PAST_URL + stamp, folder, allow_octet_stream=True,
                                                            regular_sales_only=True))
    attempt("newest release", fetch_current)

    held = {date.fromisoformat(folder.name.removeprefix("published=")): _versions(folder)
            for folder in recent.glob("published=*")}
    for meta in _versions(newest):
        if day := attempt("newest release", lambda: period(meta)):
            held.setdefault(day, []).append(meta)
    for published, versions in chosen(held, seasons).items():
        folder = f"published={published}"
        for meta in versions:
            if paths := attempt(str(published), lambda: _convert(meta["archive"], parquet_root, f"recent/{{}}/{folder}")):
                add(str(published), paths)
                break
    if inputs["sales"]:
        _atomic_write_json(parquet_root / RECENT_RELEASES.name, inputs)
    return failed


def main() -> int:
    try:
        failed = update()
    except Exception as error:
        failed = [f"official lists: {type(error).__name__}"]
    for line in failed:
        print(f"FAILED {line}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
