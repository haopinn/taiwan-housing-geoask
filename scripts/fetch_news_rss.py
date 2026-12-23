"""Collect news and notice RSS/CSV feeds into a private SQLite store (data/news/rss.sqlite, mode 0600).

Each run fetches every feed once, keeps the first version of each item it sees, and records one fetches row per feed.
Run every hour by systemd (house-pricing-news-rss.timer); the DAILY feeds are asked until they answer, once a day. The command prints counts only, never titles or links.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

FEEDS: dict[str, str] = {
    "cna_local": "https://feeds.feedburner.com/rsscna/local",
    "cna_finance": "https://feeds.feedburner.com/rsscna/finance",
    "ettoday_house": "https://www.ettoday.net/rssfeed/house.xml",
    "moi_news": "https://www.moi.gov.tw/OpenData.aspx?SN=76F358C679FAD4CF",
    "taipei_bulletin": "https://www.gov.taipei/OpenData.aspx?SN=9BB844180349DC88",
    "ntpc_renewal": "https://data.ntpc.gov.tw/api/datasets/10a52726-1bd2-4721-81d0-bb25ce01ea37/csv/file",
    "cbc_press": "https://www.cbc.gov.tw/tw/rss-302-1.xml",
}
# The other notices on this board name private people (court, debt, death), so they are counted and never written.
KEEP: dict[str, re.Pattern[str]] = {"taipei_bulletin": re.compile("都市更新|都更|都市計畫|都市設計|徵收|重劃|地上權|容積|危老")}
# These reach back over a year, so a missed day loses nothing: ask once a day, again an hour after a failure, and a failure
# does not fail the run. The central bank's 3 MB feed takes about 30 s and sometimes never answers.
DAILY = {"cbc_press", "ntpc_renewal"}
MAX_BYTES = 16 * 1024 * 1024
MISSING_COLUMNS = "missing columns"
CSV_COLUMNS = {"title", "pubDate", "description", "link"}
COUNTS = ("total", "new", "known", "skipped", "invalid")

ITEMS_SCHEMA = """CREATE TABLE IF NOT EXISTS items (
    feed TEXT NOT NULL, key TEXT NOT NULL, title TEXT NOT NULL, summary TEXT NOT NULL, link TEXT NOT NULL,
    published_at TEXT, first_seen_at TEXT NOT NULL, PRIMARY KEY (feed, key))"""
FETCHES_SCHEMA = """CREATE TABLE IF NOT EXISTS fetches (
    feed TEXT NOT NULL, fetched_at TEXT NOT NULL, total INTEGER NOT NULL, new INTEGER NOT NULL,
    known INTEGER NOT NULL, skipped INTEGER NOT NULL, invalid INTEGER NOT NULL, oldest_published_at TEXT,
    error TEXT)"""
INSERT_ITEM = ("INSERT INTO items (feed, key, title, summary, link, published_at, first_seen_at) "
               "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (feed, key) DO NOTHING")


def fetch(url: str, timeout: int = 30) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "rss-fetch/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise ValueError("unexpected status")
        body = response.read(MAX_BYTES + 1)
        # A dropped connection does not raise here; a cut CSV would still parse and its last row would be kept for good.
        if response.length:
            raise ValueError("response too large or cut short")
    if len(body) > MAX_BYTES:
        raise ValueError("response too large")
    return body


def parse(feed: str, body: bytes) -> list[dict]:
    if feed == "ntpc_renewal":
        reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig"), newline=""))
        if not CSV_COLUMNS <= set(reader.fieldnames or []):
            raise ValueError(MISSING_COLUMNS)
        return [_record(row["title"] or "", row["description"] or "", row["link"] or "", "",
                        _ntpc_date(row["pubDate"] or "")) for row in reader]
    return [_record(node.findtext("title", ""), node.findtext("description", ""), node.findtext("link", ""),
                    node.findtext("guid", ""), _rss_date(node.findtext("pubDate", "")))
            for node in ET.fromstring(body).iter("item")]


def collect(db_path: Path, get=fetch, now: datetime | None = None) -> list[dict]:
    if now is None:
        now = datetime.now(timezone.utc).replace(microsecond=0)
    stamp = now.isoformat()
    _open(db_path)
    rows = []
    with closing(sqlite3.connect(db_path)) as db:
        db.execute(ITEMS_SCHEMA)
        db.execute(FETCHES_SCHEMA)
        for feed, url in FEEDS.items():
            if feed in DAILY and _answered_today(db, feed, now):
                continue
            try:
                parsed, failure = parse(feed, get(url, 120 if feed in DAILY else 30)), None
            except Exception as error:
                parsed, failure = [], _label(error)
            with db:  # one transaction per feed: its items and its fetches row
                rows.append(_store(db, feed, parsed, failure, stamp))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect news and notice feeds into a private SQLite store.")
    parser.add_argument("--db", type=Path, default=Path("data/news/rss.sqlite"))
    args = parser.parse_args(argv)
    rows = collect(args.db)
    for row in rows:
        print(_line(row))
    # One line for the host's crawler monitor, which reads it from journald. Counts and error types only.
    print(json.dumps({"event": "crawler_run", "new": sum(row["new"] for row in rows),
                      "feeds": {row["feed"]: {"new": row["new"], "error": row["error"], "daily": row["feed"] in DAILY}
                                for row in rows}}))
    return 1 if any(row["error"] and row["feed"] not in DAILY for row in rows) else 0


def _answered_today(db: sqlite3.Connection, feed: str, now: datetime) -> bool:
    # By total, not by error: a bad date also sets error, and asking again would not mend it.
    last = db.execute("SELECT max(fetched_at) FROM fetches WHERE feed = ? AND total > 0", (feed,)).fetchone()[0]
    return last is not None and now - datetime.fromisoformat(last) < timedelta(hours=23)


def _open(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.close(os.open(db_path, os.O_CREAT | os.O_WRONLY, 0o600))  # private before SQLite first opens it
    os.chmod(db_path, 0o600)


def _record(title: str, summary: str, link: str, guid: str, when: datetime | None) -> dict:
    title, link, guid = title.strip(), link.strip(), guid.strip()
    # Several Taipei notices share one broken link, so the title is part of the key unless a guid exists.
    key = guid or f"{link}\n{title}"
    return {"key": key, "title": title, "summary": summary, "link": link, "published_at": _iso_utc(when)}


def _rss_date(text: str) -> datetime | None:
    try:
        return parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None


def _ntpc_date(text: str) -> datetime | None:
    try:
        return datetime.strptime(text, "%m/%d/%Y %H:%M:%S GMT").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _iso_utc(when: datetime | None) -> str | None:
    if when is None or when.tzinfo is None:
        return None
    try:
        return when.astimezone(timezone.utc).isoformat()
    except OverflowError:  # the last hours of year 9999 with a negative offset
        return None


def _label(failure: Exception) -> str:
    if isinstance(failure, urllib.error.HTTPError):
        return f"HTTPError {failure.code}"
    if str(failure) == MISSING_COLUMNS:  # only parse() raises this text; other messages may hold a URL
        return MISSING_COLUMNS
    return type(failure).__name__


def _store(db: sqlite3.Connection, feed: str, parsed: list[dict], failure: str | None, stamp: str) -> dict:
    seen_before = db.execute("SELECT 1 FROM items WHERE feed = ? LIMIT 1", (feed,)).fetchone()
    counts = dict.fromkeys(COUNTS, 0)
    counts["total"] = len(parsed)
    bad_dates = 0
    for entry in parsed:
        if not entry["title"] or not entry["link"]:
            counts["invalid"] += 1
        elif feed in KEEP and not KEEP[feed].search(entry["title"]):
            counts["skipped"] += 1
        else:
            bad_dates += entry["published_at"] is None
            added = db.execute(INSERT_ITEM, (feed, entry["key"], entry["title"], entry["summary"], entry["link"],
                                             entry["published_at"], stamp)).rowcount
            counts["new" if added else "known"] += 1
    problems = [failure] if failure else []
    if not failure:
        if not parsed:
            problems.append("empty feed")
        if counts["invalid"]:
            problems.append(f"{counts['invalid']} without title or link")
        if bad_dates:
            problems.append(f"{bad_dates} bad dates")
        # Nothing overlaps an earlier fetch, so items may have been missed. By key, not by time: feeds lag over an hour.
        if seen_before and counts["new"] and not counts["known"]:
            problems.append("gap")
    row = {"feed": feed, "fetched_at": stamp, **counts,
           "oldest_published_at": min((e["published_at"] for e in parsed if e["published_at"]), default=None),
           "error": "; ".join(problems) or None}
    db.execute(f"INSERT INTO fetches ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
    return row


def _line(row: dict) -> str:
    parts = [f"{row['feed']:<16}"]
    if row["total"]:
        parts.append(" ".join(f"{name}={row[name]}" for name in COUNTS))
    if row["error"]:
        parts.append(f"FAILED {row['error']}")
    return " ".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())
