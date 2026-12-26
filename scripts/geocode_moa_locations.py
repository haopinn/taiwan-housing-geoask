"""Resume MOA address and parcel-center lookups for a fixed set of LVR releases."""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import re
import signal
import sqlite3
import stat
import sys
import tempfile
import time
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event

import polars as pl
from dotenv import dotenv_values

from .geocode_moa_parcels import (
    ROOT, VERSION, WKID, ParcelReview, PilotError, SourceError, arcgis_error_code, decode_result,
    number_setting, parcel_fields, parse_geometry, private_file, response_error, retry_at, xy,
)
from .geocode_tgos import normalize_address
from .moa_http_transport import ADDRESS_ENDPOINT, ENDPOINT, MAX_BODY, ArcGISHttp, HttpFailure, HttpReply
from .moa_villages import BOUNDARY, Boundary, BuildError, load_boundary

RELEASES = Path(__file__).with_name("moa_location_releases.txt")
RENT_RELEASES = Path(__file__).with_name("moa_rent_releases.txt")
SOURCE_ROOT = ROOT / "data/parquet/moi_lvr"
RECENT_RELEASES = SOURCE_ROOT / "recent_releases.json"  # written by scripts.update_lvr: releases newer than the lists above
STATE = ROOT / "data/geocoding/moa-locations/state.sqlite3"
LOGGER = logging.getLogger(__name__)
BACKFILL_BATCH = 2000
# Additive village cache: one row per (matched address, NLSC boundary SHA-256). Readers verify the coordinates.
# The partial index serves village-bounded reads and the backfill scan over matched addresses.
VILLAGE_STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS location_villages (
        location_key TEXT NOT NULL REFERENCES locations(location_key),
        boundary_sha256 TEXT NOT NULL CHECK (length(boundary_sha256) = 64),
        longitude REAL NOT NULL, latitude REAL NOT NULL,
        village_code TEXT,
        status TEXT NOT NULL CHECK (status IN ('assigned', 'no_hit', 'multiple', 'unnamed')),
        PRIMARY KEY (location_key, boundary_sha256),
        CHECK ((status = 'assigned') = (village_code IS NOT NULL))
    )""",
    "CREATE INDEX IF NOT EXISTS source_links_location_key ON source_links(location_key, source_release_id, source_row_id)",
    """CREATE INDEX IF NOT EXISTS locations_matched_address
        ON locations(location_key, longitude, latitude, status, method)
        WHERE status = 'matched' AND method = 'address'""",
)
VILLAGE_UPSERT = """INSERT INTO location_villages (location_key, boundary_sha256, longitude, latitude, village_code, status)
    VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(location_key, boundary_sha256) DO UPDATE SET
    longitude = excluded.longitude, latitude = excluded.latitude,
    village_code = excluded.village_code, status = excluded.status"""
SECONDS_PER_DAY = 86400
TAIPEI_OFFSET = 8 * 3600
COOLDOWN = 300
DEFER = 300  # a failed address row waits this long; other rows keep moving
MAX_RETRIES = 3  # shortcut: a row failing this often becomes unknown with no re-queue, upgrade with a reset command after MOA recovers
LIVE_KINDS = ("address",)  # parcel-center lookups are paused; their pending rows stay queued
COLUMNS = ("source_release_id", "source_row_id", "土地位置建物門牌", "source_area_description", "鄉鎮市區")
KINDS = ("address", "parcel")
MIN_INTERVAL = 3
HAN = r"[\u3400-\u9fff]"
COUNTY = re.compile(rf"{HAN}{{1,3}}[縣市]")
DISTRICT = re.compile(rf"{HAN}+[區鄉鎮市]")
PARCEL = re.compile(rf"({HAN}+段)([0-9]{{1,4}}(?:-[0-9]{{1,4}})?)(地號|號)?")
ROAD_SECTION = re.compile(r"(?:路|街|大道)[一二三四五六七八九十廿百0-9]+段$")
FLOOR = r"(?:地下)?[0-9一二三四五六七八九十百零〇]+[樓層](?:之[0-9]+)?"
HAN_DIGITS = "〇一二三四五六七八九"
HOUSE = re.compile(rf"{HAN}[\u3400-\u9fff0-9]*?[0-9]+(?:之[0-9]+)?號(?:之[0-9]+)?(?:{FLOOR})?")


def section_numeral(match: re.Match) -> str:
    tens, ones = divmod(int(match[2]), 10)
    return match[1] + (HAN_DIGITS[tens] if tens > 1 else "") + ("十" if tens else "") + (HAN_DIGITS[ones] if ones else "") + "段"


def building(query: str) -> str:
    # 2段 and 二段 name one road section; the han spelling keys most existing MOA rows.
    query = re.sub(r"(路|街|大道)([1-9][0-9]?)段", section_numeral, query)
    # A digit floor right after 號之N is ambiguous (之1+10樓 vs 之11+0樓); leave such queries whole.
    return re.sub(rf"(號(?:之[0-9]+(?![0-9]))?){FLOOR}$", r"\1", query)


def classify(raw: str | None, area: str | None, district_name: str | None) -> tuple[str, str | None]:
    text = normalize_address(raw or "")
    if not text:
        return "excluded", None
    county = normalize_address(area or "").removesuffix("不動產買賣").removesuffix("不動產租賃")
    district = normalize_address(district_name or "")
    if (len(text) > 100 or not text.isprintable() or not COUNTY.fullmatch(county)
            or not DISTRICT.fullmatch(district)):
        return "review", None
    # Compare 台/臺 for administrative context only; keep the submitted spelling.
    district = "" if district.replace("台", "臺") == county.replace("台", "臺") else district
    prefix = county + district
    qualified = text.replace("台", "臺").startswith(prefix.replace("台", "臺"))
    local = text[len(prefix):] if qualified else text
    parcel = PARCEL.fullmatch(local)
    if parcel and not ROAD_SECTION.search(parcel[1]):
        if (not qualified and re.search(r"[市縣鄉鎮區]", parcel[1].split("段", 1)[0])) or (
                parcel[3] == "號" and not parcel[1].endswith("小段")):
            return "review", None
        # The existing parcel lookup was verified only with SpatialRefZone=本島.
        if county in {"澎湖縣", "金門縣", "連江縣"}:
            return "review", None
        admin = text[:len(prefix)] if qualified else prefix
        return "parcel", admin + parcel[1] + parcel[2] + "號"
    if qualified and "地號" not in local and not re.search(r"[0-9][至到][0-9]", local) and HOUSE.fullmatch(local):
        return "address", building(text)
    return "review", None


def release_paths(listing: Path = RELEASES) -> list[Path]:
    return [SOURCE_ROOT / line for line in listing.read_text(encoding="utf-8").splitlines() if line]


def classified_rows(paths: list[Path]):
    releases = [path.parent.name for path in paths]
    if not releases or len(set(releases)) != len(releases):
        raise PilotError("Expected a nonempty set of unique LVR releases")
    for path, release in zip(paths, releases):
        if path.name != "main.parquet" or not re.fullmatch(r"sha256-[a-f0-9]{64}", release):
            raise PilotError("Invalid pinned LVR release path")
        try:
            frame = pl.read_parquet(path, columns=list(COLUMNS)).select(*COLUMNS)
        except (OSError, pl.exceptions.PolarsError):
            raise PilotError("Could not read the pinned LVR main.parquet columns") from None
        if (any(dtype != pl.String for dtype in frame.dtypes) or not frame.height
                or frame[COLUMNS[0]].null_count() or frame[COLUMNS[0]].unique().to_list() != [release]
                or frame[COLUMNS[1]].null_count() or "" in frame[COLUMNS[1]]
                or frame[COLUMNS[1]].n_unique() != frame.height):
            raise PilotError("Invalid LVR source schema or non-unique release/row lineage")
        for release_id, row_id, raw, area, district in frame.iter_rows():
            kind, query = classify(raw, area, district)
            yield release_id, row_id, kind, query


def location_key(kind: str, query: str) -> str:
    version = VERSION if kind == "parcel" else "v1"
    return hashlib.sha256(f"moa-location\0{kind}\0{version}\0{WKID}\0{query}".encode()).hexdigest()


def dry_run(paths: list[Path]) -> str:
    counts: Counter[str] = Counter()
    distinct: dict[str, set[str]] = {kind: set() for kind in KINDS}
    for _, _, kind, query in classified_rows(paths):
        counts[kind] += 1
        if query is not None:
            distinct[kind].add(query)
    total = sum(len(keys) for keys in distinct.values())
    return (f"Dry run: {len(paths)} releases; {counts.total():,} source rows; zero requests.\n"
            f"Rows: address={counts['address']:,} parcel={counts['parcel']:,} "
            f"review={counts['review']:,} excluded={counts['excluded']:,}.\n"
            f"Distinct queries: {total:,} (address={len(distinct['address']):,}, parcel={len(distinct['parcel']):,}).\n"
            f"At {MIN_INTERVAL}s between queries: about {total * MIN_INTERVAL / SECONDS_PER_DAY:.1f} days, "
            "excluding response time, quota waits and cooldowns.")


class AddressReview(SourceError):
    """A recognized per-address outcome without trustworthy coordinates."""


def parse_address(reply: HttpReply, address: str) -> tuple[str, float | None, float | None, str | None]:
    payload = None
    if len(reply.body) <= MAX_BODY:
        try:
            payload = json.loads(reply.body)
        except (ValueError, RecursionError):
            pass
    if issue := response_error(reply.status, reply.retry_after, arcgis_code=arcgis_error_code(payload)):
        raise issue
    if not isinstance(payload, dict) or "error" in payload:
        raise SourceError("MOA address API returned an invalid JSON response")
    if payload.get("Status") == "查無資料" and payload.get("x") is None and payload.get("y") is None:
        return "no_match", None, None, None
    detail = payload.get("ErrMsg")
    if (payload.get("Status") == "定位失敗" and isinstance(detail, str)
            and {"address", "wkid", "x", "y"}.isdisjoint(payload)):
        summary = detail.partition("\n")[0].strip()
        # MOA combines several upstream errors here; it is not a verified no-match.
        if summary.startswith("查無") and "定位" in summary and "TGOS" in detail and "ESRI" in detail:
            raise AddressReview("MOA address lookup returned no usable result from its providers")
    returned = payload.get("address")
    status_ok = payload.get("Status") == "定位成功"
    address_present = isinstance(returned, str) and bool(returned.strip())
    fields_present = {"wkid", "x", "y"} <= payload.keys()
    if not (status_ok and address_present and fields_present):
        raise SourceError("MOA address API response failed envelope validation "
                          f"(status_ok={status_ok}, address_present={address_present}, fields_present={fields_present})")
    address_matches = normalize_address(returned) == address
    wkid_ok = type(payload["wkid"]) is int and payload["wkid"] == WKID
    try:
        coords = xy((payload["x"], payload["y"]))
    except (ValueError, OverflowError):
        coords = None
    if not wkid_ok or coords is None:
        issue = AddressReview if address_matches else SourceError
        raise issue(f"MOA address API response failed coordinate validation "
                    f"(address_matches={address_matches}, wkid_ok={wkid_ok}, coordinates_ok={coords is not None})")
    if not address_matches:
        return "review", None, None, None
    provider = payload["Method"] if isinstance(payload.get("Method"), str) else None
    return "matched", *coords, provider


def lookup(kind: str, address: str, address_fetch, parcel_fetch) -> tuple[str, float | None, float | None, str | None]:
    if kind == "address":
        return parse_address(address_fetch({"address": address, "wkid": str(WKID), "f": "pjson"}), address)
    reply = parcel_fetch(parcel_fields(address, VERSION))
    payload = decode_result(reply.body, reply.status, reply.retry_after)
    if not payload["ReturnResult"]:
        return "no_match", None, None, None
    status, longitude, latitude, _ = parse_geometry(payload, address)
    return "parcel_center" if status == "matched" else status, longitude, latitude, None


def check_state_directory(path: Path) -> None:
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PilotError("The MOA location state directory must be private (mode 0700)")


@contextmanager
def open_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    check_state_directory(path.parent)
    with private_file(path.with_suffix(".lock")) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PilotError("Another MOA location worker is writing this state") from None
        with private_file(path), closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA foreign_keys=ON")
            yield db


def is_prepared(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='request_gate'").fetchone() is not None


def prepare(db: sqlite3.Connection, paths: list[Path]) -> bool:
    if is_prepared(db):
        return False
    with db:
        db.executescript("""
            BEGIN;
            CREATE TABLE locations (
                location_key TEXT PRIMARY KEY,
                method TEXT NOT NULL CHECK (method IN ('address', 'parcel')),
                query TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending','in_flight','matched','parcel_center','no_match','review','unknown')),
                longitude REAL, latitude REAL, checked_epoch REAL,
                CHECK ((longitude IS NULL) = (latitude IS NULL)),
                CHECK ((status IN ('matched', 'parcel_center')) = (longitude IS NOT NULL))
            );
            CREATE INDEX locations_status ON locations(status);
            CREATE TABLE source_links (
                source_release_id TEXT NOT NULL,
                source_row_id TEXT NOT NULL,
                location_key TEXT REFERENCES locations(location_key),
                input_status TEXT NOT NULL CHECK (input_status IN ('queued', 'review', 'excluded')),
                PRIMARY KEY (source_release_id, source_row_id),
                CHECK ((input_status = 'queued') = (location_key IS NOT NULL))
            );
            CREATE TABLE request_gate (id INTEGER PRIMARY KEY CHECK (id=1), resume_at REAL NOT NULL);
            INSERT INTO request_gate VALUES (1, 0);
            CREATE TABLE daily_usage (day INTEGER PRIMARY KEY, attempts INTEGER NOT NULL);
        """)
        prepare_village_schema(db)
        enqueue(db, paths)
    return True


def enqueue(db: sqlite3.Connection, paths: list[Path], only: set[tuple[str, str]] | None = None) -> dict[str, int]:
    """Add the classified rows of these releases, or `only` the listed (release, row) pairs of them; locations and links
    already present are left unchanged."""
    counts = {"links": 0, "new_locations": 0}
    # Inside prepare this commits the same transaction that created the schema, so both land or neither does.
    with db:
        for release, row_id, kind, query in classified_rows(paths):
            if only is not None and (release, row_id) not in only:
                continue
            key = None
            if query is not None:
                key = location_key(kind, query)
                counts["new_locations"] += db.execute(
                    "INSERT INTO locations(location_key, method, query) VALUES (?, ?, ?) "
                    "ON CONFLICT(location_key) DO NOTHING", (key, kind, query)).rowcount
            counts["links"] += db.execute(
                "INSERT INTO source_links VALUES (?, ?, ?, ?) ON CONFLICT(source_release_id, source_row_id) DO NOTHING",
                (release, row_id, key, "queued" if key is not None else kind)).rowcount
    return counts


def prepare_village_schema(db: sqlite3.Connection) -> None:
    """Additive, idempotent village cache schema. Call inside a transaction owned by the caller."""
    for statement in VILLAGE_STATEMENTS:
        db.execute(statement)


def prepare_priority_schema(db: sqlite3.Connection) -> None:
    """Additive, idempotent queue priority. Call inside a transaction owned by the caller."""
    if "priority" not in {row[1] for row in db.execute("PRAGMA table_info(locations)")}:
        db.execute("ALTER TABLE locations ADD COLUMN priority INTEGER NOT NULL DEFAULT 1")
    db.execute("CREATE INDEX IF NOT EXISTS locations_queue ON locations(status, priority)")


def prepare_column_schema(db: sqlite3.Connection) -> None:
    """Additive, idempotent: retry counts, providers and queue priority. Call inside a caller-owned transaction."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(locations)")}
    if "retries" not in columns:
        db.execute("ALTER TABLE locations ADD COLUMN retries INTEGER NOT NULL DEFAULT 0")
    if "provider" not in columns:
        db.execute("ALTER TABLE locations ADD COLUMN provider TEXT")
    prepare_priority_schema(db)


def set_priorities(db: sqlite3.Connection, rows: list[tuple[str, str]]) -> dict[int, int]:
    """Priority 0 for locations linked to the listed (release, row) pairs; all others priority 1."""
    # DDL does not open a transaction here, so drop any table left by an earlier failed call before recreating it.
    db.execute("DROP TABLE IF EXISTS temp.priority_pairs")
    db.execute("CREATE TEMP TABLE priority_pairs (source_release_id TEXT NOT NULL, source_row_id TEXT NOT NULL)")
    with db:
        prepare_priority_schema(db)
        db.executemany("INSERT INTO priority_pairs VALUES (?, ?)", rows)
        db.execute("UPDATE locations SET priority = 1")
        db.execute("UPDATE locations SET priority = 0 WHERE location_key IN ("
                   "SELECT s.location_key FROM source_links s JOIN priority_pairs p "
                   "ON s.source_release_id = p.source_release_id AND s.source_row_id = p.source_row_id "
                   "WHERE s.location_key IS NOT NULL)")
        if not db.execute("SELECT 1 FROM locations WHERE priority = 0 LIMIT 1").fetchone():
            raise PilotError("No eligible transaction matched the MOA location queue; priorities unchanged")
        return dict(db.execute("SELECT priority, count(*) FROM locations "
                               "WHERE status = 'pending' AND method = 'address' GROUP BY priority").fetchall())


def prioritize_addresses(silver_root: Path | None = None) -> dict[int, int]:
    """Offline: queue addresses behind resale deals of the served Silver build first; returns pending counts by priority."""
    from .build_silver import OUTPUT_ROOT, current_build  # build_silver imports this module

    build = current_build(silver_root or OUTPUT_ROOT)
    if build is None:
        raise PilotError("No Silver build yet; run python -m scripts.build_silver first")
    queued = [path.parent.name for path in release_paths()]
    resale = pl.read_parquet(build / "fct_deals.parquet", columns=["deal_id", "market"]).filter(
        pl.col("market") == "resale")
    members = pl.read_parquet(build / "fct_deal_members.parquet").join(resale, on="deal_id")
    rows = list(members.filter(pl.col("release").is_in(queued)).select("release", "row_id").iter_rows())
    with open_writer(STATE) as db:
        if not is_prepared(db):
            raise PilotError("MOA location queue not prepared; run --prepare")
        return set_priorities(db, rows)


def enqueue_recent(db: sqlite3.Connection, silver_root: Path | None = None) -> dict[str, int]:
    """Queue first the resale deals of recent releases (scripts.update_lvr) that the served Silver build has no point for."""
    from app.analysis_history import history_inputs

    from .build_silver import OUTPUT_ROOT, current_build  # build_silver imports this module

    build = current_build(silver_root or OUTPUT_ROOT)
    if build is None or not RECENT_RELEASES.is_file():
        return {"links": 0, "new_locations": 0}
    paths = history_inputs(RECENT_RELEASES)[0]
    resale = pl.read_parquet(build / "fct_deals.parquet", columns=["deal_id", "market"]).filter(pl.col("market") == "resale")
    located = pl.read_parquet(build / "fct_located_deals.parquet", columns=["deal_id"])
    rows = (pl.read_parquet(build / "fct_deal_members.parquet", columns=["deal_id", "release", "row_id"])
            .filter(pl.col("release").is_in([path.parent.name for path in paths]))
            .join(resale, on="deal_id", how="semi").join(located, on="deal_id", how="anti")
            .select("release", "row_id").rows())
    counts = enqueue(db, paths, set(rows))
    with db:
        db.executemany("UPDATE locations SET priority = 0 WHERE status = 'pending' AND location_key = ("
                       "SELECT location_key FROM source_links WHERE source_release_id = ? AND source_row_id = ?)", rows)
    return counts


def district_places(villages: list[dict]) -> dict[str, tuple[str, str]]:
    # Addresses and boundary names may spell 臺 as 台; compare one spelling.
    return {village["code"]: (village["county"].replace("台", "臺"), village["town"].replace("台", "臺"))
            for village in villages}


def in_district(query: str, code: str | None, status: str, places: dict[str, tuple[str, str]]) -> bool:
    if status != "assigned" or code not in places:
        return False
    county, town = places[code]
    text = query.replace("台", "臺")
    if text.startswith(county + town):
        return True
    # A 新竹市/嘉義市 address may omit its district; then the text after the county must not name another town.
    towns = {name for other, name in places.values() if other == county}
    return text.startswith(county) and not any(text[len(county):].startswith(name) for name in towns)


class VillageWriter:
    """Assigns a matched address under one verified boundary; called inside the lookup's own transaction."""

    def __init__(self, boundary: Boundary) -> None:
        self.sha = boundary.sha
        self.assigner = boundary.assigner
        self.places = district_places(boundary.villages)

    def __call__(self, db: sqlite3.Connection, key: str, longitude: float, latitude: float) -> None:
        ((code, status),) = self.assigner.assign_pairs([(longitude, latitude)])
        db.execute(VILLAGE_UPSERT, (key, self.sha, longitude, latitude, code, status))

    def accepts(self, query: str, longitude: float, latitude: float) -> bool:
        ((code, status),) = self.assigner.assign_pairs([(longitude, latitude)])
        return in_district(query, code, status, self.places)


def quota_day(epoch: float) -> int:
    return (math.floor(epoch) + TAIPEI_OFFSET) // SECONDS_PER_DAY


def used_today(db: sqlite3.Connection, day: int) -> int:
    row = db.execute("SELECT attempts FROM daily_usage WHERE day=?", (day,)).fetchone()
    return row[0] if row else 0


def run_queue(db: sqlite3.Connection, query, *, cap: int, interval: float, wait, clock=time.time, kinds=KINDS,
              village=None, guard=None) -> bool:
    """Return True after draining the queue, or False after an orderly stop.

    `village(db, key, longitude, latitude)`, when given, runs in the same transaction as a matched address result.
    `guard(address, longitude, latitude)`, when given, can turn a matched address into a review.
    """
    with db:
        # Lazy migration: states prepared before per-method cooldowns, retry counts or providers lack these columns.
        db.execute("CREATE TABLE IF NOT EXISTS kind_gate (method TEXT PRIMARY KEY CHECK (method IN ('address', 'parcel')), "
                   "resume_at REAL NOT NULL)")
        db.executemany("INSERT OR IGNORE INTO kind_gate VALUES (?, 0)", [(kind,) for kind in KINDS])
        prepare_column_schema(db)
        if db.execute("UPDATE locations SET status='unknown', checked_epoch=? WHERE status='in_flight'",
                      (clock(),)).rowcount:
            db.execute("UPDATE request_gate SET resume_at=max(resume_at, ?)", (clock() + COOLDOWN,))
            LOGGER.warning("Recovered an interrupted lookup; marked unknown without retry")
    reviews = dict.fromkeys(KINDS, 0)
    while not wait(0):
        now = clock()
        cooling = {method: resume for method, resume in db.execute("SELECT method, resume_at FROM kind_gate")
                   if resume > now and method in kinds}
        ready = [kind for kind in kinds if kind not in cooling]
        marks = ",".join("?" * len(kinds))
        row = (db.execute("SELECT location_key, method, query FROM locations WHERE status='pending' AND method IN "
                          f"({','.join('?' * len(ready))}) AND (retries=0 OR checked_epoch<=?) ORDER BY priority, rowid LIMIT 1",
                          (*ready, now - DEFER)).fetchone() if ready else None)
        if row is None:
            if not db.execute(f"SELECT 1 FROM locations WHERE status='pending' AND method IN ({marks}) LIMIT 1", kinds).fetchone():
                return True
            # Nothing eligible: sleep until a method gate reopens or a failed address row is due.
            due = db.execute(f"SELECT min(checked_epoch) FROM locations WHERE status='pending' AND retries>0 "
                             f"AND method IN ({marks})", kinds).fetchone()[0]
            wakes = [*cooling.values(), *([due + DEFER] if due is not None else [])]
            if wait(min(max(min(wakes) - now, interval), 3600)):
                break
            continue
        key, kind, address = row
        day = quota_day(now)
        used = used_today(db, day)
        resume_at = db.execute("SELECT resume_at FROM request_gate").fetchone()[0]
        if used >= cap:
            resume_at = max(resume_at, (day + 1) * SECONDS_PER_DAY - TAIPEI_OFFSET)
        if resume_at > now:
            if resume_at - now > interval:
                LOGGER.info("MOA locations paused; used=%d/%d; resume_in_seconds=%.0f", used, cap, resume_at - now)
            if wait(min(resume_at - now, 3600)):
                break
            continue
        if wait(0):
            break
        # Commit the quota debit and in-flight marker before I/O, even if the process is killed.
        with db:
            db.execute("UPDATE locations SET status='in_flight' WHERE location_key=?", (key,))
            db.execute("INSERT INTO daily_usage VALUES (?, 1) ON CONFLICT(day) DO UPDATE SET attempts=attempts+1", (day,))
        issue = None
        provider = None
        try:
            status, longitude, latitude, *rest = query(kind, address)
            provider = rest[0] if rest else None
        except (AddressReview, ParcelReview) as exc:
            status, longitude, latitude = "review", None, None
            reviews[kind] += 1
            LOGGER.warning("MOA %s checkpoint=review: %s", kind, exc)
        except (SourceError, HttpFailure) as exc:
            issue = exc
            status = "review" if kind == "parcel" else "pending"
            if isinstance(exc, HttpFailure) and exc.retryable:
                status = "unknown"
            longitude = latitude = None
        else:
            if guard is not None and kind == "address" and status == "matched" and not guard(address, longitude, latitude):
                status, longitude, latitude = "review", None, None
                reviews[kind] += 1
                LOGGER.warning("MOA address checkpoint=review: point outside the address district")
            else:
                reviews[kind] = 0
        now = clock()
        resume_at = now + interval
        kind_resume = None
        # A retryable address error defers only its own row; throttling still pauses every method.
        deferred = bool(kind == "address" and issue and issue.retryable and not getattr(issue, "throttled", True))
        if issue and issue.retryable:
            cooldown_until = retry_at(now, getattr(issue, "retry_after", None), COOLDOWN)
            if getattr(issue, "throttled", True):
                resume_at = max(resume_at, cooldown_until)
            elif not deferred:
                kind_resume = cooldown_until
        if reviews[kind] >= 2:
            LOGGER.warning("Repeated MOA %s anomalies; cooling down before the next target", kind)
            kind_resume = max(kind_resume or 0, now + COOLDOWN)
            reviews[kind] = 0
        with db:
            db.execute("UPDATE locations SET status=?, longitude=?, latitude=?, checked_epoch=?, retries=retries+?, provider=? "
                       "WHERE location_key=?", (status, longitude, latitude, now, deferred, provider, key))
            db.execute("UPDATE locations SET status='unknown' WHERE location_key=? AND status='pending' AND retries>=?",
                       (key, MAX_RETRIES))
            db.execute("UPDATE request_gate SET resume_at=?", (resume_at,))
            if kind_resume is not None:
                db.execute("UPDATE kind_gate SET resume_at=? WHERE method=?", (kind_resume, kind))
            if village is not None and kind == "address" and status == "matched":
                village(db, key, longitude, latitude)
        if issue:
            if not issue.retryable or getattr(issue, "blocked", False):
                raise issue
            LOGGER.warning("%s; checkpoint=%s; %s", issue, status, "deferred" if deferred else "cooling down")
    return False


def live_settings() -> tuple[int, float, float, str]:
    path = ROOT / ".env"
    try:
        info = path.stat(follow_symlinks=False)
    except OSError:
        raise PilotError("A private project .env is required for MOA dispatch") from None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PilotError("The MOA .env must be a private regular file owned by the worker (mode 0600)")
    env = dotenv_values(path, interpolate=False)
    cap = number_setting(None, env, "MOA_LOCATION_DAILY_CAP", 0, int, strict=True)
    if env.get("MOA_LOCATION_BATCH_POLICY_CONFIRMED") != "yes":
        raise PilotError("Confirm MOA batch terms and retention with MOA_LOCATION_BATCH_POLICY_CONFIRMED=yes")
    interval = number_setting(None, env, "MOA_LOCATION_INTERVAL", MIN_INTERVAL, float, strict=True)
    if interval < MIN_INTERVAL:
        raise PilotError(f"MOA_LOCATION_INTERVAL must be at least {MIN_INTERVAL} seconds")
    timeout = number_setting(None, env, "MOA_API_TIMEOUT", 20, float, strict=True)
    token = env.get("MOA_API_TOKEN")
    if not token:
        raise PilotError("MOA_API_TOKEN is required in .env")
    return cap, interval, timeout, token


@contextmanager
def read_snapshot(path: Path):
    if not path.is_file():
        raise PilotError("MOA location queue not prepared; run --prepare")
    check_state_directory(path.parent)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if not is_prepared(db):
            raise PilotError("MOA location queue not prepared; run --prepare")
        yield db


def kind_gates(db: sqlite3.Connection) -> list[tuple[str, float]]:
    # Read-only snapshots cannot create the table; states prepared before migration have none.
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='kind_gate'").fetchone() is None:
        return []
    return db.execute("SELECT method, resume_at FROM kind_gate").fetchall()


def status_report(db: sqlite3.Connection, now: float) -> str:
    statuses = ("pending", "in_flight", "matched", "parcel_center", "no_match", "review", "unknown")
    counts = dict(db.execute("SELECT status, count(*) FROM locations GROUP BY status"))
    gate = db.execute("SELECT resume_at FROM request_gate").fetchone()[0]
    latest = db.execute("SELECT max(checked_epoch) FROM locations").fetchone()[0]
    age = "none yet" if latest is None else f"{max(0, now - latest):.0f}s ago"
    cooling = [f"{method} {math.ceil(resume - now)}s" for method, resume in kind_gates(db) if resume > now]
    return (f"Distinct locations: {sum(counts.values()):,}; latest checkpoint: {age}.\n"
            + " ".join(f"{status}={counts.get(status, 0):,}" for status in statuses)
            + f"\nAttempts today (Asia/Taipei): {used_today(db, quota_day(now)):,}; "
              f"pacing/cooldown remaining: {math.ceil(max(0, gate - now))}s."
            + (f"\nkind cooldown: {'; '.join(cooling)}" if cooling else ""))


def export_snapshot(path: Path) -> None:
    files = {
        "moa_location_geocodes.parquet": (
            f"SELECT location_key, method, {WKID} AS wkid, status, longitude, latitude, checked_epoch FROM locations",
            {"location_key": pl.String, "method": pl.String, "wkid": pl.Int64, "status": pl.String,
             "longitude": pl.Float64, "latitude": pl.Float64, "checked_epoch": pl.Float64},
        ),
        "location_source_links.parquet": (
            "SELECT source_release_id, source_row_id, location_key, input_status FROM source_links",
            {"source_release_id": pl.String, "source_row_id": pl.String, "location_key": pl.String, "input_status": pl.String},
        ),
    }
    check_state_directory(path.parent)
    with private_file(path.with_suffix(".export.lock")) as lock:
        # Prevent a concurrent older snapshot from overwriting the final export.
        fcntl.flock(lock, fcntl.LOCK_EX)
        with read_snapshot(path) as db, tempfile.TemporaryDirectory(dir=path.parent) as staging:
            for name, (sql, schema) in files.items():
                target = Path(staging) / name
                target.touch(mode=0o600)
                pl.read_database(sql, db, schema_overrides=schema).write_parquet(target)
            for name in files:
                os.replace(Path(staging) / name, path.parent / name)


def checked_boundary(path: Path = BOUNDARY) -> Boundary:
    """Verify and load the NLSC boundary; failures are sanitized into PilotError before any network I/O."""
    try:
        return load_boundary(path)
    except ImportError:
        raise PilotError("Install the GIS dependencies with uv sync --inexact --locked --extra p0b") from None
    except BuildError as exc:
        raise PilotError(str(exc)) from None


def backfill_villages(path: Path = STATE, boundary_path: Path = BOUNDARY) -> dict[str, int]:
    """Local only: fill or refresh village assignments for matched addresses under the current boundary."""
    if not path.is_file():
        raise PilotError("MOA location queue not prepared; run --prepare")
    boundary = checked_boundary(boundary_path)
    counts: Counter[str] = Counter()
    with open_writer(path) as db:
        if not is_prepared(db):
            raise PilotError("MOA location queue not prepared; run --prepare")
        with db:
            prepare_village_schema(db)
        after = ""
        while True:
            rows = db.execute(
                "SELECT g.location_key, g.longitude, g.latitude, v.longitude, v.latitude "
                "FROM locations g INDEXED BY locations_matched_address "
                "LEFT JOIN location_villages v ON v.location_key = g.location_key AND v.boundary_sha256 = ? "
                "WHERE g.method = 'address' AND g.status = 'matched' AND g.location_key > ? "
                "ORDER BY g.location_key LIMIT ?", (boundary.sha, after, BACKFILL_BATCH)).fetchall()
            if not rows:
                break
            after = rows[-1][0]
            todo = [(key, lon, lat) for key, lon, lat, cached_lon, cached_lat in rows
                    if cached_lon is None or cached_lon != lon or cached_lat != lat]
            counts["matched"] += len(rows)
            counts["already_current"] += len(rows) - len(todo)
            for _, lon, lat in todo:
                try:
                    xy((lon, lat))
                except (TypeError, ValueError, OverflowError):
                    raise PilotError("Invalid matched coordinate in MOA location state") from None
            results = boundary.assigner.assign_pairs([(lon, lat) for _, lon, lat in todo])
            with db:
                db.executemany(VILLAGE_UPSERT, [(key, boundary.sha, lon, lat, code, status)
                                                for (key, lon, lat), (code, status) in zip(todo, results)])
            counts["written"] += len(todo)
            for _, status in results:
                counts[status] += 1
    return dict(counts)


def demote_out_of_district(db: sqlite3.Connection, sha: str, places: dict[str, tuple[str, str]]) -> int:
    """Local only: mark matched addresses outside their own district as review; idempotent."""
    with db:
        rows = db.execute(
            "SELECT g.location_key, g.query, v.village_code, v.status "
            "FROM locations g LEFT JOIN location_villages v ON v.location_key = g.location_key "
            "AND v.boundary_sha256 = ? AND v.longitude = g.longitude AND v.latitude = g.latitude "
            "WHERE g.method = 'address' AND g.status = 'matched'", (sha,)).fetchall()
        if any(status is None for *_, status in rows):
            raise PilotError("Village cache missing or stale for matched addresses; run --backfill-villages first")
        demoted = [(key,) for key, query, code, status in rows if not in_district(query, code, status, places)]
        db.executemany("UPDATE locations SET status='review', longitude=NULL, latitude=NULL WHERE location_key=?", demoted)
    return len(demoted)


def merge_floors(db: sqlite3.Connection) -> dict[str, int]:
    """Local only: fold floor-level and digit-section (2段) address rows into one row per building; idempotent."""
    counts = {"floor_rows": 0, "bases_seeded": 0, "bases_pending": 0, "links_moved": 0}
    upsert = """INSERT INTO locations (location_key, method, query, status, longitude, latitude, checked_epoch, retries, priority)
        VALUES (?, 'address', ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(location_key) DO UPDATE SET
        status = excluded.status, longitude = excluded.longitude, latitude = excluded.latitude,
        checked_epoch = excluded.checked_epoch, retries = excluded.retries, priority = excluded.priority"""
    with db:
        prepare_column_schema(db)
        # Columns: key, query, status, longitude, latitude, checked_epoch, retries, priority, rowid.
        rows = db.execute("SELECT location_key, query, status, longitude, latitude, checked_epoch, retries, priority, rowid "
                          "FROM locations WHERE method = 'address'").fetchall()
        plain = {}
        floors: dict[str, tuple[str, list[tuple]]] = {}
        for row in rows:
            base = building(row[1])
            if base == row[1]:
                plain[row[0]] = row
            else:
                floors.setdefault(location_key("address", base), (base, []))[1].append(row)
        upserts, moves, members = [], [], []
        for base_key, (base, floor) in floors.items():
            existing = plain.get(base_key)
            # Floors never move coordinates, so the building keeps the earliest matched point.
            priority = min([row[7] for row in floor] + ([existing[7]] if existing else []))
            matched = [row for row in floor if row[2] == "matched"]
            if existing and existing[2] == "matched":
                state = existing[2:7]
            elif matched:
                chosen = min(matched, key=lambda row: (row[5], row[8]))
                state = ("matched", chosen[3], chosen[4], chosen[5], 0)
                counts["bases_seeded"] += 1
            # A failed building query (unknown/review) must not swallow floors that were never tried.
            elif existing and not (existing[2] in ("unknown", "review") and any(row[2] == "pending" for row in floor)):
                state = existing[2:7]
            else:
                state = ("pending", None, None, None, 0)
                counts["bases_pending"] += 1
            upserts.append((base_key, base, *state, priority))
            moves.extend((base_key, row[0]) for row in floor)
            members.extend((row[0],) for row in floor)
        counts["floor_rows"] = len(members)
        if upserts:
            db.executemany(upsert, upserts)
        if moves:
            counts["links_moved"] = db.executemany("UPDATE source_links SET location_key = ? WHERE location_key = ?",
                                                   moves).rowcount
            db.executemany("DELETE FROM location_villages WHERE location_key = ?", members)
            db.executemany("DELETE FROM locations WHERE location_key = ?", members)
    return counts


def run_live() -> None:
    cap, interval, timeout, token = live_settings()
    stop = Event()
    handlers = {sig: signal.signal(sig, lambda *_: stop.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with open_writer(STATE) as db:
            if not is_prepared(db):
                raise PilotError("MOA location queue not prepared; run --prepare")
            # Verify the boundary before the first request so a bad layer never reaches MOA.
            village = VillageWriter(checked_boundary(BOUNDARY))
            with db:
                prepare_village_schema(db)
                prepare_column_schema(db)
            try:
                LOGGER.info("Recent resale deals queued: links=%(links)d, new_locations=%(new_locations)d", enqueue_recent(db))
            except Exception as exc:  # the queue must go on: exit 78 is never restarted
                LOGGER.warning("Recent resale deals not queued (%s)", type(exc).__name__)
            address = ArcGISHttp(token, endpoint=ADDRESS_ENDPOINT, timeout=timeout)
            parcel = ArcGISHttp(token, endpoint=ENDPOINT, timeout=timeout)
            LOGGER.info("MOA locations started; daily cap=%d, interval=%.1fs", cap, interval)
            drained = run_queue(db, lambda kind, text: lookup(kind, text, address.fetch, parcel.fetch),
                                cap=cap, interval=interval, wait=stop.wait, kinds=LIVE_KINDS, village=village,
                                guard=village.accepts)
            if drained:
                export_snapshot(STATE)
                LOGGER.info("MOA location queue drained; Parquet snapshots exported")
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def main(argv=None) -> int:
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="count classifications and distinct targets (default; offline)")
    mode.add_argument("--prepare", action="store_true", help="initialize the private queue and lineage (offline)")
    mode.add_argument("--status", action="store_true", help="read progress from the local cache (offline)")
    mode.add_argument("--export", action="store_true", help="export local Parquet snapshots (offline)")
    mode.add_argument("--execute", action="store_true", help="dispatch approved MOA queries until the queue drains")
    mode.add_argument("--backfill-villages", action="store_true",
                      help="assign villages for matched addresses under the current NLSC boundary (offline, local)")
    mode.add_argument("--prioritize", action="store_true",
                      help="queue addresses behind eligible LVR transactions first (offline; stop the worker first)")
    mode.add_argument("--merge-floors", action="store_true",
                      help="merge floor-level and 2段/二段 address rows into one row per building (offline; stop the worker first)")
    mode.add_argument("--demote-out-of-district", action="store_true",
                      help="mark matched addresses outside their own district as review (offline; stop the worker first)")
    mode.add_argument("--enqueue-rent", action="store_true",
                      help="queue rent addresses from the pinned rent releases (offline; stop the worker first)")
    args = cli.parse_args(argv)
    try:
        if args.prepare:
            with open_writer(STATE) as db:
                created = prepare(db, release_paths())
            print("MOA location queue prepared." if created else "MOA location queue already prepared; unchanged.")
        elif args.backfill_villages:
            counts = backfill_villages()
            print("Village backfill: " + " ".join(f"{key}={value:,}" for key, value in sorted(counts.items())))
        elif args.prioritize:
            counts = prioritize_addresses()
            print(f"MOA address queue: priority 0 (first)={counts.get(0, 0):,}; priority 1 (later)={counts.get(1, 0):,} pending")
        elif args.merge_floors:
            if not STATE.is_file():
                raise PilotError("MOA location queue not prepared; run --prepare")
            with open_writer(STATE) as db:
                if not is_prepared(db):
                    raise PilotError("MOA location queue not prepared; run --prepare")
                counts = merge_floors(db)
            print("Floor merge: " + " ".join(f"{key}={value:,}" for key, value in counts.items()))
        elif args.demote_out_of_district:
            if not STATE.is_file():
                raise PilotError("MOA location queue not prepared; run --prepare")
            boundary = checked_boundary(BOUNDARY)
            with open_writer(STATE) as db:
                if not is_prepared(db):
                    raise PilotError("MOA location queue not prepared; run --prepare")
                demoted = demote_out_of_district(db, boundary.sha, district_places(boundary.villages))
            print(f"District check: demoted={demoted:,}")
        elif args.enqueue_rent:
            if not STATE.is_file():
                raise PilotError("MOA location queue not prepared; run --prepare")
            paths = release_paths(RENT_RELEASES)
            with open_writer(STATE) as db:
                if not is_prepared(db):
                    raise PilotError("MOA location queue not prepared; run --prepare")
                counts = enqueue(db, paths)
            print("Rent queue: " + " ".join(f"{key}={value:,}" for key, value in counts.items()))
        elif args.status:
            with read_snapshot(STATE) as db:
                print(status_report(db, time.time()))
        elif args.export:
            export_snapshot(STATE)
            print(f"Exported Parquet snapshots in {STATE.parent}")
        elif args.execute:
            logging.basicConfig(level=logging.INFO)
            run_live()
        else:
            print(dry_run(release_paths()))
        return 0
    except (PilotError, HttpFailure) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 78 if args.execute else 1
    except (OSError, sqlite3.Error, pl.exceptions.PolarsError):
        print("ERROR: Could not read LVR input or use private MOA location state", file=sys.stderr)
    except Exception as exc:
        # Tracebacks can include address or credential-bearing request URLs.
        print(f"ERROR: Unexpected MOA location failure ({type(exc).__name__})", file=sys.stderr)
        return 78 if args.execute else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
