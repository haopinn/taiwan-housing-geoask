"""Build the P2a Silver deal book with dbt into a new directory; the app serves the build CURRENT points at.

    uv run --locked python -m scripts.build_silver                 # app inputs, as of today (Asia/Taipei), moves CURRENT
    uv run --locked python -m scripts.build_silver --as-of 2026-06-30 --profile training   # backtests; CURRENT untouched

Each build is data/warehouse/silver/<build_id>/ with inputs.parquet, the dbt marts as Parquet and manifest.json.
CURRENT changes only after dbt build, data tests included, has passed. Existing builds are never rewritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version as package_version
from pathlib import Path

import polars as pl

from scripts.geocode_moa_locations import (RECENT_RELEASES, RENT_RELEASES, STATE, classify, district_places, in_district,
                                           location_key, read_snapshot, release_paths)
from scripts.moa_villages import BOUNDARY, Boundary, BuildError, load_boundary
from scripts.p0b_data import taipei_today
from scripts.pin_valuation_data import (ALL_COUNTIES, CANCEL, RENT_LEASE, RENT_REQUIRED, REMARK, RESALE_REQUIRED, TAIPEI,
                                        _archive_index, _county, raw_archives)

ROOT = Path(__file__).resolve().parents[1]
DBT_PROJECT_DIR = ROOT / "dbt"
OUTPUT_ROOT = ROOT / "data/warehouse/silver"
HISTORY_MANIFEST = ROOT / "data/parquet/moi_lvr/p0b_history.json"
MEMORY_LIMIT = "3GB"
KEEP_BUILDS = 7
FAILED_DAYS = 3
MARTS = ("fct_deals", "fct_deal_members", "fct_deal_exclusions", "fct_deals_uncleaned", "fct_deal_members_uncleaned",
         "fct_located_deals", "dq_release_summary", "fct_points")
HISTORY_COLUMNS = ("source_release_id", "source_row_id", "土地位置建物門牌", "source_area_description", "鄉鎮市區")
PRESALE_REQUIRED = tuple(c for c in (*RESALE_REQUIRED, REMARK) if c != "建築完成年月")
# required columns, optional columns (String when present) per market
SCHEMAS = {"sales": ((*RESALE_REQUIRED, REMARK), (CANCEL,)), "presale": (PRESALE_REQUIRED, (CANCEL,)),
           "rent": (RENT_REQUIRED, RENT_LEASE)}
# Reported zoning, optional in every market. Kept apart from the lease columns, whose absence decides what a lease is.
ZONING = ("都市土地使用分區", "非都市土地使用分區", "非都市土地使用編定")
# Floor text per market and the building's total floors (總樓層數), optional per file like ZONING.
FLOORS = {"sales": ("移轉層次", "總樓層數"), "presale": ("移轉層次", "總樓層數"), "rent": ("租賃層次", "總樓層數")}
# The app adds reported leases for the rent trend; training keeps verified whole-home leases only (2026-12-18:
# training uses the app's presale registers too).
PROFILES = {"app": {"include_reported": True}, "training": {"include_reported": False}}


def profile_sources(profile: str) -> dict[str, list[Path]]:
    """The release files a profile reads. Training reads the pinned releases; the app adds the 2017-2022 history and
    the releases since the last pinned season (scripts.update_lvr).

    "history" lists the files whose addresses may reuse existing MOA matches (they have no queue links of their own).
    """
    sales, rents = release_paths(), release_paths(RENT_RELEASES)
    from app.analysis_history import history_inputs  # validates the manifest paths
    history_sales, presales, history_rents = history_inputs(HISTORY_MANIFEST)
    if profile == "training":
        return {"sales": sales, "presale": presales, "rent": rents, "history": []}
    recent_sales, recent_presales, recent_rents = [], [], []
    if RECENT_RELEASES.is_file():
        recent_sales, recent_presales, recent_rents = history_inputs(RECENT_RELEASES)
        # That list has the current version of every release that is not a whole season, so the pinned one goes.
        sales = [path for path in sales if "season=" in path.as_posix()]

    def merged(*groups):
        return list(dict.fromkeys(path.resolve() for group in groups for path in group))  # a season may be in two lists

    return {"sales": merged(sales, history_sales, recent_sales), "presale": merged(presales, recent_presales),
            "rent": merged(rents, history_rents, recent_rents),
            "history": merged(history_sales, presales, history_rents, recent_sales, recent_presales, recent_rents)}


def _history_links(db, paths, boundary: Boundary, as_of: date) -> pl.DataFrame:
    """History rows whose exact address is a still-current, district-checked MOA building match (no queue writes)."""
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    existing = [] if "location_villages" not in tables else db.execute("""
        SELECT g.location_key, g.query, g.checked_epoch, v.village_code, v.status
        FROM locations AS g JOIN location_villages AS v USING (location_key)
        WHERE g.status = 'matched' AND g.method = 'address' AND v.status = 'assigned'
          AND v.boundary_sha256 = ? AND g.longitude = v.longitude AND g.latitude = v.latitude
          AND g.checked_epoch IS NOT NULL
        """, (boundary.sha,)).fetchall()
    places = district_places(boundary.villages)
    usable = {key for key, address, epoch, code, status in existing
              if datetime.fromtimestamp(epoch, TAIPEI).date() <= as_of and in_district(address, code, status, places)}
    rows = []
    for order, path in enumerate(paths):
        frame = pl.read_parquet(path, columns=list(HISTORY_COLUMNS))
        for position, (release, row, raw, area, district) in enumerate(frame.iter_rows()):
            county = _county(area or "", ALL_COUNTIES)
            if county is None:
                continue
            kind, address = classify(raw, county, district)
            if kind == "address" and (key := location_key(kind, address)) in usable:
                rows.append((release, row, key, order, position))
    return pl.DataFrame(rows, orient="row", schema={"release": pl.String, "row_id": pl.String, "location_key": pl.String,
                                                     "path_order": pl.Int64, "row_order": pl.Int64})


def export_moa(state: Path, build_dir: Path, boundary: Boundary, history_paths, as_of: date) -> dict[str, str]:
    """One committed read of the MOA state: locations, queue links, cached villages and history links, as Parquet."""
    with read_snapshot(state) as db:
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"locations", "source_links"} <= tables:
            raise BuildError("MOA state has no locations")
        columns = {row[1] for row in db.execute("PRAGMA table_info(locations)")}
        epoch = "checked_epoch" if "checked_epoch" in columns else "NULL AS checked_epoch"
        frames = {
            "moa_locations": pl.read_database(
                f"SELECT location_key, method, status, longitude, latitude, {epoch} FROM locations", db,
                schema_overrides={"location_key": pl.String, "method": pl.String, "status": pl.String,
                                  "longitude": pl.Float64, "latitude": pl.Float64, "checked_epoch": pl.Float64}),
            "moa_source_links": pl.read_database(
                "SELECT source_release_id, source_row_id, location_key FROM source_links", db,
                schema_overrides={"source_release_id": pl.String, "source_row_id": pl.String,
                                  "location_key": pl.String}),
            "moa_location_villages": pl.read_database(
                "SELECT location_key, boundary_sha256, longitude, latitude, village_code, status FROM location_villages",
                db, schema_overrides={"location_key": pl.String, "boundary_sha256": pl.String, "longitude": pl.Float64,
                                      "latitude": pl.Float64, "village_code": pl.String, "status": pl.String})
            if "location_villages" in tables else pl.DataFrame(schema={
                "location_key": pl.String, "boundary_sha256": pl.String, "longitude": pl.Float64,
                "latitude": pl.Float64, "village_code": pl.String, "status": pl.String}),
            "history_links": _history_links(db, history_paths, boundary, as_of),
        }
    hashes = {}
    for name, frame in frames.items():
        frame.write_parquet(build_dir / f"{name}.parquet")
        hashes[name] = _sha256(build_dir / f"{name}.parquet")
    return hashes


def points_checked_epoch(build_dir: Path) -> float | None:
    """When the newest queued point was checked: the freshness the answers show ("座標最後更新")."""
    links = pl.read_parquet(build_dir / "moa_source_links.parquet", columns=["location_key"])
    matched = pl.read_parquet(build_dir / "moa_locations.parquet").filter(
        (pl.col("status") == "matched") & (pl.col("method") == "address")
        & pl.col("longitude").is_not_null() & pl.col("latitude").is_not_null())
    return links.join(matched, on="location_key")["checked_epoch"].max()


def _check(path: Path, market: str, include_reported: bool) -> list[str] | None:
    """Optional columns present in the file, after the deal book's fail-closed checks; None skips the file."""
    required, optional = SCHEMAS[market]
    release = path.parent.name
    try:
        fields = pl.read_parquet_schema(path)
    except (OSError, pl.exceptions.PolarsError):
        raise BuildError(f"source schema fault: unreadable {release}") from None
    missing = sorted(set(required) - set(fields))
    if missing:
        raise BuildError(f"source schema fault in {release}: missing {missing}")
    if any("解約" in name and name != CANCEL for name in fields):
        raise BuildError(f"source schema fault in {release}: unknown cancellation column")
    present = [c for c in optional if c in fields]
    if market == "rent" and len(present) != len(optional):
        if not include_reported:
            return None  # an old lease file without lease type adds no verified leases
        present = []
    present += [c for c in (*ZONING, *FLOORS[market]) if c in fields]
    if any(fields[c] != pl.String for c in (*required, *present)):
        raise BuildError(f"source schema fault in {release}: required columns must be text")
    return present


def prepare_inputs(sources: dict[str, list[Path]], archives, include_reported: bool) -> tuple[pl.DataFrame, dict]:
    """inputs.parquet rows in the deal book's processing order (sales, presale, rent) and the dbt source vars."""
    index = _archive_index(archives)
    rows, spec = [], {}
    for market in ("sales", "presale", "rent"):
        paths = [Path(p).resolve() for p in sources.get(market) or []]
        if market == "rent":
            paths = list(dict.fromkeys(paths))
        elif len(set(paths)) != len(paths):
            raise BuildError(f"duplicate {market} input")
        required, optional = SCHEMAS[market]
        files, present = [], set()
        for path in paths:
            if "'" in str(path):
                raise BuildError("input path must not contain a quote")
            found = _check(path, market, include_reported)
            if found is None:
                continue
            present.update(found)
            files.append(str(path))
            captured = index.get(path.parent.name, (None, None))[1]
            rows.append({"input_index": len(rows), "market": market, "path": str(path),
                         "release": path.parent.name, "captured_on": captured})
        spec[market] = {"files": files, "columns": [*required, *optional, *ZONING, *FLOORS[market]],
                        "absent": [c for c in (*optional, *ZONING, *FLOORS[market]) if c not in present]}
    frame = pl.DataFrame(rows, schema={"input_index": pl.Int64, "market": pl.String, "path": pl.String,
                                       "release": pl.String, "captured_on": pl.Date})
    # Only what the build reads: an archive that was replaced, or could not be converted, says nothing about it.
    captured = frame["captured_on"].max()
    archive_meta = {"releases": frame["release"].n_unique(), "captured_on": captured.isoformat() if captured else None}
    return frame, {"sources": spec, "archives": archive_meta}


def _profile_yaml(build_dir: Path, threads: int) -> str:
    # JSON-quoted scalars are valid YAML strings and keep paths intact.
    return "\n".join([
        "house_pricing:", "  target: silver", "  outputs:", "    silver:", "      type: duckdb",
        f"      path: {json.dumps(str(build_dir / 'silver.duckdb'))}", "      schema: main",
        f"      threads: {threads}", f"      external_root: {json.dumps(str(build_dir))}",
        "      settings:", f"        memory_limit: {json.dumps(MEMORY_LIMIT)}", ""])


def _run_dbt(build_dir: Path, variables: dict, threads: int, command: tuple[str, ...] = ("build",)
             ) -> subprocess.CompletedProcess:
    dbt = shutil.which("dbt")
    if dbt is None:
        raise BuildError("dbt executable is unavailable; run this command through `uv run`")
    with tempfile.TemporaryDirectory(prefix="house-pricing-silver-profile-") as profile_dir:
        (Path(profile_dir) / "profiles.yml").write_text(_profile_yaml(build_dir, threads), encoding="utf-8")
        env = {**os.environ, "LVR_PARQUET_DIR": str(build_dir / "unused")}  # the single-release sources are not selected
        return subprocess.run(
            [dbt, *command, "--select", "tag:silver", "--project-dir", str(DBT_PROJECT_DIR),
             "--profiles-dir", profile_dir, "--target-path", str(build_dir / "dbt-target"),
             "--log-path", str(build_dir / "dbt-logs"), "--vars", json.dumps(variables, ensure_ascii=False)],
            cwd=ROOT, env=env, capture_output=True, text=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def build(profile: str = "app", as_of: date | None = None, output_root: Path = OUTPUT_ROOT, *,
          sources: dict[str, list[Path]] | None = None, archives=None, update_current: bool | None = None,
          threads: int = 4, state: Path = STATE, boundary: Boundary | None = None, docs: bool = True) -> Path:
    """Build one Silver directory and return it. Raises BuildError (manifest status "failed") when dbt fails.

    docs=False leaves out the lineage pages, for builds nobody browses (tests).
    """
    if profile not in PROFILES:
        raise BuildError(f"unknown profile {profile}")
    settings = PROFILES[profile]
    as_of = as_of or taipei_today()
    if update_current is None:
        update_current = profile == "app" and as_of == taipei_today()
    started = time.monotonic()
    created = datetime.now(UTC)
    output_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    build_id = f"{created:%Y%m%dT%H%M%S%fZ}-{profile}-{as_of.isoformat()}"
    build_dir = output_root / build_id
    build_dir.mkdir(mode=0o700)
    manifest = {"build_id": build_id, "profile": profile, "as_of": as_of.isoformat(), "status": "building",
                "created_at_utc": created.isoformat(timespec="seconds"), **settings}
    _write_json(build_dir / "manifest.json", manifest)
    try:
        sources = sources if sources is not None else profile_sources(profile)
        inputs, meta = prepare_inputs(sources, archives if archives is not None else raw_archives(),
                                      settings["include_reported"])
        inputs.write_parquet(build_dir / "inputs.parquet")
        boundary = boundary if boundary is not None else load_boundary(BOUNDARY)
        history = [Path(p).resolve() for p in sources.get("history") or []]
        manifest["moa_exports"] = export_moa(state, build_dir, boundary, history, as_of)
        manifest["points_checked_epoch"] = points_checked_epoch(build_dir)
        manifest["boundary_sha256"] = boundary.sha
        variables = {"silver_inputs": str(build_dir / "inputs.parquet"), "silver_sources": meta["sources"],
                     "silver_as_of": as_of.isoformat(),
                     "silver_include_reported": settings["include_reported"], "silver_build_dir": str(build_dir),
                     "silver_boundary_sha": boundary.sha}
        done = _run_dbt(build_dir, variables, threads)
        (build_dir / "dbt-build.log").write_text(done.stdout[-200_000:] + done.stderr[-50_000:], encoding="utf-8")
        manifest.update(archives=meta["archives"], dbt_core=package_version("dbt-core"),
                        dbt_duckdb=package_version("dbt-duckdb"), duration_s=round(time.monotonic() - started, 1),
                        dbt_peak_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024,
                        inputs=[{"market": r["market"], "release": r["release"], "sha256": _sha256(Path(r["path"]))}
                                for r in inputs.iter_rows(named=True)])
        if done.returncode != 0:
            raise BuildError(f"dbt build failed with exit code {done.returncode}; see {build_dir / 'dbt-build.log'}")
        for name in MARTS:
            if not (build_dir / f"{name}.parquet").is_file():
                raise BuildError(f"dbt build did not write {name}.parquet")
        # The lineage pages (dbt-target/index.html); docs are a by-product, so a failure here does not fail the build.
        manifest["lineage_docs"] = "skipped"
        if docs:
            generated = _run_dbt(build_dir, variables, threads, ("docs", "generate", "--empty-catalog"))
            manifest["lineage_docs"] = "dbt-target/index.html" if generated.returncode == 0 else "failed"
    except BaseException as error:
        manifest.update(status="failed", error=type(error).__name__)
        _write_json(build_dir / "manifest.json", manifest)
        raise
    for leftover in ("silver.duckdb", "silver.duckdb.wal"):
        (build_dir / leftover).unlink(missing_ok=True)
    manifest.update(status="passed", marts={name: _sha256(build_dir / f"{name}.parquet") for name in MARTS})
    _write_json(build_dir / "manifest.json", manifest)
    if update_current:
        (output_root / "CURRENT.tmp").write_text(build_id + "\n", encoding="utf-8")
        os.replace(output_root / "CURRENT.tmp", output_root / "CURRENT")
        prune(output_root, datetime.now(UTC))
    return build_dir


def training_build(as_of: date, output_root: Path = OUTPUT_ROOT) -> Path:
    """A training build as of a day (backtests), kept beside the served builds; CURRENT is untouched."""
    return build("training", as_of, output_root, update_current=False)


def current_build(output_root: Path = OUTPUT_ROOT) -> Path | None:
    """The build CURRENT points at, or None when there is none yet."""
    try:
        build_id = (output_root / "CURRENT").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    path = output_root / build_id
    if not build_id or "/" in build_id or not (path / "manifest.json").is_file():
        raise BuildError("CURRENT does not name a build")
    return path


def prune(output_root: Path, now: datetime, keep: int = KEEP_BUILDS, failed_days: int = FAILED_DAYS) -> list[str]:
    """Delete builds beyond the newest `keep` passed ones and failed builds older than `failed_days`.

    The build CURRENT names is never deleted. Returns the deleted build ids.
    """
    current = current_build(output_root)
    passed, stale = [], []
    for path in output_root.iterdir():
        if not path.is_dir() or (current is not None and path.name == current.name):
            continue
        try:
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        if manifest.get("status") == "passed":
            passed.append(path)
            continue
        try:
            created = datetime.fromisoformat(manifest["created_at_utc"])
        except (KeyError, TypeError, ValueError):
            created = datetime.fromtimestamp(path.stat().st_mtime, UTC)
        if now - created > timedelta(days=failed_days):
            stale.append(path)
    passed.sort(key=lambda p: p.name, reverse=True)
    doomed = passed[keep:] + stale
    for path in doomed:
        shutil.rmtree(path)
    return sorted(p.name for p in doomed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="app")
    parser.add_argument("--as-of", type=date.fromisoformat, help="default: today in Asia/Taipei")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    try:
        build_dir = build(args.profile, args.as_of, args.output_root)
    except BuildError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"silver build: {build_dir}")
    # One line for the host's crawler monitor, which reads it from journald.
    deals, located = (pl.scan_parquet(build_dir / f"{mart}.parquet").select(pl.len()).collect().item()
                      for mart in ("fct_deals", "fct_located_deals"))
    print(json.dumps({"event": "crawler_run", "deals": deals, "located": located}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
