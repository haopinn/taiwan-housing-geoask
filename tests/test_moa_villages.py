"""地址與定位｜門牌座標與所屬村里一起寫入，寫不成就一起退回；重跑補村里時，座標沒變的不重寫。

Synthetic SQLite tests for MOA village cache: writer atomicity, P0b cache fallback, dedup and live refresh.

No network: the autouse fixture refuses socket connects. Fixtures are synthetic and use the real schema
created by scripts.geocode_moa_locations.prepare.
"""
import json
import socket
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

pytest.importorskip("duckdb")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyarrow")
pytest.importorskip("pyproj")
box = pytest.importorskip("shapely.geometry").box

from scripts import geocode_moa_locations as moa  # noqa: E402
from scripts.moa_villages import load_boundary  # noqa: E402
from test_geocode_moa_locations import Clock  # noqa: E402
from test_p0b_data import P_NONE, P_OVERLAP, P_UNNAMED, P_V1, P_V2, boundary, row, sha, wgs  # noqa: E402

ORIGIN = "http://127.0.0.1"
A = "1000101001"
B = "1000102001"
RELEASE = "sha256-" + "a" * 64
OTHER = "sha256-" + "b" * 64


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access in a synthetic test")
    monkeypatch.setattr(socket.socket, "connect", refuse)


def transaction(release, row_id, address, *, price="100", record=None, roc="1131015"):
    return row(release, row_id, roc=roc, price=price, record=record) | {"土地位置建物門牌": address}


def address(number: int) -> str:
    return f"臺北市中正區樣本路{number}號"


def write_releases(root: Path, releases: dict[str, list[dict]]) -> list[Path]:
    paths = []
    for release, rows in releases.items():
        path = root / "releases" / release / "main.parquet"
        path.parent.mkdir(parents=True)
        pl.DataFrame(rows, schema={column: pl.String for column in rows[0]}).write_parquet(path)
        paths.append(path)
    return paths


def make_state(root: Path, releases: dict[str, list[dict]]):
    mains = write_releases(root, releases)
    state = root / "private" / "state.sqlite3"
    with moa.open_writer(state) as db:
        assert moa.prepare(db, mains)
    return state, mains


def keys_for(state: Path) -> dict[tuple[str, str], str]:
    with closing(sqlite3.connect(state)) as db:
        return {(release, row_id): key for release, row_id, key in
                db.execute("SELECT source_release_id, source_row_id, location_key FROM source_links")}


def commit_match(state: Path, village: moa.VillageWriter, key: str, point) -> None:
    """Mirror of the writer's transaction: geocode status and cached village commit together or not at all."""
    lon, lat = wgs(*point)
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("UPDATE locations SET status='matched', longitude=?, latitude=? WHERE location_key=?", (lon, lat, key))
        village(db, key, lon, lat)


def moved_boundary(root: Path) -> Path:
    """Same village code and name, different geometry: a different SHA-256."""
    root.mkdir()
    path = root / "villages-epsg3826.parquet"
    gpd.GeoDataFrame({"VILLCODE": [A], "COUNTYNAME": ["臺北市"], "TOWNNAME": ["中正區"], "VILLNAME": ["仁愛里"]},
                     geometry=[box(250000, 2770000, 250120, 2770100)], crs="EPSG:3826").to_parquet(path)
    (root / "manifest.json").write_text(json.dumps({"files": {path.name: sha(path)}}), encoding="utf-8")
    return path


def cache_rows(state: Path) -> list[tuple]:
    with closing(sqlite3.connect(state)) as db:
        return db.execute("SELECT location_key, boundary_sha256, village_code, status FROM location_villages "
                          "ORDER BY location_key, boundary_sha256").fetchall()


def test_writer_commits_geocode_and_village_together(tmp_path):
    boundary_path = boundary(tmp_path / "boundary")
    state, _ = make_state(tmp_path, {RELEASE: [transaction(RELEASE, "1", address(1))]})
    village = moa.VillageWriter(load_boundary(boundary_path))
    clock = Clock()
    with moa.open_writer(state) as db:
        assert moa.run_queue(db, lambda kind, text: ("matched", *wgs(*P_V1)), cap=10, interval=3,
                             wait=clock.wait, clock=clock, village=village)
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT l.status, v.village_code, v.status, v.boundary_sha256, v.longitude "
                          "FROM locations l JOIN location_villages v ON v.location_key = l.location_key").fetchall() == [
            ("matched", A, "assigned", sha(boundary_path), wgs(*P_V1)[0])]


def test_failed_village_write_rolls_back_the_geocode_status(tmp_path):
    boundary_path = boundary(tmp_path / "boundary")
    state, _ = make_state(tmp_path, {RELEASE: [transaction(RELEASE, "1", address(1))]})
    clock = Clock()

    def failing(db, key, longitude, latitude):
        raise RuntimeError("write failed")

    with moa.open_writer(state) as db, pytest.raises(RuntimeError):
        moa.run_queue(db, lambda kind, text: ("matched", *wgs(*P_V1)), cap=10, interval=3,
                      wait=clock.wait, clock=clock, village=failing)
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT status, longitude FROM locations").fetchone() == ("in_flight", None)
        assert db.execute("SELECT count(*) FROM location_villages").fetchone()[0] == 0


def test_matched_address_index_is_prepared_and_restored_by_backfill(tmp_path):
    boundary_path = boundary(tmp_path / "boundary")
    boundary_obj = load_boundary(boundary_path)
    state, mains = make_state(tmp_path, {RELEASE: [transaction(RELEASE, "1", address(1))]})
    commit_match(state, moa.VillageWriter(boundary_obj), keys_for(state)[(RELEASE, "1")], P_V1)

    def indexed() -> bool:
        with closing(sqlite3.connect(state)) as db:
            return db.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='locations_matched_address'"
                              ).fetchone() is not None

    assert indexed()
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("DROP INDEX locations_matched_address")  # a state the writer has not migrated yet
    moa.backfill_villages(state, boundary_path)
    assert indexed()


def test_backfill_is_local_idempotent_and_keeps_other_boundary_hashes(tmp_path):
    boundary_path = boundary(tmp_path / "boundary")
    state, _ = make_state(tmp_path, {RELEASE: [transaction(RELEASE, str(i), address(i)) for i in (1, 2, 3)]})
    with closing(sqlite3.connect(state)) as db, db:
        db.execute("UPDATE locations SET status='matched', longitude=?, latitude=?", wgs(*P_V1))

    first = moa.backfill_villages(state, boundary_path)
    assert first["written"] == 3 and first["assigned"] == 3 and first["already_current"] == 0
    second = moa.backfill_villages(state, boundary_path)
    assert second["written"] == 0 and second["already_current"] == 3

    moved = moa.backfill_villages(state, moved_boundary(tmp_path / "boundary2"))
    assert moved["written"] == 3
    with closing(sqlite3.connect(state)) as db:
        counts = db.execute("SELECT boundary_sha256, count(*) FROM location_villages GROUP BY 1 ORDER BY 1").fetchall()
        statuses = db.execute("SELECT count(*) FROM locations WHERE status='matched'").fetchone()[0]
    assert sorted(count for _, count in counts) == [3, 3] and len(counts) == 2
    assert statuses == 3


def test_backfill_fails_closed_on_tampered_boundary_and_missing_state(tmp_path):
    boundary_path = boundary(tmp_path / "boundary")
    state, _ = make_state(tmp_path, {RELEASE: [transaction(RELEASE, "1", address(1))]})
    boundary_path.write_bytes(b"tampered")
    with pytest.raises(moa.PilotError) as error:
        moa.backfill_villages(state, boundary_path)
    assert "SHA-256" in str(error.value) and str(tmp_path) not in str(error.value)
    with closing(sqlite3.connect(state)) as db:
        assert db.execute("SELECT count(*) FROM location_villages").fetchone()[0] == 0
    with pytest.raises(moa.PilotError):
        moa.backfill_villages(tmp_path / "absent.sqlite3", boundary_path)


POINT_BASES = [P_V1, P_V2, P_UNNAMED, P_OVERLAP, P_NONE]
CACHE_STATES = ["missing", "fresh", "stale", "other_sha"]
FOREIGN_BOUNDARY = "f" * 64  # a cache row for some other boundary; never this boundary's digest


def projected_points():
    """Named boundary points most of the time; otherwise up to 40 m away, inside the 250000-251000 x 2770000-2770100 box."""
    offset = st.integers(min_value=-40, max_value=40)
    near = st.tuples(st.sampled_from(POINT_BASES), offset, offset).map(lambda t: (t[0][0] + t[1], t[0][1] + t[2]))
    return st.one_of(st.sampled_from(POINT_BASES), near)


@settings(deadline=None, max_examples=15, suppress_health_check=[HealthCheck.function_scoped_fixture])  # autouse no_network is idempotent
@given(data=st.data())
def test_backfill_twice_writes_nothing_new_for_any_points(data):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        boundary_path = boundary(root / "boundary")
        boundary_obj = load_boundary(boundary_path)
        count = data.draw(st.integers(min_value=1, max_value=6))
        state, _ = make_state(root, {RELEASE: [transaction(RELEASE, str(i), address(i)) for i in range(1, count + 1)]})
        keys = keys_for(state)
        location_keys = [keys[(RELEASE, str(i))] for i in range(1, count + 1)]
        points = [data.draw(projected_points()) for _ in location_keys]
        with closing(sqlite3.connect(state)) as db, db:
            for key, point in zip(location_keys, points):
                db.execute("UPDATE locations SET status='matched', longitude=?, latitude=? WHERE location_key=?",
                           (*wgs(*point), key))

        first = moa.backfill_villages(state, boundary_path)
        assert first["written"] == count and first["already_current"] == 0
        second = moa.backfill_villages(state, boundary_path)
        assert second["written"] == 0 and second["already_current"] == count

        cached = [wgs(*point) for point in points]
        moved = []
        for lon, lat in cached:
            kind = data.draw(st.sampled_from(["keep", "latitude", "anywhere"]))
            if kind == "latitude":
                # WGS84 latitude only: the longitude float stays identical to the cached one.
                # Steps of 1e-7 to 1e-5 degrees (about 0.01 to 1.1 m), never zero, so the point stays in the box.
                step = data.draw(st.one_of(st.sampled_from([-1e-5, -1e-7, 1e-7, 1e-5]),
                                           st.integers(min_value=1, max_value=100).map(lambda k: k * 1e-7),
                                           st.integers(min_value=1, max_value=100).map(lambda k: -k * 1e-7)))
                moved.append((lon, lat + step))
            elif kind == "anywhere":
                moved.append(wgs(*data.draw(projected_points())))
            else:
                moved.append((lon, lat))
        # Refresh happens exactly when the exact WGS84 pair differs from the cached one.
        expected_written = sum(new != old for new, old in zip(moved, cached))
        with closing(sqlite3.connect(state)) as db, db:
            for key, (lon, lat) in zip(location_keys, moved):
                db.execute("UPDATE locations SET longitude=?, latitude=? WHERE location_key=?", (lon, lat, key))

        third = moa.backfill_villages(state, boundary_path)
        assert third["written"] == expected_written and third["already_current"] == count - expected_written
        with closing(sqlite3.connect(state)) as db:
            cache = {key: (lon, lat, code, status) for key, lon, lat, code, status in db.execute(
                "SELECT location_key, longitude, latitude, village_code, status FROM location_villages "
                "WHERE boundary_sha256 = ?", (boundary_obj.sha,))}
        assert set(cache) == set(location_keys)
        expected = boundary_obj.assigner.assign_pairs(moved)
        for key, pair, (code, status) in zip(location_keys, moved, expected):
            assert cache[key] == (*pair, code, status)
