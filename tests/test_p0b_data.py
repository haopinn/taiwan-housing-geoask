"""地址與定位｜讀村里界時切掉離島龜山島，同一個里在本島的部分保留。"""
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

pytest.importorskip("duckdb")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("pyarrow")
box = pytest.importorskip("shapely.geometry").box
pyproj = pytest.importorskip("pyproj")

import scripts.p0b_data as builder  # noqa: E402

AS_OF = date(2026, 12, 3)
COLUMNS = ("source_release_id", "source_row_id", "source_area_description", "鄉鎮市區",
           "交易標的", "交易年月日", "單價元平方公尺", "編號")
TO_WGS84 = pyproj.Transformer.from_crs(3826, 4326, always_xy=True)
P_V1 = (250050, 2770050)     # inside 1000101001 (named, 中正區 仁愛里)
P_V2 = (250250, 2770050)     # inside 1000102001 (same name, other code)
P_UNNAMED = (250450, 2770050)
P_OVERLAP = (250675, 2770050)  # inside two named villages
P_NONE = (250850, 2770050)   # inside no polygon


def wgs(x, y):
    lon, lat = TO_WGS84.transform(x, y)
    return float(lon), float(lat)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(release, row_id, *, area="臺北市不動產買賣", town="中正區", kind="房地(土地+建物)",
        roc="1110115", price="100", record=None):
    return {"source_release_id": release, "source_row_id": row_id, "source_area_description": area,
            "鄉鎮市區": town, "交易標的": kind, "交易年月日": roc, "單價元平方公尺": price,
            "編號": record or f"{release}-{row_id}"}


def boundary(root: Path) -> Path:
    root.mkdir()
    spec = [
        ("1000101001", "臺北市", "中正區", "仁愛里", 250000),
        ("1000102001", "臺北市", "大同區", "仁愛里", 250200),
        ("1000103001", "臺北市", "中正區", "", 250400),          # unnamed polygon
        ("1000104001", "臺北市", "中山區", "甲里", 250600),
        ("1000105001", "臺北市", "中山區", "乙里", 250650),      # overlaps 甲里
        ("1000106001", "金門縣", "金城鎮", "丙里", 250900),      # excluded county
    ]
    gdf = gpd.GeoDataFrame({
        "VILLCODE": [s[0] for s in spec], "COUNTYNAME": [s[1] for s in spec],
        "TOWNNAME": [s[2] for s in spec], "VILLNAME": [s[3] for s in spec],
    }, geometry=[box(x, 2770000, x + 100, 2770100) for *_, x in spec], crs="EPSG:3826")
    path = root / "villages-epsg3826.parquet"
    gdf.to_parquet(path)
    (root / "manifest.json").write_text(json.dumps({"files": {path.name: sha(path)}}), encoding="utf-8")
    return path


def geocode(path: Path, links) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE request_gate (id INTEGER PRIMARY KEY);
            CREATE TABLE source_links (source_release_id TEXT, source_row_id TEXT, location_key TEXT,
                PRIMARY KEY (source_release_id, source_row_id));
            CREATE TABLE locations (location_key TEXT PRIMARY KEY, method TEXT, status TEXT,
                longitude REAL, latitude REAL, checked_epoch REAL);
        """)
        for number, (release_id, row_id, lon, lat) in enumerate(links):
            key = f"k{number}"
            db.execute("INSERT INTO locations VALUES (?, 'address', 'matched', ?, ?, 1)", (key, lon, lat))
            db.execute("INSERT INTO source_links VALUES (?, ?, ?)", (release_id, row_id, key))


def world(tmp_path: Path, releases):
    """releases: {release_id: [(row, point_or_None)]}; points are EPSG:3826 coordinates."""
    boundary_path = boundary(tmp_path / "boundary")
    state = tmp_path / "state.sqlite3"
    mains, links = [], []
    for release_id, items in releases.items():
        directory = tmp_path / "releases" / release_id
        directory.mkdir(parents=True)
        path = directory / "main.parquet"
        pl.DataFrame([r for r, _ in items], schema={c: pl.String for c in COLUMNS}).write_parquet(path)
        mains.append(path)
        links += [(release_id, r["source_row_id"], *wgs(*point)) for r, point in items if point is not None]
    geocode(state, links)
    return boundary_path, state, mains


def test_guishan_island_is_cut_but_the_mainland_piece_stays(tmp_path):
    def square(lon, lat):
        x, y = TO_WGS84.transform(lon, lat, direction="INVERSE")
        return box(x, y, x + 100, y + 100)

    island, mainland = square(121.95, 24.843), square(121.899, 24.942)
    path = tmp_path / "villages.parquet"
    gpd.GeoDataFrame({
        "VILLCODE": ["10002040024", "x"], "COUNTYNAME": ["宜蘭縣"] * 2, "TOWNNAME": ["頭城鎮"] * 2,
        "VILLNAME": ["龜山里", ""],
    }, geometry=[island.union(mainland), island], crs="EPSG:3826").to_parquet(path)
    villages, unnamed, _ = builder.load_villages(path)
    assert [v["code"] for v in villages] == ["10002040024"] and unnamed == []
    assert villages[0]["metric"].equals(mainland)
