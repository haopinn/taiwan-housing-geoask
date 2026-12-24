"""NLSC village boundary verification and point-in-village assignment shared by the MOA writer and P0b.

Imports here stay light: geopandas, shapely, numpy and pyproj load inside the functions that need them,
so the MOA geocoding CLI does not pay for GIS imports unless it assigns villages.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = ROOT / "data/reference/nlsc/village_boundaries/1150817-39a62d1208a8/villages-epsg3826.parquet"
EXCLUDED_COUNTIES = ("金門縣", "澎湖縣", "連江縣")
EXCLUDED_TOWNS = (("臺東縣", "蘭嶼鄉"), ("臺東縣", "綠島鄉"), ("屏東縣", "琉球鄉"))
# 龜山島 shares 頭城鎮龜山里 with a mainland piece, so cut it by lon/lat box, not by village.
GUISHAN_ISLAND_BBOX = (121.90, 24.80, 122.00, 24.88)
VILLAGE_SCHEMA = {"village_code": pl.String, "county": pl.String, "town": pl.String, "name": pl.String}
STATUSES = ("assigned", "no_hit", "multiple", "unnamed")


class BuildError(ValueError):
    """Fail-closed problem. Messages never include source addresses or transaction values."""


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _text(value) -> str:
    return "" if value is None else str(value).strip()


def _norm(value) -> str:
    return _text(value).replace("台", "臺")


def excluded_area(county: str, town: str) -> bool:
    return county in EXCLUDED_COUNTIES or (county, town) in EXCLUDED_TOWNS


def _manifest_digest(path: Path) -> str:
    """Return the SHA-256 that the adjacent manifest.json records for this file."""
    try:
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise BuildError("Boundary manifest is missing or unreadable") from None
    files = manifest.get("files", manifest) if isinstance(manifest, dict) else None
    if isinstance(files, list):
        files = {e.get("name", e.get("file", e.get("path"))): e for e in files if isinstance(e, dict)}
    value = files.get(path.name) if isinstance(files, dict) else None
    if isinstance(value, dict):
        value = value.get("sha256")
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise BuildError("Boundary manifest has no SHA-256 for the main layer")
    return value


def verify_boundary(path: Path) -> str:
    if not path.is_file():
        raise BuildError("Boundary GeoParquet is missing")
    sha = digest(path)
    if sha != _manifest_digest(path):
        raise BuildError("Boundary SHA-256 does not match its manifest")
    return sha


def _covers(tree, points):
    import numpy as np
    if tree is None or len(points) == 0:
        return np.zeros((2, 0), dtype=np.intp)
    return tree.query(points, predicate="covered_by")


def load_villages(path: Path) -> tuple[list[dict], list, object]:
    """Return named villages (metric polygons), unnamed polygons and the layer CRS."""
    import geopandas as gpd
    import shapely

    gdf = gpd.read_parquet(path)
    crs = gdf.crs
    if crs is None or not crs.is_projected:
        raise BuildError("Boundary layer lacks a projected embedded CRS")
    if not {"VILLCODE", "VILLNAME", "TOWNNAME", "COUNTYNAME"} <= set(gdf.columns):
        raise BuildError("Boundary layer lacks required village fields")
    island = gpd.GeoSeries([shapely.box(*GUISHAN_ISLAND_BBOX)], crs=4326).to_crs(crs).iloc[0]
    named: dict[str, dict] = {}
    unnamed: list = []
    labels = gdf[["VILLCODE", "VILLNAME", "TOWNNAME", "COUNTYNAME"]].fillna("")
    for code, name, town, county, geom in zip(labels["VILLCODE"], labels["VILLNAME"], labels["TOWNNAME"],
                                              labels["COUNTYNAME"], gdf.geometry):
        county_n, town_n = _norm(county), _norm(town)
        if excluded_area(county_n, town_n):
            continue
        if geom is None or geom.is_empty:
            raise BuildError("Boundary feature has no geometry")
        if geom.intersects(island):
            geom = geom.difference(island)
            if geom.is_empty:
                continue
        code_n = _text(code)
        if not code_n:
            raise BuildError("Boundary feature lacks a village code")
        name_n = _text(name)
        if not name_n:
            unnamed.append(geom if geom.is_valid else shapely.make_valid(geom))
            continue
        entry = named.setdefault(code_n, {"county": county_n, "town": town_n, "name": name_n, "geoms": []})
        if (entry["county"], entry["town"], entry["name"]) != (county_n, town_n, name_n):
            raise BuildError("Village code maps to conflicting names")
        entry["geoms"].append(geom)

    villages = []
    for code in sorted(named):
        entry = named[code]
        metric = shapely.union_all(entry["geoms"])
        if not metric.is_valid:
            metric = shapely.make_valid(metric)
        villages.append({"code": code, "county": entry["county"], "town": entry["town"], "name": entry["name"],
                         "metric": metric})
    return villages, unnamed, crs


class PreparedAssignment:
    """Point-to-village assignment with the CRS transformer and named/unnamed STRtrees built once.

    Points are WGS84 (lon, lat); polygons stay in the layer's original metric CRS.
    """

    def __init__(self, villages: list[dict], unnamed: list, crs) -> None:
        from pyproj import Transformer
        from shapely import STRtree

        self.transformer = Transformer.from_crs(4326, crs, always_xy=True)
        self.codes = [v["code"] for v in villages]
        self.named_tree = STRtree([v["metric"] for v in villages]) if villages else None
        self.unnamed_tree = STRtree(unnamed) if unnamed else None

    def assign(self, longitude, latitude) -> tuple:
        """Return village_code and status object arrays; NaN coordinates are 'unlocated'."""
        import numpy as np
        import shapely

        longitude = np.asarray(longitude, dtype=float)
        latitude = np.asarray(latitude, dtype=float)
        located = np.flatnonzero(~np.isnan(longitude) & ~np.isnan(latitude))
        x, y = self.transformer.transform(longitude[located], latitude[located])
        points = shapely.points(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        named_hits = _covers(self.named_tree, points)
        unnamed_hits = _covers(self.unnamed_tree, points)
        n_named = np.bincount(named_hits[0], minlength=len(points))
        n_unnamed = np.bincount(unnamed_hits[0], minlength=len(points))
        codes = np.array(self.codes, dtype=object)
        single = np.full(len(points), None, dtype=object)
        single[named_hits[0]] = codes[named_hits[1]]
        hit_count = n_named + n_unnamed
        assigned = (n_named == 1) & (hit_count == 1)
        located_status = np.where(assigned, "assigned",
                                  np.where(hit_count > 1, "multiple",
                                           np.where(n_unnamed > 0, "unnamed", "no_hit")))
        status = np.full(len(longitude), "unlocated", dtype=object)
        village = np.full(len(longitude), None, dtype=object)
        status[located] = located_status
        village[located] = np.where(assigned, single, None)
        return village, status

    def assign_pairs(self, pairs: list[tuple[float, float]]) -> list[tuple[str | None, str]]:
        """Assign a list of (longitude, latitude) pairs; returns (village_code or None, status) per pair."""
        import numpy as np

        if not pairs:
            return []
        village, status = self.assign(np.array([p[0] for p in pairs], dtype=float),
                                      np.array([p[1] for p in pairs], dtype=float))
        return [(None if status[i] != "assigned" else str(village[i]), str(status[i])) for i in range(len(pairs))]


def assign(longitude, latitude, villages: list[dict], unnamed: list, crs) -> tuple:
    """Offline convenience wrapper; prefer a PreparedAssignment when assigning in a loop."""
    return PreparedAssignment(villages, unnamed, crs).assign(longitude, latitude)


def _village_table(villages: list[dict]) -> pl.DataFrame:
    return pl.DataFrame([{"village_code": v["code"], "county": v["county"], "town": v["town"], "name": v["name"]}
                         for v in villages], schema=VILLAGE_SCHEMA)


@dataclass(frozen=True)
class Boundary:
    """NLSC village geometry, verified and prepared once per process."""
    sha: str
    villages: list[dict]
    unnamed: list
    crs: object
    table: pl.DataFrame
    assigner: PreparedAssignment


def load_boundary(path: Path) -> Boundary:
    """Verify the NLSC layer's SHA-256, then parse, check and index its geometry once."""
    sha = verify_boundary(path)
    villages, unnamed, crs = load_villages(path)
    return Boundary(sha=sha, villages=villages, unnamed=unnamed, crs=crs, table=_village_table(villages),
                    assigner=PreparedAssignment(villages, unnamed, crs))
