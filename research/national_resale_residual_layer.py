"""Build P0b's district-level residual layer from a frozen resale backtest."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import polars as pl
import shapely
from pyproj import Transformer

from research.national_resale_backtest import MODELS, TEST_YEAR, _write_new, load_snapshot, predict_rows
from scripts.moa_villages import BOUNDARY, load_boundary

COORD_GRID = 1e-6
MIN_DISTRICT_ROWS = 5
METHODS = ("extra_trees", "kriging")


def build_layer(snapshot: Path) -> dict:
    frame, source = load_snapshot(snapshot)
    test = frame.filter(pl.col("trade_date").dt.year() == TEST_YEAR).sort(["trade_date", "record_key"])
    records = predict_rows(frame)
    boundary = load_boundary(BOUNDARY)
    lon, lat = Transformer.from_crs(3826, 4326, always_xy=True).transform(test["x"].to_numpy(),
                                                                      test["y"].to_numpy())
    codes, statuses = boundary.assigner.assign(lon, lat)
    districts = {v["code"]: (v["county"], v["town"]) for v in boundary.villages}
    geometries = defaultdict(list)
    for village in boundary.villages:
        geometries[districts[village["code"]]].append(village["metric"])

    groups = defaultdict(list)
    n_paired = 0
    subjects = test.select("trade_date", "county", "price_wan_ping").iter_rows()
    for r, (day, county, price), code, status in zip(records, subjects, codes, statuses, strict=True):
        if (r["trade_date"], r["county"], r["actual"]) != (day, county, price * 10_000):
            raise ValueError("Prediction order differs from snapshot order")
        if not all(r[name] is not None for name in MODELS):
            continue
        n_paired += 1
        if status == "assigned":
            groups[districts[code]].append([(r["actual"] - r[name]) / 10_000 for name in METHODS])

    districts_with_data = sorted(key for key, values in groups.items() if len(values) >= MIN_DISTRICT_ROWS)
    merged = [shapely.simplify(shapely.union_all(geometries[key]), 40, preserve_topology=True)
              for key in districts_with_data]
    polygons = shapely.set_precision(gpd.GeoSeries(merged, crs=boundary.crs).to_crs(4326).array, COORD_GRID)
    features = []
    for (county, town), polygon in zip(districts_with_data, polygons, strict=True):
        if polygon.is_empty or polygon.geom_type not in ("Polygon", "MultiPolygon") or not polygon.is_valid:
            raise ValueError("Invalid district display polygon")
        residuals = np.asarray(groups[(county, town)])
        properties = {"county": county, "town": town, "n": len(residuals)}
        for col, method in enumerate(METHODS):
            values = residuals[:, col]
            properties[f"{method}_mae"] = round(float(np.abs(values).mean()), 2)
            properties[f"{method}_median"] = round(float(np.median(values)), 2)
        features.append({
            "type": "Feature",
            "geometry": json.loads(shapely.to_geojson(polygon)),
            "properties": properties,
        })
    if not features:
        raise ValueError("No districts reach the minimum paired sample size")
    return {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "test_year": TEST_YEAR,
            "min_district_rows": MIN_DISTRICT_ROWS,
            "n_paired": n_paired,
            "n_displayed": sum(f["properties"]["n"] for f in features),
            "snapshot_sha256": source["transactions_sha256"],
            "boundary_sha256": boundary.sha,
        },
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")
    layer = build_layer(args.snapshot)
    _write_new(args.output, json.dumps(layer, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    print(json.dumps({**layer["metadata"], "districts": len(layer["features"])}))


if __name__ == "__main__":
    main()
