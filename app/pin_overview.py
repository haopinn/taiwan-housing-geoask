"""Yearly history around a pin: arithmetic means since 2017, with a resale band and no estimate."""
from __future__ import annotations

import math
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from pyproj import Transformer

RADIUS_M = 1000.0
HISTORY_START = date(2017, 1, 1)
CELL_M = 100.0
PUBLIC_CELL_M = 500.0
PUBLIC_MIN_N = 5  # north-star principle 8: the public site gives no statistic from fewer deals
MIN_BAND_SITES = 10
DRAWS = 400
SEED = 20261206
RING_POINTS = 64
TO_4326 = Transformer.from_crs(3826, 4326, always_xy=True)


def _display(value: float) -> float:
    """Round only for display: one decimal, half up."""
    return float(Decimal(repr(float(value))).quantize(Decimal("0.1"), ROUND_HALF_UP))


def _mean_band(sums: np.ndarray, counts: np.ndarray, seed: int) -> tuple[float, float]:
    """Resample locations and weight each sampled location by its transaction count."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(DRAWS, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return float(lower), float(upper)


def _year(year: int, rows: list[dict], band: bool, public: bool) -> dict:
    totals: dict[object, list[float]] = {}  # location group -> [price sum, row count]
    for row in rows:
        total = totals.setdefault(row["location_group"], [0.0, 0])
        total[0] += float(row["price_wan_ping"])
        total[1] += 1
    n = len(rows)
    mean = sum(total[0] for total in totals.values()) / n if n >= (PUBLIC_MIN_N if public else 1) else None
    lower = upper = None
    if band and len(totals) >= MIN_BAND_SITES:
        sums, counts = (np.array(column, dtype=float) for column in zip(*totals.values()))
        lower, upper = (_display(v) for v in _mean_band(sums, counts, SEED))
    return {"year": year, "n": n, "sites": len(totals), "mean": _display(mean) if mean is not None else None,
            "lower": lower, "upper": upper}


def _years(start: date, today: date, rows: list[dict], band: bool, public: bool) -> list[dict]:
    """Years with no deals stay in the series as gaps."""
    by_year: dict[int, list[dict]] = {}
    for row in rows:
        by_year.setdefault(row["trade_date"].year, []).append(row)
    years = []
    for year in range(start.year, today.year + 1):
        years.append(_year(year, by_year.get(year, []), band, public))
    return years


def _points(rows: list[dict], public: bool) -> dict:
    size = PUBLIC_CELL_M if public else CELL_M
    cells: dict[tuple[int, int], int] = {}
    for row in rows:
        key = (math.floor(row["x"] / size), math.floor(row["y"] / size))
        cells[key] = cells.get(key, 0) + 1
    features = []
    for (i, j), n in sorted(cells.items()):
        if public and n < PUBLIC_MIN_N:
            continue
        lon, lat = TO_4326.transform((i + 0.5) * size, (j + 0.5) * size)
        features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                         "properties": {"n": n}})
    return {"type": "FeatureCollection", "features": features}


def _range(x0: float, y0: float) -> dict:
    ring = []
    for k in range(RING_POINTS):
        angle = 2 * math.pi * k / RING_POINTS
        ring.append(list(TO_4326.transform(x0 + RADIUS_M * math.cos(angle), y0 + RADIUS_M * math.sin(angle))))
    ring.append(ring[0])
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"radius_m": int(RADIUS_M)},
         "geometry": {"type": "Polygon", "coordinates": [ring]}}]}


def _latest(rows: list[dict], public: bool) -> str | None:
    return max(row["trade_date"] for row in rows).isoformat() if len(rows) >= (PUBLIC_MIN_N if public else 1) else None


def overview(rows: list[dict], x0: float, y0: float, today: date, presale: list[dict], *, public: bool = False) -> dict:
    """History around a pin without an estimate. Rows: trade_date, price_wan_ping, x, y, location_group.
    Yearly arithmetic means since 2017; resale carries a 95% band, presale does not.
    `presale` has the same shape and is reported apart, so the counts above stay existing homes only.
    `public` keeps every count but withholds values from fewer than 5 deals and uses 500 m cells."""
    start = HISTORY_START
    return {"n": len(rows), "sites": len({row["location_group"] for row in rows}),
            "latest_trade_date": _latest(rows, public),
            "points": _points(rows, public), "range": _range(x0, y0),
            "years": _years(start, today, rows, band=True, public=public),
            "presale": {"n": len(presale),
                        "latest_trade_date": _latest(presale, public),
                        "years": _years(start, today, presale, band=False, public=public)}}
