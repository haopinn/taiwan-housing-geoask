"""Explainable hedonic regression: ridge on log price per ping with one 0/1 column per town.

Offline fit, calibration and evaluation (CLI): python -m scripts.hedonic_model --output NEW_JSON [--as-of YYYY-MM-DD]
The published model is read by app.analysis_query through load_hedonic and predict_log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

SCHEMA_VERSION = 1
TREE_SCHEMA_VERSION = 3  # floors, and a second interval for a home whose floor is unknown; readers without floors refuse it
KIND = "hedonic_ridge"
TREE_KIND = "single_tree"
AVAILABLE_DAYS = 90
BUILDING_TYPES = ("highrise", "midrise", "apartment")
REQUIRED = ("county", "town", "building_type", "trade_date", "area_ping", "rooms", "age_years", "price_wan_ping")
PREDICT_KEYS = ("county", "town", "building_type", "trade_date", "area_ping", "rooms", "age_years")
MIN_FIT, MIN_CAL, MIN_TEST = 500, 100, 100
BOOTSTRAPS = 100
BASE_COLUMNS = 6  # log area, rooms, month index, midrise, apartment, age; one town column each follows
# (name, design column, log change of price per unit). The area step is 10%; the time step is 12 months.
EFFECTS = (("屋齡多 1 年", 5, 1.0), ("坪數多 10%", 0, math.log(1.1)), ("房數多 1 房", 1, 1.0),
           ("華廈相對住宅大樓", 3, 1.0), ("公寓相對住宅大樓", 4, 1.0), ("成交時間晚 1 年", 2, 12.0))


RIDGE_ALPHA = 10.0
TEST_DAYS, CAL_DAYS = 182, 91
COVERAGE = (0.75, 0.85)
QUANTILE = 0.8


def _ridge_fit(X: np.ndarray, y: np.ndarray) -> dict:
    mean, scale = X.mean(axis=0), X.std(axis=0)
    if not np.isfinite(scale).all():
        raise ValueError("invalid feature scale")
    scale[scale < 1e-9] = 1.0
    Z = (X - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(Z.T @ Z + RIDGE_ALPHA * np.eye(Z.shape[1]), Z.T @ (y - intercept))
    return {"mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(), "intercept": intercept}


def _ridge_log(ridge: dict, x: np.ndarray) -> float:
    z = (np.asarray(x, dtype=float) - np.asarray(ridge["mean"])) / np.asarray(ridge["scale"])
    return float(ridge["intercept"] + z @ np.asarray(ridge["coef"]))


def _usable(row: dict) -> bool:
    if any(row.get(key) is None for key in REQUIRED):
        return False
    return row["area_ping"] > 0 and row["price_wan_ping"] > 0


def _town(row: dict) -> str:
    return f"{row['county']}{row['town']}"


def _base(row: dict) -> list[float]:
    trade, kind = row["trade_date"], row["building_type"]
    return [math.log(row["area_ping"]), float(row["rooms"]), float(trade.year * 12 + trade.month),
            1.0 if kind == "midrise" else 0.0, 1.0 if kind == "apartment" else 0.0, float(row["age_years"])]


def _design(rows: list[dict], towns: list[str]) -> np.ndarray:
    position = {town: i for i, town in enumerate(towns)}
    X = np.zeros((len(rows), BASE_COLUMNS + len(towns)))
    for i, row in enumerate(rows):
        X[i, :BASE_COLUMNS] = _base(row)
        X[i, BASE_COLUMNS + position[_town(row)]] = 1.0
    return X


def _log_prices(rows: list[dict]) -> np.ndarray:
    return np.log(np.array([float(r["price_wan_ping"]) for r in rows], dtype=float))


def _linear(ridge: dict, X: np.ndarray) -> np.ndarray:
    mean, scale = np.asarray(ridge["mean"]), np.asarray(ridge["scale"])
    return ridge["intercept"] + ((X - mean) / scale) @ np.asarray(ridge["coef"])


def fit(rows: list[dict]) -> dict:
    usable = [r for r in rows if _usable(r)]
    if not usable:
        raise ValueError("no usable rows to fit")
    towns = sorted({_town(r) for r in usable})
    return {"towns": towns, "ridge": _ridge_fit(_design(usable, towns), _log_prices(usable))}


def predict_log(model: dict, target: dict) -> float:
    """Log price per ping for one target. Raises ValueError for an unknown town, a missing value, a non-positive area or an unknown building type."""
    if any(target.get(key) is None for key in PREDICT_KEYS):
        raise ValueError("target lacks a required value")
    if target["area_ping"] <= 0:
        raise ValueError("area must be positive")
    if target["building_type"] not in BUILDING_TYPES:
        raise ValueError("unknown building type")
    town = _town(target)
    if town not in model["towns"]:
        raise ValueError("unknown town")
    x = np.zeros(BASE_COLUMNS + len(model["towns"]))
    x[:BASE_COLUMNS] = _base(target)
    x[BASE_COLUMNS + model["towns"].index(town)] = 1.0
    return _ridge_log(model["ridge"], x)


def split(rows: list[dict], as_of: date) -> tuple[list[dict], list[dict], list[dict]]:
    """(fit rows, calibration, test). Fit rows were public 90 days after their trade before calibration began."""
    test_start = as_of - timedelta(days=TEST_DAYS)
    cal_start = test_start - timedelta(days=CAL_DAYS)
    fit_rows = [r for r in rows if r["trade_date"] + timedelta(days=AVAILABLE_DAYS) <= cal_start]
    calibration = [r for r in rows if cal_start <= r["trade_date"] < test_start]
    test = [r for r in rows if test_start <= r["trade_date"] <= as_of]
    return fit_rows, calibration, test


def _round2(value: float) -> float:
    return round(float(value), 2)


def effects(rows: list[dict]) -> list[dict]:
    """Percent change of price per variable with 95% bootstrap intervals (seeded, rows resampled by index)."""
    usable = [r for r in rows if _usable(r)]
    if not usable:
        raise ValueError("no usable rows to fit")
    towns = sorted({_town(r) for r in usable})
    X, y = _design(usable, towns), _log_prices(usable)
    columns = [column for _name, column, _delta in EFFECTS]
    delta = np.array([change for _name, _column, change in EFFECTS])

    def slopes(ridge: dict) -> np.ndarray:
        return np.asarray(ridge["coef"])[columns] / np.asarray(ridge["scale"])[columns]

    point = slopes(_ridge_fit(X, y))
    rng = np.random.default_rng(0)
    draws = np.empty((BOOTSTRAPS, len(EFFECTS)))
    for b in range(BOOTSTRAPS):
        pick = rng.integers(0, len(y), len(y))
        draws[b] = slopes(_ridge_fit(X[pick], y[pick]))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    pct = np.expm1(point * delta) * 100
    low_pct = np.expm1(low * delta) * 100
    high_pct = np.expm1(high * delta) * 100
    return [{"name": name, "pct": _round2(pct[i]), "low": _round2(low_pct[i]), "high": _round2(high_pct[i])}
            for i, (name, _column, _change) in enumerate(EFFECTS)]


def _median_baseline_mae(fit_rows: list[dict], test: list[dict], actual: np.ndarray) -> float:
    """Median price of the same town and building type in the fit rows, else of the building type, else overall."""
    by_group, by_kind = defaultdict(list), defaultdict(list)
    for row in fit_rows:
        price = float(row["price_wan_ping"])
        by_group[(_town(row), row["building_type"])].append(price)
        by_kind[row["building_type"]].append(price)
    group_median = {key: float(np.median(values)) for key, values in by_group.items()}
    kind_median = {key: float(np.median(values)) for key, values in by_kind.items()}
    overall = float(np.median([float(r["price_wan_ping"]) for r in fit_rows]))
    base = np.array([group_median.get((_town(r), r["building_type"]),
                                      kind_median.get(r["building_type"], overall)) for r in test])
    return float(np.mean(np.abs(actual - base)))


def _extra_trees_mae(X_fit: np.ndarray, y_fit: np.ndarray, X_test: np.ndarray, actual: np.ndarray) -> float | None:
    try:
        from sklearn.ensemble import ExtraTreesRegressor
    except ImportError:
        return None
    extra = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=3, random_state=0, n_jobs=-1)
    extra.fit(X_fit, y_fit)
    return float(np.mean(np.abs(actual - np.exp(extra.predict(X_test)))))


def _version(payload: dict) -> str:
    body = {key: value for key, value in payload.items() if key != "version"}
    text = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _result(as_of: date, status: str, reason: str | None, model: dict | None, half: float | None,
            metrics: dict, effect_rows: list[dict]) -> dict:
    payload = {"schema_version": SCHEMA_VERSION, "kind": KIND, "status": status, "reason": reason,
               "as_of": as_of.isoformat(), "model": model, "half_width_log": half, "metrics": metrics,
               "effects": effect_rows}
    payload["version"] = _version(payload)
    return payload


def build(rows: list[dict], as_of: date) -> dict:
    test_start = as_of - timedelta(days=TEST_DAYS)
    usable = [r for r in rows if _usable(r)]
    fit_rows, calibration, test = split(usable, as_of)
    metrics = {"n_fit": len(fit_rows), "n_calibration": None, "n_test": None, "test_start": test_start.isoformat(),
               "mae": None, "median_mae": None, "extra_trees_mae": None, "coverage": None}
    if len(fit_rows) < MIN_FIT:
        return _result(as_of, "unavailable", "樣本不足", None, None, metrics, [])
    model = fit(fit_rows)
    towns = set(model["towns"])
    calibration = [r for r in calibration if _town(r) in towns]
    test = [r for r in test if _town(r) in towns]
    metrics["n_calibration"], metrics["n_test"] = len(calibration), len(test)
    if len(calibration) < MIN_CAL or len(test) < MIN_TEST:
        return _result(as_of, "unavailable", "樣本不足", None, None, metrics, [])

    ridge = model["ridge"]
    residual = _log_prices(calibration) - _linear(ridge, _design(calibration, model["towns"]))
    half = float(np.quantile(np.abs(residual), QUANTILE))
    X_test = _design(test, model["towns"])
    actual = np.array([float(r["price_wan_ping"]) for r in test], dtype=float)
    predicted = _linear(ridge, X_test)
    metrics["coverage"] = float(np.mean(np.abs(np.log(actual) - predicted) <= half))
    metrics["mae"] = float(np.mean(np.abs(actual - np.exp(predicted))))
    metrics["median_mae"] = _median_baseline_mae(fit_rows, test, actual)
    metrics["extra_trees_mae"] = _extra_trees_mae(_design(fit_rows, model["towns"]), _log_prices(fit_rows),
                                                  X_test, actual)

    if not metrics["mae"] < metrics["median_mae"]:
        reason = "誤差沒有小於行政區中位數"
    elif not COVERAGE[0] <= metrics["coverage"] <= COVERAGE[1]:
        reason = "80% 區間覆蓋率不在 75–85%"
    else:
        reason = None
    if reason is not None:
        return _result(as_of, "unavailable", reason, None, None, metrics, [])
    final_rows = [r for r in usable if r["trade_date"] + timedelta(days=AVAILABLE_DAYS) <= as_of]
    return _result(as_of, "experimental", None, fit(final_rows), half, metrics, effects(final_rows))


def training_deals(as_of: date) -> pl.DataFrame:
    """Deals of a training Silver build as of the valuation date, in the counties the Ridge model is backtested on."""
    # Imported here: app.analysis_query imports this module.
    from app.silver import load_silver
    from scripts.build_silver import training_build
    from scripts.pin_valuation_data import COUNTIES

    deals = load_silver(training_build(as_of)).book.deals
    return deals.filter(pl.col("county").is_in(list(COUNTIES)))


def save(payload: dict, path: Path) -> None:
    """Write a new JSON file with owner-only permissions. Existing files are never replaced (FileExistsError)."""
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)


def load_hedonic(path: Path | str | None) -> dict | None:
    """The published model, or None when the path is missing, unreadable, not a published hedonic payload, or altered."""
    if path is None:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    schemas = {KIND: (SCHEMA_VERSION,), TREE_KIND: (SCHEMA_VERSION, 2, TREE_SCHEMA_VERSION)}
    if not isinstance(payload, dict) or payload.get("schema_version") not in schemas.get(payload.get("kind"), ()):
        return None
    if payload.get("status") != "experimental" or payload.get("version") != _version(payload):
        return None
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file; existing files are not replaced")
    parser.add_argument("--as-of", type=date.fromisoformat, help="valuation date YYYY-MM-DD (default: today in Taipei)")
    args = parser.parse_args(argv)
    if args.output.exists():
        print("ERROR: output already exists", file=sys.stderr)
        return 1
    from scripts.p0b_data import taipei_today

    as_of = args.as_of or taipei_today()
    try:
        payload = build(training_deals(as_of).filter(pl.col("kind") == "resale").to_dicts(), as_of)  # rents never train
        save(payload, args.output)
    except FileExistsError:
        print("ERROR: output already exists", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"ERROR: hedonic model build failed ({type(error).__name__})", file=sys.stderr)
        return 1
    print(json.dumps({"status": payload["status"], "reason": payload["reason"], "metrics": payload["metrics"],
                      "effects": payload["effects"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
