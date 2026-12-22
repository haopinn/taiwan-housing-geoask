"""Gradient-boosted trees on log price per ping for resales, presale contracts and rents, one model for all kinds.

A deal's floor is an optional input: the model also prices a home whose floor is not given. The model online until
2026-12-21 (no floors, smaller trees) is refitted with fit(..., online=True) as the baseline.
scikit-learn trains offline; predict_log needs only numpy and polars and walks the exported JSON trees.
Evaluation (CLI): python -m scripts.tree_model verify --output NEW.json
Publishing (CLI): python -m scripts.tree_model publish --verification FILE --output NEW_MODEL.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from scripts import hedonic_model
from scripts.hedonic_model import BUILDING_TYPES
from scripts.pin_valuation_data import PRICE_RANGE, _archive_index, raw_archives
from scripts.hedonic_model import _ridge_fit

KINDS = ("resale", "presale", "rent")
TREES, LEAVES, MIN_LEAF = 400, 255, 20
ONLINE_TREES, ONLINE_LEAVES, ONLINE_MIN_LEAF = 800, 31, 40  # the model online until 2026-12-21, refitted as the baseline
FLOOR_HIDDEN = 0.3  # share of training rows whose floor is hidden, because a user may not name one
PRIOR_WEIGHT = 20  # pseudo-rows at zero in the town levels
FENCE = 3.0  # a price this many times off its group's median is a typing error
MIN_GROUP = 5
MIN_TEST = 100
MIN_COUNTY_CAL = 100
MIN_COUNTY_TEST = 100
AVAILABLE_DAYS = 90
CAL_DAYS = 91
SERVE_DAYS = 181  # a published model answers for about half a year before the next one
UNSEEN_FROM = date(2026, 1, 1)  # the calibration rule was chosen on the windows before this day
WINDOWS = ((date(2025, 1, 1), date(2025, 7, 1)), (date(2025, 7, 1), date(2025, 12, 29)),
           (date(2026, 1, 1), date(2026, 6, 10)), (date(2026, 6, 11), date(2026, 12, 10)))  # (origin, last test day)
BIG = sys.float_info.max  # stands in for +infinity thresholds, which JSON cannot hold
BLOCK_M = 2000.0
FOLDS = 5
QUANTILE = 0.95  # interval level: the half width is this quantile of calibration errors
COVERAGE_BAND = (0.92, 0.98)  # fixed on 2026-12-14 before the 95% run
GROUP = ["kind", "county", "town", "building_type"]
SEASON = re.compile(r"season=(\d+)S([1-4])")  # ROC year and quarter, e.g. season=114S3
QUARTER_END = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
COVERAGE_OFF = "95% 區間覆蓋率不在 92–98%"
UNSEEN_OFF = "2026 年起的 95% 區間覆蓋率不在 92–98%"
def train(X: np.ndarray, y: np.ndarray, trees: int, leaves: int | None = None, min_leaf: int | None = None):
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(max_iter=trees, learning_rate=0.08,
                                          max_leaf_nodes=LEAVES if leaves is None else leaves,
                                          min_samples_leaf=MIN_LEAF if min_leaf is None else min_leaf,
                                          early_stopping=False, random_state=0)
    return model.fit(X, y)


def export(estimator) -> dict:
    baseline = float(np.asarray(estimator._baseline_prediction).ravel()[0])
    trees = []
    for predictors in estimator._predictors:  # shortcut: reads scikit-learn's private tree nodes, switch to LightGBM's dump_model if an upgrade breaks test_tree_model
        nodes = predictors[0].nodes
        leaf = nodes["is_leaf"].astype(bool)
        trees.append({
            "feature": np.where(leaf, -1, nodes["feature_idx"]).astype(int).tolist(),
            "threshold": np.where(leaf, 0.0, np.minimum(nodes["num_threshold"].astype(float), BIG)).tolist(),
            "nan_left": np.where(leaf, False, nodes["missing_go_to_left"].astype(bool)).tolist(),
            "left": np.where(leaf, 0, nodes["left"]).astype(int).tolist(),
            "right": np.where(leaf, 0, nodes["right"]).astype(int).tolist(),
            "value": nodes["value"].astype(float).tolist(),
        })
    return {"baseline": baseline, "trees": trees}


def evaluate_trees(exported: dict, X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    out = np.full(len(X), exported["baseline"], dtype=float)
    for tree in exported["trees"]:
        feature = np.asarray(tree["feature"], dtype=int)
        threshold = np.asarray(tree["threshold"], dtype=float)
        nan_left = np.asarray(tree["nan_left"], dtype=bool)
        left, right = np.asarray(tree["left"], dtype=int), np.asarray(tree["right"], dtype=int)
        value = np.asarray(tree["value"], dtype=float)
        node = np.zeros(len(X), dtype=int)
        while True:
            rows = np.flatnonzero(feature[node] >= 0)
            if rows.size == 0:
                break
            at = node[rows]
            x = X[rows, feature[at]]
            go_left = np.where(np.isnan(x), nan_left[at], x <= threshold[at])
            node[rows] = np.where(go_left, left[at], right[at])
        out += value[node]
    return out


def _key(frame: pl.DataFrame) -> list[str]:
    return [f"{c}{t}" for c, t in zip(frame["county"].to_list(), frame["town"].to_list())]


def _floats(series: pl.Series) -> np.ndarray:
    return series.cast(pl.Float64).fill_null(math.nan).to_numpy()


def _matrix(frame: pl.DataFrame, towns: dict, own: dict, floors: bool = False) -> np.ndarray:
    trade, building, kind, keys = frame["trade_date"], frame["building_type"].to_list(), frame["kind"].to_list(), _key(frame)
    return np.column_stack([
        np.log(frame["area_ping"].cast(pl.Float64).to_numpy()),
        frame["rooms"].cast(pl.Float64).to_numpy(),
        (trade.dt.year() * 12 + trade.dt.month()).cast(pl.Float64).to_numpy(),
        np.array([b == "midrise" for b in building], dtype=float),
        np.array([b == "apartment" for b in building], dtype=float),
        _floats(frame["age_years"]),
        np.array([towns.get(k, math.nan) for k in keys], dtype=float),
        _floats(frame["x"]),
        _floats(frame["y"]),
        np.array([k == "presale" for k in kind], dtype=float),
        np.array([k == "rent" for k in kind], dtype=float),
        np.array([own[d].get(k, math.nan) for d, k in zip(kind, keys)], dtype=float),
    ] + ([_floats(frame["floor"]), _floats(frame["total_floors"])] if floors else []))


def _levels(part: pl.DataFrame) -> dict:
    """Shrunk mean deviation per county+town: sum(z) / (n + PRIOR_WEIGHT)."""
    keys, town = np.unique(part["key"].to_numpy().astype(str), return_inverse=True)
    sums = np.bincount(town, weights=part["z"].to_numpy())  # not a polars sum: its threads make the last digit vary
    return {str(key): float(total / (n + PRIOR_WEIGHT)) for key, total, n in zip(keys, sums, np.bincount(town))}


def fit(frame: pl.DataFrame, *, trees: int | None = None, online: bool = False) -> dict:
    """The served model; with online=True the baseline: the model online until 2026-12-21, without floors."""
    trees_default, leaves, min_leaf = (ONLINE_TREES, ONLINE_LEAVES, ONLINE_MIN_LEAF) if online else (TREES, LEAVES, MIN_LEAF)
    trees = trees_default if trees is None else trees
    usable = frame.filter(pl.col("price_wan_ping").is_not_null() & (pl.col("price_wan_ping") > 0)
                          & pl.col("area_ping").is_not_null() & (pl.col("area_ping") > 0)
                          & pl.col("rooms").is_not_null() & pl.col("trade_date").is_not_null()
                          & pl.col("kind").is_in(KINDS))
    log_price = np.log(usable["price_wan_ping"].to_numpy())
    kind = usable["kind"].to_numpy()
    means = {k: float(log_price[kind == k].mean()) for k in KINDS if (kind == k).any()}
    center = np.zeros(len(log_price))
    for k, mean in means.items():
        center[kind == k] = mean
    data = usable.select(pl.concat_str(["county", "town"]).alias("key"), "kind").with_columns(
        z=pl.Series(log_price - center))
    towns = _levels(data.filter(pl.col("kind") == "resale"))
    own = {k: _levels(data.filter(pl.col("kind") == k)) for k in sorted(means)}
    X = _matrix(usable, towns, own, floors=not online)
    if not online:
        hidden = np.random.default_rng(0).random(len(X)) < FLOOR_HIDDEN  # a user may not name a floor
        X[hidden, 12:] = math.nan  # both floor columns
    estimator = train(X, data["z"].to_numpy(), trees, leaves, min_leaf)
    model = {"kinds": dict(sorted(means.items())), "towns": towns, "own": own, **export(estimator)}
    return model if online else {**model, "floors": True}


def _known(rows: pl.DataFrame, model: dict) -> pl.DataFrame:
    """Rows the model can predict: its kind and town are known and the fields it needs are present."""
    key = pl.concat_str(["county", "town"])
    known = pl.lit(False)
    for kind, own in model["own"].items():
        known = known | ((pl.col("kind") == kind) & key.is_in(list(own)))
    usable = (pl.col("rooms").is_not_null() & pl.col("area_ping").is_not_null() & (pl.col("area_ping") > 0)
              & pl.col("trade_date").is_not_null() & pl.col("building_type").is_in(list(BUILDING_TYPES)))
    return rows.filter(known & usable)


def _bare(rows: pl.DataFrame) -> pl.DataFrame:
    """The same rows as if the user named no floor."""
    return rows.with_columns(floor=pl.lit(None, pl.Int64), total_floors=pl.lit(None, pl.Int64))


def predict_log(model: dict, frame: pl.DataFrame) -> np.ndarray:
    if frame.height == 0:
        return np.zeros(0)
    kinds = frame["kind"].to_list()
    if any(kind not in model["kinds"] for kind in kinds):
        raise ValueError("unknown kind")
    if any(key not in model["own"][kind] for kind, key in zip(kinds, _key(frame))):
        raise ValueError("unknown town")
    if any(building not in BUILDING_TYPES for building in frame["building_type"].to_list()):
        raise ValueError("unknown building type")
    if frame["trade_date"].null_count() or frame["rooms"].null_count():
        raise ValueError("target lacks trade_date or rooms")
    area = frame["area_ping"]
    # Polars orders NaN above every number, so NaN <= 0 is False: check it on its own.
    if area.null_count() or area.is_nan().any() or (area.drop_nulls() <= 0).any():
        raise ValueError("area must be positive")
    base = _matrix(frame, model["towns"], model["own"], model.get("floors", False))
    return evaluate_trees(model, base) + np.array([model["kinds"][kind] for kind in kinds])


def release_days(archives) -> dict[str, date]:
    """Day each release became public: the last day of its season, or the capture day for the newest package."""
    days = {}
    for release, (path, captured) in _archive_index(archives).items():
        season = next((m for m in map(SEASON.fullmatch, path.parts) if m), None)
        if season is not None:
            days[release] = date(int(season[1]) + 1911, *QUARTER_END[int(season[2])])
        elif captured is not None:
            days[release] = captured
    return days


def evaluation_frame(book, points: pl.DataFrame, days: dict[str, date]) -> pl.DataFrame:
    located = (book.members.join(points.select("release", "row_id", "x", "y"), on=["release", "row_id"])
               .sort(["release", "row_id"])
               .unique(subset="deal_id", keep="first", maintain_order=True)
               .select("deal_id", "x", "y"))
    released = pl.DataFrame([{"release": r, "released_on": d} for r, d in days.items()],
                            schema={"release": pl.String, "released_on": pl.Date})
    first_release = book.members.join(released, on="release").group_by("deal_id").agg(pl.col("released_on").min())
    return (book.deals.join(located, on="deal_id", how="left", maintain_order="left")
            .join(first_release, on="deal_id", how="left", maintain_order="left")
            .with_columns(available_on=pl.max_horizontal(pl.col("trade_date").dt.offset_by(f"{AVAILABLE_DAYS}d"),
                                                         pl.col("released_on")))
            .drop("released_on"))


def _served() -> pl.Expr:
    """What a user can ask: presale contracts, and homes and leases with a place and an age."""
    return (pl.col("kind") == "presale") | (pl.col("kind").is_in(["resale", "rent"])
                                            & pl.col("x").is_not_null() & pl.col("age_years").is_not_null())


def split(frame: pl.DataFrame, origin: date, end: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(fit, test). Fit rows were public by the day 91 days before origin; the test is served deals signed from origin to end."""
    cut = origin - timedelta(days=CAL_DAYS)
    fit_rows = frame.filter(pl.col("available_on") <= cut)
    test = frame.filter((pl.col("trade_date") >= origin) & (pl.col("trade_date") <= end) & _served())
    return fit_rows, test


def calibration_split(frame: pl.DataFrame, origin: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(fit, calibration) for the interval: fit stops learning 271 days before origin, calibration is served deals signed after that day."""
    cut = origin - timedelta(days=AVAILABLE_DAYS + SERVE_DAYS)
    fit_rows = frame.filter(pl.col("available_on") <= cut)
    calibration = frame.filter((pl.col("trade_date") > cut) & (pl.col("available_on") <= origin) & _served())
    return fit_rows, calibration


def _medians(reference: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """Median price per group, for groups with at least MIN_GROUP reference rows."""
    return (reference.group_by(keys).agg(pl.col("price_wan_ping").median().alias("median"), pl.len().alias("n"))
            .filter(pl.col("n") >= MIN_GROUP).select(*keys, "median"))


def fence(rows: pl.DataFrame, reference: pl.DataFrame) -> pl.DataFrame:
    """Drops prices more than FENCE times off the reference median of their group; a group without one keeps its rows."""
    judged = rows.join(_medians(reference, GROUP), on=GROUP, how="left", maintain_order="left")
    price, median = pl.col("price_wan_ping"), pl.col("median")
    inside = (price <= FENCE * median) & (price * FENCE >= median)
    return judged.filter(median.is_null() | inside).select(rows.columns)


def block_folds(train: pl.DataFrame, test: pl.DataFrame):
    """Yield (training, held-out) for each 2 km square fold; a square never sits on both sides."""
    train_fold, test_fold = _fold(train), _fold(test)
    for k in range(FOLDS):
        yield train.filter(pl.Series(train_fold != k)), test.filter(pl.Series(test_fold == k))


def _fold(frame: pl.DataFrame) -> np.ndarray:
    bx = np.floor(frame["x"].to_numpy() / BLOCK_M).astype(np.int64)
    by = np.floor(frame["y"].to_numpy() / BLOCK_M).astype(np.int64)
    return (bx * 7919 + by * 104729) % FOLDS


def half_widths(residuals, counties) -> dict:
    absolute = np.abs(np.asarray(residuals, dtype=float))
    if absolute.size == 0:  # no calibration deals: a zero width cannot pass the coverage check
        return {"default": 0.0, "counties": {}}
    names = np.asarray(counties, dtype=object)
    per_county = {}
    for county in sorted(set(counties)):
        mask = names == county
        if mask.sum() >= MIN_COUNTY_CAL:
            per_county[county] = float(np.quantile(absolute[mask], QUANTILE))
    return {"default": float(np.quantile(absolute, QUANTILE)), "counties": per_county}


def _halves(frame: pl.DataFrame, origin: date) -> tuple[dict, dict]:
    """Interval half-widths per kind, (floor given, floor not given), from one calibrator that stopped learning before the deals it is scored on."""
    fit_rows, calibration = calibration_split(frame, origin)
    known_fit = fence(fit_rows, fit_rows)
    calibrator = fit(known_fit)
    calibration = _known(fence(calibration, known_fit), calibrator)
    known, unknown = {}, {}
    for kind in KINDS:
        rows = calibration.filter(pl.col("kind") == kind)
        counties, log_price = rows["county"].to_list(), np.log(rows["price_wan_ping"].to_numpy())
        known[kind] = half_widths(log_price - predict_log(calibrator, rows), counties)
        unknown[kind] = half_widths(log_price - predict_log(calibrator, _bare(rows)), counties)
    return known, unknown


def _width(half: dict, county: str) -> float:
    return half["counties"].get(county, half["default"])


def paired_interval(diff, towns) -> tuple[float, float]:
    """95% bootstrap interval of the mean difference, resampling whole towns."""
    diff = np.asarray(diff, dtype=float)
    names, town = np.unique(np.asarray(towns, dtype=str), return_inverse=True)
    sums = np.bincount(town, weights=diff, minlength=len(names))
    counts = np.bincount(town, minlength=len(names)).astype(float)
    picks = np.random.default_rng(0).integers(0, len(names), size=(1000, len(names)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def verdict(kinds: dict) -> dict:
    """Reasons, in Traditional Chinese, why each kind fails, on MAPE against the online model. An empty list means it may go live."""
    found = {}
    for kind, row in kinds.items():
        bare = row["no_floor"]
        checks = [(row["n"] >= MIN_TEST, f"測試樣本少於 {MIN_TEST} 筆"),
                  (COVERAGE_BAND[0] <= row["coverage"] <= COVERAGE_BAND[1], COVERAGE_OFF),
                  (COVERAGE_BAND[0] <= row["unseen"]["coverage"] <= COVERAGE_BAND[1], UNSEEN_OFF),
                  (row["mape"] < row["baseline_mape"], "時間留出：誤差未低於線上模型"),
                  (COVERAGE_BAND[0] <= bare["coverage"] <= COVERAGE_BAND[1], f"沒填樓層：{COVERAGE_OFF}"),
                  (COVERAGE_BAND[0] <= bare["unseen"]["coverage"] <= COVERAGE_BAND[1], f"沒填樓層：{UNSEEN_OFF}"),
                  (bare["mape"] <= row["baseline_mape"], "沒填樓層：誤差高於線上模型")]
        if kind == "resale":
            checks += [(row["spatial"]["mape"] < row["spatial"]["baseline_mape"], "空間區塊留出：誤差未低於線上模型"),
                       (row["spatiotemporal"]["mape"] < row["spatiotemporal"]["baseline_mape"], "時空留出：誤差未低於線上模型")]
        found[kind] = [reason for passed, reason in checks if not passed]
    return found


def _scored(rows: pl.DataFrame, single: dict, online: dict, halves: dict, origin: date) -> pl.DataFrame:
    """Per deal: both absolute errors (rent in 元/坪/月), both percentage errors, whether the single model's interval covers the price, and its window's origin."""
    actual = rows["price_wan_ping"].to_numpy()
    log_single = predict_log(single, rows)
    estimate, baseline = np.exp(log_single), np.exp(predict_log(online, rows))
    kinds, counties = rows["kind"].to_list(), rows["county"].to_list()
    width = np.array([_width(halves[k], c) for k, c in zip(kinds, counties)], dtype=float)
    scale = np.array([10_000.0 if k == "rent" else 1.0 for k in kinds], dtype=float)
    return rows.select("kind", "county", place=pl.concat_str(["county", "town"]), origin=pl.lit(origin)).with_columns(
        single=pl.Series(np.abs(actual - estimate) * scale),
        baseline=pl.Series(np.abs(actual - baseline) * scale),
        pct=pl.Series(np.abs(actual - estimate) / actual),
        baseline_pct=pl.Series(np.abs(actual - baseline) / actual),
        covered=pl.Series(np.abs(np.log(actual) - log_single) <= width))


def _means(part: pl.DataFrame) -> dict:
    if part.height == 0:
        return {"n": 0, "single": 0.0, "baseline": 0.0, "p95": 0.0, "coverage": 0.0, "mape": 0.0, "baseline_mape": 0.0}
    return {"n": part.height, "single": float(part["single"].mean()), "baseline": float(part["baseline"].mean()),
            "p95": _p95(part["single"].to_numpy()), "coverage": float(part["covered"].mean()),
            "mape": float(part["pct"].mean()), "baseline_mape": float(part["baseline_pct"].mean())}


def _p95(errors: np.ndarray) -> float:
    """An observed error that at least 95% of the errors do not exceed."""
    return float(np.quantile(errors, 0.95, method="higher"))


def _counties(part: pl.DataFrame) -> list[dict]:
    out = []
    for name in sorted(part["county"].unique().to_list()):
        found = _means(part.filter(pl.col("county") == name))
        out.append({"county": name, **found, "thin": found["n"] < MIN_COUNTY_TEST})
    return out


def _held_out_squares(pool: pl.DataFrame, test: pl.DataFrame) -> dict:
    """Held-out 2 km squares: the fenced single model and the online model, each trained without the square; homes
    scored again with their floors hidden."""
    actuals, single_errors, base_errors, bare_errors = [], [], [], []
    for train, held in block_folds(pool, test):
        if train.height == 0:
            continue
        clean = fence(train, train)
        single, online = fit(clean), fit(clean, online=True)
        held = _known(_known(held, single), online)
        if held.height == 0:
            continue
        actual = held["price_wan_ping"].to_numpy()
        actuals.append(actual)
        single_errors.append(np.abs(actual - np.exp(predict_log(single, held))))
        base_errors.append(np.abs(actual - np.exp(predict_log(online, held))))
        bare_errors.append(np.abs(actual - np.exp(predict_log(single, _bare(held)))))
    if not actuals:
        return {"n": 0, "single": 0.0, "baseline": 0.0, "p95": 0.0, "mape": 0.0, "baseline_mape": 0.0,
                "no_floor": {"single": 0.0, "mape": 0.0}}
    actual, single_e, base_e, bare_e = (np.concatenate(x) for x in (actuals, single_errors, base_errors, bare_errors))
    return {"n": int(actual.size), "single": float(single_e.mean()), "baseline": float(base_e.mean()),
            "p95": _p95(single_e), "mape": float((single_e / actual).mean()),
            "baseline_mape": float((base_e / actual).mean()),
            "no_floor": {"single": float(bare_e.mean()), "mape": float((bare_e / actual).mean())}}


def _attributes_only(fit_rows: pl.DataFrame, test: pl.DataFrame) -> np.ndarray:
    """Percentage errors of a ridge on house attributes alone (hedonic_model._base: no county, town or coordinates)."""
    def complete(rows: pl.DataFrame) -> list[dict]:
        rows = rows.drop_nulls(subset=["area_ping", "rooms", "age_years", "trade_date", "building_type", "price_wan_ping"])
        return rows.filter((pl.col("area_ping") > 0) & (pl.col("price_wan_ping") > 0)).to_dicts()

    train, scored = complete(fit_rows.filter(pl.col("kind") == "resale")), complete(test)
    if not train or not scored:
        return np.zeros(0)
    ridge = _ridge_fit(np.array([hedonic_model._base(r) for r in train], dtype=float),
                       np.log(np.array([r["price_wan_ping"] for r in train], dtype=float)))
    actual = np.array([r["price_wan_ping"] for r in scored], dtype=float)
    predicted = np.exp(hedonic_model._linear(ridge, np.array([hedonic_model._base(r) for r in scored], dtype=float)))
    return np.abs(actual - predicted) / actual


def verify(frame: pl.DataFrame, uncleaned: pl.DataFrame) -> dict:
    """Every kind against the model online until 2026-12-21 on every window, pooled, with the verdict. Nothing is published here."""
    parts, bare_parts, plain_parts, attribute_errors = [], [], [], []
    spatial = spatiotemporal = None
    last = min(2, len(WINDOWS) - 1)  # the third window tests the squares, or the last one when there are fewer
    for index, (origin, end) in enumerate(WINDOWS):
        cut = origin - timedelta(days=CAL_DAYS)
        fit_rows, test = split(frame, origin, end)
        clean = fence(fit_rows, fit_rows)
        single, online = fit(clean), fit(clean, online=True)
        known, unknown = _halves(frame, origin)
        tested = _known(fence(test, clean), single)
        resale_clean = tested.filter(pl.col("kind") == "resale")
        both = _known(tested, online)  # deals both models can price
        parts.append(_scored(both, single, online, known, origin))
        bare_parts.append(_scored(_bare(both), single, online, unknown, origin))
        attribute_errors.append(_attributes_only(clean, both.filter(pl.col("kind") == "resale")))
        served = _known(_known(split(uncleaned, origin, end)[1].filter(pl.col("kind") == "resale"), single), online)
        plain_parts.append(_scored(served, single, online, known, origin))
        if index == last:
            located = frame.filter(pl.col("x").is_not_null())
            spatial = _held_out_squares(located.filter(pl.col("trade_date") <= end), resale_clean)
            spatiotemporal = _held_out_squares(located.filter(pl.col("available_on") <= cut), resale_clean)
    scored, bare = pl.concat(parts), pl.concat(bare_parts)
    kinds = {}
    for kind in KINDS:
        part, bare_part = scored.filter(pl.col("kind") == kind), bare.filter(pl.col("kind") == kind)
        kinds[kind] = {**_means(part), "counties": _counties(part),
                       "unseen": _means(part.filter(pl.col("origin") >= UNSEEN_FROM)),
                       "no_floor": {**_means(bare_part), "counties": _counties(bare_part),
                                    "unseen": _means(bare_part.filter(pl.col("origin") >= UNSEEN_FROM))}}
    homes = scored.filter(pl.col("kind") == "resale")
    kinds["resale"]["interval"] = (list(paired_interval((homes["single"] - homes["baseline"]).to_numpy(),
                                                        homes["place"].to_numpy()))
                                   if homes.height else [0.0, 0.0])
    plain = _means(pl.concat(plain_parts))
    kinds["resale"]["uncleaned"] = {k: plain[k] for k in ("n", "single", "baseline", "mape", "baseline_mape")}
    kinds["resale"]["spatial"], kinds["resale"]["spatiotemporal"] = spatial, spatiotemporal
    pooled = np.concatenate(attribute_errors)
    kinds["resale"]["attributes_only"] = {"n": int(pooled.size), "mape": float(pooled.mean()) if pooled.size else 0.0}
    failures = verdict(kinds)
    passed = not failures["resale"]
    return {"schema_version": hedonic_model.TREE_SCHEMA_VERSION, "kinds": kinds, "failures": failures,
            "open": [k for k in KINDS if not failures[k]] if passed else [],
            "passed": passed, "interval_level": QUANTILE, "coverage_band": list(COVERAGE_BAND)}


def _require_passed(verification) -> None:
    if not isinstance(verification, dict) or verification.get("passed") is not True:
        raise ValueError("verification did not pass; nothing is published")
    if (verification.get("schema_version") != hedonic_model.TREE_SCHEMA_VERSION
            or verification.get("interval_level") != QUANTILE or verification.get("coverage_band") != list(COVERAGE_BAND)):
        raise ValueError("verification was run for another schema, interval level or band; nothing is published")


def publish(frame: pl.DataFrame, verification: dict, as_of: date) -> dict:
    """The experimental payload for hedonic_model.load_hedonic. Uses only deals public on as_of."""
    _require_passed(verification)
    public = frame.filter(pl.col("available_on") <= as_of)
    clean = fence(public, public)
    model = fit(clean)
    known, unknown = _halves(frame, as_of)
    homes = clean.filter((pl.col("kind") == "resale") & pl.col("age_years").is_not_null())
    if homes.height > 50_000:  # the bootstrap is slow
        homes = homes.sample(50_000, seed=0)

    def without_floor(row: dict) -> dict:
        bare = row["no_floor"]
        return {"mae": bare["single"], "p95": bare["p95"], "coverage": bare["coverage"], "mape": bare["mape"],
                "counties": {c["county"]: c["single"] for c in bare["counties"] if not c["thin"]}}

    metrics = {kind: {"mae": row["single"], "baseline_mae": row["baseline"], "p95": row["p95"], "n_test": row["n"],
                      "coverage": row["coverage"], "mape": row["mape"], "baseline_mape": row["baseline_mape"],
                      "counties": {c["county"]: c["single"] for c in row["counties"] if not c["thin"]},
                      "no_floor": without_floor(row)}
               for kind, row in verification["kinds"].items()}
    payload = {"schema_version": hedonic_model.TREE_SCHEMA_VERSION, "kind": hedonic_model.TREE_KIND,
               "status": "experimental", "reason": None, "as_of": as_of.isoformat(), "open": verification["open"],
               "interval_level": QUANTILE,
               "model": model, "half_width_log": known, "half_width_log_no_floor": unknown, "metrics": metrics,
               "effects": hedonic_model.effects(homes.to_dicts())}
    payload["version"] = hedonic_model._version(payload)
    return payload


def load_frames(today: date) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(frame, uncleaned): every kind as the cleaned evaluation frame, and resales as registered, before the fence.

    Both come from one training Silver build as of `today`; presale contracts are the app's presale registers.
    """
    # Imported here: app.analysis_query imports this module.
    from app.silver import load_training
    from scripts.build_silver import training_build

    days = release_days(raw_archives())
    book, uncleaned_book, points = load_training(training_build(today))
    frame = evaluation_frame(book, points, days)
    uncleaned = evaluation_frame(uncleaned_book, points, days)
    return frame, uncleaned.filter((pl.col("kind") == "resale") & pl.col("price_wan_ping").is_between(*PRICE_RANGE["resale"]))


def _write_json(result: dict, output: Path) -> None:
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)
    print(text, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    new_file = "new JSON file; existing files are not replaced"
    check = commands.add_parser("verify", help="write the protocol result for every kind against the online model")
    check.add_argument("--output", type=Path, required=True, help=new_file)
    ship = commands.add_parser("publish", help="write the experimental model after a passed verify")
    ship.add_argument("--verification", type=Path, required=True, help="JSON file written by verify")
    ship.add_argument("--output", type=Path, required=True, help=new_file)
    args = parser.parse_args(argv)
    if args.output.exists():
        print("ERROR: output already exists", file=sys.stderr)
        return 1
    verification = None
    if args.command == "publish":
        try:
            verification = json.loads(args.verification.read_text(encoding="utf-8"))
            _require_passed(verification)
        except (OSError, ValueError):
            print("ERROR: verification is missing, unreadable or did not pass", file=sys.stderr)
            return 1
    # Imported here: scripts.p0b_data is only needed for the valuation date.
    from scripts.p0b_data import taipei_today

    today = taipei_today()
    try:
        if args.command == "publish":
            frame, _uncleaned = load_frames(today)
            payload = publish(frame, verification, today)
            hedonic_model.save(payload, args.output)
            print(json.dumps({"version": payload["version"], "open": payload["open"], "metrics": payload["metrics"],
                              "half_width_log": payload["half_width_log"]}, ensure_ascii=False, indent=2))
            return 0
        result = verify(*load_frames(today))
        result["as_of"] = today.isoformat()
        _write_json(result, args.output)
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except FileExistsError:
        print("ERROR: output already exists", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
