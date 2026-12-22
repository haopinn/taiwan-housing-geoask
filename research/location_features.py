"""Point-in-time location features (rail, interchanges, village demographics, zoning): do they lower MAPE?

CLI: python -m research.location_features snapshot --as-of DATE --output DIR
     python -m research.location_features run --data DIR --task TASK
     python -m research.location_features report --data DIR --output NEW_JSON
Every configuration scores the same held-out deals. Nothing is published here.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import re
import sys
import threading
from dataclasses import dataclass
from datetime import date
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from research import floor_extra_trees as FET
from research import location_data as L
from scripts import tree_model as T
from scripts.moa_villages import BOUNDARY, load_boundary

ROOT = Path(__file__).resolve().parents[1]
FEATURES = {"rail": ["metro_m", "tra_m", "hsr_m"], "interchange": ["interchange_m"],
            "village": ["mean_age", "dependency_ratio", "college_share", "income_median"],
            "zoning": ["commercial_share", "industrial_share"]}
CONFIGS = ("base", "rail", "interchange", "village", "zoning", "all")
SPARSITY = ((0, 9), (10, 49), (50, None))
RADIUS_M = 500
JOBS = FET.JOBS
MAX_RSS_GIB = FET.MAX_RSS_GIB
VILLAGE_FIGURES = {"moi_population": ("mean_age", "dependency_ratio"), "moi_education": ("college_share",),
                   "fia_income": ("income_median",)}
VILLAGE_NAMES = ("mean_age", "dependency_ratio", "college_share", "income_median")
PAIRS = tuple((name, "base") for name in CONFIGS[1:])


@dataclass(frozen=True)
class Context:
    rail: pl.DataFrame                  # group, station_id, x, y, opened_on
    interchanges: pl.DataFrame          # freeway, name, x, y, opened_on
    editions: pl.DataFrame              # dataset, edition, published_on, basis
    villages: dict[str, pl.DataFrame]   # dataset -> edition, village_code and its figures
    towns: dict[str, pl.DataFrame]      # dataset -> edition, county, town and their figures


# ---- point-in-time lookups ----

def nearest(points: pl.DataFrame, days: pl.Series, sites: pl.DataFrame) -> pl.Series:
    """Metres from each point to the nearest site open on its day; null without coordinates or without an open site."""
    opened = sites["opened_on"].to_list()
    opening = sorted({d for d in opened if d is not None})
    position = {d: i + 1 for i, d in enumerate(opening)}
    rank = np.array([0 if d is None else position[d] for d in opened], dtype=int)  # site open once count >= rank
    coords = np.column_stack([T._floats(sites["x"]), T._floats(sites["y"])])
    xy = np.column_stack([T._floats(points["x"]), T._floats(points["y"])])
    count = np.array([bisect.bisect_right(opening, d) for d in days.to_list()], dtype=int)
    out = np.full(points.height, np.nan)
    ok = np.isfinite(xy).all(axis=1)
    for value in np.unique(count[ok]):  # one tree per set of open sites
        pick = np.flatnonzero(ok & (count == value))
        open_ = (rank <= value) & np.isfinite(coords).all(axis=1)
        if open_.any():
            out[pick] = cKDTree(coords[open_]).query(xy[pick], k=1)[0]
    return pl.Series("distance", out, dtype=pl.Float64, nan_to_null=True)


def pick_edition(days: pl.Series, editions: pl.DataFrame, dataset: str) -> pl.Series:
    """The edition with the latest publication day on or before each day; null before the first one."""
    published = editions.filter(pl.col("dataset") == dataset).select("published_on", "edition").sort("published_on")
    if published.height == 0:
        return pl.Series("edition", [None] * len(days), dtype=pl.String)
    asked = pl.DataFrame({"day": days.cast(pl.Date)}).with_row_index("_row").sort("day")
    found = asked.join_asof(published, left_on="day", right_on="published_on", strategy="backward")
    return found.sort("_row")["edition"].cast(pl.String).alias("edition")


def village_values(rows: pl.DataFrame, days: pl.Series, ctx: Context) -> pl.DataFrame:
    """Village figures as of each day. A row without a village, or whose village is not in that edition, takes its town's figures."""
    columns = {}
    for dataset, figures in VILLAGE_FIGURES.items():
        keyed = rows.select("county", "town", "village_code").with_columns(pick_edition(days, ctx.editions, dataset))
        village = (ctx.villages[dataset].select("edition", "village_code", *figures)
                   .unique(subset=["edition", "village_code"], keep="first", maintain_order=True)
                   .with_columns(pl.lit(True).alias("_village")))
        town = (ctx.towns[dataset].select("edition", "county", "town", *figures)
                .unique(subset=["edition", "county", "town"], keep="first", maintain_order=True))
        by_village = keyed.join(village, on=["edition", "village_code"], how="left", maintain_order="left")
        by_town = keyed.join(town, on=["edition", "county", "town"], how="left", maintain_order="left")
        found = by_village["_village"].fill_null(False)
        for figure in figures:
            pair = pl.DataFrame({"found": found, "village": by_village[figure].cast(pl.Float64),
                                 "town": by_town[figure].cast(pl.Float64)})
            columns[figure] = pair.select(pl.when("found").then("village").otherwise("town")).to_series().alias(figure)
    return pl.DataFrame([columns[name] for name in VILLAGE_NAMES])


def _zone_code(zone: str | None) -> int:
    if zone is None:
        return -1
    return 1 if zone in ("commercial", "mixed") else 2 if zone == "industrial" else 0


def zoning_shares(rows: pl.DataFrame, days: pl.Series, pool: pl.DataFrame) -> pl.DataFrame:
    """Commercial (and mixed) and industrial shares of the zoned public resales within RADIUS_M, and how many neighbours there are."""
    public = pool.filter((pl.col("kind") == "resale") & pl.col("x").is_not_null() & pl.col("y").is_not_null()
                         & pl.col("available_on").is_not_null())
    pool_xy = np.column_stack([T._floats(public["x"]), T._floats(public["y"])])
    pool_id = public["deal_id"].to_numpy()
    pool_open = public["available_on"].cast(pl.Int32).to_numpy()
    pool_zone = np.array([_zone_code(z) for z in public["zone_group"].to_list()], dtype=int)
    xy = np.column_stack([T._floats(rows["x"]), T._floats(rows["y"])])
    ids = rows["deal_id"].to_numpy()
    month = pl.Series([d.replace(day=1) for d in days.to_list()], dtype=pl.Date).cast(pl.Int32).to_numpy()
    located = np.isfinite(xy).all(axis=1)
    neighbors = np.full(rows.height, np.nan)
    commercial = np.full(rows.height, np.nan)
    industrial = np.full(rows.height, np.nan)
    for start in np.unique(month[located]):  # the public set only changes by month
        pick = np.flatnonzero(located & (month == start))
        open_ = pool_open < start
        if not open_.any():
            neighbors[pick] = 0
            continue
        tree = cKDTree(pool_xy[open_])
        zone, owner = pool_zone[open_], pool_id[open_]
        for row, hits in zip(pick, tree.query_ball_point(xy[pick], r=RADIUS_M)):
            hits = np.asarray(hits, dtype=np.intp)
            hits = hits[owner[hits] != ids[row]]  # never the deal itself
            zoned = zone[hits]
            zoned = zoned[zoned >= 0]
            neighbors[row] = hits.size
            if zoned.size:
                commercial[row] = np.mean(zoned == 1)
                industrial[row] = np.mean(zoned == 2)
    return pl.DataFrame([
        pl.Series("commercial_share", commercial, dtype=pl.Float64, nan_to_null=True),
        pl.Series("industrial_share", industrial, dtype=pl.Float64, nan_to_null=True),
        pl.Series("neighbors", neighbors, dtype=pl.Float64, nan_to_null=True).cast(pl.Int64),
    ])


def add_features(rows: pl.DataFrame, days: pl.Series, ctx: Context, pool: pl.DataFrame) -> pl.DataFrame:
    """The rows with every FEATURES column in order, then the neighbour count; each value is as of its day."""
    xy = rows.select("x", "y")
    rail = [nearest(xy, days, ctx.rail.filter(pl.col("group") == group)).alias(f"{group}_m")
            for group in ("metro", "tra", "hsr")]
    interchange = [nearest(xy, days, ctx.interchanges).alias("interchange_m")]
    return pl.concat([rows, pl.DataFrame(rail + interchange), village_values(rows, days, ctx),
                      zoning_shares(rows, days, pool)], how="horizontal")


# ---- context from the real files ----

def _by_edition(paths: list[Path], load) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Village and town tables of every edition, one file per edition: when two downloads hold one, the first by path is kept."""
    kept: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for path in sorted(paths):
        village, town = load(path)
        editions = town["edition"].unique().to_list()
        if len(editions) != 1:
            raise ValueError(f"{path.name} does not hold exactly one edition")
        kept.setdefault(editions[0], (village, town))
    if not kept:
        raise ValueError("no files for a village dataset")
    return (pl.concat([v for v, _ in kept.values()]), pl.concat([t for _, t in kept.values()]))


def _population(path: Path, boundary: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    frame = L.indicators(L.read_population(path))
    village = (L.with_codes(frame, boundary).filter(pl.col("village_code").is_not_null())
               .select("edition", "village_code", "mean_age", "dependency_ratio"))
    town = L.indicators(L.town_totals(frame)).select("edition", "county", "town", "mean_age", "dependency_ratio")
    return village, town


def _education(path: Path, boundary: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    frame = L.indicators(L.read_education(path))
    village = (L.with_codes(frame, boundary).filter(pl.col("village_code").is_not_null())
               .select("edition", "village_code", "college_share"))
    town = L.indicators(L.town_totals(frame)).select("edition", "county", "town", "college_share")
    return village, town


def _income(path: Path, boundary: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    year = re.search(r"([0-9]+)年度", path.name)
    if year is None:
        raise ValueError(f"{path.name} does not name its year")
    frame = L.read_income(path, year.group(1))
    coded = L.with_codes(frame.filter(pl.col("village").is_not_null()).with_columns(code=pl.lit(None, dtype=pl.String)),
                         boundary)
    village = (coded.filter(pl.col("village_code").is_not_null())
               .select("edition", "village_code", pl.col("median").alias("income_median")))
    town = L.income_towns(frame).select("edition", "county", "town", pl.col("median").alias("income_median"))
    return village, town


def load_context(data_root: Path, repo_root: Path) -> Context:
    """The context from the real files. data_root holds reference/ (the data directory); repo_root holds the seeds and research CSVs."""
    boundary = load_boundary(BOUNDARY).table
    demographics = data_root / "reference" / "demographics"
    population = _by_edition(list(demographics.glob("moi_population_*/*/1??12.csv")), lambda p: _population(p, boundary))
    education = _by_edition(list(demographics.glob("**/*各村里.csv")), lambda p: _education(p, boundary))
    income = _by_edition(list(demographics.glob("**/*年度.csv")), lambda p: _income(p, boundary))
    return Context(
        rail=L.rail_points(repo_root / "dbt/seeds/reference/rail_stations.csv",
                           repo_root / "dbt/seeds/reference/rail_segments.csv"),
        interchanges=L.interchanges(data_root / "reference/freeway_interchanges_motc/2026-12-22",
                                    repo_root / "research/freeway_interchanges_opened.csv"),
        editions=L.editions(repo_root / "research/location_sources.csv"),
        villages={"moi_population": population[0], "moi_education": education[0], "fia_income": income[0]},
        towns={"moi_population": population[1], "moi_education": education[1], "fia_income": income[1]},
    )


# ---- the comparison ----

def _columns(config: str) -> list[str]:
    if config == "base":
        return []
    if config == "all":
        return [name for group in FEATURES.values() for name in group]
    return list(FEATURES[config])


def evaluate(frame: pl.DataFrame, task: str, ctx: Context, configs: tuple[str, ...] = CONFIGS) -> pl.DataFrame:
    """Predicted prices in 萬元/坪 for the task's held-out deals, one column per configuration."""
    train, test, origin = FET.task_rows(frame, task)
    if train.filter(pl.col("deal_id").is_in(test["deal_id"].to_list())).height:
        raise ValueError("a deal is in both training and test")
    train = add_features(train, train["trade_date"], ctx, frame)
    test = add_features(test, pl.Series("day", [origin] * test.height, dtype=pl.Date), ctx, frame)
    model, usable, z = FET.learn(train)  # the served model's preparation, same arithmetic as T.fit
    test = T._known(test, model)
    kind_mean = np.array([model["kinds"][kind] for kind in test["kind"].to_list()], dtype=float)
    hidden = np.random.default_rng(0).random(usable.height) < T.FLOOR_HIDDEN  # the same rows T.fit hides
    rows = test.select("deal_id", "kind", "county", pl.concat_str(["county", "town"]).alias("place"),
                       pl.lit(origin, dtype=pl.Date).alias("origin"), pl.lit(task).alias("task"),
                       pl.col("price_wan_ping").alias("actual"), "neighbors")
    for config in configs:
        extra = _columns(config)
        X = np.column_stack([T._matrix(usable, model["towns"], model["own"], floors=True)]
                            + [T._floats(usable[c]) for c in extra])
        X[hidden, 12:14] = math.nan  # both floor columns, as in T.fit
        estimator = T.train(X, z, T.TREES)
        Xt = np.column_stack([T._matrix(test, model["towns"], model["own"], floors=True)]
                             + [T._floats(test[c]) for c in extra])
        predicted = T.evaluate_trees(T.export(estimator), Xt) + kind_mean
        rows = rows.with_columns(pl.Series(config, np.exp(predicted)))
    return rows


# ---- summary ----

def _block(part: pl.DataFrame, kind: str) -> dict:
    """Errors of one kind in one group of deals. Percentage error is the paired quantity; rent MAE is in 元/坪/月."""
    if part.height == 0:
        return {"n": 0, "configs": {}, "differences": {}}
    actual = part["actual"].to_numpy()
    scale = 10_000.0 if kind == "rent" else 1.0
    names = [name for name in CONFIGS if name in part.columns]
    percent, configs = {}, {}
    for name in names:
        gap = np.abs(part[name].to_numpy() - actual)
        percent[name] = gap / actual
        configs[name] = {"mape": float(percent[name].mean()), "mae": float(gap.mean() * scale)}
    places = part["place"].to_list()
    differences = {}
    for a, b in PAIRS:
        if a in percent and b in percent:
            diff = percent[a] - percent[b]
            low, high = T.paired_interval(diff, places)
            differences[f"{a}-{b}"] = {"mape": float(diff.mean()), "low": low, "high": high,
                                       "verdict": FET._verdict(low, high)}
    return {"n": part.height, "configs": configs, "differences": differences}


def _period(rows: pl.DataFrame) -> dict:
    out = {}
    for kind in T.KINDS:
        part = rows.filter(pl.col("kind") == kind)
        if part.height:
            out[kind] = _block(part, kind)
    return out


def _sparsity(windows: pl.DataFrame) -> dict:
    """Resales of the w* tasks by how many public resales lie within RADIUS_M of them."""
    homes = windows.filter((pl.col("kind") == "resale") & pl.col("neighbors").is_not_null())
    out = {}
    for low, high in SPARSITY:
        label = f"{low}+" if high is None else f"{low}-{high}"
        part = homes.filter(pl.col("neighbors") >= low) if high is None else homes.filter(pl.col("neighbors").is_between(low, high))
        out[label] = _block(part, "resale")
    return out


def summarise(rows: pl.DataFrame) -> dict:
    """Windows (the w* tasks by all, origin year and task), unseen protocols, and the sparsity split."""
    windows = rows.filter(pl.col("task").str.starts_with("w"))
    found = {"windows": {"all": _period(windows)}, "unseen": {}}
    for year in sorted(windows["origin"].dt.year().unique().to_list()):
        found["windows"][str(year)] = _period(windows.filter(pl.col("origin").dt.year() == year))
    for task in sorted(windows["task"].unique().to_list()):
        found["windows"][task] = _period(windows.filter(pl.col("task") == task))
    for protocol in ("spatial", "spatiotemporal"):
        part = rows.filter(pl.col("task").str.starts_with(f"{protocol}-"))
        if part.height:
            found["unseen"][protocol] = _period(part)
    found["sparsity"] = _sparsity(windows)
    return found


# ---- snapshot ----

def _share(flags: pl.Series) -> float | None:
    return float(flags.mean()) if flags.len() else None


def snapshot(as_of: date, output: Path) -> None:
    """Writes output/frame.parquet and manifest.json from a training build as of the day. Never replaces a frame."""
    if (output / "frame.parquet").exists():
        raise FileExistsError("frame.parquet already exists; snapshots are never replaced")
    from app.silver import load_training
    from scripts.build_silver import training_build
    from scripts.pin_valuation_data import raw_archives

    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    build = training_build(as_of, output_root=output / "silver")
    book, _uncleaned, points = load_training(build)
    frame = T.evaluation_frame(book, points, T.release_days(raw_archives()))
    located = pl.read_parquet(build / "fct_located_deals.parquet", columns=["deal_id", "village_code"])
    zones = pl.read_parquet(build / "fct_deals.parquet", columns=["deal_id", "zone_group"])
    found = (frame.join(located, on="deal_id", how="left", maintain_order="left")
             .join(zones, on="deal_id", how="left", maintain_order="left"))
    if found.height != frame.height:
        raise ValueError("row count changed when joining villages and zones")
    path = output / "frame.parquet"
    found.write_parquet(path)
    os.chmod(path, 0o600)
    placed = found.filter(pl.col("x").is_not_null())
    manifest = {
        "as_of": as_of.isoformat(), "git_commit": FET._git_commit(), "frame_sha256": FET._sha256(path),
        "rows": found.height, "located_rows": placed.height,
        "village_code_share_of_located": _share(placed["village_code"].is_not_null()),
        "kinds": {row["kind"]: {"rows": row["rows"], "zone_group_share": row["zone_share"]}
                  for row in found.group_by("kind").agg(
                      pl.len().alias("rows"), pl.col("zone_group").is_not_null().mean().alias("zone_share")).to_dicts()},
        "versions": {"scikit-learn": package_version("scikit-learn"), "polars": pl.__version__},
    }
    FET._write_private(output / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


# ---- run and report ----

def _run(data: Path, task: str) -> int:
    predictions = data / "predictions"
    target = predictions / f"{task}.parquet"
    if target.exists():
        return 0  # a finished task is kept, never recomputed
    threading.Thread(target=FET._watch_memory, daemon=True).start()
    frame = pl.read_parquet(data / "frame.parquet")
    rows = evaluate(frame, task, load_context(ROOT / "data", ROOT))
    predictions.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = predictions / f".{task}.parquet.tmp"
    rows.write_parquet(staging)
    os.chmod(staging, 0o600)
    os.replace(staging, target)
    return 0


def _report(data: Path, output: Path) -> int:
    if output.exists() or output.is_symlink():
        print("ERROR: output already exists", file=sys.stderr)
        return 1
    predictions = data / "predictions"
    missing = [task for task in FET.TASKS if not (predictions / f"{task}.parquet").is_file()]
    if missing:
        print(f"ERROR: {len(missing)} of {len(FET.TASKS)} tasks have no predictions: {', '.join(missing)}", file=sys.stderr)
        return 1
    result = summarise(pl.concat([pl.read_parquet(predictions / f"{task}.parquet") for task in FET.TASKS]))
    manifest = data / "manifest.json"
    if manifest.is_file():
        result["data"] = json.loads(manifest.read_text(encoding="utf-8"))
    FET._write_new(output, json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("snapshot", help="write frame.parquet and manifest.json from a training build")
    take.add_argument("--as-of", type=date.fromisoformat, required=True)
    take.add_argument("--output", type=Path, required=True, help="directory; an existing frame is never replaced")
    once = commands.add_parser("run", help="write the predictions of one task")
    once.add_argument("--data", type=Path, required=True)
    once.add_argument("--task", choices=FET.TASKS, required=True)
    report = commands.add_parser("report", help="write the summary JSON once every task has predictions")
    report.add_argument("--data", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True, help="new JSON file; an existing file is never replaced")
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            snapshot(args.as_of, args.output)
            return 0
        if args.command == "run":
            return _run(args.data, args.task)
        return _report(args.data, args.output)
    except FileExistsError:
        print("ERROR: output already exists", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
