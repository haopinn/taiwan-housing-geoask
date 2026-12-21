"""Floor and Extra Trees backtest: does a floor lower MAPE, and is Extra Trees better than the served model?

CLI: python -m research.floor_extra_trees snapshot --as-of DATE --output DIR
     python -m research.floor_extra_trees run --data DIR --task TASK
     python -m research.floor_extra_trees report --data DIR --output NEW_JSON
Every configuration scores the same held-out deals. Nothing is published here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from datetime import date, timedelta
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np
import polars as pl

from scripts import tree_model as T

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ("prod", "prod_floor", "extra_trees", "extra_trees_floor", "larger", "larger_floor")
TASKS = ("w0", "w1", "w2", "w3", *(f"spatial-{k}" for k in range(5)), *(f"spatiotemporal-{k}" for k in range(5)))
PAIRS = (("prod_floor", "prod"), ("extra_trees", "prod"), ("extra_trees_floor", "prod"), ("extra_trees_floor", "extra_trees"),
         ("extra_trees_floor", "prod_floor"), ("larger", "prod"), ("larger_floor", "prod"), ("larger_floor", "larger"),
         ("extra_trees_floor", "larger_floor"))
LARGER_TREES = 400
LARGER_LEAVES = 255
LARGER_MIN_LEAF = 20
FOREST_TREES = 100
FOREST_BATCH = 10
FOREST_MIN_LEAF = 3
JOBS = 8
MAX_RSS_GIB = 3.0

DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
NUMBER = re.compile(r"[0-9]+|[零一二三四五六七八九十]+")
RAW_COLUMNS = {"sales": ("resale", "移轉層次"), "presale": ("presale", "移轉層次"), "rent": ("rent", "租賃層次")}


# ---- floors from the registry's text ----

def _numeral(token: str) -> int | None:
    """A Chinese numeral from 零 to 九十九, e.g. 十一 or 二十; None for anything else."""
    if "十" not in token:
        return DIGITS.get(token) if len(token) == 1 else None
    head, _, tail = token.partition("十")
    if len(head) > 1 or len(tail) > 1 or (head and head not in DIGITS) or (tail and tail not in DIGITS):
        return None
    return (DIGITS[head] if head else 1) * 10 + (DIGITS[tail] if tail else 0)


def _value(token: str) -> int | None:
    return int(token) if token[0] in "0123456789" else _numeral(token)


def parse_floor(text: str | None) -> int | None:
    """The lowest above-ground floor named in the text; -1 for a basement only; None when there is no floor."""
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text).strip()
    found = []
    for match in NUMBER.finditer(text):
        if text[:match.start()].endswith("地下"):  # 地下一層 is a basement, not a floor
            continue
        value = _value(match.group())
        if value:  # zero is not a floor
            found.append(value)
    if found:
        return min(found)
    return -1 if "地下" in text else None


def parse_total(text: str | None) -> int | None:
    """The number of floors of the building: digits, or a Chinese numeral followed by 層."""
    if text is None:
        return None
    text = unicodedata.normalize("NFKC", text).strip()
    if re.fullmatch(r"[0-9]+", text):
        value = int(text)
    else:
        match = re.fullmatch(r"([零一二三四五六七八九十]+)層", text)
        value = _numeral(match.group(1)) if match else None
    return value if value else None


# ---- joining floors to the deals ----

def _attach(frame: pl.DataFrame, members: pl.DataFrame, raw: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """The frame with floor and total_floors, and how many floors were dropped for exceeding the total."""
    first = (members.select("deal_id", "release", "row_id").sort(["release", "row_id"])
             .unique(subset="deal_id", keep="first", maintain_order=True))
    floors = {text: parse_floor(text) for text in raw["floor_text"].unique().to_list()}  # each distinct text once
    totals = {text: parse_total(text) for text in raw["total_text"].unique().to_list()}
    parsed = raw.with_columns(
        floor=pl.Series([floors[text] for text in raw["floor_text"].to_list()], dtype=pl.Int64),
        total=pl.Series([totals[text] for text in raw["total_text"].to_list()], dtype=pl.Int64),
    ).select("kind", "release", "row_id", "floor", "total")
    keyed = frame.select("deal_id", "kind").join(first, on="deal_id", how="left", maintain_order="left")
    keyed = keyed.join(parsed, on=["kind", "release", "row_id"], how="left", maintain_order="left")
    if keyed.height != frame.height:
        raise ValueError("row count changed when joining floors")
    dropped = int(keyed.select((pl.col("floor") > pl.col("total")).fill_null(False).sum()).item())
    found = frame.with_columns(
        keyed.select(pl.when(pl.col("floor") > pl.col("total")).then(pl.lit(None, dtype=pl.Int64))
                     .otherwise(pl.col("floor")).cast(pl.Int64).alias("floor")).to_series(),
        keyed["total"].cast(pl.Int64).alias("total_floors"),
    )
    return found, dropped


def attach_floors(frame: pl.DataFrame, members: pl.DataFrame, raw: pl.DataFrame) -> pl.DataFrame:
    """Adds floor and total_floors (Int64, last two columns) to each deal, from its first member's raw row."""
    return _attach(frame, members, raw)[0]


# ---- design matrices and learners ----

def design(rows: pl.DataFrame, model: dict, floors: bool) -> np.ndarray:
    """The served twelve columns, plus floor and total_floors (NaN when null) when floors is set."""
    X = T._matrix(rows, model["towns"], model["own"])
    if not floors:
        return X
    return np.column_stack([X, T._floats(rows["floor"]), T._floats(rows["total_floors"])])


def learn(train: pl.DataFrame) -> tuple[dict, pl.DataFrame, np.ndarray]:
    """The served model's preparation without training: (model, usable rows, centred log price). Same arithmetic as T.fit."""
    usable = train.filter(pl.col("price_wan_ping").is_not_null() & (pl.col("price_wan_ping") > 0)
                          & pl.col("area_ping").is_not_null() & (pl.col("area_ping") > 0)
                          & pl.col("rooms").is_not_null() & pl.col("trade_date").is_not_null()
                          & pl.col("kind").is_in(T.KINDS))
    log_price = np.log(usable["price_wan_ping"].to_numpy())
    kind = usable["kind"].to_numpy()
    means = {k: float(log_price[kind == k].mean()) for k in T.KINDS if (kind == k).any()}
    center = np.zeros(len(log_price))
    for k, mean in means.items():
        center[kind == k] = mean
    data = usable.select(pl.concat_str(["county", "town"]).alias("key"), "kind").with_columns(
        z=pl.Series(log_price - center))
    towns = T._levels(data.filter(pl.col("kind") == "resale"))
    own = {k: T._levels(data.filter(pl.col("kind") == k)) for k in sorted(means)}
    return {"kinds": dict(sorted(means.items())), "towns": towns, "own": own}, usable, data["z"].to_numpy()


def predict(config: str, X: np.ndarray, z: np.ndarray, Xt: np.ndarray) -> np.ndarray:
    """Centred log prices for Xt. The name picks the learner; the _floor suffix only changes the columns of X."""
    if config.startswith("prod"):
        return np.asarray(T.train(X, z, T.ONLINE_TREES, T.ONLINE_LEAVES, T.ONLINE_MIN_LEAF).predict(Xt), dtype=float)
    if config.startswith("larger"):
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(max_iter=LARGER_TREES, learning_rate=0.08, max_leaf_nodes=LARGER_LEAVES,
                                              min_samples_leaf=LARGER_MIN_LEAF, early_stopping=False, random_state=0)
        return np.asarray(model.fit(X, z).predict(Xt), dtype=float)
    if config.startswith("extra_trees"):
        from sklearn.ensemble import ExtraTreesRegressor

        X32, Xt32 = X.astype(np.float32), Xt.astype(np.float32)
        total = np.zeros(len(Xt))
        batches = FOREST_TREES // FOREST_BATCH
        for batch in range(batches):
            forest = ExtraTreesRegressor(n_estimators=FOREST_BATCH, min_samples_leaf=FOREST_MIN_LEAF, n_jobs=JOBS,
                                         random_state=batch)
            total += forest.fit(X32, z).predict(Xt32)
            del forest  # one batch at a time keeps the peak memory down
        return total / batches
    raise ValueError(f"unknown configuration {config}")


# ---- tasks and evaluation ----

def task_rows(frame: pl.DataFrame, task: str) -> tuple[pl.DataFrame, pl.DataFrame, date]:
    """(training rows, held-out rows, origin) of one task."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task}")
    if task.startswith("w"):
        origin, end = T.WINDOWS[int(task[1:])]
        fit_rows, test = T.split(frame, origin, end)
        train = T.fence(fit_rows, fit_rows)
        return train, T.fence(test, train), origin
    protocol, _, square = task.rpartition("-")
    origin, end = T.WINDOWS[2]
    fit_rows, test = T.split(frame, origin, end)
    clean = T.fence(fit_rows, fit_rows)
    model, _usable, _z = learn(clean)
    base = T._known(T.fence(test, clean), model).filter(pl.col("kind") == "resale")
    located = frame.filter(pl.col("x").is_not_null())
    if protocol == "spatial":
        pool = located.filter(pl.col("trade_date") <= end)
    else:
        pool = located.filter(pl.col("available_on") <= origin - timedelta(days=T.CAL_DAYS))
    for index, (train, held) in enumerate(T.block_folds(pool, base)):
        if index == int(square):
            return T.fence(train, train), held, origin
    raise ValueError(f"no square {square}")


def evaluate(frame: pl.DataFrame, task: str, configs: tuple[str, ...] = CONFIGS) -> pl.DataFrame:
    """Predicted prices in 萬元/坪 for the task's held-out deals, one column per configuration."""
    train, test, origin = task_rows(frame, task)
    model, usable, z = learn(train)
    test = T._known(test, model)
    if train.filter(pl.col("deal_id").is_in(test["deal_id"].to_list())).height:
        raise ValueError("a deal is in both training and test")
    if task.startswith(("w", "spatiotemporal")):
        cut = origin - timedelta(days=T.CAL_DAYS)
        if train.filter(pl.col("available_on") > cut).height:
            raise ValueError("a training row was public after the cut")
    rows = test.select("deal_id", "kind", "county",
                       pl.concat_str(["county", "town"]).alias("place"),
                       pl.lit(origin, dtype=pl.Date).alias("origin"),
                       pl.lit(task).alias("task"),
                       pl.col("price_wan_ping").alias("actual"))
    kind_mean = np.array([model["kinds"][kind] for kind in test["kind"].to_list()], dtype=float)
    designs: dict[bool, tuple[np.ndarray, np.ndarray]] = {}
    for config in configs:
        floors = config.endswith("_floor")
        if floors not in designs:
            designs[floors] = (design(usable, model, floors), design(test, model, floors))
        X, Xt = designs[floors]
        rows = rows.with_columns(pl.Series(config, np.exp(predict(config, X, z, Xt) + kind_mean)))
    return rows


# ---- summary ----

def _verdict(low: float, high: float) -> str:
    return "better" if high < 0 else "worse" if low > 0 else "unclear"


def _block(part: pl.DataFrame, kind: str) -> dict:
    """Errors of one kind in one period. Percentage error is the paired quantity; rent MAE is in 元/坪/月."""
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
                                       "verdict": _verdict(low, high)}
    return {"n": part.height, "configs": configs, "differences": differences}


def _period(rows: pl.DataFrame) -> dict:
    out = {}
    for kind in T.KINDS:
        part = rows.filter(pl.col("kind") == kind)
        if part.height:
            out[kind] = _block(part, kind)
    return out


def summarise(rows: pl.DataFrame) -> dict:
    """Windows (the w* tasks by all, origin year and task) and unseen protocols (spatial, spatiotemporal)."""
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
    return found


# ---- snapshot ----

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_private(path: Path, text: str) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
        handle.write(text)


def _write_new(path: Path, text: str) -> None:
    """Create path without replacing anything: os.link fails if another writer got there first."""
    fd, staging = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.link(staging, path)
    finally:
        os.unlink(staging)


def _raw_floor_texts(build: Path) -> pl.DataFrame:
    """Raw floor and total texts of every release file in the build, keyed by kind, release and row."""
    parts = []
    for market, path in pl.read_parquet(build / "inputs.parquet").select("market", "path").iter_rows():
        kind, floor_column = RAW_COLUMNS[market]
        columns = ["source_release_id", "source_row_id", floor_column, "總樓層數"]
        parts.append(pl.read_parquet(path, columns=columns).select(
            pl.lit(kind).alias("kind"), pl.col("source_release_id").cast(pl.String).alias("release"),
            pl.col("source_row_id").cast(pl.String).fill_null("None").alias("row_id"),
            pl.col(floor_column).cast(pl.String).alias("floor_text"), pl.col("總樓層數").cast(pl.String).alias("total_text")))
    return pl.concat(parts)


def _git_commit() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    return done.stdout.strip() or None if done.returncode == 0 else None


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
    found, dropped = _attach(frame, book.members, _raw_floor_texts(build))
    path = output / "frame.parquet"
    found.write_parquet(path)
    os.chmod(path, 0o600)
    summary = found.group_by("kind").agg(
        pl.len().alias("rows"), pl.col("floor").is_not_null().mean().alias("floor_share"),
        pl.col("total_floors").is_not_null().mean().alias("total_floors_share")).sort("kind").to_dicts()
    manifest = {
        "as_of": as_of.isoformat(), "git_commit": _git_commit(), "frame_sha256": _sha256(path), "rows": found.height,
        "kinds": {row["kind"]: {"rows": row["rows"], "floor_share": row["floor_share"],
                                "total_floors_share": row["total_floors_share"]} for row in summary},
        "floors_dropped_over_total": dropped,
        "versions": {"scikit-learn": package_version("scikit-learn"), "polars": pl.__version__},
    }
    _write_private(output / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


# ---- run and report ----

def _watch_memory() -> None:
    """Ends the process when resident memory passes MAX_RSS_GIB; a daemon thread, so it never keeps a run alive."""
    limit = MAX_RSS_GIB * 2**30
    page = os.sysconf("SC_PAGE_SIZE")
    while True:
        with open("/proc/self/statm", encoding="ascii") as handle:
            resident = int(handle.read().split()[1]) * page
        if resident > limit:
            print("ERROR: resident memory above the limit; stopped", file=sys.stderr)
            os._exit(3)
        time.sleep(0.5)


def _run(data: Path, task: str) -> int:
    predictions = data / "predictions"
    target = predictions / f"{task}.parquet"
    if target.exists():
        return 0  # a finished task is kept, never recomputed
    threading.Thread(target=_watch_memory, daemon=True).start()
    frame = pl.read_parquet(data / "frame.parquet")
    rows = evaluate(frame, task)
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
    missing = [task for task in TASKS if not (predictions / f"{task}.parquet").is_file()]
    if missing:
        print(f"ERROR: {len(missing)} of {len(TASKS)} tasks have no predictions: {', '.join(missing)}", file=sys.stderr)
        return 1
    result = summarise(pl.concat([pl.read_parquet(predictions / f"{task}.parquet") for task in TASKS]))
    manifest = data / "manifest.json"
    if manifest.is_file():
        result["data"] = json.loads(manifest.read_text(encoding="utf-8"))
    _write_new(output, json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    take = commands.add_parser("snapshot", help="write frame.parquet and manifest.json from a training build")
    take.add_argument("--as-of", type=date.fromisoformat, required=True)
    take.add_argument("--output", type=Path, required=True, help="directory; an existing frame is never replaced")
    once = commands.add_parser("run", help="write the predictions of one task")
    once.add_argument("--data", type=Path, required=True)
    once.add_argument("--task", choices=TASKS, required=True)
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
