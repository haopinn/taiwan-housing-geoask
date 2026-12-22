"""The served Silver build (P2a): dbt products loaded once per build. CURRENT decides which build is served.

Every component reads the same build: the map, the village panel, the deal details, the pin overview and the chat.
The build ID is the revision they report.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import polars as pl

from app.analysis_query import DEAL_SCHEMA, EXCLUDED_SCHEMA, MEMBER_SCHEMA, POINT_SCHEMA, DealBook
from scripts.build_silver import OUTPUT_ROOT, current_build
from scripts.moa_villages import BuildError
from scripts.pin_valuation_data import _TO_3826

LOCATED_COLUMNS = ("deal_id", "release", "row_id", "longitude", "latitude", "village_code", "village_status",
                   "precision")
TRAINING_SCHEMA = {**DEAL_SCHEMA, "floor": pl.Int64, "total_floors": pl.Int64}


@dataclass(frozen=True)
class Silver:
    build_id: str
    as_of: date
    book: DealBook
    points: pl.DataFrame    # deal_id, x, y (EPSG:3826): the point of each located deal
    located: pl.DataFrame   # located deals with their deal columns, WGS84 and EPSG:3826 coordinates
    sales: dict[str, Path]  # release -> sales main.parquet, for deal details
    mains: list[Path]       # sales release files, for the regional chart years
    rents: list[Path]
    checked_epoch: float | None


def load_silver(build_dir: Path, members: bool = True) -> Silver:
    """Read one passed build. Coordinates are projected here, once, with the transformer the Python path used.

    members=False leaves the release occurrences out: the served queries take each deal's point from the build.
    """
    manifest = json.loads((build_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "passed":
        raise BuildError("the Silver build did not pass")
    deals = pl.read_parquet(build_dir / "fct_deals.parquet", columns=list(DEAL_SCHEMA)).cast(DEAL_SCHEMA)
    members = (pl.read_parquet(build_dir / "fct_deal_members.parquet").cast(MEMBER_SCHEMA) if members
               else pl.DataFrame(schema=MEMBER_SCHEMA))
    excluded = pl.read_parquet(build_dir / "fct_deal_exclusions.parquet").cast(EXCLUDED_SCHEMA)
    located = pl.read_parquet(build_dir / "fct_located_deals.parquet", columns=list(LOCATED_COLUMNS))
    xs, ys = _TO_3826.transform(located["longitude"].to_numpy(), located["latitude"].to_numpy())
    located = located.with_columns(pl.Series("x", xs, dtype=pl.Float64), pl.Series("y", ys, dtype=pl.Float64))
    points = located.select("deal_id", "x", "y")
    located = located.join(deals.select("deal_id", "county", "town", "kind", "trade_date", "price_wan_ping"),
                           on="deal_id")
    inputs = pl.read_parquet(build_dir / "inputs.parquet")
    paths = {market: [Path(p) for p in inputs.filter(pl.col("market") == market)["path"]]
             for market in ("sales", "rent")}
    archives = manifest["archives"]
    book = DealBook(deals=deals, members=members, excluded=excluded, releases=archives["releases"],
                    captured_on=date.fromisoformat(archives["captured_on"]) if archives["captured_on"] else None)
    return Silver(build_id=manifest["build_id"], as_of=date.fromisoformat(manifest["as_of"]), book=book,
                  points=points, located=located, sales={p.parent.name: p for p in paths["sales"]},
                  mains=paths["sales"], rents=paths["rent"], checked_epoch=manifest.get("points_checked_epoch"))


def load_training(build_dir: Path) -> tuple[DealBook, DealBook, pl.DataFrame]:
    """(book, uncleaned book, every point projected) of a training build, for the evaluation frames.

    Both books carry the floors on top of DEAL_SCHEMA; the served book does not.
    """
    silver = load_silver(build_dir)
    deals = pl.read_parquet(build_dir / "fct_deals.parquet", columns=list(TRAINING_SCHEMA)).cast(TRAINING_SCHEMA)
    book = replace(silver.book, deals=deals)
    uncleaned = DealBook(
        deals=pl.read_parquet(build_dir / "fct_deals_uncleaned.parquet", columns=list(TRAINING_SCHEMA))
        .cast(TRAINING_SCHEMA),
        members=pl.read_parquet(build_dir / "fct_deal_members_uncleaned.parquet").cast(MEMBER_SCHEMA),
        excluded=pl.DataFrame(schema=EXCLUDED_SCHEMA), releases=silver.book.releases,
        captured_on=silver.book.captured_on)
    points = pl.read_parquet(build_dir / "fct_points.parquet", columns=["release", "row_id", "longitude", "latitude"])
    xs, ys = _TO_3826.transform(points["longitude"].to_numpy(), points["latitude"].to_numpy())
    points = points.with_columns(pl.Series("x", xs, dtype=pl.Float64), pl.Series("y", ys, dtype=pl.Float64))
    return book, uncleaned, points.select(list(POINT_SCHEMA)).cast(POINT_SCHEMA)


class SilverSource:
    """Serve the build CURRENT names. Each read is a stat-sized file read; a moved CURRENT reloads once, under a lock."""

    def __init__(self, root: Path = OUTPUT_ROOT):
        self._root = root
        self._lock = threading.Lock()
        self._silver: Silver | None = None

    def current(self) -> Silver:
        build = current_build(self._root)
        if build is None:
            raise BuildError("no Silver build yet; run python -m scripts.build_silver")
        with self._lock:
            if self._silver is None or self._silver.build_id != build.name:
                self._silver = None  # let the old build go before the new one is read
                self._silver = load_silver(build, members=False)
            return self._silver
