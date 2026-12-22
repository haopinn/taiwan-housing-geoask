"""Village demographics, education and income, freeway interchanges and rail stations, as polars tables.

Every text column goes through the same cleaning (no BOM, no spaces, 臺 for 台), so one village reads the same
in every table. Read-only: no network, no file is written here.
"""
from __future__ import annotations

import io
from pathlib import Path

import polars as pl
import polars.selectors as cs

from scripts.pin_valuation_data import _TO_3826

CITY_TOWNS = ("新竹市", "嘉義市")  # these cities have no districts in the deal and income tables
OPEN_STATUSES = ("opened", "opened_before_2017")
COLLEGE = [f"edu_{group}_{sex}" for group in ("doctor_graduated", "doctor_ungraduated", "master_graduated",
                                              "master_ungraduated", "university_graduated") for sex in "mf"]
NEW_PAIRS = [(f"{a}歲-男", f"{a}歲-女") for a in range(100)] + [("100歲以上-男", "100歲以上-女")]
OLD_PAIRS = [(f"people_age_{a:03d}_m", f"people_age_{a:03d}_f") for a in range(100)] + [("people_age_100up_m", "people_age_100up_f")]


# ---- reading and cleaning ----

def _csv(path, encoding: str = "utf-8-sig") -> pl.DataFrame:
    """Every column as text; the BOM and spaces are removed from the header names."""
    text = Path(path).read_bytes().decode(encoding)
    frame = pl.read_csv(io.BytesIO(text.encode("utf-8")), infer_schema=False)
    return frame.rename({name: name.replace("\ufeff", "").strip() for name in frame.columns})


def _clean(expr: pl.Expr) -> pl.Expr:
    """A text column as the tables spell it: no BOM, no spaces, 臺 rather than 台."""
    return (expr.cast(pl.String).str.replace_all("\ufeff", "", literal=True).str.replace_all(r"\s", "")
            .str.replace_all("台", "臺", literal=True))


def _count(expr: pl.Expr) -> pl.Expr:
    return expr.str.strip_chars().cast(pl.Float64, strict=False).cast(pl.Int64)


def _date(expr: pl.Expr) -> pl.Expr:
    """ISO date text; an empty cell is null."""
    text = expr.str.strip_chars()
    return pl.when(text != "").then(text).otherwise(None).str.to_date("%Y-%m-%d")


def _place(column: str) -> list[pl.Expr]:
    """County (its first three characters) and town from a 縣市＋區 string."""
    text = _clean(pl.col(column))
    return [text.str.slice(0, 3).alias("county"), text.str.slice(3).alias("town")]


def _town_key() -> pl.Expr:
    """Cities without districts are one town, named after the city."""
    return pl.when(pl.col("county").is_in(CITY_TOWNS)).then(pl.col("county")).otherwise(pl.col("town")).alias("town")


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den != 0).then(num / den).otherwise(None)


# ---- village tables ----

def read_population(path) -> pl.DataFrame:
    """Counts of both sexes per village: people, young (0–14), working (15–64), old (65+), and age_sum (years × people)."""
    frame = _csv(path)
    if "統計年月" in frame.columns:
        edition, code, place, village, pairs = "統計年月", "區域別代碼", "區域別", "村里", NEW_PAIRS
    elif "statistic_yyymm" in frame.columns:
        edition, code, place, village, pairs = "statistic_yyymm", None, "site_id", "village", OLD_PAIRS
    else:
        raise ValueError("unknown population layout")
    ages = [_count(pl.col(men)) + _count(pl.col(women)) for men, women in pairs]  # one per single year; index 100 is 100+
    return frame.select(
        _clean(pl.col(edition)).alias("edition"),
        (_clean(pl.col(code)) if code else pl.lit(None, dtype=pl.String)).alias("code"),
        *_place(place),
        _clean(pl.col(village)).alias("village"),
        pl.sum_horizontal(ages).alias("people"),
        pl.sum_horizontal(ages[:15]).alias("young"),
        pl.sum_horizontal(ages[15:65]).alias("working"),
        pl.sum_horizontal(ages[65:]).alias("old"),
        pl.sum_horizontal([ages[a] * a for a in range(len(ages))]).alias("age_sum"),
    )


def read_education(path) -> pl.DataFrame:
    """Adults aged 15 and over, and those with a university degree or above (both sexes, finished or not)."""
    frame = _csv(path)
    frame = frame.filter(_clean(pl.col("statistic_yyy")).str.contains(r"^[0-9]+$"))  # line 2 repeats the header in Chinese
    code = _clean(pl.col("district_code")) if "district_code" in frame.columns else pl.lit(None, dtype=pl.String)
    return frame.select(
        _clean(pl.col("statistic_yyy")).alias("edition"),
        code.alias("code"),
        *_place("site_id"),
        _clean(pl.col("village")).alias("village"),
        _count(pl.col("edu_age_15up_total")).alias("adults"),
        pl.sum_horizontal([_count(pl.col(name)) for name in COLLEGE]).alias("college"),
    )


def read_income(path, edition: str) -> pl.DataFrame:
    """Taxable households and median income (千元) per village; the town total has a null village."""
    frame = _csv(path)
    first = frame.columns[0]  # 縣市別 or 鄉鎮市區
    return frame.select(
        pl.lit(edition, dtype=pl.String).alias("edition"),
        *_place(first),
        _clean(pl.col("村里")).alias("village"),
        _count(pl.col("納稅單位(戶)")).alias("households"),
        pl.col("中位數").str.strip_chars().cast(pl.Float64, strict=False).alias("median"),
    ).filter(pl.col("village") != "其他").with_columns(
        pl.when(pl.col("village") == "合計").then(pl.lit(None, dtype=pl.String)).otherwise(pl.col("village")).alias("village"))


def indicators(frame: pl.DataFrame) -> pl.DataFrame:
    """Adds mean_age, dependency_ratio and college_share wherever their columns exist; a zero denominator gives null."""
    have = set(frame.columns)
    made = []
    if {"age_sum", "people"} <= have:
        made.append(_ratio(pl.col("age_sum"), pl.col("people")).alias("mean_age"))
    if {"young", "old", "working"} <= have:
        made.append(_ratio(pl.col("young") + pl.col("old"), pl.col("working")).alias("dependency_ratio"))
    if {"college", "adults"} <= have:
        made.append(_ratio(pl.col("college"), pl.col("adults")).alias("college_share"))
    return frame.with_columns(made)


def town_totals(frame: pl.DataFrame) -> pl.DataFrame:
    """Sums every integer column by edition, county and town (the city itself for 新竹市 and 嘉義市)."""
    counts = frame.select(cs.integer()).columns
    return frame.with_columns(_town_key()).group_by("edition", "county", "town").agg(pl.col(counts).sum())


def income_towns(income: pl.DataFrame) -> pl.DataFrame:
    """Town totals of households and median; a city without districts is the household-weighted mean of its districts."""
    towns = income.filter(pl.col("village").is_null()).with_columns(_town_key())
    households = pl.col("households").sum()
    return towns.group_by("edition", "county", "town").agg(
        households.alias("households"),
        pl.when(households > 0).then((pl.col("median") * pl.col("households")).sum() / households)
        .otherwise(None).alias("median"),
    )


def with_codes(frame: pl.DataFrame, villages: pl.DataFrame) -> pl.DataFrame:
    """Adds village_code: the frame's own code when it is a boundary code, else the code of the same (county, town, name)."""
    names = villages.select("county", "town", pl.col("name").alias("village"), pl.col("village_code").alias("by_name"))
    if names.select("county", "town", "village").is_duplicated().any():
        raise ValueError("village names are not unique within their towns")
    joined = frame.join(names, on=["county", "town", "village"], how="left", maintain_order="left")
    if joined.height != frame.height:
        raise ValueError("row count changed when joining village names")
    known = villages["village_code"]
    return frame.with_columns(joined["by_name"].alias("_by_name")).with_columns(
        pl.when(pl.col("code").is_in(known)).then(pl.col("code")).otherwise(pl.col("_by_name")).alias("village_code")
    ).drop("_by_name")


# ---- freeway interchanges ----

def interchanges(folder, opened) -> pl.DataFrame:
    """Every interchange in the folder's Big5 CSVs, x and y in EPSG:3826; opened_on from the listed dates, null otherwise."""
    parts = []
    for path in sorted(Path(folder).glob("*.csv")):
        parts.append(_csv(path, "big5").select(
            pl.lit(path.stem).alias("freeway"),
            _clean(pl.col("設施名稱")).alias("name"),
            pl.col("位置座標X").str.strip_chars().cast(pl.Float64, strict=False).alias("lon"),
            pl.col("位置座標Y").str.strip_chars().cast(pl.Float64, strict=False).alias("lat"),
        ))
    if not parts:
        raise ValueError("no interchange files in the folder")
    found = pl.concat(parts)
    x, y = _TO_3826.transform(found["lon"].to_numpy(), found["lat"].to_numpy())
    found = found.with_columns(pl.Series("x", x, dtype=pl.Float64), pl.Series("y", y, dtype=pl.Float64))

    listed = _csv(opened).select(
        _clean(pl.col("freeway")).alias("freeway"),
        _clean(pl.col("name")).alias("name"),
        _date(pl.col("opened_on")).alias("opened_on"),
    )
    if listed["opened_on"].null_count() or listed.select("freeway", "name").is_duplicated().any():
        raise ValueError("each listed interchange needs one opened_on date")
    missing = listed.join(found.select("freeway", "name").unique(), on=["freeway", "name"], how="anti")
    if missing.height:
        raise ValueError(f"{missing.height} listed interchanges are not in the files")
    return found.join(listed, on=["freeway", "name"], how="left", maintain_order="left").select(
        "freeway", "name", "x", "y", "opened_on")


# ---- rail stations ----

def rail_points(stations, segments) -> pl.DataFrame:
    """Opened stations (and those open before 2017) with their segment's opening date; x, y in EPSG:3826."""
    segs = _csv(segments).select(
        _clean(pl.col("segment_id")).alias("segment_id"),
        pl.col("status").str.strip_chars().alias("status"),
        _date(pl.col("opened_on")).alias("opened_on"),
    )
    found = _csv(stations).select(
        _clean(pl.col("station_id")).alias("station_id"),
        pl.col("system").str.strip_chars().alias("system"),
        _clean(pl.col("segment_id")).alias("segment_id"),
        pl.col("x").str.strip_chars().cast(pl.Float64, strict=False).alias("x"),
        pl.col("y").str.strip_chars().cast(pl.Float64, strict=False).alias("y"),
    ).join(segs, on="segment_id", how="left", maintain_order="left")
    if found["status"].null_count():
        raise ValueError("a station has no segment")
    return found.filter(pl.col("status").is_in(OPEN_STATUSES)).with_columns(
        pl.when(pl.col("system") == "臺鐵").then(pl.lit("tra"))
        .when(pl.col("system") == "高鐵").then(pl.lit("hsr"))
        .otherwise(pl.lit("metro")).alias("group"),
        pl.when(pl.col("status") == "opened").then(pl.col("opened_on")).otherwise(None).alias("opened_on"),
    ).select("group", "station_id", "x", "y", "opened_on")


# ---- publication calendar ----

def editions(path) -> pl.DataFrame:
    """Each dataset edition with its publication day; a missing day or basis, or a day before the data's own, is an error."""
    found = _csv(path).select(
        _clean(pl.col("dataset")).alias("dataset"),
        _clean(pl.col("edition")).alias("edition"),
        _date(pl.col("reference_day")).alias("reference_day"),
        _date(pl.col("published_on")).alias("published_on"),
        pl.col("basis").str.strip_chars().alias("basis"),
    )
    bad = found.filter(
        pl.col("published_on").is_null() | pl.col("reference_day").is_null()
        | (pl.col("published_on") < pl.col("reference_day")) | pl.col("basis").is_null() | (pl.col("basis") == "")
    )
    if bad.height:
        raise ValueError(f"{bad.height} editions lack a publication day or basis, or were published before their data day")
    return found.select("dataset", "edition", "published_on", "basis")
