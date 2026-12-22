"""Deterministic resale analytics around a pin anywhere on the main island of Taiwan.

Numbers come only from SQL run in an in-memory DuckDB over Polars frames. No model calls, no printing.
Every result carries the SQL and parameters that produced it, so the displayed numbers can be reproduced.
"""
from __future__ import annotations

import calendar
import hashlib
import json
import math
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime
from time import perf_counter
from typing import Any

import duckdb
import polars as pl

from app.pin_overview import HISTORY_START, RADIUS_M, overview
from scripts.hedonic_model import TREE_KIND, predict_log
from scripts.moa_villages import Boundary
from scripts.pin_mlflow import record_pin
from scripts.tree_model import predict_log as predict_tree_log
from scripts.pin_valuation_data import BUILDING_TYPES, TAIPEI, _TO_3826

TYPES = {**BUILDING_TYPES, "公寓(5樓含以下無電梯)": "apartment"}
MIN_MEDIAN_N = 5
MIN_SAMPLE_N = 20
PUBLIC_GROUPS = 20  # most points per colour in a public scatter
GROUPED_NOTE = f"每點為至少 {MIN_MEDIAN_N} 筆成交的中位數"
# 實價登錄 files every deal in these cities under the city name instead of the district.
CITIES_WITHOUT_DISTRICTS = ("新竹市", "嘉義市")
FRACTIONS = [round(i / 50, 2) for i in range(51)]  # 0.0, 0.02, ..., 1.0
KIND_ANALYSES = {"rent": ("summary", "estimate", "chart"), "presale": ("estimate", "chart"), "rent_reported": ("chart",)}  # resale offers every analysis
TREE_SCHEMA = {"county": pl.String, "town": pl.String, "building_type": pl.String, "kind": pl.String,
               "trade_date": pl.Date, "area_ping": pl.Float64, "rooms": pl.Int64, "age_years": pl.Float64,
               "x": pl.Float64, "y": pl.Float64, "floor": pl.Int64, "total_floors": pl.Int64}

DEAL_SCHEMA = {
    "deal_id": pl.Int64, "county": pl.String, "town": pl.String, "building_type": pl.String,
    "trade_date": pl.Date, "total_wan": pl.Float64, "price_wan_ping": pl.Float64,
    "area_ping": pl.Float64, "rooms": pl.Int64, "age_years": pl.Float64, "kind": pl.String,
}
MEMBER_SCHEMA = {"deal_id": pl.Int64, "release": pl.String, "row_id": pl.String}
EXCLUDED_SCHEMA = {"kind": pl.String, "county": pl.String, "town": pl.String, "building_type": pl.String,
                   "trade_date": pl.Date, "reason": pl.String}
POINT_SCHEMA = {"release": pl.String, "row_id": pl.String, "x": pl.Float64, "y": pl.Float64}


@dataclass(frozen=True)
class DealBook:
    deals: pl.DataFrame    # deal_id, county, town, building_type, trade_date, total_wan, price_wan_ping, area_ping, rooms, age_years, kind
    members: pl.DataFrame  # deal_id, release, row_id: every release occurrence of the deal
    excluded: pl.DataFrame  # kind, county, town, building_type, trade_date, reason: special or price_range records that are not deals
    releases: int          # number of input releases
    captured_on: date | None  # latest archive capture date


def locate_pin(boundary: Boundary, longitude: float, latitude: float) -> dict | None:
    [(village, status)] = boundary.assigner.assign_pairs([(longitude, latitude)])
    if status != "assigned" or village is None:
        return None
    match = boundary.table.filter(pl.col("village_code") == village)
    if match.height == 0:
        return None
    county, town = match.select("county", "town").row(0)
    if county in CITIES_WITHOUT_DISTRICTS:
        town = county
    x, y = _TO_3826.transform(longitude, latitude)
    return {"x": float(x), "y": float(y), "county": county, "town": town}


def open_connection(book: DealBook, points: pl.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.register("deals", book.deals)
    con.register("members", book.members)
    con.register("excluded", book.excluded)
    con.register("points", points)
    if "deal_id" in points.columns:  # the Silver build already chose each deal's point (fct_located_deals)
        con.execute("CREATE VIEW located_deals AS SELECT d.*, p.x, p.y FROM deals AS d "
                    "LEFT JOIN points AS p ON p.deal_id = d.deal_id")
        return con
    # A deal can have several release occurrences; only the first positioned one supplies its point.
    con.execute("""
        CREATE VIEW located_deals AS
        SELECT d.*, f.x, f.y
        FROM deals AS d
        LEFT JOIN (
            SELECT deal_id, x, y
            FROM (
                SELECT m.deal_id, p.x, p.y,
                       row_number() OVER (PARTITION BY m.deal_id ORDER BY m.release, m.row_id) AS rank_in_deal
                FROM members AS m
                JOIN points AS p ON p.release = m.release AND p.row_id = m.row_id
            )
            WHERE rank_in_deal = 1
        ) AS f ON f.deal_id = d.deal_id
    """)
    return con


OVERVIEW = """SELECT trade_date, price_wan_ping, x, y, kind
FROM located_deals
WHERE x IS NOT NULL
  AND kind IN ('resale', 'presale')
  AND power(x - $px, 2) + power(y - $py, 2) <= power($radius_m, 2)
  AND trade_date BETWEEN $start AND $end
ORDER BY deal_id"""

# Both scopes in one CTE. Nearby ignores district; district includes deals without a point.
# `kind` is the market being analysed (resale, presale or rent); `scoped` keeps only that kind, `all_scoped` keeps all.
# Rents are stored per month in 萬元/坪 like sales; all_scoped scales them to 元/坪/月 and 元/月.
SCOPED = """WITH all_scoped AS (
    SELECT 'nearby' AS scope, deal_id, building_type, trade_date, total_wan * CASE WHEN kind IN ('rent', 'rent_reported') THEN 10000 ELSE 1 END AS total_wan, price_wan_ping * CASE WHEN kind IN ('rent', 'rent_reported') THEN 10000 ELSE 1 END AS price_wan_ping, age_years, area_ping, TRUE AS located, kind
    FROM located_deals
    WHERE x IS NOT NULL
      AND power(x - $px, 2) + power(y - $py, 2) <= power($radius_m, 2)
      AND trade_date BETWEEN CAST($start AS DATE) AND CAST($end AS DATE)
      AND ($kind = 'rent_reported' OR list_contains($types, building_type))
    UNION ALL
    SELECT 'district', deal_id, building_type, trade_date, total_wan * CASE WHEN kind IN ('rent', 'rent_reported') THEN 10000 ELSE 1 END, price_wan_ping * CASE WHEN kind IN ('rent', 'rent_reported') THEN 10000 ELSE 1 END, age_years, area_ping, x IS NOT NULL, kind
    FROM located_deals
    WHERE county = $county AND town = $town
      AND trade_date BETWEEN CAST($start AS DATE) AND CAST($end AS DATE)
      AND ($kind = 'rent_reported' OR list_contains($types, building_type))
), scoped AS (
    SELECT * FROM all_scoped WHERE kind = $kind OR ($kind = 'rent_reported' AND kind = 'rent')
)"""

SUMMARY = f"""SELECT s.scope,
    count(k.scope) AS n,
    count(k.scope) FILTER (WHERE k.located) AS located,
    CASE WHEN count(k.scope) >= {MIN_MEDIAN_N} THEN round(quantile_cont(k.price_wan_ping, 0.25), 1) END AS p25,
    CASE WHEN count(k.scope) >= {MIN_MEDIAN_N} THEN round(quantile_cont(k.price_wan_ping, 0.5), 1) END AS median,
    CASE WHEN count(k.scope) >= {MIN_MEDIAN_N} THEN round(quantile_cont(k.price_wan_ping, 0.75), 1) END AS p75,
    CASE WHEN count(k.scope) >= {MIN_MEDIAN_N} THEN round(quantile_cont(k.total_wan, 0.25), 1) END AS total_p25,
    CASE WHEN count(k.scope) >= {MIN_MEDIAN_N} THEN round(quantile_cont(k.total_wan, 0.5), 1) END AS total_median,
    CASE WHEN count(k.scope) >= {MIN_MEDIAN_N} THEN round(quantile_cont(k.total_wan, 0.75), 1) END AS total_p75,
    max(k.trade_date) AS latest_trade_date
FROM (VALUES ('nearby'), ('district')) AS s(scope)
LEFT JOIN scoped AS k ON k.scope = s.scope
GROUP BY s.scope"""

TREND = f"""SELECT scope,
    CAST(year(trade_date) AS VARCHAR) || '-Q' || CAST(quarter(trade_date) AS VARCHAR) AS label,
    count(*) AS n,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.5), 1) END AS median
FROM scoped
GROUP BY scope, label"""

TREND_PRESALE = f"""SELECT
    CAST(year(trade_date) AS VARCHAR) || '-Q' || CAST(quarter(trade_date) AS VARCHAR) AS label,
    count(*) AS n,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.5), 1) END AS median
FROM all_scoped
WHERE scope = 'district' AND kind = 'presale'
GROUP BY label"""

# One row per scope. missing_age and excluded are the same for both rows: existing district homes without a
# completion date, and left-out records in the district for this kind.
PRESALE = f"""SELECT s.scope,
    count(k.scope) AS n,
    CASE WHEN count(k.scope) >= {MIN_MEDIAN_N} THEN round(quantile_cont(k.price_wan_ping, 0.5), 1) END AS median,
    (SELECT count(*) FROM scoped WHERE scope = 'district' AND age_years IS NULL) AS missing_age,
    (SELECT count(*) FROM excluded
     WHERE county = $county AND town = $town AND kind = $kind
       AND trade_date BETWEEN CAST($start AS DATE) AND CAST($end AS DATE)
       AND list_contains($types, building_type)) AS excluded
FROM (VALUES ('nearby'), ('district')) AS s(scope)
LEFT JOIN all_scoped AS k ON k.scope = s.scope AND k.kind = 'presale'
GROUP BY s.scope"""

BUDGET = f"""SELECT scope, count(*) AS n,
    CASE WHEN count(*) >= {MIN_MEDIAN_N}
         THEN round(avg(CASE WHEN total_wan <= $budget_wan THEN 1.0 ELSE 0.0 END), 3) END AS share,
    quantile_cont(total_wan, [{", ".join(repr(f) for f in FRACTIONS)}]) AS quantiles
FROM scoped
GROUP BY scope"""


TYPE_ORDER = ("apartment", "midrise", "highrise")
TYPE_LABELS = {"apartment": "公寓", "midrise": "華廈", "highrise": "住宅大樓"}
NEW_BUILD_MONTHS = 24  # fixed window for new_build, whatever the query says
NEW_BUILD_SPLIT_MONTHS = 12  # previous = [start, today - 12 months), recent = [today - 12 months, today]

BY_TYPE = f"""SELECT scope, building_type, count(*) AS n,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.1), 1) END AS p10,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.25), 1) END AS p25,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.5), 1) END AS median,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.75), 1) END AS p75,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.9), 1) END AS p90
FROM scoped
GROUP BY scope, building_type"""

# 500-wide half-open bins; everything from 5000 up goes into bin 10 (the open last bin).
TOTAL_HIST = """SELECT scope, least(CAST(floor(total_wan / 500) AS BIGINT), 10) AS bin, count(*) AS n
FROM scoped
GROUP BY scope, bin"""

# Both sides use only deals with a point (`located`). Geocoding progress differs by year, so comparing
# located deals with unlocated ones would compare different periods.
VS_COLUMNS = f"""count(*) FILTER (WHERE scope = 'nearby') AS nearby_n,
    count(*) FILTER (WHERE scope = 'district') AS district_n,
    CASE WHEN count(*) FILTER (WHERE scope = 'nearby') >= {MIN_MEDIAN_N}
         THEN round(quantile_cont(price_wan_ping, 0.5) FILTER (WHERE scope = 'nearby'), 1) END AS nearby_median,
    CASE WHEN count(*) FILTER (WHERE scope = 'district') >= {MIN_MEDIAN_N}
         THEN round(quantile_cont(price_wan_ping, 0.5) FILTER (WHERE scope = 'district'), 1) END AS district_median,
    CASE WHEN count(*) FILTER (WHERE scope = 'nearby') >= {MIN_MEDIAN_N}
          AND count(*) FILTER (WHERE scope = 'district') >= {MIN_MEDIAN_N}
         THEN round((quantile_cont(price_wan_ping, 0.5) FILTER (WHERE scope = 'nearby')
                     / quantile_cont(price_wan_ping, 0.5) FILTER (WHERE scope = 'district') - 1) * 100, 1) END AS difference_pct"""
VS_OVERALL = f"""SELECT {VS_COLUMNS}
FROM scoped
WHERE located"""
VS_TYPES = f"""SELECT building_type, {VS_COLUMNS}
FROM scoped
WHERE located
GROUP BY building_type"""

AGE_CORR = f"""SELECT count(*) AS n,
    CASE WHEN count(*) >= {MIN_SAMPLE_N} THEN round(corr(age_years, price_wan_ping), 2) END AS correlation
FROM scoped
WHERE scope = $chart_scope AND age_years IS NOT NULL"""
AGE_POINTS = """SELECT age_years, price_wan_ping
FROM scoped
WHERE scope = $chart_scope AND age_years IS NOT NULL
ORDER BY hash(deal_id), deal_id
LIMIT 300"""


def grouped_points(xs: str, ys: str, color: str, deal_id: str, source: str) -> str:
    """SQL after the scoped CTE for a public scatter: medians of equal-sized groups along x, at least 5 deals each.
    A colour with fewer than 5 deals gives no point. Columns: x, y, color, n."""
    return f""", picked AS (
    SELECT {xs} AS x, {ys} AS y, {color} AS color,
        row_number() OVER (PARTITION BY {color} ORDER BY {xs}, hash({deal_id}), {deal_id}) - 1 AS rank,
        count(*) OVER (PARTITION BY {color}) AS total
    {source}
)
SELECT quantile_cont(x, 0.5) AS x, quantile_cont(y, 0.5) AS y, color, count(*) AS n
FROM picked
WHERE total >= {MIN_MEDIAN_N}
GROUP BY color, rank * least({PUBLIC_GROUPS}, total // {MIN_MEDIAN_N}) // total
ORDER BY color, min(rank)"""


AGE_GROUPS = grouped_points("age_years", "price_wan_ping", "NULL", "deal_id",
                            "FROM scoped WHERE scope = $chart_scope AND age_years IS NOT NULL")


def hidden_bins(counts: list[int]) -> set[int]:
    """Histogram bins whose count the public site withholds: those of 1 to 4 deals. When there is only one, the smallest
    other bin is withheld too, because the total would give the single one away."""
    hidden = {i for i, n in enumerate(counts) if 0 < n < MIN_MEDIAN_N}
    others = [i for i, n in enumerate(counts) if n >= MIN_MEDIAN_N]
    if len(hidden) == 1 and others:
        hidden.add(min(others, key=lambda i: counts[i]))
    return hidden


def hide_bins(bins: list[dict], values: tuple[str, ...]) -> list[dict]:
    """The bins with withheld ones blanked; `few` tells a bin of 1 to 4 deals from one hidden to protect it."""
    hidden = hidden_bins([item["n"] for item in bins])
    return [{**item, **dict.fromkeys(values), "few": item["n"] < MIN_MEDIAN_N} if i in hidden else item
            for i, item in enumerate(bins)]


def public_curve(points: list[list], n: int) -> list[list]:
    """The quantiles [value, fraction] of n deals that have at least 5 deals beyond them on each side and between
    neighbours. Closer ones would spell out single totals. Fewer than 20 deals give no curve."""
    kept, least = [], MIN_MEDIAN_N - 1
    for value, fraction in points if n >= MIN_SAMPLE_N else []:
        rank = fraction * (n - 1)
        if least <= rank <= n - MIN_MEDIAN_N:
            kept.append([value, fraction])
            least = rank + MIN_MEDIAN_N
    return kept


# Continues the scoped CTE. District scope only; a new build is 2 years old or less.
NEW_BUILD = f""", periods AS (
    SELECT
        count(*) FILTER (WHERE trade_date < CAST($split AS DATE)) AS prev_n,
        count(*) FILTER (WHERE trade_date >= CAST($split AS DATE)) AS recent_n,
        avg(price_wan_ping) FILTER (WHERE trade_date < CAST($split AS DATE)) AS prev_mean,
        avg(price_wan_ping) FILTER (WHERE trade_date >= CAST($split AS DATE)) AS recent_mean,
        avg(CASE WHEN age_years <= 2 THEN 1.0 ELSE 0.0 END) FILTER (WHERE trade_date < CAST($split AS DATE)) AS prev_share,
        avg(CASE WHEN age_years <= 2 THEN 1.0 ELSE 0.0 END) FILTER (WHERE trade_date >= CAST($split AS DATE)) AS recent_share,
        avg(price_wan_ping) FILTER (WHERE trade_date < CAST($split AS DATE) AND age_years <= 2) AS prev_new,
        avg(price_wan_ping) FILTER (WHERE trade_date >= CAST($split AS DATE) AND age_years <= 2) AS recent_new,
        avg(price_wan_ping) FILTER (WHERE trade_date < CAST($split AS DATE) AND age_years > 2) AS prev_old,
        avg(price_wan_ping) FILTER (WHERE trade_date >= CAST($split AS DATE) AND age_years > 2) AS recent_old
    FROM scoped
    WHERE scope = 'district' AND age_years IS NOT NULL
), effects AS (
    -- A group missing in one period takes the other period's mean (it then only moves the mix);
    -- missing in both, its mean is 0 and it contributes nothing.
    SELECT *,
        coalesce(prev_share, 0) AS ps, coalesce(recent_share, 0) AS rs,
        coalesce(prev_new, recent_new, 0) AS pn, coalesce(recent_new, prev_new, 0) AS rn,
        coalesce(prev_old, recent_old, 0) AS po, coalesce(recent_old, prev_old, 0) AS ro
    FROM periods
)
SELECT prev_n, recent_n,
    round(prev_mean, 1) AS prev_mean_out, round(recent_mean, 1) AS recent_mean_out,
    round(prev_share, 2) AS prev_share_out, round(recent_share, 2) AS recent_share_out,
    CASE WHEN prev_n >= {MIN_SAMPLE_N} AND recent_n >= {MIN_SAMPLE_N}
         THEN round(recent_mean - prev_mean, 1) END AS change,
    CASE WHEN prev_n >= {MIN_SAMPLE_N} AND recent_n >= {MIN_SAMPLE_N}
         THEN round((1 - (ps + rs) / 2) * (ro - po) + (ps + rs) / 2 * (rn - pn), 1) END AS price_effect,
    CASE WHEN prev_n >= {MIN_SAMPLE_N} AND recent_n >= {MIN_SAMPLE_N}
         THEN round((rs - ps) * ((pn + rn) / 2 - (po + ro) / 2), 1) END AS mix_effect
FROM effects"""


# The smallest group of new or older homes in either period: its mean feeds the split, so a thin one is withheld in public.
NEW_BUILD_GROUPS = """SELECT min(n) FROM (
    SELECT count(*) AS n FROM scoped
    WHERE scope = 'district' AND age_years IS NOT NULL
    GROUP BY trade_date < CAST($split AS DATE), age_years <= 2
)"""


# Estimate comparables: district scope, area within 30% and age within 5 years of the query, both inclusive.
# The area test is multiplied out so the boundaries are exact for whole-number inputs.
COMPARABLES = f"""SELECT count(*) AS n,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.25), 1) END AS p25,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.5), 1) END AS median,
    CASE WHEN count(*) >= {MIN_MEDIAN_N} THEN round(quantile_cont(price_wan_ping, 0.75), 1) END AS p75
FROM scoped
WHERE scope = 'district'
  AND 100 * abs(area_ping - $area) <= 30 * $area
  AND abs(age_years - $age) <= 5"""

ESTIMATE_LEVEL = 0.8  # Ridge and tree models published before 2026-12-14 calibrate 80% intervals
AGE_EFFECT = "屋齡多 1 年"


HISTORY_PERIOD = "since_2017"


def period_start(today: date, months: int | str) -> date:
    return HISTORY_START if months == HISTORY_PERIOD else _months_before(today, int(months))


def _months_before(day: date, months: int) -> date:
    year, month0 = divmod(day.year * 12 + day.month - 1 - months, 12)
    month = month0 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _nearby_label(radius_m: int, kind: str) -> str:
    distance = f"{radius_m // 1000} 公里" if radius_m % 1000 == 0 else f"{radius_m} 公尺"
    return f"圖釘 {distance}內有座標的{'租約' if kind in ('rent', 'rent_reported') else '成交'}"


def _quarters(start: date, end: date) -> list[str]:
    year, quarter = start.year, (start.month - 1) // 3 + 1
    last = (end.year, (end.month - 1) // 3 + 1)
    labels = []
    while (year, quarter) <= last:
        labels.append(f"{year}-Q{quarter}")
        quarter += 1
        if quarter == 5:
            year, quarter = year + 1, 1
    return labels


def _run(con, name: str, select: str, params: dict) -> tuple[list[tuple], dict]:
    sql = f"{SCOPED}\n{select}"
    return con.execute(sql, params).fetchall(), {"name": name, "sql": sql, "params": params}


def _summary(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    return {"kind": "none"}, []


def _trend(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    rows, entry = _run(con, "trend", TREND, dict(base))
    presale_rows, presale_entry = _run(con, "trend_presale", TREND_PRESALE, dict(base))
    found = {(scope, label): (n, median) for scope, label, n, median in rows}
    quarters = _quarters(date.fromisoformat(base["start"]), date.fromisoformat(base["end"]))
    series = []
    for scope in ("nearby", "district"):  # nearby first; a scope with no deals is left out
        if scopes[scope]["n"] == 0:
            continue
        cells = [found.get((scope, q), (0, None)) for q in quarters]
        series.append({"scope": scope, "name": scopes[scope]["label"],
                       "values": [median for _n, median in cells], "n": [n for n, _median in cells]})
    if presale_rows:
        found_presale = {label: (n, median) for label, n, median in presale_rows}
        cells = [found_presale.get(q, (0, None)) for q in quarters]
        series.append({"scope": "presale", "name": f"{scopes['district']['label']}預售屋",
                       "values": [median for _n, median in cells], "n": [n for n, _median in cells]})
    if not series:
        return {"kind": "none"}, [entry, presale_entry]
    chart = {"kind": "line", "title": "每季成交單價中位數", "unit": "萬元/坪", "x": quarters, "series": series}
    return chart, [entry, presale_entry]


def _budget(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    if query.get("budget_wan") is None:
        raise ValueError("budget analysis needs budget_wan")
    rows, entry = _run(con, "budget", BUDGET, {**base, "budget_wan": float(query["budget_wan"])})
    found = {scope: (share, quantiles) for scope, _n, share, quantiles in rows}
    for name, scope in scopes.items():
        scope["share_within_budget"] = found.get(name, (None, None))[0]
    if scopes[chart_scope]["n"] == 0:
        return {"kind": "none"}, [entry]
    quantiles = found[chart_scope][1]
    chart = {"kind": "ecdf", "scope": chart_scope,
             "title": f"{scopes[chart_scope]['label']}：成交總價分布",
             "unit": "萬元", "budget_wan": query["budget_wan"],
             "share": scopes[chart_scope]["share_within_budget"],
             "points": [[value, fraction] for value, fraction in zip(quantiles, FRACTIONS)]}
    if public:
        chart["points"] = public_curve(chart["points"], scopes[chart_scope]["n"])
    return chart, [entry]


def _by_type(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    rows, entry = _run(con, "by_type", BY_TYPE, dict(base))
    found = {(row[0], row[1]): row[2:] for row in rows}
    if scopes[chart_scope]["n"] == 0:
        return {"kind": "none"}, [entry]
    boxes = []
    for kind in TYPE_ORDER:
        if kind not in query["building_types"]:
            continue
        n, p10, p25, median, p75, p90 = found.get((chart_scope, kind), (0, None, None, None, None, None))
        boxes.append({"label": TYPE_LABELS[kind], "n": n, "p10": p10, "p25": p25, "median": median,
                      "p75": p75, "p90": p90})
    label = scopes[chart_scope]["label"]
    chart = {"kind": "box", "scope": chart_scope, "title": f"{label}：各屋型成交單價", "unit": "萬元/坪",
             "boxes": boxes}
    return chart, [entry]


def _total_hist(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    rows, entry = _run(con, "total_hist", TOTAL_HIST, dict(base))
    if scopes[chart_scope]["n"] == 0:
        return {"kind": "none"}, [entry]
    counts = {(scope, int(bin_)): n for scope, bin_, n in rows}
    bins = [{"from": 500 * i, "to": 500 * (i + 1) if i < 10 else None, "n": counts.get((chart_scope, i), 0)}
            for i in range(11)]
    if public:
        bins = hide_bins(bins, ("n",))
    label = scopes[chart_scope]["label"]
    chart = {"kind": "hist", "scope": chart_scope, "title": f"{label}：成交總價分布", "unit": "萬元", "bins": bins}
    return chart, [entry]


def _vs_district(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    rows, overall_entry = _run(con, "vs_district", VS_OVERALL, dict(base))
    type_rows, types_entry = _run(con, "vs_district_by_type", VS_TYPES, dict(base))
    nearby_n, district_n, nearby_median, district_median, difference = rows[0]
    extra["vs_district"] = {"nearby": nearby_median, "district": district_median, "difference_pct": difference}
    if scopes["district"]["n"] == 0:
        return {"kind": "none"}, [overall_entry, types_entry]
    by_type = {row[0]: row[1:] for row in type_rows}

    def bars(counts: tuple, medians: tuple) -> list[dict]:
        return [{"scope": "nearby", "name": scopes["nearby"]["label"], "n": counts[0], "value": medians[0]},
                {"scope": "district", "name": f"{scopes['district']['label']}有座標的成交",
                 "n": counts[1], "value": medians[1]}]

    groups = [{"label": "全部", "bars": bars((nearby_n, district_n), (nearby_median, district_median))}]
    types = [kind for kind in TYPE_ORDER if kind in query["building_types"]]
    if len(types) > 1:
        for kind in types:
            near_n, dist_n, near_median, dist_median, _difference = by_type.get(kind, (0, 0, None, None, None))
            groups.append({"label": TYPE_LABELS[kind],
                           "bars": bars((near_n, dist_n), (near_median, dist_median))})
    chart = {"kind": "bars", "title": "附近與行政區的單價中位數", "unit": "萬元/坪", "groups": groups}
    return chart, [overall_entry, types_entry]


def _age_price(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    params = {**base, "chart_scope": chart_scope}
    rows, corr_entry = _run(con, "age_price", AGE_CORR, params)
    n, correlation = rows[0]
    if correlation is not None and correlation != correlation:  # NaN has no place in JSON
        correlation = None
    extra["age_price"] = {"correlation": correlation, "n": n, "scope": chart_scope}
    if n == 0:
        return {"kind": "none"}, [corr_entry]
    effect = _age_effect(model, base)
    if effect is not None:
        extra["age_effect"] = effect
        extra.update(_used(model, base["county"], base["kind"]))
    point_rows, points_entry = _run(con, "age_points", AGE_GROUPS if public else AGE_POINTS, params)
    label = scopes[chart_scope]["label"]
    chart = {"kind": "scatter", "scope": chart_scope, "title": f"{label}：屋齡與單價{f'（{GROUPED_NOTE}）' if public else ''}", "unit": "萬元/坪",
             "x_label": "屋齡（年）", "points": [[age, price, *rest[1:]] for age, price, *rest in point_rows]}  # public points end with their n
    return chart, [corr_entry, points_entry]


def _new_build(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    split = _months_before(date.fromisoformat(base["end"]), NEW_BUILD_SPLIT_MONTHS)
    rows, entry = _run(con, "new_build", NEW_BUILD, {**base, "split": split.isoformat()})
    (prev_n, recent_n, prev_mean, recent_mean, prev_share, recent_share,
     change, price_effect, mix_effect) = rows[0]
    entries = [entry]
    if public:
        groups, groups_entry = _run(con, "new_build_groups", NEW_BUILD_GROUPS, {**base, "split": split.isoformat()})
        entries.append(groups_entry)
        if prev_n < MIN_MEDIAN_N:
            prev_mean = prev_share = None
        if recent_n < MIN_MEDIAN_N:
            recent_mean = recent_share = None
        if (groups[0][0] or 0) < MIN_MEDIAN_N:
            change = price_effect = mix_effect = None
    extra["new_build"] = {
        "previous": {"n": prev_n, "mean": prev_mean, "new_share": prev_share},
        "recent": {"n": recent_n, "mean": recent_mean, "new_share": recent_share},
        "change": change, "price_effect": price_effect, "mix_effect": mix_effect,
    }
    if change is None:
        return {"kind": "none"}, entries
    label = scopes["district"]["label"]

    def group(name: str, value: float) -> dict:
        return {"label": name, "bars": [{"scope": "district", "name": name, "n": recent_n, "value": value}]}

    chart = {"kind": "bars", "scope": "district", "title": f"{label}：近 12 個月單價變動的來源", "unit": "萬元/坪",
             "groups": [group("總變動", change), group("同類房價變動", price_effect),
                        group("新成屋占比變動", mix_effect)]}
    return chart, entries


def _reads_floors(model: dict) -> bool:
    return model["model"].get("floors") is True


def _used(model: dict, county: str, kind: str, known: bool = True) -> dict:
    if model.get("kind") != TREE_KIND:
        return {"model_version": f"回歸 {model['version']}（{model['as_of']}）", "model_metrics": model["metrics"]}
    metrics = dict(model["metrics"][kind])
    no_floor = metrics.pop("no_floor", None)
    floors = _reads_floors(model)
    if floors and not known:  # the error of the model that was not told the floor
        metrics = dict(no_floor)
    counties = metrics["counties"]
    if county in counties:
        metrics["mae"] = counties[county]
    metrics["thin"] = county not in counties
    metrics["floors"] = floors
    return {"model_version": f"單一模型 {model['version']}（{model['as_of']}）", "model_metrics": metrics}


def _age_effect(model: dict | None, base: dict) -> dict | None:
    """The controlled age effect, only for resale and only when the loaded model was fitted on the pin's district."""
    if base["kind"] != "resale" or model is None or f"{base['county']}{base['town']}" not in model["model"]["towns"]:
        return None
    for item in model["effects"]:
        if item["name"] == AGE_EFFECT:
            return {"pct": item["pct"], "low": item["low"], "high": item["high"]}
    return None


def _tree_log(model: dict, base: dict, area: float, rooms: int, kind: str, age: float | None,
              floor: int | None, total_floors: int | None) -> float:
    """Log price from the single tree. Presale training data has no coordinates or age, so those stay null."""
    presale = kind == "presale"
    frame = pl.DataFrame({
        "county": [base["county"]], "town": [base["town"]], "building_type": [base["types"][0]], "kind": [kind],
        "trade_date": [date.fromisoformat(base["end"])], "area_ping": [float(area)], "rooms": [rooms],
        "age_years": [None if presale else age], "x": [None if presale else base["px"]],
        "y": [None if presale else base["py"]], "floor": [floor], "total_floors": [total_floors]}, schema=TREE_SCHEMA)
    return float(predict_tree_log(model["model"], frame)[0])


def _estimate(con, base, query, scopes, chart_scope, extra, model, public) -> tuple[dict, list[dict]]:
    kind = base["kind"]
    area, age = query["area_ping"], query["age_years"]
    floor, total_floors = query["floor"], query["total_floors"]
    known = floor is not None and total_floors is not None
    extra["estimate"] = None
    extra["comparables"] = None
    entries = []
    if kind != "presale" and area is not None and age is not None:
        rows, entry = _run(con, "comparables", COMPARABLES, {**base, "area": float(area), "age": float(age)})
        n, p25, median, p75 = rows[0]
        extra["comparables"] = {"n": n, "p25": p25, "median": median, "p75": p75}
        entries.append(entry)
    if area is None or (kind != "presale" and age is None):
        return {"kind": "none"}, entries
    tree = model is not None and model.get("kind") == TREE_KIND
    if model is None or (not tree and kind != "resale") or len(base["types"]) != 1:
        return {"kind": "none"}, entries
    if tree and kind not in model["open"]:
        extra["closed"] = True
        return {"kind": "none"}, entries
    try:
        if tree:
            log_price = _tree_log(model, base, area, query["rooms"], kind, age, floor, total_floors)
        else:
            log_price = predict_log(model["model"], {
                "county": base["county"], "town": base["town"], "building_type": base["types"][0],
                "area_ping": float(area), "rooms": query["rooms"], "age_years": float(age),
                "trade_date": date.fromisoformat(base["end"])})
    except ValueError:
        return {"kind": "none"}, entries
    if tree:
        widths = model["half_width_log_no_floor"] if _reads_floors(model) and not known else model["half_width_log"]
        width = widths[kind]
        half = width["counties"].get(base["county"], width["default"])
    else:
        half = model["half_width_log"]
    # Rents come out of the model in 萬元 like sales; they are shown in 元 with whole numbers.
    scale = 10_000 if kind == "rent" else 1

    def amount(value: float) -> float:
        return round(value) if kind == "rent" else round(value, 1)

    price = math.exp(log_price) * scale
    low, high = math.exp(log_price - half) * scale, math.exp(log_price + half) * scale
    yield_pct = None
    if kind == "rent":
        try:
            resale_log = _tree_log(model, base, area, query["rooms"], "resale", age, floor, total_floors)
            yield_pct = round(math.exp(log_price) * 12 / math.exp(resale_log) * 100, 1)
        except ValueError:
            yield_pct = None
    extra["estimate"] = {
        "price": amount(price), "low": amount(low), "high": amount(high),
        "total": amount(price * area), "total_low": amount(low * area), "total_high": amount(high * area),
        "level": model.get("interval_level", ESTIMATE_LEVEL), "yield_pct": yield_pct,
    }
    extra.update(_used(model, base["county"], kind, known))
    if kind != "resale":
        return {"kind": "none"}, entries
    title = "各變數對單價的影響（全臺回歸，其他條件相同）" if tree else "各變數對單價的影響（其他條件相同）"
    groups = [{"label": item["name"], "bars": [{"scope": "district", "name": item["name"], "n": None,
                                               "value": item["pct"], "low": item["low"], "high": item["high"]}]}
              for item in model["effects"]]
    chart = {"kind": "bars", "title": title, "unit": "%", "groups": groups}
    return chart, entries


ANALYSES = {"summary": _summary, "trend": _trend, "budget": _budget, "by_type": _by_type,
            "total_hist": _total_hist, "vs_district": _vs_district, "age_price": _age_price,
            "new_build": _new_build, "estimate": _estimate}


def _chart(con, query: dict, place: dict, today: date, *, boundary, years, public) -> tuple[dict, list[dict]]:
    """The general chart tool on the analysis connection. Its SQL entries are the chart's own evidence."""
    from app.charts import ChartRequest, create_chart  # local import: charts imports this module
    if query.get("chart") is None:
        raise ValueError("chart analysis needs a chart spec")
    req = ChartRequest.model_validate(query["chart"])
    chart = create_chart(con, req, query, place, today, boundary=boundary, years=years, public=public)
    # The question log records this digest without logging the question or coordinates.
    chart["revision"] = hashlib.sha256(json.dumps(chart, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return chart, chart["sql"]


def analyze(book: DealBook, points: pl.DataFrame, query: dict, place: dict, today: date,
            model: dict | None = None, *, boundary=None, years: tuple[int, int] | None = None,
            public: bool = False) -> dict:
    """One analysis around a pin. `public` withholds what fewer than 5 deals support (north-star principle 8)."""
    analysis = query["analysis"]
    if analysis not in ANALYSES and analysis != "chart":
        raise ValueError(f"unknown analysis: {analysis}")
    months = NEW_BUILD_MONTHS if analysis == "new_build" else query["months"]
    if analysis == "estimate" and months == HISTORY_PERIOD:
        months = 60
    start = period_start(today, months)
    radius = int(query["radius_m"])
    base = {"start": start.isoformat(), "end": today.isoformat(), "types": list(query["building_types"]),
            "px": float(place["x"]), "py": float(place["y"]), "radius_m": radius,
            "county": place["county"], "town": place["town"], "kind": query.get("kind", "resale")}
    labels = {"nearby": _nearby_label(radius, base["kind"]),
              "district": place["town"] if place["town"] == place["county"] else f"{place['county']}{place['town']}"}

    with closing(open_connection(book, points)) as con:
        rows, summary_entry = _run(con, "summary", SUMMARY, dict(base))
        scopes: dict[str, dict[str, Any]] = {}
        latest: list[date] = []
        for scope, n, located, p25, median, p75, total_p25, total_median, total_p75, last in rows:
            scopes[scope] = {"label": labels[scope], "n": n, "located": located, "p25": p25, "median": median,
                             "p75": p75, "total_p25": total_p25, "total_median": total_median,
                             "total_p75": total_p75, "flag": "樣本不足" if n < MIN_SAMPLE_N else None}
            if last is not None and (n >= MIN_MEDIAN_N or not public):
                latest.append(last)
        # The fixed total/age charts also keep thin nearby samples. Only the legacy
        # summaries can show the labelled district when no transaction has a point.
        minimum = (MIN_MEDIAN_N if public else 1) if analysis in ("total_hist", "age_price") else MIN_SAMPLE_N
        chart_scope = "nearby" if scopes["nearby"]["n"] >= minimum else "district"
        extra: dict[str, Any] = {}  # analysis-specific keys, merged into the result below
        if analysis == "chart":  # same connection as the other results: no second read of the deals
            chart, entries = _chart(con, query, place, today, boundary=boundary, years=years, public=public)
        else:
            chart, entries = ANALYSES[analysis](con, base, query, scopes, chart_scope, extra, model, public)
        presale_rows, presale_entry = _run(con, "presale", PRESALE, dict(base))

    district = scopes["district"]
    presale = {scope: {"n": n, "median": median} for scope, n, median, _missing, _excluded in presale_rows}
    return {
        "analysis": analysis,
        "window": {"start": start.isoformat(), "end": today.isoformat()},
        "window_months": months,
        "scopes": scopes,
        "coverage": district["located"] / district["n"] if district["n"] else None,
        "presale": presale,
        "missing_age": presale_rows[0][3],
        "excluded": presale_rows[0][4],
        "latest_trade_date": max(latest).isoformat() if latest else None,
        "chart": chart,
        "sql": [summary_entry, *entries, presale_entry],
        "model_version": None,
        "model_metrics": None,
        "closed": False,
        **extra,
    }


class LiveAnalysis:
    """Per-request analysis over the served Silver build: its deal book and its points (one build, one revision)."""

    def __init__(self, source, boundary, model=None, *, public: bool = False):
        self._source = source  # app.silver.SilverSource; tests replace _book, _points and _paths
        self._boundary = boundary
        self._model = model
        self._public = public  # withhold what fewer than 5 deals support
        self._request = threading.local()  # the build one request reads, so a moving CURRENT cannot mix two builds

    def _silver(self):
        pinned = getattr(self._request, "silver", None)
        return pinned if pinned is not None else self._source.current()

    def _pinned(self, answer):
        """Run answer() against one build, chosen at the start of the request."""
        self._request.silver = None if self._source is None else self._source.current()
        try:
            return answer()
        finally:
            self._request.silver = None

    def _book(self, today: date) -> DealBook:
        return self._silver().book

    def _points(self):
        silver = self._silver()
        return silver.points, silver.checked_epoch

    def _paths(self) -> tuple[list, list]:
        """Sales and rent release files of the build, for the complete years of regional charts."""
        if self._source is None:
            return [], []
        silver = self._silver()
        return silver.mains, silver.rents

    def _revision(self) -> str | None:
        return None if self._source is None else self._silver().build_id

    def __call__(self, query: dict, longitude: float, latitude: float, today: date) -> dict | None:
        def answer() -> dict | None:
            place = locate_pin(self._boundary, longitude, latitude)
            if place is None:
                return None
            book = self._book(today)
            points, epoch = self._points()
            years = None
            from app.charts import area_metrics
            spec = query.get("chart") or {}
            if query.get("analysis") == "chart" and area_metrics(spec.get("scope", "nearby"), spec.get("x"), spec.get("y")):
                # complete calendar years, needed only by regional comparisons
                from app.chart_regions import complete_years
                years = complete_years(*self._paths(), today, query["months"])
            result = analyze(book, points, query, place, today, self._model, boundary=self._boundary, years=years,
                             public=self._public)
            result.update(
                place={"county": place["county"], "town": place["town"], "longitude": longitude,
                       "latitude": latitude, "x": place["x"], "y": place["y"], "radius_m": int(query["radius_m"])},
                releases=book.releases,
                captured_on=book.captured_on.isoformat() if book.captured_on else None,
                points_checked_at=_checked_at(epoch),
                revision=self._revision(),
            )
            return result

        if query.get("analysis") != "estimate":
            return self._pinned(answer)
        market = f"ask-{query.get('kind') or 'resale'}"
        version = self._model["version"] if self._model is not None else "none"
        started = perf_counter()
        try:
            result = self._pinned(answer)
        except Exception:
            record_pin(market, version, "error", 0.0, (perf_counter() - started) * 1000, today)
            raise
        estimate = result.get("estimate") if result is not None else None
        if estimate:
            status, width = "ok", float(estimate["high"] - estimate["low"])
        elif result is not None and result.get("closed"):
            status, width = "closed", 0.0
        elif result is None:
            status, width = "outside", 0.0
        else:
            status, width = "abstain", 0.0
        record_pin(market, version, status, width, (perf_counter() - started) * 1000, today)
        return result

    def overview(self, longitude: float, latitude: float, today: date) -> dict | None:
        """Shown when a pin is placed: located deals since 2017 within 1 km, the same deals the chat counts."""
        return self._pinned(lambda: self._overview(longitude, latitude, today))

    def _overview(self, longitude: float, latitude: float, today: date) -> dict | None:
        place = locate_pin(self._boundary, longitude, latitude)
        if place is None:
            return None
        book = self._book(today)
        points, _epoch = self._points()
        with closing(open_connection(book, points)) as con:
            found = con.execute(OVERVIEW, {"px": place["x"], "py": place["y"], "radius_m": RADIUS_M,
                                           "start": HISTORY_START, "end": today}).fetchall()
        rows = [{"trade_date": day, "price_wan_ping": price, "x": x, "y": y, "location_group": (round(x), round(y))}
                for day, price, x, y, kind in found if kind != "presale"]
        presale = [{"trade_date": day, "price_wan_ping": price, "x": x, "y": y, "location_group": (round(x), round(y))}
                   for day, price, x, y, kind in found if kind == "presale"]
        return {**overview(rows, place["x"], place["y"], today, presale, public=self._public), "revision": self._revision()}


def _checked_at(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return f"{datetime.fromtimestamp(epoch, TAIPEI):%Y-%m-%d %H:%M}"
