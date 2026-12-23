"""統計與圖表｜各行政區與 500 公尺方格的房價年均漲幅、租金報酬率和人工算好的一致；不到 20 筆的不列入並註明原因，只採用資料完整的年份。

Synthetic tests for app.chart_regions. No real data is read; expected values are worked out by hand.
"""
import itertools
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import duckdb
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st
from shapely import box

from app import chart_regions
from app.analysis_query import DEAL_SCHEMA, EXCLUDED_SCHEMA, MEMBER_SCHEMA, MIN_SAMPLE_N, POINT_SCHEMA, DealBook, open_connection
from app.chart_regions import complete_years, district_metrics, grid_metrics

TODAY = date(2026, 12, 13)
ALL = ["apartment", "midrise", "highrise"]
PLACE = {"x": 304000.0, "y": 2771000.0, "county": "臺北市", "town": "信義區"}
SQL_KEYS = {"name", "sql", "params"}


_IDS = itertools.count(1)


def sale(county, town, year, price, n, kind="resale", building="highrise"):
    """n deals in one county-town-year at one price."""
    rows = []
    for _ in range(n):
        rows.append({"deal_id": next(_IDS), "county": county, "town": town, "building_type": building,
                     "trade_date": date(year, 6, 1), "total_wan": 1000.0, "price_wan_ping": float(price),
                     "area_ping": 30.0, "rooms": 3, "age_years": 10.0, "kind": kind})
    return rows


def connect(*groups):
    con = duckdb.connect()
    rows = [row for group in groups for row in group]
    con.register("deals", pl.DataFrame(rows, schema=DEAL_SCHEMA))
    return con


def query(**changes):
    return {"building_types": ALL, **changes}


def metrics(con, scope="county", start=2023, end=2025, boundary=None, place=PLACE):
    return district_metrics(con, query(), place, scope, start, end, boundary)


def by_region(records):
    return {(r["county"], r["town"]): r for r in records}


# ---------- regional metrics ----------

def test_price_cagr_and_yield_use_the_same_units():
    con = connect(sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
                  sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent"))
    records, exclusions, sql = metrics(con)
    assert exclusions == [] and len(records) == 1
    record = records[0]
    assert record["price_cagr"] == pytest.approx(10)
    assert record["gross_rental_yield"] == pytest.approx(120 / 121)
    assert record["price_wan_ping"] == pytest.approx(121)
    assert record["rent_per_ping"] == pytest.approx(1000)          # 0.1 萬元/坪/月 = 1,000 元/坪/月
    assert (record["n_start"], record["n_end"], record["n_rent"], record["selected"]) == (20, 20, 20, True)
    assert [entry["name"] for entry in sql] == ["district_sales", "district_rents"]
    assert all(SQL_KEYS <= set(entry) for entry in sql)


def test_the_sql_entries_replay_the_counts():
    con = connect(sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
                  sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent"))
    _records, _excluded, (sales, rents) = metrics(con)
    assert con.execute(sales["sql"], sales["params"]).fetchall()[0][:5] == ("臺北市", "信義區", 20, 100.0, 20)
    assert con.execute(rents["sql"], rents["params"]).fetchall()[0][:3] == ("臺北市", "信義區", 20)


def test_nineteen_deals_are_excluded_and_twenty_are_kept():
    con = connect(sale("臺北市", "信義區", 2023, 100, 19), sale("臺北市", "信義區", 2025, 121, 19),
                  sale("臺北市", "信義區", 2025, 0.1, 19, kind="rent"),
                  sale("臺北市", "大安區", 2023, 100, 20), sale("臺北市", "大安區", 2025, 121, 20),
                  sale("臺北市", "大安區", 2025, 0.1, 20, kind="rent"))
    records, exclusions, _sql = metrics(con)
    assert [(r["county"], r["town"]) for r in records] == [("臺北市", "大安區")]
    assert exclusions == [{"county": "臺北市", "town": "信義區", "reason": "insufficient_sample",
                           "counts": {"n_start": 19, "n_end": 19, "n_rent": 19}}]


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 40))
def test_a_region_is_kept_exactly_when_every_series_reaches_the_minimum_sample(n):
    con = connect(sale("臺北市", "信義區", 2023, 100, n), sale("臺北市", "信義區", 2025, 121, n),
                  sale("臺北市", "信義區", 2025, 0.1, n, kind="rent"))
    records, _exclusions, _sql = metrics(con)
    assert bool(records) == (n >= MIN_SAMPLE_N)


def test_a_region_with_no_rent_is_excluded_for_lack_of_rent_sample():
    con = connect(sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20))
    records, exclusions, _sql = metrics(con)
    assert records == [] and exclusions[0]["reason"] == "insufficient_sample"
    assert exclusions[0]["counts"]["n_rent"] == 0


def test_a_region_only_seen_outside_the_years_is_no_data():
    con = connect(sale("臺北市", "文山區", 2019, 80, 25))
    records, exclusions, _sql = metrics(con)
    assert records == [] and exclusions == [{"county": "臺北市", "town": "文山區", "reason": "no_data",
                                             "counts": {"n_start": 0, "n_end": 0, "n_rent": 0}}]


def test_a_nonpositive_price_excludes_the_region():
    con = connect(sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
                  sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent"), sale("臺北市", "信義區", 2025, 0, 1))
    records, exclusions, _sql = metrics(con)
    assert records == [] and exclusions[0]["reason"] == "nonpositive_price"


def test_same_town_name_in_two_counties_stays_two_regions():
    con = connect(sale("臺中市", "東區", 2023, 100, 20), sale("臺中市", "東區", 2025, 121, 20),
                  sale("臺中市", "東區", 2025, 0.1, 20, kind="rent"),
                  sale("新竹市", "東區", 2023, 50, 20), sale("新竹市", "東區", 2025, 60.5, 20),
                  sale("新竹市", "東區", 2025, 0.05, 20, kind="rent"))
    records, exclusions, _sql = metrics(con, scope="mainland")
    assert exclusions == []
    regions = by_region(records)
    assert set(regions) == {("臺中市", "東區"), ("新竹市", "新竹市")}   # the city's deals carry the city as town
    assert regions[("新竹市", "新竹市")]["price_cagr"] == pytest.approx(10)
    assert regions[("臺中市", "東區")]["price_cagr"] == pytest.approx(10)


def test_county_scope_keeps_only_the_pin_county_and_mainland_drops_offshore():
    con = connect(sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
                  sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent"),
                  sale("新北市", "板橋區", 2023, 100, 20), sale("新北市", "板橋區", 2025, 121, 20),
                  sale("新北市", "板橋區", 2025, 0.1, 20, kind="rent"),
                  sale("澎湖縣", "馬公市", 2023, 100, 20), sale("澎湖縣", "馬公市", 2025, 121, 20),
                  sale("澎湖縣", "馬公市", 2025, 0.1, 20, kind="rent"))
    assert [(r["county"], r["town"]) for r in metrics(con)[0]] == [("臺北市", "信義區")]
    mainland = {(r["county"], r["town"]) for r in metrics(con, scope="mainland")[0]}
    assert mainland == {("臺北市", "信義區"), ("新北市", "板橋區")}


def test_building_types_filter_applies_to_sales_and_rents():
    con = connect(sale("臺北市", "信義區", 2023, 100, 20, building="midrise"),
                  sale("臺北市", "信義區", 2025, 121, 20, building="midrise"),
                  sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent", building="midrise"))
    records, exclusions, _sql = district_metrics(con, query(building_types=["highrise"]), PLACE, "county", 2023, 2025,
                                                 None)
    assert records == [] and exclusions == []     # the filter leaves no deals, so the region is not listed at all


def test_presale_is_not_a_resale_price():
    con = connect(sale("臺北市", "信義區", 2023, 100, 20), sale("臺北市", "信義區", 2025, 121, 20),
                  sale("臺北市", "信義區", 2025, 0.1, 20, kind="rent"),
                  sale("臺北市", "信義區", 2025, 999, 20, kind="presale"))
    assert metrics(con)[0][0]["price_wan_ping"] == pytest.approx(121)


# ---------- neighbours from the boundary ----------

def fake_boundary(villages):
    return SimpleNamespace(sha="synthetic-sha", villages=villages)


def test_missing_town_stays_in_the_exclusion_table():
    boundary = fake_boundary([{"county": "臺北市", "town": "信義區"}])
    con = connect(sale("新北市", "板橋區", 2025, 50, 30))
    records, excluded, _ = metrics(con, boundary=boundary)
    assert not records and [(e["town"], e["reason"]) for e in excluded] == [("信義區", "no_data")]


def test_neighbours_need_a_shared_edge_not_just_a_corner():
    villages = [
        {"county": "臺北市", "metric": box(0, 0, 1, 1)},
        {"county": "新北市", "metric": box(1, 0, 2, 1)},      # shares the edge x=1 with 臺北市
        {"county": "基隆市", "metric": box(2, 1, 3, 2)},      # touches 新北市 only at the point (2, 1)
    ]
    boundary = fake_boundary(villages)
    con = connect(sale("臺北市", "信義區", 2023, 100, 20), sale("新北市", "板橋區", 2023, 100, 20),
                  sale("基隆市", "仁愛區", 2023, 100, 20))
    records, exclusions, _sql = metrics(con, scope="county_and_neighbors", boundary=boundary)
    listed = {(r["county"], r["town"]) for r in records} | {(e["county"], e["town"]) for e in exclusions}
    assert listed == {("臺北市", "信義區"), ("新北市", "板橋區")}   # 基隆市 is not a neighbour of 臺北市
    assert chart_regions.county_neighbors(boundary, "臺北市") == {"新北市"}
    assert chart_regions.county_neighbors(boundary, "新北市") == {"臺北市"}
    assert chart_regions.county_neighbors(boundary, "基隆市") == frozenset()


def test_county_and_neighbours_without_a_boundary_is_just_the_county():
    assert chart_regions._scope_counties("county_and_neighbors", "臺北市", None) == ("臺北市",)


def test_county_and_neighbours_uses_the_boundary_for_the_scope():
    boundary = fake_boundary([{"county": "臺北市", "metric": box(0, 0, 1, 1)},
                              {"county": "新北市", "metric": box(1, 0, 2, 1)},
                              {"county": "基隆市", "metric": box(2, 1, 3, 2)}])
    assert chart_regions._scope_counties("county_and_neighbors", "臺北市", boundary) == ("臺北市", "新北市")


# ---------- complete years ----------

def season(roc_year, quarter, name="main.parquet", release="sha256-x"):
    return Path(f"/data/season={roc_year}S{quarter}/{release}/{name}")


def sold(years):
    return [season(year - 1911, q) for year in years for q in (1, 2, 3, 4)]


@pytest.fixture
def columns_ok(monkeypatch):
    state = {"missing": set()}
    monkeypatch.setattr(chart_regions, "_columns_ok", lambda path: str(path) not in state["missing"])
    return state


def test_complete_years_uses_resale_with_rent_at_the_end(columns_ok):
    mains = sold(range(2021, 2027))
    rents = sold([2024, 2025])
    assert complete_years(mains, rents, TODAY, 60) == (2022, 2025)   # 2021 starts before the window; 2026 is this year


def test_complete_years_drops_a_rent_year_whose_columns_are_missing(columns_ok):
    mains = sold(range(2022, 2026))
    rents = sold([2024, 2025])
    columns_ok["missing"] = {str(season(114, 1))}                  # 2025 Q1 release lacks rent columns
    assert complete_years(mains, rents, TODAY, 60) == (2022, 2024)


def test_missing_rent_quarters_leave_that_year_out(columns_ok):
    mains = sold(range(2022, 2026))
    rents = [season(112, q) for q in (4,)] + sold([2024, 2025])     # 2023 has only Q4 of rent
    assert complete_years(mains, rents, TODAY, 60) == (2022, 2025)
    assert complete_years(mains, [season(112, 1)], TODAY, 60) is None


def test_window_includes_year_start_but_not_partial_year(columns_ok):
    mains = sold(range(2021, 2027))
    rents = sold([2024, 2025])
    assert complete_years(mains, rents, TODAY, 48) == (2023, 2025)   # window starts 2022-12-13
    assert complete_years(mains, rents, date(2026, 1, 1), 48) == (2022, 2025)


def test_non_season_paths_are_ignored_and_one_year_is_not_enough(columns_ok):
    mains = sold([2024]) + [Path("/data/main.parquet"), Path("/data/season=abc/main.parquet")]
    rents = sold([2024])
    assert complete_years(mains, rents, TODAY, 60) is None
    assert complete_years(mains + sold([2025]), rents, TODAY, 60) is None   # 2025 has no rent: still one end year


# ---------- grid metrics (500 m cells inside the pin's circle) ----------

GRID_PIN = {"x": 0.0, "y": 0.0, "county": "臺北市", "town": "信義區"}   # cell (0, 0)
GRID_QUERY = {"building_types": ALL, "radius_m": 1000}
RECORD_KEYS = {"label", "price_cagr", "gross_rental_yield", "price_wan_ping", "rent_per_ping",
               "n_start", "n_end", "n_rent", "selected"}


def located(x, y, county, town, year, price, n, kind="resale", building="highrise"):
    """n deals at one point. Returns (deal rows, member rows, point rows) for open_connection."""
    deals, members, points = [], [], []
    for _ in range(n):
        deal_id = next(_IDS)
        row_id = f"row-{deal_id}"
        deals.append({"deal_id": deal_id, "county": county, "town": town, "building_type": building,
                      "trade_date": date(year, 6, 1), "total_wan": 1000.0, "price_wan_ping": float(price),
                      "area_ping": 30.0, "rooms": 3, "age_years": 10.0, "kind": kind})
        members.append({"deal_id": deal_id, "release": "sha256-grid", "row_id": row_id})
        points.append({"release": "sha256-grid", "row_id": row_id, "x": float(x), "y": float(y)})
    return deals, members, points


def sample(x, y, county, town, start_price, end_price, n=20):
    """n resale deals in 2023 and 2025 and n rents in 2025 at one point."""
    return [located(x, y, county, town, 2023, start_price, n), located(x, y, county, town, 2025, end_price, n),
            located(x, y, county, town, 2025, 0.1, n, kind="rent")]


def connect_located(batches):
    parts = [part for batch in batches for part in batch]
    book = DealBook(deals=pl.DataFrame([d for p in parts for d in p[0]], schema=DEAL_SCHEMA),
                    members=pl.DataFrame([m for p in parts for m in p[1]], schema=MEMBER_SCHEMA),
                    excluded=pl.DataFrame(schema=EXCLUDED_SCHEMA), releases=1, captured_on=None)
    points = pl.DataFrame([q for p in parts for q in p[2]], schema=POINT_SCHEMA)
    return open_connection(book, points)


def test_grid_cells_get_relative_labels_and_the_circle_selects_them():
    con = connect_located([sample(100, 100, "臺北市", "信義區", 100, 121),   # pin cell
                           sample(600, 100, "臺北市", "大安區", 100, 121),   # 608 m, cell east of the pin
                           sample(0, 500, "臺北市", "信義區", 100, 121),     # exactly 500 m north
                           sample(800, 800, "臺北市", "信義區", 100, 121),   # 1131 m: outside
                           sample(1001, 0, "臺北市", "信義區", 100, 121)])   # 1001 m: outside
    records, exclusions, sql = grid_metrics(con, GRID_QUERY, GRID_PIN, 2023, 2025)
    assert exclusions == []
    assert {r["label"]: r["selected"] for r in records} == {"圖釘所在格": True, "東 1 格": False, "北 1 格": False}
    for record in records:
        assert set(record) == RECORD_KEYS                       # no county, town or coordinates
        assert record["price_cagr"] == pytest.approx(10)
        assert record["gross_rental_yield"] == pytest.approx(120 / 121)
        assert record["price_wan_ping"] == pytest.approx(121)   # 萬元/坪
        assert record["rent_per_ping"] == pytest.approx(1000)   # 元/坪/月
        assert (record["n_start"], record["n_end"], record["n_rent"]) == (20, 20, 20)
    assert [entry["name"] for entry in sql] == ["grid_deals"]
    assert con.execute(sql[0]["sql"], sql[0]["params"]).fetchall()   # replays


def test_radius_is_inclusive_and_the_circle_clips_cells_across_districts():
    con = connect_located([sample(1000, 0, "臺北市", "信義區", 100, 121),   # exactly 1000 m: inside
                           sample(1001, 0, "臺北市", "信義區", 100, 121),   # same cell, 1001 m: clipped
                           sample(600, 600, "臺北市", "信義區", 100, 121),  # 849 m: inside
                           sample(510, 510, "臺北市", "大安區", 100, 121),  # 721 m, other district, same cell
                           sample(900, 900, "臺北市", "大安區", 100, 121)])  # 1273 m, same cell: clipped
    records, exclusions, _sql = grid_metrics(con, GRID_QUERY, GRID_PIN, 2023, 2025)
    assert exclusions == []
    by_label = {r["label"]: r for r in records}
    assert set(by_label) == {"東 2 格", "東 1 格、北 1 格"}
    assert by_label["東 2 格"]["n_start"] == 20
    assert by_label["東 1 格、北 1 格"]["n_start"] == 40      # both districts' inside deals, no outside ones


def test_a_cell_with_nineteen_deals_is_excluded_with_its_counts():
    con = connect_located([[located(100, 100, "臺北市", "信義區", 2023, 100, 19),
                            located(100, 100, "臺北市", "信義區", 2025, 121, 19),
                            located(100, 100, "臺北市", "信義區", 2025, 0.1, 19, kind="rent")]])
    records, exclusions, _sql = grid_metrics(con, GRID_QUERY, GRID_PIN, 2023, 2025)
    assert records == []
    assert exclusions == [{"label": "圖釘所在格", "reason": "insufficient_sample",
                           "counts": {"n_start": 19, "n_end": 19, "n_rent": 19}}]
