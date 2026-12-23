"""成交底表｜只有一般的整戶住宅租約算進租金，社會住宅、分租與特殊關係都排除；單位是每坪每月，而且不影響買賣統計。

Acceptance tests for rents in the deal book: which leases count, their unit, and that they never touch sale numbers.
"""
import tempfile
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from hypothesis import example, given, settings, strategies as st

import app.analysis_query as analysis_query
import scripts.hedonic_model as hedonic_model
from app.analysis_query import LiveAnalysis, analyze
from scripts.moa_villages import BuildError
from scripts.pin_valuation_data import PING_SQM, PRICE_RANGE
from test_silver_build import silver_book
from test_analysis_query import (DEALS, KIN, PLACE, POINTS, SQM_PER_PING, TODAY, X, Y, book, deal, points, query,
                                 source_row, write_batches)

DAY = date(2026, 8, 1)


def lease(row_id, record, **changes):
    """28 ping for 25,000 a month: 892.9 元/坪/月."""
    return {"source_row_id": f"c:{row_id}", "source_area_description": "臺北市不動產租賃", "鄉鎮市區": "信義區",
            "交易標的": "租賃房屋", "主要用途": "住家用", "建物型態": "住宅大樓(11層含以上有電梯)",
            "租賃年月日": "1150801", "建築完成年月": "1050801", "建物總面積平方公尺": str(28 * SQM_PER_PING),
            "建物現況格局-房": "3", "總額元": "25000", "備註": "", "編號": record, "出租型態": "整棟(戶)出租",
            "租賃住宅服務": "", **changes}


def sources(tmp_path, *leases):
    """One sale release, and lease files that share its release id."""
    mains, archives = write_batches(tmp_path, [[source_row("1", f"SALE{i}")] for i in range(len(leases))])
    rents = []
    for main, rows in zip(mains, leases):
        path = tmp_path / "rent" / main.parent.name / "main.parquet"
        path.parent.mkdir(parents=True)
        pl.DataFrame([{**r, "source_release_id": main.parent.name} for r in rows]).write_parquet(path)
        rents.append(path)
    return mains, archives, rents


def rents_of(loaded):
    return loaded.deals.filter(pl.col("kind") == "rent")


def test_a_lease_becomes_one_deal_priced_per_ping_and_month(tmp_path):
    mains, archives, rents = sources(tmp_path, [lease(1, "A")], [lease(1, "A"), lease(2, "B", **{"建築完成年月": ""})])
    loaded = silver_book(mains, archives, TODAY, rents=rents)
    found = rents_of(loaded).sort("age_years", nulls_last=True)
    assert found.height == 2 and loaded.deals.height == 4            # A once although two releases list it
    row = found.row(0, named=True)
    assert row["price_wan_ping"] == pytest.approx(2.5 / 28) and row["total_wan"] == pytest.approx(2.5)
    assert (row["county"], row["town"], row["building_type"], row["trade_date"]) == ("臺北市", "信義區", "highrise", DAY)
    assert (row["rooms"], row["age_years"]) == (3, 10.0) and row["area_ping"] == pytest.approx(28)
    assert found["age_years"].to_list() == [10.0, None]
    assert loaded.members.filter(pl.col("row_id").str.starts_with("c:")).height == 3
    assert rents_of(silver_book(mains, archives, TODAY)).height == 0   # without lease files nothing changes


LEASE_CASES = [
    ({"主要用途": "集合住宅"}, True), ({"交易標的": "房地(土地+建物)"}, True), ({"交易標的": "建物"}, True),
    ({"租賃住宅服務": "一般代管"}, True), ({"備註": "租金總額含管理費；"}, True),
    ({"租賃住宅服務": "社會住宅代管"}, False), ({"租賃住宅服務": "社會住宅包租轉租"}, False),
    ({"出租型態": "分租套房"}, False), ({"出租型態": "獨立套房"}, False), ({"出租型態": ""}, False), ({"出租型態": None}, False),
    ({"交易標的": "租賃房屋+車位"}, False), ({"交易標的": "車位"}, False), ({"交易標的": "土地"}, False),
    ({"主要用途": "商業用"}, False), ({"建物型態": "透天厝"}, False), ({"租賃年月日": "1150800"}, False),
    ({"總額元": "0"}, False), ({"建物總面積平方公尺": ""}, False), ({"編號": ""}, False)]


def test_only_ordinary_whole_home_leases_count(tmp_path):
    """One build for every case: each lease's monthly total (25,000 plus its position) names it."""
    leases = [lease(i, f"A{i}", **{"總額元": str(25_000 + i), **changes}) for i, (changes, _kept) in enumerate(LEASE_CASES)]
    mains, archives, rents = sources(tmp_path, leases)
    found = {round(total * 10_000) for total in rents_of(silver_book(mains, archives, TODAY, rents=rents))["total_wan"]}
    assert found == {25_000 + i for i, (_changes, kept) in enumerate(LEASE_CASES) if kept}


def test_special_and_impossible_leases_are_counted_as_left_out(tmp_path):
    mains, archives, rents = sources(tmp_path, [
        lease(1, "KIN", **{"備註": KIN}), lease(2, "PART", **{"備註": "租賃建物部分範圍，且未計入共有部分面積"}),
        lease(3, "CHEAP", **{"總額元": "2799"}), lease(4, "DEAR", **{"總額元": "140001"}),
        lease(5, "LOW", **{"總額元": "2801"}), lease(6, "HIGH", **{"總額元": "139999"})])      # just inside 100 and 5,000
    loaded = silver_book(mains, archives, TODAY, rents=rents)
    assert rents_of(loaded)["total_wan"].sort().to_list() == pytest.approx([0.2801, 13.9999])
    assert sorted(loaded.excluded["reason"].to_list()) == ["price_range", "price_range", "special", "special"]
    assert set(loaded.excluded["kind"]) == {"rent"}


def test_an_old_release_without_the_lease_type_adds_no_rents(tmp_path):
    old = {k: v for k, v in lease(1, "OLD").items() if k not in ("出租型態", "租賃住宅服務")}
    mains, archives, rents = sources(tmp_path, [old], [lease(1, "NEW")])
    assert rents_of(silver_book(mains, archives, TODAY, rents=rents)).height == 1
    broken = {k: v for k, v in lease(1, "X").items() if k != "總額元"}
    (tmp_path / "b").mkdir()
    mains, archives, rents = sources(tmp_path / "b", [broken])
    with pytest.raises(BuildError):
        silver_book(mains, archives, TODAY, rents=rents)


RENTS = [deal(200 + i, "信義區", "highrise", DAY, 2.0 + i / 10, 0.08 + i / 100, 10.0, "rent") for i in range(5)]
NEAR = [("r1", str(200 + i), X + 100, Y) for i in range(2)]


def test_rents_are_shown_in_dollars_per_ping_and_month_and_stay_out_of_sales():
    data, frame = book(DEALS + RENTS), points(POINTS + NEAR)
    rent = analyze(data, frame, query(kind="rent"), PLACE, TODAY)["scopes"]
    assert (rent["district"]["n"], rent["nearby"]["n"]) == (5, 2)
    assert [rent["district"][k] for k in ("p25", "median", "p75", "total_median")] == [900.0, 1000.0, 1100.0, 22000.0]
    before, after = (analyze(book(d), points(p), query(), PLACE, TODAY)
                     for d, p in ((DEALS, POINTS), (DEALS + RENTS, POINTS + NEAR)))
    assert before["scopes"] == after["scopes"] and before["presale"] == after["presale"]


def test_the_pin_overview_never_mixes_in_rents(monkeypatch):
    monkeypatch.setattr(analysis_query, "locate_pin", lambda *_: PLACE)
    monkeypatch.setattr(LiveAnalysis, "_points", lambda *_: (points(POINTS + NEAR), None))
    monkeypatch.setattr(LiveAnalysis, "_book", lambda self, today: book(DEALS + RENTS))
    result = LiveAnalysis(None, None).overview(121.5, 25.0, TODAY)
    assert result["n"] == 4 and result["presale"]["n"] == 0


def test_the_ridge_model_never_trains_on_rents(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(hedonic_model, "training_deals", lambda as_of: book(DEALS + RENTS).deals)
    monkeypatch.setattr(hedonic_model, "build", lambda rows, as_of: seen.update(rows=rows) or {
        "status": "unavailable", "reason": "x", "metrics": {}, "effects": []})
    assert hedonic_model.main(["--output", str(tmp_path / "m.json"), "--as-of", "2026-12-10"]) == 0
    assert {row["kind"] for row in seen["rows"]} == {"resale"}


def test_historical_rent_chart_combines_reported_leases_without_polluting_whole_home(tmp_path):
    old = {k: v for k, v in lease(1, "OLD", **{"租賃年月日": "1060601"}).items()
           if k not in ("出租型態", "租賃住宅服務")}
    old_rows = [{**old, "編號": f"OLD{i}", "source_row_id": f"c:{i}", "總額元": str(28000 + 2800 * i)}
                for i in range(5)]
    mains, archives, rents = sources(tmp_path, old_rows, [lease(1, "NEW")])
    loaded = silver_book(mains, archives, TODAY, rents=rents, presales=[])
    assert rents_of(loaded).height == 1
    result = analyze(loaded, points([]), query(analysis="chart", kind="rent_reported", months="since_2017",
                     chart={"kind": "line", "x": "time", "y": "price_wan_ping", "scope": "district"}), PLACE, TODAY)
    assert result["chart"]["grain"] == "year" and result["chart"]["y_unit"] == "元/坪/月"
    assert result["chart"]["rows"][0]["x"] == "2017"
    assert result["chart"]["rows"][0]["y"] == 1200
    assert result["chart"]["rows"][0]["n"] == 5 and result["chart"]["n"] == 6


RENT_AREA_PING = 28  # lease() default; the 0.01 and 0.5 萬元/坪 bounds then fall on whole 元 amounts
SPECIAL_REMARKS = (KIN, "租賃建物部分範圍，且未計入共有部分面積")
ORDINARY_REMARKS = ("", "租金總額含管理費；")
RENT_BOUND_TOTALS = [round(price * RENT_AREA_PING * 10_000) + step for price in PRICE_RANGE["rent"] for step in (-1, 0, 1)]
AMOUNT = st.one_of(st.sampled_from(RENT_BOUND_TOTALS), st.integers(min_value=1, max_value=300_000))


# The lease() helper is 28 ping, so the rent bounds in won are 100 × 28 and 5,000 × 28; try each bound ±1.
RENT_EDGES = [bound + step for bound in (round(PRICE_RANGE["rent"][0] * 10_000 * 28),
                                         round(PRICE_RANGE["rent"][1] * 10_000 * 28)) for step in (-1, 0, 1)]


# Each example is a dbt build, so the bounds and their outside neighbours share one example and few others run.
@settings(deadline=None, max_examples=3)
@example(leases=[(edge, special) for edge in RENT_EDGES for special in (False, True)])
@given(leases=st.lists(st.tuples(st.one_of(st.sampled_from(RENT_EDGES), st.integers(min_value=1, max_value=200_000)),
                                 st.booleans()), min_size=1, max_size=8))
def test_every_lease_is_kept_or_counted_as_left_out(leases):
    rows = [lease(i, f"L{i}", **{"總額元": str(total), "備註": KIN if special else ""})
            for i, (total, special) in enumerate(leases)]
    with tempfile.TemporaryDirectory() as directory:
        mains, archives, rents = sources(Path(directory), rows)
        loaded = silver_book(mains, archives, TODAY, rents=rents)
    low, high = PRICE_RANGE["rent"]
    area_sqm = float(str(28 * SQM_PER_PING))
    # Independent fate per lease: None when kept, otherwise the reason it is left out.
    fates = []
    for total, special in leases:
        price = (total / 10_000) / (area_sqm / PING_SQM)
        fates.append("special" if special else None if low <= price <= high else "price_range")
    kept_totals = sorted(round(total / 10_000, 6) for (total, _special), fate in zip(leases, fates) if fate is None)
    left_out = sorted(fate for fate in fates if fate is not None)
    found = rents_of(loaded)
    assert sorted(round(v, 6) for v in found["total_wan"].to_list()) == kept_totals
    assert sorted(loaded.excluded.filter(pl.col("kind") == "rent")["reason"].to_list()) == left_out
    assert found.height + len(left_out) == len(leases)
