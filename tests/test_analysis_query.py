"""統計與圖表｜成交筆數與中位數和人工算好的答案一致，附上的 SQL 重跑會得到同樣筆數；樣本太少不給中位數，預售與特殊交易不混入成屋統計。

Acceptance tests for app.analysis_query. Expected values are worked out by hand.
"""
import hashlib
import json
import tempfile
from contextlib import closing
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from app.analysis_query import (DEAL_SCHEMA, EXCLUDED_SCHEMA, MIN_MEDIAN_N, MIN_SAMPLE_N, DealBook, analyze,
                                locate_pin, open_connection)
from scripts.moa_villages import BuildError, load_boundary
from scripts.pin_valuation_data import COUNTIES
from test_p0b_data import P_NONE, P_V1, boundary, wgs
from test_silver_build import silver_book

TODAY = date(2026, 12, 10)
X, Y = 304000.0, 2771000.0
PLACE = {"x": X, "y": Y, "county": "臺北市", "town": "信義區"}
ALL = ["apartment", "midrise", "highrise"]
SQM_PER_PING = 400 / 121


def deal(i, town, kind, day, total, price, age=10.0, market="resale"):
    return {"deal_id": i, "county": "臺北市", "town": town, "building_type": kind, "trade_date": day,
            "total_wan": float(total), "price_wan_ping": float(price), "area_ping": 30.0, "rooms": 3, "age_years": age, "kind": market}


DEALS = [
    deal(1, "信義區", "highrise", date(2026, 10, 1), 1200, 60),
    deal(2, "信義區", "highrise", date(2026, 9, 1), 1500, 80),
    deal(3, "信義區", "apartment", date(2026, 8, 1), 1800, 70),
    deal(4, "信義區", "midrise", date(2026, 7, 1), 2000, 100),
    deal(5, "信義區", "midrise", date(2026, 6, 1), 1000, 90),
    deal(6, "信義區", "highrise", date(2025, 12, 9), 900, 50),   # one day before the 12-month window
    deal(7, "大安區", "highrise", date(2026, 10, 1), 3000, 120),  # other district, inside 1 km
]
POINTS = [("r2", "9", X + 100, Y), ("r1", "2", X + 900, Y), ("r1", "3", X + 1001, Y),
          ("r1", "6", X + 100, Y), ("r1", "7", X + 500, Y)]


def book(deals=DEALS, extra_members=((1, "r2", "9"),), excluded=()):
    """Deal i is row i of release r1. Deal 1 also appears as row 9 of release r2, and only that row has a point."""
    members = [(d["deal_id"], "r1", str(d["deal_id"])) for d in deals] + list(extra_members)
    return DealBook(
        deals=pl.DataFrame(deals, schema=DEAL_SCHEMA),
        members=pl.DataFrame(members, schema=["deal_id", "release", "row_id"], orient="row"),
        excluded=pl.DataFrame(list(excluded), schema=EXCLUDED_SCHEMA, orient="row"),
        releases=2, captured_on=date(2026, 11, 24))


def points(rows=POINTS):
    return pl.DataFrame(rows, schema={"release": pl.String, "row_id": pl.String, "x": pl.Float64, "y": pl.Float64},
                        orient="row")


def query(**changes):
    return {"analysis": "summary", "months": 12, "building_types": ALL, "radius_m": 1000, "budget_wan": None,
            "area_ping": None, "age_years": None, "rooms": None, "floor": None, "total_floors": None, **changes}


def run(**changes):
    return analyze(book(), points(), query(**changes), PLACE, TODAY)


def test_summary_matches_the_hand_worked_sample():
    result = run()
    assert result["window"] == {"start": "2025-12-10", "end": "2026-12-10"}
    nearby, district = result["scopes"]["nearby"], result["scopes"]["district"]
    assert nearby["n"] == 3 and nearby["median"] is None and nearby["flag"] == "樣本不足"
    assert nearby["label"] == "圖釘 1 公里內有座標的成交"
    assert district["n"] == 5 and district["located"] == 3 and district["label"] == "臺北市信義區"
    assert (district["p25"], district["median"], district["p75"]) == (70.0, 80.0, 90.0)
    assert district["flag"] == "樣本不足"          # 5 <= n < 20: median shown, still flagged
    assert result["coverage"] == pytest.approx(0.6)
    assert result["missing_age"] == 0 and result["excluded"] == 0
    assert result["presale"] == {"nearby": {"n": 0, "median": None}, "district": {"n": 0, "median": None}}
    assert result["latest_trade_date"] == "2026-10-01"
    json.dumps(result)                             # everything, including SQL parameters, is JSON


def test_evidence_sql_reproduces_the_displayed_numbers():
    result = run()
    entry = result["sql"][0]
    assert entry["name"] == "summary"
    with closing(open_connection(book(), points())) as con:
        rows = con.execute(entry["sql"], entry["params"]).fetchall()
    assert {row[0]: row[1] for row in rows} == {"nearby": 3, "district": 5}


def test_filters_change_the_population():
    assert run(building_types=["highrise"])["scopes"]["district"]["n"] == 2
    assert run(radius_m=500)["scopes"]["nearby"]["n"] == 2      # D1 at 100 m, D7 at exactly 500 m
    assert run(radius_m=500)["scopes"]["nearby"]["label"] == "圖釘 500 公尺內有座標的成交"
    assert run(months=13)["scopes"]["district"]["n"] == 6       # D6 enters


def test_trend_lists_every_quarter_for_both_scopes_and_withholds_thin_medians():
    chart = run(analysis="trend", months=60)["chart"]
    assert chart["kind"] == "line" and chart["title"] == "每季成交單價中位數" and chart["unit"] == "萬元/坪"
    assert chart["x"][0] == "2021-Q4" and chart["x"][-1] == "2026-Q4" and len(chart["x"]) == 21
    nearby, district = chart["series"]
    assert (nearby["scope"], nearby["name"]) == ("nearby", "圖釘 1 公里內有座標的成交")
    assert (district["scope"], district["name"]) == ("district", "臺北市信義區")
    by_quarter = dict(zip(chart["x"], district["n"]))
    assert by_quarter["2026-Q4"] == 1 and by_quarter["2026-Q3"] == 3 and by_quarter["2026-Q2"] == 1
    assert by_quarter["2025-Q4"] == 1 and by_quarter["2024-Q1"] == 0
    assert dict(zip(chart["x"], nearby["n"]))["2026-Q4"] == 2     # D1 and D7
    assert set(nearby["values"]) == set(district["values"]) == {None}


def test_trend_gives_a_median_to_quarters_with_enough_deals():
    many = [deal(i, "信義區", "highrise", date(2026, 8, 1), 1000 + i, 50 + i) for i in range(24)]
    located = points([("r1", str(i), X + i, Y) for i in range(24)])
    result = analyze(book(many, ()), located, query(analysis="trend"), PLACE, TODAY)
    for series in result["chart"]["series"]:
        values = dict(zip(result["chart"]["x"], series["values"]))
        assert values["2026-Q3"] == 61.5 and values["2026-Q2"] is None   # median of 50..73
    assert result["scopes"]["nearby"]["flag"] is None


def test_budget_share_is_inclusive_and_withheld_when_thin():
    result = run(analysis="budget", budget_wan=1500)
    assert result["scopes"]["district"]["share_within_budget"] == pytest.approx(0.6)
    assert result["scopes"]["nearby"]["share_within_budget"] is None   # n=3
    chart = result["chart"]
    assert chart["kind"] == "ecdf" and chart["scope"] == "district" and chart["budget_wan"] == 1500
    xs, fractions = zip(*chart["points"])
    assert xs[0] == 1000 and xs[-1] == 2000 and fractions[-1] == 1.0
    assert list(xs) == sorted(xs) and list(fractions) == sorted(fractions)


def test_place_without_deals_is_empty_not_an_error():
    for analysis in ("summary", "trend", "budget"):
        result = analyze(book(), points(), query(analysis=analysis, budget_wan=1500),
                         {"x": X + 50_000, "y": Y, "county": "新北市", "town": "烏來區"}, TODAY)
        assert result["scopes"]["nearby"]["n"] == result["scopes"]["district"]["n"] == 0
        assert result["coverage"] is None and result["chart"]["kind"] == "none"
        assert result["latest_trade_date"] is None


def source_row(row_id, record, **changes):
    return {"source_row_id": row_id, "source_area_description": "臺北市不動產買賣", "鄉鎮市區": "信義區",
            "交易標的": "房地(土地+建物)", "主要用途": "住家用", "建物型態": "住宅大樓(11層含以上有電梯)",
            "交易年月日": "1150801", "編號": record, "總價元": "20000000",
            "建物移轉總面積平方公尺": str(40 * SQM_PER_PING), "車位總價元": "0", "車位移轉總面積平方公尺": "0",
            "建築完成年月": "1050801", "建物現況格局-房": "3", "備註": "", **changes}


def write_batches(tmp_path, batches):
    mains, archives = [], []
    for i, rows in enumerate(batches):
        payload = f"archive {i}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        archive = tmp_path / f"sha256-{digest}.zip"
        archive.write_bytes(payload)
        archive.with_suffix(".json").write_text(json.dumps(
            {"downloaded_at_utc": f"2026-11-2{i}T04:00:00+00:00", "sha256": digest}))
        main = tmp_path / f"sha256-{digest}" / "main.parquet"
        main.parent.mkdir()
        pl.DataFrame([{**r, "source_release_id": main.parent.name} for r in rows]).write_parquet(main)
        mains.append(main)
        archives.append(archive)
    return mains, archives


@pytest.fixture
def sources(tmp_path):
    batches = [
        [source_row("1", "R1"), source_row("2", "R2", **{"建物型態": "公寓(5樓含以下無電梯)", "鄉鎮市區": "大安區"}),
         source_row("3", "R3", **{"建築完成年月": ""}),
         source_row("4", "R4", **{"source_area_description": "桃園市不動產買賣", "鄉鎮市區": "中壢區"}),
         source_row("5", "R5", **{"source_area_description": "澎湖縣不動產買賣", "鄉鎮市區": "馬公市"})],
        [source_row("1", "R1")],   # the same deal again in a later release
    ]
    return write_batches(tmp_path, batches)


def test_the_book_dedupes_keeps_apartments_and_counts_missing_age(sources):
    mains, archives = sources
    loaded = silver_book(mains, archives, TODAY, COUNTIES)
    deals = loaded.deals.sort("building_type")
    assert deals["building_type"].to_list() == ["apartment", "highrise", "highrise"]
    assert deals["town"].to_list() == ["大安區", "信義區", "信義區"] and set(deals["county"]) == {"臺北市"}
    assert deals["total_wan"].to_list() == [2000.0] * 3
    assert deals["price_wan_ping"].to_list() == pytest.approx([50.0] * 3)
    assert loaded.members.height == 4              # R1 twice, R2 and R3 once
    assert deals.filter(pl.col("age_years").is_null())["kind"].to_list() == ["resale"]   # R3: no completion date
    assert loaded.releases == 2 and loaded.captured_on == date(2026, 11, 21)
    result = analyze(loaded, points([]), query(), PLACE, TODAY)
    assert result["scopes"]["district"]["n"] == 2 and result["coverage"] == 0.0
    assert result["missing_age"] == 1


def test_the_book_covers_the_main_island_by_default(sources):
    deals = silver_book(*sources, TODAY).deals
    assert set(deals.select("county", "town").rows()) == {("臺北市", "信義區"), ("臺北市", "大安區"), ("桃園市", "中壢區")}


def test_locate_pin_uses_village_boundaries(tmp_path, monkeypatch):
    prepared = load_boundary(boundary(tmp_path / "boundary"))
    place = locate_pin(prepared, *wgs(*P_V1))
    assert (place["county"], place["town"]) == ("臺北市", "中正區")
    assert place["x"] == pytest.approx(P_V1[0], abs=0.01) and place["y"] == pytest.approx(P_V1[1], abs=0.01)
    assert locate_pin(prepared, *wgs(*P_NONE)) is None


def test_pin_outside_taipei_and_in_a_city_filed_without_districts(tmp_path):
    prepared = load_boundary(boundary(tmp_path / "boundary"))

    def place_in(county, town):
        table = prepared.table.with_columns(pl.lit(county).alias("county"), pl.lit(town).alias("town"))
        return locate_pin(replace(prepared, table=table), *wgs(*P_V1))

    taichung, hsinchu = place_in("臺中市", "西屯區"), place_in("新竹市", "東區")
    assert (taichung["county"], taichung["town"]) == ("臺中市", "西屯區")
    assert (hsinchu["county"], hsinchu["town"]) == ("新竹市", "新竹市")     # the deals carry no district
    deals = [{**deal(1, "新竹市", "highrise", date(2026, 10, 1), 1200, 60), "county": "新竹市"}]
    district = analyze(book(deals, ()), points([]), query(), hsinchu, TODAY)["scopes"]["district"]
    assert (district["n"], district["label"]) == (1, "新竹市")


def test_presale_is_recognised_by_a_completion_after_the_trade(tmp_path):
    rows = [source_row("1", "BEFORE", **{"建築完成年月": "1150731"}), source_row("2", "SAME", **{"建築完成年月": "1150801"}),
            source_row("3", "AFTER", **{"建築完成年月": "1150802"}), source_row("4", "BLANK", **{"建築完成年月": ""}),
            source_row("5", "BROKEN", **{"建築完成年月": "1150000"}), source_row("6", "NOPRICE", **{"總價元": "0"})]
    payload = b"presale archive"
    digest = hashlib.sha256(payload).hexdigest()
    archive = tmp_path / f"sha256-{digest}.zip"
    archive.write_bytes(payload)
    archive.with_suffix(".json").write_text(json.dumps({"downloaded_at_utc": "2026-11-20T04:00:00+00:00"}))
    main = tmp_path / f"sha256-{digest}" / "main.parquet"
    main.parent.mkdir()
    # total_wan doubles as the record's name: the book does not keep record ids
    rows = [{**r, "總價元": r["總價元"] if r["編號"] == "NOPRICE" else str((i + 1) * 10_000_000)} for i, r in enumerate(rows)]
    pl.DataFrame([{**r, "source_release_id": main.parent.name} for r in rows]).write_parquet(main)
    deals = silver_book([main], [archive], TODAY).deals.sort("total_wan")
    # AFTER is a presale contract: the presale registers carry those, so the sales copy is dropped
    assert deals.select("total_wan", "age_years", "kind").rows() == [
        (1000.0, 0.0, "resale"), (2000.0, 0.0, "resale"), (4000.0, None, "resale"), (5000.0, None, "resale")]
    uncleaned = silver_book([main], [archive], TODAY, clean=False).deals.sort("total_wan")
    assert uncleaned.filter(pl.col("total_wan") == 3000.0)["kind"].to_list() == ["presale"]


def presale_mix(existing=5, presale=5):
    """One quarter, one district: existing homes at 20, 25, 30, 35, 40 and presale contracts at 50, 55, 60, 65, 70."""
    day = date(2026, 8, 1)
    homes = [deal(i, "信義區", "highrise", day, 1000, 20 + 5 * i) for i in range(existing)]
    return homes + [deal(100 + i, "信義區", "highrise", day, 2000, 50 + 5 * i, None, "presale") for i in range(presale)]


def test_presale_is_counted_apart_from_existing_homes():
    located = points([("r1", str(i), X + 100, Y) for i in (0, 1, 2, 3, 4, 100, 101)])
    result = analyze(book(presale_mix(), ()), located, query(), PLACE, TODAY)
    district, nearby = result["scopes"]["district"], result["scopes"]["nearby"]
    assert (district["n"], district["median"], nearby["n"], nearby["median"]) == (5, 30.0, 5, 30.0)   # not 45.0
    assert result["presale"] == {"nearby": {"n": 2, "median": None}, "district": {"n": 5, "median": 60.0}}
    assert result["coverage"] == 1.0 and result["missing_age"] == 0
    only = analyze(book(presale_mix(), ()), located, query(building_types=["apartment"]), PLACE, TODAY)
    assert only["presale"]["district"] == {"n": 0, "median": None}
    for analysis in ("by_type", "total_hist", "vs_district", "budget"):
        result = analyze(book(presale_mix(), ()), located, query(analysis=analysis, budget_wan=1500), PLACE, TODAY)
        assert result["scopes"]["district"]["n"] == 5, analysis
    assert result["scopes"]["district"]["share_within_budget"] == 1.0     # the presale deals cost 2,000


def test_trend_gives_district_presale_its_own_line():
    chart = analyze(book(presale_mix(), ()), points([]), query(analysis="trend"), PLACE, TODAY)["chart"]
    assert [(s["scope"], s["name"]) for s in chart["series"]] == [("district", "臺北市信義區"), ("presale", "臺北市信義區預售屋")]
    at = chart["x"].index("2026-Q3")
    assert [(s["n"][at], s["values"][at]) for s in chart["series"]] == [(5, 30.0), (5, 60.0)]
    thin = analyze(book(presale_mix(presale=4), ()), points([]), query(analysis="trend"), PLACE, TODAY)["chart"]["series"][1]
    assert thin["n"][at] == 4 and set(thin["values"]) == {None}
    alone = analyze(book(presale_mix(existing=0), ()), points([]), query(analysis="trend"), PLACE, TODAY)["chart"]
    assert [s["scope"] for s in alone["series"]] == ["presale"]


def test_homes_of_unknown_age_count_everywhere_except_where_age_matters():
    day = date(2026, 8, 1)
    homes = [deal(i, "信義區", "highrise", day, 1000, 50 + i, float(i)) for i in range(25)]
    unknown = [deal(100 + i, "信義區", "highrise", day, 1000, 500, None) for i in range(10)]
    data = book(homes + unknown, ())

    def ask(**changes):
        return analyze(data, points([]), query(**changes), PLACE, TODAY)

    assert ask()["scopes"]["district"]["n"] == 35 and ask()["missing_age"] == 10
    age = ask(analysis="age_price")
    assert age["age_price"] == {"correlation": 1.0, "n": 25, "scope": "district"}
    assert len(age["chart"]["points"]) == 25 and all(None not in point for point in age["chart"]["points"])
    assert ask(analysis="new_build")["new_build"]["recent"] == {"n": 25, "mean": 62.0, "new_share": 0.12}
    assert ask(analysis="estimate", building_types=["highrise"], area_ping=30.0, age_years=2.0, rooms=3)["comparables"]["n"] == 8
    none = analyze(book(unknown, ()), points([]), query(analysis="age_price"), PLACE, TODAY)
    assert none["age_price"]["n"] == 0 and none["chart"] == {"kind": "none"}


KIN = "親友、員工、共有人或其他特殊關係間之交易；"


def test_special_deals_and_impossible_prices_never_enter_the_book(tmp_path):
    ping = lambda n: str(n * SQM_PER_PING)
    mains, archives = write_batches(tmp_path, [
        [source_row("1", "KEEP", **{"備註": "陽台外推；含傢俱設備費；"}),
         source_row("2", "KIN", **{"備註": KIN}),
         source_row("3", "TWICE"),                                                  # flagged only in the later release
         source_row("4", "SPOUSE", **{"備註": "配偶換約；預售屋、或土地及建物分件登記案件；", "建築完成年月": "1160101"}),
         source_row("5", "CHEAP", **{"總價元": "790000"}),                           # 1.975 萬元/坪
         source_row("6", "TYPO", **{"建物移轉總面積平方公尺": ping(0.003)}),
         source_row("7", "LOW", **{"總價元": "800000"}),                             # exactly 2
         source_row("8", "HIGH", **{"總價元": "200000000"})],                        # exactly 500
        [source_row("1", "TWICE", **{"備註": "急買急賣；"})]])
    loaded = silver_book(mains, archives, TODAY)
    # SPOUSE completes after the trade: a presale contract, carried by the presale registers instead
    assert sorted(loaded.deals.select("total_wan", "kind").rows()) == [
        (80.0, "resale"), (2000.0, "resale"), (20000.0, "resale")]
    assert loaded.members.height == 3
    assert sorted(loaded.excluded["reason"].to_list()) == ["price_range", "price_range", "special", "special"]
    assert set(loaded.excluded.select("kind", "county", "town", "building_type", "trade_date").rows()) == {
        ("resale", "臺北市", "信義區", "highrise", date(2026, 8, 1))}


SEED = pl.read_csv(Path(__file__).resolve().parents[1] / "dbt/seeds/silver/silver_special_notes.csv")
ROLES = {role: tuple(SEED.filter(pl.col("role") == role)["note"]) for role in SEED["role"].unique(maintain_order=True)}


def test_the_special_notes_are_the_approved_list():
    assert ROLES == {
        "special": (
            "特殊關係", "親友", "親屬", "親等", "債權", "債務", "抵償", "瑕疵", "漏水", "海砂",
            "輻射", "非自然", "標讓售", "標售", "合建", "建商與地主", "都更", "未登記建物", "持分", "贈與", "部分範圍",
            "朋友", "凶宅", "事故屋", "民情風俗", "法拍", "拍定", "急售", "急賣",
            "向政府機關承購", "向政府機關申購", "國防部"),
        "kin": ("等親", "親戚", "親人", "兄弟", "姊妹", "姐妹", "兄妹", "姊弟", "姐弟", "父子", "母子", "父女", "母女"),
        "transfer": ("讓渡", "讓與", "原價轉讓", "平轉")}


NOTES = [("含贈與之交易", False), ("本案有漏水情形", False), ("含未登記建物；", False),
         ("二等親買賣", False), ("本案為親戚間買賣陽台外推；", False), ("兄弟間買賣", False), ("母女間過戶", False),
         ("朋友間買賣", False), ("陽台外推；受民情風俗因素影響；", False), ("凶宅", False), ("法拍後買回", False),
         ("賣方因故急售", False), ("向政府機關承購之案件。；", False), ("向政府機關申購之案件。", False),
         ("國防部眷村改建配售案件", False),
         ("母女讓渡，原價轉讓。", True), ("二等親平轉預售屋", True), ("父女間之讓與", True),   # a presale contract handed on
         ("母子讓渡，含漏水瑕疵", False), ("親友間讓渡", False), ("朋友間讓渡", False),            # another keyword still decides
         ("其他增建；", True), ("頂樓加蓋；", True), ("夫妻共同購買", True), (None, True),
         ("夫妻換約。預售屋、或土地及建物分件登記案件；", True), ("承租人購買", True), ("股東間買賣", True),
         ("陽台外推；其他增建；", True)]


def test_a_note_decides_whether_a_deal_is_ordinary(tmp_path):
    """One build for every note: each deal's total names it (500 萬 times its position)."""
    rows = [source_row(str(i), f"N{i}", **{"備註": note, "總價元": str((i + 1) * 5_000_000)})
            for i, (note, _kept) in enumerate(NOTES)]
    kept = set(silver_book(*write_batches(tmp_path, [rows]), TODAY).deals["total_wan"])
    assert kept == {(i + 1) * 500.0 for i, (_note, ordinary) in enumerate(NOTES) if ordinary}


SPECIAL_NOTES = ROLES["special"] + ROLES["kin"]
AROUND = st.text(st.characters(exclude_categories=["Cs", "Cc"]), max_size=8)


@settings(deadline=None, max_examples=2)   # each example is a dbt build that tries every keyword three times
@given(st.lists(st.tuples(AROUND, AROUND), min_size=3 * len(SPECIAL_NOTES), max_size=3 * len(SPECIAL_NOTES)))
def test_a_keyword_leaves_the_deal_out_whatever_stands_around_it(around):
    rows = [source_row(str(i), f"N{i}", **{"備註": before + note + after})
            for i, (note, (before, after)) in enumerate(zip(SPECIAL_NOTES * 3, around))]
    with tempfile.TemporaryDirectory() as directory:
        loaded = silver_book(*write_batches(Path(directory), [rows + [source_row("999", "KEEP")]]), TODAY)
    assert loaded.deals.height == 1 and loaded.excluded["reason"].to_list() == ["special"] * len(rows)


def test_a_release_without_notes_is_refused(tmp_path):
    row = source_row("1", "A")
    del row["備註"]
    with pytest.raises(BuildError):
        silver_book(*write_batches(tmp_path, [[row]]), TODAY)


def test_left_out_deals_are_counted_for_the_same_place_time_and_kind():
    day = date(2026, 5, 1)
    left_out = [("resale", "臺北市", "信義區", "highrise", day, "special"),
                ("resale", "臺北市", "信義區", "apartment", day, "price_range"),
                ("resale", "臺北市", "大安區", "highrise", day, "special"),
                ("presale", "臺北市", "信義區", "highrise", day, "special"),
                ("resale", "臺北市", "信義區", "highrise", date(2020, 1, 1), "special")]
    data = book(excluded=left_out)
    assert analyze(data, points(), query(), PLACE, TODAY)["excluded"] == 2
    assert analyze(data, points(), query(building_types=["highrise"]), PLACE, TODAY)["excluded"] == 1
    assert analyze(data, points(), query(kind="presale"), PLACE, TODAY)["excluded"] == 1


def test_one_parameter_switches_every_number_to_another_kind():
    located = points([("r1", str(i), X + 100, Y) for i in (0, 1, 2, 3, 4, 100, 101)])
    result = analyze(book(presale_mix(), ()), located, query(kind="presale"), PLACE, TODAY)
    district, nearby = result["scopes"]["district"], result["scopes"]["nearby"]
    assert (district["n"], district["median"], nearby["n"], nearby["median"]) == (5, 60.0, 2, None)
    assert result["coverage"] == pytest.approx(0.4)


def test_official_historical_presale_uses_contract_and_excludes_transfer_proxy(tmp_path):
    proxy = source_row("a:1", "PROXY", **{"交易年月日": "1060601", "建築完成年月": "1100101"})
    old = source_row("b:1", "CONTRACT", **{"交易年月日": "1060201", "建築完成年月": "",
                                           "source_area_description": "臺北市預售屋買賣"})
    other = source_row("b:2", "CANCELLED", **{"交易年月日": "1060301", "解約情形": "是"})
    paths, raw = write_batches(tmp_path, [[proxy], [old], [other]])
    loaded = silver_book(paths[:1], raw, TODAY, presales=paths[1:])
    assert loaded.deals.select("kind", "trade_date", "price_wan_ping").rows() == [
        ("presale", date(2017, 2, 1), 50.0)
    ]
    assert loaded.members["row_id"].to_list() == ["b:1"]


# Property tests. Expected values are counted in Python from the generated rows, never from the code under test.
RADII = [100, 500, 1000, 1500]
MONTHS = [1, 3, 6, 12, 24, 60]
OTHER_TOWN = "大安區"
AXIS_EDGES = [(sign * r, 0) for r in RADII for sign in (1, -1)] + [(0, sign * r) for r in RADII for sign in (1, -1)]  # exactly on a circle


def window_start(months: int) -> date:
    index = TODAY.year * 12 + TODAY.month - 1 - months
    return date(index // 12, index % 12 + 1, TODAY.day)  # TODAY is the 10th, so this day exists in every month


BOUNDARY_DAYS = [edge for m in MONTHS for edge in (window_start(m), window_start(m) - timedelta(days=1))] + [
    TODAY, TODAY + timedelta(days=1)]
DAYS = st.one_of(st.sampled_from(BOUNDARY_DAYS), st.dates(date(2024, 1, 1), date(2027, 6, 30)))
POINT = st.one_of(st.none(), st.tuples(st.integers(-1500, 1500), st.integers(-1500, 1500)), st.sampled_from(AXIS_EDGES))
ROW = st.fixed_dictionaries({
    "town": st.sampled_from([PLACE["town"], OTHER_TOWN]), "btype": st.sampled_from(ALL), "day": DAYS,
    "offset": POINT, "price": st.integers(20, 120).map(float)})
BOOK_ROWS = st.lists(ROW, min_size=2, max_size=40)


def make_book(rows):
    deals = [deal(i, r["town"], r["btype"], r["day"], 1000, r["price"]) for i, r in enumerate(rows, start=1)]
    located = [("r1", str(i), X + r["offset"][0], Y + r["offset"][1])
               for i, r in enumerate(rows, start=1) if r["offset"] is not None]
    return book(deals, extra_members=()), points(located)


def expected_n(rows, radius, months, types):
    dated = [r for r in rows if window_start(months) <= r["day"] <= TODAY and r["btype"] in types]
    nearby = [r for r in dated if r["offset"] is not None and r["offset"][0] ** 2 + r["offset"][1] ** 2 <= radius ** 2]
    district = [r for r in dated if r["town"] == PLACE["town"]]
    return {"nearby": len(nearby), "district": len(district)}


@settings(deadline=None, max_examples=40)
@given(rows=BOOK_ROWS, radius=st.sampled_from(RADII), months=st.sampled_from(MONTHS),
       types=st.lists(st.sampled_from(ALL), min_size=1, unique=True))
def test_any_book_replays_every_displayed_number(rows, radius, months, types):
    data, located = make_book(rows)
    result = analyze(data, located, query(radius_m=radius, months=months, building_types=types), PLACE, TODAY)
    expected = expected_n(rows, radius, months, types)
    assert {scope: result["scopes"][scope]["n"] for scope in ("nearby", "district")} == expected
    entry = result["sql"][0]
    assert entry["name"] == "summary"
    with closing(open_connection(data, located)) as con:
        replayed = {row[0]: row[1] for row in con.execute(entry["sql"], entry["params"]).fetchall()}
    assert replayed == expected


@settings(deadline=None, max_examples=40)
@given(rows=BOOK_ROWS, draws=st.data())
def test_narrowing_a_filter_never_adds_deals(rows, draws):
    data, located = make_book(rows)
    wide_radius = draws.draw(st.sampled_from(RADII))
    narrow_radius = draws.draw(st.sampled_from([r for r in RADII if r <= wide_radius]))
    wide_months = draws.draw(st.sampled_from(MONTHS))
    narrow_months = draws.draw(st.sampled_from([m for m in MONTHS if m <= wide_months]))
    wide_types = draws.draw(st.lists(st.sampled_from(ALL), min_size=1, unique=True))
    narrow_types = draws.draw(st.lists(st.sampled_from(wide_types), min_size=1, unique=True))
    wide = analyze(data, located, query(radius_m=wide_radius, months=wide_months, building_types=wide_types),
                   PLACE, TODAY)
    narrow = analyze(data, located, query(radius_m=narrow_radius, months=narrow_months, building_types=narrow_types),
                     PLACE, TODAY)
    for scope in ("nearby", "district"):
        assert narrow["scopes"][scope]["n"] <= wide["scopes"][scope]["n"], scope


QUARTER_DAYS = {"2025-Q4": date(2025, 10, 5), "2026-Q3": date(2026, 8, 5)}  # both inside the 60-month window


@settings(deadline=None, max_examples=40)
@given(total=st.one_of(st.sampled_from([18, 19, 20, 21, 22]), st.integers(1, 40)), draws=st.data())
def test_a_median_is_shown_exactly_when_the_sample_is_large_enough(total, draws):
    split = draws.draw(st.integers(0, total))  # deals in 2025-Q4; the rest are in 2026-Q3
    days = [QUARTER_DAYS["2025-Q4"]] * split + [QUARTER_DAYS["2026-Q3"]] * (total - split)
    deals = [deal(i, PLACE["town"], "highrise", day, 1000, float(50 + i)) for i, day in enumerate(days, start=1)]
    district_book = book(deals, extra_members=())
    summary = analyze(district_book, points([]), query(months=60), PLACE, TODAY)["scopes"]["district"]
    assert summary["n"] == total
    assert (summary["flag"] == "樣本不足") == (total < MIN_SAMPLE_N)
    assert (summary["median"] is None) == (total < MIN_MEDIAN_N)
    trend = analyze(district_book, points([]), query(analysis="trend", months=60), PLACE, TODAY)["chart"]
    series = next(s for s in trend["series"] if s["scope"] == "district")
    counts = dict(zip(trend["x"], series["n"]))
    assert counts["2025-Q4"] == split and counts["2026-Q3"] == total - split
    for label, value in zip(trend["x"], series["values"]):
        assert (value is None) == (counts[label] < MIN_MEDIAN_N), label


def test_points_keyed_by_deal_give_the_same_located_deals_as_release_rows():
    """The served build hands one point per deal (fct_located_deals); the view must equal the release-row path."""
    data, by_row = book(), points()
    with closing(open_connection(data, by_row)) as con:
        expected = con.execute("SELECT * FROM located_deals ORDER BY deal_id").fetchall()
        chosen = con.sql("SELECT deal_id, x, y FROM located_deals WHERE x IS NOT NULL").pl()
    with closing(open_connection(replace(data, members=data.members.head(0)), chosen)) as con:
        assert con.execute("SELECT * FROM located_deals ORDER BY deal_id").fetchall() == expected
