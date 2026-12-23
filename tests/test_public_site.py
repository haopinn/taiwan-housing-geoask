"""網站與公開範圍｜公開網站不送出單筆成交：不到 5 筆就不給價格統計；放進誘餌成交實測，它的地址、總價與位置不出現在任何回應。

The public instance sends aggregates only (north-star principle 8): no single deal, and every statistic has n >= 5.

The bait test builds a real synthetic Silver build with a few sparse deals that carry unmistakable values, starts the
service through main() with the public options, and looks for those values in everything the service answers.
"""
import json
import math
from collections import Counter
from contextlib import closing
from datetime import date

import polars as pl
import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings, strategies as st

import app.p0b as p0b
from app.analysis_chat import chart_finding
from app.analysis_query import analyze, hidden_bins, open_connection, public_curve
from app.charts import ChartRequest, create_chart
from app.pin_overview import TO_4326, overview as history
from scripts import build_silver
from scripts.moa_villages import load_boundary
from test_analysis_chat import patch
from test_analysis_query import PLACE, SQM_PER_PING, TODAY, X, Y, book, deal, points, query, source_row, write_batches
from test_p0b_data import P_V1, P_V2, boundary, geocode, wgs
from test_p0b_service import A, ORIGIN, FakeClassifier, live_world, located, silver

PUBLIC = "https://demo.example.test"
RECENT = date(2026, 6, 1)


# ---------- the map ----------

def cells_of(rows, tmp_path):
    prepared, _source, served = live_world(tmp_path, rows)
    return json.loads(p0b.SilverMap(served, prepared, public=True).view().body)


def test_a_cell_needs_five_deals_and_gives_their_count_and_median(tmp_path):
    five = [located(i, P_V1, price) for i, price in enumerate([10.0, 20.0, 30.0, 40.0, 50.0], 1)]
    body = cells_of(five, tmp_path)
    assert set(body) == {"revision", "boundary_version", "window", "count", "cells"} and body["count"] == 5
    assert body["window"] == {"start": "2023-12-03", "end": "2026-12-03"}
    [cell] = body["cells"]["features"]
    lon, lat = wgs(250250, 2770250)                                   # the centre of the 500 m cell, not a deal
    assert cell["properties"] == {"n": 5, "median": 30.0, "lon": pytest.approx(lon, abs=1e-5), "lat": pytest.approx(lat, abs=1e-5)}
    ring = cell["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and len(ring) == 5
    assert ring[0] == pytest.approx(list(wgs(250000, 2770000)), abs=1e-5)


def test_four_deals_or_deals_before_the_window_give_no_cell(tmp_path):
    four = [located(i, P_V1, 10.0 * i) for i in range(1, 5)]
    old = [located(9, P_V1, 50.0, year=2023)]                         # 2023-10-15, before the 36 months
    body = cells_of(four + old, tmp_path)
    assert body["cells"]["features"] == [] and body["count"] == 0


# ---------- histograms, scatter groups, the budget curve ----------

@pytest.mark.parametrize("counts, shown", [
    ([12, 3, 0, 2, 9], [12, None, 0, None, 9]),
    ([12, 3, 0, 9], [12, None, 0, None]),       # one hidden group could be worked out from the total: hide the next one
    ([3], [None]), ([12, 0, 9], [12, 0, 9]), ([9, 2], [None, None])])
def test_hidden_bins(counts, shown):
    assert [None if i in hidden_bins(counts) else n for i, n in enumerate(counts)] == shown


def chart(req, deals, **changes):
    with closing(open_connection(book(deals, ()), points([]))) as con:
        return create_chart(con, ChartRequest(scope="district", **req), query(**changes), PLACE, TODAY, public=True)


def homes(totals, kind="highrise"):
    return [deal(i, "信義區", kind, RECENT, total, 50 + i, float(i % 40)) for i, total in enumerate(totals, 1)]


def test_public_histogram_hides_thin_groups():
    totals = [100] * 12 + [600] * 3 + [1600] * 9
    result = chart({"kind": "hist", "x": "total_wan"}, homes(totals))
    assert [(r["n"], r["y"], r.get("few")) for r in result["rows"]] == [
        (12, 12, None), (None, None, True), (0, 0, None), (None, None, False)]
    assert result["n"] == 24 and "最多的區間是 0–500（12 件）" in chart_finding(result)
    thin = chart({"kind": "hist", "x": "total_wan"}, homes([100] * 3))
    assert thin["rows"][0]["few"] is True and chart_finding(thin) == "各組都少於 5 筆。"
    assert not any("沒有符合條件的成交" in warning for warning in thin["warnings"])


def test_public_histogram_refuses_groups_so_narrow_that_they_locate_single_deals():
    with pytest.raises(ValueError, match="分組太細"):
        chart({"kind": "hist", "x": "total_wan", "bin_width": 1}, homes([1000 + 7 * i for i in range(20)]))


def test_public_scatter_of_23_deals_is_four_groups():
    result = chart({"kind": "scatter", "x": "total_wan", "y": "price_wan_ping"}, homes(range(1000, 1023)))
    sizes = [row["n"] for row in result["rows"]]
    assert len(sizes) == 4 and set(sizes) <= {5, 6} and sum(sizes) == 23 == result["n"]
    assert "每點為至少 5 筆成交的中位數" in result["title"] and "一筆交易" not in chart_finding(result)
    assert result["rows"][0]["x"] == 1002.5                           # the median of the six smallest totals
    none = chart({"kind": "scatter", "x": "total_wan", "y": "price_wan_ping"}, homes(range(4)))
    assert none["rows"] == [] and none["n"] == 4 and "不足 5 筆" in chart_finding(none)


def test_public_curve_keeps_five_deals_between_neighbours_and_at_both_ends():
    fractions = [i / 50 for i in range(51)]
    assert public_curve([[f, f] for f in fractions], 19) == []
    assert [f for _v, f in public_curve([[f, f] for f in fractions], 20)] == [0.22, 0.5, 0.78]
    many = public_curve([[f, f] for f in fractions], 10_000)
    assert many == [[f, f] for f in fractions[1:-1]]


def run(deals, **changes):
    return analyze(book(deals, ()), points([]), query(**changes), PLACE, TODAY, public=True)


def test_new_build_is_withheld_for_a_thin_year_and_a_thin_group():
    def year(day, old, new):
        return [("highrise", day, 1000, 50, 10.0)] * old + [("highrise", day, 1000, 90, 1.0)] * new
    def result(*specs):
        return run([deal(i, "信義區", *spec) for i, spec in enumerate(specs)], analysis="new_build")
    before = date(2025, 6, 1)
    thin = result(*year(before, 4, 0), *year(RECENT, 20, 5))["new_build"]
    assert thin["previous"] == {"n": 4, "mean": None, "new_share": None} and thin["recent"]["mean"] == 58.0
    # 20 deals in each year, but one new build: the split would give away its price.
    single = result(*year(before, 20, 5), *year(RECENT, 24, 1))
    assert single["new_build"]["change"] is None and single["new_build"]["mix_effect"] is None
    assert single["chart"] == {"kind": "none"}
    assert result(*year(before, 20, 5), *year(RECENT, 20, 10))["new_build"]["change"] is not None


# ---------- the pin overview ----------

def pin_rows(n, year=2025, x=X, price=50.0):
    return [{"trade_date": date(year, 3, 1), "price_wan_ping": price + i, "x": x, "y": Y, "location_group": i} for i in range(n)]


def test_a_year_or_a_cell_with_four_deals_keeps_its_count_only():
    result = history(pin_rows(4) + pin_rows(5, 2026), X, Y, TODAY, pin_rows(4), public=True)
    assert result["years"][-2] == {"year": 2025, "n": 4, "sites": 4, "mean": None, "lower": None, "upper": None}
    assert result["years"][-1] == {"year": 2026, "n": 5, "sites": 5, "mean": 52.0, "lower": 50.4, "upper": 53.6}
    assert result["presale"]["years"][-2]["mean"] is None
    assert [f["properties"]["n"] for f in result["points"]["features"]] == [9]
    assert result["latest_trade_date"] == "2026-03-01" and result["presale"]["latest_trade_date"] is None
    assert history(pin_rows(4), X, Y, TODAY, [], public=True)["points"]["features"] == []


# ---------- invariants over any deals ----------

@settings(deadline=None, max_examples=40)
@given(st.lists(st.tuples(st.sampled_from(["apartment", "midrise", "highrise"]), st.integers(100, 9000)), max_size=70))
def test_every_public_group_has_at_least_five_deals(rows):
    deals = [deal(i, "信義區", kind, RECENT, total, 50, 5.0) for i, (kind, total) in enumerate(rows, 1)]
    colours = Counter(kind for kind, _total in rows)
    scatter = chart({"kind": "scatter", "x": "total_wan", "y": "area_ping", "color": "building_type"}, deals)
    assert all(row["n"] >= 5 for row in scatter["rows"])
    shown = Counter()
    for row in scatter["rows"]:
        shown[row["color"]] += row["n"]
    assert shown == Counter({kind: n for kind, n in colours.items() if n >= 5})
    assert all(n <= 20 for n in Counter(row["color"] for row in scatter["rows"]).values())
    ages = run(deals, analysis="age_price")["chart"]
    groups = [n for _age, _price, n in ages.get("points", [])]
    assert all(n >= 5 for n in groups) and sum(groups) == (len(rows) if len(rows) >= 5 else 0)
    bins = chart({"kind": "hist", "x": "total_wan"}, deals)["rows"]
    true = Counter(total // 500 for _kind, total in rows)
    hidden = [row for row in bins if row["n"] is None]
    assert all(row["n"] in (None, true[row["from"] // 500]) and row["n"] not in (1, 2, 3, 4) for row in bins)
    assert len(hidden) != 1 or len(true) == 1


@settings(deadline=None, max_examples=40)
@given(st.dictionaries(st.tuples(st.integers(0, 3), st.integers(0, 2)), st.lists(st.floats(5, 300), min_size=1, max_size=9), max_size=6))
def test_every_map_cell_has_at_least_five_deals_and_the_median_of_them(groups):
    places = [(cx, cy, price) for (cx, cy), prices in groups.items() for price in prices]
    rows = [located(i, (250100 + 500 * cx, 2770100 + 500 * cy), price) for i, (cx, cy, price) in enumerate(places)]
    body = p0b.cell_body(silver("b", rows).located, date(2026, 12, 3))
    kept = {key: sorted(prices) for key, prices in groups.items() if len(prices) >= 5}
    features = body["cells"]["features"]
    assert sorted(f["properties"]["n"] for f in features) == sorted(map(len, kept.values()))
    assert body["count"] == sum(map(len, kept.values()))
    for (cx, cy), prices in kept.items():
        lon, lat = TO_4326.transform(250250 + 500 * cx, 2770250 + 500 * cy)
        [found] = [f["properties"] for f in features if math.dist((f["properties"]["lon"], f["properties"]["lat"]), (lon, lat)) < 1e-4]
        middle = (prices[(len(prices) - 1) // 2] + prices[len(prices) // 2]) / 2
        assert found["n"] == len(prices) and found["median"] == pytest.approx(middle, abs=0.051)


# ---------- the whole public service, started through main() ----------

BAIT_WAN, BAIT_PRICE = 9876, 246.9        # total 萬元 and unit 萬元/坪 (40 坪) that nothing else has
BAIT_ROAD = "誘餌路"
CHARTS = [
    dict(kind="scatter", x="area_ping", y="total_wan"),
    dict(kind="scatter", x="total_wan", y="price_wan_ping", color="building_type"),
    dict(kind="scatter", x="total_wan / area_ping", y="age_years", scope="district"),
    dict(kind="hist", x="total_wan"), dict(kind="hist", x="price_wan_ping", scope="district"),
    dict(kind="hist", x="total_wan", bin_width=1), dict(kind="hist", x="total_wan", percent=True, bin_width=1000),
    dict(kind="line", x="time", y="price_wan_ping", stat="mean"), dict(kind="line", x="time", y="total_wan", grain="quarter"),
    dict(kind="line", x="time", y="total_wan", color="scope"), dict(kind="bars", x="building_type", y="total_wan", stat="p75"),
    dict(kind="bars", x="town", y="price_wan_ping"), dict(kind="bars", x="scope", y="total_wan"),
    dict(kind="bars", x="time", stat="count")]
ANALYSES = [patch(analysis=name) for name in ("summary", "trend", "by_type", "total_hist", "vs_district", "age_price", "new_build")] + [
    patch(analysis="budget", budget_wan=1500), patch(analysis="summary", kind="rent"),
    patch(analysis="estimate", building_types=["highrise"], area_ping=40, rooms=3, age_years=10),
    *(patch(analysis="chart", chart=spec) for spec in CHARTS)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """30 ordinary deals at P_V1 and two bait deals in the next district. Two, because the median of a group may legally
    be one deal's value (principle 8), and two extremes never sit in the middle of five."""
    root = tmp_path_factory.mktemp("public")
    prepared = load_boundary(boundary(root / "boundary"))
    rows, sites = [], []

    def add(place, town, wan, **more):
        i = len(rows)
        fields = {name: "" for name in p0b.DEAL_COLUMNS}
        fields.update(source_row(str(i), f"S{i}", 鄉鎮市區=town, 總價元=str(wan * 10000),
                                 單價元平方公尺=str(wan * 10000 / (40 * SQM_PER_PING)), **more))
        rows.append(fields)
        sites.append(place)

    for i in range(30):
        add(wgs(P_V1[0] + i % 5, P_V1[1]), "中正區", 1000 + 10 * i)
    bait = [wgs(P_V2[0] + 13 + 7.7 * i, P_V2[1]) for i in range(2)]
    for i, place in enumerate(bait):
        add(place, "大同區", BAIT_WAN, 土地位置建物門牌=f"臺北市大同區{BAIT_ROAD}{i + 1}號")
    mains, archives = write_batches(root, [rows])
    state = root / "state.sqlite3"
    geocode(state, [(mains[0].parent.name, str(i), *site) for i, site in enumerate(sites)])
    build_silver.build("app", TODAY, root / "silver", sources={"sales": mains, "presale": [], "rent": [], "history": []},
                       archives=archives, state=state, boundary=prepared, update_current=True, threads=1)
    deals = pl.read_parquet(build_silver.current_build(root / "silver") / "fct_deals.parquet")
    assert deals.filter(pl.col("total_wan") == BAIT_WAN).height == 2 and deals.height == 32      # the build kept the bait
    return root, prepared, bait


def started(world, monkeypatch, argv):
    """The app main() would serve: only the data locations, the model call and uvicorn are replaced."""
    root, prepared, _bait = world
    served = []
    monkeypatch.setattr(p0b, "load_boundary", lambda _path: prepared)
    source = p0b.SilverSource
    monkeypatch.setattr(p0b, "SilverSource", lambda: source(root / "silver"))
    trace = p0b.ChatTrace
    monkeypatch.setattr(p0b, "ChatTrace", lambda: trace(root / "p0b" / "chat_traces.sqlite"))
    monkeypatch.setattr(p0b, "taipei_today", lambda: TODAY)
    monkeypatch.setattr("app.analysis_query.record_pin", lambda *_: None)
    steps = {f"q{i}": step for i, step in enumerate(ANALYSES)}
    monkeypatch.setattr(p0b.qwen, "interpret_local", lambda question, _current: steps[question])
    monkeypatch.setattr(p0b, "interpret_question", lambda question, _current: steps[question])
    monkeypatch.setattr(p0b.uvicorn, "run", lambda app, **_kwargs: served.append(app))
    assert p0b.main(argv) == 0
    return served[0]


def replies(app, pin, dot):
    """Every data endpoint: the map, the villages, the deals at one dot, and at the pin its summary and every question."""
    out = {}
    with TestClient(app, base_url=ORIGIN["Origin"]) as client:
        out["overview"] = client.get("/api/overview")
        for code in (A, "1000102001"):
            out[f"scope {code}"] = client.get("/api/scope", params={"village_code": code})
            for question in ("count", "annual_median"):
                out[f"chat {code} {question}"] = client.post("/api/chat", headers=ORIGIN, json={"village_code": code, "question_id": question})
        at_dot, at_pin = ({"longitude": lon, "latitude": lat} for lon, lat in (dot, pin))
        out["deals"] = client.post("/api/deals", headers=ORIGIN, json=at_dot)
        out["pin"] = client.post("/api/pin-overview", headers=ORIGIN, json=at_pin)
        for i in range(len(ANALYSES)):
            out[f"ask {i}"] = client.post("/api/ask", headers=ORIGIN, json={**at_pin, "question": f"q{i}"})
    return out


def numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from numbers(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield float(value)


def leaks(responses, bait):
    """(endpoint, what) for every bait value found in a response."""
    found = []
    for name, response in responses.items():
        if response.status_code != 200:
            continue
        body = response.json()
        if name == "pin":  # the user counts the yearly lowest and highest price (n >= 5) as aggregates
            for year in body["years"]:
                assert year["n"] >= 5 or year["lower"] is year["upper"] is None
                year.pop("lower"), year.pop("upper")
        values = list(numbers(body))
        text = response.text
        found += [(name, "address")] * (BAIT_ROAD in text)
        found += [(name, "total")] * any(abs(v - BAIT_WAN) < 1 or abs(v - BAIT_WAN * 10000) < 1 for v in values)
        found += [(name, "price")] * any(abs(v - BAIT_PRICE) < 0.06 for v in values)
        found += [(name, "total in text")] * (f"{BAIT_WAN:,}" in text)
        found += [(name, "place")] * any(abs(v - lon) < 1e-6 for v in values for lon, _lat in bait)
    return found


PUBLIC_ARGS = ["--public-origin", PUBLIC, "--local-qwen"]


def test_the_public_service_never_sends_a_single_deal(world, monkeypatch):
    _root, _prepared, bait = world
    pin = wgs((P_V1[0] + P_V2[0]) / 2 - 60, P_V1[1])       # its own coordinate is echoed, so it is not a bait place
    responses = replies(started(world, monkeypatch, PUBLIC_ARGS), pin, bait[0])
    assert responses.pop("deals").status_code == 404
    refused = {name for name, response in responses.items() if response.status_code != 200}
    assert refused == set()
    assert leaks(responses, bait) == []
    answered = [r.json()["status"] for name, r in responses.items() if name.startswith("ask")]
    assert answered.count("clarify") <= 3 and answered.count("answered") >= len(ANALYSES) - 3


def test_the_bait_is_found_where_the_public_switch_is_missing(world, monkeypatch):
    _root, _prepared, bait = world
    pin = wgs((P_V1[0] + P_V2[0]) / 2 - 60, P_V1[1])
    with pytest.MonkeyPatch.context() as patched:
        private = replies(started(world, patched, ["--local-qwen"]), pin, bait[0])
    assert {"address", "total", "price", "place"} <= {what for _name, what in leaks(private, bait)}
    live = p0b.LiveAnalysis
    monkeypatch.setattr(p0b, "LiveAnalysis", lambda *args, public=False, **kwargs: live(*args, **kwargs))
    assert leaks(replies(started(world, monkeypatch, PUBLIC_ARGS), pin, bait[0]), bait)


def test_a_public_app_over_a_private_map_refuses_to_start(tmp_path):
    prepared, source, _ = live_world(tmp_path)
    with pytest.raises(ValueError, match="public"):
        p0b.create_app(source, prepared, FakeClassifier(), public_origin=PUBLIC)
