"""統計與圖表｜落釘後的摘要和問答算的是同一批成交：1 公里內、2017 年起、有座標的成屋；預售屋另列一條。

The summary shown as soon as a pin is placed: the same located deals the chat counts.
"""
from datetime import date

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings, strategies as st

import app.analysis_query as analysis_query
import app.p0b as p0b
from app.analysis_query import LiveAnalysis, analyze
from app.pin_overview import overview as history
from test_analysis_query import DEALS, PLACE, TODAY, X, Y, POINTS, book, deal, points, query
from test_p0b_service import ORIGIN, live_world


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setattr(analysis_query, "locate_pin", lambda boundary, lon, lat: PLACE if lon > 121 else None)
    monkeypatch.setattr(LiveAnalysis, "_points", lambda *_: (points(), None))
    monkeypatch.setattr(LiveAnalysis, "_book", lambda self, today: book())
    return LiveAnalysis(None, None)


def test_overview_counts_every_building_type_within_one_kilometre(live):
    result = live.overview(121.5, 25.0, TODAY)
    # D1 and D6 at 100 m (one site), D7 at 500 m, D2 at 900 m; D3 at 1,001 m and the two without a point are out.
    assert (result["n"], result["sites"], result["latest_trade_date"]) == (4, 3, "2026-10-01")
    assert sum(f["properties"]["n"] for f in result["points"]["features"]) == 4
    assert len(result["range"]["features"]) == 1
    years = {row["year"]: row for row in result["years"]}
    assert [row["year"] for row in result["years"]] == list(range(2017, 2027))
    assert (years[2026]["n"], years[2026]["mean"]) == (3, 86.7)                        # 60, 80 and 120
    assert years[2026]["lower"] is None                                                # fewer than 5 deals
    assert (years[2025]["n"], years[2025]["mean"]) == (1, 50.0)                       # 50, on 2025-12-09
    assert years[2024]["n"] == 0 and years[2024]["mean"] is None


def test_overview_and_chat_count_the_same_deals(live):
    chat = analyze(book(), points(), query(months=60), PLACE, TODAY)
    assert live.overview(121.5, 25.0, TODAY)["n"] == chat["scopes"]["nearby"]["n"]


def test_overview_draws_presale_as_a_second_history(live, monkeypatch):
    presale = [deal(20 + i, "信義區", "highrise", date(2024, 2, 1), 2000, 70 + 10 * i, None, "presale") for i in range(3)]
    monkeypatch.setattr(LiveAnalysis, "_book", lambda self, today: book(DEALS + presale))
    near = [("r1", str(20 + i), X + 100, Y) for i in range(2)] + [("r1", "22", X + 5000, Y)]
    monkeypatch.setattr(LiveAnalysis, "_points", lambda *_: (points(POINTS + near), None))
    result = live.overview(121.5, 25.0, TODAY)
    assert (result["n"], result["sites"], result["latest_trade_date"]) == (4, 3, "2026-10-01")     # unchanged by presale
    assert sum(f["properties"]["n"] for f in result["points"]["features"]) == 4
    assert result["presale"]["n"] == 2
    assert result["presale"]["latest_trade_date"] == "2024-02-01"
    by_year = {row["year"]: row for row in result["presale"]["years"]}
    assert list(by_year) == [row["year"] for row in result["years"]]
    assert (by_year[2024]["n"], by_year[2024]["mean"]) == (2, 75.0)
    assert by_year[2026]["n"] == 0 and by_year[2026]["mean"] is None
    assert by_year[2024]["lower"] is None                                                         # presale has no band


def test_overview_outside_the_supported_area(live):
    assert live.overview(120.2, 23.0, TODAY) is None


def row(day, price, group):
    return {"trade_date": day, "price_wan_ping": price, "x": X, "y": Y, "location_group": group}


def test_yearly_mean_pools_uneven_quarters_instead_of_averaging_them():
    # Two January deals (20 and 40) and one July deal (120): pooled mean 60. Averaging quarterly medians would give 75.
    rows = [row(date(2025, 1, 20), 20.0, "a"), row(date(2025, 1, 25), 40.0, "b"), row(date(2025, 7, 1), 120.0, "c")]
    result = history(rows, X, Y, date(2026, 12, 14), [row(date(2025, 4, 1), 101.0, "p")])
    assert result["years"][-2] == {"year": 2025, "n": 3, "sites": 3, "mean": 60.0, "lower": None, "upper": None}
    assert result["years"][-1]["n"] == 0 and result["years"][-1]["mean"] is None
    assert result["presale"]["years"][-2]["mean"] == 101.0


def test_history_starts_in_2017_and_keeps_gaps():
    years = history([], X, Y, date(2026, 12, 14), [])["years"]
    assert [row["year"] for row in years] == list(range(2017, 2027))
    assert all("partial" not in row for row in years)
    assert all(row["n"] == 0 and row["mean"] is None for row in years)


def test_resale_band_is_p10_to_p90_and_presale_has_none():
    rows = [row(date(2025, 3, 1), price, "one site") for price in (50.0, 10.0, 30.0, 20.0, 40.0)]
    result = history(rows, X, Y, date(2026, 12, 14), rows)
    entry = result["years"][-2]
    assert (entry["lower"], entry["upper"]) == (14.0, 46.0)      # 0.4 of a step in from each end
    assert result["presale"]["years"][-2]["lower"] is None


@given(st.lists(st.floats(2, 500), min_size=1, max_size=40))
def test_resale_band_needs_five_deals_and_leaves_a_tenth_out_on_each_side(prices):
    entry = history([row(date(2025, 3, 1), price, "one site") for price in prices], X, Y, date(2026, 12, 14), [])["years"][-2]
    if len(prices) < 5:
        assert entry["lower"] is None and entry["upper"] is None
        return
    assert min(prices) - 0.051 <= entry["lower"] <= entry["upper"] <= max(prices) + 0.051
    assert sum(price < entry["lower"] - 0.051 for price in prices) <= 0.1 * (len(prices) - 1) + 1
    assert sum(price > entry["upper"] + 0.051 for price in prices) <= 0.1 * (len(prices) - 1) + 1


def test_overview_endpoint(tmp_path):
    prepared, source, _ = live_world(tmp_path)
    body = {"longitude": 121.5, "latitude": 25.0}

    def client(pin_overview):
        app = p0b.create_app(source, prepared, pin_overview=pin_overview)
        return TestClient(app, base_url=ORIGIN["Origin"])

    def broken(*_):
        raise RuntimeError("/secret/path")

    with client(lambda lon, lat, today: {"n": 1} if lon > 121 else None) as session:
        assert session.post("/api/pin-overview", headers=ORIGIN, json=body).json() == {"status": "ok", "n": 1}
        outside = session.post("/api/pin-overview", headers=ORIGIN, json=body | {"longitude": 120.2})
        assert outside.status_code == 200 and outside.json() == {"status": "outside"}
        assert session.post("/api/pin-overview", json=body).status_code == 403
        for bad in ({"longitude": 191}, {"latitude": None}, {"building_type": "highrise"}):
            assert session.post("/api/pin-overview", headers=ORIGIN, json=body | bad).status_code == 422
    for pin_overview in (None, broken):
        with client(pin_overview) as session:
            response = session.post("/api/pin-overview", headers=ORIGIN, json=body)
            assert response.status_code == 503 and "secret" not in response.text


def test_live_overview_filters_pre_2017_and_unlocated_deals(live, monkeypatch):
    rows = [deal(i, "信義區", "highrise", day, 1200, price, market=market)
            for i, day, price, market in [(1, date(2016, 12, 31), 100, "resale"),
                (2, date(2017, 1, 1), 40, "resale"), (3, date(2017, 6, 5), 60, "resale"),
                (4, date(2017, 4, 3), 75, "presale"), (5, date(2017, 3, 1), 99, "resale")]]
    located = points([("r1", str(i), X + 50, Y) for i in range(1, 5)])
    monkeypatch.setattr(LiveAnalysis, "_book", lambda *_: book(rows, ()))
    monkeypatch.setattr(LiveAnalysis, "_points", lambda *_: (located, None))
    result = live.overview(121.5, 25.0, TODAY)
    assert result["n"] == 2 and result["years"][0]["mean"] == 50
    assert result["latest_trade_date"] == "2017-06-05"
    assert result["presale"]["years"][0]["mean"] == 75
    assert result["presale"]["latest_trade_date"] == "2017-04-03"


# Overview: 1 km, from HISTORY_START through today. Chat: query(months="since_2017") maps to HISTORY_START through today.
RADIUS = 1000
SHARED_START = date(2017, 1, 1)
AXIS_AND_OUTSIDE = [(1000, 0), (-1000, 0), (0, 1000), (0, -1000), (1001, 0), (-1001, 0), (0, 1001), (0, -1001)]
OFFSET = st.one_of(st.sampled_from(AXIS_AND_OUTSIDE), st.tuples(st.integers(-1500, 1500), st.integers(-1500, 1500)))
RESALE_DEAL = st.tuples(
    st.one_of(st.sampled_from([SHARED_START, TODAY]), st.dates(min_value=SHARED_START, max_value=TODAY)),
    st.sampled_from(["apartment", "midrise", "highrise"]),
    st.integers(20, 200),
    st.one_of(st.none(), OFFSET),  # None: a resale deal without a point
)


@settings(deadline=None, max_examples=25)
@given(st.lists(RESALE_DEAL, max_size=30))
def test_overview_and_chat_count_the_same_deals_for_any_book(rows):
    deals = [deal(i, "信義區", kind, day, 1000, price) for i, (day, kind, price, _offset) in enumerate(rows, start=1)]
    located = [("r1", str(i), X + offset[0], Y + offset[1])
               for i, (_day, _kind, _price, offset) in enumerate(rows, start=1) if offset is not None]
    inside = [day for day, _kind, _price, offset in rows
              if offset is not None and offset[0] ** 2 + offset[1] ** 2 <= RADIUS ** 2 and SHARED_START <= day <= TODAY]
    frame = book(deals, extra_members=())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(analysis_query, "locate_pin", lambda boundary, lon, lat: PLACE if lon > 121 else None)
        patch.setattr(LiveAnalysis, "_points", lambda *_: (points(located), None))
        patch.setattr(LiveAnalysis, "_book", lambda self, today: frame)
        live = LiveAnalysis(None, None)
        overview_n = live.overview(121.5, 25.0, TODAY)["n"]
    chat = analyze(frame, points(located), query(months="since_2017"), PLACE, TODAY)
    assert overview_n == chat["scopes"]["nearby"]["n"] == len(inside)
