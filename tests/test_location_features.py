"""研究回測｜區位特徵只用估價日當天已通車的車站與已公布的資料；比較各組特徵時，每個設定都預測同一批成交。

Acceptance tests for research/location_features.py: point-in-time location features and the comparison that uses them.
"""
import json
import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from research import location_features as F
from scripts import tree_model as T
from test_tree_evaluation import synthetic

DAY = date(2024, 6, 15)
DATES = st.dates(min_value=date(2015, 1, 1), max_value=date(2027, 12, 31))


def sites(rows):
    return pl.DataFrame(rows, schema={"group": pl.String, "station_id": pl.String, "x": pl.Float64, "y": pl.Float64,
                                      "opened_on": pl.Date}, orient="row")


def points(xy):
    return pl.DataFrame({"x": [p[0] for p in xy], "y": [p[1] for p in xy]}, schema={"x": pl.Float64, "y": pl.Float64})


# ---- nearest open site ----

def test_the_nearest_site_is_one_that_was_open_on_the_day():
    stations = sites([("metro", "a", 0.0, 0.0, None), ("metro", "b", 300.0, 400.0, date(2024, 1, 1)),
                      ("metro", "c", 30.0, 40.0, date(2025, 1, 1))])
    found = F.nearest(points([(300.0, 400.0), (0.0, 30.0), (None, None)]), pl.Series([DAY, DAY, DAY]), stations)
    assert found.to_list()[:2] == [pytest.approx(0.0), pytest.approx(30.0)]      # c opens later, so a is nearer than c for row 2
    assert found.to_list()[2] is None or math.isnan(found.to_list()[2])         # no place, no distance
    near_c = points([(30.0, 45.0)])
    assert F.nearest(near_c, pl.Series([date(2024, 12, 31)]), stations).to_list() == [pytest.approx(math.dist((30, 45), (0, 0)))]
    assert F.nearest(near_c, pl.Series([date(2025, 1, 1)]), stations).to_list() == [pytest.approx(5.0)]   # open on its opening day


@settings(max_examples=80, deadline=None)
@given(st.lists(st.tuples(st.floats(0, 5000), st.floats(0, 5000), st.one_of(st.none(), DATES)), min_size=1, max_size=12),
       st.lists(st.tuples(st.floats(0, 5000), st.floats(0, 5000), DATES), min_size=1, max_size=12))
def test_nearest_equals_a_brute_force_search_on_any_day(site_rows, row_rows):
    stations = sites([("tra", str(i), x, y, opened) for i, (x, y, opened) in enumerate(site_rows)])
    found = F.nearest(points([(x, y) for x, y, _ in row_rows]), pl.Series([d for *_, d in row_rows]), stations).to_list()
    for (x, y, day), got in zip(row_rows, found):
        open_ = [math.dist((x, y), (sx, sy)) for sx, sy, opened in site_rows if opened is None or opened <= day]
        if open_:
            assert got == pytest.approx(min(open_), abs=1e-6)
        else:
            assert got is None or math.isnan(got)


# ---- editions ----

EDITIONS = pl.DataFrame({"dataset": ["moi_population"] * 3, "edition": ["11212", "11312", "11412"],
                         "published_on": [date(2024, 2, 1), date(2025, 2, 1), date(2026, 2, 1)], "basis": ["proxy"] * 3})


def test_the_edition_is_the_latest_one_already_published():
    found = F.pick_edition(pl.Series([date(2024, 1, 31), date(2024, 2, 1), date(2025, 6, 1), date(2030, 1, 1)]), EDITIONS, "moi_population")
    assert found.to_list() == [None, "11212", "11312", "11412"]


@settings(max_examples=80, deadline=None)
@given(st.lists(DATES, min_size=1, max_size=6, unique=True), st.lists(DATES, min_size=1, max_size=10))
def test_an_edition_is_never_used_before_it_was_published(published, days):
    editions = pl.DataFrame({"dataset": ["d"] * len(published), "edition": [str(i) for i in range(len(published))],
                             "published_on": published, "basis": ["proxy"] * len(published)})
    found = F.pick_edition(pl.Series(days), editions, "d").to_list()
    for day, got in zip(days, found):
        known = [(p, str(i)) for i, p in enumerate(published) if p <= day]
        assert got == (max(known)[1] if known else None)


# ---- village values ----

def context(**changes):
    villages = {
        "moi_population": pl.DataFrame({"edition": ["11212", "11312", "11312"], "village_code": ["v1", "v1", "v2"],
                                        "mean_age": [40.0, 41.0, 50.0], "dependency_ratio": [0.4, 0.41, 0.6]}),
        "moi_education": pl.DataFrame({"edition": ["112"], "village_code": ["v1"], "college_share": [0.3]}),
        "fia_income": pl.DataFrame({"edition": ["109"], "village_code": ["v1"], "income_median": [700.0]}),
    }
    towns = {
        "moi_population": pl.DataFrame({"edition": ["11212", "11312"], "county": ["臺北市"] * 2, "town": ["信義區"] * 2,
                                        "mean_age": [42.0, 43.0], "dependency_ratio": [0.45, 0.46]}),
        "moi_education": pl.DataFrame({"edition": ["112"], "county": ["臺北市"], "town": ["信義區"], "college_share": [0.25]}),
        "fia_income": pl.DataFrame({"edition": ["109"], "county": ["臺北市"], "town": ["信義區"], "income_median": [650.0]}),
    }
    editions = pl.concat([EDITIONS, pl.DataFrame({"dataset": ["moi_education", "fia_income"], "edition": ["112", "109"],
                                                  "published_on": [date(2024, 6, 30), date(2023, 9, 30)], "basis": ["proxy"] * 2})])
    base = {"rail": sites([("metro", "m", 0.0, 0.0, None), ("tra", "t", 1000.0, 0.0, None), ("hsr", "h", 0.0, 5000.0, None)]),
            "interchanges": pl.DataFrame({"freeway": ["國道1號"], "name": ["x"], "x": [0.0], "y": [2000.0], "opened_on": [None]},
                                         schema_overrides={"opened_on": pl.Date}),
            "editions": editions, "villages": villages, "towns": towns}
    return F.Context(**{**base, **changes})


def homes(codes):
    return pl.DataFrame({"county": ["臺北市"] * len(codes), "town": ["信義區"] * len(codes), "village_code": codes})


def test_a_village_value_comes_from_its_edition_and_a_missing_village_uses_its_town():
    found = F.village_values(homes(["v1", "v2", None, "v9"]), pl.Series([DAY, date(2025, 3, 1), date(2025, 3, 1), DAY]), context())
    assert found.columns == ["mean_age", "dependency_ratio", "college_share", "income_median"]
    assert found.row(0) == (40.0, 0.4, None, 700.0)           # 11312 and 112 are not published yet on 2024-06-15
    assert found.row(1) == (50.0, 0.6, 0.25, 650.0)           # v2 has a population figure; for the others its town stands in
    assert found.row(2) == (43.0, 0.46, 0.25, 650.0)          # no village: the town's figures
    assert found.row(3) == (42.0, 0.45, None, 650.0)          # an unknown village is treated like no village


def test_a_figure_published_later_never_changes_an_earlier_value():
    rows, days = homes(["v1", None]), pl.Series([DAY, DAY])
    before = F.village_values(rows, days, context())
    ctx = context()
    changed = {**ctx.villages, "moi_population": ctx.villages["moi_population"].with_columns(
        mean_age=pl.when(pl.col("edition") == "11312").then(99.0).otherwise("mean_age"))}
    assert F.village_values(rows, days, context(villages=changed)).equals(before)


# ---- zoning shares and sparsity ----

def pool(rows):
    return pl.DataFrame(rows, schema={"deal_id": pl.Int64, "kind": pl.String, "x": pl.Float64, "y": pl.Float64,
                                      "zone_group": pl.String, "available_on": pl.Date}, orient="row")


def test_zoning_shares_use_public_neighbours_within_500_metres_and_never_the_deal_itself():
    deals = pool([(1, "resale", 0.0, 0.0, "commercial", date(2024, 1, 1)),
                  (2, "resale", 100.0, 0.0, "residential", date(2024, 1, 1)),
                  (3, "resale", 0.0, 300.0, "mixed", date(2024, 5, 31)),
                  (4, "resale", 0.0, 400.0, "industrial", date(2024, 6, 1)),      # public from the month itself: left out
                  (5, "resale", 600.0, 0.0, "commercial", date(2024, 1, 1)),      # too far
                  (6, "rent", 0.0, 10.0, "commercial", date(2024, 1, 1)),         # not a home sale
                  (7, "resale", 0.0, 20.0, None, date(2024, 1, 1))])              # counted, but has no zone
    rows = pl.DataFrame({"deal_id": [1, 99, 50], "x": [0.0, 0.0, None], "y": [0.0, 0.0, None]},
                        schema={"deal_id": pl.Int64, "x": pl.Float64, "y": pl.Float64})
    found = F.zoning_shares(rows, pl.Series([DAY] * 3), deals)
    assert found.columns == ["commercial_share", "industrial_share", "neighbors"]
    assert found.row(0) == (pytest.approx(1 / 2), 0.0, 3)                 # 2, 3 and 7; itself excluded; 3 is mixed
    assert found.row(1) == (pytest.approx(2 / 3), 0.0, 4)
    assert found.row(2) == (None, None, None)


# ---- the whole feature set ----

FEATURES = {"rail": ["metro_m", "tra_m", "hsr_m"], "interchange": ["interchange_m"],
            "village": ["mean_age", "dependency_ratio", "college_share", "income_median"],
            "zoning": ["commercial_share", "industrial_share"]}


def test_the_feature_groups_are_the_approved_ones():
    assert F.FEATURES == FEATURES
    assert F.CONFIGS == ("base", "rail", "interchange", "village", "zoning", "all")
    assert F.SPARSITY == ((0, 9), (10, 49), (50, None))


def frame(n=3000):
    rows = synthetic(n, per_floor=0.03)
    codes = [None if x is None else ("v1" if i % 2 else "v2") for i, x in enumerate(rows["x"].to_list())]
    return rows.with_columns(village_code=pl.Series(codes, dtype=pl.String),
                             zone_group=pl.Series(["commercial" if i % 3 == 0 else "residential" for i in range(rows.height)]),
                             county=pl.lit("臺北市"), town=pl.lit("信義區"))


def test_features_have_every_column_and_respect_the_day():
    rows = frame(400)
    found = F.add_features(rows, pl.Series([DAY] * rows.height), context(), rows)
    assert found.columns == rows.columns + [c for group in FEATURES.values() for c in group] + ["neighbors"]
    located = found.filter(pl.col("x").is_not_null())
    assert located["metro_m"].drop_nulls().len() == located.height and found.filter(pl.col("x").is_null())["metro_m"].null_count() > 0
    assert found["mean_age"].null_count() == 0                            # everyone has a village or a town


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(T, "TREES", 30)


def test_the_base_column_is_the_served_model(small):
    rows = frame()
    origin, end = T.WINDOWS[2]
    known, test = T.split(rows, origin, end)
    clean = T.fence(known, known)
    model = T.fit(clean)
    test = T._known(T.fence(test, clean), model)
    expected = dict(zip(test["deal_id"].to_list(), np.exp(T.predict_log(model, test)).tolist()))
    found = F.evaluate(rows, "w2", context(), ("base",))
    assert sorted(found["deal_id"].to_list()) == sorted(expected)
    for deal, value in zip(found["deal_id"].to_list(), found["base"].to_list()):
        assert value == pytest.approx(expected[deal], rel=1e-9)
    assert found.columns == ["deal_id", "kind", "county", "place", "origin", "task", "actual", "neighbors", "base"]


def test_every_configuration_scores_the_same_deals_and_nothing_from_the_future_moves_them(small):
    rows = frame()
    found = F.evaluate(rows, "w2", context())
    assert found.columns[8:] == list(F.CONFIGS) and found.height > 100
    for name in F.CONFIGS:
        assert np.isfinite(found[name].to_numpy()).all() and (found[name].to_numpy() > 0).all(), name
    origin = T.WINDOWS[2][0]
    later = context(rail=pl.concat([context().rail, sites([("metro", "new", 200_100.0, 2_700_100.0, origin + timedelta(days=1))])]))
    cut = origin - timedelta(days=T.CAL_DAYS)
    unpublished = rows.with_columns(price_wan_ping=pl.when(pl.col("available_on") > cut).then(pl.col("price_wan_ping") * 1.5)
                                    .otherwise("price_wan_ping"))
    again = F.evaluate(unpublished, "w2", later)
    both = found.join(again, on="deal_id", suffix="_again")                # higher test prices may pass the fence differently
    assert both.height >= 0.9 * found.height
    for name in F.CONFIGS:                                                 # a station that opens after the valuation day is unknown
        assert np.allclose(both[name].to_numpy(), both[f"{name}_again"].to_numpy(), rtol=1e-12), name


def test_a_feature_that_matters_is_learnt(monkeypatch):
    """Prices fall with the straight-line distance to a station; trees on x and y need many splits for a circle, the distance
    column needs one, so the rail configuration should be clearly better."""
    monkeypatch.setattr(T, "TREES", 60)
    station = (206_000.0, 2_706_000.0)
    rows = frame(6000)
    distance = ((pl.col("x") - station[0]) ** 2 + (pl.col("y") - station[1]) ** 2).sqrt().clip(upper_bound=8000)
    rows = rows.with_columns(price_wan_ping=pl.when(pl.col("x").is_not_null())
                             .then(pl.col("price_wan_ping") * (-distance / 2000).exp()).otherwise("price_wan_ping"))
    ctx = context(rail=sites([("metro", "m", *station, None), ("tra", "t", 0.0, 0.0, None), ("hsr", "h", 0.0, 1.0, None)]))
    found = F.evaluate(rows, "w2", ctx, ("base", "rail"))
    near = rows.filter(pl.col("x") < 214_000)["deal_id"].to_list()        # the other synthetic cities lie 100 km away
    homes_ = found.filter((pl.col("kind") == "resale") & pl.col("deal_id").is_in(near))
    mape = {c: float((np.abs(homes_[c] - homes_["actual"]) / homes_["actual"]).mean()) for c in ("base", "rail")}
    assert mape["rail"] < 0.9 * mape["base"]


def test_the_summary_answers_by_group_kind_protocol_and_sparsity():
    rng = np.random.default_rng(0)
    parts = []
    for task, origin in (("w2", date(2026, 1, 1)), ("w0", date(2025, 1, 1)), ("spatial-0", date(2026, 1, 1))):
        n = 300
        actual = rng.uniform(20, 80, n)
        part = pl.DataFrame({"deal_id": np.arange(n), "kind": ["resale"] * 200 + ["presale"] * 50 + ["rent"] * 50,
                             "county": ["臺北市"] * n, "place": [f"臺北市{i % 20}" for i in range(n)], "origin": [origin] * n,
                             "task": [task] * n, "actual": actual, "neighbors": [i % 80 for i in range(n)]})
        part = part.with_columns(**{c: pl.Series(actual * (1 + rng.normal(0, 0.1 if c == "base" else 0.05, n))) for c in F.CONFIGS})
        parts.append(part)
    found = F.summarise(pl.concat(parts))
    json.dumps(found, allow_nan=False)
    homes_ = found["windows"]["all"]["resale"]
    assert homes_["n"] == 400 and set(homes_["configs"]) == set(F.CONFIGS)
    assert set(homes_["differences"]) == {f"{c}-base" for c in F.CONFIGS if c != "base"}
    assert homes_["differences"]["all-base"]["verdict"] == "better"
    assert set(found["windows"]) >= {"all", "2025", "2026", "w0", "w2"} and set(found["unseen"]) == {"spatial"}
    sparse = found["sparsity"]
    assert list(sparse) == ["0-9", "10-49", "50+"] and sum(sparse[k]["n"] for k in sparse) == 400
