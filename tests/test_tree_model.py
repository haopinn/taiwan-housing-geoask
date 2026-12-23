"""估價模型｜成屋、預售、租金共用一個模型，價格水準互不影響；匯出成 JSON 後預測與 scikit-learn 一致，沒見過的行政區或缺必要欄位時拒絕。

Acceptance tests for scripts.tree_model: one model for every kind of deal, exported to JSON, predicted with numpy only.
"""
import json
import math
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from scripts import tree_model
from scripts.tree_model import KINDS, TREES, _matrix, evaluate_trees, export, fit, predict_log, train

TYPES = ("highrise", "midrise", "apartment")
SCHEMA = {"county": pl.String, "town": pl.String, "building_type": pl.String, "kind": pl.String, "trade_date": pl.Date,
          "area_ping": pl.Float64, "rooms": pl.Int64, "age_years": pl.Float64, "price_wan_ping": pl.Float64,
          "x": pl.Float64, "y": pl.Float64, "floor": pl.Int64, "total_floors": pl.Int64}


def truth(kind, town, age, x):
    """Homes lose 1% a year and gain 10% a kilometre eastwards. Presale costs 35% more and has no place. Rents are a
    different unit, hardly age and follow prices half as steeply."""
    base = (4.5 if town == "信義區" else 3.8) + (0.0 if x is None else (x - 302_500) / 10_000)
    age = 20.0 if age is None else age
    return {"resale": base - 0.01 * age, "presale": base + 0.3, "rent": -2.4 + 0.5 * (base - 4.15) - 0.003 * age}[kind]


def homes(n=3000, seed=3, mix=("resale",), per_floor=0.0):
    rng, tall = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    rows = []
    for i in range(n):
        kind, town = mix[i % len(mix)], ("信義區", "內湖區")[(i // len(mix)) % 2]
        age = None if kind == "presale" or rng.random() < 0.1 else float(rng.uniform(0, 40))
        x = None if kind == "presale" or rng.random() < 1 / 3 else 300_000 + float(rng.uniform(0, 5000))
        total = int(tall.integers(5, 21))
        floor = int(tall.integers(1, total + 1))
        rows.append({"county": "臺北市", "town": town, "building_type": TYPES[int(rng.integers(3))], "kind": kind,
                     "trade_date": date(2023, 1, 1) + timedelta(days=int(rng.integers(0, 1000))),
                     "area_ping": float(rng.uniform(15, 60)), "rooms": int(rng.integers(1, 5)), "age_years": age,
                     "price_wan_ping": math.exp(truth(kind, town, age, x) + per_floor * (floor - 7) + float(rng.normal(0, 0.03))),
                     "x": x, "y": None if x is None else 2_770_000.0, "floor": floor, "total_floors": total})
    return pl.DataFrame(rows, schema=SCHEMA)


def target(**changes):
    return pl.DataFrame([{"county": "臺北市", "town": "信義區", "building_type": "highrise", "kind": "resale",
                          "trade_date": date(2025, 6, 1), "area_ping": 30.0, "rooms": 3, "age_years": 10.0,
                          "price_wan_ping": None, "x": 302_500.0, "y": 2_770_000.0, "floor": 7, "total_floors": 12,
                          **changes}], schema=SCHEMA)


def saved(value):
    return json.loads(json.dumps(value, allow_nan=False))


@pytest.fixture(scope="module")
def mixed():
    return fit(homes(12_000, mix=KINDS))


def test_exported_trees_predict_exactly_like_scikit_learn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 5))
    X[rng.random(X.shape) < 0.2] = np.nan
    y = np.where(np.isnan(X[:, 0]), 2.0, np.nan_to_num(X[:, 0])) + np.nan_to_num(X[:, 1]) ** 2 + rng.normal(0, 0.1, 5000)
    estimator = train(X, y, 100)
    fresh = rng.normal(scale=3, size=(1000, 5))
    fresh[rng.random(fresh.shape) < 0.3] = np.nan
    fresh[0], fresh[1], fresh[2] = np.nan, 1e12, -1e12
    for sample in (X, fresh):
        assert evaluate_trees(saved(export(estimator)), sample) == pytest.approx(estimator.predict(sample), abs=1e-9)


def test_a_split_on_missingness_alone_survives_json():
    X = np.array([[np.nan], [1.0]] * 500)                              # scikit-learn stores this threshold as infinity
    y = np.array([5.0, 1.0] * 500)
    exported = saved(export(train(X, y, 400)))
    assert evaluate_trees(exported, np.array([[np.nan], [1.0], [1e300]])) == pytest.approx([5, 1, 1], abs=1e-3)


def test_there_is_one_model_and_the_kind_is_a_parameter(mixed):
    assert KINDS == ("resale", "presale", "rent") and TREES == 400
    assert len(mixed["trees"]) == TREES and len(fit(homes(500), trees=7)["trees"]) == 7
    for kind, age, x in (("resale", 10.0, 302_500.0), ("presale", None, None), ("rent", 10.0, 302_500.0)):
        for town in ("信義區", "內湖區"):
            found = predict_log(mixed, target(kind=kind, town=town, age_years=age, x=x, y=None if x is None else 2_770_000.0))[0]
            assert found == pytest.approx(truth(kind, town, age, x), abs=0.07), (kind, town)
    # In one call, in any order.
    both = predict_log(mixed, pl.concat([target(kind="rent"), target()]))
    assert both[0] == predict_log(mixed, target(kind="rent"))[0] and both[1] == predict_log(mixed, target())[0]


def test_the_kind_changes_what_the_other_variables_do(mixed):
    def effect(kind, **pair):
        (name, (low, high)), = pair.items()
        return predict_log(mixed, target(kind=kind, **{name: high}))[0] - predict_log(mixed, target(kind=kind, **{name: low}))[0]

    assert effect("resale", age_years=(5.0, 35.0)) == pytest.approx(-0.30, abs=0.06)
    assert effect("rent", age_years=(5.0, 35.0)) == pytest.approx(-0.09, abs=0.06)
    assert effect("resale", x=(300_500.0, 304_500.0)) == pytest.approx(0.4, abs=0.08)
    assert effect("rent", x=(300_500.0, 304_500.0)) == pytest.approx(0.2, abs=0.08)


def test_one_kind_does_not_set_the_level_of_another():
    frame = homes(6000, mix=KINDS)
    dearer = frame.with_columns(pl.when(pl.col("kind") == "rent").then(pl.col("price_wan_ping") * 3).otherwise("price_wan_ping"))
    a, b = fit(frame, trees=300), fit(dearer, trees=300)
    moved = {k: predict_log(b, target(kind=k))[0] - predict_log(a, target(kind=k))[0] for k in KINDS}
    assert moved["rent"] == pytest.approx(math.log(3), abs=0.02)
    assert moved["resale"] == pytest.approx(0, abs=0.02) and moved["presale"] == pytest.approx(0, abs=0.02)


def test_the_model_round_trips_and_is_deterministic(mixed):
    assert predict_log(saved(mixed), target())[0] == predict_log(mixed, target())[0]
    frame = homes(600, mix=KINDS)
    assert fit(frame, trees=20) == fit(frame, trees=20)
    for blank in ({"age_years": None}, {"x": None, "y": None}, {"floor": None}, {"floor": None, "total_floors": None}):
        assert math.isfinite(predict_log(mixed, target(**blank))[0])
    assert len(predict_log(mixed, target().clear())) == 0


def test_the_two_learners_are_the_approved_ones():
    assert (tree_model.TREES, tree_model.LEAVES, tree_model.MIN_LEAF, tree_model.FLOOR_HIDDEN) == (400, 255, 20, 0.3)
    assert (tree_model.ONLINE_TREES, tree_model.ONLINE_LEAVES, tree_model.ONLINE_MIN_LEAF) == (800, 31, 40)
    frame = homes(9000)
    leaves = lambda model: max(sum(f == -1 for f in tree["feature"]) for tree in model["trees"])
    new, online = fit(frame, trees=5), fit(frame, trees=5, online=True)
    assert 31 < leaves(new) <= 255 and leaves(online) <= 31
    assert new["floors"] is True and "floors" not in online
    assert len(fit(homes(300), online=True)["trees"]) == 800


def test_a_model_published_before_floors_reads_no_floor():
    """The champion before this change has twelve columns and no `floors` flag; it must price exactly as it did."""
    frame = homes(4000, mix=KINDS, per_floor=0.02)
    old, sample = saved(fit(frame, trees=40, online=True)), homes(300, seed=9, mix=KINDS)
    expected = evaluate_trees(old, _matrix(sample, old["towns"], old["own"])) + [old["kinds"][k] for k in sample["kind"]]
    assert _matrix(sample, old["towns"], old["own"]).shape == (300, 12)
    assert (predict_log(old, sample) == expected).all()
    assert (predict_log(old, sample.drop("floor", "total_floors")) == expected).all()
    higher = sample.with_columns(floor=pl.lit(20, pl.Int64), total_floors=pl.lit(20, pl.Int64))
    assert (predict_log(old, higher) == expected).all()


def test_the_floor_moves_the_price_and_a_hidden_floor_costs_little(monkeypatch):
    """A user may not name a floor, though nearly every training deal has one; here the few without one are odd deals.
    Hiding some floors while learning keeps an unnamed floor nearly as good as a model without floors; learning on full
    floors alone would price every such home like the odd deals."""
    nameless = {"floor": pl.lit(None, pl.Int64), "total_floors": pl.lit(None, pl.Int64)}
    odd = homes(90, seed=5).with_columns(price_wan_ping=pl.col("price_wan_ping") * 0.6, **nameless)
    frame, fresh = pl.concat([homes(9000, per_floor=0.03), odd]), homes(2000, seed=8, per_floor=0.03)
    hidden = fresh.with_columns(**nameless)

    def error(model, rows):
        return float(np.abs(predict_log(model, rows) - np.log(rows["price_wan_ping"].to_numpy())).mean())

    model, online = fit(frame, trees=120), fit(frame, trees=240, online=True)
    step = predict_log(model, target(floor=11))[0] - predict_log(model, target(floor=4))[0]
    assert step == pytest.approx(0.21, abs=0.06)
    assert error(model, fresh) < 0.6 * error(online, fresh)
    assert error(model, hidden) < 1.15 * error(online, fresh)
    monkeypatch.setattr(tree_model, "FLOOR_HIDDEN", 0.0)
    assert error(fit(frame, trees=120), hidden) > 1.5 * error(online, fresh)


def test_prediction_does_not_need_scikit_learn(monkeypatch, mixed):
    for name in [name for name in sys.modules if name == "sklearn" or name.startswith("sklearn.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "sklearn", None)
    assert math.isfinite(predict_log(mixed, target())[0])
    with pytest.raises(ImportError):
        fit(homes(100))


def test_unknown_places_kinds_and_missing_values_are_refused(mixed):
    for bad in ({"town": "烏來區"}, {"county": "新北市"}, {"rooms": None}, {"area_ping": 0.0}, {"area_ping": None},
                {"trade_date": None}, {"building_type": "house"}, {"building_type": None}, {"kind": "lease"}, {"kind": None}):
        with pytest.raises(ValueError):
            predict_log(mixed, target(**bad))
    # A town is known separately for each kind: here nobody has rented out a home in 內湖區.
    frame = homes(3000, mix=KINDS).filter((pl.col("kind") != "rent") | (pl.col("town") == "信義區"))
    model = fit(frame, trees=20)
    assert math.isfinite(predict_log(model, target(town="內湖區"))[0]) and math.isfinite(predict_log(model, target(kind="rent"))[0])
    with pytest.raises(ValueError):
        predict_log(model, target(kind="rent", town="內湖區"))


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 2**32 - 1), st.floats(0.0, 0.6), st.integers(1, 40))
def test_exported_trees_match_scikit_learn_for_any_seed_missingness_and_size(seed, missing, trees):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(400, 5))
    X[rng.random(X.shape) < missing] = np.nan
    y = np.where(np.isnan(X[:, 0]), 2.0, np.nan_to_num(X[:, 0])) + np.nan_to_num(X[:, 1]) ** 2 + rng.normal(0, 0.1, 400)
    estimator = train(X, y, trees)
    fresh = rng.normal(scale=3, size=(200, 5))
    fresh[rng.random(fresh.shape) < missing] = np.nan
    fresh[0], fresh[1], fresh[2] = np.nan, 1e12, -1e12
    for sample in (X, fresh):
        assert evaluate_trees(saved(export(estimator)), sample) == pytest.approx(estimator.predict(sample), abs=1e-9)


# Found by this property: Polars ranks NaN above every number, so a NaN area once passed the `area <= 0` check.
@settings(max_examples=30, deadline=None)
@given(area=st.one_of(st.floats(max_value=0.0, allow_nan=False), st.just(math.nan)))
def test_a_nonpositive_or_missing_area_is_refused_for_any_value(mixed, area):
    with pytest.raises(ValueError):
        predict_log(mixed, target(area_ping=area))
