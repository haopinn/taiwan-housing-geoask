"""估價模型｜線性迴歸（Ridge）算得出已知的影響方向與大小；沒勝過中位數或資料太少就不發布，截止日後的價格不影響模型。

Acceptance tests for the hedonic regression and the estimate analysis.
"""
import json
import math
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from app.analysis_query import analyze
from scripts.hedonic_model import (AVAILABLE_DAYS, CAL_DAYS, TEST_DAYS, build, effects, fit, load_hedonic, predict_log,
                                   save, split)
from test_analysis_chat import LAT, LON, patch, section, talk
from test_analysis_query import PLACE, TODAY, X, Y, book, deal, points, query

AS_OF = date(2026, 12, 10)
TOWNS = {"信義區": 0.5, "內湖區": 0.1, "北投區": -0.2}
TYPE_EFFECT = {"highrise": 0.0, "midrise": -0.10, "apartment": -0.20}


def synthetic(n=4000, seed=7, price=None):
    """Log price has known effects. Old homes sit mostly in the dearest town, so ignoring the town hides the age effect."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        town = list(TOWNS)[i % 3]
        kind = list(TYPE_EFFECT)[int(rng.integers(3))]
        age = float(rng.uniform(25, 45) if town == "信義區" else rng.uniform(0, 20))
        area, rooms = float(rng.uniform(15, 60)), int(rng.integers(1, 5))
        day = date(2023, 1, 1) + timedelta(days=int(rng.integers(0, 1390)))
        months = (day.year - 2023) * 12 + day.month
        log_price = (4 + TOWNS[town] + TYPE_EFFECT[kind] - 0.01 * age + 0.05 * math.log(area) + 0.02 * rooms
                     + 0.004 * months + float(rng.normal(0, 0.05)))
        row = {"county": "臺北市", "town": town, "building_type": kind, "trade_date": day, "area_ping": area,
               "rooms": rooms, "age_years": age, "price_wan_ping": math.exp(log_price)}
        rows.append({**row, "price_wan_ping": price(row, rng)} if price else row)
    return rows


def by_name(items):
    return {item["name"]: item for item in items}


def test_split_leaves_ninety_days_before_calibration():
    test_start = AS_OF - timedelta(days=182)
    cal_start = test_start - timedelta(days=91)
    days = [cal_start - timedelta(days=90), cal_start - timedelta(days=89), cal_start, test_start - timedelta(days=1),
            test_start, AS_OF]
    parts = split([{"trade_date": day} for day in days], AS_OF)
    assert [[r["trade_date"] for r in part] for part in parts] == [[days[0]], [days[2], days[3]], [days[4], days[5]]]


def test_regression_recovers_direction_and_size_despite_confounding():
    rows = synthetic()
    naive = np.corrcoef([r["age_years"] for r in rows], np.log([r["price_wan_ping"] for r in rows]))[0, 1]
    assert naive > 0.2                              # without the town, older looks dearer
    found = by_name(effects(rows))
    for name, pct in (("屋齡多 1 年", math.exp(-0.01) - 1), ("房數多 1 房", math.exp(0.02) - 1),
                      ("坪數多 10%", 1.1 ** 0.05 - 1), ("華廈相對住宅大樓", math.exp(-0.10) - 1),
                      ("公寓相對住宅大樓", math.exp(-0.20) - 1), ("成交時間晚 1 年", math.exp(0.048) - 1)):
        item = found[name]
        assert item["pct"] == pytest.approx(pct * 100, abs=0.6), name
        assert item["low"] <= item["pct"] <= item["high"]
    assert found["屋齡多 1 年"]["high"] < 0           # the sign is certain
    assert effects(rows) == effects(rows)            # seeded bootstrap


def test_prediction_matches_the_generating_rule_and_abstains_on_unknown_places():
    model = fit(synthetic())
    target = {"county": "臺北市", "town": "內湖區", "building_type": "midrise", "area_ping": 30.0, "rooms": 2,
              "age_years": 10.0, "trade_date": date(2026, 6, 15)}
    truth = 4 + 0.1 - 0.10 - 0.10 + 0.05 * math.log(30) + 0.04 + 0.004 * 42
    assert predict_log(model, target) == pytest.approx(truth, abs=0.02)
    for bad in ({"town": "烏來區"}, {"rooms": None}, {"area_ping": 0}):
        with pytest.raises(ValueError):
            predict_log(model, {**target, **bad})


def test_build_publishes_only_when_it_beats_the_median_and_is_calibrated():
    good = build(synthetic(), AS_OF)
    assert good["status"] == "experimental" and good["reason"] is None
    metrics = good["metrics"]
    assert metrics["mae"] < metrics["median_mae"] and 0.75 <= metrics["coverage"] <= 0.85
    assert metrics["n_test"] > 100 and metrics["extra_trees_mae"] > 0
    assert good["as_of"] == "2026-12-10" and len(good["version"]) == 12
    json.dumps(good, allow_nan=False)
    # A pure town-by-type interaction: the median table is exact, an additive regression cannot be.
    table = {(t, k): 30 + 25 * ((i + 2 * j) % 3) for i, t in enumerate(TOWNS) for j, k in enumerate(TYPE_EFFECT)}
    bad = build(synthetic(price=lambda r, rng: table[(r["town"], r["building_type"])] * math.exp(rng.normal(0, 0.02))), AS_OF)
    assert bad["status"] == "unavailable" and "中位數" in bad["reason"] and bad["model"] is None
    few = build(synthetic(60), AS_OF)
    assert few["status"] == "unavailable" and few["model"] is None


def test_future_prices_cannot_change_the_evaluated_model():
    rows = synthetic()
    cutoff = AS_OF - timedelta(days=182 + 91 + 90)
    later = [{**r, "price_wan_ping": r["price_wan_ping"] * 10} if r["trade_date"] > cutoff else r for r in rows]
    assert fit(split(rows, AS_OF)[0]) == fit(split(later, AS_OF)[0])


def test_saved_model_is_verified_and_never_overwritten(tmp_path):
    payload = build(synthetic(), AS_OF)
    path = tmp_path / "hedonic" / "model.json"
    save(payload, path)
    assert load_hedonic(path) == payload
    with pytest.raises(FileExistsError):
        save(payload, path)
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps({**payload, "half_width_log": 9.0}))
    unavailable = tmp_path / "unavailable.json"
    save(build(synthetic(60), AS_OF), unavailable)
    for bad in (None, tmp_path / "absent.json", tampered, unavailable):
        assert load_hedonic(bad) is None


MODEL = {"status": "experimental", "version": "abcdef123456", "as_of": "2026-12-10", "half_width_log": math.log(1.25),
         "model": {"towns": ["臺北市信義區"],
                   "ridge": {"mean": [0.0] * 7, "scale": [1.0] * 7, "coef": [0.0] * 7, "intercept": math.log(50)}},
         "metrics": {"mae": 10.7049, "median_mae": 13.1, "extra_trees_mae": 9.8, "coverage": 0.8, "n_test": 6123},
         "effects": [{"name": "屋齡多 1 年", "pct": -0.8, "low": -0.9, "high": -0.7},
                     {"name": "坪數多 10%", "pct": 0.1, "low": -0.1, "high": 0.3}]}
WANTED = {"analysis": "estimate", "months": 24, "building_types": ["highrise"], "area_ping": 25.0, "age_years": 20.0, "rooms": 2}


def comparable(i, price, area=25.0, age=20.0, kind="highrise"):
    return {**deal(i, "信義區", kind, date(2026, 5, 1), price * area, price, age), "area_ping": area}


DEALS = [comparable(i, price) for i, price in enumerate((40, 45, 50, 55, 60))]
DEALS += [comparable(10, 900, area=33.0), comparable(11, 900, area=17.0), comparable(12, 900, age=26.0),
          comparable(13, 900, age=14.0), comparable(14, 900, kind="midrise")]   # all outside the comparison rule


def test_estimate_uses_the_model_and_strict_comparables():
    result = analyze(book(DEALS, ()), points([]), query(**WANTED), PLACE, TODAY, MODEL)
    assert result["estimate"] == {"price": 50.0, "low": 40.0, "high": 62.5, "total": 1250.0, "total_low": 1000.0,
                                  "total_high": 1562.5, "level": 0.8, "yield_pct": None}
    assert result["comparables"] == {"n": 5, "p25": 45.0, "median": 50.0, "p75": 55.0}
    assert "abcdef123456" in result["model_version"]
    chart = result["chart"]
    assert chart["kind"] == "bars" and chart["unit"] == "%"
    assert [(g["label"], g["bars"][0]["value"], g["bars"][0]["low"], g["bars"][0]["high"]) for g in chart["groups"]] == [
        ("屋齡多 1 年", -0.8, -0.9, -0.7), ("坪數多 10%", 0.1, -0.1, 0.3)]
    edges = [comparable(i, 50, area=a, age=g) for i, (a, g) in enumerate(((17.5, 15.0), (32.5, 25.0), (25.0, 20.0)))]
    assert analyze(book(edges, ()), points([]), query(**WANTED), PLACE, TODAY, MODEL)["comparables"]["n"] == 3


def test_estimate_without_a_usable_model_still_shows_comparables():
    for model in (None, {**MODEL, "model": {**MODEL["model"], "towns": ["臺北市大安區"]}}):
        result = analyze(book(DEALS, ()), points([]), query(**WANTED), PLACE, TODAY, model)
        assert result["estimate"] is None and result["comparables"]["n"] == 5
        assert result["model_version"] is None and result["chart"] == {"kind": "none"}


def ask(model, deals=DEALS, **changes):
    def run_query(q, longitude, latitude, today):
        place = {"county": "臺北市", "town": "信義區", "longitude": longitude, "latitude": latitude, "x": X, "y": Y,
                 "radius_m": q["radius_m"]}
        return {**analyze(book(deals, ()), points([]), q, PLACE, today, model), "releases": 1, "captured_on": None,
                "points_checked_at": None, "place": place}

    chat, _ = talk(patch(**changes), query=run_query)
    return chat.ask(None, "？", LON, LAT)


def test_estimate_answer_is_labelled_and_bounded():
    reply = ask(MODEL, **WANTED)
    for fragment in ("實驗性", "50 萬元/坪", "40–62.5", "1,250 萬元", "5 筆", "非正式鑑價", "不含車位", "10.7 萬元"):
        assert fragment in reply["answer"], fragment
    assert section(reply, "Model Version")["items"][1]["value"].endswith("abcdef123456（2026-12-10）")
    reply = ask(None, **WANTED)
    assert "沒有可用的估價模型" in reply["answer"] and "5 筆" in reply["answer"]


def test_age_answer_adds_the_controlled_effect_when_a_model_is_loaded():
    deals = [comparable(i, 100 - i, age=float(i)) for i in range(20)]
    reply = ask(MODEL, deals, analysis="age_price")
    assert "控制" in reply["answer"] and "-0.8%" in reply["answer"]
    assert section(reply, "Model Version")["items"][1]["value"] != "未使用"
    assert "控制" not in ask(None, deals, analysis="age_price")["answer"]


PRICE_FACTOR = st.one_of(st.sampled_from([0.1, 10.0]), st.floats(0.1, 10.0).filter(lambda f: f != 1.0))
RAISE_FACTOR = st.one_of(st.sampled_from([2.0, 10.0]), st.floats(2.0, 10.0))


def _cal_start() -> date:
    return AS_OF - timedelta(days=TEST_DAYS + CAL_DAYS)


def _is_fit(row: dict, cal_start: date) -> bool:
    return row["trade_date"] + timedelta(days=AVAILABLE_DAYS) <= cal_start


def _ensure_row(rows: list[dict], day: date, wanted) -> list[dict]:
    """Adds a copy of the first row dated `day` when no row satisfies `wanted`."""
    if any(wanted(row) for row in rows):
        return rows
    return [*rows, {**rows[0], "trade_date": day}]


@settings(deadline=None, max_examples=30)
@given(data=st.data())
def test_any_change_after_the_cutoff_leaves_the_model_unchanged(data):
    cal_start = _cal_start()
    window_start = cal_start - timedelta(days=AVAILABLE_DAYS)  # exclusive: traded, but not yet public

    def in_window(row):
        return window_start < row["trade_date"] <= cal_start

    rows = _ensure_row(synthetic(), cal_start, in_window)
    later = [i for i, row in enumerate(rows) if not _is_fit(row, cal_start)]
    window = [i for i in later if in_window(rows[i])]
    chosen = {data.draw(st.sampled_from(window))}
    chosen |= set(data.draw(st.lists(st.sampled_from(later), unique=True, max_size=30)))
    changed = list(rows)
    for i in sorted(chosen):
        factor = data.draw(PRICE_FACTOR)
        changed[i] = {**rows[i], "price_wan_ping": rows[i]["price_wan_ping"] * factor}
    assert fit(split(changed, AS_OF)[0]) == fit(split(rows, AS_OF)[0])


@settings(deadline=None, max_examples=30)
@given(data=st.data())
def test_a_change_before_the_cutoff_changes_the_model(data):
    cal_start = _cal_start()
    last_public = cal_start - timedelta(days=AVAILABLE_DAYS)  # the last fit trade date

    def is_last_public(row):
        return row["trade_date"] == last_public

    rows = _ensure_row(synthetic(), last_public, is_last_public)
    fit_rows = [i for i, row in enumerate(rows) if _is_fit(row, cal_start)]
    edge = [i for i in fit_rows if is_last_public(rows[i])]
    i = data.draw(st.one_of(st.sampled_from(edge), st.sampled_from(fit_rows)))
    factor = data.draw(RAISE_FACTOR)
    changed = list(rows)
    changed[i] = {**rows[i], "price_wan_ping": rows[i]["price_wan_ping"] * factor}
    assert fit(split(changed, AS_OF)[0]) != fit(split(rows, AS_OF)[0])
