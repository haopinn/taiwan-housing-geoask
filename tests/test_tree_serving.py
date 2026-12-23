"""估價模型｜網站給的估價與批次計算同值，區間一定包含估價；沒給樓層時區間較寬並提醒補上，沒通過驗證的類型會說明不開放。

Acceptance tests for serving the single model: homes, rents and presale through one parameter.
"""
import json
import math

import pytest
from hypothesis import given, settings, strategies as st

import polars as pl

from app.analysis_query import _tree_log, analyze
from scripts.tree_model import KINDS, fit, predict_log
from test_analysis_chat import LAT, LON, filters, patch, section, talk
from test_analysis_query import PLACE, TODAY, X, Y, book, deal, points, query
from test_hedonic_model import DEALS, MODEL as RIDGE, WANTED, comparable
from test_rent_deals import RENTS
from test_tree_model import homes, target

WIDTH = {"default": math.log(1.25), "counties": {}}
MODEL = json.loads(json.dumps({
    "kind": "single_tree", "status": "experimental", "version": "fedcba654321", "as_of": "2026-12-10", "open": list(KINDS),
    "model": fit(homes(9000, mix=KINDS), trees=200, online=True), "half_width_log": {k: WIDTH for k in KINDS},
    "metrics": {"resale": {"mae": 5.9, "baseline_mae": 6.1, "n_test": 18000, "coverage": 0.79, "counties": {"臺北市": 11.04}},
                "presale": {"mae": 8.06, "baseline_mae": 10.2, "n_test": 40000, "coverage": 0.8, "counties": {"臺北市": 13.52}},
                "rent": {"mae": 148.6, "baseline_mae": 170.0, "n_test": 3000, "coverage": 0.81, "counties": {"臺北市": 181.4}}},
    "effects": RIDGE["effects"]}))
# MODEL has no floors, like the champion before 2026-12-21: rolling back to it must keep every answer below as it is.
UNKNOWN = {"default": math.log(1.5), "counties": {}}
FLOORED = json.loads(json.dumps({
    **MODEL, "version": "0123456789ab", "model": fit(homes(9000, mix=KINDS, per_floor=0.03), trees=60),
    "half_width_log_no_floor": {k: UNKNOWN for k in KINDS},
    "metrics": {k: {**m, "no_floor": {"mae": m["mae"] + 1, "coverage": 0.94, "counties": {"臺北市": m["counties"]["臺北市"] + 2}}}
                for k, m in MODEL["metrics"].items()}}))
AT_8 = {"floor": 8, "total_floors": 12}
# Leases that look like the wanted home: 25 ping, 20 years, at 800, 900, 1,000, 1,100 and 1,200 a ping.
LEASES = [{**deal(300 + i, "信義區", "highrise", DEALS[0]["trade_date"], (0.08 + i / 100) * 25, 0.08 + i / 100, 20.0, "rent"),
           "area_ping": 25.0} for i in range(5)]


def run(model=MODEL, place=PLACE, deals=DEALS + LEASES, **changes):
    return analyze(book(deals, ()), points([]), query(**{**WANTED, **changes}), place, TODAY, model)


def price(kind, place=PLACE, model=MODEL, **changes):
    here = {} if kind == "presale" else {"x": place["x"], "y": place["y"]}
    blank = {"x": None, "y": None, "age_years": None} if kind == "presale" else {"age_years": 20.0}
    return math.exp(predict_log(model["model"], target(kind=kind, area_ping=25.0, rooms=2, trade_date=TODAY,
                                                       **{**blank, **here, **changes}))[0])


def test_a_home_is_valued_by_the_single_model_at_the_pin():
    result, p = run(), price("resale")
    assert result["estimate"] == {"price": round(p, 1), "low": round(p / 1.25, 1), "high": round(p * 1.25, 1),
                                  "total": round(p * 25, 1), "total_low": round(p / 1.25 * 25, 1),
                                  "total_high": round(p * 1.25 * 25, 1), "level": 0.8, "yield_pct": None}
    assert run(place={**PLACE, "x": X - 3000})["estimate"]["price"] < result["estimate"]["price"] * 0.9
    assert result["comparables"] == {"n": 5, "p25": 45.0, "median": 50.0, "p75": 55.0}
    assert result["model_version"] == "單一模型 fedcba654321（2026-12-10）" and result["closed"] is False
    assert result["model_metrics"]["mae"] == 11.04 and result["model_metrics"]["thin"] is False
    assert result["chart"]["title"] == "各變數對單價的影響（全臺回歸，其他條件相同）"
    json.dumps(result, allow_nan=False)


def test_a_rent_is_the_same_model_in_dollars_with_its_yield():
    result, p = run(kind="rent"), price("rent") * 10_000
    assert result["estimate"] == {"price": round(p), "low": round(p / 1.25), "high": round(p * 1.25), "total": round(p * 25),
                                  "total_low": round(p / 1.25 * 25), "total_high": round(p * 1.25 * 25), "level": 0.8,
                                  "yield_pct": round(price("rent") * 12 / price("resale") * 100, 1)}
    assert 500 < result["estimate"]["price"] < 2000 and 0.5 < result["estimate"]["yield_pct"] < 5
    assert result["comparables"] == {"n": 5, "p25": 900.0, "median": 1000.0, "p75": 1100.0}
    assert result["model_metrics"]["mae"] == 181.4 and result["chart"] == {"kind": "none"}
    json.dumps(result, allow_nan=False)


def test_presale_is_valued_for_the_district_without_an_age():
    result, p = run(kind="presale", age_years=None), price("presale")
    assert result["estimate"]["price"] == round(p, 1) and result["estimate"]["total"] == round(p * 25, 1)
    assert run(kind="presale", age_years=None, place={**PLACE, "x": X - 3000})["estimate"] == result["estimate"]   # no place
    assert run(kind="presale", age_years=40.0)["estimate"] == result["estimate"]                                  # no age
    assert result["comparables"] is None and result["chart"] == {"kind": "none"}
    assert result["model_metrics"]["mae"] == 13.52


def test_each_kind_has_its_own_interval_and_county_figures():
    wide = {**MODEL, "half_width_log": {**MODEL["half_width_log"], "rent": {"default": 0.1, "counties": {"臺北市": math.log(1.5)}}}}
    assert run(wide, kind="rent")["estimate"]["high"] == round(price("rent") * 1.5 * 10_000)
    assert run(wide)["estimate"]["high"] == round(price("resale") * 1.25, 1)
    thin = {**MODEL, "metrics": {**MODEL["metrics"], "rent": {**MODEL["metrics"]["rent"], "counties": {}}}}
    assert (run(thin, kind="rent")["model_metrics"]["mae"], run(thin, kind="rent")["model_metrics"]["thin"]) == (148.6, True)
    assert run(thin)["model_metrics"]["thin"] is False


def test_a_kind_that_did_not_pass_is_closed_and_the_others_stay_open():
    closed = {**MODEL, "open": ["resale"]}
    result = run(closed, kind="rent")
    assert result["estimate"] is None and result["closed"] is True and result["comparables"]["n"] == 5
    assert result["model_version"] is None
    assert run(closed)["estimate"] is not None
    for model in (None, RIDGE):                                       # neither knows rents or presale contracts
        for kind in ("rent", "presale"):
            other = run(model, kind=kind)
            assert other["estimate"] is None and other["closed"] is False, kind


@pytest.mark.parametrize("change", [{"town": "烏來區"}, {"county": "新北市"}])
def test_a_place_the_model_has_never_seen_gets_comparables_only(change):
    for kind in ("resale", "rent"):
        result = run(place={**PLACE, **change}, kind=kind)
        assert result["estimate"] is None and result["model_version"] is None and result["chart"] == {"kind": "none"}


def test_the_ridge_model_still_works_for_homes():
    result = run(RIDGE)
    assert result["estimate"]["price"] == 50.0 and result["chart"]["title"] == "各變數對單價的影響（其他條件相同）"


def test_a_floor_moves_the_estimate_and_narrows_its_interval():
    for kind, scale in (("resale", 1), ("rent", 10_000), ("presale", 1)):
        age = {"age_years": None} if kind == "presale" else {}
        digits = 0 if kind == "rent" else 1
        known, unknown = run(FLOORED, kind=kind, **AT_8, **age), run(FLOORED, kind=kind, **age)
        at_8 = price(kind, model=FLOORED, **AT_8) * scale
        nowhere = price(kind, model=FLOORED, floor=None, total_floors=None) * scale
        assert known["estimate"]["price"] == round(at_8, digits) and unknown["estimate"]["price"] == round(nowhere, digits)
        assert known["estimate"]["high"] == round(at_8 * 1.25, digits)
        assert unknown["estimate"]["high"] == round(nowhere * 1.5, digits)
        mae = MODEL["metrics"][kind]["counties"]["臺北市"]                     # each case quotes its own error
        assert known["model_metrics"]["mae"] == mae and unknown["model_metrics"]["mae"] == mae + 2
        higher = run(FLOORED, kind=kind, floor=12, total_floors=12, **age)["estimate"]["price"]
        assert higher > known["estimate"]["price"]


@pytest.mark.parametrize("given_field", [{"floor": 8}, {"total_floors": 12}])
def test_half_a_floor_is_used_but_keeps_the_wide_interval(given_field):
    e = run(FLOORED, **given_field)["estimate"]
    p = price("resale", model=FLOORED, **{"floor": None, "total_floors": None, **given_field})
    assert (e["price"], e["high"]) == (round(p, 1), round(p * 1.5, 1))


def test_a_thin_county_quotes_the_whole_island_error_without_a_floor_too():
    bare = {**FLOORED["metrics"]["resale"]["no_floor"], "counties": {}}
    thin = {**FLOORED, "metrics": {**FLOORED["metrics"], "resale": {**FLOORED["metrics"]["resale"], "no_floor": bare}}}
    assert (run(thin)["model_metrics"]["mae"], run(thin)["model_metrics"]["thin"]) == (6.9, True)
    assert run(thin, **AT_8)["model_metrics"]["thin"] is False


def test_the_yield_compares_the_same_floor():
    e = run(FLOORED, kind="rent", **AT_8)["estimate"]
    assert e["yield_pct"] == round(price("rent", model=FLOORED, **AT_8) * 12 / price("resale", model=FLOORED, **AT_8) * 100, 1)


def test_a_model_without_floors_ignores_a_floor():
    for kind in KINDS:
        age = {"age_years": None} if kind == "presale" else {}
        assert run(kind=kind, **AT_8, **age)["estimate"] == run(kind=kind, **age)["estimate"]


@settings(deadline=None, max_examples=60)
@given(kind=st.sampled_from(KINDS), floor=st.one_of(st.none(), st.integers(1, 40)), total=st.one_of(st.none(), st.integers(1, 40)),
       area=st.floats(8, 120), age=st.integers(0, 60), rooms=st.integers(0, 6))
def test_the_served_price_is_the_batch_price(kind, floor, total, area, age, rooms):
    """Training and serving build their rows in different places; the same home must get the same number."""
    base = {"county": "臺北市", "town": "信義區", "types": ["highrise"], "end": TODAY.isoformat(), "px": PLACE["x"], "py": PLACE["y"]}
    served = _tree_log(FLOORED, base, area, rooms, kind, float(age), floor, total)
    blank = {"x": None, "y": None, "age_years": None} if kind == "presale" else {"x": PLACE["x"], "y": PLACE["y"], "age_years": float(age)}
    row = target(kind=kind, area_ping=area, rooms=rooms, trade_date=TODAY, floor=floor, total_floors=total, **blank)
    assert served == predict_log(FLOORED["model"], pl.concat([target(), row, target(kind="rent")]))[1]


# ---- what the user reads ----

def chat(model=MODEL, *steps, deals=DEALS + LEASES + RENTS, located=()):
    def run_query(q, longitude, latitude, today):
        place = {"county": "臺北市", "town": "信義區", "longitude": longitude, "latitude": latitude, "x": X, "y": Y,
                 "radius_m": q["radius_m"]}
        return {**analyze(book(deals, ()), points(located), q, PLACE, today, model), "releases": 1, "captured_on": None,
                "points_checked_at": None, "place": place}

    conversation, _ = talk(*(patch(**step) for step in steps), query=run_query)
    replies, thread = [], None
    for _step in steps:
        replies.append(conversation.ask(thread, "？", LON, LAT))
        thread = replies[-1]["thread_id"]
    return replies


def test_the_home_answer_says_what_the_model_knows():
    reply, = chat(MODEL, WANTED)
    for fragment in ("實驗性", "已納入圖釘位置，未納入樓層和屋況。", "回測平均誤差 11 萬元/坪", "非正式鑑價", "不含車位"):
        assert fragment in reply["answer"], fragment
    assert "租" not in reply["answer"] and "偏窄" not in reply["answer"]
    assert filters(reply)["類型"] == ("成屋", "預設")


def test_the_answer_names_the_floor_or_asks_for_it():
    known, = chat(FLOORED, {**WANTED, **AT_8})
    assert "2 房、8 樓/共 12 樓，約" in known["answer"] and "已納入圖釘位置和樓層，未納入屋況。" in known["answer"]
    assert "會更準" not in known["answer"]
    assert filters(known)["樓層"] == ("8 樓", "本輪修改") and filters(known)["總樓層"] == ("12 樓", "本輪修改")
    unknown, = chat(FLOORED, WANTED)
    assert "已納入圖釘位置，未納入樓層和屋況。補上樓層（例如 8 樓/共 15 樓）會更準。" in unknown["answer"]
    assert "樓層" not in filters(unknown) and "總樓層" not in filters(unknown)
    only, = chat(FLOORED, {**WANTED, "floor": 8})
    assert "2 房、8 樓，約" in only["answer"] and "已納入圖釘位置和樓層，未納入屋況。補上總樓層會更準。" in only["answer"]
    total, = chat(FLOORED, {**WANTED, "total_floors": 12})
    assert "2 房、共 12 樓，約" in total["answer"] and "補上所在樓層會更準。" in total["answer"]
    presale, = chat(FLOORED, {**WANTED, "kind": "presale", "age_years": None})
    assert "預售資料沒有座標，這是臺北市信義區的水準。補上樓層（例如 8 樓/共 15 樓）會更準。" in presale["answer"]
    old, = chat(MODEL, {**WANTED, **AT_8})                                 # rolled back: say so, and do not ask for a floor
    assert "已納入圖釘位置，未納入樓層和屋況。" in old["answer"] and "會更準" not in old["answer"]


def test_a_floor_is_kept_for_the_next_question_and_can_be_changed():
    first, second, third = chat(FLOORED, {**WANTED, **AT_8}, {"floor": 3}, {"rooms": 3})
    assert second["changed"] == ["floor"] and third["changed"] == ["rooms"]
    assert (third["query"]["floor"], third["query"]["total_floors"]) == (3, 12)
    assert first["answer"] != second["answer"] and "3 樓/共 12 樓" in third["answer"]


def test_a_new_floor_that_does_not_fit_the_saved_building_starts_a_new_building():
    """Only two numbers given together can contradict each other; a saved one belongs to the previous home."""
    _, higher, lower = chat(FLOORED, {**WANTED, **AT_8}, {"floor": 20}, {"total_floors": 5})
    assert higher["status"] == "answered" and (higher["query"]["floor"], higher["query"]["total_floors"]) == (20, None)
    assert set(higher["changed"]) == {"floor", "total_floors"} and "補上總樓層會更準。" in higher["answer"]
    assert lower["status"] == "answered" and (lower["query"]["floor"], lower["query"]["total_floors"]) == (None, 5)


def test_a_floor_above_the_roof_is_asked_about():
    reply, = chat(FLOORED, {**WANTED, "floor": 13, "total_floors": 12})
    assert reply["status"] == "clarify" and reply["answer"] == "樓層不能高於總樓層，請再確認。"
    roof, = chat(FLOORED, {**WANTED, "floor": 12, "total_floors": 12})
    assert roof["status"] == "answered"


def test_the_rent_answer():
    reply, = chat(MODEL, {**WANTED, "kind": "rent"})
    e = run(kind="rent")["estimate"]
    for fragment in (f"約 {e['price']:,} 元/坪/月（80% 區間 {e['low']:,}–{e['high']:,}）",
                     f"月租約 {e['total']:,} 元（{e['total_low']:,}–{e['total_high']:,} 元），不含車位。",
                     f"以同一模型估的成屋價計，毛租金報酬率約 {e['yield_pct']}%。", "已納入圖釘位置，未納入樓層和屋況。",
                     "相似租約 5 筆，租金中位數 1,000 元/坪/月", "回測平均誤差 181.4 元/坪/月", "非正式鑑價"):
        assert fragment in reply["answer"], (fragment, reply["answer"])
    assert "萬元" not in reply["answer"] and filters(reply)["類型"] == ("租金", "本輪修改")


def test_the_presale_answer():
    reply, = chat(MODEL, {**WANTED, "kind": "presale", "age_years": None})
    for fragment in ("預售住宅大樓 25 坪、2 房", "萬元/坪（80% 區間", "預售資料沒有座標，這是臺北市信義區的水準。", "不含車位",
                     "回測平均誤差 13.5 萬元/坪", "非正式鑑價"):
        assert fragment in reply["answer"], (fragment, reply["answer"])
    for wrong in ("屋齡", "圖釘位置", "相似成交", "相似租約", "報酬率"):
        assert wrong not in reply["answer"], wrong



def test_the_interval_level_comes_from_the_model():
    wide = {**MODEL, "interval_level": 0.95}
    assert run(model=wide)["estimate"]["level"] == 0.95 and run()["estimate"]["level"] == 0.8   # older files say 80%
    reply, = chat(wide, {**WANTED, "kind": "presale", "age_years": None})
    assert "萬元/坪（95% 區間" in reply["answer"], reply["answer"]

def test_one_home_can_be_asked_about_as_all_three_kinds():
    home, rent, presale, back = chat(MODEL, WANTED, {"kind": "rent"}, {"kind": "presale"}, {"kind": "resale"})
    assert [r["status"] for r in (home, rent, presale, back)] == ["answered"] * 4
    assert "元/坪/月" in rent["answer"] and "預售" in presale["answer"] and back["answer"] == home["answer"]
    assert rent["changed"] == ["kind"] and back["query"] == home["query"]


def test_the_rent_summary_is_in_rent_words_and_units():
    reply, = chat(MODEL, {"analysis": "summary", "kind": "rent", "months": 12}, located=[("r1", "200", X + 100, Y)])
    assert "圖釘 1 公里內有座標的租約 1 筆" in reply["answer"]
    assert "臺北市信義區租約 10 筆，租金中位數 1,000 元/坪/月" in reply["answer"]
    assert "不含社會住宅、分租和含車位的租約。" in reply["answer"]
    assert "萬元" not in reply["answer"] and "成交" not in reply["answer"]


def test_presale_needs_no_age_but_a_lease_does():
    ask, = chat(MODEL, {"analysis": "estimate", "kind": "presale", "area_ping": 25.0, "rooms": 2})
    assert ask["status"] == "clarify" and "屋型" in ask["answer"] and "屋齡" not in ask["answer"]
    ask, = chat(MODEL, {"analysis": "estimate", "kind": "presale", "area_ping": 25.0, "rooms": 2, "building_types": ["apartment"]})
    assert ask["status"] == "clarify" and "預售屋只有華廈或住宅大樓" in ask["answer"]
    ask, = chat(MODEL, {"analysis": "estimate", "kind": "rent", "area_ping": 25.0, "rooms": 2, "building_types": ["highrise"]})
    assert ask["status"] == "clarify" and "屋齡" in ask["answer"]


@pytest.mark.parametrize("kind,analysis,hint", [
    ("rent", "trend", "租金目前可以問概況和合理租金。"), ("rent", "vs_district", "租金目前可以問概況和合理租金。"),
    ("rent", None, "租金目前可以問概況和合理租金。"), ("presale", "summary", "預售屋目前可以問合理價。走勢圖上的虛線是預售屋。"),
    ("presale", None, "預售屋目前可以問合理價。走勢圖上的虛線是預售屋。")])
def test_a_question_that_is_not_open_for_a_kind_is_answered_by_the_program(kind, analysis, hint):
    reply, = chat(MODEL, {"kind": kind, "analysis": analysis})
    assert reply["status"] == "clarify" and reply["answer"] == hint and reply["chart"] == {"kind": "none"}


def test_a_closed_kind_says_so():
    closed = {**MODEL, "open": ["resale"]}
    rent, presale = (chat(closed, {**WANTED, "kind": kind})[0]["answer"] for kind in ("rent", "presale"))
    assert rent.startswith("租金估價還沒通過驗證，目前不開放。") and "相似租約 5 筆" in rent
    assert presale.startswith("預售屋估價還沒通過驗證，目前不開放。")
    none, = chat(None, {**WANTED, "kind": "rent"})
    assert none["answer"].startswith("目前沒有可用的估價模型。")


def test_a_thinly_tested_county_is_told_so():
    thin = {**MODEL, "metrics": {k: {**m, "counties": {}} for k, m in MODEL["metrics"].items()}}
    for kind in KINDS:
        assert "這個縣市的回測樣本不足 100 筆，區間可能偏窄。" in chat(thin, {**WANTED, "kind": kind})[0]["answer"], kind


def test_the_model_version_is_in_the_evidence():
    reply, = chat(MODEL, {**WANTED, "kind": "rent"})
    assert section(reply, "Model Version")["items"][1]["value"] == "單一模型 fedcba654321（2026-12-10）"


# Half widths in log space: the boundary values are drawn often, the rest are arbitrary floats in [0, 1.5].
HALF = st.one_of(st.sampled_from([0.0, 0.05, 1.5]), st.floats(0.0, 1.5, allow_nan=False))


@settings(deadline=None, max_examples=40)
@given(widths=st.fixed_dictionaries({kind: st.tuples(HALF, HALF) for kind in ("resale", "rent", "presale")}))
def test_interval_always_contains_the_estimate(widths):
    for with_county_figure in (True, False):
        # Without a county figure the default half applies to 臺北市 too.
        half_widths = {kind: {"default": default, "counties": {"臺北市": county} if with_county_figure else {}}
                       for kind, (default, county) in widths.items()}
        model = {**FLOORED, "half_width_log": half_widths, "half_width_log_no_floor": half_widths}
        for kind, (default, county) in widths.items():
            half = county if with_county_figure else default
            changes = {"age_years": None} if kind == "presale" else {}
            e = run(model, kind=kind, **changes)["estimate"]
            assert e is not None, kind
            assert e["low"] <= e["price"] <= e["high"], (kind, half, e)
            assert e["total_low"] <= e["total"] <= e["total_high"], (kind, half, e)
            if half > 0.05:
                assert e["low"] < e["high"], (kind, half, e)
