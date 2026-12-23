"""研究回測｜樓層文字讀成地面上最低的一層；比較樓層與 Extra Trees 時，每個設定都預測同一批成交，未公開的價格不影響預測。

Acceptance tests for research.floor_extra_trees: does a floor help, and is Extra Trees better than the served model?
"""
import json
import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

pytest.importorskip("sklearn")
pytest.importorskip("pyproj")

from research import floor_extra_trees as study
from scripts import tree_model as T
from test_tree_evaluation import synthetic

HAN = "零一二三四五六七八九"


def han(number):
    tens, ones = divmod(number, 10)
    return ("" if tens == 0 else "十" if tens == 1 else HAN[tens] + "十") + (HAN[ones] if ones else "")


# ---- reading the registry's floor texts ----

@pytest.mark.parametrize("text,floor", [
    ("四層", 4), ("四層，陽台", 4), ("五層，夾層", 5), ("四層，電梯樓梯間", 4), ("十層", 10), ("二十層", 20), ("二十一層", 21),
    ("一層，二層", 1), ("十一層，十二層", 11), ("三層，四層，五層", 3), ("一層、二層", 1), ("五層、走廊", 5), ("一層+夾層", 1),
    ("一層，地下層", 1), ("一層、地下一層", 1), ("地下層，一層", 1), ("地下一層", -1), ("地下層", -1), ("地下二層", -1),
    ("一至四層", 1), ("一層~三層", 1), ("1至3層", 1), ("1-4樓", 1), ("1F+2F", 1), ("十八樓加十九樓", 18), ("交易樓層6+7樓", 6),
    ("011", 11), ("3", 3), ("２層", 2), (" 四層 ", 4), ("地上四層", 4),
    ("見其他登記事項", None), ("見使用執照", None), ("整棟租賃", None), ("全", None), ("Z", None), ("夾層", None), ("", None), (None, None)])
def test_a_floor_is_the_lowest_one_above_ground(text, floor):
    assert study.parse_floor(text) == floor


@pytest.mark.parametrize("text,total", [
    ("十五層", 15), ("五層", 5), ("四十二層", 42), ("15", 15), ("5", 5), ("十層", 10), ("１５", 15),
    ("00Z", None), ("00Y", None), ("見使用執照", None), ("見其他登記事項", None), ("(空白)", None), ("地下層", None), ("社登", None),
    ("0", None), ("", None), (None, None)])
def test_total_floors(text, total):
    assert study.parse_total(text) == total


@given(floor=st.integers(1, 99), extra=st.sampled_from(["", "，陽台", "，騎樓", "，地下層", "、走廊"]))
def test_every_floor_reads_back(floor, extra):
    assert study.parse_floor(f"{han(floor)}層{extra}") == floor
    assert study.parse_floor(f"{floor:03d}") == floor
    assert study.parse_total(f"{han(floor)}層") == study.parse_total(str(floor)) == floor


@given(floors=st.lists(st.integers(1, 60), min_size=1, max_size=4), mark=st.sampled_from("，、"))
def test_several_floors_give_the_lowest(floors, mark):
    assert study.parse_floor(mark.join(f"{han(f)}層" for f in floors)) == min(floors)


# ---- joining them to the deals ----

def test_floors_join_without_changing_a_deal():
    frame = synthetic(200).drop("floor", "total_floors").sample(fraction=1.0, shuffle=True, seed=4)
    ids = frame["deal_id"].to_list()
    kinds = dict(frame.select("deal_id", "kind").iter_rows())
    # Every deal is in release r1; the first ten are also in r0, which comes first and says another floor.
    members = pl.DataFrame([{"deal_id": i, "release": "r1", "row_id": str(i)} for i in ids]
                           + [{"deal_id": i, "release": "r0", "row_id": str(i)} for i in ids[:10]])
    raw = pl.DataFrame([{"kind": kinds[i], "release": "r1", "row_id": str(i), "floor_text": "三層", "total_text": "十層"} for i in ids[:-1]]
                       + [{"kind": kinds[i], "release": "r0", "row_id": str(i), "floor_text": "二層，陽台", "total_text": "7"} for i in ids[:10]]
                       # the same release and row number in another market is another deal
                       + [{"kind": "rent" if kinds[i] != "rent" else "resale", "release": "r1", "row_id": str(i),
                           "floor_text": "九層", "total_text": "九層"} for i in ids])
    raw = raw.with_columns(floor_text=pl.when((pl.col("row_id") == str(ids[20])) & (pl.col("floor_text") == "三層"))
                           .then(pl.lit("十二層")).otherwise("floor_text"))
    found = study.attach_floors(frame, members, raw)
    assert found.select(frame.columns).equals(frame)                         # same rows, same order, same values
    assert found.columns == [*frame.columns, "floor", "total_floors"]
    rows = {row["deal_id"]: (row["floor"], row["total_floors"]) for row in found.iter_rows(named=True)}
    assert all(rows[i] == (2, 7) for i in ids[:10]) and rows[ids[11]] == (3, 10)
    assert rows[ids[20]] == (None, 10)                                       # the 12th floor of a ten-floor building
    assert rows[ids[-1]] == (None, None)                                     # nothing registered


def test_the_raw_texts_come_from_each_market_s_own_column(tmp_path):
    for market, column in (("sales", "移轉層次"), ("presale", "移轉層次"), ("rent", "租賃層次")):
        pl.DataFrame({"source_release_id": [market] * 2, "source_row_id": [7, None], column: [f"{market}四層", ""],
                      "總樓層數": ["五層", None], "土地位置建物門牌": ["x", "y"]}).write_parquet(tmp_path / f"{market}.parquet")
    pl.DataFrame({"market": ["sales", "presale", "rent"], "release": ["sales", "presale", "rent"],
                  "path": [str(tmp_path / f"{m}.parquet") for m in ("sales", "presale", "rent")]}).write_parquet(tmp_path / "inputs.parquet")
    found = study._raw_floor_texts(tmp_path)
    assert found.columns == ["kind", "release", "row_id", "floor_text", "total_text"]
    assert found.rows() == [(kind, market, row, text, total) for kind, market in (("resale", "sales"), ("presale", "presale"), ("rent", "rent"))
                            for row, text, total in (("7", f"{market}四層", "五層"), ("None", "", None))]


def with_floors(frame, effect=0.0, seed=9):
    """Every deal gets a floor; each floor adds `effect` to the log price. One in fifty has none."""
    rng = np.random.default_rng(seed)
    total = rng.integers(4, 25, frame.height)
    floor = np.minimum(rng.integers(1, 25, frame.height), total)
    gone = rng.random(frame.height) < 0.02
    return frame.with_columns(price_wan_ping=pl.col("price_wan_ping") * pl.Series(np.exp(effect * floor)),
                              floor=pl.Series([None if g else int(f) for f, g in zip(floor, gone)], dtype=pl.Int64),
                              total_floors=pl.Series(total, dtype=pl.Int64))


def test_the_floor_columns_come_after_the_twelve_served_ones():
    frame = with_floors(synthetic(300))
    model = T.fit(frame, trees=5)
    served = T._matrix(frame, model["towns"], model["own"])
    plain, floors = study.design(frame, model, False), study.design(frame, model, True)
    np.testing.assert_array_equal(plain, served)
    assert plain.shape[1] == 12 and floors.shape == (300, 14)
    np.testing.assert_array_equal(floors[:, :12], served)
    np.testing.assert_array_equal(floors[:, 12], frame["floor"].cast(pl.Float64).fill_null(math.nan).to_numpy())
    np.testing.assert_array_equal(floors[:, 13], frame["total_floors"].cast(pl.Float64).to_numpy())


# ---- the comparison ----

@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(T, "ONLINE_TREES", 40)
    monkeypatch.setattr(study, "LARGER_TREES", 20)
    monkeypatch.setattr(study, "FOREST_TREES", 12)
    monkeypatch.setattr(study, "FOREST_BATCH", 6)


def test_the_configurations_are_the_approved_ones():
    assert study.CONFIGS == ("prod", "prod_floor", "extra_trees", "extra_trees_floor", "larger", "larger_floor")
    assert (T.ONLINE_TREES, study.LARGER_TREES, study.LARGER_LEAVES, study.LARGER_MIN_LEAF) == (800, 400, 255, 20)
    assert (study.FOREST_TREES, study.FOREST_MIN_LEAF) == (100, 3) and study.FOREST_TREES % study.FOREST_BATCH == 0
    assert study.TASKS == ("w0", "w1", "w2", "w3", *(f"spatial-{k}" for k in range(5)), *(f"spatiotemporal-{k}" for k in range(5)))


def test_the_prod_column_is_the_served_model(small):
    frame = with_floors(synthetic(3000))
    origin, end = T.WINDOWS[2]
    known, test = T.split(frame, origin, end)
    clean = T.fence(known, known)
    model = T.fit(clean, online=True)                # the model online when the backtest was run
    test = T._known(T.fence(test, clean), model)
    expected = dict(zip(test["deal_id"].to_list(), np.exp(T.predict_log(model, test)).tolist()))
    found = study.evaluate(frame, "w2", ("prod",))
    assert sorted(found["deal_id"].to_list()) == sorted(expected)
    for row in found.iter_rows(named=True):
        assert row["prod"] == pytest.approx(expected[row["deal_id"]], rel=1e-9)
    assert found.columns == ["deal_id", "kind", "county", "place", "origin", "task", "actual", "prod"]
    assert found["actual"].to_list() == [dict(test.select("deal_id", "price_wan_ping").iter_rows())[i] for i in found["deal_id"].to_list()]


def test_every_configuration_scores_the_same_deals(small):
    found = study.evaluate(with_floors(synthetic(3000)), "w2")
    assert found.columns[7:] == list(study.CONFIGS) and found.height > 200
    for name in study.CONFIGS:
        values = found[name].to_numpy()
        assert np.isfinite(values).all() and (values > 0).all(), name


def test_prices_that_were_not_public_cannot_change_a_prediction(small):
    frame = with_floors(synthetic(3000))
    cut = T.WINDOWS[2][0] - timedelta(days=T.CAL_DAYS)
    tampered = frame.with_columns(pl.when(pl.col("available_on") > cut).then(pl.col("price_wan_ping") * 1.3)
                                  .otherwise("price_wan_ping"))
    before, after = (study.evaluate(f, "w2").sort("deal_id") for f in (frame, tampered))
    both = before.join(after, on="deal_id", suffix="_after")
    assert both.height > 0.9 * before.height
    for name in study.CONFIGS:
        # Extra Trees adds its trees up in thread order, so the last digit may move; a leaked price would move far more.
        np.testing.assert_allclose(both[name].to_numpy(), both[f"{name}_after"].to_numpy(), rtol=1e-12)


@pytest.mark.parametrize("protocol", ["spatial", "spatiotemporal"])
def test_the_five_squares_cover_the_resale_test_once(small, protocol):
    frame = with_floors(synthetic(4000))
    whole = study.evaluate(frame, "w2", ("prod",)).filter(pl.col("kind") == "resale")
    parts = pl.concat([study.evaluate(frame, f"{protocol}-{k}", ("prod",)) for k in range(5)])
    assert parts["kind"].unique().to_list() == ["resale"]
    assert sorted(parts["deal_id"].to_list()) == sorted(whole["deal_id"].to_list())
    error = lambda rows: float(((rows["prod"] - rows["actual"]).abs() / rows["actual"]).mean())
    assert error(parts) != error(whole)


def test_a_floor_that_matters_is_learnt_by_every_learner(small):
    found = study.evaluate(with_floors(synthetic(7000), effect=0.03), "w2")
    error = {name: float(((found[name] - found["actual"]).abs() / found["actual"]).mean()) for name in study.CONFIGS}
    for name in ("prod", "extra_trees", "larger"):
        assert error[f"{name}_floor"] < error[name] - 0.01, (name, error)


# ---- the summary ----

def scored(task, kind, place, actual, **predicted):
    origin = T.WINDOWS[int(task[1])][0] if task.startswith("w") else T.WINDOWS[2][0]
    return {"deal_id": 0, "kind": kind, "county": place[:3], "place": place, "origin": origin, "task": task, "actual": actual,
            **{name: actual for name in study.CONFIGS}, **predicted}


def test_the_summary_counts_by_hand():
    rows = []
    for t in ("w0", "w3"):
        for town in "甲乙丙丁戊己庚辛壬癸":
            rows.append(scored(t, "resale", f"臺北市{town}區", 100.0, prod=120.0, extra_trees=110.0))
    # Extra Trees wins in one town and loses in the other: no conclusion.
    rows += [scored("w0", "presale", "臺北市甲區", 50.0, prod=55.0, extra_trees=50.0),
             scored("w0", "presale", "臺北市乙區", 50.0, prod=50.0, extra_trees=55.0)]
    rows += [scored("w3", "rent", "臺中市西屯區", 0.1, prod=0.11, extra_trees=0.12)]
    rows += [scored(f"spatial-{k}", "resale", "臺北市甲區", 100.0, prod=110.0, extra_trees=130.0) for k in range(5)]
    found = study.summarise(pl.DataFrame(rows))
    json.dumps(found, allow_nan=False)
    assert set(found) == {"windows", "unseen"} and set(found["windows"]) == {"all", "2025", "2026", "w0", "w3"}
    homes = found["windows"]["all"]["resale"]
    assert homes["n"] == 20 and found["windows"]["2025"]["resale"]["n"] == 10
    assert homes["configs"]["prod"] == pytest.approx({"mape": 0.2, "mae": 20.0})
    assert homes["configs"]["extra_trees"] == pytest.approx({"mape": 0.1, "mae": 10.0})
    better = homes["differences"]["extra_trees-prod"]
    assert better["verdict"] == "better" and better["mape"] == pytest.approx(-0.1) and better["high"] < 0
    assert homes["differences"]["larger-prod"]["verdict"] == "better"
    assert homes["differences"]["larger_floor-larger"]["verdict"] == "unclear"         # no difference at all
    presale = found["windows"]["all"]["presale"]["differences"]["extra_trees-prod"]
    assert presale["verdict"] == "unclear" and presale["low"] < 0 < presale["high"]
    rent = found["windows"]["2026"]["rent"]
    assert rent["configs"]["prod"]["mae"] == pytest.approx(100.0)                      # 元/坪/月, not 萬元
    assert rent["differences"]["extra_trees-prod"]["verdict"] == "worse"
    assert set(found["unseen"]) == {"spatial"} and found["unseen"]["spatial"]["resale"]["n"] == 5
    assert found["unseen"]["spatial"]["resale"]["differences"]["extra_trees-prod"]["verdict"] == "worse"
    assert set(homes["differences"]) == {
        "prod_floor-prod", "extra_trees-prod", "extra_trees_floor-prod", "extra_trees_floor-extra_trees",
        "extra_trees_floor-prod_floor", "larger-prod", "larger_floor-prod", "larger_floor-larger", "extra_trees_floor-larger_floor"}


def test_runs_resume_and_reports_are_never_replaced(small, tmp_path, capsys):
    with_floors(synthetic(3000)).write_parquet(tmp_path / "frame.parquet")
    assert study.main(["run", "--data", str(tmp_path), "--task", "w2"]) == 0
    saved = tmp_path / "predictions" / "w2.parquet"
    stamp = saved.stat().st_mtime_ns
    assert study.main(["run", "--data", str(tmp_path), "--task", "w2"]) == 0 and saved.stat().st_mtime_ns == stamp
    output = tmp_path / "result.json"
    assert study.main(["report", "--data", str(tmp_path), "--output", str(output)]) == 1       # thirteen tasks are missing
    assert not output.exists()
    done = pl.read_parquet(saved)
    for task in study.TASKS:
        origin = T.WINDOWS[int(task[1])][0] if task.startswith("w") else T.WINDOWS[2][0]
        done.with_columns(task=pl.lit(task), origin=pl.lit(origin)).write_parquet(tmp_path / "predictions" / f"{task}.parquet")
    assert study.main(["report", "--data", str(tmp_path), "--output", str(output)]) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert set(result["unseen"]) == {"spatial", "spatiotemporal"} and set(result["windows"]) == {"all", "2025", "2026", "w0", "w1", "w2", "w3"}
    assert study.main(["report", "--data", str(tmp_path), "--output", str(output)]) == 1       # never replaced
