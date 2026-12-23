"""估價模型｜估價模型只用估價日前已公開的成交訓練與校準；沒通過驗證的類型不開放，成屋沒過就整個不能發布。

Acceptance tests for the single model's data and protocol: what it may see, when it may go live, what is published.
"""
import hashlib
import json
import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from scripts import tree_model
from scripts.hedonic_model import load_hedonic, save
from scripts.tree_model import (WINDOWS, block_folds, calibration_split, evaluation_frame, fence, fit, half_widths, main,
                                paired_interval, predict_log, publish, release_days, split, verdict, verify)
from test_analysis_query import book, deal, points

ORIGIN, END = date(2026, 1, 1), date(2026, 6, 10)


def test_the_windows_are_the_approved_ones():
    assert WINDOWS == ((date(2025, 1, 1), date(2025, 7, 1)), (date(2025, 7, 1), date(2025, 12, 29)),
                       (date(2026, 1, 1), date(2026, 6, 10)), (date(2026, 6, 11), date(2026, 12, 10)))


def archive(folder, payload):
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    path = folder / f"sha256-{digest}.zip"
    path.write_bytes(payload)
    path.with_suffix(".json").write_text(json.dumps({"downloaded_at_utc": "2026-11-24T20:00:00+00:00"}))
    return path


def test_a_season_is_public_on_its_last_day_and_the_newest_package_when_downloaded(tmp_path):
    paths = [archive(tmp_path / f"season={name}", name.encode()) for name in ("114S1", "114S2", "114S3", "114S4")]
    latest = archive(tmp_path / "sales", b"latest")
    days = release_days([*paths, latest])
    assert [days[p.stem] for p in paths] == [date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31)]
    assert days[latest.stem] == date(2026, 11, 25)                   # 04:00 the next day in Taipei


def test_a_deal_is_known_after_ninety_days_and_not_before_it_was_first_published():
    deals = [deal(1, "信義區", "highrise", date(2025, 2, 1), 1000, 50),
             deal(2, "信義區", "highrise", date(2022, 3, 1), 1000, 60, None, "presale"),
             deal(3, "信義區", "highrise", date(2025, 2, 1), 1000, 70)]
    data = book(deals, ((1, "r2", "9"), (2, "r2", "8")))
    data = replace(data, members=data.members.filter(~((pl.col("deal_id") == 2) & (pl.col("release") == "r1"))))
    frame = evaluation_frame(data, points([("r2", "9", 1.0, 2.0)]), {"r1": date(2025, 3, 31), "r2": date(2025, 6, 30)})
    rows = {row["deal_id"]: row for row in frame.iter_rows(named=True)}
    assert len(rows) == frame.height == 3
    assert rows[1]["available_on"] == date(2025, 5, 2)               # trade + 90 days; r1 is the first release
    assert rows[2]["available_on"] == date(2025, 6, 30)              # presale: public only once handed over
    assert (rows[1]["x"], rows[1]["y"]) == (1.0, 2.0) and rows[3]["x"] is None


def group(prices, kind="resale", town="信義區"):
    return pl.DataFrame({"kind": [kind] * len(prices), "county": ["臺北市"] * len(prices), "town": [town] * len(prices),
                         "building_type": ["highrise"] * len(prices), "price_wan_ping": [float(p) for p in prices]})


def test_the_fence_drops_prices_three_times_off_the_training_median():
    training = group([28, 29, 30, 31, 32])                            # median 30
    assert fence(group([29, 10.01, 89.9, 9.9, 90.1, 95]), training)["price_wan_ping"].to_list() == [29, 10.01, 89.9]
    # The median comes from the training rows alone, never from the rows being judged.
    assert fence(group([95] * 50), training).height == 0
    # Too few training deals, another town or another kind: nothing to judge by, so the row stays.
    for rows, reference in ((group([95]), group([30] * 4)), (group([95], town="大安區"), training),
                            (group([0.1], kind="rent"), training)):
        assert fence(rows, reference).height == 1


def rows_for_split():
    cut, later = ORIGIN - timedelta(days=91), date(2026, 9, 30)
    cases = [  # kind, available_on, trade_date, age, x
        ("resale", cut, date(2025, 1, 1), 5.0, 1.0), ("resale", cut, date(2025, 1, 1), None, None),
        ("presale", cut, date(2025, 1, 1), None, None), ("rent", cut, date(2025, 1, 1), None, None),           # 0-3 fit
        ("resale", cut + timedelta(days=1), date(2025, 2, 1), 5.0, 1.0), ("presale", ORIGIN, date(2025, 2, 1), None, None),
        ("rent", ORIGIN, date(2025, 2, 1), 5.0, 1.0),
        ("resale", ORIGIN, date(2025, 2, 1), None, 1.0), ("resale", ORIGIN, date(2025, 2, 1), 5.0, None),
        ("rent", ORIGIN, date(2025, 2, 1), 5.0, None), ("rent", ORIGIN, date(2025, 2, 1), None, 1.0),
        ("resale", ORIGIN + timedelta(days=1), date(2025, 3, 1), 5.0, 1.0),                                   # 4-11 nowhere
        ("resale", later, ORIGIN, 5.0, 1.0), ("presale", later, END, None, None), ("rent", later, END, 5.0, 1.0),  # 12-14 test
        ("resale", later, END + timedelta(days=1), 5.0, 1.0), ("resale", later, ORIGIN, 5.0, None),
        ("rent", later, ORIGIN, None, 1.0)]
    return pl.DataFrame([{"deal_id": i, "kind": k, "available_on": a, "trade_date": t, "age_years": age, "x": x, "y": x}
                         for i, (k, a, t, age, x) in enumerate(cases)])


def test_split_uses_only_what_was_public_and_tests_what_is_served():
    """Anything public may train. The test is what a user can ask: homes and leases with a place and an age, and
    presale contracts, which have neither."""
    parts = split(rows_for_split(), ORIGIN, END)
    assert [part["deal_id"].to_list() for part in parts] == [[0, 1, 2, 3], [12, 13, 14]]


def test_interval_widths_come_from_deals_signed_after_the_calibrator_stopped_learning():
    """For a valuation on 2025-01-01 the calibrator knows what was public 271 days earlier, on 2024-04-05. It is scored
    on later deals only: one signed before that day may be in a building the calibrator already knows."""
    origin, cut = date(2025, 1, 1), date(2024, 4, 5)
    signed, public = date(2024, 8, 1), date(2024, 10, 30)
    cases = [  # kind, trade_date, available_on, age, x
        ("presale", date(2024, 1, 1), cut, None, None), ("resale", date(2024, 1, 1), cut, None, None),
        ("rent", date(2024, 1, 1), cut, None, None),                                                          # 0-2 fit
        ("presale", date(2024, 3, 1), date(2024, 5, 30), None, None), ("presale", cut, date(2024, 7, 4), None, None),
        ("resale", date(2024, 3, 1), date(2024, 5, 30), 5.0, 1.0),                                            # 3-5 nowhere
        ("presale", cut + timedelta(days=1), date(2024, 7, 5), None, None), ("presale", signed, public, None, None),
        ("resale", signed, public, 5.0, 1.0), ("rent", signed, origin, 5.0, 1.0),                             # 6-9 calibrate
        ("resale", signed, public, 5.0, None), ("rent", signed, public, None, 1.0),                           # 10-11 not served
        ("presale", date(2024, 11, 1), date(2025, 1, 30), None, None),
        ("resale", signed, origin + timedelta(days=1), 5.0, 1.0)]                                             # 12-13 not public yet
    frame = pl.DataFrame([{"deal_id": i, "kind": k, "trade_date": t, "available_on": a, "age_years": age, "x": x, "y": x}
                          for i, (k, t, a, age, x) in enumerate(cases)])
    assert [part["deal_id"].to_list() for part in calibration_split(frame, origin)] == [[0, 1, 2], [6, 7, 8, 9]]


ROOF = {"floor": 5, "total_floors": 14}


def projects(n=400, seed=5):
    """Presale contracts come in projects: each sells 40 over five months, at its own price and its own floor area."""
    rng = np.random.default_rng(seed)
    place = {"county": "臺中市", "town": "西屯區", "building_type": "highrise", "rooms": 3}
    rows = []
    for _ in range(n):
        start, area = date(2022, 7, 1) + timedelta(days=int(rng.integers(0, 1100))), float(rng.uniform(15, 60))
        level = 4 + float(rng.normal(0, 0.2))
        for _ in range(40):
            trade = start + timedelta(days=int(rng.integers(0, 150)))
            price = math.exp(level + float(rng.normal(0, 0.03)))
            rows.append({**place, "kind": "presale", "trade_date": trade, "area_ping": area, "age_years": None, "x": None, "y": None,
                         "price_wan_ping": price, "available_on": trade + timedelta(days=90), **ROOF})
    for i in range(1100):
        trade = date(2022, 7, 1) + timedelta(days=i)
        rows.append({**place, "kind": "resale", "trade_date": trade, "area_ping": 30.0, "age_years": float(i % 40),
                     "x": 200_000.0 + i, "y": 2_700_000.0, "price_wan_ping": 40.0, "available_on": trade + timedelta(days=90), **ROOF})
    return pl.DataFrame(rows, schema_overrides={"x": pl.Float64, "y": pl.Float64, "age_years": pl.Float64})


def test_the_interval_covers_projects_nobody_has_seen_before(monkeypatch):
    monkeypatch.setattr(tree_model, "TREES", 100)
    origin, frame = date(2025, 1, 1), projects()
    known, test = split(frame, origin, date(2025, 7, 1))
    test = test.filter(pl.col("kind") == "presale")
    missed = np.abs(np.log(test["price_wan_ping"].to_numpy()) - predict_log(fit(known), test))
    width = tree_model._halves(frame, origin)[0]["presale"]["counties"]["臺中市"]
    assert test.height > 2000 and 0.9 <= (missed <= width).mean() <= 1.0      # the 91-day rule covered 61% at 80%


def synthetic(n=7000, seed=11, per_floor=0.0):
    """All three kinds in three cities. Homes and leases depend on the place, presale contracts on the area; `per_floor` adds to all."""
    rng, tall = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    rows = []
    for i in range(n):
        kind = ("resale", "resale", "resale", "presale", "rent")[i % 5]
        c = (i // 5) % 3
        county, town = (("臺北市", "信義區"), ("新北市", "板橋區"), ("臺中市", "西屯區"))[c]
        trade = date(2022, 7, 1) + timedelta(days=int(rng.integers(0, 1600)))
        age = None if kind == "presale" else float(rng.uniform(0, 40))
        area, east, located = float(rng.uniform(15, 60)), float(rng.uniform(0, 12_000)), kind != "presale" and rng.random() < 0.8
        log_price = {"resale": 4 + 0.3 * c + east / 12_000 - 0.01 * (age or 0), "presale": 4 + 0.3 * c + 0.4 * math.log(area / 30),
                     "rent": -2.4 + 0.3 * c + east / 24_000 - 0.003 * (age or 0)}[kind] + float(rng.normal(0, 0.1))
        total = int(tall.integers(5, 21))
        floor = int(tall.integers(1, total + 1))
        log_price += per_floor * (floor - 7)
        rows.append({"deal_id": i, "county": county, "town": town, "building_type": "highrise", "kind": kind,
                     "trade_date": trade, "area_ping": area, "rooms": int(rng.integers(1, 5)), "age_years": age,
                     "price_wan_ping": math.exp(log_price), "x": 200_000 + 100_000 * c + east if located else None,
                     "y": 2_700_000 + float(rng.uniform(0, 12_000)) if located else None,
                     "available_on": trade + timedelta(days=90), "floor": floor, "total_floors": total})
    return pl.DataFrame(rows, schema_overrides={"x": pl.Float64, "y": pl.Float64, "age_years": pl.Float64})


def test_prices_that_were_not_public_cannot_change_a_model(monkeypatch):
    monkeypatch.setattr(tree_model, "TREES", 30)
    frame = synthetic(3000, per_floor=0.03)
    cut = ORIGIN - timedelta(days=91)
    tampered = frame.with_columns(pl.when(pl.col("available_on") > cut).then(pl.col("price_wan_ping") * 2)
                                  .otherwise("price_wan_ping"))
    before, after = (fit(split(f, ORIGIN, END)[0], trees=30) for f in (frame, tampered))
    assert before == after
    later = frame.with_columns(pl.when(pl.col("available_on") > ORIGIN).then(pl.col("price_wan_ping") * 2)
                               .otherwise("price_wan_ping"))
    widths = tree_model._halves(frame, ORIGIN)
    assert widths == tree_model._halves(later, ORIGIN)
    known, unknown = widths                                            # a home whose floor is not given gets a wider interval
    assert set(known) == set(unknown) == {"resale", "presale", "rent"}
    assert all(0 < known[k]["default"] < unknown[k]["default"] for k in known)


def test_held_out_blocks_never_share_a_two_kilometre_square_with_training():
    frame = synthetic().filter(pl.col("x").is_not_null())
    test = frame.sample(800, seed=1)
    block = lambda f: set(zip((f["x"] / 2000).floor().to_list(), (f["y"] / 2000).floor().to_list()))
    seen = []
    folds = list(block_folds(frame, test))
    assert len(folds) == 5
    for training, held_out in folds:
        assert held_out.height and not block(training) & block(held_out)
        seen += held_out["deal_id"].to_list()
    assert sorted(seen) == sorted(test["deal_id"].to_list())
    assert [h["deal_id"].to_list() for _t, h in block_folds(frame, test)] == [h["deal_id"].to_list() for _t, h in folds]


def test_interval_widths_fall_back_to_the_whole_island_where_calibration_is_thin():
    residuals = np.concatenate([np.full(100, 0.1), np.full(99, 5.0), np.full(801, -0.3)])
    counties = ["臺東縣"] * 100 + ["南投縣"] * 99 + ["新北市"] * 801
    found = half_widths(residuals, counties)
    assert found["default"] == pytest.approx(5.0)                    # 95% quantile of the absolute residuals
    assert found["counties"] == pytest.approx({"臺東縣": 0.1, "新北市": 0.3})


def test_the_paired_interval_resamples_whole_towns():
    assert paired_interval(np.full(50, -1.0), ["a", "b"] * 25) == pytest.approx((-1.0, -1.0))
    rng = np.random.default_rng(0)
    diff = np.concatenate([np.full(200, -1.0), np.full(200, 0.9)]) + rng.normal(0, 0.1, 400)
    few = paired_interval(diff, ["a"] * 200 + ["b"] * 200)           # two towns that disagree: no conclusion
    many = paired_interval(diff - 0.5, [str(i) for i in range(400)])
    assert few[0] < -0.8 and few[1] > 0.7 and many[1] < 0
    assert few == paired_interval(diff, ["a"] * 200 + ["b"] * 200)


def score(mape, online, **more):
    return {"n": 900, "single": 5.0, "baseline": 5.5, "p95": 15.0, "coverage": 0.95, "mape": mape, "baseline_mape": online, **more}


def passing(mape, online, coverage=0.95, **more):
    unseen = {"n": 400, "single": 5.0, "baseline": 5.0, "coverage": 0.95, "mape": 0.1, "baseline_mape": 0.1}
    bare = {**score(online, online), "single": 5.4, "unseen": unseen, "counties": []}   # without a floor: not worse is enough
    return {**score(mape, online), "coverage": coverage, "unseen": unseen, "counties": [], "no_floor": bare, **more}


GOOD = {"resale": passing(0.14, 0.15, spatial=score(0.16, 0.17), spatiotemporal=score(0.16, 0.17)),
        "presale": passing(0.12, 0.13, coverage=0.92), "rent": passing(0.13, 0.14, coverage=0.98)}


def test_every_kind_has_its_own_verdict():
    """Everyone is judged against the model online today: better with a floor, not worse without one."""
    assert verdict(GOOD) == {"resale": [], "presale": [], "rent": []}
    bad = [("resale", {part: score(m, 0.17)}) for part in ("spatial", "spatiotemporal") for m in (0.17, 0.18)]
    for kind, row in GOOD.items():
        online, bare = row["baseline_mape"], row["no_floor"]
        bad += [(kind, change) for change in (
            {"mape": online}, {"n": 99}, {"no_floor": {**bare, "mape": online + 0.001}},
            *({"coverage": c} for c in (0.919, 0.981)), *({"unseen": {**row["unseen"], "coverage": c}} for c in (0.919, 0.981)),
            *({"no_floor": {**bare, "coverage": c}} for c in (0.919, 0.981)),
            *({"no_floor": {**bare, "unseen": {**bare["unseen"], "coverage": c}}} for c in (0.919, 0.981)))]
    assert len(bad) == 4 + 3 * 11
    for kind, change in bad:
        found = verdict({**GOOD, kind: {**GOOD[kind], **change}})
        assert len(found[kind]) == 1 and not any(found[k] for k in GOOD if k != kind), (kind, change)


@pytest.fixture(scope="module")
def checked():
    patch = pytest.MonkeyPatch()
    patch.setattr(tree_model, "WINDOWS", ((date(2025, 7, 1), date(2025, 12, 31)), (date(2026, 1, 1), date(2026, 6, 30))))
    patch.setattr(tree_model, "TREES", 60)
    patch.setattr(tree_model, "ONLINE_TREES", 60)
    patch.setattr(tree_model, "MIN_TEST", 20)
    frame = synthetic(per_floor=0.03)
    kin = frame.filter((pl.col("kind") == "resale") & (pl.col("deal_id") % 7 == 0)).with_columns(
        deal_id=pl.col("deal_id") + 100_000, price_wan_ping=pl.col("price_wan_ping") * 0.5)
    uncleaned = pl.concat([frame.filter(pl.col("kind") == "resale"), kin])     # sales to relatives at half price
    result = verify(frame, uncleaned)
    patch.undo()
    return result


def test_verify_measures_all_three_kinds_at_once(checked):
    json.dumps(checked, allow_nan=False)
    kinds = checked["kinds"]
    assert set(kinds) == {"resale", "presale", "rent"} and all(k["n"] > 20 for k in kinds.values())
    for found in kinds.values():                                               # the online model cannot see the floor
        assert found["single"] < found["baseline"] and found["mape"] < found["baseline_mape"]
        bare = found["no_floor"]                                               # the same deals, with their floors hidden
        assert bare["n"] == found["n"] and bare["baseline_mape"] == found["baseline_mape"]
        assert bare["mape"] > found["mape"] and 0.85 < bare["coverage"] <= 1.0 and 0.85 < bare["unseen"]["coverage"] <= 1.0
        assert {c["county"] for c in bare["counties"]} == {c["county"] for c in found["counties"]}
    assert 100 < kinds["rent"]["baseline"] < 1000                              # 元/坪/月, not 萬元
    assert kinds["resale"]["uncleaned"]["n"] > kinds["resale"]["n"] and kinds["resale"]["uncleaned"]["single"] > kinds["resale"]["single"]
    for part in ("spatial", "spatiotemporal"):
        assert kinds["resale"][part]["n"] > 0
    assert len(kinds["resale"]["interval"]) == 2
    for found in kinds.values():
        assert {c["county"] for c in found["counties"]} == {"臺北市", "新北市", "臺中市"}
        assert sum(c["n"] for c in found["counties"]) == found["n"] and 0.85 < found["coverage"] <= 1.0
        assert found["p95"] > found["single"] > 0
        # The calibration rule was chosen on 2025, so the windows from 2026 on are also judged by themselves.
        assert 0 < found["unseen"]["n"] < found["n"] and 0.85 < found["unseen"]["coverage"] <= 1.0
    for part in ("spatial", "spatiotemporal"):
        square = kinds["resale"][part]
        assert square["p95"] > square["single"] > 0 and square["mape"] < square["baseline_mape"]
        assert square["mape"] < square["no_floor"]["mape"] < 1
    assert checked["schema_version"] == 3 and checked["interval_level"] == 0.95 and list(checked["coverage_band"]) == [0.92, 0.98]
    # MAPE, the mean of |estimate - price| / price, is reported for every group.
    for found in kinds.values():
        for group in (found, found["unseen"], *found["counties"]):
            assert 0 < group["mape"] < 1
    for part in ("spatial", "spatiotemporal", "uncleaned"):
        assert 0 < kinds["resale"][part]["mape"] < 1
    # A linear regression on house attributes alone, on the same test deals: it cannot see the place, which drives price.
    alone = kinds["resale"]["attributes_only"]
    assert 0 < alone["n"] <= kinds["resale"]["n"] and alone["mape"] > kinds["resale"]["mape"]


def test_a_kind_that_fails_stays_closed_and_homes_decide_everything(checked):
    assert checked["passed"] == (not checked["failures"]["resale"])
    assert checked["open"] == ([k for k in ("resale", "presale", "rent") if not checked["failures"][k]] if checked["passed"] else [])


def county(name, n, single):
    return {"county": name, "n": n, "single": single, "baseline": 9.0, "p95": 30.0, "coverage": 0.95, "thin": n < 100}


VERIFIED = {"schema_version": 3, "passed": True, "interval_level": 0.95, "coverage_band": [0.92, 0.98], "open": ["resale", "rent"], "failures": {"resale": [], "presale": ["x"], "rent": []}, "kinds": {
    "resale": {**GOOD["resale"], "counties": [county("臺北市", 500, 11.0), county("臺東縣", 9, 3.0)],
               "no_floor": {**GOOD["resale"]["no_floor"], "counties": [county("臺北市", 500, 12.0), county("臺東縣", 9, 3.0)]}},
    "presale": {**GOOD["presale"], "counties": [county("臺中市", 500, 6.0)]},
    "rent": {**GOOD["rent"], "single": 150.0, "counties": [county("臺北市", 120, 170.0)]}}}


def test_a_published_model_is_one_file_for_all_kinds(tmp_path, monkeypatch):
    monkeypatch.setattr(tree_model, "TREES", 40)
    as_of, frame = date(2026, 6, 10), synthetic(4000, per_floor=0.03)
    payload = publish(frame, VERIFIED, as_of)
    assert (payload["kind"], payload["status"], payload["as_of"], payload["schema_version"], payload["open"]) == (
        "single_tree", "experimental", "2026-06-10", 3, ["resale", "rent"])
    public = frame.filter(pl.col("available_on") <= as_of)
    assert payload["model"] == fit(fence(public, public), trees=40) and len(payload["model"]["trees"]) == 40
    assert payload["metrics"]["resale"] == {
        "mae": 5.0, "baseline_mae": 5.5, "p95": 15.0, "n_test": 900, "coverage": 0.95, "mape": 0.14, "baseline_mape": 0.15,
        "counties": {"臺北市": 11.0},                                            # a thin county has no figure of its own
        "no_floor": {"mae": 5.4, "p95": 15.0, "coverage": 0.95, "mape": 0.15, "counties": {"臺北市": 12.0}}}
    assert payload["interval_level"] == 0.95
    assert payload["metrics"]["rent"]["mae"] == 150.0 and set(payload["metrics"]) == {"resale", "presale", "rent"}
    for kind in ("resale", "presale", "rent"):
        known, unknown = payload["half_width_log"][kind], payload["half_width_log_no_floor"][kind]
        assert set(known) == set(unknown) == {"default", "counties"} and 0 < known["default"] < unknown["default"] < 0.9
    assert payload["effects"][0]["name"] == "屋齡多 1 年" and payload["effects"][0]["pct"] < 0

    unseen = frame.with_columns(pl.when(pl.col("available_on") > as_of).then(pl.col("price_wan_ping") * 2)
                                .otherwise("price_wan_ping"))
    assert publish(unseen, VERIFIED, as_of) == payload

    path = tmp_path / "single.json"
    save(payload, path)
    assert load_hedonic(path) == payload
    (tmp_path / "tampered.json").write_text(json.dumps({**payload, "open": ["resale", "presale", "rent"]}))
    (tmp_path / "old.json").write_text(json.dumps({**payload, "kind": "tree_hgb"}))
    assert load_hedonic(tmp_path / "tampered.json") is None and load_hedonic(tmp_path / "old.json") is None


def test_a_failed_check_cannot_be_published(tmp_path):
    with pytest.raises(ValueError):
        publish(synthetic(500), {**VERIFIED, "passed": False}, date(2026, 6, 10))
    failed, existing = tmp_path / "failed.json", tmp_path / "existing.json"
    failed.write_text(json.dumps({**VERIFIED, "passed": False}))
    existing.write_text("{}")
    assert main(["publish", "--verification", str(failed), "--output", str(tmp_path / "new.json")]) == 1
    assert main(["verify", "--output", str(existing)]) == main(
        ["publish", "--verification", str(failed), "--output", str(existing)]) == 1
    assert not (tmp_path / "new.json").exists() and existing.read_text() == "{}"


def test_the_p95_error_is_an_observed_error_that_95_percent_stay_within():
    errors = pl.DataFrame({"single": [float(i) for i in range(1, 101)], "baseline": [0.0] * 100, "covered": [True] * 100,
                           "pct": [0.0] * 100, "baseline_pct": [0.0] * 100})
    assert tree_model._means(errors)["p95"] == 96.0                  # the 96th of 100 errors: 95 lie below it
    assert tree_model._means(errors.head(0))["p95"] == 0.0


def test_mape_is_the_mean_percentage_error():
    errors = pl.DataFrame({"single": [1.0, 3.0], "baseline": [0.0, 0.0], "covered": [True, False], "pct": [0.1, 0.3],
                           "baseline_pct": [0.2, 0.6]})
    found, empty = tree_model._means(errors), tree_model._means(errors.head(0))
    assert (found["mape"], found["baseline_mape"]) == pytest.approx((0.2, 0.4)) and empty["mape"] == empty["baseline_mape"] == 0.0


def test_a_verification_for_another_interval_cannot_publish():
    for stale in ({**VERIFIED, "interval_level": 0.8}, {**VERIFIED, "coverage_band": [0.75, 0.85]},
                  {k: v for k, v in VERIFIED.items() if k != "interval_level"},
                  {k: v for k, v in VERIFIED.items() if k != "schema_version"}, {**VERIFIED, "schema_version": 2}):
        with pytest.raises(ValueError):
            tree_model._require_passed(stale)
    tree_model._require_passed(VERIFIED)


def test_a_model_with_95_percent_intervals_has_its_own_schema(tmp_path, monkeypatch):
    from scripts import hedonic_model
    monkeypatch.setattr(tree_model, "TREES", 20)
    payload = publish(synthetic(2000), VERIFIED, date(2026, 6, 10))

    def stored(**changes):
        found = {**payload, **changes}
        found["version"] = hedonic_model._version(found)
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.json"
        path.write_text(json.dumps(found), encoding="utf-8")
        return path

    assert payload["schema_version"] == 3                             # readers that know no floors refuse it
    for version in (1, 2, 3):                                         # the champions before it can still be served
        assert hedonic_model.load_hedonic(stored(schema_version=version)) is not None
    assert hedonic_model.load_hedonic(stored(schema_version=4)) is None
    assert hedonic_model.load_hedonic(stored(kind="hedonic_ridge")) is None   # a Ridge file stays on schema 1


# Hypothesis: the same protocol rules over random deals, not only the hand-made ones above.
DAYS = st.dates(min_value=date(2017, 1, 1), max_value=date(2026, 12, 31))
ORIGINS = st.dates(min_value=date(2025, 1, 1), max_value=date(2026, 6, 30))
# Days from origin when a row becomes public. The cuts sit at -91 and -271, so those neighbourhoods are sampled often.
OFFSETS = st.one_of(st.integers(-400, 120), st.integers(-95, -86), st.integers(-275, -266))
ROWS = st.lists(st.tuples(st.sampled_from(("resale", "presale", "rent")), OFFSETS, st.integers(0, 60),
                          st.booleans(), st.booleans()), max_size=60)
COORD = st.one_of(st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
                  st.integers(-4000, 4000).map(lambda k: k * 500.0))  # multiples of 500 land on the 2 km edges


def public_rows(origin, rows):
    """Rows as evaluation_frame makes them: public `offset` days from origin, never sooner than 90 days after signing."""
    return pl.DataFrame([{"deal_id": i, "kind": kind, "trade_date": origin + timedelta(days=offset - 90 - lag),
                          "available_on": origin + timedelta(days=offset),
                          "age_years": 5.0 if has_age else None, "x": 1.0 if located else None}
                         for i, (kind, offset, lag, has_age, located) in enumerate(rows)],
                        schema={"deal_id": pl.Int64, "kind": pl.String, "trade_date": pl.Date, "available_on": pl.Date,
                                "age_years": pl.Float64, "x": pl.Float64})


@settings(max_examples=100, deadline=None)
@given(DAYS, DAYS, DAYS)
def test_a_deal_is_public_ninety_days_after_signing_or_at_its_first_release_if_later(trade, first, second):
    data = book([deal(1, "信義區", "highrise", trade, 1000, 50)], ((1, "r2", "9"),))
    frame = evaluation_frame(data, points([]), {"r1": first, "r2": second})
    assert frame["available_on"].to_list() == [max(trade + timedelta(days=90), min(first, second))]


@settings(max_examples=100, deadline=None)
@given(ROWS, ORIGINS)
def test_split_trains_only_on_public_deals_and_never_tests_a_deal_it_trained_on(rows, origin):
    cut, end = origin - timedelta(days=91), origin + timedelta(days=180)
    fit_rows, test = split(public_rows(origin, rows), origin, end)
    assert all(day <= cut for day in fit_rows["available_on"].to_list())
    assert all(origin <= day <= end for day in test["trade_date"].to_list())
    assert all(kind == "presale" or (x is not None and age is not None)
               for kind, x, age in test.select("kind", "x", "age_years").rows())
    assert not set(fit_rows["deal_id"].to_list()) & set(test["deal_id"].to_list())


@settings(max_examples=100, deadline=None)
@given(ROWS, ORIGINS)
def test_calibration_scores_only_deals_the_calibrator_never_saw(rows, origin):
    cut = origin - timedelta(days=271)
    fit_rows, calibration = calibration_split(public_rows(origin, rows), origin)
    assert all(day <= cut for day in fit_rows["available_on"].to_list())
    assert all(trade > cut and public <= origin for trade, public in calibration.select("trade_date", "available_on").rows())
    assert not set(fit_rows["deal_id"].to_list()) & set(calibration["deal_id"].to_list())


@settings(max_examples=200, deadline=None)
@given(st.lists(st.floats(0, 1e9, allow_nan=False, allow_infinity=False), min_size=1, max_size=300))
def test_p95_is_an_observed_error_that_at_least_95_percent_do_not_exceed(errors):
    values = np.array(errors)
    p95 = tree_model._p95(values)
    assert p95 in errors and (values <= p95).mean() >= 0.95


@settings(max_examples=100, deadline=None)
@given(st.lists(st.tuples(st.floats(-3, 3, allow_nan=False), st.sampled_from(["臺東縣", "南投縣", "新北市"])),
                min_size=1, max_size=400))
def test_a_county_has_its_own_width_only_with_enough_calibration_deals(pairs):
    residuals, counties = [r for r, _ in pairs], [c for _, c in pairs]
    absolute = np.abs(np.array(residuals))
    found = half_widths(residuals, counties)
    assert found["default"] == pytest.approx(np.quantile(absolute, tree_model.QUANTILE))
    thick = {c for c in set(counties) if counties.count(c) >= tree_model.MIN_COUNTY_CAL}
    assert set(found["counties"]) == thick
    for county in thick:
        mask = np.array([c == county for c in counties])
        assert found["counties"][county] == pytest.approx(np.quantile(absolute[mask], tree_model.QUANTILE))


@settings(max_examples=100, deadline=None)
@given(st.lists(st.tuples(COORD, COORD), min_size=1, max_size=80), st.lists(st.tuples(COORD, COORD), min_size=1, max_size=40))
def test_a_two_kilometre_square_is_never_on_both_sides_for_any_coordinates(train_xy, test_xy):
    def frame(points_xy, first_id):
        return pl.DataFrame({"deal_id": list(range(first_id, first_id + len(points_xy))),
                             "x": [x for x, _ in points_xy], "y": [y for _, y in points_xy]},
                            schema={"deal_id": pl.Int64, "x": pl.Float64, "y": pl.Float64})

    def squares(part):
        return set(zip(np.floor(part["x"].to_numpy() / tree_model.BLOCK_M).tolist(),
                       np.floor(part["y"].to_numpy() / tree_model.BLOCK_M).tolist()))

    train, test = frame(train_xy, 0), frame(test_xy, 1000)
    folds = list(block_folds(train, test))
    assert sorted(i for _, held in folds for i in held["deal_id"].to_list()) == sorted(test["deal_id"].to_list())
    for training, held in folds:
        assert not squares(training) & squares(held)
