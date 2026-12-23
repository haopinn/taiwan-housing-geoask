"""研究回測｜全國成屋回測看不到目標的成交價，也只用預測當時已公開的成交；附近地點不足時不給空間預測，地圖不顯示樣本太少的行政區。"""
from datetime import date, timedelta
from types import SimpleNamespace

import polars as pl
import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")
pytest.importorskip("pyproj")

from research.national_resale_backtest import predict_rows, score_rows


def test_cutoff_unique_sites_and_blind_targets():
    def row(d, x, price, county="臺中市"):
        return dict(
            county=county, trade_date=d, available_on=d + timedelta(days=90),
            building_type="highrise", area_ping=25 + x % 17, rooms=3, age_years=12,
            price_wan_ping=price, x=float(x), y=2750000.0, location_group=str(x),
            source_release_id="synthetic", market="resale", record_key=f"{d}:{x}:{county}",
        )

    early = date(2022, 12, 1)
    training = [row(early, 320000 + 15 * i, 20 + i % 11) for i in range(100)]
    training += [row(early, 300100 + 100 * i, 50 + i) for i in range(4)]
    training += [
        row(early + timedelta(days=1), 300100, 51),
        row(date(2022, 12, 31), 300500, 80, "彰化縣"),
    ]
    targets = [row(date(2023, 3, day), 300000, 200) for day in (30, 31)]
    before, after = predict_rows(pl.DataFrame(training + targets))
    assert [before["sites"], after["sites"]] == [4, 5]
    assert before["spatial_weighted"] is None and before["space_time_weighted"] is None
    assert after["space_time_weighted"] > after["spatial_weighted"]
    assert after["spatial_weighted"] > after["ridge"]
    assert after["actual"] == 2_000_000

    changed = [dict(r, price_wan_ping=999) for r in targets]
    new_predictions = predict_rows(pl.DataFrame(training + changed))
    for actual, expected in zip(new_predictions, (before, after)):
        assert {k: v for k, v in actual.items() if k != "actual"} == {
            k: v for k, v in expected.items() if k != "actual"
        }


def test_thresholds_preserve_pair_and_fallback_denominators():
    records = [
        dict(actual=100, sites=4, ridge=70, spatial_weighted=None,
             space_time_weighted=None, kriging=None, extra_trees=90),
        dict(actual=100, sites=5, ridge=60, spatial_weighted=85,
             space_time_weighted=95, kriging=None, extra_trees=96),
        dict(actual=100, sites=20, ridge=90, spatial_weighted=70,
             space_time_weighted=80, kriging=60, extra_trees=95),
    ]
    for record in records:
        record["kriging_reason"] = None
    score = score_rows(records, min_sites=5)
    assert score["n_test"] == 3
    assert score["common_n"] == 1
    assert score["models"]["ridge"]["common_mae"] == 10
    assert score["models"]["space_time_weighted"]["coverage"] == pytest.approx(2 / 3)
    assert score["weighted_pair"]["n"] == 2
    assert score["weighted_pair"]["mae_delta"] == -10
    assert score["ridge_fallback"]["n"] == 3
    assert score["ridge_fallback"]["mae"] == pytest.approx(55 / 3)

    for cutoff in (10, 20):
        score = score_rows(records, min_sites=cutoff)
        assert score["weighted_pair"]["n"] == 1
        assert score["ridge_fallback"]["mae"] == 30


def test_map_layer_uses_paired_rows_and_suppresses_small_districts(monkeypatch, tmp_path):
    pytest.importorskip("geopandas")
    pytest.importorskip("pyproj")
    from shapely import box

    from research import national_resale_residual_layer as layer

    day = date(2023, 7, 1)
    test = pl.DataFrame({
        "record_key": list("0123456789"), "trade_date": [day] * 10,
        "county": ["臺中市"] * 10, "price_wan_ping": [10.0] * 10,
        "x": [220000.0] * 10, "y": [2670000.0] * 10,
    })
    records = [dict.fromkeys(layer.MODELS, 100000.0) for _ in range(10)]
    for record in records:
        record.update(county="臺中市", trade_date=day, actual=100000.0, extra_trees=80000.0, kriging=130000.0)
    records[-1]["kriging"] = None
    villages = [
        {"code": "a", "county": "臺中市", "town": "中區", "metric": box(220000, 2670000, 220200, 2670200)},
        {"code": "b", "county": "臺中市", "town": "東區", "metric": box(220200, 2670000, 220400, 2670200)},
    ]
    assigner = SimpleNamespace(assign=lambda *_: (list("aaaaabbbba"), ["assigned"] * 10))
    boundary = SimpleNamespace(villages=villages, assigner=assigner, crs=3826, sha="fixture")
    monkeypatch.setattr(layer, "load_snapshot", lambda _: (test, {"transactions_sha256": "fixture"}))
    monkeypatch.setattr(layer, "predict_rows", lambda _: records)
    monkeypatch.setattr(layer, "load_boundary", lambda _: boundary)
    output = layer.build_layer(tmp_path)
    assert output["metadata"]["n_paired"] == 9
    assert output["metadata"]["n_displayed"] == 5
    assert [f["properties"] for f in output["features"]] == [{
        "county": "臺中市", "town": "中區", "n": 5,
        "extra_trees_mae": 2.0, "extra_trees_median": 2.0,
        "kriging_mae": 3.0, "kriging_median": -3.0,
    }]
