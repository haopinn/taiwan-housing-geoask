"""網站與公開範圍｜點地圖上的一點會列出該點的所有成交，新的在前；缺的欄位不顯示也不猜，出錯時不洩漏路徑。

The deals behind one dot on the map: shown on hover and on double-click.
"""
import polars as pl
import pytest
from fastapi.testclient import TestClient

import app.p0b as p0b
from test_p0b_data import P_V1, P_V2, wgs
from test_p0b_service import ORIGIN, PRICES, Served, clock, live_world, located, silver  # noqa: F401

DETAILS = {"土地位置建物門牌": "測試路1號", "總價元": "20000000", "建物移轉總面積平方公尺": str(40 * 400 / 121),
           "土地移轉總面積平方公尺": "33.0579", "建物型態": "公寓(5樓含以下無電梯)", "移轉層次": "三層", "總樓層數": "五層",
           "建物現況格局-房": "3", "建物現況格局-廳": "2", "建物現況格局-衛": "1", "建築完成年月": "0831016",
           "主要用途": "住家用", "主要建材": "鋼筋混凝土造", "電梯": "無", "有無管理組織": "無", "備註": ""}


@pytest.fixture
def world(tmp_path, clock):  # noqa: F811
    """Four deals on one dot at P_V1 (rel1 rows 1-4) and a fifth 20 m away; row 2 is the newest, row 3 has a remark."""
    main_path = tmp_path / "rel1" / "main.parquet"
    main_path.parent.mkdir()
    rows = [{"source_row_id": str(i), "交易年月日": "1141101" if i == 2 else "1131015", **DETAILS,
             "備註": "親友間交易" if i == 3 else ""} for i in range(1, 6)]
    pl.DataFrame(rows).write_parquet(main_path)
    boundary, source, served = live_world(tmp_path, [
        *(located(i + 1, P_V1, price) for i, price in enumerate(PRICES[:4])),
        located(5, (P_V1[0] + 20, P_V1[1]), PRICES[4])])
    served.build = silver("build-1", served.build.located.to_dicts(), sales={"rel1": main_path})
    with TestClient(p0b.create_app(source, boundary, deals=p0b.deal_lookup(source)),
                    base_url=ORIGIN["Origin"]) as session:
        yield session, served, boundary


def at(session, lon, lat):
    return session.post("/api/deals", headers=ORIGIN, json={"longitude": lon, "latitude": lat})


def test_every_deal_at_the_dot_newest_first(world):
    session, _, _ = world
    lon, lat = wgs(*P_V1)
    body = at(session, lon + 1e-6, lat - 1e-6).json()     # a rendered dot is rounded to its map tile
    assert body["n"] == 4 and len(body["deals"]) == 4 and body["revision"] == "build-1"
    assert [d["date"] for d in body["deals"]] == ["2025-11-01", "2024-10-15", "2024-10-15", "2024-10-15"]
    newest = body["deals"][0]
    assert newest["total"] == "2,000 萬元" and newest["unit"] == "20.0 萬元/坪"    # the deal's unit price in the build
    items = dict(newest["items"])
    assert items == {"門牌": "測試路1號", "建物面積": "40 坪", "土地面積": "10 坪", "屋型": "公寓(5樓含以下無電梯)",
                     "樓層": "三層（共五層）", "格局": "3房2廳1衛", "屋齡": "31 年（1994-10-16 完工）", "用途": "住家用",
                     "建材": "鋼筋混凝土造", "電梯": "無", "管理組織": "無"}
    assert [dict(d["items"]).get("備註") for d in body["deals"]].count("親友間交易") == 1


def test_only_the_nearest_dot_counts(world):
    session, _, _ = world
    lon, lat = wgs(*P_V1)
    assert at(session, lon, lat).json()["n"] == 4
    assert at(session, *wgs(P_V1[0] + 19, P_V1[1])).json()["n"] == 1      # the fifth deal is a different dot
    assert at(session, *wgs(*P_V2)).json()["n"] == 0                     # nothing within reach


def test_missing_details_are_left_out_not_guessed():
    view = p0b.deal_view({"price_wan_ping": 33.06, "交易年月日": "1131015", "總價元": "", "建築完成年月": "",
                          "建物現況格局-房": "0", "建物現況格局-廳": "0", "建物現況格局-衛": "0"})
    assert view == {"date": "2024-10-15", "total": None, "unit": "33.1 萬元/坪", "items": []}


def test_deals_endpoint_rejects_bad_requests_and_hides_failures(world, tmp_path):
    session, served, boundary = world
    lon, lat = wgs(*P_V1)
    assert session.post("/api/deals", json={"longitude": lon, "latitude": lat}).status_code == 403
    for bad in ({"longitude": 191, "latitude": lat}, {"longitude": lon}, {"longitude": lon, "latitude": lat, "x": 1}):
        assert session.post("/api/deals", headers=ORIGIN, json=bad).status_code == 422
    missing = p0b.SilverMap(Served(None), boundary)

    def broken(*_):
        raise RuntimeError("/secret/path")

    for deals in (None, broken, p0b.deal_lookup(missing)):
        with TestClient(p0b.create_app(missing, boundary, deals=deals), base_url=ORIGIN["Origin"]) as other:
            response = at(other, lon, lat)
            assert response.status_code == 503 and "secret" not in response.text and str(tmp_path) not in response.text
