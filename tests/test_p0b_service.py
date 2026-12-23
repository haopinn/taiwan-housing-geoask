"""網站與公開範圍｜地圖與村里面板跟著上線的版本更新，沒有可用版本時回報錯誤、不洩漏路徑；其他網站送來的請求會拒絕，村里名稱不送給外部模型。"""
import json
from datetime import date
import subprocess
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("geopandas")
pytest.importorskip("pyarrow")
pytest.importorskip("pyproj")

import app.llm as llm  # noqa: E402
import app.p0b as p0b  # noqa: E402
from app.analysis_query import DEAL_SCHEMA, EXCLUDED_SCHEMA, MEMBER_SCHEMA, DealBook  # noqa: E402
from app.llm import MODEL, PI_PROVIDER  # noqa: E402
from app.p0b import (  # noqa: E402
    INTENT_SCHEMA, PHRASES, IntentResult, SilverMap, annual_label, classify_chat, create_app, main, ping_wan,
)
from app.silver import Silver  # noqa: E402
from scripts.p0b_data import BOUNDARY_VERSION, BuildError, load_boundary  # noqa: E402
from test_p0b_data import AS_OF, P_V1, P_V2, boundary, wgs  # noqa: E402

ORIGIN = {"Origin": "http://127.0.0.1"}
A = "1000101001"  # 臺北市中正區 仁愛里
B = "1000102001"  # 臺北市大同區 仁愛里
PRICES = [10.0, 20.0, 30.0, 40.0, 50.0]  # 萬元/坪; the fifth arrives with the second build


LOCATED_SCHEMA = {"deal_id": pl.Int64, "release": pl.String, "row_id": pl.String, "longitude": pl.Float64,
                  "latitude": pl.Float64, "village_code": pl.String, "village_status": pl.String, "precision": pl.String,
                  "x": pl.Float64, "y": pl.Float64, "county": pl.String, "town": pl.String, "kind": pl.String,
                  "trade_date": pl.Date, "price_wan_ping": pl.Float64}


def located(deal_id, point, price, *, year=2024, kind="resale", cache=(A, "assigned"), release="rel1"):
    """A located deal as fct_located_deals and fct_deals give it; cache=None means no village cached for the point."""
    lon, lat = wgs(*point)
    code, status = cache if cache is not None else (None, None)
    return {"deal_id": deal_id, "release": release, "row_id": str(deal_id), "longitude": lon, "latitude": lat,
            "village_code": code, "village_status": status, "precision": "building", "x": float(point[0]),
            "y": float(point[1]), "county": "臺北市", "town": "中正區", "kind": kind,
            "trade_date": date(year, 10, 15), "price_wan_ping": price}


def silver(build_id, rows, sales=None) -> Silver:
    frame = pl.DataFrame(rows, schema=LOCATED_SCHEMA)
    book = DealBook(deals=pl.DataFrame(schema=DEAL_SCHEMA), members=pl.DataFrame(schema=MEMBER_SCHEMA),
                    excluded=pl.DataFrame(schema=EXCLUDED_SCHEMA), releases=1, captured_on=None)
    return Silver(build_id=build_id, as_of=AS_OF, book=book, points=frame.select("deal_id", "x", "y"), located=frame,
                  sales=sales or {}, mains=[], rents=[], checked_epoch=None)


class Served:
    """Stands in for SilverSource: serves the build it holds; a test publishes a new build by replacing it."""

    def __init__(self, build):
        self.build = build

    def current(self):
        if self.build is None:
            raise BuildError("no Silver build yet")
        return self.build


def live_world(tmp_path: Path, rows=None, public=False):
    """Village A holds the first four prices of 2024; the returned holder can publish another build."""
    prepared = load_boundary(boundary(tmp_path / "boundary"))
    rows = rows if rows is not None else [located(i + 1, P_V1, price) for i, price in enumerate(PRICES[:4])]
    served = Served(silver("build-1", rows))
    return prepared, SilverMap(served, prepared, public=public), served


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(p0b, "taipei_today", lambda: AS_OF)


def assistant(text):
    return {"role": "assistant", "provider": PI_PROVIDER, "model": MODEL, "stopReason": "stop",
            "content": [{"type": "text", "text": text}], "usage": {"input": 1, "output": 1}}


def pi_stdout(intent):
    events = [{"type": "agent_start"}, {"type": "agent_end", "messages": [assistant(json.dumps({"intent": intent}))]},
              {"type": "agent_settled", "aborted": False}]
    return "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events).encode()


class FakeClassifier:
    def __init__(self, result=None):
        self.result = result
        self.calls = []

    def __call__(self, question_id):
        self.calls.append(question_id)
        return self.result or IntentResult(intent=question_id)


class FakePi:
    def __init__(self, stdout):
        self.stdout = stdout
        self.args = None

    def __call__(self, args, **kwargs):
        self.args = args
        return subprocess.CompletedProcess(args, 0, stdout=self.stdout)


def annual(scope_body):
    return {row["year"]: row for row in scope_body["annual"]}


def test_annual_labels_and_ping_conversion():
    assert annual_label({"n": 0, "median": None}) == "無已定位成交"
    assert annual_label({"n": 4, "median": None}) == "樣本不足"
    assert annual_label({"n": 5, "median": 30.04}) == "30.0 萬元/坪"
    assert ping_wan(None) is None
    assert ping_wan(99.15) == "99.2"
    assert ping_wan(0.05) == "0.1"  # exactly half rounds up


def test_village_scope_and_chat_follow_the_served_build(tmp_path, clock):
    boundary, source, served = live_world(tmp_path)
    fake = FakeClassifier()
    with TestClient(create_app(source, boundary, fake), base_url=ORIGIN["Origin"]) as browser:
        overview = browser.get("/api/overview").json()
        assert overview["count"] == 4 and overview["boundary_version"] == BOUNDARY_VERSION
        assert overview["revision"] == "build-1" and len(overview["points"]["features"]) == 4
        scope = browser.get(f"/api/scope?village_code={A}").json()
        assert "overview" not in scope and scope["revision"] == "build-1"
        assert scope["located"] == 4 and annual(scope)[2024] == {"year": 2024, "n": 4, "median": None, "ping_wan": None}

        # The next build adds a fifth deal whose point has no cached village: it is placed by the polygons.
        served.build = silver("build-2", [*served.build.located.to_dicts(), located(5, P_V1, PRICES[4], cache=None)])
        updated = browser.get(f"/api/scope?village_code={A}").json()
        assert updated["revision"] == "build-2" and "overview" not in updated
        assert annual(updated)[2024] == {"year": 2024, "n": 5, "median": 30.0, "ping_wan": "30.0"}
        assert browser.get("/api/overview").json()["count"] == 5

        count = browser.post("/api/chat", headers=ORIGIN, json={"village_code": A, "question_id": "count"}).json()
        assert count["revision"] == "build-2" and count["village_code"] == A and "overview" not in count
        assert "已定位成交 5 筆" in count["answer"] and count["scope"]["located"] == 5
        median = browser.post("/api/chat", headers=ORIGIN,
                              json={"village_code": A, "question_id": "annual_median"}).json()
        assert "overview" not in median and "2024 年 30.0 萬元/坪（n=5）" in median["answer"]
        assert "2023 年 無已定位成交（n=0）" in median["answer"]
        stale = {"village_code": A, "question_id": "count", "revision": count["revision"]}
        assert browser.post("/api/chat", headers=ORIGIN, json=stale).status_code == 422  # revision is no longer an input

        assert browser.get("/report.html").status_code == 404
        assert "download" not in browser.get("/").text
        assert fake.calls == ["count", "annual_median"]


def test_the_map_keeps_resale_deals_of_its_years_in_named_villages(tmp_path, clock):
    rows = [located(1, P_V1, 10.0), located(2, P_V2, 20.0, cache=None),           # B by its polygon
            located(3, P_V1, 30.0, kind="presale"), located(4, P_V1, 40.0, year=2021),
            located(5, P_V1, 50.0, cache=(None, "no_hit")), located(6, P_V1, 60.0, kind="rent")]
    boundary, source, _ = live_world(tmp_path, rows)
    with TestClient(create_app(source, boundary), base_url=ORIGIN["Origin"]) as browser:
        assert browser.get("/api/overview").json()["count"] == 2
        assert browser.get(f"/api/scope?village_code={A}").json()["located"] == 1
        assert browser.get(f"/api/scope?village_code={B}").json()["located"] == 1


def test_bbox_is_static_and_limited(tmp_path, clock):
    boundary, source, _ = live_world(tmp_path)
    west, south = wgs(250000, 2770000)
    east, north = wgs(250100, 2770100)
    box = {"west": west - 0.0002, "south": south - 0.0002, "east": east + 0.0002, "north": north + 0.0002}
    with TestClient(create_app(source, boundary), base_url=ORIGIN["Origin"]) as browser:
        only_a = browser.get("/api/villages", params=box).json()
        assert [f["id"] for f in only_a["features"]] == [A]
        assert set(only_a["features"][0]["properties"]) == {"village_code", "county", "town", "name"}
        for query in ("west=nan&south=25&east=122&north=26", "west=122&south=25&east=121&north=26",
                      "west=-181&south=25&east=122&north=26", "west=120&south=25&east=124&north=26",
                      "west=121&south=25&east=122"):
            assert browser.get(f"/api/villages?{query}").status_code == 422


def test_unknown_village_and_bad_requests_are_explicit(tmp_path, clock):
    boundary, source, _ = live_world(tmp_path)
    chat = {"village_code": A, "question_id": "count"}
    with TestClient(create_app(source, boundary, FakeClassifier()), base_url=ORIGIN["Origin"]) as browser:
        assert browser.get("/api/scope?village_code=9999999999").status_code == 404
        assert browser.post("/api/chat", headers=ORIGIN, json=chat | {"village_code": "9999999999"}).status_code == 404
        for malformed in ({"question_id": "count"}, chat | {"question_id": "其他"}, chat | {"prompt": "secret"}):
            assert browser.post("/api/chat", headers=ORIGIN, json=malformed).status_code == 422
        assert browser.post("/api/chat", json=chat).status_code == 403
        assert browser.post("/api/chat", headers={"Origin": "http://evil.invalid"}, json=chat).status_code == 403
        assert browser.post("/api/chat", headers={**ORIGIN, "Content-Type": "text/plain"},
                            content=json.dumps(chat)).status_code in (415, 422)
        assert browser.get("/api/overview", headers={"Host": "evil.invalid"}).status_code == 400


def test_public_origin_allows_only_that_host_and_origin(tmp_path, clock):
    boundary, source, _ = live_world(tmp_path, public=True)
    chat = {"village_code": A, "question_id": "count"}
    public = {"Origin": "https://demo.example.test"}
    # A tunnel forwards plain http to loopback while the browser sends the https origin.
    with TestClient(create_app(source, boundary, FakeClassifier(), public_origin=public["Origin"]),
                    base_url="http://demo.example.test") as browser:
        assert browser.get("/api/overview").status_code == 200
        assert browser.post("/api/chat", headers=public, json=chat).status_code == 200
        for origin in ("https://evil.invalid", "https://demo.example.test:8443"):
            assert browser.post("/api/chat", headers={"Origin": origin}, json=chat).status_code == 403
        assert browser.post("/api/chat", json=chat).status_code == 403
        assert browser.get("/api/overview", headers={"Host": "evil.invalid"}).status_code == 400
        assert browser.post("/api/chat", headers={**ORIGIN, "Host": "127.0.0.1"}, json=chat).status_code == 200  # loopback admin
    with TestClient(create_app(source, boundary, FakeClassifier()), base_url="http://demo.example.test") as browser:
        assert browser.get("/api/overview").status_code == 400   # without the option the public host stays closed
        assert browser.post("/api/chat", headers={**public, "Host": "127.0.0.1"}, json=chat).status_code == 403


def test_a_missing_build_fails_closed_without_paths(tmp_path, clock):
    boundary, source, served = live_world(tmp_path)
    served.build = None
    with TestClient(create_app(source, boundary), base_url=ORIGIN["Origin"]) as browser:
        for url in ("/api/overview", f"/api/scope?village_code={A}"):
            response = browser.get(url)
            assert response.status_code == 503
            assert str(tmp_path) not in response.text


def test_chat_sends_only_fixed_phrases_to_pi(tmp_path, clock, monkeypatch):
    boundary, source, _ = live_world(tmp_path)
    fake = FakePi(pi_stdout("annual_median"))
    monkeypatch.setattr(llm.subprocess, "run", fake)
    with TestClient(create_app(source, boundary, classify_chat), base_url=ORIGIN["Origin"]) as browser:
        response = browser.post("/api/chat", headers=ORIGIN, json={"village_code": A, "question_id": "annual_median"})
        assert response.status_code == 200
        assert "2024 年 樣本不足（n=4）" in response.json()["answer"]
    assert fake.args[-1] == PHRASES["annual_median"] + "\n" + INTENT_SCHEMA
    sent = " ".join(fake.args)
    assert A not in sent and "仁愛里" not in sent and "臺北市" not in sent


def test_classifier_mismatch_and_missing_seam_fail_closed(tmp_path, clock):
    boundary, source, _ = live_world(tmp_path)
    body = {"village_code": A, "question_id": "count"}
    with TestClient(create_app(source, boundary, FakeClassifier(IntentResult(intent="annual_median"))),
                    base_url=ORIGIN["Origin"]) as browser:
        assert browser.post("/api/chat", headers=ORIGIN, json=body).status_code == 502
    with TestClient(create_app(source, boundary), base_url=ORIGIN["Origin"]) as browser:
        assert browser.post("/api/chat", headers=ORIGIN, json=body).status_code == 503


def test_page_keeps_private_defaults(tmp_path, clock):
    boundary, source, _ = live_world(tmp_path)
    with TestClient(create_app(source, boundary), base_url=ORIGIN["Origin"]) as browser:
        page = browser.get("/")
        assert page.status_code == 200 and "放大後點選村里" in page.text
        assert page.headers["cache-control"] == "no-store"
        assert "default-src 'none'" in page.headers["content-security-policy"]
        assert "https://tile.openstreetmap.org" in page.headers["content-security-policy"]
        assert page.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_cli_has_no_snapshot_option_and_rejects_bad_port(capsys):
    with pytest.raises(SystemExit):
        main(["--snapshot", "data/p0b/whatever", "--port", "8000"])
    with pytest.raises(SystemExit):
        main(["--port", "0"])
    capsys.readouterr()   # drop the errors above; --snapshot really is unrecognized
    for bad in (["--public-origin", "http://demo.example.test", "--local-qwen"],
                ["--public-origin", "https://demo.example.test/path", "--local-qwen"],
                ["--public-origin", "https://demo.example.test"]):   # a public instance must not use Luna
        with pytest.raises(SystemExit):
            main(bad)
        assert "unrecognized" not in capsys.readouterr().err   # refused by the option's own check


PIN_BODY = {"market": "resale", "longitude": 121.5654, "latitude": 25.033}


def test_legacy_pin_investigation_route_is_gone(tmp_path, clock):
    boundary, source, _ = live_world(tmp_path, public=True)
    public = {"Origin": "https://demo.example.test"}
    with TestClient(create_app(source, boundary, FakeClassifier()), base_url=ORIGIN["Origin"]) as browser:
        assert browser.post("/api/pin-investigation", headers=ORIGIN, json=PIN_BODY).status_code == 404
    with TestClient(create_app(source, boundary, FakeClassifier(), public_origin=public["Origin"]),
                    base_url="http://demo.example.test") as browser:
        assert browser.post("/api/pin-investigation", headers=public, json=PIN_BODY).status_code == 404


@pytest.mark.parametrize("flag", [["--pin-model", "model.json"], ["--pin-registry"], ["--presale-points", "points.csv"]])
def test_legacy_pin_flags_are_rejected(flag, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("argument parsing must reject the flag before any data is loaded")
    monkeypatch.setattr(p0b, "load_boundary", refuse)
    with pytest.raises(SystemExit) as stopped:
        main(flag)
    assert stopped.value.code == 2
