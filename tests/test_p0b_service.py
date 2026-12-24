"""網站與公開範圍｜地圖跟著上線的版本更新，沒有可用版本時回報錯誤、不洩漏路徑；其他網站送來的請求會拒絕；已移除的村里與舊落釘入口不會再回應。"""
import json
from datetime import date
import subprocess

import polars as pl
import pytest
from fastapi.testclient import TestClient

pytest.importorskip("geopandas")
pytest.importorskip("pyarrow")
pytest.importorskip("pyproj")

import app.p0b as p0b  # noqa: E402
from app.analysis_query import DEAL_SCHEMA, EXCLUDED_SCHEMA, MEMBER_SCHEMA, DealBook  # noqa: E402
from app.llm import MODEL, PI_PROVIDER  # noqa: E402
from app.p0b import SilverMap, create_app, main, ping_wan  # noqa: E402
from app.silver import Silver  # noqa: E402
from scripts.p0b_data import BuildError  # noqa: E402
from test_p0b_data import AS_OF, P_V1, wgs  # noqa: E402

ORIGIN = {"Origin": "http://127.0.0.1"}
PRICES = [10.0, 20.0, 30.0, 40.0, 50.0]  # 萬元/坪; the fifth arrives with the second build


LOCATED_SCHEMA = {"deal_id": pl.Int64, "release": pl.String, "row_id": pl.String, "longitude": pl.Float64,
                  "latitude": pl.Float64, "precision": pl.String,
                  "x": pl.Float64, "y": pl.Float64, "county": pl.String, "town": pl.String, "kind": pl.String,
                  "trade_date": pl.Date, "price_wan_ping": pl.Float64}


def located(deal_id, point, price, *, year=2024, kind="resale", release="rel1"):
    """A located deal as fct_located_deals and fct_deals give it."""
    lon, lat = wgs(*point)
    return {"deal_id": deal_id, "release": release, "row_id": str(deal_id), "longitude": lon, "latitude": lat,
            "precision": "building", "x": float(point[0]),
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


def live_world(rows=None, public=False):
    """The first four prices of 2024 on one dot; the returned holder can publish another build."""
    rows = rows if rows is not None else [located(i + 1, P_V1, price) for i, price in enumerate(PRICES[:4])]
    served = Served(silver("build-1", rows))
    return SilverMap(served, public=public), served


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


class FakePi:
    def __init__(self, stdout):
        self.stdout = stdout
        self.args = None

    def __call__(self, args, **kwargs):
        self.args = args
        return subprocess.CompletedProcess(args, 0, stdout=self.stdout)


def test_ping_wan_rounds_half_up():
    assert ping_wan(None) is None
    assert ping_wan(99.15) == "99.2"
    assert ping_wan(0.05) == "0.1"  # exactly half rounds up


def test_the_map_follows_the_served_build(clock):
    source, served = live_world()
    with TestClient(create_app(source), base_url=ORIGIN["Origin"]) as browser:
        overview = browser.get("/api/overview").json()
        assert set(overview) == {"revision", "points", "count"}
        assert (overview["revision"], overview["count"], len(overview["points"]["features"])) == ("build-1", 4, 4)
        served.build = silver("build-2", [*served.build.located.to_dicts(), located(5, P_V1, PRICES[4])])
        updated = browser.get("/api/overview").json()
        assert (updated["revision"], updated["count"], len(updated["points"]["features"])) == ("build-2", 5, 5)


def test_the_fifth_located_deal_puts_the_place_on_the_public_map(clock):
    source, served = live_world(public=True)
    with TestClient(create_app(source, public_origin="https://demo.example.test"), base_url=ORIGIN["Origin"]) as browser:
        before = browser.get("/api/overview").json()
        assert (before["revision"], before["count"], before["cells"]["features"]) == ("build-1", 0, [])
        served.build = silver("build-2", [*served.build.located.to_dicts(), located(5, P_V1, PRICES[4])])
        after = browser.get("/api/overview").json()
        assert (after["revision"], after["count"]) == ("build-2", 5)
        assert [cell["properties"] for cell in after["cells"]["features"]] == [{"n": 5}]


def test_the_map_keeps_resale_deals_of_its_years(clock):
    rows = [located(1, P_V1, 10.0), located(2, P_V1, 20.0, year=2022), located(3, P_V1, 30.0, kind="presale"),
            located(4, P_V1, 40.0, year=2021), located(5, P_V1, 60.0, kind="rent")]
    source, _ = live_world(rows)
    with TestClient(create_app(source), base_url=ORIGIN["Origin"]) as browser:
        assert browser.get("/api/overview").json()["count"] == 2


PIN = {"longitude": 121.5654, "latitude": 25.033}


def pin_app(source, **options):
    return create_app(source, pin_overview=lambda *_: {"n": 1}, **options)


def test_requests_from_elsewhere_are_refused(clock):
    source, _ = live_world()
    with TestClient(pin_app(source), base_url=ORIGIN["Origin"]) as browser:
        assert browser.post("/api/pin-overview", headers=ORIGIN, json=PIN).status_code == 200
        assert browser.post("/api/pin-overview", json=PIN).status_code == 403
        assert browser.post("/api/pin-overview", headers={"Origin": "http://evil.invalid"}, json=PIN).status_code == 403
        assert browser.post("/api/pin-overview", headers={**ORIGIN, "Content-Type": "text/plain"},
                            content=json.dumps(PIN)).status_code in (415, 422)
        assert browser.get("/api/overview", headers={"Host": "evil.invalid"}).status_code == 400


def test_public_origin_allows_only_that_host_and_origin(clock):
    source, _ = live_world(public=True)
    public = {"Origin": "https://demo.example.test"}
    # A tunnel forwards plain http to loopback while the browser sends the https origin.
    with TestClient(pin_app(source, public_origin=public["Origin"]), base_url="http://demo.example.test") as browser:
        assert browser.get("/api/overview").status_code == 200
        assert browser.post("/api/pin-overview", headers=public, json=PIN).status_code == 200
        for origin in ("https://evil.invalid", "https://demo.example.test:8443"):
            assert browser.post("/api/pin-overview", headers={"Origin": origin}, json=PIN).status_code == 403
        assert browser.post("/api/pin-overview", json=PIN).status_code == 403
        assert browser.get("/api/overview", headers={"Host": "evil.invalid"}).status_code == 400
        assert browser.post("/api/pin-overview", headers={**ORIGIN, "Host": "127.0.0.1"}, json=PIN).status_code == 200  # loopback admin
    with TestClient(pin_app(source), base_url="http://demo.example.test") as browser:
        assert browser.get("/api/overview").status_code == 400   # without the option the public host stays closed
        assert browser.post("/api/pin-overview", headers={**public, "Host": "127.0.0.1"}, json=PIN).status_code == 403


def test_a_missing_build_fails_closed_without_paths(clock):
    source, served = live_world()
    served.build = None
    with TestClient(create_app(source), base_url=ORIGIN["Origin"]) as browser:
        response = browser.get("/api/overview")
        assert response.status_code == 503 and "/" not in response.json()["detail"]


def test_page_keeps_private_defaults(clock):
    source, _ = live_world()
    with TestClient(create_app(source), base_url=ORIGIN["Origin"]) as browser:
        page = browser.get("/")
        assert page.status_code == 200 and "download" not in page.text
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


@pytest.mark.parametrize("public", [False, True])
def test_removed_routes_are_gone(public, clock):
    source, _ = live_world(public=public)
    options = {"public_origin": "https://demo.example.test"} if public else {}
    with TestClient(create_app(source, **options), base_url=ORIGIN["Origin"]) as browser:
        for url in ("/api/villages?west=121&south=25&east=121.1&north=25.1", "/api/scope?village_code=1000101001", "/report.html"):
            assert browser.get(url).status_code == 404
        for url, body in (("/api/chat", {"village_code": "1000101001", "question_id": "count"}),
                          ("/api/pin-investigation", {"market": "resale", **PIN})):
            assert browser.post(url, headers=ORIGIN, json=body).status_code == 404


@pytest.mark.parametrize("flag", [["--pin-model", "model.json"], ["--pin-registry"], ["--presale-points", "points.csv"]])
def test_legacy_pin_flags_are_rejected(flag, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("argument parsing must reject the flag before any data is loaded")
    monkeypatch.setattr(p0b, "load_boundary", refuse)
    with pytest.raises(SystemExit) as stopped:
        main(flag)
    assert stopped.value.code == 2
