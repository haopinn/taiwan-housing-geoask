"""網站與公開範圍｜demo 的數字和它自我檢查的預期一致；地圖、村里、落釘與問答讀同一個版本，換版時一起換，同一次請求不會混到兩版。

The public demo must keep serving the numbers its own self-check expects.
"""
import polars as pl
from fastapi.testclient import TestClient

import app.p0b as p0b
from scripts import build_silver
from scripts.demo import TODAY, build, check
from scripts.moa_villages import load_boundary
from test_p0b_data import P_V1, wgs
from test_p0b_service import ORIGIN


def test_demo_serves_its_documented_numbers(tmp_path, monkeypatch):
    monkeypatch.setattr(p0b, "taipei_today", p0b.taipei_today)  # build() overwrites this global; restore it after the test
    check(build(tmp_path))


def test_demo_takes_a_thumbs_down(tmp_path, monkeypatch):
    monkeypatch.setattr(p0b, "taipei_today", p0b.taipei_today)
    lon, lat = wgs(*P_V1)
    with TestClient(build(tmp_path), base_url=ORIGIN["Origin"]) as session:
        reply = session.post("/api/ask", headers=ORIGIN,
                             json={"longitude": lon, "latitude": lat, "question": "未來 5–10 年哪些區域看漲，值得投資？"}).json()
        body = {"thread_id": reply["thread_id"], "turn": reply["turn"], "rating": "down", "reasons": ["wrongly_refused"]}
        assert session.post("/api/feedback", headers=ORIGIN, json=body).status_code == 200


def test_every_component_reports_the_served_build_and_follows_a_new_one(tmp_path, monkeypatch):
    """Principle 9: map, village panel, pin overview and chat read one build; its ID is their revision."""
    monkeypatch.setattr(p0b, "taipei_today", p0b.taipei_today)
    app = build(tmp_path)
    lon, lat = wgs(*P_V1)
    point = {"longitude": lon, "latitude": lat}

    def revisions(session):
        return {session.get("/api/overview").json()["revision"],
                session.get("/api/scope", params={"village_code": "1000101001"}).json()["revision"],
                session.post("/api/pin-overview", headers=ORIGIN, json=point).json()["revision"],
                session.post("/api/ask", headers=ORIGIN, json={**point, "question": "近一年走勢"}).json()["revision"]}

    with TestClient(app, base_url=ORIGIN["Origin"]) as session:
        first = build_silver.current_build(tmp_path / "silver").name
        assert revisions(session) == {first}
        sales = pl.read_parquet(tmp_path / "silver" / first / "inputs.parquet")["path"].to_list()
        build_silver.build("app", TODAY, tmp_path / "silver",
                           sources={"sales": sales, "presale": [], "rent": [], "history": []},
                           archives=sorted(tmp_path.glob("sha256-*.zip")), state=tmp_path / "state.sqlite3",
                           boundary=load_boundary(tmp_path / "boundary" / "villages-epsg3826.parquet"),
                           update_current=True, threads=1)
        second = build_silver.current_build(tmp_path / "silver").name
        assert second != first and revisions(session) == {second}


def test_one_request_reads_one_build_even_when_current_moves():
    """Every read of CURRENT below finds a newer build; one request must still use the first one (principle 9)."""
    from app.analysis_query import LiveAnalysis

    builds = iter(type("Build", (), {"build_id": f"b{i}", "book": f"book{i}", "points": f"points{i}",
                                     "checked_epoch": None, "mains": [], "rents": []}) for i in range(1, 10))

    class Moving:
        def current(self):
            return next(builds)

    live = LiveAnalysis(Moving(), None)
    assert live._pinned(lambda: (live._book(None), live._points()[0], live._revision())) == ("book1", "points1", "b1")
    assert live._revision() == "b2"                      # outside a request it reads CURRENT again
