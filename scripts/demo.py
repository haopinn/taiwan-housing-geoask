"""Synthetic P0b demo: synthetic data only, no API key, no LLM.
Run from the repo root with: uv run --locked --extra p0b --with pytest python -m scripts.demo
"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn
from fastapi.testclient import TestClient

import app.p0b as p0b
from app.analysis_chat import Conversation
from app.analysis_query import LiveAnalysis
from app.chat_trace import ChatTrace
from app.silver import SilverSource
from scripts import build_silver
from scripts.moa_villages import load_boundary

# shortcut: demo reuses test fixtures; move them to a fixtures module if the demo grows
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_analysis_chat import patch
from test_analysis_query import TODAY, SQM_PER_PING, source_row, write_batches
from test_p0b_data import P_V1, P_V2, boundary, geocode, wgs
from test_p0b_service import ORIGIN

QUESTIONS = {
    "1500萬能涵蓋多少？": patch(analysis="budget", budget_wan=1500),
    "只看住宅大樓": patch(building_types=["highrise"]),
    "那這裡呢？": patch(),
    "40坪10年3房住宅大樓合理價？": patch(analysis="estimate", building_types=["highrise"],
                                     area_ping=40, rooms=3, age_years=10),
    "近一年走勢": patch(analysis="trend", months=12),
    "房價真的漲，還是新建案占比改變？": patch(analysis="new_build"),
    "這附近過去五年的房價走勢？": patch(analysis="trend", months=60),
    "未來 5–10 年哪些區域看漲，值得投資？": patch(intent="unsupported", reason="forecast"),
}


def interpret(question, _current):
    return QUESTIONS.get(question, patch(intent="unsupported", reason="out_of_scope"))


def build(root):
    prepared = load_boundary(boundary(root / "boundary"))
    rows, sites = [], []
    for i, wan in enumerate(range(1100, 2000, 100)):
        x, y = P_V1 if i < 4 else P_V2
        sites.append(wgs(x + 15 * (i % 4 - 1), y))
        fields = {name: "" for name in p0b.DEAL_COLUMNS}
        fields.update(source_row(str(i), f"S{i}", 鄉鎮市區="中正區" if i < 4 else "大同區",
                                 總價元=str(wan * 10000), 單價元平方公尺=str(wan * 10000 / (40 * SQM_PER_PING))))
        if i < 2:
            fields["建物型態"] = "公寓(5樓含以下無電梯)"
        rows.append(fields)
    mains, archives = write_batches(root, [rows])
    state = root / "state.sqlite3"
    geocode(state, [(mains[0].parent.name, str(i), *site) for i, site in enumerate(sites)])
    p0b.taipei_today = lambda: TODAY
    build_silver.build("app", TODAY, root / "silver", sources={"sales": mains, "presale": [], "rent": [], "history": []},
                       archives=archives, state=state, boundary=prepared, update_current=True, threads=1)
    silver = SilverSource(root / "silver")
    source = p0b.SilverMap(silver)
    analysis = LiveAnalysis(silver, prepared)
    return p0b.create_app(source, deals=p0b.deal_lookup(source),
                          pin_overview=analysis.overview,
                          conversation=Conversation(interpret, analysis, p0b.taipei_today,
                                                    trace=ChatTrace(root / "p0b" / "chat_traces.sqlite")))


def check(app):
    with TestClient(app, base_url=ORIGIN["Origin"]) as client:
        assert client.get("/api/overview").json()["count"] == 9
        lon, lat = wgs(*P_V1)
        point = {"longitude": lon, "latitude": lat}
        assert client.post("/api/pin-overview", headers=ORIGIN, json=point).json()["n"] == 9
        data = client.post("/api/ask", headers=ORIGIN, json={**point, "question": "1500萬能涵蓋多少？"}).json()
        assert data["scopes"]["nearby"]["share_within_budget"] == round(5 / 9, 3)
        history = client.post("/api/ask", headers=ORIGIN, json={**point, "question": "這附近過去五年的房價走勢？"}).json()
        assert history["query"]["months"] == 60 and history["chart"]["kind"] == "line"
        followup = {**point, "thread_id": history["thread_id"], "question": "未來 5–10 年哪些區域看漲，值得投資？"}
        reply = client.post("/api/ask", headers=ORIGIN, json=followup).json()
        assert reply["status"] == "unsupported" and "不預測" in reply["answer"]
        assert reply["chart"] == {"kind": "none"} and reply["scopes"] is None


def main():
    with TemporaryDirectory() as tmp:
        app = build(Path(tmp))
        check(app)
        print("Map centers", wgs(*P_V1), wgs(*P_V2), flush=True)
        print("Questions:", *QUESTIONS, sep="\n  ", flush=True)
        print("Open the http://127.0.0.1:<port> address uvicorn prints below.", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=0, access_log=False)


if __name__ == "__main__":
    main()
