"""網站與公開範圍｜問答頁的必要元件都在，頁面程式不用會插入 HTML 的寫法；公開版頁面沒有單筆成交的入口，隱藏的分組會標明「少於 5 筆」。

Static contract of the multi-turn question panel. Rendering is checked in a real browser by the reviewer.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.p0b as p0b
from app.analysis_chat import STARTERS
from test_p0b_service import ORIGIN, live_world

STATIC = Path(p0b.ASSETS) / "static"


@pytest.fixture
def page():
    source, _ = live_world()
    with TestClient(p0b.create_app(source), base_url=ORIGIN["Origin"]) as session:
        yield session, session.get("/").text


def test_panel_markup(page):
    session, html = page
    panel = html[html.index('id="pin-panel"'):]
    for removed in ("pin-form", "pin-center", "用地圖中心", "近五年的成交", "送出查詢"):
        assert removed not in html
    overview = panel[panel.index('id="pin-overview"'):]     # shown by itself once a pin is placed
    for kept in ('id="pin-summary"', 'id="pin-chart"', 'id="pin-years"', "年度"):
        assert kept in overview
    assert re.search(r'<p[^>]*id="pin-status"[^>]*role="status"', panel) and "非正式鑑價" in panel
    textarea = re.search(r'<textarea[^>]*id="ask-input"[^>]*>', panel).group()
    assert 'maxlength="200"' in textarea and "required" in textarea
    assert re.search(r'<label[^>]*for="ask-input"', panel)
    assert re.search(r'<p[^>]*id="ask-status"[^>]*role="status"', panel)
    assert re.search(r'<ol[^>]*id="ask-log"', panel) and 'id="ask-reset"' in panel
    assert "OpenAI" in panel and "座標不會外送" in panel
    for path in ("/static/p0b-ask.js", "/static/p0b-ask.css"):
        assert path in html and session.get(path).status_code == 200
    assert html.index("p0b-pin.js") < html.index("p0b-ask.js")


def test_deal_details_are_wired_and_never_inject_markup(page):
    _, html = page
    assert html.index("p0b-deals.js") < html.index("/static/p0b.js") and "點一下看明細" in html and "雙擊" not in html
    script = (STATIC / "p0b-deals.js").read_text(encoding="utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "setHTML", "document.write", "eval("):
        assert banned not in script
    assert "/api/deals" in script and "雙擊" not in script
    for name in ("p0b-deals.js", "p0b.js", "p0b-pin.js"):     # one click opens the details, with no wait for a second
        assert "dblclick" not in (STATIC / name).read_text(encoding="utf-8")
    if node := shutil.which("node"):
        for name in ("p0b-deals.js", "p0b.js"):
            assert subprocess.run([node, "--check", str(STATIC / name)], capture_output=True).returncode == 0


def test_rows_chart_contract(page):
    _, html = page
    assert 'id="ask-hint"' in html and "畫" in html
    script = (STATIC / "p0b-ask.js").read_text(encoding="utf-8")
    # create_chart rows are routed by shape; the older kinds keep their own renderers.
    assert "Array.isArray(chart.rows)" in script and "askRowsFigure" in script
    for kept in ("chart.series", "chart.bins", "chart.groups", "chart.points", "ASK_CHARTS"):
        assert kept in script
    assert "chart.revision" not in script and "樣本不足" in script
    assert "open = false" in script and "chart.excluded" in script


def test_feedback_controls_contract(page):
    _, html = page
    assert "問題、圖釘位置、查詢紀錄與回饋內容會保存在本服務的主機上" in html
    script = (STATIC / "p0b-ask.js").read_text(encoding="utf-8")
    for kept in ("/api/feedback", "aria-pressed", "data.thread_id", "data.turn", "這輪回答有幫助", "這輪回答有問題",
                 "請勿填寫個資", "500", "無法送出回饋。"):
        assert kept in script
    # The codes are the stored contract; the labels are what the reader sees.
    for code, label in [("wrong_numbers", "數字或結果有誤"), ("misunderstood", "誤解問題（範圍、期間、屋型不對）"),
                        ("bad_chart", "圖表不對或看不懂"), ("wrongly_refused", "不該拒答或追問"), ("slow", "回答太慢")]:
        assert code in script and label in script


def test_scripts_never_inject_markup_and_parse():
    script = (STATIC / "p0b-ask.js").read_text(encoding="utf-8")
    for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert banned not in script
    assert "/api/ask" in script and "pinInvestigation" in script
    assert re.search(r"\bpin\s*:\s*\(\)\s*=>", (STATIC / "p0b-pin.js").read_text(encoding="utf-8"))
    if node := shutil.which("node"):
        for name in ("p0b-ask.js", "p0b-pin.js"):
            assert subprocess.run([node, "--check", str(STATIC / name)], capture_output=True).returncode == 0


@pytest.fixture
def public_page():
    source, _ = live_world(public=True)
    with TestClient(p0b.create_app(source, public_origin="https://demo.example.test"),
                    base_url=ORIGIN["Origin"]) as session:
        yield session.get("/").text


def layers(html):
    box = html[html.index('id="map-layers"'):]
    return re.findall(r'<input type="checkbox" value="([^"]+)"', box[:box.index("</fieldset>")])


def test_the_public_map_offers_only_the_deal_count(page, public_page):
    _, private = page
    assert layers(public_page) == ["density"] and "成交筆數" in public_page
    assert "近 36 個月" in public_page and "少於 5 筆" in public_page
    assert "圓圈在 500 公尺方格中心，不是成交位置" in public_page and "方格中心" not in private
    assert layers(private) == ["transactions", "density"]
    for gone in ("p0b-deals.js", "成交點", "看明細", "點一下"):
        assert gone in private and gone not in public_page


def test_pages_lead_with_the_pin_and_drop_what_was_removed(page, public_page):
    for html in (page[1], public_page):
        header = html[html.index("<header"):html.index("</header>")]
        assert "<h1>房價落釘調查</h1>" in header and re.search(r'<button[^>]*id="pin-toggle"[^>]*>落釘調查</button>', header)
        for gone in ("村里", "估價誤差", "成交方格", "residual", "village", "cell-key"):
            assert gone not in html
    for name in ("p0b.js", "p0b-pin.js", "p0b-deals.js", "p0b.css", "p0a.css"):
        text = (STATIC / name).read_text(encoding="utf-8")
        for gone in ("village", "residual", "Residual", "cell-fill", "pin-points", "/api/chat", "/api/scope"):
            assert gone not in text, (name, gone)


def test_the_map_script_draws_cells_only_when_the_server_sends_them():
    script = (STATIC / "p0b.js").read_text(encoding="utf-8")
    assert "'cells' in overview" in script and "overview.points" in script
    assert "clusterProperties" in script and "innerHTML" not in script
    if node := shutil.which("node"):
        assert subprocess.run([node, "--check", str(STATIC / "p0b.js")], capture_output=True).returncode == 0


# Runs p0b-ask.js in node with a DOM of plain objects. `starters` are the buttons the template rendered, `sent` every request.
ASK_DOM = """
const fs = require('fs');
const [script, chart] = [process.argv[1], JSON.parse(process.argv[2])];
class El {
  constructor(tag) { Object.assign(this, { tag, children: [], attrs: {}, on: {}, own: '', value: '', style: {} }); }
  set textContent(text) { this.own = String(text); this.children = []; }
  get textContent() { return this.own + this.children.map((c) => c.textContent ?? c).join(''); }
  take(items) {
    for (const item of items.filter((one) => one instanceof El)) {
      item.parent?.children.splice(item.parent.children.indexOf(item), 1);
      item.parent = this;
    }
  }
  append(...items) { this.take(items); this.children.push(...items); }
  prepend(...items) { this.take(items); this.children.unshift(...items); }
  before(item) { item.parent?.children.splice(item.parent.children.indexOf(item), 1); item.parent = null; }
  focus() { globalThis.focused = this; }
  scrollIntoView() { globalThis.scrolled = this; }
  replaceChildren(...items) { this.children = items; }
  setAttribute(key, value) { this.attrs[key] = value; }
  getAttribute(key) { return this.attrs[key]; }
  addEventListener(name, run) { this.on[name] = run; }
}
const nodes = {};
globalThis.document = { querySelector: (id) => (nodes[id] ??= new El(id)), createElement: (tag) => new El(tag),
  createElementNS: (_ns, tag) => new El(tag) };
globalThis.window = { pinInvestigation: { pin: () => ({ lng: 121.5, lat: 25 }) } };
const sent = [];
let offers = [];
globalThis.fetch = async (url, init) => {
  sent.push([url, JSON.parse(init.body)]);
  const turn = sent.filter(([to]) => to === '/api/ask').length;
  if (url === '/api/suggestions') globalThis.beforeSuggestions?.();
  return { ok: true, json: async () => (url === '/api/suggestions' ? { suggestions: offers }
    : { thread_id: 't', turn, answer: '', changed: [], evidence: [], chart }) };
};
const buttons = document.querySelector('#ask-suggestion-buttons');
buttons.append(...['甲', '乙'].map((text) => Object.assign(new El('button'), { own: text })));
(0, eval)(fs.readFileSync(script, 'utf8'));
"""
# Answers one question with the given chart and prints every node of the answer as [tag, own text, attributes].
ASK_HARNESS = ASK_DOM + """
nodes['#ask-input'].value = 'q';
nodes['#ask-form'].on.submit({ preventDefault() {} }).then(() => {
  const out = [];
  const walk = (el) => { if (!(el instanceof El)) return; out.push([el.tag, el.own, el.attrs]); el.children.forEach(walk); };
  walk(nodes['#ask-log']);
  console.log(JSON.stringify(out));
});
"""


ASK_BUTTONS = ASK_DOM + """
const [group, log] = [nodes['#ask-suggestions'], nodes['#ask-log']];
const seen = [];
const look = (step) => seen.push({ step, texts: buttons.children.map((b) => b.textContent), hidden: Boolean(group.hidden),
  disabled: buttons.children.map((b) => Boolean(b.disabled)), under: log.children.map((li) => li.children.includes(group)),
  focus: globalThis.focused === log.children[0] && globalThis.scrolled === log.children[0] && log.children.length > 0 });
(async () => {
  look('start');
  offers = ['丙', '丁', '戊'];
  const pressed = buttons.children[1].on.click();
  look('sending');
  await pressed;
  look('first answer');
  globalThis.focused = null;
  offers = ['己'];
  nodes['#ask-input'].value = '自己打的';
  await nodes['#ask-form'].on.submit({ preventDefault() {} });
  look('second answer');
  offers = undefined;
  await buttons.children[0].on.click();
  look('no suggestions');
  offers = ['太晚'];
  globalThis.beforeSuggestions = () => nodes['#ask-reset'].on.click();   // pressed while the suggestions are on their way
  nodes['#ask-input'].value = '問';
  await nodes['#ask-form'].on.submit({ preventDefault() {} });
  look('new conversation');
  console.log(JSON.stringify({ seen, sent }));
})();
"""


def in_node(program, chart):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    return subprocess.run([node, "-e", program, str(STATIC / "p0b-ask.js"), json.dumps(chart)],
                          capture_output=True, text=True, check=True)


def test_suggested_questions_follow_the_latest_answer_only():
    done = json.loads(in_node(ASK_BUTTONS, {"kind": "none"}).stdout)
    steps = {row["step"]: row for row in done["seen"]}
    assert steps["start"]["texts"] == ["甲", "乙"] and not steps["start"]["hidden"]
    assert steps["sending"]["disabled"] == [True, True]                       # no second question while one is running
    first = steps["first answer"]
    assert first["texts"] == ["丙", "丁", "戊"] and first["disabled"] == [False] * 3 and first["under"] == [True] and first["focus"]
    second = steps["second answer"]
    assert second["texts"] == ["己"] and second["under"] == [True, False] and not second["focus"]   # typing keeps its focus
    assert steps["no suggestions"]["hidden"]
    fresh = steps["new conversation"]
    assert fresh["texts"] == ["甲", "乙"] and not fresh["hidden"] and fresh["under"] == [] and fresh["disabled"] == [False, False]
    asked = [body for url, body in done["sent"] if url == "/api/ask"]
    assert [body["question"] for body in asked] == ["乙", "自己打的", "己", "問"]
    assert set(asked[0]) == {"thread_id", "question", "longitude", "latitude"}   # a button sends what typing sends
    assert [body for url, body in done["sent"] if url == "/api/suggestions"] == [{"thread_id": "t", "turn": n} for n in (1, 2, 3, 4)]


def test_the_page_renders_the_starters_and_hides_them_without_a_pin(page):
    _, html = page
    group = html[html.index('id="ask-suggestions"'):html.index('id="ask-log"')]
    assert re.findall(r'<button type="button">([^<]+)</button>', group) == list(STARTERS) and len(STARTERS) == 3
    assert 'role="group"' in html and 'aria-labelledby="ask-suggestions-label"' in html
    style = (STATIC / "p0b-ask.css").read_text(encoding="utf-8")
    assert '#pin-panel:not([data-pin="placed"]) #ask-suggestions' in style and "min-block-size: 44px" in style


def drawn(chart):
    done = in_node(ASK_HARNESS, chart)
    nodes = json.loads(done.stdout)
    assert "NaN" not in done.stdout and "null" not in done.stdout and "undefined" not in done.stdout
    return nodes


def texts(nodes, tag):
    return [text for name, text, _attrs in nodes if name == tag]


def rows_chart(kind, rows, **more):
    return {"kind": kind, "rows": rows, "title": "圖", "n": 24, "missing": 0, "warnings": [], "scope_label": "附近",
            "x_label": "總價", "y_label": "件數", "x_unit": "萬元", "y_unit": "件", "window": {}, **more}


def bins(*counts):
    """Counts as the server sends them; '<5' is a group of 1 to 4 deals, 'x' one withheld to protect it."""
    hidden = {"<5": True, "x": False}
    return [{"from": 500 * i, "to": 500 * (i + 1), "x": f"{i}", "color": None,
             **({"n": None, "y": None, "few": hidden[n]} if n in hidden else {"n": n, "y": n})} for i, n in enumerate(counts)]


def test_withheld_histogram_groups_have_a_label_and_no_bar():
    for chart in (rows_chart("hist", bins(12, "<5", 0, "x")),
                  {"kind": "hist", "title": "圖", "scope": "nearby", "bins": bins(12, "<5", 0, "x")}):
        nodes = drawn(chart)
        cells = texts(nodes, "td")
        assert cells.count("少於 5 筆") >= 1 and "不顯示" in cells and "12" in cells and "0" in cells
        titles = texts(nodes, "title")
        assert any("少於 5 筆" in t for t in titles) and any("不顯示" in t for t in titles)
        assert "<5" in texts(nodes, "text")
        bars = [attrs for tag, _text, attrs in nodes if tag in ("rect", "path")]
        assert len(bars) == 2                                       # 12 and 0; nothing is drawn for a withheld group


def test_a_histogram_with_every_group_withheld_draws_nothing():
    nodes = drawn(rows_chart("hist", bins("<5", 0, "<5")))
    assert texts(nodes, "svg") == [] and any("各組都少於 5 筆" in t for t in texts(nodes, "p"))
    assert texts(nodes, "td").count("少於 5 筆") >= 2


def test_grouped_scatter_points_say_how_many_deals_they_stand_for():
    grouped = drawn(rows_chart("scatter", [{"x": 10, "y": 20, "n": 6, "color": None}, {"x": 30, "y": 25, "n": 5, "color": None}]))
    assert any("6 筆成交的中位數" in t for t in texts(grouped, "title"))
    assert "n" in texts(grouped, "th") and "6" in texts(grouped, "td")
    single = drawn(rows_chart("scatter", [{"x": 10, "y": 20, "n": 1, "color": None}]))
    assert "n" not in texts(single, "th") and not any("中位數" in t for t in texts(single, "title"))
    age = {"kind": "scatter", "scope": "nearby", "title": "圖", "unit": "萬元/坪", "x_label": "屋齡（年）"}
    nodes = drawn({**age, "points": [[10, 50, 6], [20, 40, 5]]})
    assert any("6 筆成交的中位數" in t for t in texts(nodes, "title")) and "n" in texts(nodes, "th")
    nodes = drawn({**age, "points": [[10, 50], [20, 40]]})
    assert "n" not in texts(nodes, "th") and not any("中位數" in t for t in texts(nodes, "title"))


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_panel_is_marked_as_placed_only_for_a_pin_on_the_main_island():
    script = (STATIC / "p0b-pin.js").read_text(encoding="utf-8")
    load = script[script.index("async function loadOverview"):script.index("function placeMarker")]
    program = """
let pinRequest = null; const pinLngLat = { lng: 0, lat: 0 };
const [pinOverview, pinSummary, pinPanel] = [{}, {}, { dataset: {} }];
const showOverview = () => {}, summaryText = () => '';
const fetch = async () => ({ ok: true, json: async () => ({ status }) });
let status;
""" + load + """
(async () => {
  const seen = [];
  for (status of ['ok', 'outside', 'ok']) { await loadOverview(); seen.push(pinPanel.dataset.pin); }
  console.log(JSON.stringify(seen));
})();"""
    done = subprocess.run(["node", "-e", program], capture_output=True, text=True, timeout=30)
    assert json.loads(done.stdout) == ["placed", "outside", "placed"], done.stderr
