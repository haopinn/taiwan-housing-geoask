"""文件與 CI｜dbt 依賴、Python 依賴或問答流程改了而頁面沒更新，檢查就會失敗；CI 設定有畫不出的內容、測試檔沒寫說明時會報錯。

Lineage diagram contracts on small manifests, independent of local data or dlin.
"""
import re

import pytest
from hypothesis import given, strategies as st
from langgraph.graph import END, START, StateGraph

from scripts import generate_lineage
from scripts.generate_lineage import CI_CONDITIONS, CI_JOB_CONDITIONS, TEST_GROUPS, chat_document, chat_examples, ci_graph, ci_job, documents, manifest_graph, matches_dlin, sync_documents, suite_document

SOURCE = "source.house_pricing.silver_raw.sales"
STAGING = "model.house_pricing.stg_sales"
MART = "model.house_pricing.fct_sales"
APP = "exposure.house_pricing.p0b_application"
SEED = "seed.house_pricing.rail_stations"


def fixture():
    def node(uid, *parents):
        return {"name": uid.split(".")[-1], "resource_type": uid.split(".")[0],
                "tags": ["silver"] if uid in (STAGING, MART) else [],
                "depends_on": {"nodes": list(parents)}}
    return {"nodes": {STAGING: node(STAGING, SOURCE), MART: node(MART, STAGING, SEED), SEED: node(SEED)},
            "sources": {SOURCE: node(SOURCE)}, "exposures": {APP: node(APP, MART)}}


DLIN = '''flowchart LR
    exposure_house_pricing_p0b_application>"p0b_application"]
    model_house_pricing_fct_sales["fct_sales"]
    model_house_pricing_stg_sales["stg_sales"]
    seed_house_pricing_rail_stations[/"rail_stations"\\]
    source_house_pricing_silver_raw_sales(["silver_raw.sales"])

    model_house_pricing_fct_sales ==>|exposure| exposure_house_pricing_p0b_application
    model_house_pricing_stg_sales -->|ref| model_house_pricing_fct_sales
    seed_house_pricing_rail_stations -->|ref| model_house_pricing_fct_sales
    source_house_pricing_silver_raw_sales -.->|source| model_house_pricing_stg_sales
'''


def test_dlin_must_match_manifest():
    """dlin 的圖少了節點、少了依賴或方向相反時，改用 manifest 自己畫。"""
    nodes, edges = manifest_graph(fixture())
    assert set(nodes) == {SOURCE, STAGING, MART, SEED, APP}
    assert edges == {(SOURCE, STAGING), (STAGING, MART), (SEED, MART), (MART, APP)}
    assert matches_dlin(DLIN, nodes, edges)
    assert not matches_dlin(DLIN.replace('    seed_house_pricing_rail_stations[/"rail_stations"\\]\n', ''), nodes, edges)
    assert not matches_dlin(DLIN.replace('    model_house_pricing_stg_sales -->|ref| model_house_pricing_fct_sales\n', ''), nodes, edges)
    assert not matches_dlin(DLIN.replace('model_house_pricing_stg_sales -->|ref| model_house_pricing_fct_sales',
                                         'model_house_pricing_fct_sales -->|ref| model_house_pricing_stg_sales'), nodes, edges)
    assert DLIN in documents(fixture(), DLIN)["dbt-lineage.md"]
    assert DLIN not in documents(fixture(), DLIN.replace(' ==>|exposure| ', ' -->|bad| ')
                                 .replace('source_house_pricing_silver_raw_sales -.->|source| model_house_pricing_stg_sales', ''))["dbt-lineage.md"]


@given(st.permutations([STAGING, MART, SEED]), st.booleans())
def test_manifest_order_does_not_change_documents(order, reverse):
    """manifest 的排列順序不影響產生的文件。"""
    manifest = fixture()
    shuffled = fixture()
    shuffled["nodes"] = {uid: shuffled["nodes"][uid] for uid in order}
    if reverse:
        for resource in shuffled["nodes"].values():
            resource["depends_on"]["nodes"].reverse()
        shuffled = dict(reversed(list(shuffled.items())))
    assert documents(manifest, "") == documents(shuffled, "")
    assert documents(manifest, DLIN) == documents(shuffled, DLIN)


@pytest.mark.parametrize("change", ["add", "remove", "edge"])
def test_drift_check(change, tmp_path):
    """dbt 模型增加、移除或改依賴後，檢查會失敗；重新產生後通過。"""
    original = fixture()
    first = documents(original, "")
    assert sync_documents(first, tmp_path, check=False) == 0
    before = {name: (tmp_path / name).read_bytes() for name in first}
    assert sync_documents(first, tmp_path, check=True) == 0
    changed = fixture()
    if change == "add":
        changed["nodes"]["model.house_pricing.new"] = {"name": "new", "resource_type": "model", "tags": ["silver"]}
    elif change == "remove":
        del changed["nodes"][SEED]
        changed["nodes"][MART]["depends_on"]["nodes"].remove(SEED)
    else:
        changed["exposures"][APP]["depends_on"]["nodes"] = [SOURCE]
    after = documents(changed, "")
    assert sync_documents(after, tmp_path, check=True) == 1
    assert {name: (tmp_path / name).read_bytes() for name in first} == before
    assert sync_documents(after, tmp_path, check=False) == 0
    assert sync_documents(after, tmp_path, check=True) == 0


def test_python_dependency_drift(tmp_path, monkeypatch):
    """Python 流程的依賴宣告改變時，只有資料流程那份過期。"""
    manifest = fixture()
    first = documents(manifest, DLIN)
    assert sync_documents(first, tmp_path, check=False) == 0
    monkeypatch.setattr(generate_lineage, "PYTHON_EDGES", generate_lineage.PYTHON_EDGES - {("published", "app")})
    changed = documents(manifest, DLIN)
    assert changed["data-flow.md"] != first["data-flow.md"]
    assert changed["dbt-lineage.md"] == first["dbt-lineage.md"]
    assert sync_documents(changed, tmp_path, check=True) == 1


def pick(state):
    return "b" if state else END


def pick_reversed(state):
    return END if state else "b"


def step_a(state):
    """First step."""


def step_b(state):
    """Second step."""


def undocumented(state):
    pass


def chat(*, targets=("b", END), route=pick, b=step_b):
    builder = StateGraph(dict)
    builder.add_node("a", step_a)
    builder.add_node("b", b)
    builder.add_edge(START, "a")
    builder.add_conditional_edges("a", pick, list(targets))
    builder.add_edge("b", END)
    return chat_document(builder.compile(), route, "Intro.", [("Q?", ["a", "b"], "answered", "A.")])


def test_chat_graph_drift(tmp_path):
    """問答流程少一條分支、改分支條件或改節點說明，檢查都會失敗；節點沒有說明就不產生文件。"""
    first = {"langgraph.md": chat()}
    assert "a -.-> b;" in first["langgraph.md"] and "a -.-> __end__;" in first["langgraph.md"]
    assert "| `b` | Second step. |" in first["langgraph.md"]
    assert sync_documents(first, tmp_path, check=False) == 0
    assert sync_documents({"langgraph.md": chat()}, tmp_path, check=True) == 0
    for changed in (chat(targets=["b"]), chat(route=pick_reversed), chat(b=step_a)):
        assert sync_documents({"langgraph.md": changed}, tmp_path, check=True) == 1
    with pytest.raises(ValueError, match="b needs a docstring"):
        chat(b=undocumented)


def test_chat_examples_use_every_edge():
    """頁面上的例子走過正式問答流程的每一條線，並涵蓋四種 status。"""
    from app.analysis_chat import Conversation
    examples = chat_examples()
    walked = {edge for _, path, _, _ in examples for edge in zip([START, *path], [*path, END])}
    assert walked == {(edge.source, edge.target) for edge in Conversation(None, None, None).graph.get_graph().edges}
    assert {status for _, _, status, _ in examples} == {"answered", "outside", "clarify", "unsupported"}


CONDITIONS = st.sets(st.sampled_from(sorted(CI_CONDITIONS)))


@given(st.lists(st.tuples(CONDITIONS, st.booleans()), min_size=1, max_size=6), CONDITIONS)
def test_ci_diagram_follows_the_conditions(steps, true):
    """隨機組合步驟與條件：沿著 CI 圖走到的步驟和結果，等於逐步判斷 `if` 的結果。"""
    job = {"name": "Job", "steps": [{"name": f"step {i}", "if": " && ".join(sorted(conditions)), "run": "exit 1" if fails else "true"}
                                    for i, (conditions, fails) in enumerate(steps)]}
    expected, result = [], "Job 通過"
    for i, (conditions, fails) in enumerate(steps):
        if conditions <= true:
            expected.append(f"step {i}")
            if fails:
                result = "Job 失敗"
                break
    rows, here, _ = ci_job("n", job)
    labels = dict(re.match(r'\s*(\w+)[\[({]+"(.*)"', row).groups() for row in rows if "-->" not in row)
    arrows = {(source, answer): target for source, answer, target in
              (re.fullmatch(r"\s*(\w+) -->(?:\|(.)\|)? (\w+)", row).groups() for row in rows if "-->" in row)}
    visited, questions = [], set()
    while labels[here] != result:
        if labels[here].endswith("？"):
            assert labels[here] not in questions   # an answered question is not drawn again
            questions.add(labels[here])
            asked = [part for part, label in CI_CONDITIONS.items() if label in labels[here]]
            here = arrows[here, "是" if set(asked) <= true else "否"]
        else:
            visited.append(labels[here])
            here = arrows[here, None]
    assert visited == expected


def two_jobs(**extra):
    first = {"name": "First", "steps": [{"name": "gate", "if": next(iter(CI_CONDITIONS)), "run": "exit 1"}]}
    return {True: {"pull_request": None}, "jobs": {
        "first": first, "second": {"name": "Second", "needs": "first", "steps": [{"name": "work", "run": "true"}], **extra}}}


def test_ci_diagram_shows_what_follows_a_failed_job():
    """前一個 job 失敗時，後面的 job 畫成跳過；它的 `if` 允許失敗後仍執行時，改畫出該條件的判斷。"""
    def after_failure(**extra):
        diagram = ci_graph(two_jobs(**extra))
        failed = re.search(r'(\w+)\(\["First 失敗"\]\)', diagram)[1]
        target = re.search(rf"^    {failed} --> (\w+)$", diagram, re.MULTILINE)[1]
        return diagram, target
    assert after_failure()[1] == "skip1"
    diagram, target = after_failure(**{"if": next(iter(CI_JOB_CONDITIONS))})
    assert target == "ask1" and "ask1 -->|是| j1s0" in diagram and "ask1 -->|否| skip1" in diagram


def test_ci_page_refuses_what_it_cannot_draw():
    """`ci.yml` 出現沒解釋過的條件或設定時，產生器報錯，不會畫出錯的圖。"""
    for extra in ({"if": "github.actor == 'x'"}, {"if": " || ".join(CI_CONDITIONS)}, {"continue-on-error": True}):
        with pytest.raises(ValueError, match="explain"):
            ci_job("n", {"name": "Job", "steps": [{"name": "step", "run": "true", **extra}]})
    for extra in ({"if": "${{ always() }}"}, {"strategy": {}}):
        with pytest.raises(ValueError, match="explain"):
            ci_graph(two_jobs(**extra))


@given(st.lists(st.tuples(st.sampled_from(TEST_GROUPS), st.text(st.sampled_from("測試 a|\\`\n"), max_size=12)), min_size=1, max_size=6),
       st.randoms())
def test_tests_page_has_one_row_per_file(purposes, random):
    """任何說明文字都讓每個測試檔在自己的組別下恰好佔一列；檔案的排列順序不影響頁面。"""
    files = [(f"test_{i}.py", repr(f"{group}｜保護{purpose}\n\nDetails.")) for i, (group, purpose) in enumerate(purposes)]
    page = suite_document(dict(files))
    listed, heading = [], None
    for line in page.splitlines():
        if line.startswith("## "):
            heading = line[3:]
        elif line.startswith("| ["):
            # GitHub reads a pipe as the end of a cell unless an odd number of backslashes stands before it
            assert len(re.findall(r"(?<!\\)(?:\\\\)*\|", line)) == 3
            listed.append((heading, re.match(r"\| \[(\w+\.py)\]\(\.\./tests/\1\) \| 保護", line)[1]))
    assert sorted(listed) == sorted((group, name) for (group, _), (name, _) in zip(purposes, files))
    assert "Details." not in page
    random.shuffle(files)
    assert suite_document(dict(files)) == page


def test_tests_page_refuses_a_file_that_does_not_say_what_it_protects():
    """測試檔沒寫說明、沒寫組別或組別不存在時，產生器報錯，並一次列出所有這樣的檔案。"""
    good = f'"""{TEST_GROUPS[0]}｜說明。"""'
    bad = {"test_none.py": "x = 1", "test_no_group.py": '"""說明。"""', "test_unknown.py": '"""沒有這組｜說明。"""',
           "test_only_group.py": f'"""{TEST_GROUPS[0]}｜"""'}
    with pytest.raises(ValueError) as error:
        suite_document({"test_good.py": good} | bad)
    assert all(name in str(error.value) for name in bad) and "test_good.py" not in str(error.value)
