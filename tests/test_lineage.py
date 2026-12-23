"""Lineage diagram contracts on small manifests, independent of local data or dlin."""
import pytest
from hypothesis import given, strategies as st
from langgraph.graph import END, START, StateGraph

from scripts import generate_lineage
from scripts.generate_lineage import chat_document, documents, manifest_graph, matches_dlin, sync_documents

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


def chat(*, targets=("b", END), route=pick):
    builder = StateGraph(dict)
    for name in ("a", "b"):
        builder.add_node(name, lambda state: state)
    builder.add_edge(START, "a")
    builder.add_conditional_edges("a", pick, list(targets))
    builder.add_edge("b", END)
    return chat_document(builder.compile(), route)


def test_chat_graph_drift(tmp_path):
    first = {"langgraph.md": chat()}
    assert "a -.-> b;" in first["langgraph.md"] and "a -.-> __end__;" in first["langgraph.md"]
    assert sync_documents(first, tmp_path, check=False) == 0
    assert sync_documents({"langgraph.md": chat()}, tmp_path, check=True) == 0
    for changed in (chat(targets=["b"]), chat(route=pick_reversed)):   # a branch removed; a condition changed
        assert sync_documents({"langgraph.md": changed}, tmp_path, check=True) == 1


def test_served_chat_graph_is_drawn_without_running():
    from app.analysis_chat import Conversation, route
    graph = Conversation(None, None, None).graph
    document = chat_document(graph, route)
    drawn = graph.get_graph()
    assert set(drawn.nodes) == {START, "interpret", "merge", "query", "create_chart", "respond", END}
    for edge in drawn.edges:
        assert f"{edge.source} {'-.->' if edge.conditional else '-->'} {edge.target};" in document
