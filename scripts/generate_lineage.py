"""Generate and check the lineage documents: a fresh, data-free dbt parse, the LangGraph chat graph, the CI workflow and what each test file protects."""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
DLIN_VERSION = "dlin 0.4.0"
INSTRUCTION = "<!-- Generated. To update: uv run --locked --extra p0b python -m scripts.generate_lineage (README lists what it needs) -->\n\n"
RESOURCE_TYPES = {"source", "seed", "model", "exposure"}

# Python dependencies complement the dbt graph. Update these declarations when a reader/writer changes.
PYTHON_NODES = {
    "download": "LVR 下載：每日新批次（update_lvr）與季度回補（download_lvr_sales / backfill_lvr_sales）",
    "raw": "Raw ZIP 與 release metadata",
    "prepare": "prepare_lvr_parquet / prepare_lvr_history",
    "parquet": "交易 Parquet（主檔與明細）",
    "boundary": "NLSC 行政界",
    "moa_api": "MOA 定位服務",
    "geocode": "geocode_moa_locations（systemd 門牌定位）",
    "moa_sqlite": "MOA SQLite",
    "inputs": "build_silver：inputs.parquet（輸入檔清單）",
    "snapshot": "build_silver：MOA 與歷史定位快照 Parquet",
    "silver": "dbt Silver（app 每日 systemd build / training）",
    "legacy": "dbt 單期 staging / mart（run_lvr_pipeline）",
    "reference": "dbt 參考 seeds（rail_segments / rail_stations）",
    "training": "tree_model：訓練與評估（training build）",
    "published": "通過驗證的模型 JSON（publish）",
    "champion": "MLflow Champion（pin_mlflow promote）",
    "app": "FastAPI（app.p0b；CURRENT；私人 / 公開）",
    "ui": "互動地圖與 Agent",
    "rss": "新聞與公告 RSS / CSV",
    "collect_news": "fetch_news_rss（每小時）",
    "news_db": "新聞 SQLite（僅收集）",
}
PYTHON_EDGES = {
    ("download", "raw"), ("raw", "prepare"), ("prepare", "parquet"),
    ("parquet", "geocode"), ("boundary", "geocode"), ("moa_api", "geocode"),
    ("geocode", "moa_sqlite"), ("silver", "geocode"), ("parquet", "inputs"), ("raw", "inputs"),
    ("moa_sqlite", "snapshot"), ("parquet", "snapshot"), ("boundary", "snapshot"),
    ("raw", "training"), ("boundary", "app"),
    ("training", "published"), ("published", "champion"),
    ("published", "app"), ("champion", "app"), ("app", "ui"),
    ("rss", "collect_news"), ("collect_news", "news_db"),
}
SOURCE_GROUPS = {
    "lvr_raw.main": "parquet", "lvr_raw.build": "parquet", "lvr_raw.land": "parquet", "lvr_raw.park": "parquet",
    "silver_raw.sales": "parquet", "silver_raw.presale": "parquet", "silver_raw.rent": "parquet",
    "silver_raw.inputs": "inputs", "silver_raw.moa_locations": "snapshot", "silver_raw.moa_source_links": "snapshot",
    "silver_raw.moa_location_villages": "snapshot", "silver_raw.history_links": "snapshot",
}
EXPOSURE_GROUPS = {"valuation_training": "training", "p0b_application": "app"}
# Questions shown on the chat page, by id in evals/text_to_sql/golden.json. Together they must use every edge of the graph.
CHAT_EXAMPLES = ("user-01", "chart-04", "user-10", "extra-03")
# What each `if` condition in ci.yml means. A condition that is not listed here stops the generator.
CI_CONDITIONS = {
    "steps.lineage.outputs.drift == 'true'": "產生的文件有變動",
    "github.event_name == 'pull_request'": "是 PR",
    "github.event.pull_request.head.repo.full_name == github.repository": "分支在本 repo（不是 fork）",
    "github.event.pull_request.head.ref != github.event.repository.default_branch": "分支不是 main",
}
# A job with an `if` can run although the job it needs failed: the question that decides it.
CI_JOB_CONDITIONS = {
    "${{ !cancelled() && (github.event_name == 'push' || needs.lineage.result == 'success') }}": "是 push",
}
CI_JOB_KEYS = {"name", "if", "needs", "runs-on", "timeout-minutes", "steps"}
CI_STEP_KEYS = {"name", "id", "if", "uses", "with", "run", "env", "shell"}
# Sections of the tests page, along the data flow. A test file names its own: its docstring starts with 組別｜在保護什麼.
TEST_GROUPS = ("資料進來", "地址與定位", "成交底表", "估價模型", "研究回測", "統計與圖表", "問答", "網站與公開範圍", "文件與 CI")


def manifest_graph(manifest: dict) -> tuple[dict, set[tuple[str, str]]]:
    resources = manifest["nodes"] | manifest["sources"] | manifest["exposures"]
    nodes = {uid: resource for uid, resource in resources.items() if resource["resource_type"] in RESOURCE_TYPES}
    edges = {(parent, uid) for uid, resource in nodes.items()
             for parent in resource.get("depends_on", {}).get("nodes", []) if parent in nodes}
    return nodes, edges


def matches_dlin(diagram: str, nodes: dict, edges: set[tuple[str, str]]) -> bool:
    # v0.4.0 Mermaid uses underscored unique IDs and special shapes/arrows for different resources.
    ids = {uid: uid.replace(".", "_") for uid in nodes}
    declared = re.findall(r'^    (\w+)(?:\[|\(\[|>)', diagram, re.MULTILINE)
    arrows = re.findall(r'^    (\w+) (?:-->|-\.->|==>)\|\w+\| (\w+)$', diagram, re.MULTILINE)
    return (len(set(ids.values())) == len(ids) == len(declared)
            and set(declared) == set(ids.values())
            and set(arrows) == {(ids[parent], ids[child]) for parent, child in edges})


def escape(label: str) -> str:
    return label.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def render_graph(nodes: dict[str, str], edges: set[tuple[str, str]]) -> str:
    # Generated numeric identifiers avoid Mermaid keywords and unique-ID normalization collisions.
    ids = {uid: f"n{i}" for i, uid in enumerate(sorted(nodes))}
    rows = ["flowchart LR"]
    for uid in sorted(nodes):
        rows.append(f'    {ids[uid]}["{escape(nodes[uid])}"]')
    rows.extend(f"    {ids[parent]} --> {ids[child]}" for parent, child in sorted(edges))
    return "\n".join(rows) + "\n"


def overview(nodes: dict, edges: set[tuple[str, str]]) -> str:
    labels = PYTHON_NODES.copy()
    groups = {}
    for uid, resource in nodes.items():
        kind = resource["resource_type"]
        match kind:
            case "source":
                group = SOURCE_GROUPS.get(uid.split(".", 2)[-1], uid)
            case "exposure":
                group = EXPOSURE_GROUPS.get(resource["name"], uid)
            case "seed":
                group = "silver" if "silver" in resource["tags"] else "reference"
            case "model":
                group = "silver" if "silver" in resource["tags"] else "legacy"
        groups[uid] = group
        labels.setdefault(group, uid)
    overview_edges = PYTHON_EDGES | {(groups[parent], groups[child]) for parent, child in edges
                                     if groups[parent] != groups[child]}
    return render_graph(labels, overview_edges)


def documents(manifest: dict, dlin: str) -> dict[str, str]:
    nodes, edges = manifest_graph(manifest)
    if matches_dlin(dlin, nodes, edges):
        detailed = dlin
        generator = DLIN_VERSION
    else:
        detailed = render_graph({uid: uid for uid in nodes}, edges)
        generator = "manifest exporter（dlin 節點或依賴不符）"
    return {
        "data-flow.md": "# 資料流程\n\n" + INSTRUCTION
        + "dbt 依賴取自 manifest；Python 流程依據 [依賴宣告](../scripts/generate_lineage.py)。\n\n"
        + "App 透過 `CURRENT` 讀取已通過 data tests 的 Silver build。訓練使用獨立的 training build，"
        + "遵守 point-in-time 規則。模型發布與 MLflow Champion 提升需通過驗證，服務可在啟動時選用 JSON 或 Champion。門牌佇列可依既有 `CURRENT` 的成交重排優先序。\n\n"
        + "```mermaid\n" + overview(nodes, edges) + "```\n\n"
        + "[詳細 dbt DAG](dbt-lineage.md)\n",
        "dbt-lineage.md": "# dbt Lineage\n\n" + INSTRUCTION
        + f"{generator}；`dbt parse` manifest 中的 sources、seeds、models、exposures 與直接依賴。"
        + "資料品質檢查由 `dbt build` 執行。\n\n"
        + "```mermaid\n" + detailed + "```\n\n[完整資料流程](data-flow.md)\n",
    }


def described(name: str, doc: str | None) -> str:
    if not doc:
        raise ValueError(f"{name} needs a docstring; the generated page shows it")
    return f"| `{name}` | {' '.join(doc.split())} |\n"


def chat_examples() -> list[tuple[str, list[str], str, str]]:
    """Question, nodes visited, status and reply, from running the served graph with stand-ins for the model and the data."""
    from langsmith import tracing_context

    from app import analysis_chat
    from app.charts import ChartRequest

    def run(question: str, expect: dict, *, inside: bool = True) -> tuple[str, list[str], str, str]:
        fields = {"intent": expect["intent"], "reason": expect.get("reason"), **expect.get("query", {})}
        patch = analysis_chat.Patch(**dict.fromkeys(analysis_chat.Patch.model_fields) | fields)

        def run_query(query, *_):
            if query["analysis"] == "chart":
                ChartRequest.model_validate(query["chart"])   # the real refusal of a chart that cannot be drawn
            return {"analysis": query["analysis"]} if inside else None

        graph = analysis_chat.Conversation(lambda *_: patch, run_query, lambda: None).graph
        config = {"configurable": {"thread_id": "example"}}
        path = [node for chunk in graph.stream({"question": question, "longitude": 0.0, "latitude": 0.0}, config,
                                               stream_mode="updates") for node in chunk]
        state = graph.get_state(config).values
        return question, path, state["status"], state["answer"]

    golden = json.loads((ROOT / "evals/text_to_sql/golden.json").read_text(encoding="utf-8"))["singles"]
    cases = {case["id"]: (case["question"], case["expect"]) for case in golden}
    # Without data there are no numbers to put in the answer templates.
    answers = dict.fromkeys(analysis_chat.ANSWERS, lambda result, query: "（依查詢結果填入模板）")
    with tracing_context(enabled=False), mock.patch.dict(analysis_chat.ANSWERS, answers):
        rows = [run(*cases[name]) for name in CHAT_EXAMPLES]
        question, *rest = run(*cases[CHAT_EXAMPLES[0]], inside=False)
        rows.append((question + "（圖釘在海上）", *rest))
        rows.append(run("畫這附近單價除以幸運數字的折線圖", {"intent": "query", "query": {
            "analysis": "chart", "chart": {"kind": "line", "x": "time", "y": "price_wan_ping / lucky_number"}}}))
    return rows


def chat_document(graph, route, intro: str, examples: list[tuple[str, list[str], str, str]]) -> str:
    nodes = "".join(described(name, inspect.getdoc(node.runnable.func)) for name, node in graph.builder.nodes.items())
    rows = "".join(f"| {question} | {' → '.join(path)} | `{status}` | {answer} |\n"
                   for question, path, status, answer in examples)
    # with_styles=False: LangGraph's own colors are unreadable in GitHub's dark theme.
    return ("# LangGraph 問答流程\n\n" + INSTRUCTION + intro + "\n\n"
            + "圖取自 [app/analysis_chat.py](../app/analysis_chat.py) 編譯後的 graph。虛線是條件分支，每一輪只走其中一條。\n\n"
            + "```mermaid\n" + graph.get_graph().draw_mermaid(with_styles=False) + "```\n\n"
            + "## 節點\n\n說明取自各節點的 docstring。\n\n| 節點 | 做什麼 |\n|---|---|\n" + nodes
            + "\n## 例子\n\n產生本頁時實際執行 graph 的結果；語言模型與資料查詢以固定值代替。\n\n"
            + "| 問句 | 走向 | status | 回答 |\n|---|---|---|---|\n" + rows
            + "\n## 分支條件\n\n`merge` 之後由這段程式決定走向：\n\n```python\n" + inspect.getsource(route) + "```\n\n"
            + "[完整資料流程](data-flow.md)\n")


def ci_job(prefix: str, job: dict) -> tuple[list[str], str, dict]:
    """Mermaid rows for one job, the box it starts at, and its boxes, including "passed" and "failed" where it can end so. A condition is asked once, not again before every step."""
    steps = []
    for step in job["steps"]:
        conditions = [part.strip() for part in " ".join(step.get("if", "").split()).split("&&") if part.strip()]
        if unknown := [part for part in conditions if part not in CI_CONDITIONS] or sorted(step.keys() - CI_STEP_KEYS):
            raise ValueError(f"CI step {step['name']!r}: explain {unknown} in generate_lineage first")
        steps.append((step["name"], frozenset(conditions), step.get("run", "").rstrip().endswith("exit 1")))
    rows, boxes = [], {}

    def box(key, shape: str) -> str:
        boxes[key] = f"{prefix}{len(boxes)}"
        rows.append(f"        {boxes[key]}{shape}")
        return boxes[key]

    def walk(i: int, known: frozenset, refused: frozenset) -> str:
        while i < len(steps) and any(group <= steps[i][1] for group in refused):
            i += 1
        ahead = [conditions for _, conditions, _ in steps[i:]]
        known &= frozenset().union(*ahead)   # forget answers that no later step asks about, so branches meet again
        refused = frozenset(group for group in refused if any(group <= conditions for conditions in ahead))
        key = (i, known, refused)
        if key in boxes:
            return boxes[key]
        if i == len(steps):
            return boxes.get("passed") or box("passed", f'(["{escape(job["name"])} 通過"])')
        name, conditions, fails = steps[i]
        if asked := conditions - known:
            here = box(key, '{"' + "<br/>且".join(label for part, label in CI_CONDITIONS.items() if part in asked) + '？"}')
            rows.append(f"        {here} -->|是| {walk(i, known | asked, refused)}")
            rows.append(f"        {here} -->|否| {walk(i + 1, known, refused | {asked})}")
            return here
        here = box(key, f'["{escape(name)}"]')
        if fails:
            after = boxes.get("failed") or box("failed", f'(["{escape(job["name"])} 失敗"])')
        else:
            after = walk(i + 1, known, refused)
        rows.append(f"        {here} --> {after}")
        return here

    start = walk(0, frozenset(), frozenset())
    return rows, start, boxes


def ci_graph(workflow: dict) -> str:
    jobs = workflow["jobs"]
    needs = {uid: [job["needs"]] if isinstance(job.get("needs"), str) else job.get("needs", []) for uid, job in jobs.items()}
    events = [event + (f"（{'、'.join(rule['branches'])}）" if rule else "")
              for event, rule in workflow[True].items()]   # YAML 1.1 reads the key `on` as true
    out, starts, ends = ["flowchart TB", f'    trigger(["{escape("、".join(events))}"])'], {}, {}
    for i, (uid, job) in enumerate(jobs.items()):
        if unknown := sorted(job.keys() - CI_JOB_KEYS):
            raise ValueError(f"CI job {uid!r}: explain {unknown} in generate_lineage first")
        rows, starts[uid], ends[uid] = ci_job(f"j{i}s", job)
        out += [f'    subgraph j{i}["{escape(job["name"])}"]', *rows, "    end"]
    for i, (uid, before) in enumerate(needs.items()):
        condition = jobs[uid].get("if")
        if condition and (condition not in CI_JOB_CONDITIONS or not before):
            raise ValueError(f"CI job {uid!r}: explain {condition!r} in generate_lineage first")
        if not before:
            out.append(f"    trigger --> {starts[uid]}")
        after_failure = f"skip{i}"
        if any("failed" in ends[other] for other in before):
            out.append(f'    skip{i}(["{escape(jobs[uid]["name"])} 跳過"])')
            if condition:
                after_failure = f"ask{i}"
                out += [f'    ask{i}{{"{CI_JOB_CONDITIONS[condition]}？"}}',
                        f"    ask{i} -->|是| {starts[uid]}", f"    ask{i} -->|否| skip{i}"]
        for other in before:
            out += [f"    {ends[other][end]} --> {target}" for end, target in
                    (("passed", starts[uid]), ("failed", after_failure)) if end in ends[other]]
    return "\n".join(out) + "\n"


def ci_document(workflow: dict, conftest: str, tests: str) -> str:
    checks = "".join(described(node.name, ast.get_docstring(node)) for node in ast.parse(tests).body
                     if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))
    return ("# CI 流程\n\n" + INSTRUCTION
            + "圖取自 [ci.yml](../.github/workflows/ci.yml) 的步驟與 `if` 條件。任何一步出錯，該 job 就失敗。\n\n"
            + "```mermaid\n" + ci_graph(workflow) + "```\n\n"
            + "## Test 跑哪些測試\n\n取自 [tests/conftest.py](../tests/conftest.py)：\n\n> "
            + " ".join(ast.get_docstring(ast.parse(conftest)).split()) + "\n\n"
            + "每個測試檔在保護什麼，見 [測試在保護什麼](tests.md)。\n\n"
            + "## Lineage 產生器的測試\n\n說明取自 [tests/test_lineage.py](../tests/test_lineage.py) 各測試的 docstring。\n\n"
            + "| 測試 | 驗什麼 |\n|---|---|\n" + checks)


def suite_document(files: dict[str, str]) -> str:
    """One row per test file (path under tests/ and source): the first paragraph of its docstring, in the section it names."""
    sections, refused = {group: "" for group in TEST_GROUPS}, []
    for name, source in sorted(files.items()):
        first = re.split(r"\n\s*\n", ast.get_docstring(ast.parse(source)) or "")[0]
        group, _, purpose = " ".join(first.split()).partition("｜")
        if group not in sections or not purpose:
            refused.append(name)
            continue
        cell = purpose.strip().replace("\\", "\\\\").replace("|", "\\|")
        sections[group] += f"| [{name}](../tests/{name}) | {cell} |\n"
    if refused:
        raise ValueError(f"tests/ {', '.join(refused)}: start the docstring with 組別｜在保護什麼; 組別 is one of {'、'.join(TEST_GROUPS)}")
    return ("# 測試在保護什麼\n\n" + INSTRUCTION
            + "每個測試檔一列，照資料流排。說明取自各檔開頭的 docstring，由寫測試的人維護；CI 只檢查本頁與它一致。"
            + "何時會跑見 [CI 流程](ci.md)。\n"
            + "".join(f"\n## {group}\n\n| 測試檔 | 在保護什麼 |\n|---|---|\n{rows}" for group, rows in sections.items() if rows))


def sync_documents(generated: dict[str, str], directory: Path, *, check: bool) -> int:
    changed = []
    for name, content in generated.items():
        path = directory / name
        if path.exists() and path.read_bytes() == content.encode("utf-8"):
            continue
        changed.append(name)
        if not check:
            path.write_bytes(content.encode("utf-8"))
    if changed and check:
        print("Lineage drift: " + ", ".join(changed) + ". Run python -m scripts.generate_lineage.", file=sys.stderr)
        return 1
    return 0


def generate() -> dict[str, str]:
    from app.analysis_chat import Conversation, route   # needs the p0b extra

    def read(name: str) -> str:
        return (ROOT / name).read_text(encoding="utf-8")

    others = {"langgraph.md": chat_document(Conversation(None, None, None).graph, route,
                                            inspect.getdoc(Conversation), chat_examples()),
              "ci.md": ci_document(yaml.safe_load(read(".github/workflows/ci.yml")), read("tests/conftest.py"),
                                   read("tests/test_lineage.py")),
              "tests.md": suite_document({path.relative_to(ROOT / "tests").as_posix(): path.read_text(encoding="utf-8")
                                          for path in (ROOT / "tests").rglob("test_*.py")})}
    version = subprocess.check_output(["dlin", "--version"], text=True).strip()
    if version != DLIN_VERSION:
        raise ValueError(f"Expected {DLIN_VERSION}; found {version}")
    with tempfile.TemporaryDirectory(prefix="house-pricing-lineage-") as temp:
        directory = Path(temp)
        (directory / "profiles.yml").write_text(
            "house_pricing:\n  target: lineage\n  outputs:\n    lineage:\n"
            "      type: duckdb\n      path: ':memory:'\n      schema: main\n      threads: 1\n", encoding="utf-8")
        project = str(ROOT / "dbt")
        env = {**os.environ, "LVR_PARQUET_DIR": str(directory / "unused"), "DBT_SEND_ANONYMOUS_USAGE_STATS": "false"}
        subprocess.run(["dbt", "parse", "--project-dir", project, "--profiles-dir", temp,
                        "--target-path", str(directory / "target"), "--log-path", str(directory / "logs")],
                       env=env, check=True)
        path = directory / "target/manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        diagram = subprocess.check_output(["dlin", "graph", "--project-dir", project, "--source", "manifest",
                                           "--manifest-path", str(path), "--node-type", "model,source,seed,exposure",
                                           "--no-transitive", "--no-cache", "--output", "mermaid"], text=True)
        return documents(manifest, diagram) | others


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if a committed document differs")
    args = parser.parse_args()
    try:
        return sync_documents(generate(), ROOT / "docs", check=args.check)
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Lineage generation failed: {error}. Requires --extra p0b, and dbt and {DLIN_VERSION} on PATH.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
