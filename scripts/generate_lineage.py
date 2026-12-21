"""Generate and check the two lineage documents from a fresh, data-free dbt parse."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DLIN_VERSION = "dlin 0.4.0"
RESOURCE_TYPES = {"source", "seed", "model", "exposure"}

# Python dependencies complement the dbt graph. Update these declarations when a reader/writer changes.
PYTHON_NODES = {
    "download": "LVR 下載與季度回補（download_lvr_sales / backfill_lvr_sales）",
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
    ("geocode", "moa_sqlite"), ("parquet", "inputs"), ("raw", "inputs"),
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


def render_graph(nodes: dict[str, str], edges: set[tuple[str, str]]) -> str:
    # Generated numeric identifiers avoid Mermaid keywords and unique-ID normalization collisions.
    ids = {uid: f"n{i}" for i, uid in enumerate(sorted(nodes))}
    rows = ["flowchart LR"]
    for uid in sorted(nodes):
        label = nodes[uid].replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
        rows.append(f'    {ids[uid]}["{label}"]')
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
    instruction = "<!-- Generated by scripts.generate_lineage. Run the generator to update. -->\n\n"
    return {
        "data-flow.md": "# 資料流程\n\n" + instruction
        + "dbt 依賴取自 manifest；Python 流程依據 [依賴宣告](../scripts/generate_lineage.py)。\n\n"
        + "App 透過 `CURRENT` 讀取已通過 data tests 的 Silver build。訓練使用獨立的 training build，"
        + "遵守 point-in-time 規則。模型發布與 MLflow Champion 提升需通過驗證，服務可在啟動時選用 JSON 或 Champion。門牌佇列可依既有 `CURRENT` 的成交重排優先序。\n\n"
        + "```mermaid\n" + overview(nodes, edges) + "```\n\n"
        + "[詳細 dbt DAG](dbt-lineage.md)\n",
        "dbt-lineage.md": "# dbt Lineage\n\n" + instruction
        + f"{generator}；`dbt parse` manifest 中的 sources、seeds、models、exposures 與直接依賴。"
        + "資料品質檢查由 `dbt build` 執行。\n\n"
        + "```mermaid\n" + detailed + "```\n\n[完整資料流程](data-flow.md)\n",
    }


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
        return documents(manifest, diagram)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if either committed document differs")
    args = parser.parse_args()
    try:
        return sync_documents(generate(), ROOT / "docs", check=args.check)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Lineage generation failed: {error}. Requires dbt and {DLIN_VERSION} on PATH.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
