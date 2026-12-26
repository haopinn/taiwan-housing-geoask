# AGENTS.md

本 repo 是台灣房地產時空分析、估值與 agentic self-service analytics 平台。

**每個 session 開始前，先讀 `north-star/north-star.md`。** 這個資料夾不進 Git，只在主 checkout；在 worktree 工作時讀主 checkout 的那一份。 它定義終極目標、架構圖（①–⑨ 節點）、里程碑、設計原則與 scope guard。工作要能對應到某個節點與目前焦點里程碑；偏離時先問使用者。

**一般 session 只更新狀態：** 節點狀態、里程碑狀態欄、phase 完成，以及在 `north-star/decision-log.md` 加一行決策並更新 north-star §8 摘要。使用者在一般對話中要求改目標、原則、里程碑、焦點或增刪 phase 時，即使語氣明確，也只做上述狀態更新：回覆要改什麼與理由，請使用者以 north-star skill 發起（它會先提案、經核准才寫入），不要直接改這些段落。

**派出 subagent 時，在它的 prompt 裡要求先讀 `AGENTS.md` 與 `north-star/north-star.md`。** Claude Code 的 `general-purpose` subagent 會自動載入 `CLAUDE.md`／`AGENTS.md`，`Explore` 不會（2026-12-23，Claude Code 2.1.357 以暗號實測）；north-star 兩者都要自己讀。

## Repo 地圖

| 路徑 | 內容 |
|---|---|
| `app/` | P0b FastAPI 服務：地圖、落釘問答與圖表；模型呼叫集中在 `llm.py`；讀取 Silver build 經 `silver.py` |
| `scripts/` | Ingestion、Silver 建置與 geocoding CLI：`update_lvr`（每日新批次）、`download_lvr_sales`、`backfill_lvr_sales`、`prepare_lvr_parquet`、`run_lvr_pipeline`、`build_silver`、`geocode_moa_*`、`geocode_tgos` |
| `dbt/` | dbt-duckdb project：`staging/stg_lvr__{main,build,land,park}`、`marts/`；`silver/`（staging、intermediate、marts）與 seeds |
| `north-star/` | 目標、里程碑、phase path、決策紀錄與講稿，**不進 Git** |
| `docs/` | 公開的關鍵決策（`decisions.md`）、流程圖與資料層說明 |
| `tests/` | pytest，使用合成 fixture，不依賴本機正式資料 |
| `evals/` | 落釘問答題庫（`text_to_sql/`，Pydantic Evals） |
| `research/` | 研究文件與 PoC；結論摘要回寫到 north-star §4 與決策紀錄 |
| `systemd/` | geocoding 長跑用的 user units（`moa-history` 已停用） |
| `data/` | raw／parquet／geocoding／warehouse，**不進 Git** |

## 常用指令

```sh
uv run --locked --all-extras --with pytest python -m pytest -q tests   # 全部測試（需要 extras）；PR 只改文件時，CI 只跑讀文件的測試
uv run --locked python -m scripts.run_lvr_pipeline      # 最新 release：download → Parquet → dbt build
uv run --locked python -m scripts.update_lvr     # 下載 115S3 之後的新批次，更新 app 的輸入清單（每日 timer 會跑）
uv run --locked python -m scripts.build_silver   # Silver build（dbt）；app 讀 CURRENT
uv run --locked python -m scripts.backfill_lvr_sales    # 季包回補（--start/--end）
uv run --locked --extra p0b python -m app.p0b           # P0b 私人服務（127.0.0.1:8001；8000 給公開實例）
.venv/bin/python -m scripts.fetch_news_rss                  # 新聞與公告 RSS 收集一次（systemd 每小時）
.venv/bin/python -m scripts.geocode_moa_locations --status   # geocoding 進度（唯讀）
.venv/bin/python -m scripts.moa_history_health               # 地號歷史服務健康度（唯讀）
```

## 規則

- Raw 檔與已發布的 release 不可覆寫；遇到未知 schema 時 fail closed 並隔離，不要猜欄位。
- Log、測試 fixture 和文件裡不留地址、token、URL 或回應全文。`.env`（0600）不進 Git。例外：`data/p0b/chat_traces.sqlite` 依使用者決定保存落釘問答原文、座標、模型訊息、SQL 與使用者回饋（本機、0600、不進 Git，見 `north-star/decision-log.md` 2026-12-15、2026-12-17）。
- 不要在未經使用者同意下啟動、停止或修改 systemd geocoding 服務，或對外部 API 發送批次請求。使用者已同意的只有每日 timer 裡的兩步（2026-12-25）：`update_lvr` 下載內政部新批次，以及 build 成功後 `try-restart` 門牌定位服務。
- 特徵與評估要遵守 point-in-time：只用估價日之前已公開的資料。
- `scripts/moa_location_releases.txt` 與 `moa_rent_releases.txt` 是估價模型的訓練輸入；加入新季包前先重驗模型。app 的新批次在本機 `recent_releases.json`，不要手改。
- 新模型要在 north-star §3 原則 6 的評估協定下與 baseline 比較後，才能取代 baseline。
- 新增或修改 dbt 模型時附 data test（`schema.yml` 或 `dbt/tests/`）。CI 經 pytest 的 `test_parquet_dbt_pipeline` 在合成 fixture 上跑 `dbt build`（含 data tests），新模型的 data test 要在這份 fixture 上有資料可測；正式資料不進 Git，其 dbt test 只在本機 `run_lvr_pipeline` 跑。
- 新增測試檔時，docstring 第一段寫 `組別｜在保護什麼`（一句中文；組別見 `scripts/generate_lineage.py` 的 `TEST_GROUPS`），`docs/tests.md` 由它產生；測試目的改了，這句一起改。
- 測試檔會讀 `docs/` 或根目錄的 `.md` 時，加進 `tests/conftest.py` 的 `DOC_TESTS`，否則只改文件的 PR 會跳過它。
- 研究數字要附樣本數、時間窗和評估協定；不要把 PoC 結果寫成一般結論。
- 合併 PR 後要看 main 的 CI 結果；main 變紅時，先修好或 revert，再合併別的 PR。原因：PR 不必追上最新 main，各 PR 合在一起只有 main 的全跑測過。
