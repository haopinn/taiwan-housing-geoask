# Phase Path：M01、M02 收尾

[North Star](north-star.md) 定義長期契約；本頁記錄目前焦點（M01、M02 收尾）的實作順序與驗收。這是計畫，不代表功能已完成。已完成的階段只留摘要與現行操作；歷史驗收細節見 git 歷史與[決策紀錄](decision-log.md)。

```
P2a dbt Silver ✅
→ P2-P 公開站彙總化  ∥  P2-R 事件研究先導（只產研究文件）
→ P2b 路段＋地標問答
→ P2c 收尾
→ P2d 白話解讀＋validator
→ P3 區域篩選＋前瞻展望 → M04 捷運距離特徵
```

M04、M05 擴充暫停至 P2c 完成（修 bug 與 P2b 的地標、路名問答除外）。

## P0a：Walking skeleton（已於 2026-12-16 移除）

固定 2022–2026 年臺北市中山區成交，每次動作從 MOA SQLite 讀取已提交定位，MapLibre 地圖加兩題固定問答（LangGraph → Pi／Luna）；2026-12-03 驗收。P0b 取代後移除；Pi 呼叫移到 `app/llm.py`。資料層說明留在 [P0a 資料層](p0a-data.md)，`scripts.p0a_data` 仍供 P0b 使用。

## P0b：村里年度成交探索（④、⑥–⑧）

第一個空間單位採 NLSC `2026-08-17` 版村里界，只計唯一落入一個具名村里的已定位成交（`status = assigned`），排除宜蘭縣龜山島。[村里界研究](../research/nlsc-village-boundaries.md)。選里面板將在 P2c 以路段取代；村里界繼續用於圖釘落區與 geocode 行政區防呆。

- **啟動：** `uv run --locked --extra p0b python -m app.p0b [--port 8001]`，綁 `127.0.0.1`。公開 demo 是 user unit `house-pricing-p0b-public`（port 8000，`--public-origin https://<host> --local-qwen`，公開實例不得用雲端模型），經 Cloudflare tunnel 轉入。
- **讀取：** 從 `CURRENT` 指向的 Silver build 讀取（P2a），不再每次動作讀 MOA SQLite。app 載入一次，`CURRENT` 變更時重新載入，不需重啟。`revision` 為 build ID。
- **村里摘要：** `/api/villages` 依視窗載入多邊形（zoom ≥ 11）；`/api/scope` 與 `/api/chat`（兩題固定問答）回傳村里年度表（2022–2026；n=0 無已定位成交，n 1–4 樣本不足，n ≥ 5 才給中位數）。
- **前端：** 全臺滿版地圖與群聚。滑過成交點顯示該位置摘要，點一下顯示全部成交明細（含門牌，`/api/deals`）。公開實例沒有成交點與 `/api/deals`：zoom 12 以下是圓圈加筆數，以上是 500 公尺方格，依近 36 個月成屋單價中位數分五級（<20、20–<30、30–<50、50–<80、≥80 萬元/坪），點方格看筆數與中位數。`p0b.js` 依 `/api/overview` 有沒有 `cells` 決定畫法。
- **離線建置（已移除，2026-12-18）：** `scripts/p0b_data.py build` 已刪除，由 `scripts.build_silver` 取代（見 P2a）。

### P0b 雙北落釘調查（已於 2026-12-18 移除）

雙北落釘調查（`/api/pin-investigation`、`--pin-model`、`--pin-registry`、`--presale-points` 與訓練資料包）已移除，由全臺的落釘概覽（`/api/pin-overview`）與落釘問答取代。

#### 本機 MLflow 登錄與監測（M04 紀錄）

使用 `--extra mlflow`。追蹤與登錄存於 `data/mlflow/mlflow.db`，成品存於 `data/mlflow/artifacts`，與 MOA SQLite 分開。單一模型登錄為 `valuation-single`；version 1 是 `single-2026-12-14.json`（沒有樓層），version 2 起有樓層（成品 schema 3）。目前的 champion 以 `pin_mlflow status` 為準。

公開站（:8000）自 2026-12-22 起以 `--hedonic-registry` 讀 champion，只在啟動時讀一次，所以 `promote` 或 `rollback` 後要重啟才生效。它的沙箱把 `data/mlflow` 掛成唯讀，服務被入侵時也改不了 champion；`promote` 只能在沙箱外執行。champion 讀取失敗時服務照常啟動，但關閉估價，重啟後要實際問一次估價確認。MLflow 遙測已關閉（`MLFLOW_DISABLE_TELEMETRY`）。

```sh
# register a single-model JSON (PATH) as a new version
uv run --locked --extra mlflow python -m scripts.pin_mlflow register-single --model PATH
# promote a version to champion
uv run --locked --extra mlflow python -m scripts.pin_mlflow promote --version N
uv run --locked --extra mlflow python -m scripts.pin_mlflow status
# roll back the champion
uv run --locked --extra mlflow python -m scripts.pin_mlflow rollback
# manual monitoring sync
uv run --locked --extra mlflow python -m scripts.pin_mlflow monitor-sync
# serve the champion (mutually exclusive with --hedonic)
uv run --locked --extra p0b --extra mlflow python -m app.p0b --hedonic-registry
# MLflow UI, loopback only, run in the foreground and stop with Ctrl-C
uv run --locked --extra mlflow mlflow ui --backend-store-uri sqlite:///$PWD/data/mlflow/mlflow.db --host 127.0.0.1 --port 5000
```

`/api/ask` 每次估價寫入 `data/p0b/valuation_monitor.db` 一筆彙總（2026-12-22 前在 `data/mlflow/monitor.db`）：市場 `ask-<kind>`、模型版本、狀態、區間寬度與時間，不含座標。`/api/pin-overview` 不監測。這是 M04 擴充暫停期間的例外，2026-12-18 由使用者決定。這些數字只描述服務流量，不是實際準確度。

### P0b 落釘多輪問答

啟用[本機 Qwen PoC](../research/local_qwen_pin_poc.md)時，先執行 `qwen35-server`，再在 P0b 啟動指令加入 `--local-qwen`。落釘問答只呼叫本機服務，村里固定問題依按鈕 ID 處理。服務無法連線會回報失敗。

LangGraph 的 `interpret` 節點經 pydantic-ai 呼叫模型（`app/llm.py` 的 `classify`）。本機 Qwen 走 OpenAI 相容介面，Luna 由 `PiModel` 包住 Pi CLI。回覆不符 schema 時重試一次。本機 Qwen 的回覆若經原句校驗後會改變合併條件，會附上應改的欄位再問一次，之後仍套用同一套校驗。

每輪問答（含失敗）寫入 `data/p0b/chat_traces.sqlite` 的 `turns` 表，包括問題原文、圖釘座標、模型的全部請求與回覆（含重試）、各節點耗時、合併前後條件與 SQL 參數。公開實例也記錄，頁面會告知。檔案只在本機（0600、不進 Git），不自動刪除。服務日誌仍不記問題與座標。查詢範例：`sqlite3 data/p0b/chat_traces.sqlite "SELECT at, status, question FROM turns ORDER BY id DESC LIMIT 20"`。

每輪回答下有 👍／👎（`POST /api/feedback`，同源 JSON），寫入同檔的 `feedback` 表：以 `(thread_id, turn)` 為鍵，每輪一列，後送的覆蓋先送的，只接受 `turns` 已記錄的輪。👍 立即送出；👎 先送出不帶原因的 👎，再展開選填表單：原因代碼多選（`wrong_numbers`、`misunderstood`、`bad_chart`、`wrongly_refused`、`slow`，去重排序存 JSON），自由文字 strip 後最多 500 字。寫入失敗回 503，回饋內容不進服務日誌。查詢範例：`sqlite3 data/p0b/chat_traces.sqlite "SELECT f.at, f.rating, f.reasons, f.comment, t.question, t.answer FROM feedback f JOIN turns t USING (thread_id, turn) ORDER BY f.at DESC LIMIT 20"`。

落釘後可用自然語言連續追問臺灣本島的成屋成交（2026-12-10 起由雙北開放到本島 19 縣市）。模型（預設 Pi，`gpt-6-luna`）每輪只回傳要改的條件，程式合併到 LangGraph 保存的狀態，再執行參數化 DuckDB SQL。座標只來自頁面。對話存在記憶體，服務重啟即清空。對話被清空或超過 500 個被移出後再問，伺服器會發新的對話識別碼，從第 1 輪重來，所以 `(thread_id, turn)` 不會重複。落釘面板自 2026-12-10 起移除查詢表單，一落釘就顯示 1 公里內自 2017 年起的年度平均單價圖（公寓、華廈、住宅大樓，與問答同一份資料，`/api/pin-overview`）。成屋畫實線，官方預售屋簽約紀錄畫虛線，分市場按年計算平均。年份只顯示年，兩個市場各標最新採計月份。缺值斷線。成屋的 95% 信賴區間以成交位置為單位重抽樣。

```sh
# 訓練可解釋回歸（既有檔案不覆寫）
uv run --locked --extra p0b --extra mlflow python -m scripts.hedonic_model --output data/hedonic/model.json
# 訓練單一模型（成屋、預售、租金，需先通過 verify；見 research/single_model.md）
uv run --locked --extra p0b --extra mlflow python -m scripts.tree_model verify --output data/hedonic/VERIFICATION.json
uv run --locked --extra p0b --extra mlflow python -m scripts.tree_model publish --verification data/hedonic/VERIFICATION.json --output data/hedonic/SINGLE.json
# 啟動；不給 --hedonic 時，估價只列相似成交。回歸與樹模型的 JSON 都可以
uv run --locked --extra p0b --extra mlflow python -m app.p0b --hedonic data/hedonic/single-2026-12-22.json
# 用真實模型評測題庫（問題會送到 OpenAI）
uv run --locked --extra p0b python -m evals.text_to_sql.run_eval --output NEW.json
```

- **分析：** 概況、走勢、屋型價差、總價分布、預算涵蓋、與行政區比較、屋齡與單價、新成屋影響、合理價估算。另可問整戶租金概況與合理租金（不含社會住宅、分租和含車位的租約），或查「歷年已申報住宅租約走勢」。已申報住宅租約的口徑涵蓋不同出租型態。預售可查簽約單價走勢，也可問行政區水準的合理價。租金與房價走勢比較、預測與圖釘以外的地點會拒答。
- **範圍：** 附近是圖釘 1 公里（或 500 公尺）內有座標的成交，行政區是圖釘所在區的全部成交，兩者並列。`n<5` 不給中位數，`n<20` 標樣本不足。座標補齊進度因年份而異，附近筆數不稱為成交量。
- **Analysis Evidence：** 每個答案可展開 SQL 與參數、空間範圍、資料來源、套用條件（本輪修改／指定／沿用／預設）、樣本數、資料新鮮度、模型版本與執行軌跡。 定位覆蓋率及其分子只供維運。問答日誌記錄行政區樣本數和覆蓋率，回答、證據面板及 API 回應省略該指標及其分子。
- **歷史季包：** 2017–2022 使用 `scripts.backfill_lvr_sales --start 106S1 --end 111S4 --main-only` 補齊買賣主表，原始 ZIP 保留。再用 `scripts.prepare_lvr_history` 產生三市場清單 `data/parquet/moi_lvr/p0b_history.json`，由 `scripts.build_silver` 讀取。清單、原始 ZIP 與 Parquet 留在本機。舊租賃缺少出租型態時只進入已申報住宅租約趨勢。歷史定位只讀已存在且經現行界線核對的門牌點。
- **評測：** 見 [題庫結果](../evals/text_to_sql/RESULTS.md)。

### P0b 落釘問答圖表（M02，⑥–⑧）

落釘問答解析器將問題解析為 `Patch.chart`，LangGraph 合併對話條件並執行 `create_chart`。模型只提供結構化參數。後端驗證欄位、單位與資料層級，再以參數化 DuckDB 查詢產生圖、表和回答。伺服器只在問答日誌記錄圖表內容摘要 `chart_revision`、對話識別碼雜湊、輪次、圖種和範圍，省略問題原文、座標與回應。摘要無法單獨還原歷史快照。村里查詢維持原有功能。

| 圖形 | 提問範例 | 解讀 |
|---|---|---|
| 折線 | 畫這附近近五年的單價走勢。改成每季，與所在行政區比較。 | 預設期間從 2017 年起，按年。期間在 36 個月以內，或使用者指定每季時，才按季。直接聚合期內成交，標出查詢窗口未涵蓋的完整期間。缺值斷線。 |
| 長條 | 畫各屋型平均坪數的長條圖。 | 依類別或時間統計筆數、平均、中位數、P25 或 P75。附近與行政區比較只用有座標的成交，兩組可能重疊。 |
| 直方 | 畫總價直方圖，每 500 萬一組。改成占比。 | 左閉右開，最多 200 組。公式與租金須指定組距。 |
| 散點 | 用坪數和總價畫散點圖，依屋型分色。把 Y 軸換成總價除以坪數。 | 單筆成交依固定雜湊最多取 300 點，另列有效總筆數；公開站改畫分組中位數（見 P2-P）。 |

欄位限同一層級。單筆可使用屋齡、坪數、房數、總價與單價，租賃換成每月租金。公式允許數字、欄位、括號與四則運算，最多 80 字元、40 個符號、4 層括號。加減須同單位。常數不代表換算單位。分母為零時排除該筆並顯示缺值數。無效請求不畫圖，保留先前有效條件。

**圖釘周圍的散點圖**可問「畫這附近各小區域的年化漲幅和毛租金報酬率」。四種自訂圖預設看圖釘 1 公里，也可追問「縮小到 500 公尺」。單筆成交散點一筆一點。使用年化漲幅、毛租金報酬率或期末每坪月租時，先篩選圓內已定位的成交和租約，再以 EPSG:3826 固定的 500 公尺方格分組。方位相對於圖釘所在格，方格可能跨行政區，並非建案或社區界線。沒有合格方格時列出有資料但未納入的原因，保留圖釘範圍。

**跨區散點圖**可問「畫本縣市和相鄰縣市各行政區的房價年化漲幅與毛租金報酬率，依縣市分色」，再追問「擴大到全臺本島」。可選所在縣市、所在及相鄰縣市（共用一段邊界，僅點接觸不算）、本島 19 縣市。新竹市和嘉義市以全市計。直接依行政區分組，無須成交座標。

- 方格與各行政區共用查詢期間內最早的完整買賣年度和最近的完整買賣、租賃年度。完整指四個季包齊備且年度已結束，期末租賃須能辨認出租型態與租賃住宅服務。季包齊備仍可能有登錄落差。
- 上例 X 軸用成屋每坪單價中位數計算年化漲幅，公式為 `((期末 / 期初) ** (1 / 年數) - 1) × 100%`。Y 軸取期末年度每坪月租中位數乘 12，除以同年每坪售價中位數，先統一金額單位。可交換軸或改用期末單價、每坪月租與同層級公式。
- 期初買賣、期末買賣、期末租賃各需 20 筆。未達門檻列出原因。租售樣本可能不同，這是區域粗估，不代表個案淨收益或未來漲跌。

**驗收範圍**涵蓋合成資料、固定解析的 Chrome 落釘操作與一則真實 Pi 跨區問題解析。未跑整份外部模型題庫。

**原始碼閱讀入口（2026-12-09 查閱）**

- `eosphoros-ai/DB-GPT` 的 `packages/dbgpt-core/src/dbgpt/agent/expand/actions/chart_action.py`。追查 SQL、圖表類型與結果如何連結。
- `dataease/SQLBot` 的 `backend/apps/chat/task/llm.py`。追查查詢執行、結果保存和圖表串流。
- `Canner/WrenAI` 的 `docs/core/reference/architecture.md`。研究語意層如何定義指標及規劃 SQL。

## P2a：dbt Silver（①–③、⑥；M01；P1–P4 的資料可信度，H2）✅（2026-12-18）

把 `load_book`、`read_points` 與 Python Silver 邏輯搬進 dbt；app 只讀 Silver build。暖身已完成：移除 P0a（2026-12-16）。

**摘要：**
- **建置：** `uv run --locked python -m scripts.build_silver` 寫入 `data/warehouse/silver/<build_id>/`：`inputs.parquet`、MOA 匯出、`history_links.parquet`，以及 Parquet 的 dbt marts（`fct_deals`、`fct_deal_members`、`fct_deal_exclusions`、`fct_deals_uncleaned`、`fct_deal_members_uncleaned`、`fct_located_deals`、`fct_points`、`dq_release_summary`）。`manifest.json` 記輸入與匯出檔的 SHA-256、dbt 版本、測試結果與 `points_checked_epoch`。
- **發布：** `CURRENT` 只在 dbt build（含 data tests）通過後移動；`--as-of` 與 `--profile training` 不移動。保留最新 7 個通過的 build 加 `CURRENT` 指向的 build，失敗的 build 3 天後清除。app 載入 `CURRENT` 一次，變更時重新載入。`revision` 為 build ID（`/api/overview`、`/api/scope`、`/api/chat`、`/api/deals`、`/api/pin-overview`、`/api/ask`）。
- **同一套規則：** 成屋、預售、租賃共用 `deal_candidates` macro（`dbt/macros/silver_candidates.sql`），只有 `silver_market` 參數不同。
- **Profiles：** `app` 含 pinned releases、2017–2022 歷史、預售登記，以及已核對與已申報的租約；`training` 含 pinned releases、同一份預售登記，只含已核對的租約。訓練改讀 app 的預售登記（2026-12-18 決定），`tree_model` 不再讀原始 ZIP 的預售合約。
- **MOA 快照：** 一次唯讀讀取（`read_snapshot`）匯出為 Parquet，SHA-256 記於 manifest。不每日複製 1.2 GB 的 SQLite，也不用 DuckDB sqlite extension。
- **歷史門牌：** `classify`／`location_key` 留在 Python，寫入 `history_links.parquet`，dbt 只做 join。已發布的 `main.parquet` 不改寫。
- **precision：** `fct_located_deals.precision` 在 5 個以上不同地址位置共用同一點時為 `road_center`，否則為 `building`；`provider` 為 `moa`。
- **分區（2026-12-21）：** `fct_deals` 加 `urban_zone`、`rural_zone`、`land_use`（申報原文）與 `zone_group`（粗分類），`dq_release_summary` 加 `zoned`。app 尚未使用。填寫率與限制見 [`research/context-sources.md`](../research/context-sources.md)。
- **地圖與村里面板：** 讀 `fct_located_deals`（2022–2026 成屋、落在具名村里）。村里由地理編碼快取取得，無快取的點在每次建置時對多邊形測試一次。村里中位數改為萬元／坪，清理與問答相同，數字因此與舊的元／m² 面板不同。
- **移除：** 雙北落釘調查、`TransactionCohort`、`scripts/p0b_data.py build`、`app/live.py`、`load_book`、`read_points`、`matched_history_points` 與 Python Silver 列函式。`app.p0b --history` 只為相容舊啟動指令而保留，內容忽略。
- **公開實例：** 2026-12-18 以新程式重啟，改在 bwrap 白名單沙箱內執行：程式與 Silver build 唯讀，只有 `data/p0b` 與 `data/mlflow`（`/api/ask` 估價監測）可寫。公開與私人實例可同時執行：併行落釘概覽 p50 皆 0.091 秒，各約 1.0 GiB。
- **地理編碼佇列：** `scripts.geocode_moa_locations --prioritize` 改排 `CURRENT` build 的成屋成交。執行中的地理編碼服務未變更或重啟。
- **研究腳本：** `research/national_resale_data.py` 未改，它有自己的清理函式，從未引用已刪除的 Python 路徑。
- **每日 build：** `systemd/house-pricing-silver-build.service` 與 `.timer`（03:30 Asia/Taipei）以 symlink 安裝並啟用（2026-12-18）；手動執行一次成功，服務實例不需重啟即換到新 build。
- **訓練檢查：** `tree_model verify` 於新路徑通過，三類都維持開放。同日（2026-12-18）以舊程式重跑作對照：成屋 MAPE 舊程式 15.9%（測試 24,855 筆）、新路徑 16.0%（24,456 筆）；預售 13.6% → 13.3%（47,320 → 49,855 筆，改用預售登記多出的合約）；租金 14.8% → 14.8%。涵蓋率都在帶內。與 2026-12-14 驗證的 13.8%（18,320 筆）相比的上升，來自 4 天內新定位的測試成交（舊程式同日也是 15.9%），不是資料路徑改變。上線模型仍是 `single-2026-12-14.json`。

**驗收結果：**
- **對等：** 刪除前，19 縣市真實資料與 Python 成交簿逐列比對：1,501,005 筆成交、1,501,025 列成員、133,627 筆排除，零差異（含浮點數）。合併三個市場的 macro 後，新的真實 build 與前一版逐列相同（成交、成員、排除與未清理 marts）。合成 fixture 的 Python 輸出凍結於 `tests/data/silver_golden.json`。
- **DQ 摘要：** `dq_release_summary` 含逐年覆蓋，例如成屋 2023 年 42,335／71,857（58.9%）。
- **真實 build：** 66 秒，dbt 峰值 RSS 3.2 GiB（DuckDB `memory_limit` 3GB），60／60 個 dbt 節點通過。定位成交 301,897 筆（佇列 196,314、歷史 105,583）。
- **服務記憶體與速度**（實測）：

  | | 舊 :8000 | 新 build，:8001 |
  |---|---|---|
  | 常駐記憶體 | 3.44 GiB | 0.92 GiB（啟動後）；換 build 9 次後 1.03–1.13 GiB，未持續上升 |
  | 峰值 | 6.26 GiB | 1.07 GiB；換 build 時 1.26 GiB（新舊 build 短暫並存） |
  | `/api/pin-overview` p50 | 2.26 s | 0.066 s |
  | `/api/pin-overview` p95 | 44 s（當日重建時） | 0.172 s |
  | `/api/overview` | 9.7 s，28.2 MiB | 0.01 s，13.3 MiB |

- **記憶體目標**（常駐 ≤ 1.0 GiB、峰值 ≤ 1.5 GiB）：啟動後兩項皆達成；每日換 build 後常駐約高出 0.1 GiB，使用者同意以此上線（2026-12-18）。達成的方法：服務端的 `located_deals` 直接用 `fct_located_deals` 的點（不再每次 join 150 萬筆成員），服務端不載入 `fct_deal_members`。多日運行是否上升尚未觀察。
- **測試：** 刪除 Python Silver 路徑後全套 551 項通過（含 CI 同款的 dbt build 與 data tests）。每次建置產生 lineage 頁面 `dbt-target/index.html`（測試檢查），開啟方式見 README。

## P2-R：事件研究先導（與 P2-P、P2b 平行；⑤；M06；P4，H3）

**狀態：** 已完成，未通過（2026-12-22）。9 件中只有 2 件走勢平行，P3 不加展望欄；見[研究文件](../research/event_study_pilot.md)。

回答前瞻展望的關鍵問題：宣布之後，受影響區是否仍跑贏同縣市其他區？只產研究文件，不碰 app。

- 人工事件表 5–10 件，2020 年後宣布（新廠、科學園區、捷運新線），每件附宣布日與來源。
- 用現有 Parquet 以 DuckDB 算行政區季度單價；受影響區對同縣市其他區，看宣布前 8 季到後 12 季。
- 門檻在執行前寫入研究文件：宣布前兩組走勢平行；多數事件宣布後有持續的超額漲幅。

**驗收：** `research/event_study_pilot.md` 附事件表、樣本數、時間窗與結論；未通過也記錄（原則 6）。宣布前資料不足而需補 2012–2016 季包時，先徵求使用者同意再下載。

## P2-P：公開站彙總化（⑥、⑧；M02；P1、P4，H1）

- 地圖：伺服器算好 500 公尺方格的筆數與中位數，n ≥ 5 的方格才送出。
- 公開站關閉 `/api/deals`。
- 問答散點圖在公開站不畫單筆成交，改畫分組中位數，每組 n ≥ 5。

**狀態：** 程式完成，待合併與重啟公開站（2026-12-22）。開關是 `--public-origin`：`SilverMap` 與 `LiveAnalysis` 都帶 `public=True`，接到私人地圖時拒絕啟動。遮蔽都在伺服器做：

| 出口 | 公開站 |
|---|---|
| 地圖 | 500 公尺方格，近 36 個月，n ≥ 5；3,463 格保留 113,582 筆中的 109,365 筆（96.3%，build 2026-12-22） |
| 落釘概覽 | 年度筆數照實顯示，n < 5 的年不給平均；不送最低–最高色帶（兩端各是單筆成交價）；點位改 500 公尺格、n ≥ 5 |
| 直方圖 | 1–4 筆的組顯示「少於 5 筆」；只有一組時，次小的一組也不顯示；組距窄到過半成交落在這種組時，請使用者加大組距 |
| 散點、屋齡與單價 | 依 x 排序的等量分組中位數，每色最多 20 點 |
| 預算曲線 | n ≥ 20 才畫，兩端與相鄰點之間至少隔 5 筆 |
| 新成屋拆解 | 任一期，或任一期的新成屋或舊屋不到 5 筆時不拆解 |

已知殘餘風險：反覆移動圖釘或改條件再相減，仍可能推算少數成交；要擋需限制圖釘精度或查詢次數。

**驗收：** 測試斷言公開實例的所有回應不含逐筆成交與逐筆座標，每個統計值 n ≥ 5（原則 8）；私人實例功能不變。

## P2b：路段＋地標問答（③、⑥–⑧；M02、M05 例外；P1、P4，H1、H2）

- dbt `dim_road_segments`：鍵為縣市＋行政區＋路名＋段，取自門牌字串（區間門牌也能落到路段）。
- 核心指標 mart（[North Star §1](north-star.md#1-終極目標)）的棟、路段、行政區版本，附 `n` 與層級。
- 路名搜尋 API 與 UI，路段與行政區並列；落釘面板加「所在路段」。
- 落釘問答認得地標與路名（M05 暫停的例外）：模型只認出名稱，程式查本機地標表（現有車站與交流道、OSM 地標、少量附來源的俗稱）取得座標，自動落釘並回答，寫明地點與行政區。同名多處列選項，查不到就說找不到。不另做地標搜尋介面。

**驗收：** 路段 regex 在 10 年門牌上的命中率有實測；沒有座標的成交也算進路段統計；樣本不足時沿 棟 → 路段 → 行政區 退回並標示層級（原則 2）；公開實例的棟統計符合原則 8。楊梅交流道、新竹高鐵站、101、中正紀念堂、新竹巨蛋、高雄世運、台中歌劇院、嘉義噴水圓環都落在正確位置，座標一律來自地標表（原則 4）。

## P2c：收尾（⑥、⑧；M02；P1–P4，H1）

- 時間篩選 UI。
- 選里面板換成路段；刪除 `/api/villages`、`/api/scope` 與村里固定問答 `/api/chat`。

**驗收：** M02 驗收條件全數通過。

## P2d：白話解讀＋validator（⑦–⑨；M05；P1，H1）

- 有查到結果的落釘問答，在模板答案後加一小段 LLM 解讀。模板不變；拒答與澄清仍只用模板。
- 解讀由本機 Qwen 寫，公開與私人實例相同，查詢結果不送雲端模型。模型只收到彙總結果：數值、單位、期間、範圍、`n`、漲跌方向。不含座標、門牌與逐筆成交。
- Validator 用程式核對解讀。沒通過就重寫一次，再不過只顯示模板答案。
- `LLMJudge` 只用於離線評測，評因果／預測語氣與是否答到問題。

**驗收：**
- 改錯數字、單位、期間、範圍、漲跌方向，或拿掉 `n`，全部擋下；正確的解讀不誤擋。
- 在題庫上報告退回率與增加的延遲。
- 使用者盲選「只有模板」與「模板加解讀」，題數與門檻在執行前寫定。沒有比較好，就記錄為不採用（原則 6）。
- Judge 先與人工標註比對，達到事先寫定的一致率才可當 CI 門檻。

## P3：區域篩選＋前瞻展望（⑥–⑧；M05；P4，H1、H3）

- 不需落釘的條件篩選入口：LLM 把問題轉成篩選規格（指標、門檻、範圍、排序），工具計算排名。
- 排名只用歷史指標：設最低 `n`；以同棟重複交易或特徵調整指數處理組成偏誤；標示均值回歸；回答附「歷史表現，不代表未來」。
- P2-R 通過時，加入「事件驅動的相對展望」欄與事件圖層（附日期與來源）。

**驗收：** 篩選規格到排名的每個數字都對得回 mart；`n` 不足的區域不上榜；P2-R 未通過時不出現展望欄。

## 之後：M04 捷運距離特徵（④、⑤；M04；P1、P2，H3）

- 捷運站點與通車史（Tier 1）做成 dbt 第一張 Gold point-in-time 特徵表：估價日只用已通車的站。來源為 seed `rail_stations`、`rail_segments`；要篩 `system`，不混入臺鐵與高鐵。
- Ablation：時間、空間區塊、時空留出的 MAPE；空間區塊改善最關鍵。未改善就記錄為不採用。
