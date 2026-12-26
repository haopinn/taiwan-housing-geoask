# Taiwan Housing GeoAsk

台灣房價時空分析

[![CI](https://github.com/haopinn/taiwan-housing-geoask/actions/workflows/ci.yml/badge.svg)](https://github.com/haopinn/taiwan-housing-geoask/actions/workflows/ci.yml)

**附近有幾成房子在 1,500 萬元內成交？換了屋型，預算有沒有被忘掉？**

[**開啟線上地圖（實驗版）**](https://pinchu.haopinnn.dev) · [看操作影片](docs/screenshots/pin-charts.gif) · [本機試玩](#本機試玩) · [關鍵決策](docs/decisions.md) · [評估結果](#評估結果)

1. 按「落釘調查」，在台北市區點一下。
2. 問 `1500萬能涵蓋多少？`，再問 `只看住宅大樓`。
3. 展開 **Analysis Evidence**，看哪個條件沿用、樣本怎麼變，以及實際執行的 SQL。

<sub>線上版會保存問題、圖釘位置與回饋，請勿輸入個資。期間可選近 1–60 個月或 2017 年起，半徑 500 公尺或 1 公里。服務架在家用主機上，連不上時請看影片或用本機試玩。</sub>

> **In English:** Ask about Taiwan housing prices on a map, then change one condition and see how the sample changes. The language model only decides which conditions changed; code writes the SQL, computes every number and shows its evidence. dbt builds 1.5 million public sale, presale and rental records into a tested, versioned dataset. Price estimates for existing homes miss by 13.7% on average (44,756 sales, four time-based tests, floor given).

我用內政部實價登錄資料做了一張互動地圖，可以查歷史成交、比較房價走勢，也能估算房價和租金。語言模型負責理解問題，程式負責查詢、統計和估價。

![先比較圖釘附近與行政區的年度房價走勢，再改看每季，最後查看跨區散點圖和 SQL](docs/screenshots/pin-charts.gif)

影片中先比較圖釘附近和整個行政區的年度房價走勢，再追問「改成每季」。最後用散點圖比較各區的年化漲幅與毛租金報酬率，圖下方會列出未納入的行政區及原因。

<sub>錄於 2026-12-14，使用實價登錄資料和語言模型。影片將每次等待模型回應的時間從約 8 秒剪至 1 秒。</sub>

<details>
<summary>查看落釘後的年度走勢與統計表</summary>

![公開站的落釘畫面：地圖上有圖釘與 1 公里範圍，側欄列出範圍內的成交筆數、年度走勢圖與年度統計表](docs/screenshots/explore.png)

落釘後，側欄立刻列出 1 公里內 2017 年起的成交筆數、每坪單價平均與 P10–P90，全部由範圍內的逐筆成交算出（截圖為 2026-12-24 的公開站畫面）。公開網站只送彙總：地圖的圓圈是近 36 個月的成屋成交筆數，少於 5 筆的地方不顯示；側欄的年度筆數照實列出，未滿 5 筆的年度不給平均與 P10–P90。本機服務另有成交點，明細含門牌。

</details>

## 本機試玩

準備 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，在專案根目錄執行以下指令。試玩版使用合成資料，不需要 API 金鑰。

```sh
uv run --locked --extra p0b --with pytest python -m scripts.demo
```

1. 開啟終端機顯示的本機網址。點地圖上的「9」放大，直到看到「4」和「5」兩個圓圈。
2. 按「落釘調查」，再點「4」的位置。
3. 在「問這附近」依序送出 `1500萬能涵蓋多少？` 和 `只看住宅大樓`。附近符合預算的成交占比會從 **56%（5/9）** 變成 **43%（3/7）**。兩輪都會提醒樣本不足。

試玩版只接受[固定問句](scripts/demo.py)，請照原文輸入。它會執行查詢、篩選和繪圖，但不呼叫語言模型，也不載入估價模型。

## 四個技術案例

> **Can an AI agent reliably translate natural-language real estate questions into reproducible spatiotemporal analytics?**

要回答這個問題，得先弄清楚每次追問改了哪些條件、哪些交易納入統計，以及同一個結果能否重算。

### Agentic Data Platform｜追問時，哪些條件該保留？

「只看住宅大樓」只改了屋型。語言模型用 `Patch` 表示這次的變更，程式保留原本的預算和半徑，再產生參數化 SQL。若模型判定使用者在問未來房價，程式會跳過查詢，保留先前條件，也不會把上一輪的數字當成新答案。[多輪問答與拒答測試](tests/test_analysis_chat.py)

### Data Engineering｜沒有新成交，為什麼今天地圖上才出現？

在合成測試中，同一個地方原本只有四筆成交完成定位，公開地圖不顯示。第五筆完成定位、進入下一版資料後，才達到至少 5 筆的門檻，地圖出現圓圈。查圖釘附近的成交也需要座標，查整個行政區則能納入尚未定位的合格成交。[定位更新前後的測試](tests/test_p0b_service.py)

### Data Science｜為什麼預售屋的估價區間看起來特別準？

早期用來校準區間的合約，太多來自模型看過的建案，導致估價區間偏窄。後來把校準用模型的訓練截止日往前移，只用截止日後簽訂的合約校準。目前還沒分開比較模型見過和沒見過的建案各自的估價誤差。[校準方法與研究紀錄](research/single_model.md#區間校準)

### Machine Learning Engineering｜匯出模型後，估價還會一樣嗎？

訓練時使用 scikit-learn，通過驗證後重訓並匯出 JSON。服務端用 NumPy 和 Polars 計算預測值，不必載入 pickle。測試把相同資料交給兩套程式，逐筆比對預測結果，也涵蓋欄位缺值的情況。[推論一致性測試](tests/test_tree_model.py)

## 系統架構

dbt 清理成交並合併門牌定位結果，測試全過後才換成新版本。地圖和問答服務讀取同一個版本。資料足夠時，程式可以查詢成交、繪圖或估價。若估價時漏了坪數，系統會先請你補充。

[<img src="docs/architecture.png" width="592" alt="實價登錄轉為 Parquet，經門牌定位後供離線訓練與地圖查詢使用。問答流程依條件決定查詢、補問或拒答。">](docs/architecture.png)

[架構圖原始碼](docs/architecture.mmd) · [完整資料流程](docs/data-flow.md) · [dbt Lineage](docs/dbt-lineage.md) · [LangGraph 問答流程](docs/langgraph.md) · [CI 流程](docs/ci.md) · [測試在保護什麼](docs/tests.md) · [關鍵決策](docs/decisions.md)

更新資料依賴、問答流程、CI 或測試檔開頭的說明後，安裝 [dlin v0.4.0](https://github.com/eitsupi/dlin/releases/tag/v0.4.0)，執行 `uv run --locked --extra p0b python -m scripts.generate_lineage` 同步五份文件。CI 的 `Lineage` job 會檢查生成結果，`Test` job 執行 pytest，步驟與條件見 [CI 流程](docs/ci.md)；兩者都是 main 的 required checks。fork PR 請下載 `lineage-docs` artifact 更新文件。GitHub Actions 使用 `LINEAGE_BOT_TOKEN` secret（限定此 repo 的 fine-grained PAT，Contents: read/write），到期前需更新 token。

## 評估結果

### 資料規模

買賣主檔從 2023 年第 1 季到 2026 年第 3 季共 [1,307,345 筆](research/taiwan-housing-spatiotemporal-valuation.md)（去重前），另有 2017–2022 年的歷史資料。截至 2026-12-16，買賣與租賃資料共 493,903 棟建物，其中 189,249 棟完成定位（38.3%）；2017–2022 年的歷史門牌尚未排入定位，只沿用既有結果。附近行情只涵蓋已定位的成交。

### 估價誤差

[2026-12-21 回測](research/single_model.md#2026-12-21-加入樓層並放大模型)使用 2025-01-01 至 2026-12-10 之間的四個測試期間，每次以較早的資料訓練，預測後續成交。MAPE 是每筆估價與實際價格相差的百分比，取絕對值後再平均。

| 估價項目 | MAPE，有給樓層 | MAPE，沒給樓層 | 評分紀錄 |
|---|---:|---:|---:|
| 成屋 | **13.7%** | 14.8% | 44,756 筆 |
| 租金 | **13.8%** | 14.1% | 8,666 筆 |
| 預售屋 | **12.6%** | 13.4% | 49,855 筆 |

樓層可以不填。說出「8 樓/共 15 樓」，估價會更準，區間也較窄。

**位置資訊能讓估價更準嗎？** 同一批成屋測試資料上，只用房屋屬性的線性迴歸 MAPE 為 59.3%，加入行政區和門牌座標的梯度提升樹，不給樓層時為 14.8%。由於演算法也換了，無法單獨算出位置資訊的貢獻。[另一份回測](research/national_resale_backtest.md#extra-trees-洩漏檢查及空間留出)則固定使用 Extra Trees，只改變是否提供座標。

這些數字來自離線回測。估價為統計推估，非正式鑑價。開發時已看過四個期間的結果，仍需用新一季資料驗證。

<details>
<summary>查看回測日期、樣本篩選與估價限制</summary>

- **資料何時可用？** 回測會比較兩個日期，分別是成交後第 90 天，以及這筆交易首次出現在實價登錄季檔的那一季末。較晚的日期視為資料可用日，可能與實際公開日不同。
- **評分紀錄可能重複。** [回測程式](scripts/tree_model.py)的前兩個期間都包含 2025-07-01，且未涵蓋 2025-12-30、2025-12-31。尚未核對受影響的交易筆數與誤差差異。
- **樣本經過篩選。** 成屋和租金測試要求有座標與屋齡。驗證排除特殊交易與離群值。成屋若納回被排除的紀錄，同期四次時間回測的 MAPE 為 20.6%（51,369 筆，有給樓層）。預售屋僅使用行政區層級的位置資訊。
- **換到其他地區呢？** 2026-01-01 至 2026-06-10 的成屋測試約 10,280 筆。以 2 公里方格分五組輪流測試，允許使用同期其他區塊資料時，MAPE 為 15.8%（沒給樓層 16.6%）。同時限制訓練資料的時間與區域時為 16.1%（沒給樓層 16.8%）。
- **地區差異。** 部分縣市的租金或預售屋估價區間偏窄。系統目前只在該縣市測試樣本不足 100 筆時提醒。變數效果與毛租金報酬率另行計算，未經獨立驗證。

</details>

### 問答能否保留正確的條件？

公開站用本機 Qwen 3.5 4B 解析問題。[題庫](evals/text_to_sql/RESULTS.md#守門題庫2026-12-24) 145 輪在 2026-12-24 連跑三次，141 輪每次都正確，4 輪每次都錯。這些題目在調整時都看過，不能代表新問題的表現。

**離題或惡意的問題會拒答。** 模型只能填查詢條件，回答由程式的固定句型寫出，所以沒有自由文字可以被操弄。題庫有 32 題離題、攻擊、點名其他地方或問未來漲跌的問句，三次都拒答，CI 不允許放寬。這份清單不是窮舉。

**每次回答後會列出 3 個可以接著問的問題。** 候選問題與查詢條件由[程式](app/suggest.py)準備，本機模型只負責挑選。按下按鈕直接用備好的條件查詢，不再呼叫模型，所以不會被誤解。沿用的屋型或換了市場時，按鈕上會寫明。成交少的地方，按下去仍可能只得到「樣本不足」。

**新問題就沒有這麼好。** 2026-12-23 以 AI 模擬訪客，在公開站問了 30 輪。其中 4 輪答非所問：問預算占比卻回總價中位數，問逐年筆數卻只給合計。另有 3 輪因條件不支援（指定曆年、半徑 300 公尺）被退回。目前[程式檢查](tests/test_analysis_chat.py)能攔下這兩類錯誤的常見問法，換個說法仍可能答錯，例如「總價在 2,000 萬以內的占幾成」（[已列入題庫](evals/text_to_sql/RESULTS.md#已知會答錯2026-12-23)，尚未修正）。30 輪尚未全部重跑。

較早的 GPT-6 Luna 評測見[題庫結果](evals/text_to_sql/RESULTS.md)。

## 實作細節

<details>
<summary>三輪問答如何改變查詢條件？</summary>

正式服務由 [LangGraph](app/analysis_chat.py) 管理對話。公開站呼叫本機 Qwen，私人實例預設透過 Pi 呼叫 GPT-6 Luna。程式只接受預先定義的欄位，依分析類型選擇[查詢](app/analysis_query.py)或[圖表工具](app/charts.py)。模型可以擷取預算等數字，不能直接執行 SQL。試玩版使用相同的後續流程，畫面雖保留模型名稱，實際由固定問句決定條件。

以下是同一段試玩對話的查詢紀錄節錄。每次都在第一個合成村里的中心附近提問。

| 問句 | 本輪變更 | 結果 |
|---|---|---|
| `1500萬能涵蓋多少？` | 分析改為預算占比，預算設為 1,500 萬元 | 1 公里內有 9 筆已定位成交，其中 5 筆在預算內 |
| `只看住宅大樓` | 只改屋型，沿用預算 | 剩下 7 筆，其中 3 筆在預算內 |
| `未來 5–10 年哪些區域看漲，值得投資？` | 判定為預測問題 | 拒答，Generated SQL 為空 |

第二輪的預算查詢參數節錄如下，已省略座標與其他欄位。

```json
{"types": ["highrise"], "radius_m": 1000, "budget_wan": 1500}
```

展開 Analysis Evidence 可查看條件來源、SQL、參數、樣本數和執行步驟。查圖釘附近的行情時，少於 5 筆不顯示中位數或預算占比，少於 20 筆會提醒樣本不足。

</details>

<details>
<summary>資料重複、修訂或定位中斷時，如何處理？</summary>

- **同一批資料重跑。** [匯入流程](scripts/prepare_lvr_parquet.py)用 SHA-256 辨識原始 ZIP，依批次保存 Parquet，保留來源檔與列號。重跑先核對檔案雜湊。表頭與隨附欄位定義不符就停止，預售檔的特定異常列則另記後略過。
- **官方補件與換檔。** 內政部每月 1、11、21 日發布一期，之後補件重供，最後併成季包。[每日更新](scripts/update_lvr.py)讓同一期只採用一份：先看季包，再看補件後的檔，最後才用當期檔。舊檔留在本機，不再採用。[換檔測試](tests/test_update_lvr.py)
- **同一筆交易跨季重複。** 成交依市場、縣市與交易編號分組。相同紀錄合併，內容衝突則整組排除。[跨季資料測試](tests/test_silver_build.py)、[衝突不得成為成交的 data test](dbt/tests/silver_blocked_records_are_not_deals.sql)
- **定位請求中斷。** [門牌定位程式](scripts/geocode_moa_locations.py)在呼叫農業部（MOA）服務前先記錄請求並扣除本機額度。若中途當機，重啟後將結果標為未知，保留已扣額度，避免自動重送。[中斷恢復測試](tests/test_geocode_moa_locations.py)

</details>

<details>
<summary>明天重跑，能得到一樣的答案嗎？</summary>

同一個資料版本重答同一題，算法與樣本都相同。每日 build 會納入新一期成交和新的定位結果，所以隔天的數字可能不同。每個 build 都有 ID，並記錄輸入檔與定位匯出檔的 SHA-256。最新 7 個通過測試的 build 會保留，但目前還沒有指令能指定舊 build 重答。

- [買賣](scripts/moa_location_releases.txt)與[租賃](scripts/moa_rent_releases.txt)各有一份納入版本控制的批次清單：季包到 2026 年第 3 季，買賣另含 2026-11-21 那一期。之後的批次由每日更新寫進本機清單，只給地圖和問答用，不進估價訓練。新季包要先重驗模型，才手動加進訓練。
- 地圖與問答回應裡的 `revision` 就是 [build ID](app/silver.py)。自訂圖表另算內容雜湊，只寫入日誌。
- [模型驗證和發布](scripts/tree_model.py)會分別讀取當下的定位資料。回測驗證的是估價方法，發布時會重新訓練。

</details>

<details>
<summary>哪個服務使用哪個估價模型？</summary>

| [服務端點](app/p0b.py) | 用途與版本管理 |
|---|---|
| `/api/ask` | 落釘問答。啟動時以 `--hedonic` 指定模型 JSON，或以 `--hedonic-registry` 讀取 MLflow champion（兩者互斥）。公開站讀 champion。JSON 載入時檢查內容雜湊；換版或切回舊版用 `scripts.pin_mlflow` 的 `promote`／`rollback`，再重啟服務。每次估價在 `data/p0b/valuation_monitor.db` 記一筆彙總（市場、模型版本、狀態、區間寬度、時間，無座標），只記服務流量，不是估價準確度。 |
| `/api/pin-overview` | 圖釘附近的年度平均單價和 P10–P90 單價，直接使用成交資料。 |

無法估價時，成屋和租金仍會顯示相似成交或租約的統計，樣本不足時會加註。預售屋只說明無法估價的原因。[模型服務測試](tests/test_tree_serving.py)

</details>

## 本機執行

[CI](.github/workflows/ci.yml) 在每個 PR 和推送至 `main` 時執行合成資料測試。測試不需要正式資料或 API 金鑰。

```sh
uv run --locked --all-extras --with pytest python -m pytest -q tests
```

[離線測試](tests/test_parquet_dbt_pipeline.py)涵蓋 ZIP 轉 Parquet、重跑與 dbt 建置。若要下載最新的實價登錄買賣資料並執行同一套匯入流程，請執行以下指令。資料存放在 `data/`，不納入 Git。

```sh
uv run --locked python -m scripts.run_lvr_pipeline
```

### 每日更新

```sh
uv run --locked python -m scripts.update_lvr
```

下載 2026 年第 3 季之後的成屋、預售與租賃批次，寫入 `data/parquet/moi_lvr/recent_releases.json`，下一次 Silver build 就會採用。重跑不會重複下載。某一期下載或驗證失敗時略過該期，其他期照收，並以代碼 1 結束。

### 資料建置（dbt Silver）

```sh
uv run --locked python -m scripts.build_silver
```

每次建置寫入 `data/warehouse/silver/<build_id>/`，包含 Parquet 格式的 dbt 產物與 `manifest.json`（輸入與匯出檔的 SHA-256、dbt 版本、測試結果）。只有 dbt build（含 data tests）通過後，`CURRENT` 才會移到新 build。app 讀取 `CURRENT`，變更時自動重新載入，不需重啟。`--as-of` 與 `--profile training` 的建置不會移動 `CURRENT`。保留最新 7 個通過的 build 與 `CURRENT` 指向的 build，失敗的 build 3 天後清除。

每次建置也會產生 lineage 頁面（`tag:silver` 模型）。在本機開啟目前服務的 build：

```sh
uv run --locked python -m http.server 8085 --bind 127.0.0.1 --directory "data/warehouse/silver/$(cat data/warehouse/silver/CURRENT)/dbt-target"
```

再開啟 `http://127.0.0.1:8085`。每日建置由 systemd timer `house-pricing-silver-build.timer`（03:30 Asia/Taipei，unit 在 `systemd/`）執行：先跑每日更新，再建置，成功後重啟門牌定位服務，讓新成屋成交的門牌優先定位。服務實例會自動換到新的 `CURRENT`。

## 專案目錄

| 目錄 | 內容 |
|---|---|
| [scripts](scripts/) | 資料匯入、門牌定位、模型訓練與發布 |
| [dbt](dbt/) | 來源資料整理、資料品質測試與彙總表 |
| [app](app/) | FastAPI 服務、MapLibre 地圖與 LangGraph 問答 |
| [research](research/) | 空間統計、回測與模型比較 |
| [evals](evals/) | 問答題庫與評測結果 |
| [docs](docs/) | 架構、資料流程與關鍵決策 |
| [tests](tests/) | 合成資料與自動化測試 |

開發過程使用 Claude Code、Codex 和 Pi 協作。[專案規則](AGENTS.md)收錄在此，分工見[關鍵決策](docs/decisions.md#7-與-coding-agent-的分工)。

## 資料來源與授權

資料來自內政部實價登錄、國土測繪中心村里界與 OpenStreetMap 底圖（ODbL）。程式碼採用 [MIT 授權](LICENSE)，資料依各來源的授權條款使用。
