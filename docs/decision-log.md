# 決策紀錄

本檔保存全部決策，依日期由舊到新，只增不改（修正壞連結除外）。目前仍有效的決策摘要在 [North Star §8](north-star.md#8-有效決策與-backlog)。新增決策時，在本檔加一行，並更新 north-star §8 的摘要。

| 日期 | 決策 |
|---|---|
| 2026-11-24 | 行政區尺度 kriging 未採用：variogram range 碰上界，且 MAE 不如行政區 Ridge／ExtraTrees（`research/spatial_valuation_poc.md`） |
| 2026-11-28 | 確立本文件為 repo 北極星；Dagster 延後，先以 scripts + systemd 運作 |
| 2026-11-29 | 地圖、圖表、Agent 共用查詢範圍與證據；以 [Phase Path](phase-path.md) 管理實作順序與驗收 |
| 2026-12-01 | P0a 服務走 loopback／SSH；離線 HTML 只含彙總；兩題固定 Chat 只外送指令、問題和分類 schema |
| 2026-12-02 | P0a 固定問答改由 LangGraph 呼叫 Pi JSON CLI，以既有 openai-codex 登入使用 GPT-6 Luna。 |
| 2026-12-03 | P0a 預設同時載入已匯入的 2022–2026 年中山區成交。滿版地圖用數字群聚呈現成交密度，摘要與問答沿用同一啟動快照。 |
| 2026-12-03 | [村里界接入 P0b 試算](../research/nlsc-village-boundaries.md) 核對中山區 347 筆已定位成交皆唯一落里，並驗證分里季度統計。 |
| 2026-12-03 | P0b 第一個空間單位改用 NLSC 村里界（只計唯一落里的已定位成交），H3 延後；村里年度統計 n=0／1–9／≥10 分別顯示無已定位成交、樣本不足與中位數。見 [Phase Path](phase-path.md)。 |
| 2026-12-03 | P0b 村里年度中位數門檻由 n ≥ 10 改為 n ≥ 5（n 1–4 樣本不足），取代前一列的門檻；村里圖形排除宜蘭縣龜山島。 |
| 2026-12-03 | [逐點 regression kriging 內插 PoC](../research/point_kriging_poc.md)（雙北住宅大樓 n=1,456，交易日 2022-08 至 2023-03，10-fold × 3，四種切法）：Ridge＋逐點 kriging 的 MAE 比行政區尺度低 25%–42%，但沒有明顯勝過含座標的 Extra Trees。橫斷面內插、非 point-in-time，不取代 baseline；待 geocoding 覆蓋後做往前時間回測。 |
| 2026-12-03 | M01 改以門牌為主：locations 只跑門牌，地號中心點與 house-pricing-moa-history 服務暫停；門牌失敗列延後 300 秒、同列 3 次後標 unknown，取代全類別冷卻。 |
| 2026-12-03 | P0a 開頁或提問、P0b 開頁、選里或提問時，直接讀取一次已提交的 MOA SQLite 定位。地圖、摘要與問答共用 `revision`。兩個服務移除 HTML 報表按鈕與 `/report.html`。 |
| 2026-12-03 | MOA 寫入門牌定位時，同一交易以 `location_key` 和 NLSC SHA-256 記錄落里。P0b 按鍵讀取村里代碼，核對點位後使用。缺漏時以同一版界線判斷。見 [資料層](p0a-data.md)。 |
| 2026-12-03 | P0b 選里與問答只讀所選村里外框（外擴約 100 m）內的定位，再依村里代碼精確過濾；`revision` 按查詢範圍計，全臺點只在開頁與清除選取時重讀。取代同日「地圖、摘要與問答共用 `revision`」對 P0b 的部分。見 [Phase Path](phase-path.md)。 |
| 2026-12-03 | MOA 門牌佇列改為先爬 P0b 合格成交（房地(土地+建物)、2022–2026、單價>0、非排除區域、非衝突群組）背後的門牌；套用時待爬門牌中 361,959 優先、462,320 排後。見 [資料層](p0a-data.md)。 |
| 2026-12-06 | P0b 加入雙北落釘調查。成屋以即時 MOA SQLite 關聯成交，預售以現有 ZIP 關聯官方點位。訓練資料獨立留供回測。先開放歷史調查，估價須通過回測與區間校準。見 [Phase Path](phase-path.md)。 |
| 2026-12-06 | 04 AVM 的 MLflow 紀錄以本機 SQLite（`data/mlflow`，與 MOA 分開）實作：每市場一 run，只有 published 模型註冊為 `pin-valuation-resale`／`-presale`，champion 別名由人工 promote，serving 只讀結構化 JSON，不載入 pickle。監測為獨立 SQLite 彙總，只記流量而非準確度。見 [Phase Path](phase-path.md)。 |
| 2026-12-10 | [全臺成屋時序回測](../research/national_resale_backtest.md) 使用 2022 訓練、2023 測試（16,793 筆、19 縣市），以成交日加 90 天近似歷史可用日。局部修正主門檻 5 地點（覆蓋率 62.4%），10／20 地點做敏感度比較。五方法共同測試列（10,473 筆）的 Extra Trees MAE 最低（54,654 元／坪）。4–12 月固定測試（10,962 筆）的 2 km 區塊診斷中，Extra Trees MAE 從 51,710 升至 61,866 元／坪。報告附洩漏檢查、測速、殘差分布與 P0b 行政區圖層。 |
| 2026-12-10 | 落釘面板開放自由輸入與多輪追問（提前做 M05 的一部分）。問題文字與查詢條件經 Pi 送 OpenAI，座標與行政區不外送，取代 2026-12-01「只外送固定題目」對此面板的限制。模型只輸出要改的條件，SQL 由程式產生。 |
| 2026-12-10 | 合理價改用可解釋的 Ridge＋行政區（M1）。雙北 2026-06-11 起的時序留出 n=3,005，MAE 11.0 萬元/坪；同批行政區×屋型中位數 13.2，Extra Trees 10.3；80% 區間涵蓋 78.7%。未做空間留出，只以「實驗性」顯示。 |
| 2026-12-10 | MOA 門牌以棟為單位查詢：去樓層、保留 `號之N`（`號之N` 後直接接阿拉伯數字樓層時有歧義，整串保留）。既有 629,017 個樓層列併入棟列，同棟取最早查到且在區內的點，備份在 `data/geocoding/moa-locations/backups/`。寫入時檢查點位須落在門牌的行政區，否則改 review。既有 917 個區外或無村里的點降為 review。租賃主表（15 季、544,336 列）建 Parquet 並入列。待查由 756,075 降至 408,191（含租賃），以 3 秒一筆計約 14 天。 |
| 2026-12-10 | 落釘摘要與問答由雙北開放到臺灣本島 19 縣市（取代 2026-12-06 的雙北範圍）；離島仍不支援。新竹市、嘉義市的實價登錄不分區，行政區統計以全市計。估價回歸、訓練資料與 `/api/pin-investigation` 維持雙北，外縣市估價只列相似成交。 |
| 2026-12-10 | 落釘統計把預售屋與成屋分開。完工日晚於交易日的成交是預售屋（281,496 筆），原先誤當「缺完工年月」丟掉；現以簽約日另畫一條線，不併入成屋中位數，因為交屋後才登錄，近年筆數會偏少。完工年月空白的 4,913 筆視為屋齡未知的成屋，只排除在屋齡相關分析之外。 |
| 2026-12-10 | [樹模型估價評估](../research/tree_valuation.md)：樹＋座標在時間留出（n=4,980）MAE 6.19 萬元/坪，Ridge 8.48；空間與時空留出、雙北也都贏。80% 區間涵蓋率 85.3% 超出 75–85%，依事先訂的規則不換上線。加入預售屋訓練沒有幫助。 |
| 2026-12-10 | 租金不併入房價模型。租金當變數或混進訓練，在 2025 兩個時間窗（有座標測試列 n=5,814、5,439）都沒有改善估價；整戶住宅租約 84% 是租金受限的社會住宅包租代管。租金另建模型。 |
| 2026-12-10 | 合理價改用樹＋座標，涵蓋本島，取代同日的雙北 Ridge。修正區間校準後以 2026-06-11 起的成交驗證（n=2,636）：MAE 6.29 萬元/坪，Ridge 8.33，80% 區間涵蓋率 76.3%。測試不足 100 筆的縣市區間偏窄，回答會加註。「各變數影響」仍由 Ridge 產生。 |
| 2026-12-10 | [單一模型](../research/single_model.md)：成屋、預售、租金共用一組樹，類型是一個變數，取代同日「租金不併入房價模型」與樹＋座標模型。成屋 MAE 5.13 萬元/坪（原線上 5.66，n=17,301），租金 141 元/坪/月（n=4,361）。預售區間涵蓋率 70.8%，未達 75%，先不開放。 |
| 2026-12-10 | 備註為親友、急買急賣等非一般交易（成屋 27,556 筆）從訓練、驗證與落釘統計一起排除，原先都沒有排除。地圖點與村里年度表未改。 |
| 2026-12-11 | 估價區間改用「模型截止之後才簽的成交」校準，三種類型都套用，並開放預售估價，取代 2026-12-10「先不開放」。四個時間窗合併，預售涵蓋率 70.8% → 78.9%（n=47,320），成屋 79.7%，租金 79.7%。見 [單一模型](../research/single_model.md#區間校準)。 |
| 2026-12-13 | 加入長期投資者 P4 陳冠宇，從自有資金買房、持有 5–10 年的角度審閱風險揭露。M02 先驗證歷史證據與預測拒答，跨區篩選與持有情境試算列入後續。 |
| 2026-12-13 | 落釘問答實作 `create_chart` 白名單工具（折線、長條、直方、散點）。圖表由參數化 SQL 產生，與回答共用同一 `revision`；缺期與樣本不足不補零、不畫點；縣市與全臺比較只用區域指標散點，未納入區域列出原因。Chrome 合成案例已核對。見 [Phase Path](phase-path.md)。 |
| 2026-12-14 | 落釘概覽改以年度平均單價分列成屋與預售屋。投資散點圖先限制圖釘半徑，再依 500 公尺方格分組。圖表版本只記在問答日誌。見 [Phase Path](phase-path.md)。 |
| 2026-12-14 | 估價區間由 80% 改為 95%，寬度取校準誤差第 95 百分位；門檻在執行前訂為涵蓋率 92–98%（全期與 2026 年起、三種類型）。當日驗證全數通過：成屋 95.0%（n=18,285）、租金 94.1%（n=4,613）、預售 92.9%（n=47,320），發布 `single-2026-12-14.json`。驗證檔記錄區間水準與門檻，publish 拒絕不一致的驗證檔；模型檔改用 schema 2，舊版讀取程式會拒絕，避免把 95% 區間標成 80%。取代 2026-12-11 的 80% 區間。見 [單一模型](../research/single_model.md#區間校準)。 |
| 2026-12-14 | [本機 Qwen 落釘問答 PoC](../research/local_qwen_pin_poc.md)：同一 54 輪題庫各跑一次，查詢狀態及意圖全對的輪數為原版 Qwen 33、僅調提示詞 40、分流加程式校驗 53、現行 Luna 50。分流版與 Luna 的分類耗時中位數分別為 1.60 秒與 6.19 秒（Luna 含 Pi 啟動）。P0b 加 `--local-qwen` 開關，預設仍用 Luna。題庫都用於調整，獨立題庫、正式資料與併發未測，不據此替換。 |
| 2026-12-15 | 本機 Qwen 回歸防護：CI 回放錄好的 Qwen 回覆（以請求 body 的 sha256 為索引，只存 Patch 欄位），本機 GPU 用 `qwen_replay` 把三份題庫各重錄 3 次，「3 次都對」的輪次列為基準，有輪次退步時不寫檔。首次錄製 golden 52／54（前一天 53），`C-corrections` 第 4 輪跨日改變，原因未查明。見[本機 Qwen PoC](../research/local_qwen_pin_poc.md#回歸防護ci-回放與本機重錄)。 |
| 2026-12-15 | 落釘問答未指定期間時一律從 2017 年起。圖表未指定粒度時按年，期間 36 個月以內或使用者指定每季才按季（原為 36 個月以上按年）。本機 Qwen 加「屋型不限」校驗，從原句補回三種屋型。題庫 `C-chart-follow-up` 第 1 輪改為不改期間。重錄後 golden 54／54、qwen_checks 22／22、qwen_recheck 12／12，3 次一致，基準 88 輪。 |
| 2026-12-15 | ⑨ 評測框架選 Pydantic Evals（`pydantic-evals`，可單獨安裝，不換 agent 框架），取代 §5 原列的 DeepEval 候選。理由：Pydantic 與 LangGraph 已在用，Dataset／Case 對應現有題庫，自訂 Evaluator 可沿用逐欄位評分，`repeat` 支援多次執行。LLM 評審（`LLMJudge`）等落釘回答出現模型產生的文字時才加，目前回答由程式產生。遷移 `run_eval` 與 `qwen_replay` 待做。 |
| 2026-12-15 | P0b 公開 demo 架在 homelab，經 Cloudflare 網域＋named tunnel 公開，任何人免 VPN 可開。內容與本機 P0b 相同，含逐筆成交點與落釘調查，是原則 8「以區域彙總為主」的例外；MOA 授權風險見 §7。對象只有使用者本人與 recruiter，本機 Qwen `--parallel 1` 足夠；公開實例不接 Luna，因為個人訂閱不得供公開服務。取代 2026-12-01「P0a 服務走 loopback／SSH」對公開實例的部分。落釘對話留在記憶體，上限 500 個，超過刪最舊（合成資料約 67 KB／兩輪對話）。 |
| 2026-12-15 | 落釘問答的模型呼叫改經 pydantic-ai（`app/llm.py`）：本機 Qwen 走 OpenAI 相容介面，Luna 由 `PiModel` 包住 Pi CLI。回覆不符 schema 重試 1 次；本機 Qwen 回覆經原句校驗後會改變合併條件時，附上應改欄位再問 1 次（88 輪中 21 輪）。不設雲端備援。關掉框架的 system 說明訊息與嚴格 schema 轉換後平價：golden 54／54、qwen_checks 22／22、qwen_recheck 12／12，3 次一致；golden 分類耗時 p50 1.77 秒、p95 4.62 秒。題庫評測改由 Pydantic Evals 執行，與舊 runner 結果相同，取代同日「遷移待做」。Luna 經 `PiModel` 54 輪 50／54，與 2026-12-14 相同，逐輪差異為模型變異。見[本機 Qwen PoC](../research/local_qwen_pin_poc.md#改用-pydantic-ai-與-pydantic-evals2026-12-15)。 |
| 2026-12-15 | 落釘問答每輪（含失敗）寫入本機 `data/p0b/chat_traces.sqlite`：問題原文、圖釘座標、模型全部請求與回覆、節點耗時、合併前後條件與 SQL 參數。使用者決定保存原文與座標、不自動刪除，公開實例也記錄並在頁面告知；檔案 0600、不進 Git。這是原則 8「log 不留地址」與 AGENTS.md 同條規則的例外；服務日誌維持不記。不用 LangSmith（雲端）與 MLflow tracing（較重、預設抓全部提示詞）。 |
| 2026-12-16 | North star review：專案改名 Taiwan Housing GeoAsk。確立兩個互相支撐的終極目標：產品（購屋族與長期投資者追蹤指標、探索標的）與能力展示（agentic dashboard、DE、DS、MLE）。技術只因產品需要而加入；資料授權與數字誠實是硬限制。scope guard 加「服務哪位使用者（P1–P4）、展現哪項能力（H1–H3）」。 |
| 2026-12-16 | 定位為分析近 10 年（2017 年起）成交。M01 覆蓋率改為逐年報告，不設門檻。 |
| 2026-12-16 | 空間層級改為 棟 → 路段 → 行政區。路段鍵為縣市＋行政區＋路名＋段，取自門牌字串，不需座標。樣本不足時逐層退回並標示層級；partial pooling 列 M03 研究，須勝過逐層退回才採用。里降為內部基礎設施（圖釘落區、geocode 行政區防呆）。落釘保留為座標入口；建案先只支援預售，建商進 backlog。 |
| 2026-12-16 | dbt 成為 DE 主幹：Silver 由 Python（`load_book`）搬進 dbt，點位 join 每日 build 一次（build 前 SQLite 快照並記 SHA-256），app 只讀 dbt 產物，`revision` 等於 build ID。取代 2026-12-03「每次動作即時讀取 SQLite」與「`revision` 按查詢範圍計」。量測：現行每次請求重讀點位 1.41–1.46 秒（499,060 列，熱啟動）。 |
| 2026-12-16 | 移除 P0a。Pi 呼叫移到 `app/llm.py`，回應標頭、同源檢查與點位 GeoJSON 移到 `app/p0b.py`。P0b 選里面板等路名搜尋上線時一起換掉。 |
| 2026-12-16 | 焦點改為 M01、M02 收尾：P2a dbt Silver → P2b 路段 → P2c 收尾 → P3 區域篩選＋前瞻展望。M04、M05 擴充暫停到 P2c 完成（修 bug 除外）。事件研究先導與 P2a 平行，只產研究文件。 |
| 2026-12-16 | 公開實例只顯示彙總，關閉逐筆點位與 `/api/deals`，私人實例不變；取代 2026-12-15 公開逐筆點的例外。使用者選擇照焦點順序在 P2c 實作，在那之前公開實例仍送出逐筆點（已知風險）。自架 PMTiles（以 GeoParquet 為中間產物）進 backlog。 |
| 2026-12-16 | 原則 4 改寫為「LLM 不產生、不計算數字；所有數字來自工具，包括統計與 ML 模型」，LLM 可以白話解讀，但數字必須能對回工具輸出。補記理由（原則出自 2026-11-28 `841b4e2`，當時未記）：數字可核對、可重現，題庫評測可重放，並避開 LLM 算錯或編造數字。 |
| 2026-12-16 | 里程碑改寫：M01 刪除 GeoParquet 匯出；precision 分 `road_center`（同座標被 5 棟以上共用）與 `building`，並記 `provider`。M04 主指標改為 MAPE（附 MAE），依稀疏度分組；95% 區間涵蓋率只當 `publish` 閘門，不當對外指標。M03 縮為殘差 Moran's I／LISA 與 partial pooling 比較。SAR、SEM、MGWR 與 kriging 回測改為 ⏸，重開條件是樹模型殘差仍有顯著空間自相關。 |
| 2026-12-16 | 核心指標 v1 共 8 個：單價水準與走勢、總價帶與預算涵蓋、成交量、年化漲幅、毛租金報酬率、預售溢價、屋齡折價、已售預售戶數（未來供給下限）。各做一個 dbt mart，附 n、空間層級與「歷史描述，非預測、非因果」。 |
| 2026-12-16 | 前瞻分析預測「區域相對同縣市的表現」，不預測大盤。LLM 只抽事件（附來源與發布日），DiD 事件研究估計效果，回測過關才上線；戶政人口升為 Tier 1。長期預測拆成 M5 的 1–2 年行政區預測，以及 5–10 年歷史持有報酬分布（併入持有情境試算），皆進 backlog；實價登錄補回 2012 年待 M5 開工。 |
| 2026-12-16 | 捷運距離特徵排在 P2c 之後，作為 M04 第一項擴充，也是 dbt 第一張 Gold point-in-time 特徵表；捷運通車史升為 Tier 1；以時間、空間區塊、時空留出的 MAPE ablation 決定是否採用。 |
| 2026-12-16 | 完整決策史移到本檔，north-star §8 只留目前有效的決策。`house-pricing-moa-history`（地號中心點查詢；2026-12-09 遇 MOA ArcGIS 404 後以 exit 78 停止，仍為 enabled）改為 disabled。README 對外估價指標只留 MAPE。 |
| 2026-12-17 | MOA 門牌 key 的路段數字統一為國字（`2段`、`２段` → `二段`，1–99），由 `building()` 套用。國字是既有主流寫法（約 36,000 筆已定位，數字寫法 158 筆），選它讓多數 key 不變。舊的數字寫法列由 `--merge-floors` 併入（需先停 worker）。 |
| 2026-12-17 | 公開 demo 上線，掛在使用者自有網域的子網域；apex 留給未來的作品入口，各專案各用一個子網域、共用同一條 named tunnel。公開實例改為 systemd user unit，綁 `127.0.0.1:8000`，用本機 Qwen；私人實例的預設埠改為 8001。實測（2026-12-17，cgroup 上限下逐步量 RSS）：單一 P0b 啟動峰值 6.71 GiB、常駐 4.02 GiB，15 GiB 的 homelab 放不下兩個實例。主因是 `load_book` 把 526 萬列輸入展開成 Python dict（只跑 main 的 131 萬列時暫時多 1.35 GiB，產出的 DataFrame 只有 91 MiB），以及 `TransactionCohort` 留著 1.07 GiB 的 DuckDB 中間表；P2a 改讀 dbt 產物後應一併解決。 |
| 2026-12-17 | 落釘問答每輪回答下加 👍／👎（`POST /api/feedback`），公開與私人實例都開。👎 可多選 5 種原因（數字或結果有誤、誤解問題、圖表不對或看不懂、不該拒答或追問、回答太慢），並可附 500 字以內的自由文字，兩者都選填，不帶原因的 👎 也記錄。回饋寫入 `chat_traces.sqlite` 的 `feedback` 表，以 `(thread_id, turn)` 為鍵，後送的覆蓋先送的；只接受 `turns` 已記錄的輪，所以公開實例的回饋列數不會超過問答輪數。2026-12-15 的保存例外延伸到回饋內容，頁面揭露句已加上「回饋內容」。使用者同意這是 M05 擴充暫停期間的例外，服務⑨題庫取材。不做管理介面，👎 轉題庫候選列入 backlog。同日依 Codex review 修正：伺服器記憶體裡已沒有的對話（超過 500 個被移出或服務重啟）再問時改發新的 `thread_id`，取代沿用原 id 從第 1 輪重來，避免回饋落到另一則回答；`turn` 改為嚴格整數，上限 2³¹−1；再按已選的 👎 只重開表單，不覆蓋已存的原因。 |
| 2026-12-18 | 移除雙北落釘調查：`/api/pin-investigation`、`--pin-model`、`--pin-registry`、`--presale-points`、`scripts/pin_valuation_model.py`、訓練包（`scripts.pin_valuation_data build`）、`TransactionCohort`、`scripts/p0b_data.py build`、`app/live.py`，以及 Python Silver 列函式。全臺落釘概覽與問答保留。`app.p0b --history` 暫時接受並忽略，待 systemd unit 改動。取代 2026-12-06 加入雙北落釘調查，以及 2026-12-10 「`/api/pin-investigation` 維持雙北」。 |
| 2026-12-18 | P2a：Silver 由 dbt 產生（`scripts.build_silver`），app 服務讀 `CURRENT` 指向的 build；`revision` 為 build ID，app 載入一次，`CURRENT` 變更時重新載入，不需重啟。`CURRENT` 只在 dbt build（含 data tests）通過後移動，`--as-of` 與 `--profile training` 不移動；保留最新 7 個通過的 build 加 `CURRENT`，失敗 build 3 天後清除。落實 2026-12-16 的 dbt 主幹決策；每日 timer 已安裝並啟用（03:30），公開實例同日以新程式重啟。 |
| 2026-12-18 | 成屋、預售、租賃共用一個 dbt candidates macro（`dbt/macros/silver_candidates.sql`），只有市場參數（`silver_market`）不同：來源欄位、詞彙、取消判定、預售依完工日、租約驗證、價格公式與簽章。訓練改讀 app 的預售登錄，`tree_model` 不再直接讀原始 ZIP 的預售合約。`tree_model verify` 新路徑結果：新路徑 `tree_model verify` 通過；同日對照舊程式，成屋 MAPE 15.9% → 16.0%、預售 13.6% → 13.3%、租金持平（與 12-14 的 13.8% 差異來自新定位的測試成交；上線模型未變）。 |
| 2026-12-18 | MOA 快照改為一次唯讀讀取（`read_snapshot`）匯出 Parquet，匯出檔 SHA-256 記於 `manifest.json`；不每日複製 1.2 GB 的 SQLite，也不使用 DuckDB sqlite extension。取代 2026-12-16 規劃中以 `attach` 讀 SQLite 快照的做法。 |
| 2026-12-18 | 地圖與村里面板讀 Silver build 的 `fct_located_deals`（2022–2026 成屋、落在有名村里的成交），`TransactionCohort` 移除。村里中位數改為萬元／坪，清理與問答相同（排除特殊交易、同一去重），取代舊的元／m² 面板，數字因此改變。 |
| 2026-12-18 | 單一模型登錄於 MLflow（`valuation-single`；`single-2026-12-14.json` 為 version 1 與 champion，payload 與檔案相同）；`app.p0b --hedonic-registry` 服務 champion，與 `--hedonic` 互斥。每次 `/api/ask` 估價寫入 `data/mlflow/monitor.db` 一筆彙總（市場 `ask-<kind>`、模型版本、狀態、區間寬度、時間，無座標）；`/api/pin-overview` 不監測。這是 M04 擴充暫停期間的例外，使用者於 2026-12-18 決定。 |
| 2026-12-21 | 成交的分區進 Silver：`fct_deals` 帶出實價登錄的三個分區欄位原文，另加粗分類 `zone_group`（macro `lvr_zone_group`）。欄位為選填：來源缺欄時為 NULL，不擋每日 build，由 `dq_release_summary.zoned` 看出下降。不放進去重簽章。成屋 99.1%、預售 99.7% 有值，已核對租賃只有 14.4%，不做租賃的分區統計。app 尚未使用。 |
| 2026-12-21 | 捷運、輕軌、臺鐵、高鐵車站位置採 NLSC 開放資料（data.gov.tw 73233、73230、73226、73225），不用 TDX，免申請金鑰；臺鐵與高鐵由使用者要求加入，以 `system` 區分，不混入捷運距離。通車日與行政院核定日由人工查證，記在 `dbt/seeds/reference/rail_segments.csv`，供 P2-R 與 M04 共用。捷運的可行性研究與綜合規劃兩種核定日都記；查不到就留空，不推估。來源盤點見 [`research/context-sources.md`](../research/context-sources.md)。 |
| 2026-12-21 | 都市計畫分區圖暫不付費取得，先用成交自帶的分區（`fct_deals.zone_group`）。全國圖層須付費申請，免費的只找到臺北、新北；目前沒有功能需要全國圖層。重開條件：需要查詢「沒有成交的土地」的分區。使用者以 north-star skill 核准，同時將 north-star §7 的車站、通車日與村里人口三項結案。 |
| 2026-12-21 | 新聞與政府公告 RSS 開始收集（`scripts.fetch_news_rss`，systemd user timer 每小時一次），存本機 `data/news/rss.sqlite`（0600、不進 Git）。RSS 只留最近幾則，漏掉補不回來，所以先收集；用途留給事件研究，目前不接 app、公開 demo、LLM 或模型。這是 Tier 2 資料，不在目前焦點，為使用者要求的例外。來源 7 個：中央社地方與產經、ETtoday 房產、內政部新聞、臺北市電子公告欄、新北市都更公告（CSV）、央行新聞稿。臺北市公告欄多為法院執行、債務、死亡等帶個人姓名的公告，只存標題含不動產關鍵字者，其餘只計數。每則只留首次看到的版本與時間；`fetches` 表記錄每次抓取，與先前內容完全沒有重疊時標 `gap`（可能漏抓）。頻率由 3 小時改為每小時：週一下午中央社 20 則只涵蓋約 4.2 小時。條款：四個政府來源為開放授權，須註明出處；中央社限非商業並須標示出處，公開或供 LLM 使用前要再逐一查證。 |
| 2026-12-21 | P2 lineage：dbt manifest 生成完整流程與詳細 DAG，CI 的 Test 檢查文件差異。使用者指定限定本 repo、Contents: read/write 的 fine-grained PAT 自動回寫 PR；fork PR 提供 artifact。 |
| 2026-12-21 | CI 拆分 Lineage 與 Test jobs，Lineage 通過後才執行 pytest；兩者皆為 main 的 required checks。生成文件有差異時 Lineage 失敗並自動回寫同 repo PR，Test 跳過，待新 CI 通過再合併。 |
| 2026-12-21 | 新聞 RSS 的央行新聞稿與新北市都更公告改為每天抓一次、逾時 120 秒，失敗時整次執行不算失敗；其餘 5 個來源維持每小時、失敗即以非零結束。理由：這兩個來源回溯一年以上，少抓幾天不會漏；央行 feed 約 3.2 MB，平常約 30 秒，當天曾 100 秒無回應，會讓排程常態失敗，蓋掉中央社這種真正會漏的失敗。取代同日「頻率每小時」對這兩個來源的部分。 |
| 2026-12-21 | PR 沒動到資料流時，CI 的 Test 跳過五個會跑 dbt build 的測試檔；push 到 main 一律全跑。理由：每輪約 24 次合成資料的 dbt build 佔 62% 測試時間（613 項、本機一次量測），`Run tests` 由 P2a 前的 140 秒升到 295–472 秒（2026-12-21 的 12 次 CI），連只改文件的 PR 也全跑。範圍由 `tests/conftest.py` 依測試檔的 import 推導，不手寫路徑清單；`dbt/`、CI 設定、lockfile 與未知類型的檔案一律觸發，`app/` 有改就跑 `test_demo`。限制：推導看不到動態讀檔，漏跑要到合併後的 main 才會發現。`build_silver.build(docs=False)` 供測試省略 lineage 頁，每日 build 不變。 |
