# North Star：Taiwan Housing GeoAsk

> 這份文件定義本 repo 的**終極目標、系統架構與里程碑**。每個 session 開始前先讀這份；所做的工作都應能對應到下方架構圖的某個節點與某個里程碑。
> 最後更新：2026-12-23

## 1. 終極目標

**以自然語言驅動的台灣房地產時空分析、估值與 self-service analytics 平台。** 兩個終極目標互相支撐，不偏向一方：

1. **產品：** 讓購屋族與長期投資者用自然語言與地圖，追蹤近 10 年（2017 年起）成交的關鍵指標，探索值得深入研究的路段、建案與行政區。
2. **能力展示：** 用同一條產品線，展現 agentic dashboard、Data Engineering、Data Science 與 MLE 的實作底子，供 recruiter 檢視。

**取捨規則：** 技術只因產品需要而加入。每個里程碑寫出它服務哪個使用者決策（[審閱角色](../.agents/skills/house-review/references/reviewers.md) P1–P4），以及展現哪項能力（H1–H3）；只服務一方的工作要說明理由。資料授權與數字誠實是硬限制，不拿來交換。

使用者可以：

- **Exploration Mode**：用路名、落釘或條件篩選進入，在 OSM 底圖上操作地圖、時間軸、篩選器與圖表，瀏覽 棟 → 路段 → 行政區 的成交與指標。
- **Agent Mode**：用 prompt 詢問，例如「民生東路三段最近一年房價」「這個座標 500m 內的租金」「25 坪、屋齡 15 年的電梯大樓合理價」「哪些路段近五年漲幅高、租金報酬率也不差」「幫我做一個比較不同屋齡走勢的 dashboard」。Agent 會解析位置（路名／門牌／經緯度／地號）與條件，呼叫 typed tools，回傳有證據支撐的敘述，以及受 schema 約束的地圖或 dashboard。

### 核心指標 v1（產品契約）

每個指標在 dbt 只定義一次（一個 mart），棟、路段、行政區、圖釘範圍共用同一定義；每個數字附 `n` 與空間層級，白話解讀並註明「歷史描述，非預測、非因果」。

| 指標 | 白話解讀範例 | 主要對象 |
|---|---|---|
| 單價水準與走勢（成屋、預售分線） | 這段路成屋每坪多半在 X 萬，比 3 年前高 Y% | P1、P4 |
| 總價帶與預算涵蓋 | 預算 2,000 萬能涵蓋這裡 Z% 的成交 | P1 |
| 成交量 | 這段路一年成交 N 筆（路段、行政區按門牌計，不受定位覆蓋率影響） | P4 |
| 年化漲幅 | 期初到期末的中位數，平均每年漲 X% | P4 |
| 毛租金報酬率 | 照中位數買、照中位數租，年租金約為房價的 X%，未扣稅費、空置與貸款 | P4 |
| 預售溢價 | 同區預售比新成屋貴 X% | P1、P3 |
| 屋齡折價 | 屋齡每多 10 年，單價約低 X% | P1 |
| 已售預售戶數 | 近幾年已售預售 N 戶，是未來交屋供給的下限 | P3、P4 |

### 長期投資者的決策情境

「我用自己的錢買房，打算持有 5–10 年。哪些區域值得繼續研究？如果房價下跌或租不出去，我還能持有嗎？」

先用核心指標查核歷史成交、租金與樣本限制（M02），再以條件篩選比較路段與行政區（P3）。前瞻部分只估「區域相對同縣市的表現」：新廠、科學園區、捷運新線等事件經 DiD 事件研究驗證、回測勝過 baseline 才上線（M06），不預測大盤漲跌。持有情境試算與 5–10 年歷史持有報酬分布留待後續；試算須列出貸款、空置、持有成本與轉售價格假設，區分毛租金報酬率、現金流與出售損益。不得用歷史漲幅或假設情境直接推論未來漲跌。

### 核心研究問題（README 主軸）

> **Can an AI agent reliably translate natural-language real estate questions into reproducible spatiotemporal analytics, statistical inference, and interactive geospatial data products?**

**最有價值的資產是經過治理、保留歷史版本、空間定位可靠的房地產資料集，不是 agent，也不是 GNN。** LLM、agent framework 和模型都可以換；資料、data contract、point-in-time 特徵和評估協定則會隨時間累積價值。

## 2. 系統架構

圖中標示的狀態：✅ 已有 · 🟡 進行中／PoC · ⬜ 規劃中 · ⏸ 刻意延後

```mermaid
flowchart TB
  subgraph SRC["① 資料來源"]
    direction LR
    S0["Tier 0 交易<br/>實價登錄 買賣✅（2017 起） 租賃🟡 預售🟡<br/>土地／建物／車位明細✅"]
    S1["Tier 1 空間脈絡<br/>NLSC 行政界✅ 地籍／國土利用⬜<br/>都市計畫分區圖⬜ 軌道車站（NLSC）✅ 捷運通車史✅<br/>戶政人口⬜ OSM／Overture⬜ 商工⬜"]
    S2["Tier 2 進階（需 ablation 證明價值）<br/>淹水／液化⏸ DEM⏸ Sentinel-2⏸<br/>學區⏸ 利率政策⏸ 建商資料⏸<br/>新聞／公告事件🟡（只收集）"]
  end

  subgraph ING["② Ingestion 與 Geocoding（Python scripts + systemd）"]
    direction LR
    I1["download / backfill LVR✅<br/>checksum 定址、不可覆寫"]
    I2["prepare_lvr_parquet✅<br/>release-scoped、lineage 欄位"]
    G1["Geocoding🟡<br/>MOA 門牌（主線，以棟為單位、行政區防呆）<br/>地號中心點⏸ 暫停<br/>TGOS 試點<br/>precision：building／road_center⬜"]
  end

  subgraph WH["③ Lakehouse（Parquet + DuckDB + dbt）"]
    direction LR
    B["Bronze✅<br/>raw ZIP snapshot<br/>hash + release_id"]
    SV["Silver✅（P2a）<br/>stg／int／fct✅ geocode join✅<br/>路段字典⬜"]
    GD["Gold⬜<br/>核心指標 mart（棟／路段／行政區）<br/>point-in-time 特徵表<br/>每日 build、build ID"]
    DQ["DQ／Quarantine🟡<br/>dbt tests✅ preflight🟡<br/>release DQ 摘要✅"]
  end

  subgraph FE["④ 空間特徵（point-in-time）⬜"]
    F1["捷運站距離（依通車日）<br/>鄰近成交統計、事件特徵<br/>只能用估價日之前的資料"]
  end

  subgraph ML["⑤ 空間統計與模型"]
    direction LR
    M0["M0 可比成交中位數🟡"]
    M1["M1 Hedonic🟡"]
    M2["M2 GBM 單一模型（主模型）✅"]
    M3["M3 SAR / SEM / MGWR⏸"]
    M4["M4 Regression kriging⏸<br/>殘差 Moran／LISA⬜"]
    M5["M5 時空模型⬜<br/>1–2 年行政區預測"]
    M6["M6 GNN（ablation）⏸"]
    EV["評估協定<br/>temporal holdout · spatial block CV<br/>ST holdout · 主指標 MAPE<br/>依稀疏度分組"]
  end

  subgraph SVC["⑥ Serving"]
    direction LR
    T["Typed Tool API🟡（FastAPI + Pydantic）<br/>已實作：create_chart · 落釘查詢 · 估價<br/>規劃：resolve_location（路名） · 區域篩選<br/>指標查詢 · check_sample_size · get_context"]
    TL["GeoParquet / PMTiles⏸"]
    P0["P0b FastAPI 服務🟡<br/>私人 loopback＋公開 demo<br/>公開只顯示彙總🟡（P2-P，待上線）"]
  end

  subgraph AG["⑦ Agent Runtime（LangGraph + pydantic-ai）🟡 落釘自由多輪問答；公開實例用本機 Qwen"]
    direction LR
    A1["Intent + 澄清<br/>（歧義路名反問）"] --> A2["AnalysisPlan<br/>Pydantic contract"]
    A2 --> A3["Tool 執行<br/>（LLM 不產生數字）"]
    A3 --> A4["Evidence validator⬜<br/>數字比對 · n / CI · 拒答"]
    A4 --> A5["敘述 + DashboardSpec⬜"]
  end

  subgraph UI["⑧ 前端"]
    direction LR
    U1["Exploration Mode🟡<br/>全臺 MapLibre 成交群聚、落釘調查<br/>路名搜尋⬜ 時間篩選⬜ 區域篩選⬜"]
    U2["Agent Mode🟡<br/>落釘多輪問答與 Analysis Evidence<br/>與地圖、圖表共用查詢範圍"]
    U3["Spec Renderer🟡（落釘四種 SVG 圖表）<br/>白名單元件 + 固定圖層型別<br/>只呈現已驗證的結果"]
  end

  subgraph EVAL["⑨ Agent Eval🟡"]
    E1["落釘問答題庫（Pydantic Evals，88 輪）<br/>Qwen replay CI · Luna／Qwen 比較<br/>目標：~100 題 spatial benchmark"]
  end

  SRC --> ING --> B --> SV --> GD
  DQ -.-> SV
  DQ -.-> GD
  G1 --> SV
  GD --> FE --> ML
  EV -.-> ML
  ML --> T
  GD --> T
  GD --> TL
  T --> A3
  A5 --> U3
  TL --> U1
  GD --> P0 --> U1
  U2 --> A1
  U3 --> U1
  U3 --> U2
  E1 -.-> AG
```

### 三種 workflow 不要混在一起

| Workflow | 負責 | 現況 → 目標 |
|---|---|---|
| Data（ingest、ETL、DQ、訓練） | 產生可重建的 Gold 層與模型 | `scripts/` + systemd ✅ → 每日 dbt build（systemd timer）✅ → Dagster ⏸（等到多個來源有排程依賴時再導入） |
| Application agent（使用者查詢） | 規劃、呼叫 tool、驗證、輸出 spec | LangGraph + pydantic-ai 🟡（落釘多輪問答已上線；AnalysisPlan、DashboardSpec 待做） |
| Development agent（寫程式、研究） | 開發本 repo | Claude Code / Pi + subagents，讀 `AGENTS.md` |

### Agent runtime 的資料流

```mermaid
sequenceDiagram
  actor U as User
  participant P as Planner (LangGraph)
  participant T as Typed Tools
  participant D as Gold / Models
  participant V as Validator
  participant R as Spec Renderer
  U->>P: 「民生東路三段最近一年房價」
  P->>T: resolve_location("民生東路三段")
  T-->>P: 候選路段 + precision（有歧義時反問 U）
  P->>P: 產生 AnalysisPlan（範圍、時間、屋型、分析、視覺化）
  P->>T: query_transactions / price_trend / check_sample_size
  T->>D: point-in-time 查詢
  D-->>T: 分析結果
  T-->>V: 結果 + 證據 metadata
  V-->>P: 核對有效範圍與數字；n 不足時拒答
  P->>R: DashboardSpec（驗證後的白名單元件與查詢結果）
  R-->>U: 地圖 + 圖表 + 有證據支撐的敘述
```

## 3. 不可妥協的設計原則

1. **Point-in-time correctness。** 每筆估值、鄰近特徵、kriging 或圖結構只能使用估價日之前已公開的資料（交易日、登記日和首次可見日要分開）。2023 年的回測不能用 2026 年的捷運站或商家密度。離線估價實驗中的成交紀錄最早在成交日後第 90 個曆日可用。有可查證且更晚的首次公開日，採較晚日。缺歷史公開日期的回補回測，將 90 天標為代理假設。估價日為 2023-03-31 時，交易日截止為 2022-12-31（含）。
2. **不確定性是產品的一部分。** 每個數字都附樣本數、區間與空間層級。樣本不足時沿 棟 → 路段 → 行政區 往上退一層，並標示採用的層級；退到行政區仍不足，就明說「資料不足」。Partial pooling（收縮估計）列 M03 研究，須在原則 6 的評估協定下勝過逐層退回才採用。（棟與路段層級於 P2b 落地；之前為圖釘附近與行政區並列。）
3. **三種輸出不能混用：** 物件估值（現在合理價）、區域歷史走勢、未來預測。最後一種不做承諾；前瞻只估區域相對表現，且須回測過關。
4. **LLM 不產生、不計算數字。** 所有數字來自工具，包括統計與 ML 模型。LLM 負責澄清、選擇分析意圖、呼叫工具，並可用白話解讀工具輸出；敘述中的每個數字都要能對回工具輸出。工具回傳資料來源、資料版本、有效查詢條件、樣本數 `n`、聚合方式、單位與資料品質警示。
5. **只呈現已驗證的結果。** 系統依分析意圖與結果型別，從白名單選擇圖表或圖層，由固定 renderer 呈現通過 schema 驗證的 `DashboardSpec`。不執行模型產生的 SQL、HTML、JavaScript 或任意圖表規格。
6. **複雜模型要證明自己。** M0→M6 依序比較；新模型必須在 spatial / temporal / ST holdout 上勝過較簡單的模型，才能成為預設。輸了也要記錄成研究結果。
7. **描述性關聯 ≠ 因果。** 例如捷運通車後房價上漲，不代表是捷運造成的；event study 要明確寫出因果假設。
8. **資料治理：** raw 不可覆寫、schema 不符時 fail closed、geocode 附 precision level。公開實例只呈現彙總：500 公尺方格、圖釘半徑、棟、路段與行政區統計。每個統計值（含逐年走勢的每一點）各自 n ≥ 5，不足就不顯示；棟只給 n ≥ 5 的門牌，且不給價格分布（四分位數、預算占比）。逐筆成交與逐筆座標只在私人實例（P2-P 落地；之前公開實例仍送出逐筆點，見 §7）。log 不留地址／token；例外：落釘問答紀錄庫依使用者決定保存原文與座標（本機、0600、頁面告知，見[決策紀錄](decision-log.md) 2026-12-15）。輸出標示「統計推估，非正式鑑價」，並保留 OSM ODbL attribution。
9. **同一份 build，同一份證據。** 地圖、圖表與 Agent 讀同一次 dbt build 的產物，以 build ID 作為 `revision`。build 前對 MOA SQLite 拍快照並記 SHA-256。日期、空間範圍與交易篩選在各元件間一致。Agent 預設沿用頁面選取，無法按指定範圍回答時明示原因。（P2a 落地；之前每次動作即時讀取已提交的 SQLite，`revision` 按查詢範圍計。）

## 4. 里程碑

每個里程碑都要能獨立驗收。**先打通一條 vertical slice**：實價登錄 → geocoding → DuckDB/dbt → 地圖查詢 → 房價趨勢 → agent tool calling → HTML dashboard。之後的工作是擴充這條已能運作的產品線，不是開發彼此沒串起來的技術模組。

| # | 里程碑 | 驗收條件（exit criteria） | 狀態 |
|---|---|---|---|
| 01 | **Spatial Data Foundation**（DE / GIS；P1–P4 的資料可信度，H2） | 近 10 年（2017 起）買賣、預售、租賃可安全重跑；dbt Silver（清理旗標、車位拆分、去重、geocode join）取代 Python 路徑並通過對等檢查；geocode 附 precision（`building`／`road_center`＋`provider`）；每日 build＋SQLite 快照 SHA-256；dbt tests 產出 release DQ 摘要（含逐年覆蓋率，不設門檻）；路段字典 | 🟡 P2a 完成（2026-12-18）：dbt Silver 取代 Python 組裝，app 讀 `CURRENT` 指向的 build；1,501,005 筆成交與 19 縣市舊 Python 成交簿逐列對等，零差異；真實 build 66 s、60／60 節點通過；定位成交 301,897 筆（佇列 196,314、歷史 105,583）；DQ 摘要含逐年覆蓋（成屋 2023 年 42,335／71,857，58.9%）；記憶體未達目標（:8001 常駐 0.92 GiB、峰值 1.07 GiB，目標 ≤1.0／≤1.5 GiB；換 build 後常駐約 1.1 GiB）。買賣 2017 起已回補、staging＋dbt tests 完成；MOA 門牌 189,249／493,903 棟已定位（38.3%，含租賃；2026-12-16）；地號中心點 9,598 暫停；路段字典待 P2b |
| 02 | **Interactive Housing Explorer**（P1、P4；H1） | 路名（路段字典）與座標（落釘）兩種入口；棟 → 路段 → 行政區各層統計附 `n` 並標示層級；時間篩選 UI；公開實例只顯示彙總；地圖、摘要與問答共用同一 build `revision` | 🟡 落釘入口、可比成交、趨勢附 `n` 已完成；公開彙總化（P2-P）程式完成、待上線；路名搜尋（P2b）、時間篩選（P2c）待做 |
| 03 | **Spatial Data Science**（P2；H3） | 樹模型殘差的 Global／Local Moran（LISA）與權重矩陣敏感度；partial pooling 與逐層退回比較；寫成研究文件。SAR／SEM／MGWR 與 kriging 往前時間回測 ⏸（重開條件：殘差仍有顯著空間自相關） | 🟡 行政區尺度 kernel／kriging PoC（未採用）；逐點 regression kriging 內插 PoC 與 variogram 診斷（非 point-in-time，未取代 baseline） |
| 04 | **AVM**（P1、P2；H3、MLE） | M0 可比中位數、M1 Ridge、M2 樹模型在時間、空間、時空留出下比較；主指標 MAPE（附 MAE），依稀疏度分組報告；MLflow 紀錄；95% 區間由 `publish` 閘門檢查涵蓋率 | 🟡 單一模型（成屋、預售、租金）已發布，2026-12-22 起納入樓層：MAPE 成屋 13.7%（n=44,756）、租金 13.8%、預售 12.6%，沒給樓層時 14.8%／14.1%／13.4%（2025-01 至 2026-12 四個測試期，見 [README](../README.md#估價誤差)）；依稀疏度分組與車站、村里人口等地點特徵見[地點特徵研究](../research/location_features.md)（研究，未上線）；擴充暫停至 P2c，下一項為捷運距離特徵 |
| 05 | **Agentic Self-service Analytics**（P1–P4；H1） | Typed tools + AnalysisPlan + validator + DashboardSpec renderer；Agent Mode 可完成 §1 的範例 prompt | 🟡 落釘多輪問答、題庫與證據面板（見 [Phase Path](phase-path.md#p0b-落釘多輪問答)）；`create_chart` 出圖（折線、長條、直方、散點，圖表與回答共用 `revision`）；白話解讀＋validator（P2d）、路名與地標解析（P2b，暫停的例外）、區域篩選（P3）與完整 DashboardSpec 待做；擴充暫停至 P2c |
| 06 | **Advanced Research & Agent Eval**（P4；H1、H3） | 前瞻展望：DiD 事件研究驗證「區域相對同縣市表現」，回測勝過 baseline 才上線；GNN／時空模型 ablation；約 100 題 spatial agent benchmark，比較不同 agent 設計 | 🟡 題庫 88 輪（Pydantic Evals、Qwen replay CI），已比較 Luna 與本機 Qwen；事件研究先導（P2-R）完成但未通過，P3 不加展望欄；GNN ⏸ |

**目前焦點：M01、M02 收尾。** P0a／P0b 已打通地圖 → 問答 → 圖表，P2a 已把資料段接回 dbt；接下來擴充入口。順序：P2a dbt Silver ✅ → P2-P 公開站彙總化（∥ P2-R 事件研究先導）→ P2b 路段＋地標問答 → P2c 收尾 → P2d 白話解讀＋validator → P3 區域篩選＋前瞻展望 → M04 捷運距離特徵。M04、M05 擴充暫停至 P2c（修 bug 與 P2b 的地標、路名問答除外）。實作順序與驗收見 [Phase Path](phase-path.md)。

## 5. 技術選型

| Layer | 已採用 | 規劃 | 延後 |
|---|---|---|---|
| 環境 | Python 3.12、uv | | |
| Storage / Engine | Parquet、DuckDB、dbt-duckdb（`external` 產出 Parquet）、Polars | DuckDB Spatial、H3 | GeoParquet |
| Orchestration | scripts + systemd user units、每日 dbt build（systemd timer） | | Dagster |
| DQ | dbt tests、pytest | Pandera | |
| Spatial | NLSC 界線、GeoPandas、Shapely、pyproj | PySAL（Moran／LISA） | PyKrige／GSTools |
| ML | scikit-learn（單一模型）、MLflow（本機 SQLite） | LightGBM／CatBoost | PyTorch Geometric |
| Agent | LangGraph、Pydantic、pydantic-ai（落釘問答的模型呼叫：本機 Qwen、Pi／Luna）、Pydantic Evals（題庫評測）；LangSmith 只用來關閉 tracing | | |
| Serving / UI | FastAPI、Jinja2、MapLibre、固定 SVG 圖表元件 | | Vega-Lite、PMTiles、deck.gl、DuckDB-WASM |

新增依賴前先確認它服務哪個里程碑；不要一次裝齊整份清單。

## 6. Scope guard：避免發散

開始任何工作前，先回答四個問題：

1. **對應哪個架構節點（①–⑨）和哪個里程碑？** 無法對應就先停下來問使用者，或記到 §8 的 backlog。
2. **是否屬於目前焦點里程碑？** 若要跳到後面的里程碑（例如 M01 還沒完成就做 agent 或 GNN），要先經使用者同意。
3. **新增資料來源或模型時：** 它服務哪個特徵、哪個評估？Tier 2 資料要先有 ablation 計畫；新模型要先有能勝過的 baseline 和評估協定。
4. **服務哪位使用者、展現哪項能力？** 對應 P1–P4 的決策與 H1–H3 的能力；只服務一方要說明理由（§1 取捨規則）。

Session 結束時：

- 若有節點或里程碑狀態改變，更新 §2 的圖示和 §4 的狀態欄。
- 重要決策或取捨記到[決策紀錄](decision-log.md)（一行，附日期），並更新 §8 的有效決策摘要。
- 研究結果寫在 `research/`，並從這裡連結過去；這份文件只放摘要。

## 7. 待決事項

- **MOA／TGOS 批次授權與額度：** 正式啟用條件見 `research/overnight-address-geocoding.md`。公開實例改為只顯示彙總後風險縮小，但該實作（P2-P）程式完成、尚未上線；上線前公開 demo 仍送出 MOA 定位的逐筆點，屬已知風險。
- **都市計畫分區圖與國土利用圖資：** 免費圖層目前找到臺北、新北的都市計畫分區圖，以及 18 縣市的非都市分區圖（112 年），授權允許再散布，但須標示來源。全國都市計畫圖層與國土利用現況圖須付費，歷史版本未找到。暫不付費；需要查詢「沒有成交的土地」時再決定。
- **新聞與政府公告：** 中央社與 ETtoday 的條款已讀，用途限非商業，中央社禁止引用全文。內政部、臺北市、新北市與央行 feed 的條款未查，公開使用或交給 LLM 抽取事件前要查完。P2-R 的人工事件表只記名稱、日期與連結，不受影響。

已結案（2026-12-16）：MVP 地理範圍定為臺灣本島 19 縣市、近 10 年；地址為區間門牌的成交無法辨識棟，按路段統計；門牌 precision 分 `building`／`road_center`（同座標被 5 棟以上共用）並記 `provider`；公開 demo 流量只有使用者本人與 recruiter，維持 OSM 官方 tile 並附 attribution，自架 PMTiles 進 backlog。

已結案（2026-12-21）：軌道車站採 NLSC，通車日存 dbt seed；22 個通車日中有 2 個只有維基百科來源（臺鐵新富、高雄輕軌 C9–C12）。村里人口、教育、所得的格式與授權已確認（政府資料開放授權條款第 1 版）；各期公布日未查，當特徵前要補。

## 8. 有效決策與 backlog

以下只列目前仍有效的決策，完整歷史（含已被取代者）見[決策紀錄](decision-log.md)。

**方向與流程**
- 2026-11-28：本文件為北極星；Dagster 延後，以 scripts + systemd 運作。
- 2026-11-29：地圖、圖表、Agent 共用查詢範圍與證據；以 [Phase Path](phase-path.md) 管理實作順序與驗收。
- 2026-12-13：審閱加入長期投資者 P4。
- 2026-12-16：雙終極目標與取捨規則（§1）；近 10 年定位；焦點改為 M01、M02 收尾，M04、M05 擴充暫停至 P2c；P0a 已移除。
- 2026-12-21：P2-R 事件研究先導改與 P2b 平行（原訂與 P2a 平行，未開工）。
- 2026-12-22：P2-R [未通過](../research/event_study_pilot.md)（9 件事件僅 2 件走勢平行），P3 不加「事件驅動的相對展望」欄。

**資料與定位**
- 2026-12-03：M01 以門牌為主，地號中心點暫停（`house-pricing-moa-history` 於 2026-12-16 停用）；門牌失敗列延後 300 秒、同列 3 次後標 unknown。
- 2026-12-03：MOA 寫入門牌定位時以 `location_key` 和 NLSC SHA-256 記錄落里；門牌佇列先爬 P0b 合格成交。
- 2026-12-10：MOA 以棟為單位查詢（去樓層、保留 `號之N`），點位須落在門牌行政區；租賃主表入列。
- 2026-12-10：預售屋與成屋分開統計；非一般交易（親友、急買急賣等）從訓練、驗證與落釘統計排除。
- 2026-12-22：非一般交易的關鍵字補上親屬、朋友、凶宅、法拍、急售與向政府機關承購；親屬間原價讓渡預售契約的成交保留。
- 2026-12-16：空間層級 棟 → 路段 → 行政區（路段取自門牌字串）；里降為內部基礎設施。
- 2026-12-16：dbt 成為 DE 主幹，點位每日 build（取代 2026-12-03 每次動作即時讀取）。
- 2026-12-17：門牌 key 的路段數字統一為國字（`2段`／`２段` → `二段`）。
- 2026-12-18：Silver 由 dbt 建置（`scripts.build_silver`），app 讀 `CURRENT` 指向的 build，`revision` 為 build ID；`CURRENT` 只在 dbt build（含 data tests）通過後移動，app 不需重啟。
- 2026-12-18：成屋、預售、租賃共用一個 candidates macro，只有市場參數不同；訓練改讀 app 的預售登錄。
- 2026-12-18：MOA 以一次唯讀拍攝匯出 Parquet 並記 SHA-256，不複製 SQLite，也不用 DuckDB sqlite extension 讀取。
- 2026-12-21：`fct_deals` 帶出實價登錄的分區原文與粗分類 `zone_group`；成屋、預售約 99% 有值，租賃不足，不做分區統計。
- 2026-12-21：捷運、輕軌、臺鐵、高鐵車站位置採 NLSC 開放資料，不用 TDX；通車日與核定日人工查證，存 dbt seed（`rail_segments`、`rail_stations`）。來源盤點見 [context-sources](../research/context-sources.md)。
- 2026-12-21：都市計畫分區圖暫不付費取得，先用成交自帶的分區（§7）。
- 2026-12-21：新聞與政府公告 RSS 每小時（央行與新北市都更每天一次，失敗則每小時重試）收集到本機 `data/news/rss.sqlite`（`scripts.fetch_news_rss`），只收集，不接 app、LLM 或模型；臺北市公告欄只存不動產公告。Tier 2 且不在目前焦點，為使用者要求的例外。
- 2026-12-21：以 dbt manifest 與 Python 依賴宣告生成 [完整流程](data-flow.md)、[dbt DAG](dbt-lineage.md)；CI Lineage 檢查差異，通過後才執行 Test（pytest），兩者皆為 main 的 required checks；使用限定本 repo 的 fine-grained PAT 回寫同 repo PR，fork PR 提供 artifact。
- 2026-12-22：PR 只改 `docs/` 或根目錄的 `.md` 時，CI 只跑會讀文件的測試（`tests/conftest.py` 的 `DOC_TESTS`）；其他 PR 與 push 到 main 一律全跑。

**服務與公開**
- 2026-12-03：P0b 以 NLSC 村里界作第一個空間單位，村里年度中位數門檻 `n ≥ 5`；選里面板將在路名搜尋上線時換掉。
- 2026-12-10：落釘摘要與問答涵蓋臺灣本島 19 縣市（新竹市、嘉義市以全市計），離島不支援；`/api/pin-investigation` 維持雙北。
- 2026-12-15：公開 demo 經 Cloudflare named tunnel 架在 homelab；公開實例只用本機 Qwen；對話留在記憶體，上限 500 個。
- 2026-12-15：落釘問答每輪寫入本機 `data/p0b/chat_traces.sqlite`（含原文與座標，0600、不進 Git）。
- 2026-12-16：公開實例只顯示彙總，關閉逐筆點位與 `/api/deals`（取代 2026-12-15 的公開逐筆點例外；P2-P 實作）。
- 2026-12-22：公開實例可顯示棟的彙總；每個統計值各自 n ≥ 5，棟不給價格分布。公開站彙總化提前為 P2-P，排在 P2b 之前。
- 2026-12-22：公開站地圖取近 36 個月、500 公尺方格；圖表中 1–4 筆的組不顯示，散點改分組中位數，全部在伺服器遮蔽。
- 2026-12-22：地標與路名由落釘問答解析（模型只認名稱，座標查本機地標表），列為 M05 暫停的例外，放在 P2b；不另做地標搜尋介面。
- 2026-12-17：公開 demo 上線於使用者網域的子網域（apex 留給作品入口）；公開實例 systemd user unit 綁 8000，私人實例預設 8001。單一實例啟動峰值 6.71 GiB。**更正（2026-12-18）：** 此為改版前實測；P2a 新程式實測峰值 1.07 GiB、常駐 0.92 GiB（換 build 後約 1.1 GiB）（舊 :8000 峰值 6.26 GiB、常駐 3.44 GiB）。兩個實例可同時執行：各約 1.0 GiB，峰值約 1.1 GiB（2026-12-18 併行實測）。
- 2026-12-18：雙北落釘調查移除（`/api/pin-investigation`、舊估價模型與訓練包）；落釘概覽與問答以全臺本島為範圍，取代 2026-12-10 「`/api/pin-investigation` 維持雙北」。
- 2026-12-18：地圖與村里面板改讀 Silver build（`TransactionCohort` 移除）；村里中位數改為萬元／坪，清理規則與問答相同，數字與舊 元/m² 面板不再可比。

**模型與評估**
- 2026-11-24：行政區尺度 kriging 未採用（`research/spatial_valuation_poc.md`）。
- 2026-12-06：MLflow 以本機 SQLite 紀錄；champion 人工 promote，serving 只讀結構化 JSON。
- 2026-12-10：[單一模型](../research/single_model.md)：成屋、預售、租金共用一組樹，類型是一個變數。
- 2026-12-14：估價區間為 95%，以模型截止後簽約的成交校準，`publish` 閘門要求涵蓋率 92–98%；模型檔 schema 2。
- 2026-12-16：M04 主指標改為 MAPE；SAR／SEM／MGWR 與 kriging 回測 ⏸；捷運距離特徵排在 P2c 後。
- 2026-12-18：單一模型登錄於 MLflow（`valuation-single`，version 1 為 champion）；`app.p0b --hedonic-registry` 讀 champion，與 `--hedonic` 互斥；`/api/ask` 每次估價寫入一筆彙總監測（無座標、非準確度），為 M04 暫停期間的例外。
- 2026-12-21：單一模型加入樓層與總樓層並放大（400 棵、255 葉，成品 schema 3），樓層選填，沒給時用較寬的區間；公開站改讀 MLflow champion，registry 在沙箱內唯讀，監測移到 `data/p0b`。`verify` 的對照改為前一版線上設定，三類都以 MAPE 判定。為 M04、M05 暫停期間的例外。

**Agent 與問答**
- 2026-12-10：落釘開放自由輸入與多輪追問；模型只輸出要改的條件，SQL 由程式產生。
- 2026-12-13：`create_chart` 白名單（折線、長條、直方、散點），圖表與回答共用 `revision`；缺期與樣本不足不補零。
- 2026-12-14：落釘概覽以年度平均單價分列成屋與預售屋；投資散點先限圖釘半徑，再依 500 公尺方格分組。
- 2026-12-22：落釘概覽走勢圖的色帶為成屋當年 P10–P90 單價（n ≥ 5），取代同日稍早的最低到最高單價。
- 2026-12-15：未指定期間從 2017 年起；圖表未指定粒度時按年。
- 2026-12-15：模型呼叫經 pydantic-ai（本機 Qwen、Luna 經 `PiModel`），題庫由 Pydantic Evals 執行，CI 回放本機 Qwen 錄製回覆；私人實例預設 Luna。
- 2026-12-16：原則 4 改寫（LLM 不產生、不計算數字）；核心指標 v1；前瞻只估區域相對表現，以事件研究驗證。
- 2026-12-17：落釘問答每輪可 👍／👎，👎 可選 5 種原因（選填）與文字，存 `chat_traces.sqlite` 的 `feedback` 表，每輪一列（M05 暫停期間的例外）。
- 2026-12-21：白話解讀＋validator 排為 P2d（P2c 之後、P3 之前）；模板答案保留，解讀沒通過 validator 就不顯示；`LLMJudge` 只用於離線評測。
- 2026-12-21：白話解讀在公開與私人實例都用本機 Qwen，查詢結果不送雲端模型；私人實例的問題理解仍預設 Luna。

**Backlog（已想到、但不在目前焦點）**
- 資料：土地交易（298,373 列，22.7%）進地圖與估值、地號中心點恢復、建商資料源、議價空間（掛牌資料）、去化率（庫存資料）、房價負擔能力（利率與所得）、實價登錄補回 2012 年（M5 開工時）。
- 空間與模型：SAR／SEM／MGWR 與 kriging 往前時間回測（重開條件見 M03）、M5 的 1–2 年行政區預測、GNN、Sentinel-2 綠覆率。
- 產品：持有情境試算與 5–10 年歷史持有報酬分布、商圈情報（另一條產品線）、估價 95% 區間的白話用詞（「同類房子多半成交在 L 到 U」）、👎 回饋轉題庫候選（目前人工查 `feedback` 表）。
- 前瞻：LLM 事件抽取規模化（先導用人工事件表）；捷運 event study 併入事件研究。
- Serving：自架 PMTiles（以 GeoParquet 為中間產物）、Vega-Lite。

## 相關文件

- [決策紀錄](decision-log.md) · [Phase Path](phase-path.md)
- [開放資料深度探索與 infra 藍圖](../research/real-estate-open-data-deep-dive.md)
- [時空估價研究](../research/taiwan-housing-spatiotemporal-valuation.md)
- [單一模型](../research/single_model.md) · [樹模型估價評估](../research/tree_valuation.md) · [全臺成屋時序回測](../research/national_resale_backtest.md)
- [空間估價 PoC](../research/spatial_valuation_poc.md) · [逐點 kriging PoC](../research/point_kriging_poc.md) · [PyCaret baseline](../research/pycaret_ml_poc.md)
- [本機 Qwen 落釘問答 PoC](../research/local_qwen_pin_poc.md) · [村里界研究](../research/nlsc-village-boundaries.md)
- [MOA geocoding 長跑](../research/overnight-address-geocoding.md) · [TGOS 試點](../research/tgos-geocoding-pilot.md) · [MOA 地號查核](../research/moa-parcel-pilot.md)
