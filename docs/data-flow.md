# 資料流程

<!-- Generated. To update: uv run --locked --extra p0b python -m scripts.generate_lineage (README lists what it needs) -->

dbt 依賴取自 manifest；Python 流程依據 [依賴宣告](../scripts/generate_lineage.py)。

App 透過 `CURRENT` 讀取已通過 data tests 的 Silver build。訓練使用獨立的 training build，遵守 point-in-time 規則。模型發布與 MLflow Champion 提升需通過驗證，服務可在啟動時選用 JSON 或 Champion。門牌佇列可依既有 `CURRENT` 的成交重排優先序。

```mermaid
flowchart LR
    n0["FastAPI（app.p0b；CURRENT；私人 / 公開）"]
    n1["NLSC 行政界"]
    n2["MLflow Champion（pin_mlflow promote）"]
    n3["fetch_news_rss（每小時）"]
    n4["LVR 下載：每日新批次（update_lvr）與季度回補（download_lvr_sales / backfill_lvr_sales）"]
    n5["geocode_moa_locations（systemd 門牌定位）"]
    n6["build_silver：inputs.parquet（輸入檔清單）"]
    n7["dbt 單期 staging / mart（run_lvr_pipeline）"]
    n8["MOA 定位服務"]
    n9["MOA SQLite"]
    n10["新聞 SQLite（僅收集）"]
    n11["交易 Parquet（主檔與明細）"]
    n12["prepare_lvr_parquet / prepare_lvr_history"]
    n13["通過驗證的模型 JSON（publish）"]
    n14["Raw ZIP 與 release metadata"]
    n15["dbt 參考 seeds（rail_segments / rail_stations）"]
    n16["新聞與公告 RSS / CSV"]
    n17["dbt Silver（app 每日 systemd build / training）"]
    n18["build_silver：MOA 與歷史定位快照 Parquet"]
    n19["tree_model：訓練與評估（training build）"]
    n20["互動地圖與 Agent"]
    n0 --> n20
    n1 --> n0
    n1 --> n5
    n1 --> n18
    n2 --> n0
    n3 --> n10
    n4 --> n14
    n5 --> n9
    n6 --> n0
    n6 --> n17
    n6 --> n19
    n8 --> n5
    n9 --> n18
    n11 --> n0
    n11 --> n5
    n11 --> n6
    n11 --> n7
    n11 --> n17
    n11 --> n18
    n12 --> n11
    n13 --> n0
    n13 --> n2
    n14 --> n6
    n14 --> n12
    n14 --> n19
    n16 --> n3
    n17 --> n0
    n17 --> n5
    n17 --> n19
    n18 --> n17
    n19 --> n13
```

[詳細 dbt DAG](dbt-lineage.md)
