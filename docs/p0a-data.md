# P0a 資料層：固定切片與季度統計

> P0a 服務（`app.p0a`）已於 2026-12-16 移除；`scripts.p0a_data` 仍供 `scripts.p0b_data` 使用。下文「地圖服務的即時讀取」描述的是已移除的服務，保留供查閱。

`python -m scripts.p0a_data` 使用現有 dbt staging SQL、DuckDB 與 MOA SQLite 的唯讀交易。`pin` 從同一讀取交易匯出兩張表到新目錄，保存 SHA-256；不碰共用匯出檔或呼叫外部服務。目錄已存在時拒絕覆寫。摘要執行時重新驗證兩個 hash；成交 Parquet hash 也在輸出中，重跑時須核對它與原值相同。

## 地圖服務的即時讀取

- `app.p0a` 讀取 [MOA 定位批次清單](../scripts/moa_location_releases.txt) 中已匯入的成交，依下方的交易類型與單價口徑選出 2022–2026 年臺北市中山區資料。LVR Parquet 的交易日期與單價在服務啟動時準備一次，留在記憶體中的私有 DuckDB；不寫入任何服務用的暫存或快照檔。
- 每次開頁或問答，服務在單一唯讀交易中取得已提交的 `address / matched` 定位座標（依 `source_release_id, source_row_id` 排序），再與固定的交易集合接合。未定位、parcel 與尚未提交的列不進入結果；分母仍保留未定位列。結果未改變時沿用同一版本，不重算。
- `revision` 是服務實例、查詢日期（P0b）與排序後定位輸入的 SHA-256，供頁面核對資料版本。
- 地圖與季度單價使用有效單價且匹配門牌的成交，季度按各年同季合併。逐筆座標只供私人地圖使用，不寫入日誌或錯誤訊息。

## 重跑原始單一批次切片

```sh
release=sha256-bfce4e0256476e41bdc7245a8b574a0a9aca4f95c6d6d6e0f667a52a678c555e
main="data/parquet/moi_lvr/sales_history/season=112S1/$release/main.parquet"
snapshot=data/geocoding/moa-locations/p0a-112s1-release-snapshot
.venv/bin/python -m scripts.p0a_data summary "$main" "$snapshot" "$release"
```

本機快照不進 Git；`pin` 只匯出指定 release 的來源關聯與其引用的定位資料。建立**新**快照時，以 `python -m scripts.p0a_data pin <尚不存在的目錄> <release_id>` 從目前 SQLite 唯讀取資料；新快照不保證與此結果相同。快照含精確座標，須保留在私人本機，勿提交或公開。工具不輸出地址、逐筆成交或座標。

## 口徑與核對

- 固定 release 的臺北市中山區、2022 年、`房地(土地+建物)`，只留可解析且大於零的有限申報單價。民國交易日期依七位數解析；無效日期與該年無效單價另計。
- 來源列先以 `(source_release_id, source_row_id)` 接來源關聯，再依 `location_key` 接定位；鍵重複時失敗。分母保留未定位列，但先排除無效單價；結果另列出排除無效單價前的範圍內筆數。僅 `address/matched` 納入價格與覆蓋率分子。
- 單位 NTD/m²。空季度 `n=0`、中位數 null；單一 release 並非完整年度市場資料，結果只是該 release 的已定位成交描述，不是估價或因果結果。歷史首次公開時間未驗證。

（歷史驗收，2026-12-03 離線 pin 快照；離線 `summary` 路徑仍可用，服務已不讀取快照。）指定 release 的本機快照核對：release 如上；成交 Parquet SHA-256 `fb8945565f01d0e55e7a48b2303e983185484d2aee5efbab6f07fdfca8ed15f9`；geocode SHA-256 `706ca6027f96ed9345b7944f37b2fa6bccbeb41023fb5fd1ca78daaf5d85f597`；links SHA-256 `55581ecc23a817eea10d93b9458aa62b9c23af27320a12d71df8e7a2e03388d4`。符合條件 350 筆，address/matched 347 筆（99.14%）；四季 `(n, 中位數)` 為 `(1, 153780)`、`(3, 178743)`、`(11, 199933)`、`(332, 199378.5)`。重跑一致，並以獨立 Polars 過濾、join、分季聚合核對。樣本量低及 release 期間限制下不可解讀為全年市場趨勢。

```sh
uv run --with pytest python -m pytest -q tests/test_p0a_data.py tests/test_parquet_dbt_pipeline.py
```

## P0b 資料（與 P0a 切片分開）

`app.p0b` 讀取 `CURRENT` 指向的 Silver build，不直接讀 MOA SQLite；換版後自動重新載入，`revision` 是 build ID。地圖、成交明細、落釘摘要與問答讀同一個 build。NLSC 村里界在啟動時驗證 SHA-256 並準備一次，用來判斷圖釘所在的行政區。村里的選取面板、固定問答與 `/api/villages`、`/api/scope`、`/api/chat` 已於 2026-12-24 移除。

**三種「已定位」計數的單位不同。**（1）`geocode_moa_locations --status` 的 `matched` 是 distinct 門牌（`locations`）。（2）經 `source_links` 連到這些門牌的成交列；同一門牌可對多列。（3）`/api/overview` 的 `count` 是 Silver build 中已定位的成屋成交：私人實例取 2022–2026 年，公開站只計近 36 個月且所在 500 公尺方格至少 5 筆的成交。2026-12-24 的 build 依序為 211,589 與 115,429 筆。

**村里快取（`location_villages`）。** MOA 寫入器在門牌（address）定位為 `matched` 的同一個 SQLite 交易中，以已驗證的 NLSC SHA-256 寫入 `location_villages(location_key, boundary_sha256, longitude, latitude, village_code, status)`，status 為 `assigned`／`no_hit`／`multiple`／`unnamed`。Silver build 把同一 SHA 且座標完全相同的快取帶進 `fct_located_deals` 的 `village_code`、`village_status`；其他列留空。

**門牌匹配索引與村里回填。** `locations_matched_address` 是 `locations(location_key, longitude, latitude, status, method)` 的 partial covering index（只收 `status='matched'` 且 `method='address'`），供村里回填使用；`--prepare`、`--execute` 啟動與 `--backfill-villages` 會建立。
- 離線回填（只寫本機，不呼叫 MOA）：`.venv/bin/python -m scripts.geocode_moa_locations --backfill-villages`。它取得寫入器的鎖、建立附加 schema、驗證界線後，分批為目前 SHA 缺漏或座標已變的門牌補上村里；其他 SHA 的列與所有狀態、用量列保持不動，重跑不會改寫已一致的列。界線無效或狀態不存在時直接以去敏訊息退出。
- 佇列優先序（只寫本機，不呼叫 MOA）：先停 MOA 寫入器，再執行 `.venv/bin/python -m scripts.geocode_moa_locations --prioritize`。P0b cohort 合格成交（衝突群組除外）背後的門牌設 `locations.priority=0`，其餘為 1；佇列依 `priority, rowid` 取列，同層維持原順序，不丟棄任何列。`priority` 是執行當下的快照，有新 release 進佇列後要重跑。名單與佇列完全對不上時不改任何值。
