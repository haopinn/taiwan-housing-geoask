# MOA 門牌／地號中心點長跑

## 範圍與結果

`systemd/house-pricing-moa-locations.service` 處理 [`scripts/moa_location_releases.txt`](../scripts/moa_location_releases.txt) 固定的 16 份 `main.parquet`，來源檔不改寫。清單之後的新批次由 `scripts.update_lvr` 每日下載；服務每次啟動時，把其中尚無座標的成屋成交排到佇列最前面（2026-12-25 起）。新的預售與租賃只沿用已有座標，不排入。從 `土地位置建物門牌` 判定查詢種類，來源列以 `source_release_id` + `source_row_id` 保留。只向 API 送單一地址或地號，不送成交列、價格或註記。

- 完整、單一門牌走 `GeoCode_Soe/Geocode`。保留樓層與門牌子號；只做 NFKC 與去空白，不猜區間或清洗任意附註。`matched` 需要 `定位成功`、回傳地址正規化後與輸入相同、`wkid=4326`、座標軸／數值合理。這是門牌點，不是室內單位位置或測量精度的驗證。回應宣告成功且地址相符、但座標或 WKID 不通過驗證時，存 `review`、不存座標。MOA 已觀察到的 `定位失敗` 回應若未回傳座標欄位、並附有 TGOS 與 ESRI 未能定位的彙整資訊，也存 `review`，不視為 `no_match`。連續兩筆此類門牌異常會先冷卻再續查。缺欄位、未知狀態和其他無法辨識的回應仍會停等檢查；診斷只記錄驗證結果，不記錄地址或回應內容。
- 明確地號才走 `LandAddressToLocation_ring`，不先送門牌端點。裸段名使用同列可信的縣市／行政區；母號、子號與前導零保留。本島 `113Dec` / WKID 4326，未查證離島分區所以離島地號留作 `review`。地號一個 key 最多派一次，有效匹配才存 `parcel_center`；明確空結果為 `no_match`，拒絕或模糊結果為 `review`。不把地籍中心點當門牌位置。
- 空值 `excluded`；區間、缺行政區、共有註記、歧義等 `review`。這兩類不派送。門牌無匹配不轉查地號。

## 離線準備／監控

```sh
.venv/bin/python -m scripts.geocode_moa_locations --dry-run
.venv/bin/python -m scripts.geocode_moa_locations --prepare
.venv/bin/python -m scripts.geocode_moa_locations --status
.venv/bin/python -m scripts.geocode_moa_locations --export
```

`--dry-run` 只讀來源，不讀憑證、不寫資料、不連網。`--prepare` 一次性建立私有 `data/geocoding/moa-locations/state.sqlite3`，重跑不清除或重建狀態。目錄 0700，快取與 Parquet 0600。快取含必要查詢文字；日誌和輸出不留地址、token、URL 或回應全文。`--status` 是唯讀，顯示進度、最後 checkpoint、當日用量及冷卻。用 `--export` 在任何時間取得同一讀取快照的兩份 Parquet；佇列排空也會匯出：

- `moa_location_geocodes.parquet`：每個 `location_key` 一筆，包含 `method`、`status`、`wkid`、`longitude`、`latitude`、`checked_epoch`。只有 `matched`／`parcel_center` 有經緯度（x=經度、y=緯度）。
- `location_source_links.parquet`：每列來源恰好一筆，`input_status` 是固定的 `queued`／`review`／`excluded`；用 `location_key` 連 geocode 快照的最新狀態。

## 正式啟用條件

先取得 MOA 對門牌與地號批次用途、資料留存、來源及額度的確認；一次 HTTP 200 不代表批次授權。憑證預檢只確認 `.env` 是由服務帳號擁有的私有檔案（0600）、`MOA_API_TOKEN` 已設定、兩個固定端點各接受一次核准的測試查詢。測試也計入額度與間隔。輪替是安全建議，不是啟動條件；不比較歷史憑證，也不輸出憑證。兩個端點不重用瀏覽器 cookie、不跟隨重導，並開啟 TLS 驗證；地號端點沿用本機 CA bundle。

在 `.env` 設定 `MOA_LOCATION_BATCH_POLICY_CONFIRMED=yes`、`MOA_LOCATION_DAILY_CAP`（本次門牌／地號服務的兩端點合計 30,000 筆／日）、`MOA_LOCATION_INTERVAL`（至少 3 秒）。額度按台北時間日界計算。既有地號服務與本服務共用 token，但各自維護 3 秒間隔、狀態、checkpoint 與錯誤處理；不共用配額計數。未通過設定檢查時，`--execute` 結束且不發請求。

[農地圖台說明](https://map.moa.gov.tw/farmland/data/url.html)、兩個定位端點的 ArcGIS `rest/info` 及 [TALIS](https://talis.moa.gov.tw/talis/) 未見公布這兩個定位端點的 token 合計額度或頻率上限；這不代表沒有未公開的限制。30,000 是目前本機設定，不是公開證實的 token 上限。[農業資料開放平臺 FAQ](https://data.moa.gov.tw/question.aspx) 的會員額度適用該平臺列出的資料服務，不能套用到這兩個定位端點。

```sh
systemctl --user link "$PWD/systemd/house-pricing-moa-locations.service"
systemctl --user start house-pricing-moa-locations.service
systemctl --user show house-pricing-moa-locations.service -p ActiveState -p SubState -p Result
journalctl --user -u house-pricing-moa-locations.service -f
```

啟動驗收：`--status` 顯示當日嘗試數與持久化結果增加、成功結果才有座標；正常重啟後，既有 checkpoint 不重送，服務繼續派送並新增結果。

服務一次只查一筆，上一筆完成後至少等 3 秒。派送前先持久保存當日 debit 和 in-flight；失敗也計入額度。`429/503` 等暫時性回應按 `Retry-After` 或本機最短 300 秒退避。門牌可在明確暫時性錯誤後重試；地號不重試。地號回應若 `Status=true`、無例外訊息且結果為物件清單，但描述不符預期，該筆留為 `review`、不存座標，繼續下一筆；連續兩筆異常會持久化冷卻時間，冷卻後自動續查。當請求結果未知（如意外中止、逾時），標為 `unknown`，不自動補查。認證、TLS 或其他未辨識的回應契約仍會停止派送，亦不當成查無資料。此服務不會啟動或修改既有地號歷史服務。
