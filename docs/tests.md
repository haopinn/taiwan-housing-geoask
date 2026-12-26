# 測試在保護什麼

<!-- Generated. To update: uv run --locked --extra p0b python -m scripts.generate_lineage (README lists what it needs) -->

每個測試檔一列，照資料流排。說明取自各檔開頭的 docstring，由寫測試的人維護；CI 只檢查本頁與它一致。何時會跑見 [CI 流程](ci.md)。

## 資料進來

| 測試檔 | 在保護什麼 |
|---|---|
| [test_backfill_lvr_sales.py](../tests/test_backfill_lvr_sales.py) | 回補的季度範圍頭尾都算，也會正確跨年；格式不對或起點晚於終點時拒絕。 |
| [test_download_lvr_sales.py](../tests/test_download_lvr_sales.py) | 下載的 ZIP 缺檔、欄數不對，或歷史季包沒有成屋主檔時不收；同一份檔案只存一次，存檔後損壞會被發現。 |
| [test_news_rss.py](../tests/test_news_rss.py) | 同一來源的每則新聞或公告只存一次，保留第一次看到的版本；一個來源壞掉不影響其他來源，可能漏收時會標示。 |
| [test_p0a_data.py](../tests/test_p0a_data.py) | 早期（P0a）的定位快照雜湊不符、鍵重複或經緯度對調時拒絕計算；資料列的順序不影響結果。 |
| [test_parquet_dbt_pipeline.py](../tests/test_parquet_dbt_pipeline.py) | 合成的 ZIP 能轉成 Parquet，再通過 dbt build 與 data tests，算出的行政區成交筆數正確；重跑轉檔不會重做。 |
| [test_update_lvr.py](../tests/test_update_lvr.py) | 每天抓新一期時，同一期只採一份（季包、補件後的前期檔、當期檔依序優先）；重跑不重抓，壞的一期不影響其他期，也不會洗掉原本能用的清單。 |

## 地址與定位

| 測試檔 | 在保護什麼 |
|---|---|
| [test_address_properties.py](../tests/test_address_properties.py) | 樓層不同或路段數字寫法不同，仍算同一個門牌；「之N」不同就分開，分不清樓層的寫法整串保留、不猜。 |
| [test_geocode_moa_locations.py](../tests/test_geocode_moa_locations.py) | 回傳地址相符、座標系正確，門牌才給座標；查詢不超過每日額度，中斷後接著做，結果不明的查詢不會重送；新一期還沒有座標的成屋成交排在最前面。 |
| [test_geocode_moa_parcels.py](../tests/test_geocode_moa_parcels.py) | 地號要與回傳的段名、母子號相符才給中心點與多邊形；限流、連續出錯或憑證失效就停下，憑證不會跟著轉址送出。 |
| [test_geocode_tgos.py](../tests/test_geocode_tgos.py) | TGOS 試點只採完全比對的座標；預設試跑不連網，正式查詢有間隔並沿用已查過的結果，被限流就停。 |
| [test_moa_district_guard.py](../tests/test_moa_district_guard.py) | 查到的點沒落在門牌所屬行政區時不給座標，改標待複查。 |
| [test_moa_floor_merge.py](../tests/test_moa_floor_merge.py) | 同一棟各樓層的舊紀錄併成一筆，成交連結不遺失，查到過座標的棟仍有座標；重跑不再改變。 |
| [test_moa_history_health.py](../tests/test_moa_history_health.py) | 地號歷史服務的健康檢查能認出座標系、中心點或多邊形有問題的結果，而且只讀不寫。 |
| [test_moa_rent.py](../tests/test_moa_rent.py) | 租賃檔與買賣檔分開存放，欄數或格式變了就拒絕；租賃門牌沿用已有的棟，新的棟才排進定位佇列。 |
| [test_moa_villages.py](../tests/test_moa_villages.py) | 門牌座標與所屬村里一起寫入，寫不成就一起退回；重跑補村里時，座標沒變的不重寫。 |
| [test_p0b_data.py](../tests/test_p0b_data.py) | 讀村里界時切掉離島龜山島，同一個里在本島的部分保留。 |

## 成交底表

| 測試檔 | 在保護什麼 |
|---|---|
| [test_pin_valuation_data.py](../tests/test_pin_valuation_data.py) | 七位數的民國日期每一天都讀得對，其他文字一律當作沒有日期。 |
| [test_rent_deals.py](../tests/test_rent_deals.py) | 只有一般的整戶住宅租約算進租金，社會住宅、分租與特殊關係都排除；單位是每坪每月，而且不影響買賣統計。 |
| [test_silver_build.py](../tests/test_silver_build.py) | dbt 算出的成交底表與凍結的舊 Python 結果逐列一致，同一份輸入重建會得到相同結果；建置失敗不會換掉使用中的版本；每日新批次只給網站用，不進估價訓練。 |
| [test_silver_functions.py](../tests/test_silver_functions.py) | 用隨機文字比對：dbt 清理文字、數字、民國日期、屋齡與樓層的結果都與 Python 規則相同；使用分區的分類不受「原屬」分區影響。 |
| [test_special_notes_z3.py](../tests/test_special_notes_z3.py) | 用 Z3 證明特殊交易的備註規則：清單內的一般備註怎麼組合都不會誤判，最初核准要排除的仍然排除；dbt 的判斷與規則一致。 |

## 估價模型

| 測試檔 | 在保護什麼 |
|---|---|
| [test_hedonic_model.py](../tests/test_hedonic_model.py) | 線性迴歸（Ridge）算得出已知的影響方向與大小；沒勝過中位數或資料太少就不發布，截止日後的價格不影響模型。 |
| [test_pin_mlflow.py](../tests/test_pin_mlflow.py) | 模型登錄後要升為 champion 才會上線，可以退回前一版，內容被改過就拒用；估價監測按天累計次數與區間寬度。 |
| [test_tree_evaluation.py](../tests/test_tree_evaluation.py) | 估價模型只用估價日前已公開的成交訓練與校準；沒通過驗證的類型不開放，成屋沒過就整個不能發布。 |
| [test_tree_model.py](../tests/test_tree_model.py) | 成屋、預售、租金共用一個模型，價格水準互不影響；匯出成 JSON 後預測與 scikit-learn 一致，沒見過的行政區或缺必要欄位時拒絕。 |
| [test_tree_serving.py](../tests/test_tree_serving.py) | 網站給的估價與批次計算同值，區間一定包含估價；沒給樓層時區間較寬並提醒補上，沒通過驗證的類型會說明不開放。 |

## 研究回測

| 測試檔 | 在保護什麼 |
|---|---|
| [test_event_study_pilot.py](../tests/test_event_study_pilot.py) | 事件研究找得回已知的漲幅，沒有變化時不會算出漲幅；事件前走勢不平行的不採計，受影響的行政區不當對照組。 |
| [test_floor_extra_trees.py](../tests/test_floor_extra_trees.py) | 樓層文字讀成地面上最低的一層；比較樓層與 Extra Trees 時，每個設定都預測同一批成交，未公開的價格不影響預測。 |
| [test_location_data.py](../tests/test_location_data.py) | 村里人口、教育、所得與交流道、車站讀成一致的表，新舊格式的人口檔結果相同；每版資料都要有公布日與依據，缺了就報錯。 |
| [test_location_features.py](../tests/test_location_features.py) | 區位特徵只用估價日當天已通車的車站與已公布的資料；比較各組特徵時，每個設定都預測同一批成交。 |
| [test_national_resale_backtest.py](../tests/test_national_resale_backtest.py) | 全國成屋回測看不到目標的成交價，也只用預測當時已公開的成交；附近地點不足時不給空間預測，地圖不顯示樣本太少的行政區。 |
| [test_national_resale_data.py](../tests/test_national_resale_data.py) | 全國成屋研究快照排除特殊關係、解約、版本衝突與沒有座標的成交，公開日算成交後 90 天；不改動來源，也不覆寫既有快照。 |

## 統計與圖表

| 測試檔 | 在保護什麼 |
|---|---|
| [test_analysis_more.py](../tests/test_analysis_more.py) | 屋型、總價分布、同區比較、屋齡與新成屋占比的答案和人工算好的一致；樣本不足時不給統計值，附上的 SQL 重跑會得到同樣筆數。 |
| [test_analysis_query.py](../tests/test_analysis_query.py) | 成交筆數與中位數和人工算好的答案一致，附上的 SQL 重跑會得到同樣筆數；樣本太少不給中位數，預售與特殊交易不混入成屋統計。 |
| [test_chart_regions.py](../tests/test_chart_regions.py) | 各行政區與 500 公尺方格的房價年均漲幅、租金報酬率和人工算好的一致；不到 20 筆的不列入並註明原因，只採用資料完整的年份。 |
| [test_charts.py](../tests/test_charts.py) | 直方圖、走勢與散點圖的數字和人工算好的答案一致；不安全或寫錯的公式在查詢前就拒絕。 |
| [test_pin_overview.py](../tests/test_pin_overview.py) | 落釘後的摘要和問答算的是同一批成交：1 公里內、2017 年起、有座標的成屋；預售屋另列一條。 |

## 問答

| 測試檔 | 在保護什麼 |
|---|---|
| [test_agent_designs.py](../tests/test_agent_designs.py) | 多步驟問答的比較：計分程式看得出單位、範圍、屋型與期間說錯，查詢次數有上限，中斷後可以接著跑。 |
| [test_analysis_chat.py](../tests/test_analysis_chat.py) | 多輪對話每次只改使用者說到的條件，不支援或失敗的問題不動原本的查詢；每個回答都附八項依據，座標不送給外部模型。 |
| [test_chart_chat.py](../tests/test_chart_chat.py) | 追問只改圖表被提到的部分，其他還適用的設定保留；做不出來的圖會說明原因，並保留上一張圖的設定。 |
| [test_chat_feedback.py](../tests/test_chat_feedback.py) | 每一輪問答只留最後一次評分，也只能評有紀錄的那一輪；格式不對或跨站的請求會拒絕，回饋文字不寫進 log。 |
| [test_chat_trace.py](../tests/test_chat_trace.py) | 每一輪問答都留下問題、模型訊息、步驟與 SQL，失敗的也留；紀錄寫入失敗時仍照常回答。 |
| [test_golden.py](../tests/test_golden.py) | 問答題庫每一題的預期答案都是程式做得出來的查詢條件，題號不重複；寫錯的題目會被點名。 |
| [test_llm.py](../tests/test_llm.py) | 模型回覆格式不對只重試一次，逾時、截斷或換成別的模型都算失敗；外部模型在沒有工具與金鑰的環境執行，錯誤原文不外洩。 |
| [test_local_qwen.py](../tests/test_local_qwen.py) | 本機 Qwen 判讀出的期間、半徑、市場與樓層，一律以問題原文為準；問每坪不會答成整戶總價；有衝突只重試一次，不會覆寫已存的條件；問總價不會答成每坪；過去漲跌、租金行情與「比行政區貴嗎」不誤拒，點名其他地方仍拒答。 |
| [test_qwen_replay.py](../tests/test_qwen_replay.py) | 重播錄好的本機 Qwen 回覆，以前答對的題目現在仍要答對；提示詞、格式或取樣參數改了就要重錄，退步的重錄要明確接受才會取代基準；離題、攻擊與點名其他地方的題目一律要拒答，不能用接受退步放寬。 |
| [test_suggestions.py](../tests/test_suggestions.py) | 建議問題按下去一定答得出來，而且不呼叫模型；過期的建議走一般流程，模型挑選失敗時改用程式的順序。 |

## 網站與公開範圍

| 測試檔 | 在保護什麼 |
|---|---|
| [test_analysis_page.py](../tests/test_analysis_page.py) | 問答頁的必要元件都在，頁面程式不用會插入 HTML 的寫法；公開版頁面沒有單筆成交的入口，隱藏的分組會標明「少於 5 筆」。 |
| [test_deals.py](../tests/test_deals.py) | 點地圖上的一點會列出該點的所有成交，新的在前；缺的欄位不顯示也不猜，出錯時不洩漏路徑。 |
| [test_demo.py](../tests/test_demo.py) | demo 的數字和它自我檢查的預期一致；地圖、落釘與問答讀同一個版本，換版時一起換，同一次請求不會混到兩版。 |
| [test_p0b_service.py](../tests/test_p0b_service.py) | 地圖跟著上線的版本更新，沒有可用版本時回報錯誤、不洩漏路徑；其他網站送來的請求會拒絕；已移除的村里與舊落釘入口不會再回應。 |
| [test_public_site.py](../tests/test_public_site.py) | 公開網站不送出單筆成交：不到 5 筆就不給價格統計；放進誘餌成交實測，它的地址、總價與位置不出現在任何回應。 |

## 文件與 CI

| 測試檔 | 在保護什麼 |
|---|---|
| [test_ci_scope.py](../tests/test_ci_scope.py) | 只改文件的 PR 只跑會讀文件的測試，其他改動一律全跑。 |
| [test_docs.py](../tests/test_docs.py) | 公開文件之間的連結沒有斷；每一份自動產生的頁面，CI 都會檢查、上傳並回寫。 |
| [test_lineage.py](../tests/test_lineage.py) | dbt 依賴、Python 依賴或問答流程改了而頁面沒更新，檢查就會失敗；CI 設定有畫不出的內容、測試檔沒寫說明時會報錯。 |
