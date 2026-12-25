# LangGraph 問答流程

<!-- Generated. To update: uv run --locked --extra p0b python -m scripts.generate_lineage (README lists what it needs) -->

使用者在地圖上放圖釘，用自然語言詢問附近的房價。同一段對話會沿用前幾輪的條件；條件存在記憶體；服務重啟或對話太多時，舊對話就不能接續。

節點出錯時，這一輪中止並回報錯誤，不會產生回答。

圖取自 [app/analysis_chat.py](../app/analysis_chat.py) 編譯後的 graph。虛線是條件分支，每一輪只走其中一條。

```mermaid
graph TD;
	__start__ --> interpret;
	create_chart --> respond;
	interpret --> merge;
	merge -.-> create_chart;
	merge -.-> query;
	merge -.-> respond;
	query --> respond;
	respond --> __end__;
```

## 節點

說明取自各節點的 docstring。

| 節點 | 做什麼 |
|---|---|
| `interpret` | 呼叫語言模型，把問句轉成要改的查詢條件；問預算能買到幾成、每年成交幾筆時，再由固定規則改正。按建議問題時直接用它附帶的條件，不呼叫語言模型。 |
| `merge` | 把改動併入前幾輪的條件。不支援的問題設 `unsupported`，缺必要條件或條件不適用設 `clarify`。 |
| `query` | 依條件查成交統計或估價，查到設 `answered`；圖釘不在臺灣本島設 `outside`。 |
| `create_chart` | 依條件查資料並產生圖表，成功設 `answered`；圖表設定無效設 `clarify`，並還原上一輪條件；圖釘不在臺灣本島設 `outside`。 |
| `respond` | 依 `status` 套用固定模板寫出回答，不呼叫語言模型。 |

## 例子

產生本頁時實際執行 graph 的結果；語言模型與資料查詢以固定值代替。

| 問句 | 走向 | status | 回答 |
|---|---|---|---|
| 這附近最近一年的房價和成交量是多少？ | interpret → merge → query → respond | `answered` | （依查詢結果填入模板） |
| 畫這附近每年的單價中位數折線圖 | interpret → merge → create_chart → respond | `answered` | （依查詢結果填入模板） |
| 估算這附近25坪、屋齡20年大樓的合理成交價。 | interpret → merge → respond | `clarify` | 估價還需要：幾房。 |
| 明年這裡會漲嗎？ | interpret → merge → respond | `unsupported` | 只提供歷史成交統計，不預測未來價格。 |
| 這附近最近一年的房價和成交量是多少？（圖釘在海上） | interpret → merge → query → respond | `outside` | 這個位置不在目前支援的範圍（臺灣本島）。請把圖釘移到本島陸地上再問。 |
| 畫這附近單價除以幸運數字的折線圖 | interpret → merge → create_chart → respond | `clarify` | 公式不能使用「lucky_number」；可用欄位：age_years、area_ping、rooms、total_wan、price_wan_ping、price_cagr、gross_rental_yield、rent_per_ping。請調整圖表設定後再問，上一張圖維持不變。 |

## 分支條件

`merge` 之後由這段程式決定走向：

```python
def route(state: dict) -> str:
    if state.get("status") in ("unsupported", "clarify"):
        return "respond"
    return "create_chart" if state["current"]["analysis"] == "chart" else "query"
```

[完整資料流程](data-flow.md)
