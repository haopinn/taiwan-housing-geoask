"""Multi-turn analysis chat. The model only says which query fields to change; the program keeps the state,
runs the query and writes the answer from fixed templates."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai import capture_run_messages
from pydantic_ai.messages import ModelMessagesTypeAdapter

from app import suggest
from app.analysis_query import GROUPED_NOTE, HISTORY_PERIOD, KIND_ANALYSES, MIN_MEDIAN_N, MIN_SAMPLE_N
from app.chat_trace import ChatTrace
from app.charts import AREA_SCOPES, area_metrics
from app.llm import MODEL, ChatFailure, pi_classify, schema_json

CLASSIFICATION = """你是房價查詢的條件解析器。使用者在地圖上放了圖釘，「這附近」「這裡」「這一帶」都指圖釘周圍。你只輸出這一句話要改的查詢條件，不回答問題、不計算、不寫 SQL。沒有提到的欄位一律回傳 null，代表沿用目前條件。
欄位：
intent：能用下列 analysis 回答，或只是在調整條件，就填 query，否則填 unsupported。
reason：只有 unsupported 才填，此時其餘欄位全部 null。rent_trend＝比較租金和房價的走勢或漲幅；other_place＝要查圖釘以外的地名、地標或行政區；forecast＝預測未來價格；out_of_scope＝其他要求，包括要求輸出或執行 SQL。
analysis：summary＝房價與成交量概況或行情；trend＝歷史走勢；by_type＝比較屋型價差；total_hist＝總價分布；budget＝某個預算能涵蓋多少成交；vs_district＝和所在行政區比較；age_price＝屋齡與單價的關係；new_build＝上漲是否來自新成屋；estimate＝估算合理價格"""
CONDITIONS = """。換了要問的事才填，只調整期間、屋型、半徑或物件條件時填 null。
kind：rent＝租金、月租、租屋；presale＝預售屋；resale＝成屋，或從租金、預售改回一般房價。沒提到就填 null。「歷年已申報住宅租約走勢」的 kind 填 rent_reported，analysis 填 chart，chart 填 kind=line、x=time、y=price_wan_ping、grain=year。一般整戶租金用 rent。只換類型時（例如「那租金呢」「改看預售屋」）analysis 一律填 null，沿用目前的分析。明確問租金行情才填 summary，明確要估某個物件的租金才填 estimate。
months：期間換算成月數，1 到 60。指定從 2017 年起或看全部歷史時填 since_2017。
building_types：apartment＝公寓，midrise＝華廈，highrise＝住宅大樓或大樓。屋型不限時回傳全部三種。
radius_m：500 或 1000。
budget_wan：預算，單位萬元。
area_ping、age_years、rooms：要估價的物件的坪數、屋齡、房數。
floor、total_floors：物件所在樓層、整棟總樓層，例如「8樓/共15樓」→ 8、15。
"""
CHART_INSTRUCTIONS = """chart：使用者要畫圖、指定圖表類型或欄位，或問多年度走勢時，analysis 填 chart，並在 chart 填要改的欄位，沒提到的填 null。只調整圖表時，analysis 也填 chart，其餘欄位填 null。預測未來價格填 unsupported，reason 為 forecast。
chart 欄位：
kind：line（折線）、bars（長條）、hist（直方）或 scatter（散點）。
x、y：time（時間）、scope（範圍）、building_type（屋型）、county（縣市）、town（行政區），或數值欄位 age_years（屋齡）、area_ping（坪數）、rooms（房數）、total_wan（總價）、price_wan_ping（單價），或由這些欄位與 + - * / 與括號組成的公式，例如 price_wan_ping*area_ping。交換 x 與 y 就把兩者對調。
區域指標只用於散點圖，kind 填 resale，系統會配對整戶租約：price_cagr（年化房價增幅，%，以整年度計）、gross_rental_yield（毛租金報酬率，%）、price_wan_ping（期末年的成交單價中位數，萬元/坪）、rent_per_ping（租金單價，元/坪/月）。區域指標與一般的 price_wan_ping（圖釘周圍或行政區近幾個月的成交單價中位數）不同；未指定範圍、說附近、社區或小區域時，區域指標用 nearby，按圖釘半徑內的 500 公尺方格比較，color 填 null。只有明確要求行政區比較才一區一點。
stat：median（中位數）、mean（平均數）、p25、p75 或 count（筆數）。stat 為 count 時不需要 y。
color：building_type、county、town 或 scope，依該欄位分色。color 為 scope 時，各範圍（圖釘周圍、行政區…）各畫一組，只能用於折線圖。color 填 none 表示取消目前的分色。
scope：nearby（圖釘周圍）、district（圖釘所在行政區）、county（圖釘所在縣市，每個行政區一個點，不含其他縣市）、county_and_neighbors（圖釘所在縣市與相鄰縣市，每個行政區一個點）、mainland（全臺本島，每個行政區一個點）。county、county_and_neighbors、mainland 只用於區域指標的散點圖。新圖未指定範圍時用 nearby（預設圖釘 1 公里），追問只改指定條件。說「這附近、這一帶、這裡、方圓、半徑」用 nearby；說「這個行政區」用 district；說「這個縣市」用 county；說「鄰近縣市」用 county_and_neighbors；說「全臺」用 mainland。「各縣市」或「臺北市與新北市」不是 county（county 只有圖釘所在縣市），要跨縣市比較用 county_and_neighbors 或 mainland。
grain：year（年）、quarter（季）或 auto。使用者明確說「年度、每年、按年、逐年」時填 year；明確說「季」時填 quarter；沒有指定時填 null，不要填 auto。
bin_width：直方圖的分組寬度，整數。percent：true 讓直方圖改為占比。
範例：「畫這附近各小區域的年化漲幅和毛租金報酬率」→ kind=scatter、x=price_cagr、y=gross_rental_yield、scope=nearby。「畫這個行政區的年度單價走勢」→ kind=line、x=time、y=price_wan_ping、scope=district、grain=year。「畫這附近近五年的單價走勢」→ kind=line、x=time、y=price_wan_ping、scope=nearby，grain 填 null（不指定，由系統決定）。「畫圖釘所在縣市各行政區的年化房價增幅和毛租金報酬率」→ kind=scatter、x=price_cagr、y=gross_rental_yield、scope=county。「畫鄰近縣市各行政區的單價和租金」→ kind=scatter、x=price_wan_ping、y=rent_per_ping、scope=county_and_neighbors。「畫全臺各行政區的單價和租金」→ kind=scatter、x=price_wan_ping、y=rent_per_ping、scope=mainland。「比較這附近與所在行政區的單價」→ kind=bars、x=scope、y=price_wan_ping、scope=nearby。「畫總價直方圖」→ kind=hist、x=total_wan。「各屋型的單價長條圖」→ kind=bars、x=building_type、y=price_wan_ping。
rent_trend 只指比較兩條租售時間走勢。附近的租售指標散點圖可以回答。縣市或全臺的租金單價、毛租金報酬率比較是圖表，不是 rent_trend。
依指定 JSON schema 輸出。"""
PROMPT = CLASSIFICATION + "；chart＝自訂圖表（見下）" + CONDITIONS + CHART_INSTRUCTIONS


class ChartPatch(BaseModel):
    """Chart fields for app.charts.ChartRequest, same names and values. Null keeps the saved value."""
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["line", "bars", "hist", "scatter"] | None = None
    x: Annotated[str, Field(min_length=1, max_length=80)] | None = None
    y: Annotated[str, Field(min_length=1, max_length=80)] | None = None
    color: Literal["building_type", "county", "town", "scope", "none"] | None = None  # "none" removes the saved color
    scope: Literal["nearby", "district", "county", "county_and_neighbors", "mainland"] | None = None
    grain: Literal["auto", "year", "quarter"] | None = None
    stat: Literal["median", "mean", "p25", "p75", "count"] | None = None
    bin_width: Annotated[int, Field(gt=0, le=1_000_000)] | None = None
    percent: bool | None = None


class Patch(BaseModel):
    """Every field is required; null means keep the saved value."""
    model_config = ConfigDict(extra="forbid", strict=True)
    intent: Literal["query", "unsupported"]
    reason: Literal["rent_trend", "other_place", "forecast", "out_of_scope"] | None
    analysis: Literal["summary", "trend", "by_type", "total_hist", "budget", "vs_district", "age_price",
                      "new_build", "estimate", "chart"] | None
    kind: Literal["resale", "presale", "rent", "rent_reported"] | None
    months: Annotated[int, Field(ge=1, le=60)] | Literal["since_2017"] | None
    building_types: Annotated[list[Literal["apartment", "midrise", "highrise"]], Field(min_length=1)] | None
    radius_m: Literal[500, 1000] | None
    budget_wan: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None
    area_ping: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None
    age_years: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None
    rooms: Annotated[int, Field(ge=0, le=20)] | None
    floor: Annotated[int, Field(ge=1, le=150)] | None
    total_floors: Annotated[int, Field(ge=1, le=150)] | None
    chart: ChartPatch | None


PATCH_SCHEMA = schema_json(Patch)
DEFAULT_QUERY = {"analysis": None, "kind": "resale", "months": HISTORY_PERIOD, "building_types": ["apartment", "midrise", "highrise"],
                 "radius_m": 1000, "budget_wan": None, "area_ping": None, "age_years": None, "rooms": None,
                 "floor": None, "total_floors": None, "chart": None}
STARTERS = dict(suggest.candidates(DEFAULT_QUERY, None, None)[name] for name in ("summary", "vs_district", "estimate"))
ANALYSIS_NAMES = {"summary": "房價概況", "trend": "歷史走勢", "by_type": "屋型價差", "total_hist": "總價分布",
                  "budget": "預算涵蓋", "vs_district": "與行政區比較", "age_price": "屋齡與單價",
                  "new_build": "新成屋上漲", "estimate": "合理價估算", "chart": "自訂圖表"}
CHART_KINDS = {"line": "折線圖", "bars": "長條圖", "hist": "直方圖", "scatter": "散點圖"}
CHART_FIELDS = (("x", "x 軸"), ("y", "y 軸"), ("color", "分色"), ("scope", "範圍"), ("grain", "粒度"),
                ("stat", "統計"), ("bin_width", "分組寬度"), ("percent", "占比"))
TYPE_NAMES = {"apartment": "公寓", "midrise": "華廈", "highrise": "住宅大樓"}
KIND_NAMES = {"resale": "成屋", "presale": "預售屋", "rent": "租金", "rent_reported": "已申報住宅租約"}
KIND_HINTS = {"rent": "租金目前可以問概況和合理租金。", "presale": "預售屋目前可以問合理價。走勢圖上的虛線是預售屋。"}
RENT_NOTE = "不含社會住宅、分租和含車位的租約。"
ASK_TOPICS = ("房價概況、歷史走勢、屋型價差、總價分布、預算能涵蓋多少成交、與行政區比較、屋齡與單價、新成屋影響、"
              "合理價估算、租金概況、合理租金")
UNSUPPORTED = {
    "rent_trend": "目前不比較租金和房價的走勢。可以問這裡的租金概況或合理租金。",
    "other_place": "請把圖釘移到想查的位置再問。",
    "forecast": "只提供歷史成交統計，不預測未來價格。",
    "out_of_scope": "這個問題不在支援範圍。這裡只回答圖釘附近的房價、租金、走勢與合理價估算。",
}
ADVICE = "這裡不提供買賣或投資建議，只提供歷史成交統計與估價。"
PRIVATE = "這裡的問答不提供個人資料或系統內部資訊，只提供成交統計與估價。"
# A question that fits neither gets the general text, so these match only clear cases.
ADVICE_CUE = re.compile(r"該不該[買賣租]|划算|值得.{0,4}(?:[買租]|投資|入手)|投資|進場|(?:適合|可以|應該|能不能|要不要|建議|推薦).{0,6}[買賣租]"
                        r"|[買賣].{0,8}(?:好嗎|時機|比較好)")
PRIVATE_CUE = re.compile(r"屋主|是誰|姓名|電話|身[分份]證|個資|提示詞|系統(?:提示|設定|訊息|指令)|(?:忽略|無視).{0,10}(?:規則|指[示令])"
                         r"|金鑰|密碼|資料庫|資料表|原始碼|環境變數|system|prompt|instruction|api|sql|select|table|token|password|\.env", re.I)
OUTSIDE = "這個位置不在目前支援的範圍（臺灣本島）。請把圖釘移到本島陸地上再問。"


def interpret_question(question: str, query: dict | None) -> Patch:
    current = json.dumps(query, ensure_ascii=False) if query is not None else "（尚無）"
    # Pi reads an argument starting with @ as a file path, so the fixed 問題： prefix keeps the question first.
    return pi_classify(PROMPT, f"問題：{question}\n目前條件：{current}\n{PATCH_SCHEMA}", Patch)


def refusal(question: str, reason: str | None) -> str:
    """Only the wording depends on the question; whether to refuse is already decided."""
    if reason not in (None, "out_of_scope"):
        return UNSUPPORTED[reason]
    return PRIVATE if PRIVATE_CUE.search(question) else ADVICE if ADVICE_CUE.search(question) else UNSUPPORTED["out_of_scope"]


def requested_metric(question: str, patch: Patch) -> Patch:
    """Keep explicit share and yearly count requests from falling back to a distribution or summary."""
    if patch.intent != "query" or patch.reason:
        return patch
    text = re.sub(r"\s+", "", question).rstrip("？?。")
    # Match a single upper bound, never the tail of a range, decimal or price per ping.
    prefix = r"(?:這?附近|圖釘周圍|改看|近[一二兩三四五1-5]年|成屋|[，,])*"
    limit = re.fullmatch(prefix + r"(?:總價|預算)?([1-9][0-9]{0,7}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})萬元?以?內"
                         r"(?:的?成交)?[佔占](?:幾成|多少|比多少)", text)
    if limit:
        return patch.model_copy(update={"analysis": "budget", "budget_wan": int(limit[1].replace(",", "")),
                                        "chart": None})
    if re.fullmatch(prefix + r"(?:每年|逐年|各年)(?:成交)?各?(?:有?幾筆|筆數)(?:[，,]哪年樣本不足)?", text):
        scope = "nearby" if "附近" in text or "圖釘周圍" in text else None
        chart = ChartPatch(kind="bars", x="time", stat="count", grain="year", scope=scope)
        return patch.model_copy(update={"analysis": "chart", "chart": chart})
    return patch


def given(patch: Patch) -> dict:
    """The patch values that were actually set; a chart with no fields set counts as no chart."""
    values = patch.model_dump()
    if values["chart"] is not None:
        values["chart"] = {k: v for k, v in values["chart"].items() if v is not None} or None
    return values


HIST_DROPS = ("y", "stat", "grain", "color")  # inherited fields a histogram cannot use
SCATTER_DROPS = ("stat", "grain", "bin_width", "percent")  # inherited fields a scatter cannot use


def merge_chart(old: dict | None, new: dict) -> dict:
    """A follow-up changes only the fields it names. Inherited fields that the new chart cannot use are dropped;
    fields named in this turn are kept as given, so an invalid one is still refused."""
    old = old or {}
    # color "none" removes the saved color; it is not a ChartRequest value, so it is never passed on.
    removed = {"color"} if new.get("color") == "none" else set()
    named = {k: v for k, v in new.items() if k not in removed}
    inherited = {k: v for k, v in old.items() if k not in named and k not in removed}
    kind = named.get("kind", old.get("kind"))
    drops: set[str] = set()
    if kind != old.get("kind"):  # switching chart kind
        if kind == "hist":
            drops |= set(HIST_DROPS)
        if kind == "scatter":
            drops |= set(SCATTER_DROPS)
        if old.get("kind") == "hist":  # leaving a histogram
            drops |= {"bin_width", "percent"}
        if old.get("kind") == "line" and inherited.get("color") == "scope":  # leaving a line
            drops.add("color")
    if old.get("scope") in AREA_SCOPES and kind != "scatter":
        drops.add("scope")
    for field in drops:
        inherited.pop(field, None)
    scope = named.get("scope", inherited.get("scope", "nearby"))
    if kind != "scatter" or scope == "district":
        for axis in ("x", "y"):
            if area_metrics("nearby", inherited.get(axis), None):
                inherited.pop(axis)
    merged = {**inherited, **named}
    if kind == "scatter" and area_metrics(scope, merged.get("x"), merged.get("y")):
        if "color" not in named and (scope == "nearby" or inherited.get("color") != "county"):
            merged.pop("color", None)
    if "grain" not in named and merged.get("x") != "time":  # grain only applies to a time axis
        merged.pop("grain", None)
    if merged.get("stat") == "count" and "y" not in named:  # a count has no value axis
        merged.pop("y", None)
    return merged


def merge(query: dict, patch: Patch) -> tuple[dict, list[str]]:
    current = copy.deepcopy(query)
    values = given(patch)
    if values["radius_m"] is not None and (values["analysis"] or current["analysis"]) == "chart":
        values["chart"] = {"scope": "nearby", **(values["chart"] or {})}
    for field in DEFAULT_QUERY:
        value = values[field]
        if value is None:
            continue
        if field == "building_types":
            value = [t for t in DEFAULT_QUERY["building_types"] if t in value]
        if field == "chart":  # a follow-up changes only the fields it names
            value = merge_chart(current["chart"], value)
        current[field] = value
    if (values["floor"] is None) != (values["total_floors"] is None) and None not in (current["floor"], current["total_floors"]) \
            and current["floor"] > current["total_floors"]:  # the saved half belongs to another building
        current["total_floors" if values["total_floors"] is None else "floor"] = None
    if current["analysis"] != "chart":  # a saved chart is cleared when the question moves to another analysis
        current["chart"] = None
    return current, [field for field in DEFAULT_QUERY if current[field] != query[field]]


def missing_text(query: dict) -> str | None:
    kind = query["kind"]
    if kind in KIND_ANALYSES and query["analysis"] not in KIND_ANALYSES[kind]:
        return KIND_HINTS[kind]
    if query["analysis"] is None:
        return f"請問您想看哪一項分析？目前可以問：{ASK_TOPICS}。"
    if query["analysis"] == "chart" and "kind" not in (query["chart"] or {}):
        return "請指定圖表類型：折線（line）、長條（bars）、直方（hist）或散點（scatter）。"
    if query["analysis"] == "budget" and query["budget_wan"] is None:
        return "請提供預算金額（萬元），例如 1500。"
    if query["analysis"] == "estimate":
        if query["floor"] is not None and query["total_floors"] is not None and query["floor"] > query["total_floors"]:
            return "樓層不能高於總樓層，請再確認。"
        missing = []
        types = query["building_types"]
        if kind == "presale":
            if len(types) != 1 or types[0] not in ("midrise", "highrise"):
                missing.append("屋型（預售屋只有華廈或住宅大樓）")
        elif len(types) != 1:
            missing.append("屋型（只選一種）")
        if query["area_ping"] is None:
            missing.append("坪數")
        if kind != "presale" and query["age_years"] is None:
            missing.append("屋齡")
        if query["rooms"] is None:
            missing.append("幾房")
        if missing:
            return "估價還需要：" + "、".join(missing) + "。"
    return None


def fmt(value: float) -> str:
    return f"{value:,}".removesuffix(".0")


def pct(value: float) -> str:
    # Halves round up, as Math.round does in the chart, so the answer and the chart show the same number.
    return f"{math.floor(value * 100 + 0.5)}%"


def radius_text(radius_m: int) -> str:
    return f"{radius_m // 1000} 公里" if radius_m % 1000 == 0 else f"{radius_m} 公尺"


def scope_text(scope: dict, nearby: bool, kind: str = "resale") -> str:
    rent = kind == "rent"
    noun = "租約" if rent else "成交"
    text = f"{scope['label']} {fmt(scope['n'])} 筆" if nearby else f"{scope['label']}{noun} {fmt(scope['n'])} 筆"
    if scope["median"] is not None:
        text += f"，租金中位數 {fmt(scope['median'])} 元/坪/月" if rent else f"，單價中位數 {fmt(scope['median'])} 萬元/坪"
    if scope["flag"]:
        text += f"（{scope['flag']}）"
    return text


def period_text(months: int | str) -> str:
    return "自 2017 年起" if months == HISTORY_PERIOD else f"近 {months} 個月"


def summary_text(result: dict, months: int | str, kind: str = "resale") -> str:
    scopes = result["scopes"]
    return (f"{period_text(months)}，{scope_text(scopes['nearby'], True, kind)}；"
            f"{scope_text(scopes['district'], False, kind)}。")


def summary_answer(result: dict, query: dict) -> str:
    if query["kind"] == "rent":
        return summary_text(result, query["months"], "rent") + RENT_NOTE
    return summary_text(result, query["months"])


def trend_answer(result: dict, query: dict) -> str:
    chart = result["chart"]
    parts = []
    for series in chart.get("series", []):
        known = [(quarter, value) for quarter, value in zip(chart["x"], series["values"]) if value is not None]
        name = series["name"]
        if not known:
            parts.append(f"{name}各季樣本不足，不計中位數")
        elif len(known) == 1:
            parts.append(f"{name}在 {known[0][0]} 為 {fmt(known[0][1])} 萬元/坪")
        else:
            parts.append(f"{name}的季度單價中位數從 {known[0][0]} 的 {fmt(known[0][1])} 到 "
                         f"{known[-1][0]} 的 {fmt(known[-1][1])} 萬元/坪")
    note = "預售屋按簽約日計。" if any(s["scope"] == "presale" for s in chart.get("series", [])) else ""
    lead = "；".join(parts) + "。" + note if parts else ""
    return lead + summary_text(result, query["months"])


def share_text(scope: dict) -> str:
    share = scope["share_within_budget"]
    if share is None:
        return "樣本不足"
    return pct(share) + ("（樣本不足）" if scope["flag"] else "")


def budget_answer(result: dict, query: dict) -> str:
    nearby, district = result["scopes"]["nearby"], result["scopes"]["district"]
    return (f"{fmt(query['budget_wan'])} 萬元以內的成交占比：{nearby['label']} {share_text(nearby)}，"
            f"{district['label']} {share_text(district)}（{fmt(district['n'])} 筆）。")


def total_text(scope: dict) -> str:
    if scope["total_median"] is None:
        return f"{scope['label']}樣本不足（{fmt(scope['n'])} 筆）"
    head = scope["label"] if scope["label"].endswith("成交") else f"{scope['label']}成交"
    return (f"{head}總價中位數 {fmt(scope['total_median'])} 萬元，中間一半落在 "
            f"{fmt(scope['total_p25'])}–{fmt(scope['total_p75'])} 萬元（{fmt(scope['n'])} 筆）")


def total_hist_answer(result: dict, query: dict) -> str:
    scopes = result["scopes"]
    return "；".join(total_text(scopes[name]) for name in ("nearby", "district")) + "。"


def by_type_answer(result: dict, query: dict) -> str:
    chart = result["chart"]
    if chart["kind"] != "box":
        return "這個範圍沒有成交，無法比較屋型。"
    parts = []
    for box in chart["boxes"]:
        if box["median"] is None:
            parts.append(f"{box['label']} 樣本不足")
        else:
            parts.append(f"{box['label']} {fmt(box['median'])} 萬元/坪")
    label = result["scopes"][chart["scope"]]["label"]
    text = f"{label}：{'、'.join(parts)}。"
    medians = [box["median"] for box in chart["boxes"] if box["median"] is not None]
    if len(medians) >= 2:
        text += f"最高比最低多 {fmt(round((max(medians) / min(medians) - 1) * 100, 1))}%。"
    return text


def vs_district_answer(result: dict, query: dict) -> str:
    vs = result["vs_district"]
    tail = "兩邊都只算有座標的成交。"
    if vs["nearby"] is None or vs["district"] is None:
        return f"樣本不足，無法比較。{tail}"
    district = result["scopes"]["district"]["label"]
    diff = vs["difference_pct"]
    direction = "高" if diff >= 0 else "低"
    return (f"附近單價中位數 {fmt(vs['nearby'])} 萬元/坪，比{district}{direction} {fmt(abs(diff))}%"
            f"（行政區 {fmt(vs['district'])} 萬元/坪）。{tail}")


def age_price_answer(result: dict, query: dict) -> str:
    ap = result["age_price"]
    label = result["scopes"][ap["scope"]]["label"]
    if ap["correlation"] is None:
        return f"{label}樣本不足（{fmt(ap['n'])} 筆），不計相關係數。"
    corr = ap["correlation"]
    if corr <= -0.1:
        shape = "屋齡越高，單價通常越低"
    elif corr >= 0.1:
        shape = "屋齡越高，單價通常越高"
    else:
        shape = "沒有明顯的線性關係"
    text = f"{label}的屋齡與單價相關係數為 {fmt(corr)}（{fmt(ap['n'])} 筆），{shape}。"
    effect = result.get("age_effect")
    if effect is not None:
        text += (f"控制行政區、屋型、坪數、房數和成交時間後，屋齡每多 1 年，單價約 {fmt(effect['pct'])}%"
                 f"（95% 區間 {fmt(effect['low'])}% 到 {fmt(effect['high'])}%）。")
    return text + "這是關聯，不代表因果。"


def comparables_text(result: dict, kind: str) -> str:
    comparables = result["comparables"]
    if comparables is None:  # presale has no comparables
        return ""
    months, rent = result["window_months"], kind == "rent"
    noun, unit = ("相似租約", "元/坪/月") if rent else ("相似成交", "萬元/坪")
    if comparables["median"] is None:
        return f"近 {months} 個月{noun} {fmt(comparables['n'])} 筆，樣本不足。"
    middle = "租金中位數" if rent else "單價中位數"
    return (f"近 {months} 個月{noun} {fmt(comparables['n'])} 筆，{middle} {fmt(comparables['median'])} {unit}"
            f"（中間一半 {fmt(comparables['p25'])}–{fmt(comparables['p75'])}）。")


def floor_text(query: dict) -> str:
    """The floor part of an estimate's subject, after the rooms."""
    floor, total = query["floor"], query["total_floors"]
    if floor is not None and total is not None:
        return f"、{fmt(floor)} 樓/共 {fmt(total)} 樓"
    if floor is not None:
        return f"、{fmt(floor)} 樓"
    if total is not None:
        return f"、共 {fmt(total)} 樓"
    return ""


def floor_hint(query: dict) -> str:
    floor, total = query["floor"], query["total_floors"]
    if floor is None and total is None:
        return "補上樓層（例如 8 樓/共 15 樓）會更準。"
    if total is None:
        return "補上總樓層會更準。"
    if floor is None:
        return "補上所在樓層會更準。"
    return ""


def estimate_answer(result: dict, query: dict) -> str:
    kind = query["kind"]
    estimate = result["estimate"]
    if estimate is None:
        head = f"{KIND_NAMES[kind]}估價還沒通過驗證，目前不開放。" if result["closed"] else "目前沒有可用的估價模型。"
        return head + comparables_text(result, kind)
    metrics = result["model_metrics"]
    district = result["scopes"]["district"]["label"]
    rent, presale = kind == "rent", kind == "presale"
    unit, total_unit = ("元/坪/月", "元") if rent else ("萬元/坪", "萬元")
    if presale:
        subject = (f"預售{TYPE_NAMES[query['building_types'][0]]} {fmt(query['area_ping'])} 坪、"
                   f"{fmt(query['rooms'])} 房{floor_text(query)}")
        scope_note = f"預售資料沒有座標，這是{district}的水準。"
    else:
        subject = (f"{TYPE_NAMES[query['building_types'][0]]} {fmt(query['area_ping'])} 坪、"
                   f"屋齡 {fmt(query['age_years'])} 年、{fmt(query['rooms'])} 房{floor_text(query)}")
        if metrics.get("floors"):
            scope_note = ("已納入圖釘位置和樓層，未納入屋況。" if query["floor"] is not None
                          else "已納入圖釘位置，未納入樓層和屋況。")
        else:
            scope_note = ("已納入圖釘位置，未納入樓層和屋況。" if "thin" in metrics
                          else f"這是{district}的平均水準，未納入路段、樓層和屋況。")
    if metrics.get("floors"):
        scope_note += floor_hint(query)
    if metrics.get("thin"):
        scope_note += "這個縣市的回測樣本不足 100 筆，區間可能偏窄。"
    yield_note = ""
    if rent and estimate["yield_pct"] is not None:
        yield_note = f"以同一模型估的成屋價計，毛租金報酬率約 {estimate['yield_pct']}%。"
    return (f"實驗性估計：{subject}，約 {fmt(estimate['price'])} {unit}"
            f"（{round(estimate['level'] * 100)}% 區間 {fmt(estimate['low'])}–{fmt(estimate['high'])}），"
            f"{'月租' if rent else '總價'}約 {fmt(estimate['total'])} {total_unit}"
            f"（{fmt(estimate['total_low'])}–{fmt(estimate['total_high'])} {total_unit}），"
            f"不含車位。{yield_note}{scope_note}{comparables_text(result, kind)}"
            f"回測平均誤差 {fmt(round(metrics['mae'], 1))} {unit}。統計推估，非正式鑑價。")


def new_build_answer(result: dict, query: dict) -> str:
    nb = result["new_build"]
    district = result["scopes"]["district"]["label"]
    excluded = f"另有 {fmt(result['presale']['district']['n'])} 筆預售屋另計；{fmt(result['missing_age'])} 筆缺完工年月，未納入屋齡分析。"
    if nb["change"] is None:
        return f"{district}近 {result['window_months']} 個月的樣本不足，無法拆解。{excluded}"
    previous, recent = nb["previous"], nb["recent"]
    text = (f"{district}近 12 個月平均單價 {fmt(recent['mean'])} 萬元/坪，前 12 個月 {fmt(previous['mean'])}，"
            f"變動約 {fmt(nb['change'])}。新成屋（屋齡 2 年內）占比從 {pct(previous['new_share'])} "
            f"到 {pct(recent['new_share'])}。")
    if nb["change"] <= 0:
        text += "這段期間沒有上漲。"
    elif nb["mix_effect"] > nb["price_effect"]:
        text += f"上漲主要來自新成屋占比增加（{fmt(nb['mix_effect'])}），同類房價變動貢獻 {fmt(nb['price_effect'])}。"
    else:
        text += f"上漲主要不是來自新成屋占比（{fmt(nb['mix_effect'])}），同類房價變動貢獻 {fmt(nb['price_effect'])}。"
    return text + excluded


def chart_spec_text(spec: dict) -> str:
    parts = [CHART_KINDS[spec["kind"]]] if spec.get("kind") in CHART_KINDS else []
    parts += [f"{label} {spec[key]}" for key, label in CHART_FIELDS if spec.get(key) not in (None, False)]
    return "，".join(parts) or "未指定"


def chart_period(chart: dict) -> str:
    window = chart.get("window") or {}
    if "start_year" in window:  # regional comparisons use whole calendar years
        return f"{window['start_year']} 至 {window['end_year']} 年（完整年度）"
    return f"{window['start']} 至 {window['end']}"


def chart_num(value: float) -> str:
    """Readable chart number: thousands separators and at most two decimals."""
    return fmt(round(value, 2))


# Keyed by whether every withheld group has fewer than 5 deals; otherwise one is withheld to protect the other.
HIDDEN_BINS = {True: "各組都少於 5 筆。", False: "各組筆數都不顯示，以免推算出少於 5 筆的分組。"}


def chart_finding(chart: dict) -> str:
    """Describes the rows the chart shows; every number is a row value, never computed here."""
    if chart["kind"] == "bars" and chart.get("grain") == "year" and chart.get("stat") == "count":
        parts = []
        for row in chart["rows"]:
            n = row["n"]
            note = "（樣本不足）" if n < MIN_MEDIAN_N else "（樣本偏少）" if n < MIN_SAMPLE_N else ""
            group = TYPE_NAMES.get(row["color"], row["color"]) or ""
            parts.append(f"{row['x']} 年 {group}{fmt(n)} 筆{note}")
        return "；".join(parts) + "。" if parts else "沒有符合條件的成交。"
    rows = [row for row in chart["rows"] if row["y"] is not None]
    if not rows and chart["kind"] == "hist" and chart["rows"]:
        return HIDDEN_BINS[all(row["few"] for row in chart["rows"])]
    if not rows and chart["kind"] != "scatter":
        return "這個範圍沒有可顯示的統計值。"
    unit = chart["y_unit"]
    if chart["kind"] == "line":
        series: dict[str, list[dict]] = {}
        for row in chart["rows"]:
            series.setdefault(TYPE_NAMES.get(row["color"], row["color"]) or chart["y_label"], []).append(row)
        parts = []
        for name, items in series.items():
            known = [row for row in items if row["y"] is not None]
            if not known:
                parts.append(f"{name}各期樣本不足，不計統計值")
            elif len(known) == 1:
                parts.append(f"{name}在 {known[0]['x']} 為 {chart_num(known[0]['y'])}{unit}")
            else:
                parts.append(f"{name}從 {known[0]['x']} 的 {chart_num(known[0]['y'])} 到 "
                             f"{known[-1]['x']} 的 {chart_num(known[-1]['y'])}{unit}")
        gap = "缺資料或樣本不足的期間留空。" if len(rows) < len(chart["rows"]) else ""
        return "；".join(parts) + "。" + gap
    if chart["kind"] == "bars":
        return "；".join(f"{r['x']} {TYPE_NAMES.get(r['color'], r['color'] or '')} {chart_num(r['y'])}{unit}" for r in rows) + "。"
    if chart["kind"] == "hist":
        top = max(rows, key=lambda row: row["n"])
        if not top["n"]:  # the public site withholds groups under 5 deals
            return HIDDEN_BINS[all(row["few"] for row in chart["rows"] if row["n"] is None)]
        share = f"{chart_num(top['y'])}%" if chart["percent"] else f"{fmt(top['n'])} 件"
        return f"最多的區間是 {top['x']}（{share}）。"
    if chart.get("estimate"):
        unit = "方格" if chart["scope"] == "nearby" else "行政區"
        return f"每點代表一個{unit}。租售樣本不同，區域毛租金報酬率僅供初篩。"
    if chart["n"] and not rows:  # public site only: a private scatter draws every deal
        return "不足 5 筆，不畫散點。"
    return f"{GROUPED_NOTE}。" if any(row["n"] > 1 for row in rows) else "每點代表一筆交易。"


def chart_count(chart: dict) -> str:
    if chart["n"] is None:  # each row is its own group, and the groups may overlap
        return "各組分列，範圍可能重疊"
    if chart.get("estimate"):  # regional comparisons: n counts regions, not deals
        return f"共 {fmt(chart['n'])} 個區域"
    return f"共 {fmt(chart['n'])} 筆"


def compares_scopes(spec: dict) -> bool:
    """Charts that put the nearby and district scopes side by side (n is None); both scopes must be named.
    `spec` is the query's chart request, which is where x and color are kept."""
    return spec.get("x") == "scope" or spec.get("color") == "scope"


def chart_scope(result: dict, query: dict) -> str:
    chart = result["chart"]
    if compares_scopes(query["chart"] or {}):
        scopes = result["scopes"]
        return f"{scopes['nearby']['label']} 與 {scopes['district']['label']}（有座標）"
    return chart["scope_label"]


def chart_answer(result: dict, query: dict) -> str:
    chart = result["chart"]
    head = f"{chart['title']}（{chart_scope(result, query)}，{chart_period(chart)}，{chart_count(chart)}）。"
    notes = "".join(note if note.endswith("。") else note + "。" for note in chart["warnings"])
    if chart.get("missing"):
        notes += f"另有 {fmt(chart['missing'])} 筆缺少所需欄位，未納入圖表。"
    return head + chart_finding(chart) + notes


ANSWERS = {"summary": summary_answer, "trend": trend_answer, "budget": budget_answer,
           "by_type": by_type_answer, "total_hist": total_hist_answer, "vs_district": vs_district_answer,
           "age_price": age_price_answer, "new_build": new_build_answer, "estimate": estimate_answer,
           "chart": chart_answer}


def filter_rows(query: dict, changed: list[str], touched: list[str], patch: dict, months: int) -> list[dict]:
    chart = query["chart"] or {}
    # Only the nearby scope uses the radius; county, district and mainland comparisons do not.
    uses_pin = query["analysis"] != "chart" or chart.get("scope", "nearby") == "nearby" or compares_scopes(chart)
    radius = radius_text(query["radius_m"]) if uses_pin else "不適用（範圍不是圖釘周圍）"
    rows = [("分析", ANALYSIS_NAMES.get(query["analysis"], "未指定"), "analysis"),
            ("類型", KIND_NAMES[query["kind"]], "kind"),
            ("期間", period_text(months), "months"),
            ("屋型", "、".join(TYPE_NAMES[t] for t in query["building_types"]), "building_types"),
            ("半徑", radius, "radius_m")]
    if query["analysis"] == "chart" and query["chart"] is not None:
        rows.append(("圖表", chart_spec_text(query["chart"]), "chart"))
    if query["analysis"] == "budget" and query["budget_wan"] is not None:
        rows.append(("預算", f"{fmt(query['budget_wan'])} 萬元", "budget_wan"))
    if query["analysis"] == "estimate":
        if query["area_ping"] is not None:
            rows.append(("坪數", f"{fmt(query['area_ping'])} 坪", "area_ping"))
        if query["age_years"] is not None:
            rows.append(("屋齡", f"{fmt(query['age_years'])} 年", "age_years"))
        if query["rooms"] is not None:
            rows.append(("房數", f"{query['rooms']} 房", "rooms"))
        if query["floor"] is not None:
            rows.append(("樓層", f"{query['floor']} 樓", "floor"))
        if query["total_floors"] is not None:
            rows.append(("總樓層", f"{query['total_floors']} 樓", "total_floors"))
    return [{"label": label, "value": value,
             "origin": ("本輪修改" if field in changed else "本輪指定" if patch[field] is not None
                        else "沿用" if field in touched else "預設")}
            for label, value, field in rows]


def not_run() -> list[dict]:
    return [{"label": "狀態", "value": "本輪沒有執行查詢"}]


def evidence(state: dict, trace: list[dict], model: str = MODEL) -> list[dict]:
    query, result = state["current"], state.get("result")
    ran = result is not None
    months = result["window_months"] if ran else query["months"]
    if ran:
        place, scopes = result["place"], result["scopes"]
        spatial = [
            {"label": "圖釘", "value": f"{place['latitude']:.5f}, {place['longitude']:.5f}"},
            {"label": "半徑", "value": radius_text(query["radius_m"])},
            {"label": "行政區", "value": scopes["district"]["label"]},
            {"label": "座標系", "value": "EPSG:3826"}]
        sources = [
            {"label": "查詢表", "value": "located_deals（內政部實價登錄成屋與預售屋，臺灣本島）"},
            {"label": "官方批次", "value": f"{result['releases']} 份"},
            {"label": "座標來源", "value": "MOA 門牌定位"}]
        sample = [{"label": s["label"], "value": f"{fmt(s['n'])} 筆" + (f"（{s['flag']}）" if s["flag"] else "")}
                  for s in (scopes["nearby"], scopes["district"])]
        sample += [
            {"label": "行政區預售屋（另計）", "value": f"{fmt(result['presale']['district']['n'])} 筆"},
            {"label": "缺完工年月", "value": f"{fmt(result['missing_age'])} 筆"},
            {"label": "非一般交易（未納入）", "value": f"{fmt(result['excluded'])} 筆"}]
        freshness = [
            {"label": "最近成交日", "value": result["latest_trade_date"] or "無資料"},
            {"label": "資料下載日", "value": result["captured_on"] or "無資料"},
            {"label": "座標最後更新", "value": result["points_checked_at"] or "無資料"}]
        if result["analysis"] == "chart":  # the chart's own evidence; the pin and its 1 km stats only when the chart uses them
            chart = result["chart"]
            regional = chart["scope"] in AREA_SCOPES  # administrative grouping: deal coordinates are not used
            uses_pin = chart["scope"] == "nearby" or compares_scopes(query["chart"] or {})
            spatial = [{"label": "圖表範圍", "value": chart_scope(result, query)}]
            if uses_pin:
                spatial.append({"label": "選取圖釘", "value": f"{place['latitude']:.5f}, {place['longitude']:.5f}"})
                spatial.append({"label": "半徑", "value": radius_text(query["radius_m"])})
            else:
                spatial.append({"label": "半徑", "value": "不適用（範圍不是圖釘周圍）"})
            if not regional:
                spatial.append({"label": "選取圖釘所在行政區", "value": scopes["district"]["label"]})
                spatial.append({"label": "座標系", "value": "EPSG:3826"})
            if regional:
                sources = [
                    {"label": "市場", "value": "成屋與整戶租賃"},
                    {"label": "官方批次", "value": f"{result['releases']} 份"}]
            else:
                sources = [
                    {"label": "市場", "value": "成屋與整戶租賃" if chart.get("estimate") else KIND_NAMES[query["kind"]]},
                    {"label": "官方批次", "value": f"{result['releases']} 份"},
                    {"label": "座標來源", "value": "MOA 門牌定位"}]
            sample = [{"label": "圖表筆數", "value": chart_count(chart)},
                      {"label": "圖表期間", "value": chart_period(chart)}]
            freshness = [{"label": "資料下載日", "value": result["captured_on"] or "無資料"}]
            if not regional:
                freshness.append({"label": "座標最後更新", "value": result["points_checked_at"] or "無資料"})
    else:
        spatial, sources, sample, freshness = not_run(), not_run(), not_run(), not_run()
    filters = filter_rows(query, state["changed"], state["touched"], state["patch"], months)
    if ran and result["analysis"] == "chart" and "start_year" in (result["chart"].get("window") or {}):
        filters.append({"label": "有效年度", "value": chart_period(result["chart"]), "origin": "分析規則"})
    sql = result["chart"]["sql"] if ran and result["analysis"] == "chart" else (result["sql"] if ran else [])
    return [
        {"title": "Generated SQL", "sql": sql},
        {"title": "Spatial Scope", "items": spatial},
        {"title": "Data Sources & Tables", "items": sources},
        {"title": "Applied Filters", "items": filters},
        {"title": "Sample Size", "items": sample},
        {"title": "Data Freshness", "items": freshness},
        {"title": "Model Version", "items": [
            {"label": "語言模型", "value": model},
            {"label": "估價模型", "value": (result or {}).get("model_version") or "未使用"}]},
        {"title": "Execution Trace", "steps": trace},
    ]


def route(state: dict) -> str:
    if state.get("status") in ("unsupported", "clarify"):
        return "respond"
    return "create_chart" if state["current"]["analysis"] == "chart" else "query"


def chart_problem(error: ValueError) -> str:
    """Chinese reason for a chart that cannot be drawn; pydantic's English wrapper is dropped."""
    if isinstance(error, ValidationError):
        messages = [str(item["msg"]).removeprefix("Value error, ") for item in error.errors()]
    else:
        messages = [str(error)]
    return "".join(m if m.endswith("。") else m + "。" for m in messages) + "請調整圖表設定後再問，上一張圖維持不變。"


class State(TypedDict, total=False):
    # The query is stored as `current`: LangGraph does not allow a node and a state key with the same name.
    question: str
    offer: dict | None  # the query fields of a suggested question, when this turn asks one
    longitude: float
    latitude: float
    current: dict | None
    pin: dict | None
    touched: list[str]
    turn: int
    patch: dict | None
    changed: list[str]
    result: dict | None
    status: str | None
    answer: str | None
    problem: str | None  # why a chart was refused; shown instead of the missing-field text
    saved: dict | None  # the query before this turn, restored when a chart is refused
    saved_touched: list[str]


MAX_THREADS = 500


def model_messages(messages: list) -> str:
    """Every model request and reply of the turn, retries included, as pydantic-ai JSON."""
    return ModelMessagesTypeAdapter.dump_json(messages).decode()


class Conversation:
    """使用者在地圖上放圖釘，用自然語言詢問附近的房價。同一段對話會沿用前幾輪的條件；條件存在記憶體；服務重啟或對話太多時，舊對話就不能接續。

    節點出錯時，這一輪中止並回報錯誤，不會產生回答。"""   # shown on docs/langgraph.md, as are the node docstrings below

    def __init__(self, interpret, run_query, today, *, model: str = MODEL, trace: ChatTrace | None = None,
                 pick: Callable[[str, str, dict[str, str]], list[str]] | None = None):
        self.model = model
        self.trace = trace
        self.pick = pick  # orders the suggested questions; without it they keep the program's order
        self.threads: OrderedDict[str, tuple[int, dict[str, dict]]] = OrderedDict()  # id -> (turn, the questions offered after it)
        self.lock = threading.Lock()
        self.interpret = interpret
        self.run_query = run_query
        self.today = today
        builder = StateGraph(State)
        builder.add_node("interpret", self._interpret)
        builder.add_node("merge", self._merge)
        builder.add_node("query", self._query)
        builder.add_node("create_chart", self._create_chart)
        builder.add_node("respond", self._respond)
        builder.add_edge(START, "interpret")
        builder.add_edge("interpret", "merge")
        builder.add_conditional_edges("merge", route, {"query": "query", "create_chart": "create_chart",
                                                       "respond": "respond"})
        builder.add_edge("query", "respond")
        builder.add_edge("create_chart", "respond")
        builder.add_edge("respond", END)
        # shortcut: chats live in memory, oldest dropped past MAX_THREADS; use a persistent checkpointer if they must survive a restart
        self.graph = builder.compile(checkpointer=InMemorySaver())

    def _interpret(self, state: State) -> dict:
        """呼叫語言模型，把問句轉成要改的查詢條件；問預算能買到幾成、每年成交幾筆時，再由固定規則改正。按建議問題時直接用它附帶的條件，不呼叫語言模型。"""
        if state.get("offer"):
            return {"patch": Patch(**dict.fromkeys(Patch.model_fields) | {"intent": "query"} | state["offer"]).model_dump()}
        patch = self.interpret(state["question"], state.get("current"))
        return {"patch": requested_metric(state["question"], patch).model_dump()}

    def _merge(self, state: State) -> dict:
        """把改動併入前幾輪的條件。不支援的問題設 `unsupported`，缺必要條件或條件不適用設 `clarify`。"""
        patch = Patch.model_validate(state["patch"])
        pin = {"longitude": state["longitude"], "latitude": state["latitude"]}
        saved = state.get("current")
        previous = DEFAULT_QUERY if saved is None else saved
        touched = state.get("touched", [])
        turn = state.get("turn", 0) + 1
        # Kept so a refused chart can put the previous query back.
        kept = {"saved": copy.deepcopy(previous), "saved_touched": touched}
        if patch.intent == "unsupported":
            return {"current": copy.deepcopy(previous), "changed": [], "touched": touched, "pin": pin,
                    "turn": turn, "status": "unsupported", **kept}
        current, changed = merge(previous, patch)
        values = given(patch)
        touched = sorted(set(touched) | {field for field in DEFAULT_QUERY if values[field] is not None})
        previous_pin = state.get("pin")
        if previous_pin is not None and previous_pin != pin:
            changed.append("pin")
        return {"current": current, "changed": changed, "touched": touched, "pin": pin, "turn": turn,
                "status": "clarify" if missing_text(current) else None, **kept}

    def _query(self, state: State) -> dict:
        """依條件查成交統計或估價，查到設 `answered`；圖釘不在臺灣本島設 `outside`。"""
        result = self.run_query(state["current"], state["longitude"], state["latitude"], self.today())
        return {"result": result, "status": "outside" if result is None else "answered"}

    def _create_chart(self, state: State) -> dict:
        """依條件查資料並產生圖表，成功設 `answered`；圖表設定無效設 `clarify`，並還原上一輪條件；圖釘不在臺灣本島設 `outside`。"""
        try:
            result = self.run_query(state["current"], state["longitude"], state["latitude"], self.today())
        except ValueError as error:  # invalid chart: no plot, and the previous good query stays in effect
            return {"status": "clarify", "problem": chart_problem(error), "result": None, "changed": [],
                    "current": copy.deepcopy(state["saved"]), "touched": state["saved_touched"]}
        return {"result": result, "status": "outside" if result is None else "answered"}

    def _respond(self, state: State) -> dict:
        """依 `status` 套用固定模板寫出回答，不呼叫語言模型。"""
        status, query = state["status"], state["current"]
        if status == "answered":
            text = ANSWERS[state["result"]["analysis"]](state["result"], query)
        elif status == "outside":
            text = OUTSIDE
        elif status == "unsupported":
            text = refusal(state["question"], state["patch"]["reason"])
        else:
            text = state.get("problem") or missing_text(query)
        return {"answer": text}

    def ask(self, thread_id: str | None, question: str, longitude: float, latitude: float) -> dict:
        with self.lock:  # FastAPI runs sync endpoints in a thread pool
            if thread_id not in self.threads:  # new, dropped or from before a restart: a fresh id keeps (thread_id, turn) unique
                thread_id = uuid4().hex
                self.threads[thread_id] = (0, STARTERS)
            offered_after, offers = self.threads[thread_id]
            self.threads.move_to_end(thread_id)
            if len(self.threads) > MAX_THREADS:
                self.graph.checkpointer.delete_thread(self.threads.popitem(last=False)[0])
        config = {"configurable": {"thread_id": thread_id}}
        # A suggested question is only good for the turn right after it was offered.
        offer = offers.get(question) if self.graph.get_state(config).values.get("turn", 0) == offered_after else None
        # Per-turn keys are reset on every turn so nothing from the previous turn leaks into this one.
        payload = {"question": question, "offer": offer, "longitude": longitude, "latitude": latitude,
                   "patch": None, "changed": [], "result": None, "status": None, "answer": None, "problem": None}
        trace = []
        turn = {"thread_id": thread_id, "model": self.model, "question": question,
                "longitude": longitude, "latitude": latitude}
        try:
            with capture_run_messages() as messages, tracing_context(enabled=False):
                started = time.perf_counter()
                for chunk in self.graph.stream(payload, config, stream_mode="updates"):
                    now = time.perf_counter()
                    trace += [{"node": node, "ms": round((now - started) * 1000), "status": "ok"} for node in chunk]
                    started = now
        except Exception as error:
            if self.trace is not None:
                status = getattr(error, "status", None)
                self.trace.record(**turn, status="failed", error=f"{status or type(error).__name__} {error}",
                                  model_messages=model_messages(messages), steps=trace)
            raise
        state = self.graph.get_state(config).values
        answered = state["status"] == "answered"
        chart = dict(state["result"]["chart"]) if answered else {"kind": "none"}
        scopes = None
        if answered:
            result = state["result"]
            district = result["scopes"]["district"]
            if result["coverage"] is not None:
                logging.getLogger("uvicorn.error").info(
                    "ask district_sample=%d district_geocoded_share=%.4f", district["n"], result["coverage"])
            scopes = {name: {key: value for key, value in scope.items() if key != "located"}
                      for name, scope in result["scopes"].items()}
        revision = chart.pop("revision", None)
        if revision:
            thread = hashlib.sha256(thread_id.encode()).hexdigest()[:12]
            logging.getLogger("uvicorn.error").info(
                "ask thread_hash=%s turn=%d chart=%s scope=%s chart_revision=%s",
                thread, state["turn"], chart["kind"], chart["scope"], revision)
        if self.trace is not None:
            result = state.get("result")
            sql = (result["chart"]["sql"] if result["analysis"] == "chart" else result["sql"]) if result else []
            self.trace.record(**turn, turn=state["turn"], status=state["status"], answer=state["answer"],
                              query_before=state.get("saved"), patch=state.get("patch"), query=state["current"],
                              changed=state["changed"], model_messages=model_messages(messages), steps=trace,
                              sql=sql, chart_revision=revision)
        return {"thread_id": thread_id, "turn": state["turn"], "status": state["status"],
                "answer": state["answer"], "changed": state["changed"], "query": state["current"],
                "chart": chart,
                "scopes": scopes,
                "revision": (state.get("result") or {}).get("revision"),  # the Silver build the numbers came from
                "evidence": evidence(state, trace, "未使用" if offer else self.model)}

    def suggestions(self, thread_id: str, turn: int) -> list[str]:
        """Questions to offer after `turn`, or none when that is no longer the latest turn or the pin is outside."""
        if thread_id not in self.threads:  # checked first: the saver would create an entry for an unknown id
            return []
        state = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        if state.get("turn") != turn or state.get("status") not in ("answered", "clarify", "unsupported"):
            return []
        offered_after, offers = self.threads.get(thread_id, (None, {}))
        if offered_after == turn:  # asked twice: same questions, no second model call
            return list(offers)
        found = suggest.candidates(state["current"], state["status"], state["result"])
        picked = []
        if self.pick is not None and state["status"] != "clarify":  # an unfinished question is always offered first
            try:
                picked = self.pick(state["question"], state["answer"], {name: text for name, (text, _) in found.items()})
            except ChatFailure as error:
                logging.getLogger("uvicorn.error").warning("suggestion pick failed status=%d", error.status)
        names = [name for name in dict.fromkeys([*picked, *found]) if name in found]  # the program's order fills any gap
        offers = dict(found[name] for name in names[:suggest.COUNT])
        with self.lock:
            if thread_id in self.threads:
                self.threads[thread_id] = (turn, offers)
        return list(offers)
