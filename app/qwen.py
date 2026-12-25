"""Local P0b interpreter. The server handles only classification, never tools or SQL."""
from __future__ import annotations

import json
import re
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, create_model

from app.analysis_chat import CLASSIFICATION, CONDITIONS, DEFAULT_QUERY, PROMPT, Patch, merge
from app.analysis_query import HISTORY_PERIOD
from app.charts import area_metrics
from app.llm import QWEN_NAME, ChatFailure, classify, qwen_model, schema_json
from app.suggest import COUNT

MODEL = QWEN_NAME


def qwen_classify(system, message, model, *, check=None):
    return classify(qwen_model(), system, message, model, check=check, label="本機 Qwen")


PICK_SYSTEM = """你替台灣房價查詢工具挑出使用者最可能接著問的 3 題，依相關程度排序。不要挑和剛才問題相同的分析，三題不可重複。只輸出候選代號。
候選：
"""
PICK_TIMEOUT = 5.0  # the answer is already on screen; past this the program's own order is good enough


def pick(question: str, answer: str, options: dict[str, str]) -> list[str]:
    """Names of the options most worth asking next. The schema allows nothing but those names."""
    picks = create_model("Picks", __config__=ConfigDict(extra="forbid"), ids=(
        Annotated[list[Literal[tuple(options)]], Field(min_length=COUNT, max_length=COUNT)], ...))
    system = PICK_SYSTEM + "\n".join(f"{name}：{text}" for name, text in options.items())
    return classify(qwen_model(), system, f"剛才的問題：{question}\n回答：{answer}", picks,
                    label="本機 Qwen", timeout=PICK_TIMEOUT).ids


class QueryTurn(Patch):
    analysis: Literal["summary", "trend", "by_type", "total_hist", "budget", "vs_district", "age_price",
                      "new_build", "estimate"] | None
    chart: None = None


class ChartTurn(Patch):
    analysis: Literal["chart"] | None


PRIORITY = """請按下列優先順序判讀本輪。
1. 如果使用者點名其他地標、車站、公園、地區，即使問「附近」也要 intent=unsupported, reason=other_place。只有「這附近」「這裡」「所在行政區」等相對位置指本圖釘。比較房價和租金漲幅或走勢一律 unsupported, reason=rent_trend。預測未來、要求 SQL 也要拒答。
2. 否則 intent=query, reason=null。出現預售必填 kind=presale，月租或租金填 rent，區域指標散點圖填 resale。大樓只對應 highrise。不限屋型填全部三種。時間換算 months：半年 6，一年 12，兩年 24，三年 36，四年 48，五年 60。
"""
QUERY_SYSTEM = "\n".join((CLASSIFICATION + CONDITIONS, schema_json(QueryTurn), PRIORITY))
CHART_SYSTEM = "\n".join((PROMPT, schema_json(ChartTurn),
                          "這是圖表解析。請按需求填 analysis=chart 及 chart 欄位。只有未來行情、要求執行程式或其他地點需要拒答。"))
FIRST = """這是首次提問。有分析要求必須選對 analysis，例如：行情 summary，歷史趨勢 trend，估價估租 estimate，總價分布 total_hist。"""
FOLLOW_UP = """這是追問，原條件已儲存。只調整期間、屋型、半徑、物件、租售類型或換釘時，analysis 必須填 null，只輸出改動。例：「換三房」→ rooms=3；「改公寓」→ building_types=["apartment"]；「改看租金」→ kind=rent。只有提出新分析任務才指定 analysis。"""

CHART_REQUEST = re.compile(
    r"畫|繪|作圖|圖表|走勢圖|趨勢圖|折線|長條|直方|散[點布]|[xy橫縱]軸|分色|毛租金報酬率|年化.*租金|(?:歷年|年度|每年|逐年).*走勢", re.I)
CHART_EDIT = re.compile(r"軸|對調|分組|組距|占比|佔比|按年|按季|每季|年度|中位數|平均|百分位|縣市|全[臺台]|改成.*圖")
NUMBER = r"[\d零一二兩三四五六七八九十百千半]+"
YEAR_MONTHS = {"半": 6, "一": 12, "二": 24, "兩": 24, "三": 36, "四": 48, "五": 60}
# A model may repeat old values or invent defaults. Only accept edits grounded in this turn.
FILTER_CUES = {
    "building_types": r"公寓|華廈|大樓|(?:屋型|房型|建物類型)(?:不限|都|全)|不限(?:屋型|房型)",
    "budget_wan": r"萬|億元|預算",
    "area_ping": NUMBER + r"坪",
    "age_years": r"屋齡|房齡|蓋好|完工|落成",
    "rooms": NUMBER + r"房",
}
ALL_TYPES = re.compile(r"(?:屋型|房型|建物類型)不限|不限(?:屋型|房型|建物類型)")  # the model may drop this reset
CN_DIGITS = {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
# The look-behind keeps a match from starting inside a longer number (地下十一樓 is not 一樓).
FLOOR_NUMBER = r"(?<![\d零〇一二三四五六七八九十百])(?:\d{1,3}|[一二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九兩])"
# Slash forms set the floor too: the number before the slash is the floor, the one after it the total. A total without
# a unit must end the phrase, so 8樓/30坪 names no total.
SLASH = re.compile(rf"(?P<floor>{FLOOR_NUMBER})(?P<fu>[樓層Ff])?[/／]"
                   rf"(?:總共|共)?(?P<total>{FLOOR_NUMBER})(?P<tu>[樓層Ff]|(?=$|[，。、；！？,;!?)）]))")
TOTAL_PATTERNS = (
    re.compile(rf"總樓層(?:數|是|為|有|改成|改為|[:：])*(?P<n>{FLOOR_NUMBER})"),
    re.compile(rf"(?:[總一]?共|樓高|地上)(?P<n>{FLOOR_NUMBER})[樓層Ff]"),
    re.compile(rf"(?P<n>{FLOOR_NUMBER})層樓"),
    re.compile(rf"(?P<n>{FLOOR_NUMBER})層的?(?:住宅|電梯|社區)*(?:大樓|大廈|華廈|公寓)"),
)
# A 地下 or B before the number makes it a basement level, and 一層兩戶 is a layout, not a floor.
FLOOR = re.compile(rf"(?<!地下)(?<![Bb])(?P<n>{FLOOR_NUMBER})[樓層Ff](?!{FLOOR_NUMBER}戶)")
ANALYSIS_CUE = re.compile(r"行情|概況|成交量|房價|價格|單價|價差|分布|分佈|趨勢|走勢|漲|比較|比起來|相比|貴|便宜|預算|涵蓋|買得|佔|占|合理|估|多少錢|月租多少|關聯|關係")
PER_PING = re.compile(r"每坪|(?<![\d零一二兩三四五六七八九十百])一坪|單價")  # 「二十一坪」 is a size
PER_PING_AMOUNT = re.compile(rf"(?:{PER_PING.pattern})[^，,。？?！!；;]*萬")  # 「每坪 60 萬以內」 is no budget for a home


def radius(text: str) -> int | None:
    distances = re.findall(rf"({NUMBER}(?:\.\d+)?)(公里|千米|km|公尺|米|m)", text.lower().replace("1,000", "1000"))
    if not distances:
        return None
    value, unit = distances[-1]
    if unit in ("公里", "千米", "km"):
        meters = {"半": 500, "0.5": 500, "一": 1000, "1": 1000, "1.0": 1000}
    else:
        meters = {"五百": 500, "500": 500, "一千": 1000, "1000": 1000}
    if value not in meters:
        raise ChatFailure(422, "請指定 500 公尺或 1 公里的半徑。")
    return meters[value]


def _number(text: str) -> int:
    if text.isdigit():
        return int(text)
    if "十" not in text:
        return CN_DIGITS[text]
    tens, _, ones = text.partition("十")
    return (CN_DIGITS[tens] if tens else 1) * 10 + (CN_DIGITS[ones] if ones else 0)


def _floor_number(text: str) -> int:
    value = _number(text)
    if not 1 <= value <= 150:
        raise ChatFailure(422, "請指定 1 到 150 之間的樓層。")
    return value


def floors(text: str) -> tuple[int | None, int | None]:
    """Floor and total floors named in the question; the caller decides whether they apply."""
    for match in SLASH.finditer(text):
        if match["fu"] or match["tu"]:
            return _floor_number(match["floor"]), _floor_number(match["total"])
    total = None
    for pattern in TOTAL_PATTERNS:
        match = pattern.search(text)
        if match:
            total = _floor_number(match["n"])
            text = f"{text[:match.start()]}，{text[match.end():]}"  # keeps the numbers around it apart
            break
    match = FLOOR.search(text)
    return (_floor_number(match["n"]) if match else None), total


def period(text: str, proposed: int | str | None) -> int | str | None:
    if re.search(r"2017年|2017起|全部歷史|所有歷史|完整歷史", text):
        return HISTORY_PERIOD
    # A property's age and a chart's annual grain are distinct from the query window.
    window = re.sub(rf"(屋齡|房齡|完工|蓋好|落成)[是改為成有才]*{NUMBER}年", "", text)
    years = re.search(rf"({NUMBER})年(半)?(?=以來|之內|內)", window)
    if not years:
        years = re.search(rf"(?:近|過去|這|改成|改|看|用|^|[，。？,])({NUMBER})年(半)?", window)
    if years:
        count = int(years[1]) * 12 if years[1].isdecimal() else YEAR_MONTHS.get(years[1], 0)
        if count and years[2]:
            count += 6
    elif months := re.search(r"(\d+)個?月", window):
        count = int(months[1])
    else:
        return proposed if re.search(rf"{NUMBER}個?月|去年|今年|上季|本季", window) else None
    if not 1 <= count <= 60:
        raise ChatFailure(422, "請指定 1 到 60 個月，或從 2017 年起。")
    return count


def market(text: str, chart: dict, current: dict) -> str | None:
    mentioned = {kind for kind, cue in (("presale", "預售"), ("rent", "租"), ("resale", "成屋(?!齡|型)|中古屋"))
                 if re.search(cue, text)}
    if len(mentioned) > 1 or re.search(r"(?:不要|不看|排除|不是|不含)(?:預售|成屋|租)", text):
        raise ChatFailure(422, "請一次指定一種市場（成屋、預售屋或租金）。")
    if "已申報" in text and "租" in text:
        return "rent_reported"
    if "presale" not in mentioned and chart.get("kind") == "scatter" and area_metrics(
            chart.get("scope", "nearby"), chart.get("x"), chart.get("y")):
        return "resale"
    if mentioned:
        return mentioned.pop()
    if current["kind"] != "resale" and re.search(r"改回.*房價|一般房價|買賣", text):
        return "resale"
    return None


def chart_changes(text: str, incoming: dict, previous: dict | None) -> dict:
    changes = {name: value for name, value in incoming.items() if value is not None}
    if not previous:
        changes.setdefault("scope", "nearby")
        if changes.get("stat") == "median":
            del changes["stat"]  # ChartRequest already defaults to median.
    else:
        cues = {
            "kind": r"折線|長條|直方|散[點布]",
            "scope": r"附近|這裡|這一帶|行政區|縣市|全[臺台]|圖釘|半徑|公尺|公里",
            "color": r"色",
            "stat": r"中位|平均|百分位|筆數|p25|p75",
            "bin_width": r"組距|分組|每|一組",
            "percent": r"百分比|[佔占]比|比例|筆數",
        }
        for field, pattern in cues.items():
            if not re.search(pattern, text, re.I):
                changes.pop(field, None)
        if not re.search(r"對調|交換", text):
            x_axis = re.search("[x橫]軸", text, re.I)
            y_axis = re.search("[y縱]軸", text, re.I)
            metrics = re.search(r"單價|總價|屋齡|坪數|租金|房數|屋型|漲幅|增幅|報酬率|時間", text)
            if not x_axis and (y_axis or not metrics):
                changes.pop("x", None)
            if not y_axis and (x_axis or not metrics):
                changes.pop("y", None)
    if re.search(r"每年|按年|年度|逐年|歷年|各年", text):
        changes["grain"] = "year"
    elif "季" in text:
        changes["grain"] = "quarter"
    else:
        changes.pop("grain", None)
    return changes


DISTRICT = re.compile(r"(?:所在|本|這個)行政區|本區")
WHOLE_DISTRICT = re.compile(r"整個(?:行政)?區|全區")
# Everything a question about the pin's own prices is made of. A place name, a stock or a future word leaves something over.
HERE_WORDS = re.compile(
    rf"這附近|附近|這裡|這邊|這一帶|圖釘|周圍|周邊|目前|現在|最近|過去|以來|之內|以內|整個(?:行政)?區|全區|(?:所在|本|這個)行政區|本區"
    rf"|房價|房子|單價|總價|價格|行情|成交量|成交價?|均價|中位數|平均|漲跌|漲幅|漲價|漲|下跌|跌|變化|變動|走勢|趨勢|貴(?!和)|便宜|差"
    rf"|比較|比起來|相比|多少|幾成|如何|怎麼樣|怎樣|有沒有|是不是|還是|很大|多大|大嗎|大不大|(?!百年){NUMBER}年半?|{NUMBER}個?月"
    r"|[這近來有是和跟與比很嗎呢的了吧，、。？！,?!]")
CHANGE = re.compile(r"漲|跌|變化|變動|走勢|趨勢")
PAST = re.compile(rf"(?:過去|這|(?<!附)近)的?{NUMBER}(?:年|個?月)|以來")  # 「三年之內漲多少」 alone may mean the next three


def about_here(text: str) -> bool:
    return not HERE_WORDS.sub("", text)


TYPE_NAMES = {"apartment": "公寓", "midrise": "華廈", "highrise": "大樓"}
# What a question about prices and rents around the pin may say besides HERE_WORDS.
SUBJECT = re.compile(r"月租金?|租金|租屋|房租|每坪|一坪|多少錢|公寓|華廈|(?:住宅)?大樓|概況|大概|通常"
                     r"|(?:(?:整個|所在|本|這個)?行政區|整個區|全區)[高低]?")


def answerable(text: str) -> dict | None:
    """Query fields for a refused question that names nothing but rents, the pin's district or a price per ping.
    Whatever is left over, such as a place, a stock or a future word, keeps the refusal."""
    if CHANGE.search(text) or not about_here(SUBJECT.sub("，", text)):
        return None
    if "租" in text:
        fields = {} if re.search(r"房價|單價|總價", text) else {"analysis": "summary", "kind": "rent"}
    elif re.search(r"行政區|整個區|全區", text) and re.search(r"比|貴|便宜|差", text):
        fields = {"analysis": "vs_district"}
    else:
        fields = {"analysis": "summary"} if PER_PING.search(text) and "總價" not in text else {}
    types = [name for name, word in TYPE_NAMES.items() if word in text]
    return fields and fields | {"months": period(text, None), "building_types": types or None}


def names_district(text: str) -> bool:
    """The pin's own district. 「整個區」 alone is not enough: 「南港那邊整個區」 is somewhere else."""
    return bool(DISTRICT.search(text) or WHOLE_DISTRICT.search(text) and about_here(text))


def chart_turn(text: str, current: dict):
    return CHART_REQUEST.search(text) or (current["chart"] and CHART_EDIT.search(text))


def interpret_local(question: str, query: dict | None) -> Patch:
    current = query or DEFAULT_QUERY
    # 「屋齡 20 8樓」 are two numbers: keep them apart when the spaces go.
    text = re.sub(r"\s+", "", re.sub(r"(?<=\d)\s+(?=\d{1,3}\s*[樓層Ff/／])", "，", question))
    charting = chart_turn(text, current)
    system, schema = (CHART_SYSTEM, ChartTurn) if charting else (QUERY_SYSTEM, QueryTurn)
    instruction = FOLLOW_UP if query else FIRST
    if not charting and names_district(text):
        instruction += "圖釘與所在行政區都在可查範圍，兩者價差用 vs_district。"
    saved = json.dumps(query, ensure_ascii=False) if query else "（尚無）"
    message = f"{instruction}\n目前條件：{saved}\n問題：{question}"
    patch = qwen_classify(system, message, schema, check=lambda reply: conflict(text, query, reply))
    return ground(text, patch, query)


def conflict(text: str, query: dict | None, patch: Patch) -> str | None:
    """Feedback when the guards would change the merged query, that is, the reply disagrees with the question."""
    current = query or DEFAULT_QUERY
    try:
        grounded = ground(text, patch, query)
        if patch.intent != "query" or grounded.intent != "query":
            return None
        wanted, proposed = merge(current, grounded)[0], merge(current, patch)[0]
    except (ChatFailure, ValueError):  # the question itself cannot be answered, or the raw reply cannot merge
        return None
    fixes = [f"{field} 應為 {json.dumps(value, ensure_ascii=False) if value is not None else 'null（沿用目前條件）'}"
             for field, value in grounded.model_dump(mode="json").items()
             if field in wanted and wanted[field] != proposed[field]]
    return f"依問題原文，請改成：{'；'.join(fixes)}。" if fixes else None


def ground(text: str, patch: Patch, query: dict | None) -> Patch:
    """Keep only the edits this turn's text supports; 422 when the question itself cannot be answered."""
    current = query or DEFAULT_QUERY
    previous = current["chart"]
    charting = chart_turn(text, current)
    district = names_district(text)
    if re.search(r"未來|明年|後年|預測|再過" + NUMBER + "年", text):
        return Patch(intent="unsupported", reason="forecast", **dict.fromkeys(DEFAULT_QUERY))
    if (patch.reason in ("rent_trend", "forecast") and CHANGE.search(text) and PAST.search(text) and about_here(text)
            and (past := period(text, None))):
        # The refusal contradicts the question, which names a past period and no rent: it asks how prices moved.
        return Patch(**dict.fromkeys(Patch.model_fields) | {"intent": "query", "analysis": "trend", "months": past})
    if patch.intent == "unsupported" or patch.reason:
        if patch.reason != "forecast" and (fields := answerable(text)):
            return Patch(**dict.fromkeys(Patch.model_fields) | {"intent": "query"} | fields)
        return Patch(intent="unsupported", reason=patch.reason or "out_of_scope", **dict.fromkeys(DEFAULT_QUERY))

    values = patch.model_dump()
    values["months"] = period(text, patch.months)
    values["radius_m"] = radius(text)
    # The model may swap or invent floors; charts have no floor filter.
    values["floor"], values["total_floors"] = (None, None) if charting else floors(text)
    for field, cue in FILTER_CUES.items():
        if not re.search(cue, text, re.I):
            values[field] = None
    if ALL_TYPES.search(text):
        values["building_types"] = list(DEFAULT_QUERY["building_types"])
    if charting:
        values["budget_wan"] = None
        values["analysis"] = "chart"
        values["chart"] = chart_changes(text, values["chart"] or {}, previous)
    elif district and patch.analysis == "by_type" and re.search(r"圖釘|附近|周邊", text) and not re.search(
            r"屋型|房型|公寓|華廈|大樓", text):
        values["analysis"] = "vs_district"
    elif query and not ANALYSIS_CUE.search(text):
        values["analysis"] = None
    analysis = values["analysis"] or current["analysis"]
    if PER_PING.search(text) and "總價" not in text and (analysis in (None, "total_hist") or analysis == "budget" and (
            values["budget_wan"] is None or PER_PING_AMOUNT.search(text))):
        # The model named no analysis, or one that prices the whole home; the question asks for a price per ping.
        values["analysis"], values["budget_wan"] = "summary", None
    elif "總價" in text and not PER_PING.search(text) and "租" not in text and (
            analysis in (None, "summary") or analysis == "budget" and not (values["budget_wan"] or current["budget_wan"])):
        values["analysis"] = "total_hist"  # the reverse: a total price asked, a price per ping or a budget chosen
    values["kind"] = market(text, values["chart"] or {}, current)
    return Patch.model_validate(values)
