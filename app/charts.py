"""Typed general chart tool: one validated ChartRequest in, one JSON-safe chart dict out.

Every number comes from parameterised DuckDB SQL over the same SCOPED population the analysis uses.
Formulas are parsed into a small fixed tree; request text is never executed and never pasted into SQL.
Summary values need at least MIN_MEDIAN_N deals. Individual points and bin counts are shown as they are, except with
`public`: then a scatter shows medians of groups and thin bins are withheld (north-star principle 8).
"""
from __future__ import annotations

import calendar
import math
import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from app.analysis_query import (
    GROUPED_NOTE,
    MIN_MEDIAN_N,
    MIN_SAMPLE_N,
    SCOPED,
    TYPE_LABELS,
    TYPE_ORDER,
    grouped_points,
    hide_bins,
    period_start,
    _nearby_label,
)

KINDS = ("resale", "presale", "rent", "rent_reported")
AREA_SCOPES = ("county", "county_and_neighbors", "mainland")
CATEGORIES = ("time", "scope", "building_type", "county", "town")
CATEGORY_LABELS = {"time": "時間", "scope": "範圍", "building_type": "屋型", "county": "縣市", "town": "行政區"}
STAT_LABELS = {"median": "中位數", "mean": "平均數", "p25": "第 25 百分位", "p75": "第 75 百分位", "count": "筆數"}
STAT_QUANTILE = {"median": 0.5, "p25": 0.25, "p75": 0.75}
SCATTER_CAP = 300
MAX_FORMULA_CHARS = 80
MAX_FORMULA_TOKENS = 40
MAX_DEPTH = 4
MAX_CONSTANT = 1_000_000.0
# Default bin widths for resale and presale only. Rents are in 元 and 元/坪/月, so they need an explicit width.
DEFAULT_BIN = {"total_wan": 500, "age_years": 5, "area_ping": 5, "price_wan_ping": 5, "rooms": 1}
MAX_BINS = 200

# name -> (SQL column, Chinese label, unit dimensions). Dimensions: money, 坪, 年, 房, and 月 for rent only.
FIELDS: dict[str, tuple[str, str, dict[str, int]]] = {
    "age_years": ("s.age_years", "屋齡", {"年": 1}),
    "area_ping": ("s.area_ping", "面積", {"坪": 1}),
    "rooms": ("d.rooms", "房數", {"房": 1}),
    "total_wan": ("s.total_wan", "總價", {"money": 1}),
    "price_wan_ping": ("s.price_wan_ping", "單價", {"money": 1, "坪": -1}),
}
NUMERIC = tuple(FIELDS)
RENT_PER_MONTH = ("total_wan", "price_wan_ping")  # rent SCOPED values are per month

# Area scopes come from app.chart_regions. Their values are per region, so formulas may combine only these fields.
AREA_FIELDS = {
    "price_cagr": ("年化房價增幅", "%"),
    "gross_rental_yield": ("毛租金報酬率", "%"),
    "price_wan_ping": ("成交單價中位數（期末年）", "萬元/坪"),
    "rent_per_ping": ("租金單價", "元/坪/月"),
}
# Source units as dimensions, used to refuse + and - across different units. Constants carry no unit.
AREA_DIMS = {
    "price_cagr": {"%": 1}, "gross_rental_yield": {"%": 1},
    "price_wan_ping": {"萬元": 1, "坪": -1}, "rent_per_ping": {"元": 1, "坪": -1, "月": -1},
}
AREA_FORMULA_FIELDS = tuple(dict.fromkeys((*NUMERIC, *AREA_FIELDS)))
AREA_ONLY_FIELDS = AREA_FIELDS.keys() - FIELDS.keys()


def area_metrics(scope: str, x: str | None, y: str | None) -> bool:
    """Nearby scatter uses individual deals unless either axis needs sales and leases by cell."""
    return scope in AREA_SCOPES or (scope == "nearby" and any(
        name in AREA_ONLY_FIELDS for axis in (x, y) for name in re.findall(r"[a-z_]+", axis or "")
    ))


MAX_RESULT = 1e12  # larger formula results are refused rather than sent to the chart

_TOKEN = re.compile(r"(\d+(?:\.\d+)?)|([a-z_]+)|([-+*/()])")


class ChartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Literal["line", "bars", "hist", "scatter"]
    x: str | None = None
    y: str | None = None
    color: Literal["building_type", "county", "town", "scope"] | None = None
    scope: Literal["nearby", "district", "county", "county_and_neighbors", "mainland"] = "nearby"
    grain: Literal["auto", "year", "quarter"] = "auto"
    stat: Literal["median", "mean", "p25", "p75", "count"] = "median"
    bin_width: int | None = None
    percent: bool = False

    @model_validator(mode="after")
    def _axis_text(self) -> "ChartRequest":
        grouped = area_metrics(self.scope, self.x, self.y)
        for text in (self.x, self.y):
            if text is None or text in CATEGORIES or text in NUMERIC:
                continue
            if text in AREA_FIELDS:
                if not grouped:
                    raise ValueError(f"「{text}」請用圖釘附近的小區域或縣市比較。")
                continue
            node = parse_formula(text, AREA_FORMULA_FIELDS)  # raises ValueError with the reason
            used = _fields_in(node)
            if grouped or any(name not in FIELDS for name in used):
                if not grouped:
                    raise ValueError(f"「{text}」請用圖釘附近的小區域或縣市比較。")
                if any(name not in AREA_FIELDS for name in used):
                    raise ValueError(f"區域公式只能使用區域欄位（{'、'.join(AREA_FIELDS)}），不能混入成交欄位。")
                _tree_dims(node, AREA_DIMS, "area")  # refuses + and - across different units
        return self

    @field_validator("bin_width")
    @classmethod
    def _bin_width(cls, value: int | None) -> int | None:
        if value is not None and not 0 < value <= 1_000_000:
            raise ValueError("分組寬度必須介於 1 與 1,000,000 之間。")
        return value


# ---------- formulas: + - * / and parentheses over registered numeric fields and constants ----------

def _tokenize(text: str) -> list[tuple[str, str]]:
    if not text.strip():
        raise ValueError("公式不可為空。")
    if len(text) > MAX_FORMULA_CHARS:
        raise ValueError(f"公式過長（上限 {MAX_FORMULA_CHARS} 字元）。")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        match = _TOKEN.match(text, pos)
        if match is None:
            raise ValueError(f"公式含不允許的字元「{text[pos]}」；只能使用欄位、數字與 + - * / ( )。")
        pos = match.end()
        if match.group(1):
            tokens.append(("num", match.group(1)))
        elif match.group(2):
            tokens.append(("name", match.group(2)))
        else:
            tokens.append(("op", match.group(3)))
    if len(tokens) > MAX_FORMULA_TOKENS:
        raise ValueError(f"公式過長（上限 {MAX_FORMULA_TOKENS} 個符號）。")
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], allowed: tuple[str, ...]):
        self.tokens = tokens
        self.pos = 0
        self.allowed = allowed

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def parse(self) -> tuple:
        node = self._sum(0)
        if self._peek() is not None:
            raise ValueError(f"公式在「{self._peek()[1]}」附近無法解析。")
        return node

    def _sum(self, depth: int) -> tuple:
        node = self._product(depth)
        while (tok := self._peek()) and tok[0] == "op" and tok[1] in ("+", "-"):
            self.pos += 1
            node = ("bin", tok[1], node, self._product(depth))
        return node

    def _product(self, depth: int) -> tuple:
        node = self._factor(depth)
        while (tok := self._peek()) and tok[0] == "op" and tok[1] in ("*", "/"):
            self.pos += 1
            node = ("bin", tok[1], node, self._factor(depth))
        return node

    def _factor(self, depth: int) -> tuple:
        tok = self._peek()
        if tok is None:
            raise ValueError("公式不完整。")
        self.pos += 1
        if tok[0] == "num":
            value = float(tok[1])
            if value > MAX_CONSTANT:
                raise ValueError(f"公式常數 {tok[1]} 超過上限 {MAX_CONSTANT:,.0f}。")
            return ("num", value)
        if tok[0] == "name":
            if tok[1] not in self.allowed:
                raise ValueError(f"公式不能使用「{tok[1]}」；可用欄位：{'、'.join(self.allowed)}。")
            return ("field", tok[1])
        if tok[1] == "(":
            if depth + 1 > MAX_DEPTH:
                raise ValueError(f"公式括號巢狀超過 {MAX_DEPTH} 層。")
            node = self._sum(depth + 1)
            if self._peek() != ("op", ")"):
                raise ValueError("公式缺少右括號。")
            self.pos += 1
            return node
        raise ValueError(f"公式在「{tok[1]}」附近無法解析。")


def parse_formula(text: str, allowed: tuple[str, ...] = NUMERIC) -> tuple:
    """Return the expression tree. Raises ValueError for anything outside the grammar or the allowed fields."""
    return _Parser(_tokenize(text), allowed).parse()


def _fields_in(node: tuple) -> list[str]:
    if node[0] == "num":
        return []
    if node[0] == "field":
        return [node[1]]
    return _fields_in(node[2]) + _fields_in(node[3])


def _dims_of(node: tuple, market: str) -> dict[str, int]:
    field_dims = {name: dict(spec[2]) for name, spec in FIELDS.items()}
    if market in ("rent", "rent_reported"):
        for name in RENT_PER_MONTH:
            field_dims[name]["月"] = -1
    return _tree_dims(node, field_dims, market)


def _tree_dims(node: tuple, field_dims: dict[str, dict[str, int]], market: str) -> dict[str, int]:
    if node[0] == "num":
        return {}
    if node[0] == "field":
        return dict(field_dims[node[1]])
    _, op, left, right = node
    a, b = _tree_dims(left, field_dims, market), _tree_dims(right, field_dims, market)
    if op in ("+", "-"):
        if _clean_dims(a) != _clean_dims(b):
            raise ValueError(f"公式的「{op}」兩邊單位不同：{_unit_text(a, market)} 與 {_unit_text(b, market)}。")
        return _clean_dims(a)
    sign = 1 if op == "*" else -1
    return _clean_dims({k: a.get(k, 0) + sign * b.get(k, 0) for k in set(a) | set(b)})


def _clean_dims(dims: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in dims.items() if v}


def _unit_text(dims: dict[str, int], market: str) -> str:
    names = {"money": "元" if market in ("rent", "rent_reported") else "萬元"}
    dims = _clean_dims(dims)
    if not dims:
        return "無單位"
    up = "·".join(names.get(k, k) for k in sorted(dims) if dims[k] > 0 for _ in range(dims[k]))
    down = "/".join(names.get(k, k) for k in sorted(dims) if dims[k] < 0 for _ in range(-dims[k]))
    return (up or "1") + (f"/{down}" if down else "")


def _sql(node: tuple, params: dict[str, Any]) -> str:
    """SQL text for a node. Constants become named parameters; the division guards against zero."""
    if node[0] == "num":
        name = f"c{len(params)}"
        params[name] = node[1]
        return f"CAST(${name} AS DOUBLE)"
    if node[0] == "field":
        return f"CAST({FIELDS[node[1]][0]} AS DOUBLE)"
    _, op, left, right = node
    a, b = _sql(left, params), _sql(right, params)
    if op == "/":
        return f"({a} / NULLIF({b}, 0))"
    return f"({a} {op} {b})"


def _axis(text: str, market: str, params: dict[str, Any]) -> tuple[str, str, str]:
    """(SQL, unit text, label) for a numeric field or formula."""
    node = ("field", text) if text in FIELDS else parse_formula(text)
    unit = _unit_text(_dims_of(node, market), market)
    name = FIELDS[text][1] if text in FIELDS else f"公式 {text}"
    return _sql(node, params), unit, f"{name}（{unit}）"


# ---------- request checks, periods and SQL helpers ----------

def _forbid(req: ChartRequest, names: tuple[str, ...], why: str) -> None:
    defaults = {"color": None, "grain": "auto", "stat": "median", "bin_width": None, "percent": False, "y": None}
    for name in names:
        if getattr(req, name) != defaults[name]:
            raise ValueError(f"{why}不使用 {name} 參數。")


def _check(req: ChartRequest) -> None:
    if req.color == "scope" and req.kind != "line":
        raise ValueError("只有折線圖可用 color=scope 比較範圍。")
    if req.kind == "line":
        if req.x != "time":
            raise ValueError("折線圖的 x 必須是 time（時間）。")
        _forbid(req, ("bin_width", "percent"), "折線圖")
    elif req.kind == "bars":
        if req.x not in CATEGORIES:
            raise ValueError(f"長條圖的 x 必須是 {'、'.join(CATEGORIES)} 其中之一。")
        if req.x == "scope" and req.color:
            raise ValueError("範圍長條圖不能再分色。")
        if req.x != "time":
            _forbid(req, ("grain",), "非時間的長條圖")
        _forbid(req, ("bin_width", "percent"), "長條圖")
    elif req.kind == "hist":
        if req.x is None or req.x in CATEGORIES:
            raise ValueError("直方圖的 x 必須是數值欄位或公式。")
        _forbid(req, ("y", "color", "stat", "grain"), "直方圖")
    else:  # scatter
        if req.x is None or req.y is None or req.x in CATEGORIES or req.y in CATEGORIES:
            raise ValueError("散點圖的 x 與 y 都必須是數值欄位或公式。")
        _forbid(req, ("stat", "grain", "bin_width", "percent"), "散點圖")
    if req.kind in ("line", "bars"):
        if req.stat == "count" and req.y is not None:
            raise ValueError("統計為筆數時不需要 y。")
        if req.stat != "count" and req.y is None:
            raise ValueError("折線圖與長條圖需要 y（或將 stat 設為 count）。")
        if req.y is not None and req.y in CATEGORIES:
            raise ValueError("y 必須是數值欄位或公式。")


def _grain(req: ChartRequest, months: int | str) -> str | None:
    if not (req.kind == "line" or (req.kind == "bars" and req.x == "time")):
        return None
    if req.grain != "auto":
        return req.grain
    return "quarter" if isinstance(months, int) and months <= 36 else "year"  # since_2017 counts as long


def _periods(grain: str, start: date, end: date) -> list[tuple[str, date, date]]:
    """(label, first day, last day) for every calendar period touching the window."""
    out: list[tuple[str, date, date]] = []
    for year in range(start.year, end.year + 1):
        if grain == "year":
            out.append((str(year), date(year, 1, 1), date(year, 12, 31)))
            continue
        for quarter in range(1, 5):
            last_month = quarter * 3
            first = date(year, last_month - 2, 1)
            last = date(year, last_month, calendar.monthrange(year, last_month)[1])
            if last >= start and first <= end:
                out.append((f"{year}-Q{quarter}", first, last))
    return out


def _bind(sql: str, params: dict[str, Any]) -> dict[str, Any]:
    return {name: params[name] for name in set(re.findall(r"\$(\w+)", sql))}


def _run(con, name: str, sql: str, params: dict[str, Any]) -> tuple[list[tuple], dict]:
    bound = _bind(sql, params)
    return con.execute(sql, bound).fetchall(), {"name": name, "sql": sql, "params": bound}


def _agg(stat: str, expr: str) -> str:
    return f"avg({expr})" if stat == "mean" else f"quantile_cont({expr}, {STAT_QUANTILE[stat]})"


def _safe(value: Any) -> Any:
    if isinstance(value, (float, int)) and (not math.isfinite(value) or abs(value) > MAX_RESULT):
        raise ValueError("計算結果超過顯示上限，請調整公式或常數。")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _flag(n: int) -> str | None:
    return "樣本偏少（n<20）" if n < MIN_SAMPLE_N else None


COLOR_SQL = {"building_type": "s.building_type", "county": "d.county", "town": "d.town"}


def _grouped(con, name: str, keys: list[str], where: str, expr: str, stat: str,
             params: dict[str, Any]) -> tuple[dict[tuple, tuple], dict]:
    """One aggregate per group over individual deals. Values under MIN_MEDIAN_N deals are withheld."""
    value = f"count({expr})" if stat == "count" else \
        f"CASE WHEN count({expr}) >= {MIN_MEDIAN_N} THEN round({_agg(stat, expr)}, 1) END"
    select = ", ".join(f"{key} AS g{i}" for i, key in enumerate(keys))
    groups = ", ".join(f"g{i}" for i in range(len(keys)))
    sql = f"""{SCOPED}
SELECT {select}, count({expr}) AS n, count(*) - count({expr}) AS missing, {value} AS value
FROM scoped AS s JOIN deals AS d USING (deal_id)
WHERE {where}
GROUP BY {groups}"""
    rows, entry = _run(con, name, sql, params)
    k = len(keys)
    return {tuple(row[:k]): (row[k], row[k + 1], row[k + 2]) for row in rows}, entry


SHARED_SCOPE_WARNING = "附近與行政區的成交可能重疊，兩範圍各自列示筆數，不加總。"


def _scope_names(labels: dict[str, str]) -> dict[str, str]:
    return {"nearby": labels["nearby"], "district": f"{labels['district']}（有座標）"}


def _time(con, req: ChartRequest, market: str, params: dict[str, Any], grain: str, start: date, end: date,
          labels: dict[str, str], warnings: list[str]) -> dict:
    if req.y is None:
        expr, y_unit, y_label = "1", "件", "筆數"
    else:
        expr, y_unit, y_label = _axis(req.y, market, params)
    label_sql = ("CAST(year(s.trade_date) AS VARCHAR)" if grain == "year" else
                 "CAST(year(s.trade_date) AS VARCHAR) || '-Q' || CAST(quarter(s.trade_date) AS VARCHAR)")
    compare = req.color == "scope"  # both scopes use located deals, as the scope bars do
    if compare:
        keys, where = [label_sql, "s.scope"], "s.located AND s.scope IN ('nearby', 'district')"
    else:
        keys = [label_sql] + ([COLOR_SQL[req.color]] if req.color else [])
        where = "s.scope = $chart_scope"
    found, entry = _grouped(con, "time", keys, where, expr, req.stat, params)
    periods = _periods(grain, start, end)
    partial = [label for label, first, last in periods if max(first, start) != first or min(last, end) != last]
    if partial:
        warnings.append(f"以下期間資料不完整（窗口未涵蓋整段）：{'、'.join(partial)}。")
    names = _scope_names(labels)
    if compare:
        colors = ["nearby", "district"]
    elif req.color:
        colors = sorted({key[1] for key in found})
    else:
        colors = [None]
    rows = []
    for color in colors:
        for label, _first, _last in periods:
            key = (label, color) if req.color else (label,)
            n, _missing, value = found.get(key, (0, 0, None))
            rows.append({"x": label, "y": value, "n": n, "color": names[color] if compare else color,
                         "flag": None if req.stat == "count" else _flag(n)})
    if compare:
        total = missing = None  # the two scopes overlap, so their counts are not added together
        warnings.append(SHARED_SCOPE_WARNING)
    else:
        total = sum(n for n, _m, _v in found.values())
        missing = sum(m for _n, m, _v in found.values())
    period = "年" if grain == "year" else "季"
    if any(0 < row["n"] < MIN_SAMPLE_N for row in rows):
        warnings.append("部分期間樣本偏少（n<20），僅供參考。")
    if req.stat != "count" and any(row["n"] and row["y"] is None for row in rows):
        warnings.append(f"部分期間樣本不足 {MIN_MEDIAN_N} 筆，統計值不顯示。")
    scope_text = f"{names['nearby']} 與 {names['district']}" if compare else labels[req.scope]
    count = req.stat == "count"
    return {"rows": rows, "n": total, "missing": missing, "sql": [entry], "grain": grain,
            "x_label": "年度" if grain == "year" else "季度",
            "y_label": "筆數" if count else f"{STAT_LABELS[req.stat]}：{y_label}",
            "x_unit": "", "y_unit": "件" if count else y_unit,
            "title": f"{scope_text}：每{period}筆數" if count
            else f"{scope_text}：每{period}{STAT_LABELS[req.stat]}（{y_label}）"}


def _categories(con, req: ChartRequest, market: str, params: dict[str, Any], labels: dict[str, str],
                warnings: list[str]) -> dict:
    if req.y is None:
        expr, y_unit, y_label = "1", "件", "筆數"
    else:
        expr, y_unit, y_label = _axis(req.y, market, params)
    if req.x == "scope":
        keys, where = ["s.scope"], "s.located"  # both sides use only located deals
    else:
        keys, where = [COLOR_SQL[req.x] if req.x in COLOR_SQL else "s.scope"], "s.scope = $chart_scope"
    if req.color:
        keys.append(COLOR_SQL[req.color])
    found, entry = _grouped(con, "categories", keys, where, expr, req.stat, params)
    if req.x == "scope":
        names = _scope_names(labels)
        order = ["nearby", "district"]
    elif req.x == "building_type":
        names = {kind: TYPE_LABELS[kind] for kind in TYPE_ORDER}
        order = [kind for kind in TYPE_ORDER if kind in params["types"]]
    else:
        names = {}
        order = sorted({key[0] for key in found})
    colors = sorted({key[1] for key in found}) if req.color else [None]
    rows = []
    for category in order:
        for color in colors:
            key = (category, color) if req.color else (category,)
            n, _missing, value = found.get(key, (0, 0, None))
            rows.append({"x": names.get(category, category), "y": value, "n": n, "color": color,
                         "flag": None if req.stat == "count" else _flag(n)})
    if any(0 < row["n"] < MIN_SAMPLE_N for row in rows):
        warnings.append("部分類別樣本偏少（n<20），僅供參考。")
    if req.x == "scope":
        total = missing = None  # the two scopes overlap, so their counts are not added together
        warnings.append(SHARED_SCOPE_WARNING)
    else:
        total = sum(n for n, _m, _v in found.values())
        missing = sum(m for _n, m, _v in found.values())
    x_label = CATEGORY_LABELS[req.x]
    count = req.stat == "count"
    return {"rows": rows, "n": total, "missing": missing, "sql": [entry], "x_label": x_label,
            "y_label": "筆數" if count else f"{STAT_LABELS[req.stat]}：{y_label}",
            "x_unit": "", "y_unit": "件" if count else y_unit,
            "title": f"{labels[req.scope]}：各{x_label}的{y_label}{STAT_LABELS[req.stat]}" if not count
            else f"{labels[req.scope]}：各{x_label}的筆數"}


def _num(value: float) -> str:
    return f"{value:,.10g}"


def _hist(con, req: ChartRequest, market: str, params: dict[str, Any], labels: dict[str, str],
          warnings: list[str], public: bool) -> dict:
    expr, unit, x_label = _axis(req.x, market, params)
    width = req.bin_width
    if width is None:
        width = DEFAULT_BIN.get(req.x) if market not in ("rent", "rent_reported") else None
        if width is None:
            raise ValueError(f"請指定 bin_width（{x_label} 沒有預設分組寬度）。")
    params["w"] = float(width)
    # Bin b covers [b * width, (b + 1) * width): floor, so 500 falls in [500, 1000). Non-finite values are missing.
    sql = f"""{SCOPED}
SELECT CASE WHEN {expr} IS NULL OR NOT isfinite({expr}) THEN NULL ELSE floor({expr} / $w) END AS b, count(*) AS n
FROM scoped AS s JOIN deals AS d USING (deal_id)
WHERE s.scope = $chart_scope
GROUP BY b"""
    found, entry = _run(con, "hist", sql, params)
    counts = {int(b): n for b, n in found if b is not None}
    missing = sum(n for b, n in found if b is None)
    total = sum(counts.values())
    rows: list[dict] = []
    if counts:
        first, last = min(counts), max(counts)
        if last - first + 1 > MAX_BINS:
            raise ValueError(f"分組數超過 {MAX_BINS} 組，請加大 bin_width。")
        for b in range(first, last + 1):
            lo, hi = b * width, (b + 1) * width
            n = counts.get(b, 0)
            y = round(n / total * 100, 1) if req.percent else n
            rows.append({"x": f"{_num(lo)}–{_num(hi)}", "from": lo, "to": hi, "y": y, "n": n, "color": None})
    if public:
        default = DEFAULT_BIN.get(req.x) if market not in ("rent", "rent_reported") else None
        thin = sum(row["n"] for row in rows if row["n"] < MIN_MEDIAN_N)
        if thin * 2 > total and (default is None or width < default):  # narrow bins would locate single deals
            raise ValueError(f"分組太細，多數成交落在不足 {MIN_MEDIAN_N} 筆的分組，請加大 bin_width。")
        rows = hide_bins(rows, ("n", "y"))
        if any("few" in row for row in rows):
            warnings.append(f"少於 {MIN_MEDIAN_N} 筆的分組不顯示筆數；只有一組時，另一組也不顯示，以免推算。")
    if total and total < MIN_SAMPLE_N:
        warnings.append(f"樣本偏少（n={total}<20），僅供參考。")
    return {"rows": rows, "n": total, "missing": missing, "sql": [entry], "x_label": x_label,
            "y_label": "占比" if req.percent else "件數", "x_unit": unit, "y_unit": "%" if req.percent else "件",
            "bin_width": float(width), "bin_rule": "左閉右開 [from, to)",
            "title": f"{labels[req.scope]}：{x_label}分布（{'占比' if req.percent else '件數'}）"}


def _scatter(con, req: ChartRequest, market: str, params: dict[str, Any], labels: dict[str, str],
             warnings: list[str], public: bool) -> dict:
    xs, x_unit, x_label = _axis(req.x, market, params)
    ys, y_unit, y_label = _axis(req.y, market, params)
    color_sql = COLOR_SQL[req.color] if req.color else "NULL"
    from_where = "FROM scoped AS s JOIN deals AS d USING (deal_id) WHERE s.scope = $chart_scope"
    stats_sql = f"""{SCOPED}
SELECT count(*) AS total, count(*) FILTER (WHERE ok) AS valid
FROM (SELECT ({xs}) IS NOT NULL AND ({ys}) IS NOT NULL AS ok {from_where})"""
    stats, stats_entry = _run(con, "scatter_count", stats_sql, params)
    total, valid = stats[0]
    if public:
        points_sql = SCOPED + grouped_points(xs, ys, color_sql, "s.deal_id",
                                             f"{from_where} AND ({xs}) IS NOT NULL AND ({ys}) IS NOT NULL")
    else:
        points_sql = f"""{SCOPED}
SELECT {xs} AS x, {ys} AS y, {color_sql} AS color
{from_where} AND ({xs}) IS NOT NULL AND ({ys}) IS NOT NULL
ORDER BY hash(s.deal_id), s.deal_id
LIMIT {SCATTER_CAP}"""
    found, points_entry = _run(con, "scatter_points", points_sql, params)
    if valid > SCATTER_CAP and not public:
        warnings.append(f"散點僅列 {SCATTER_CAP} 筆（依固定雜湊排序取樣）；統計與筆數以全部 {valid} 筆計。")
    if 0 < valid < MIN_SAMPLE_N:
        warnings.append(f"樣本偏少（n={valid}<20），僅供參考。")
    rows = [{"x": x, "y": y, "n": n[0] if n else 1, "color": color} for x, y, color, *n in found]
    if public and (left := valid - sum(row["n"] for row in rows)):
        warnings.append(f"{left} 筆屬於不足 {MIN_MEDIAN_N} 筆的分組，未畫出。")
    return {"rows": rows, "n": valid, "missing": total - valid, "sql": [stats_entry, points_entry],
            "x_label": f"{x_label}", "y_label": f"{y_label}", "x_unit": x_unit, "y_unit": y_unit,
            "title": f"{labels[req.scope]}：{x_label} 與 {y_label}{f'（{GROUPED_NOTE}）' if public else ''}"}


class _Undefined(Exception):
    """A formula has no value for one region (division by zero, non-finite). That region is excluded with this reason."""


def _calc(node: tuple, record: dict) -> float:
    if node[0] == "num":
        return node[1]
    if node[0] == "field":
        return float(record[node[1]])
    _, op, left, right = node
    a, b = _calc(left, record), _calc(right, record)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if b == 0:
        raise _Undefined("分母為零")
    return a / b


def _evaluate(node: tuple, record: dict) -> float | None:
    """Value of a parsed regional axis for one region. None when a source field is missing."""
    if any(record.get(name) is None for name in _fields_in(node)):
        return None
    value = _calc(node, record)
    if not math.isfinite(value):
        raise _Undefined("計算結果不是有限數")
    if abs(value) > MAX_RESULT:
        raise ValueError(f"公式結果 {value:,.3g} 超過顯示上限 1e12，請調整公式或常數。")
    return value


def _area_node(text: str) -> tuple:
    node = parse_formula(text, AREA_FORMULA_FIELDS)
    used = _fields_in(node)
    if not used or any(name not in AREA_FIELDS for name in used):
        raise ValueError(f"區域比較的 x、y 只能是：{'、'.join(AREA_FIELDS)}（可用 + - * / 組合）。")
    return node


def _area_axis(text: str, node: tuple) -> tuple[str, str]:
    """(label, unit). A formula shows its source units; no automatic scaling is applied to it."""
    if node[0] == "field":
        return AREA_FIELDS[node[1]]
    sources = "、".join(f"{name} {AREA_FIELDS[name][1]}" for name in dict.fromkeys(_fields_in(node)))
    return f"公式 {text}（來源單位：{sources}）", _unit_text(_tree_dims(node, AREA_DIMS, "area"), "area")


def _area(con, req: ChartRequest, query: dict, place: dict, *, boundary, years) -> dict:
    if req.kind != "scatter":
        raise ValueError("小區域、縣市與全臺比較只支援散點圖。")
    xnode, ynode = _area_node(req.x), _area_node(req.y)
    if years is None:
        raise ValueError("完整年份不足，無法比較縣市或區域（至少需要兩個完整年度）。")
    grid = req.scope == "nearby"
    if grid:
        from app.chart_regions import GRID_CELL_M, grid_metrics
        if req.color:
            raise ValueError("附近方格可能跨行政區，請取消分色。")
        records, exclusions, sql = grid_metrics(con, query, place, *years)
        radius = query["radius_m"]
        distance = "1 公里" if radius == 1000 else f"{radius} 公尺"
        scope_label = f"圖釘 {distance}內，每格 {GRID_CELL_M} 公尺見方"
    else:
        from app.chart_regions import district_metrics
        if req.color not in (None, "county"):
            raise ValueError("縣市比較只能用 county 分色。")
        records, exclusions, sql = district_metrics(con, query, place, req.scope, *years, boundary)
        scope_label = {"county": place["county"], "county_and_neighbors": f"{place['county']}與鄰近縣市",
                       "mainland": "全臺本島"}[req.scope]
    x_label, x_unit = _area_axis(req.x, xnode)
    y_label, y_unit = _area_axis(req.y, ynode)
    rows, missing, formula_excluded = [], 0, []
    for record in records:
        try:
            x_value, y_value = _evaluate(xnode, record), _evaluate(ynode, record)
        except _Undefined as reason:
            region = {"label": record["label"]} if grid else {"county": record["county"], "town": record["town"]}
            formula_excluded.append({**region, "reason": str(reason)})
            continue
        if x_value is None or y_value is None:
            missing += 1
            continue
        county, town = record.get("county"), record.get("town")
        rows.append({"x": x_value, "y": y_value, "n": int(record["n_end"]),
                     "color": county if req.color else None,
                     "label": record["label"] if grid else county if town == county else f"{county}{town}",
                     "selected": bool(record["selected"]), "n_start": record["n_start"],
                     "n_end": record["n_end"], "n_rent": record["n_rent"],
                     "flag": "估計值，非預測" + ("；n<20" if min(record["n_start"], record["n_end"], record["n_rent"]) < MIN_SAMPLE_N else "")})
    warnings = ["統計推估（估計值），非預測，不構成鑑價。"]
    if grid:
        warnings.append(f"只算半徑內已定位的交易。每格期初、期末成屋與期末租約各需 {MIN_SAMPLE_N} 筆。")
        if not rows:
            warnings.append("沒有可繪製的方格。" + ("可展開未納入的區域查看原因。" if exclusions else ""))
    if missing:
        warnings.append(f"{missing} 個區域缺少所選指標，未列入散點。")
    if xnode[0] != "field" or ynode[0] != "field":
        warnings.append("公式以區域數值直接計算，不做單位換算（例如 ×10000、×100 只是倍數），單位依來源欄位標示。")
    if formula_excluded:
        warnings.append(f"{len(formula_excluded)} 個區域因公式無有效值，未列入散點。")
    return {"rows": rows, "n": len(rows), "missing": missing, "sql": list(sql),
            "excluded": list(exclusions) + formula_excluded,
            "scope_label": scope_label, "grain": None, "bin_width": None,
            "x_label": x_label, "y_label": y_label, "x_unit": x_unit, "y_unit": y_unit,
            "title": f"{scope_label}：{x_label} 與 {y_label}（估計值）",
            "window": {"start_year": years[0], "end_year": years[1]}, "warnings": warnings, "estimate": True}


def create_chart(con, req: ChartRequest, query: dict, place: dict, today: date, *, boundary=None,
                 years: tuple[int, int] | None = None, public: bool = False) -> dict:
    """Build one chart from the open connection and return a JSON-safe dict (see module docstring)."""
    market = query.get("kind", "resale")
    if market not in KINDS:
        raise ValueError(f"不支援的市場「{market}」；可用 resale、presale、rent。")
    _check(req)
    if market == "rent_reported" and (req.kind != "line" or req.x != "time"):
        raise ValueError("已申報住宅租約提供年度租金走勢。")
    radius = int(query["radius_m"])
    district = place["town"] if place["town"] == place["county"] else f"{place['county']}{place['town']}"
    if area_metrics(req.scope, req.x, req.y):
        if market != "resale":
            raise ValueError("小區域與縣市比較只支援成屋搭配整戶租賃。")
        body = _area(con, req, query, place, boundary=boundary, years=years)
        return _safe({"kind": req.kind, "scope": req.scope, "market": market, "stat": None,
                      "percent": req.percent, **body})
    months = query["months"]
    start = period_start(today, months)
    params: dict[str, Any] = {
        "start": start.isoformat(), "end": today.isoformat(), "types": list(query["building_types"]),
        "px": float(place["x"]), "py": float(place["y"]), "radius_m": radius, "county": place["county"],
        "town": place["town"], "kind": market, "chart_scope": req.scope}
    labels = {"nearby": _nearby_label(radius, market), "district": district}
    warnings: list[str] = []
    grain = _grain(req, months)
    if market == "rent_reported":
        grain = "year"
        labels = {key: f"{value}（已申報住宅租約）" for key, value in labels.items()}
        warnings.append("單價為已申報住宅租約的每坪月租。本系列包含不同出租型態。")
    if req.kind == "line" or (req.kind == "bars" and req.x == "time"):
        body = _time(con, req, market, params, grain, start, today, labels, warnings)
    elif req.kind == "bars":
        body = _categories(con, req, market, params, labels, warnings)
    elif req.kind == "hist":
        body = _hist(con, req, market, params, labels, warnings, public)
    else:
        body = _scatter(con, req, market, params, labels, warnings, public)
    if not body["n"] and not any(row["n"] for row in body["rows"]):
        warnings.append("此範圍沒有符合條件的成交。")
    body.setdefault("grain", None)
    body.setdefault("bin_width", None)
    return _safe({"kind": req.kind, "scope": req.scope, "scope_label": labels[req.scope], "market": market,
                  "stat": req.stat if req.kind in ("line", "bars") else None, "percent": req.percent,
                  "window": {"start": start.isoformat(), "end": today.isoformat(), "months": months},
                  "warnings": warnings, "estimate": False, **body})
