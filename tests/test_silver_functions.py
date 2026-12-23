"""成交底表｜用隨機文字比對：dbt 清理文字、數字、民國日期、屋齡與樓層的結果都與 Python 規則相同；使用分區的分類不受「原屬」分區影響。

Hypothesis: the Silver DuckDB macros agree with the Python rules the deal book was built with, on any text.

The reference functions below are verbatim copies of the Python cleaning helpers (scripts/pin_valuation_data.py before
P2a), kept here as the oracle once the Python path is gone.
"""
import math
import re
from datetime import date
from pathlib import Path

import duckdb
import pytest
from hypothesis import example, find, given, settings, strategies as st

from research.floor_extra_trees import parse_floor, parse_total

MACROS = Path(__file__).resolve().parents[1] / "dbt/macros/silver_functions.sql"


def macro_sql() -> str:
    text = MACROS.read_text(encoding="utf-8")
    return text.split("{% macro silver_functions() %}", 1)[1].split("{% endmacro %}", 1)[0]


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect()
    connection.execute(macro_sql())
    yield connection
    connection.close()


# ---- the Python oracle ----

def ref_text(value) -> str:
    return "" if value is None else str(value).strip()


def ref_number(text: str):
    cleaned = text.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def ref_roc_date(text: str):
    if not re.fullmatch(r"[0-9]{7}", text):
        return None
    try:
        return date(int(text[:3]) + 1911, int(text[3:5]), int(text[5:7]))
    except ValueError:
        return None


def ref_int(text: str):
    return int(text) if re.fullmatch(r"[0-9]{1,3}", text) else None


def ref_age_years(completed, trade):
    if completed is None or completed > trade:
        return None
    return float(trade.year - completed.year - ((trade.month, trade.day) < (completed.month, completed.day)))


def ref_area(description: str) -> str:
    text = description.strip().replace("台", "臺")
    for suffix in ("不動產買賣", "土地預售屋買賣", "停車場預售屋買賣", "預售屋買賣", "不動產租賃"):
        if text.endswith(suffix):
            return text[: -len(suffix)]
    return text


def scalar(connection, sql, *args):
    return connection.execute(sql, list(args)).fetchone()[0]


# Every character str.strip() removes, plus near misses it keeps (zero-width space, BOM).
SPACES = "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2005\u200a\u2028\u2029\u202f\u205f\u3000\u200b\ufeff"
WORDS = st.text(alphabet=SPACES + "臺台北市區ab0", max_size=12)
# shortcut: only ASCII and full-width digits; float() also reads other scripts' digits, which no source uses
NUMBERS = st.text(alphabet="0123456789０１２３４５６７８９.eE+-_, \u3000\tnaif", max_size=14)
DATES = st.dates(min_value=date(1900, 1, 1), max_value=date(2100, 12, 31))


@settings(max_examples=400, deadline=None)
@given(value=st.one_of(st.none(), WORDS))
@example("\u3000 信義區 \u3000")
@example("\u200b信義區")
@example("\x1c")
def test_text_is_python_strip(con, value):
    assert scalar(con, "select py_text(?)", value) == ref_text(value)


@settings(max_examples=600, deadline=None)
@given(raw=NUMBERS)
@example("12_000_000")
@example("１００")
@example("1__0")
@example("1e400")
@example(" 1,000 ")
@example("inf")
def test_number_is_python_float(con, raw):
    text = ref_text(raw)
    assert scalar(con, "select py_number(py_text(?))", raw) == ref_number(text)


@settings(max_examples=400, deadline=None)
@given(raw=st.one_of(st.text(alphabet="0123456789", min_size=5, max_size=9), st.text(alphabet="0123456789１ ", max_size=8)))
@example("1130229")
@example("1120229")
@example("0000101")
@example("1131301")
def test_roc_date_is_python(con, raw):
    text = ref_text(raw)
    assert scalar(con, "select py_roc_date(py_text(?))", raw) == ref_roc_date(text)


@settings(max_examples=300, deadline=None)
@given(raw=st.text(alphabet="0123456789１ -", max_size=5))
def test_int_is_python(con, raw):
    text = ref_text(raw)
    assert scalar(con, "select py_int(py_text(?))", raw) == ref_int(text)


@settings(max_examples=300, deadline=None)
@given(completed=st.one_of(st.none(), DATES), trade=DATES)
@example(date(2000, 2, 29), date(2001, 2, 28))
@example(date(2011, 3, 16), date(2024, 3, 15))
def test_age_is_python(con, completed, trade):
    assert scalar(con, "select py_age_years(CAST(? AS DATE), CAST(? AS DATE))", completed, trade) == ref_age_years(completed, trade)


@settings(max_examples=300, deadline=None)
@given(head=WORDS, suffix=st.sampled_from(["", "不動產買賣", "土地預售屋買賣", "停車場預售屋買賣", "預售屋買賣", "不動產租賃",
                                          "預售屋買賣不動產買賣"]), tail=st.sampled_from(["", " ", "\u3000"]))
def test_area_name_is_python(con, head, suffix, tail):
    description = head + suffix + tail
    assert scalar(con, "select lvr_area(?)", description) == ref_area(description)


ZONE_GROUPS = {"residential", "commercial", "industrial", "agricultural", "mixed", "other", "non_urban"}
# One plain spelling per urban group, with the prefix and the full stop the registry adds to free text.
PLAIN_ZONES = {"住": "residential", "都市：其他:第三種住宅區": "residential", "商": "commercial",
               "都市：其他:第參種商業區": "commercial", "工": "industrial", "都市：其他:乙種工業區": "industrial",
               "農": "agricultural", "都市：其他:農業區": "agricultural", "都市：其他:住商混合區": "mixed",
               "其他": "other", "都市：其他:道路用地": "other"}
FORMER = "(原屬第參種住宅區及第貳種商業區(均應依都市計畫說明書圖規定辦理))"


def zone_group(connection, urban, rural=None):
    return scalar(connection, "select lvr_zone_group(?, ?)", urban, rural)


@pytest.mark.parametrize(("urban", "rural", "expected"), [
    ("住", None, "residential"),
    ("都市：其他:第三種住宅區。", "", "residential"),
    ("都市：其他:住宅區(住一)", "", "residential"),
    ("都市：其他:第二種特定商業專用區", "", "commercial"),
    ("都市：其他:第參種商業區(依都市計畫說明書圖規定辦理，始得作第參種商業區使用)(原屬第參種住宅區)。", "", "commercial"),
    ("都市：其他:生活服務區(第一種商業)", "", "commercial"),
    ("都市：其他:第參種商業區(原屬第參之壹種住宅區)及第三種住宅區。", "", "mixed"),
    ("都市：其他:住商混合區", "", "mixed"),
    ("都市：其他:住+商", "", "mixed"),
    ("都市：其他:住二，商二", "", "mixed"),
    ("都市：其他:住宅區(供商務住宅使用)。", "", "residential"),
    ("都市：其他:科技商務服務專用區", "", "other"),
    ("都市：其他:特定專用區(原屬第參種住宅區)", "", "other"),   # the former zone never decides
    ("都市：其他:", "", "other"),
    ("工", "", "industrial"),
    ("農", "", "agricultural"),
    ("", "鄉村區", "non_urban"),
    ("非都市：其他:鄉村區", "", "non_urban"),
    ("住", "鄉村區", "residential"),                            # both filled: the urban zone counts
    ("", "", None),
    (None, None, None),
    (" \u3000", "\t", None),
])
def test_zone_group_worked_examples(con, urban, rural, expected):
    assert zone_group(con, urban, rural) == expected


@settings(max_examples=400, deadline=None)
@given(urban=st.one_of(st.none(), st.text(alphabet="住商工農業宅區都市非其他原屬第三種()（）：:。+ \u3000", max_size=16)),
       rural=st.one_of(st.none(), st.sampled_from(["", " ", "鄉村區", "特定農業區"])))
def test_zone_group_is_null_only_without_text(con, urban, rural):
    group = zone_group(con, urban, rural)
    assert (group is None) == (ref_text(urban) == "" and ref_text(rural) == "")
    assert group is None or group in ZONE_GROUPS


ZONE_VARIANTS = st.tuples(st.sampled_from(sorted(PLAIN_ZONES)), st.sampled_from(["", FORMER, FORMER.replace("(", "（").replace(")", "）")]),
                          st.sampled_from(["", "。", " ", "\u3000"]))


@settings(max_examples=200, deadline=None)
@given(variant=ZONE_VARIANTS)
def test_a_former_zone_or_punctuation_never_changes_the_group(con, variant):
    plain, former, tail = variant
    assert zone_group(con, plain + former + tail) == PLAIN_ZONES[plain]


def test_the_zone_property_catches_reading_the_former_zone():
    """Mutation check: when parentheses are kept, a commercial lot that used to be residential turns into mixed."""
    broken = duckdb.connect()
    sql = macro_sql()
    line = next(x for x in sql.splitlines() if "MACRO zone_outside(" in x)
    broken.execute(sql.replace(line, "CREATE OR REPLACE MACRO zone_outside(t) AS t;"))
    plain, former, _ = find(ZONE_VARIANTS, lambda v: zone_group(broken, v[0] + v[1] + v[2]) != PLAIN_ZONES[v[0]])
    assert former and PLAIN_ZONES[plain] != "mixed"


# ---- floors: the backtest's Python parser is the oracle ----

FLOOR_TEXT = st.one_of(st.none(), st.text(alphabet="0123456789０１８零一二三四五六七八九十層地下，、至陽台夾+F \u3000", max_size=9),
                       st.lists(st.sampled_from(["一層", "四層", "十層", "十一層", "二十一層", "地下層", "地下一層", "地下2層", "，", "陽台",
                                                 "夾層", "整棟", "０８", "12", "011"]), max_size=4).map("".join))


@pytest.mark.parametrize(("text", "expected"), [
    ("四層，陽台", 4), ("十一層，十二層", 11), ("二十一層", 21), ("011", 11), ("０８", 8), ("一層，地下層", 1), ("地下一層", -1),
    ("地下層", -1), ("地下一層，二層", 2), ("一至四層", 1), ("1F+2F", 1), ("見其他登記事項", None), ("整棟租賃", None),
    ("零層", None), ("二十二十層", None), ("", None), (None, None)])
def test_floor_worked_examples(con, text, expected):
    assert scalar(con, "select lvr_floor(?)", text) == expected == parse_floor(text)


@pytest.mark.parametrize(("text", "expected"), [
    ("十五層", 15), ("15", 15), ("０１５", 15), (" 十層\u3000", 10), ("00Z", None), ("見使用執照", None), ("地下層", None),
    ("十五", None), ("0", None), ("", None), (None, None)])
def test_total_floors_worked_examples(con, text, expected):
    assert scalar(con, "select lvr_total_floors(?)", text) == expected == parse_total(text)


@settings(max_examples=800, deadline=None)
@given(text=FLOOR_TEXT)
@example("地下1一")
@example("地下地下二層")
@example("零十層")
def test_floors_are_the_backtest_parser(con, text):
    assert scalar(con, "select lvr_floor(?)", text) == parse_floor(text)
    assert scalar(con, "select lvr_total_floors(?)", text) == parse_total(text)


def test_the_floor_property_catches_reading_a_basement_as_a_floor():
    """Mutation check: a macro that takes the lowest number without looking for 地下 disagrees somewhere."""
    broken = duckdb.connect()
    broken.execute(macro_sql())
    broken.execute("CREATE OR REPLACE MACRO lvr_floor(t) AS list_min(list_transform(regexp_extract_all("
                   "py_digits(py_text(t)), '[0-9]+'), lambda x: CAST(x AS BIGINT)))")
    found = find(FLOOR_TEXT, lambda text: scalar(broken, "select lvr_floor(?)", text) != parse_floor(text))
    assert found is not None


def test_the_properties_catch_an_ascii_only_strip():
    """Mutation check: with DuckDB's trim() in place of py_strip the text property finds a counterexample."""
    broken = duckdb.connect()
    broken.execute(macro_sql().replace(
        "CREATE OR REPLACE MACRO py_text(s) AS coalesce(py_strip(s), '');",
        "CREATE OR REPLACE MACRO py_text(s) AS coalesce(trim(s), '');"))
    found = find(WORDS, lambda value: scalar(broken, "select py_text(?)", value) != ref_text(value))
    assert found.strip() != found.strip(" ")


def test_the_properties_catch_a_plain_cast():
    """Mutation check: a plain TRY_CAST in place of the float() grammar disagrees with Python somewhere."""
    broken = duckdb.connect()
    sql = macro_sql()
    start = sql.index("CREATE OR REPLACE MACRO py_number(t)")
    end = sql.index("CREATE OR REPLACE MACRO py_roc_date")
    broken.execute(sql[:start] + "CREATE OR REPLACE MACRO py_number(t) AS TRY_CAST(replace(t, ',', '') AS DOUBLE);\n"
                   + sql[end:])
    find(NUMBERS, lambda raw: scalar(broken, "select py_number(py_text(?))", raw) != ref_number(ref_text(raw)))
