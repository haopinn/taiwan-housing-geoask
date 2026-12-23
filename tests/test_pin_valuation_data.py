"""成交底表｜七位數的民國日期每一天都讀得對，其他文字一律當作沒有日期。"""
from datetime import date

from hypothesis import given, strategies as st

from scripts.pin_valuation_data import roc_date



@given(st.dates(date(1912, 1, 1), date(2910, 12, 31)))
def test_roc_date_reads_every_seven_digit_roc_day(day):
    assert roc_date(f"{day.year - 1911:03d}{day.month:02d}{day.day:02d}") == day


@given(st.text(max_size=10))
def test_roc_date_is_none_unless_seven_ascii_digits(text):
    assert roc_date(text) is None or (len(text) == 7 and text.isascii() and text.isdigit())
