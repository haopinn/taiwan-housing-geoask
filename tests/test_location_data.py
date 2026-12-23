"""研究回測｜村里人口、教育、所得與交流道、車站讀成一致的表，新舊格式的人口檔結果相同；每版資料都要有公布日與依據，缺了就報錯。

Acceptance tests for research/location_data.py: village demographics, interchanges and rail stations as tables.
"""
import csv
from datetime import date

import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from research import location_data as L

AGES = [f"{a}歲" for a in range(100)] + ["100歲以上"]
EN_AGES = [f"people_age_{a:03d}" for a in range(100)] + ["people_age_100up"]


def write(path, header, rows, encoding="utf-8-sig", quote=False):
    with open(path, "w", encoding=encoding, newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL if quote else csv.QUOTE_MINIMAL)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def population_file(tmp_path, villages, edition="11412", english=False):
    """villages: [(code, place, village, {age: (men, women)})]. The newer files carry a code, the older English ones do not."""
    if english:
        header = ["statistic_yyymm", "site_id", "village", "household_no", "people_total", "people_total_m", "people_total_f"]
        header += [f"{a}_{s}" for a in EN_AGES for s in ("m", "f")]
    else:
        header = ["統計年月", "區域別代碼", "區域別", "村里", "戶數", "人口數", "人口數-男", "人口數-女"]
        header += [f"{a}-{s}" for a in AGES for s in ("男", "女")]
    rows = []
    for code, place, village, ages in villages:
        counts = [ages.get(a, (0, 0)) for a in range(101)]
        men, women = sum(m for m, _ in counts), sum(w for _, w in counts)
        lead = [edition, place, village, "10", str(men + women), str(men), str(women)]
        if not english:
            lead.insert(1, code)
        rows.append(lead + [str(v) for pair in counts for v in pair])
    return write(tmp_path / f"{edition}{'-en' if english else ''}.csv", header, rows)


def test_mean_age_and_dependency_ratio_by_hand(tmp_path):
    # Two babies and one 30-year-old: mean age 10; two dependants for one worker. 100+ counts as 100.
    path = population_file(tmp_path, [("65000010001", "新北市板橋區", "留侯里", {0: (1, 1), 30: (0, 1)}),
                                      ("65000010002", "新北市板橋區", "流芳里", {64: (1, 0), 65: (0, 1), 100: (1, 0)})])
    found = L.indicators(L.read_population(path)).sort("village")
    assert found.columns[:6] == ["edition", "code", "county", "town", "village", "people"]
    first = found.filter(pl.col("village") == "留侯里").row(0, named=True)
    assert (first["edition"], first["code"], first["county"], first["town"]) == ("11412", "65000010001", "新北市", "板橋區")
    assert (first["people"], first["young"], first["working"], first["old"], first["age_sum"]) == (3, 2, 1, 0, 30)
    assert first["mean_age"] == pytest.approx(10.0) and first["dependency_ratio"] == pytest.approx(2.0)
    second = found.filter(pl.col("village") == "流芳里").row(0, named=True)
    assert (second["young"], second["working"], second["old"], second["age_sum"]) == (0, 1, 2, 229)
    assert second["dependency_ratio"] == pytest.approx(2.0)


AGE_COUNTS = st.dictionaries(st.integers(0, 100), st.tuples(st.integers(0, 40), st.integers(0, 40)), min_size=1, max_size=12)


@settings(max_examples=60, deadline=None)
@given(ages=AGE_COUNTS)
def test_both_population_layouts_read_the_same(tmp_path_factory, ages):
    folder = tmp_path_factory.mktemp("pop")
    new = L.read_population(population_file(folder, [("10002010001", "宜蘭縣宜蘭市", "神農里", ages)], "10712"))
    old = L.read_population(population_file(folder, [(None, "宜蘭縣宜蘭市", "神農里", ages)], "10512", english=True))
    keep = ["county", "town", "village", "people", "young", "working", "old", "age_sum"]
    assert new.select(keep).to_dicts() == old.select(keep).to_dicts()
    assert old["code"].to_list() == [None] and old["edition"].to_list() == ["10512"]
    row = new.row(0, named=True)
    people = sum(m + w for m, w in ages.values())
    assert row["people"] == people == row["young"] + row["working"] + row["old"]
    assert row["age_sum"] == sum(a * (m + w) for a, (m, w) in ages.items())


EDU_NEW = ["statistic_yyy", "district_code", "site_id", "village", "edu_age_15up_total", "edu_doctor_graduated_m",
           "edu_doctor_graduated_f", "edu_doctor_ungraduated_m", "edu_doctor_ungraduated_f", "edu_master_graduated_m",
           "edu_master_graduated_f", "edu_master_ungraduated_m", "edu_master_ungraduated_f", "edu_university_graduated_m",
           "edu_university_graduated_f", "edu_university_ungraduated_m", "edu_university_ungraduated_f",
           "edu_senior_graduated_m", "edu_senior_graduated_f"]


def test_education_counts_finished_university_or_above(tmp_path):
    # 4+4 finished a doctorate or a master's (even if a later degree is unfinished), 10 finished university; 3 left it.
    values = ["100", "1", "1", "1", "1", "1", "1", "1", "1", "5", "5", "2", "1", "40", "20"]
    chinese = ["統計年", "區域別代碼", "區域別", "村里名稱", "總計"] + ["x"] * 14
    new = write(tmp_path / "114各村里.csv", EDU_NEW, [chinese, ["114", "65000010001", "新北市板橋區", "留侯里"] + values])
    spaced = [h + " " if i == 3 else h for i, h in enumerate(EDU_NEW)]           # 106 has "village " in its header
    old = write(tmp_path / "104各村里.csv", [h for h in spaced if h != "district_code"],
                [[c for i, c in enumerate(chinese) if i != 1], ["104", "台北市大安區", "龍坡里"] + values])
    found = L.indicators(L.read_education(new))
    assert found.select("edition", "code", "county", "town", "village", "adults", "college").rows() == [
        ("114", "65000010001", "新北市", "板橋區", "留侯里", 100, 18)]
    assert found["college_share"].to_list() == [pytest.approx(0.18)]
    older = L.read_education(old)
    assert older.select("edition", "code", "county", "town", "village", "college").rows() == [
        ("104", None, "臺北市", "大安區", "龍坡里", 18)]                       # 台 is spelled 臺


def test_income_keeps_villages_and_town_totals(tmp_path):
    header = ["縣市別", "村里", "納稅單位(戶)", "綜合所得總額", "平均數", "中位數", "第一分位數", "第三分位數", "標準差", "變異係數"]
    rows = [["臺北市松山區", "中崙里", "1464", "2745453", "1875", "857", "386", "2006", "7449.22", "397.23"],
            ["臺北市松山區", "其他", "156", "134902", "865", "570", "278", "1135", "991.20", "114.62"],
            ["臺北市松山區", "合計", "69735", "108655620", "1558", "758", "330", "1677", "30310.73", "1945.34"]]
    for name, head, quote in (("112年度.csv", header, False), ("106年度.csv", ["鄉鎮市區"] + header[1:], True)):
        found = L.read_income(write(tmp_path / name, head, rows, quote=quote), name[:3]).sort("households")
        assert found.rows() == [(name[:3], "臺北市", "松山區", "中崙里", 1464, 857.0), (name[:3], "臺北市", "松山區", None, 69735, 758.0)]
        assert found.columns == ["edition", "county", "town", "village", "households", "median"]


VILLAGES = pl.DataFrame({"village_code": ["65000010001", "65000010002", "63000020003"], "county": ["新北市", "新北市", "臺北市"],
                         "town": ["板橋區", "板橋區", "大安區"], "name": ["留侯里", "流芳里", "龍坡里"]})


def test_a_village_is_found_by_code_and_else_by_name():
    frame = pl.DataFrame({"code": ["65000010001", None, "99999999999", None], "county": ["新北市", "新北市", "臺北市", "臺北市"],
                          "town": ["板橋區", "板橋區", "大安區", "大安區"], "village": ["改名里", "流芳里", "龍坡里", "不見里"]})
    assert L.with_codes(frame, VILLAGES)["village_code"].to_list() == ["65000010001", "65000010002", "63000020003", None]


def test_town_totals_add_counts_and_cities_without_districts_are_one_town():
    frame = pl.DataFrame({"edition": ["1"] * 4, "county": ["新竹市", "新竹市", "新北市", "新北市"], "town": ["東區", "北區", "板橋區", "板橋區"],
                          "people": [10, 30, 5, 5], "young": [1, 3, 1, 1], "working": [8, 20, 3, 3], "old": [1, 7, 1, 1],
                          "age_sum": [300, 900, 100, 100]})
    found = L.indicators(L.town_totals(frame)).sort("county")
    assert found.select("county", "town", "people", "age_sum").rows() == [("新北市", "板橋區", 10, 200), ("新竹市", "新竹市", 40, 1200)]
    assert found["mean_age"].to_list() == [pytest.approx(20.0), pytest.approx(30.0)]


def test_city_income_without_districts_is_weighted_by_households():
    income = pl.DataFrame({"edition": ["112"] * 3, "county": ["嘉義市", "嘉義市", "臺北市"], "town": ["東區", "西區", "松山區"],
                           "village": [None, None, None], "households": [100, 300, 50], "median": [600.0, 800.0, 700.0]})
    found = L.income_towns(income).sort("county")
    assert found.rows() == [("112", "嘉義市", "嘉義市", 400, 750.0), ("112", "臺北市", "松山區", 50, 700.0)]


def test_interchanges_are_read_in_big5_and_projected(tmp_path):
    folder = tmp_path / "fw"
    folder.mkdir()
    write(folder / "國道3號.csv", ["設施名稱", "里程K+000", "位置座標X", "位置座標Y"],
          [["基金交流道", "0", "121.714681", "25.13971205"], ["新設交流道", "5", "121.70", "25.13"]], encoding="big5")
    opened = write(tmp_path / "opened.csv", ["freeway", "name", "opened_on", "source"], [["國道3號", "新設交流道", "2019-05-01", "https://x"]])
    found = L.interchanges(folder, opened).sort("name")
    assert found.columns == ["freeway", "name", "x", "y", "opened_on"]
    first = found.filter(pl.col("name") == "基金交流道").row(0, named=True)
    assert first["freeway"] == "國道3號" and first["opened_on"] is None                 # not listed: open before 2017
    assert (round(first["x"], 1), round(first["y"], 1)) == (322059.3, 2781443.4)    # EPSG:3826
    assert found.filter(pl.col("name") == "新設交流道")["opened_on"].to_list() == [date(2019, 5, 1)]


def test_a_dated_interchange_that_is_not_in_the_files_is_an_error(tmp_path):
    folder = tmp_path / "fw"
    folder.mkdir()
    write(folder / "國道3號.csv", ["設施名稱", "里程K+000", "位置座標X", "位置座標Y"], [["基金交流道", "0", "121.7", "25.1"]], encoding="big5")
    opened = write(tmp_path / "opened.csv", ["freeway", "name", "opened_on", "source"], [["國道3號", "打錯交流道", "2019-05-01", "https://x"]])
    with pytest.raises(ValueError):
        L.interchanges(folder, opened)


def test_rail_points_keep_opened_stations_in_three_groups(tmp_path):
    segments = write(tmp_path / "segments.csv", ["segment_id", "system", "status", "opened_on"],
                     [["A", "臺北捷運", "opened_before_2017", ""], ["B", "臺北捷運", "opened", "2026-08-30"], ["C", "高雄捷運", "approved", ""],
                      ["D", "臺鐵", "opened", "2018-03-01"], ["E", "高鐵", "opened_before_2017", ""], ["F", "臺南捷運", "feasibility", ""]])
    stations = write(tmp_path / "stations.csv", ["station_id", "system", "code", "name", "segment_id", "x", "y"],
                     [["s1", "臺北捷運", "R1", "一", "A", "300000", "2770000"], ["s2", "臺北捷運", "R2", "二", "B", "301000", "2770000"],
                      ["s3", "高雄捷運", "Y1", "三", "C", "180000", "2500000"], ["s4", "臺鐵", "T1", "四", "D", "250000", "2700000"],
                      ["s5", "高鐵", "H1", "五", "E", "260000", "2710000"]])
    found = L.rail_points(stations, segments).sort("station_id")
    assert found.select("group", "station_id", "x", "y", "opened_on").rows() == [
        ("metro", "s1", 300000.0, 2770000.0, None), ("metro", "s2", 301000.0, 2770000.0, date(2026, 8, 30)),
        ("tra", "s4", 250000.0, 2700000.0, date(2018, 3, 1)), ("hsr", "s5", 260000.0, 2710000.0, None)]


def test_the_real_rail_seeds_load():
    found = L.rail_points("dbt/seeds/reference/rail_stations.csv", "dbt/seeds/reference/rail_segments.csv")
    groups = dict(found.group_by("group").len().iter_rows())
    assert groups["tra"] >= 200 and groups["hsr"] == 12 and groups["metro"] >= 200
    assert found["x"].is_between(140_000, 360_000).all() and found["y"].is_between(2_420_000, 2_800_000).all()


def test_every_edition_needs_a_publication_day_and_its_basis(tmp_path):
    header = ["dataset", "edition", "reference_day", "published_on", "basis"]
    good = write(tmp_path / "good.csv", header, [["moi_population", "11412", "2025-12-31", "2026-01-12", "https://x"],
                                                 ["fia_income", "112", "2023-12-31", "2026-09-30", "proxy"]])
    assert L.editions(good).rows() == [("moi_population", "11412", date(2026, 1, 12), "https://x"), ("fia_income", "112", date(2026, 9, 30), "proxy")]
    for bad in (["moi_population", "11412", "2025-12-31", "", "proxy"], ["moi_population", "11412", "2025-12-31", "2026-01-12", ""],
                ["moi_population", "11412", "2025-12-31", "2025-11-01", "proxy"]):         # published before the data's own day
        with pytest.raises(ValueError):
            L.editions(write(tmp_path / "bad.csv", header, [bad]))
