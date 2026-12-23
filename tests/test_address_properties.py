"""地址與定位｜樓層不同或路段數字寫法不同，仍算同一個門牌；「之N」不同就分開，分不清樓層的寫法整串保留、不猜。"""
import unicodedata
import unittest

from hypothesis import example, given, settings, strategies as st

from scripts.geocode_moa_locations import building, classify
from scripts.geocode_moa_parcels import parcel_id
from scripts.geocode_tgos import normalize_address


ADDRESS = st.from_regex(
    r"(臺北市|台北市|新北市)(大安區|板橋區)?[一-龥]{1,4}(路|街)([一二三]段)?[0-9]{1,3}號([0-9]{1,2}樓)?",
    fullmatch=True,
)
PARCEL = st.from_regex(
    r"(臺北市|台北市)?(大安區)?[一-龥]{1,4}段([一二]小段)?[0-9]{1,4}(-[0-9]{1,3})?(地號|號)?",
    fullmatch=True,
)
AREA = st.sampled_from(["臺北市", "台北市", "新北市", "澎湖縣"])
DISTRICT = st.sampled_from(["大安區", "板橋區", "馬公市", ""])


# Plain road names only: generated characters must not themselves be 段, 號, 樓 or 地.
ROAD = st.text(alphabet="中山民生忠孝仁愛復興和平信義光", min_size=1, max_size=4)
NUMBER = st.integers(1, 999).map(str)
FLOOR = st.from_regex(r"(地下)?([0-9]{1,2}|[一二三四五六七八九十]{1,3})(樓|層)(之[0-9]{1,2})?", fullmatch=True)


def door(road, number, unit=""):
    return f"臺北市大安區{road}路{number}號{unit}"


def swap(text):
    return text.translate(str.maketrans("台臺", "臺台"))


class NormalizeAddressTests(unittest.TestCase):
    @given(st.text())
    @example("O¯")
    @example("A￣")
    def test_normalize_address_is_idempotent_and_compact(self, text):
        out = normalize_address(text)
        self.assertEqual(normalize_address(out), out)
        self.assertEqual(out, "".join(out.split()))
        self.assertEqual(unicodedata.normalize("NFKC", out), out)


class ParcelIdTests(unittest.TestCase):
    @given(st.text())
    def test_parcel_id_output_is_already_normalized(self, text):
        self.assertEqual(normalize_address(parcel_id(text)), parcel_id(text))


class ClassifyTests(unittest.TestCase):
    @settings(max_examples=300)
    @given(st.one_of(st.none(), st.text(), ADDRESS, PARCEL), AREA, DISTRICT)
    def test_classify_returns_consistent_kind_and_key(self, raw, area, district):
        kind, key = classify(raw, area, district)
        self.assertIn(kind, {"address", "parcel", "review", "excluded"})
        self.assertEqual(key is None, kind in {"review", "excluded"})

    @settings(max_examples=300)
    @given(st.one_of(st.none(), st.text(), ADDRESS, PARCEL), AREA, DISTRICT)
    def test_classify_is_stable_under_normalization(self, raw, area, district):
        self.assertEqual(
            classify(normalize_address(raw or ""), area, district),
            classify(raw or "", area, district),
        )

    @settings(max_examples=300)
    @given(st.one_of(st.none(), st.text(), ADDRESS, PARCEL), AREA, DISTRICT)
    def test_classify_kind_ignores_taiwan_spelling(self, raw, area, district):
        self.assertEqual(
            classify(raw, area, district)[0],
            classify(raw, swap(area), swap(district))[0],
        )


class FloorTests(unittest.TestCase):
    """One MOA query per door plate: a floor never changes the query, a 號之N suffix always does."""

    @settings(max_examples=300)
    @given(ROAD, NUMBER, st.one_of(st.just(""), NUMBER.map("之{}".format)), FLOOR)
    def test_floor_never_changes_the_query(self, road, number, unit, floor):
        plate = door(road, number, unit)
        # 號之1 + 10樓 reads as 號之110樓, which could also be 之11 + 0樓: keep such rows whole instead of guessing.
        expected = plate + floor if unit and floor[0].isdigit() else plate
        self.assertEqual(classify(plate + floor, "臺北市", "大安區"), ("address", expected))
        self.assertEqual(classify(plate, "臺北市", "大安區"), ("address", plate))

    @settings(max_examples=300)
    @given(ROAD, NUMBER, NUMBER, NUMBER, FLOOR)
    def test_unit_suffix_keeps_door_plates_apart(self, road, number, first, second, floor):
        if first == second:
            return
        self.assertNotEqual(classify(door(road, number, f"之{first}") + floor, "臺北市", "大安區"),
                            classify(door(road, number, f"之{second}") + floor, "臺北市", "大安區"))

    @settings(max_examples=300)
    @given(st.one_of(st.text(), ADDRESS))
    def test_building_is_idempotent(self, text):
        self.assertEqual(building(building(text)), building(text))


FULL_WIDTH = str.maketrans("0123456789", "０１２３４５６７８９")


def section_door(road, kind, section, number, floor=""):
    return f"臺北市大安區{road}{kind}{section}段{number}號{floor}"


class RoadSectionTests(unittest.TestCase):
    """二段, 2段 and ２段 name one road section, so they share one MOA query."""

    @settings(max_examples=300)
    @given(ROAD, st.sampled_from(["路", "街", "大道"]), st.integers(1, 99), NUMBER, st.one_of(st.just(""), FLOOR))
    def test_digit_sections_share_one_han_query(self, road, kind, section, number, floor):
        result = classify(section_door(road, kind, section, number, floor), "臺北市", "大安區")
        self.assertEqual(result[0], "address")
        self.assertNotRegex(result[1], r"[0-9]段")
        self.assertEqual(classify(section_door(road, kind, str(section).translate(FULL_WIDTH), number, floor),
                                  "臺北市", "大安區"), result)
        # The han spelling is already the key, and another section never collapses onto it.
        self.assertEqual(classify(result[1], "臺北市", "大安區"), result)
        self.assertNotEqual(classify(section_door(road, kind, section % 99 + 1, number, floor), "臺北市", "大安區"),
                            result)

    def test_section_numerals(self):
        for digits, han in (("1", "一"), ("2", "二"), ("9", "九"), ("10", "十"), ("11", "十一"), ("20", "二十"),
                            ("21", "二十一"), ("99", "九十九")):
            with self.subTest(digits=digits):
                self.assertEqual(classify(section_door("中華", "路", digits, 5), "臺北市", "大安區"),
                                 ("address", section_door("中華", "路", han, 5)))
        # Not a section number: left as written.
        for odd in ("0", "05", "100"):
            self.assertEqual(building(section_door("中華", "路", odd, 5)), section_door("中華", "路", odd, 5))
