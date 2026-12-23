"""地址與定位｜查到的點沒落在門牌所屬行政區時不給座標，改標待複查。"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import polars as pl
from hypothesis import given, settings, strategies as st

from scripts import geocode_moa_locations as moa
from test_geocode_moa_locations import ADDRESS, Clock, reply

SECOND = "臺北市中山區樣本路6號"
THIRD = "臺北市中山區樣本路7號"
FOURTH = "臺北市中山區樣本路8號"
HSINCHU = "新竹市新竹市樣本路4號"
HSINCHU_NORTH = "新竹市北區樣本路6號"
SHA = "1" * 64
ZHONGSHAN, TAMSUI, HC_EAST, HC_NORTH = "63000040001", "65000100001", "10018010001", "10018020001"
VILLAGES = [{"code": ZHONGSHAN, "county": "臺北市", "town": "中山區"},
            {"code": TAMSUI, "county": "新北市", "town": "淡水區"},
            {"code": HC_EAST, "county": "新竹市", "town": "東區"},
            {"code": HC_NORTH, "county": "新竹市", "town": "北區"}]
PLACES = moa.district_places(VILLAGES + [{"code": "63000040099", "county": "台北市", "town": "中山區"}])


class FakeAssigner:
    def __init__(self, hits):
        self.hits = hits

    def assign_pairs(self, pairs):
        return [self.hits[pair] for pair in pairs]


def boundary(hits=None):
    return SimpleNamespace(sha=SHA, villages=VILLAGES, assigner=FakeAssigner(hits or {}))


def write_main(root, rows):
    """rows: (row_id, address, area, district)."""
    release_id = "sha256-" + "a" * 64
    path = root / release_id / "main.parquet"
    path.parent.mkdir()
    pl.DataFrame({moa.COLUMNS[0]: [release_id] * len(rows), moa.COLUMNS[1]: [r[0] for r in rows],
                  moa.COLUMNS[2]: [r[1] for r in rows], moa.COLUMNS[3]: [r[2] for r in rows],
                  moa.COLUMNS[4]: [r[3] for r in rows]}, schema={n: pl.String for n in moa.COLUMNS}).write_parquet(path)
    return path


TAIPEI = ("臺北市不動產買賣", "中山區")


def key(query):
    return moa.location_key("address", query)


class InDistrictTests(unittest.TestCase):
    def test_point_must_fall_in_the_address_district(self):
        for query, code, status, expected in (
            (ADDRESS, ZHONGSHAN, "assigned", True),
            (ADDRESS, "63000040099", "assigned", True),
            (ADDRESS.replace("臺", "台"), ZHONGSHAN, "assigned", True),
            (ADDRESS, TAMSUI, "assigned", False),
            (ADDRESS, None, "no_hit", False),
            (ADDRESS, None, "multiple", False),
            (HSINCHU, HC_EAST, "assigned", True),
            (HSINCHU_NORTH, HC_NORTH, "assigned", True),
            (HSINCHU_NORTH, HC_EAST, "assigned", False),
        ):
            with self.subTest(query=query, code=code, status=status):
                self.assertIs(moa.in_district(query, code, status, PLACES), expected)


class GuardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "state" / "state.sqlite3"

    def test_out_of_district_match_is_review_and_provider_is_kept(self):
        rows = [(str(i), q, *TAIPEI) for i, q in enumerate((ADDRESS, SECOND, THIRD, FOURTH))]
        with moa.open_writer(self.path) as db:
            moa.prepare(db, [write_main(self.root, rows)])
        points = {ADDRESS: ("matched", 121.5, 25.0), SECOND: ("matched", 121.4, 25.2, "ESRI"),
                  THIRD: ("matched", 121.6, 25.1, "ESRI"), FOURTH: ("matched", 121.55, 25.05, "TGOS")}
        village = moa.VillageWriter(boundary({(121.5, 25.0): (ZHONGSHAN, "assigned"), (121.4, 25.2): (TAMSUI, "assigned"),
                                              (121.6, 25.1): (None, "no_hit"), (121.55, 25.05): (ZHONGSHAN, "assigned")}))
        clock = Clock()
        start = clock()
        with moa.open_writer(self.path) as db, self.assertLogs(moa.LOGGER, level="WARNING") as logs:
            self.assertTrue(moa.run_queue(db, lambda kind, query: points[query], cap=100, interval=3, wait=clock.wait,
                                          clock=clock, village=village, guard=village.accepts))
            self.assertEqual(db.execute("SELECT status, longitude, latitude, provider FROM locations ORDER BY rowid").fetchall(),
                             [("matched", 121.5, 25.0, None), ("review", None, None, "ESRI"),
                              ("review", None, None, "ESRI"), ("matched", 121.55, 25.05, "TGOS")])
            self.assertEqual({k for (k,) in db.execute("SELECT location_key FROM location_villages")},
                             {key(ADDRESS), key(FOURTH)})
        # Two guarded reviews in a row cool the address method down, like two AddressReview results.
        self.assertGreaterEqual(clock() - start, moa.COOLDOWN)
        self.assertTrue(any("outside the address district" in line for line in logs.output))
        self.assertNotIn("樣本路", "\n".join(logs.output))

    def test_without_guard_the_queue_behaves_as_before(self):
        with moa.open_writer(self.path) as db:
            moa.prepare(db, [write_main(self.root, [("0", SECOND, *TAIPEI)])])
            clock = Clock()
            self.assertTrue(moa.run_queue(db, lambda kind, query: ("matched", 121.4, 25.2), cap=10, interval=3,
                                          wait=clock.wait, clock=clock))
            self.assertEqual(db.execute("SELECT status, provider FROM locations").fetchall(), [("matched", None)])


class ProviderTests(unittest.TestCase):
    def test_address_parser_returns_the_provider_only_for_a_match(self):
        here = {"Status": "定位成功", "Method": "ESRI", "address": ADDRESS, "wkid": 4326,
                "x": 121.534197434, "y": 25.066311781}
        self.assertEqual(moa.parse_address(reply(here), ADDRESS), ("matched", 121.534197434, 25.066311781, "ESRI"))
        self.assertEqual(moa.parse_address(reply(here | {"Method": 5}), ADDRESS)[3], None)
        self.assertEqual(moa.parse_address(reply({k: v for k, v in here.items() if k != "Method"}), ADDRESS)[3], None)
        self.assertEqual(moa.parse_address(reply(here), ADDRESS + "五樓"), ("review", None, None, None))
        self.assertEqual(moa.parse_address(reply({"Status": "查無資料"}), ADDRESS), ("no_match", None, None, None))


class DemoteTests(unittest.TestCase):
    ROWS = [("0", ADDRESS, *TAIPEI), ("1", SECOND, *TAIPEI), ("2", THIRD, *TAIPEI),
            ("3", HSINCHU, "新竹市不動產買賣", "新竹市"), ("4", HSINCHU_NORTH, "新竹市不動產買賣", "北區"),
            ("5", FOURTH, *TAIPEI)]
    # query -> (lon, lat, cached village code, cache status); FOURTH stays pending.
    MATCHES = {ADDRESS: (121.5, 25.0, ZHONGSHAN, "assigned"), SECOND: (121.4, 25.2, TAMSUI, "assigned"),
               THIRD: (121.6, 25.1, None, "no_hit"), HSINCHU: (120.97, 24.80, HC_EAST, "assigned"),
               HSINCHU_NORTH: (120.96, 24.81, HC_EAST, "assigned")}

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.path = root / "state" / "state.sqlite3"
        with moa.open_writer(self.path) as db:
            moa.prepare(db, [write_main(root, self.ROWS)])
            with db:
                for query, (lon, lat, code, status) in self.MATCHES.items():
                    db.execute("UPDATE locations SET status='matched', longitude=?, latitude=?, checked_epoch=1 "
                               "WHERE location_key=?", (lon, lat, key(query)))
                    if query != ADDRESS:
                        db.execute(moa.VILLAGE_UPSERT, (key(query), SHA, lon, lat, code, status))
                # A stale cache row (moved coordinates) is not a current village assignment.
                db.execute(moa.VILLAGE_UPSERT, (key(ADDRESS), SHA, 121.0, 25.0, ZHONGSHAN, "assigned"))

    def statuses(self, db):
        return dict(db.execute("SELECT query, status FROM locations"))

    def test_missing_or_stale_cache_fails_closed(self):
        with moa.open_writer(self.path) as db:
            before = self.statuses(db)
            with self.assertRaisesRegex(moa.PilotError, "backfill-villages"):
                moa.demote_out_of_district(db, SHA, PLACES)
            self.assertEqual(self.statuses(db), before)

    def test_out_of_district_and_unassigned_matches_become_review(self):
        with moa.open_writer(self.path) as db:
            with db:
                db.execute(moa.VILLAGE_UPSERT, (key(ADDRESS), SHA, 121.5, 25.0, ZHONGSHAN, "assigned"))
            links = db.execute("SELECT * FROM source_links ORDER BY 1, 2").fetchall()
            self.assertEqual(moa.demote_out_of_district(db, SHA, PLACES), 3)
            self.assertEqual(db.execute("SELECT query, status, longitude, latitude FROM locations ORDER BY rowid").fetchall(),
                             [(ADDRESS, "matched", 121.5, 25.0), (SECOND, "review", None, None),
                              (THIRD, "review", None, None), (HSINCHU, "matched", 120.97, 24.80),
                              (HSINCHU_NORTH, "review", None, None), (FOURTH, "pending", None, None)])
            self.assertEqual(db.execute("SELECT * FROM source_links ORDER BY 1, 2").fetchall(), links)
            self.assertEqual(moa.demote_out_of_district(db, SHA, PLACES), 0)

    def test_cli_loads_the_boundary_and_prints_only_a_count(self):
        with moa.open_writer(self.path) as db, db:
            db.execute(moa.VILLAGE_UPSERT, (key(ADDRESS), SHA, 121.5, 25.0, ZHONGSHAN, "assigned"))
        with (patch.object(moa, "STATE", self.path), patch.object(moa, "checked_boundary", return_value=boundary()),
              contextlib.redirect_stdout(io.StringIO()) as out):
            self.assertEqual(moa.main(["--demote-out-of-district"]), 0)
        self.assertEqual(out.getvalue().strip(), "District check: demoted=3")
        missing = self.path.parent / "absent" / "state.sqlite3"
        with (patch.object(moa, "STATE", missing), patch.object(moa, "checked_boundary", return_value=boundary()),
              contextlib.redirect_stderr(io.StringIO()) as err):
            self.assertEqual(moa.main(["--demote-out-of-district"]), 1)
        self.assertIn("not prepared", err.getvalue())


COUNTY_TOWNS = sorted(set(PLACES.values()))


@settings(deadline=None, max_examples=30)
@given(st.data())
def test_district_check_ignores_taiwan_spelling(data):
    county, town = data.draw(st.sampled_from(COUNTY_TOWNS))
    with_town = data.draw(st.booleans())  # without the town, a 新竹市/嘉義市 address takes the county-only path
    road = data.draw(st.sampled_from(["樣本路", "臺北路"]))
    number = data.draw(st.one_of(st.sampled_from([1, 10, 99]), st.integers(1, 99)))
    canonical = f"{county}{town if with_town else ''}{road}{number}號"
    slots = canonical.count("臺")
    # Boundary spellings often: all 台, all 臺, or an independent choice at each 臺.
    marks = data.draw(st.one_of(st.just([True] * slots), st.just([False] * slots),
                                st.lists(st.booleans(), min_size=slots, max_size=slots)))
    marks = iter(marks)
    query = "".join("台" if ch == "臺" and next(marks) else ch for ch in canonical)
    own = {code for code, place in PLACES.items() if place == (county, town)}
    for code in PLACES:
        got = moa.in_district(query, code, "assigned", PLACES)
        assert got == moa.in_district(canonical, code, "assigned", PLACES), code
        # Independent oracle: a query naming the code's own county and town is inside its district.
        if with_town and code in own:
            assert got, code


# Per matched query: (village code, cache status, expected in district) candidates the random cache may hold.
TAIPEI_CACHE = [(ZHONGSHAN, "assigned", True), (TAMSUI, "assigned", False), (HC_EAST, "assigned", False),
                (None, "no_hit", False), (None, "multiple", False), (None, "unnamed", False)]
DEMOTE_CACHE = {
    ADDRESS: TAIPEI_CACHE, SECOND: TAIPEI_CACHE, THIRD: TAIPEI_CACHE,
    HSINCHU: [(HC_EAST, "assigned", True), (HC_NORTH, "assigned", True), (ZHONGSHAN, "assigned", False),
              (TAMSUI, "assigned", False), (None, "no_hit", False)],
    HSINCHU_NORTH: [(HC_NORTH, "assigned", True), (HC_EAST, "assigned", False), (ZHONGSHAN, "assigned", False),
                    (None, "no_hit", False)],
}


@settings(deadline=None, max_examples=30)
@given(st.data())
def test_demote_twice_changes_nothing_more(data):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        path = root / "state" / "state.sqlite3"
        picks = {}
        for query, candidates in DEMOTE_CACHE.items():
            picks[query] = data.draw(st.sampled_from(candidates))
        expected = sum(1 for _, _, inside in picks.values() if not inside)
        with moa.open_writer(path) as db:
            moa.prepare(db, [write_main(root, DemoteTests.ROWS)])
            with db:
                for query, (code, status, _) in picks.items():
                    lon, lat = DemoteTests.MATCHES[query][:2]
                    db.execute("UPDATE locations SET status='matched', longitude=?, latitude=?, checked_epoch=1 "
                               "WHERE location_key=?", (lon, lat, key(query)))
                    db.execute(moa.VILLAGE_UPSERT, (key(query), SHA, lon, lat, code, status))
            assert moa.demote_out_of_district(db, SHA, PLACES) == expected
            before = (db.execute("SELECT * FROM locations ORDER BY location_key").fetchall(),
                      db.execute("SELECT * FROM source_links ORDER BY 1, 2").fetchall())
            assert moa.demote_out_of_district(db, SHA, PLACES) == 0
            after = (db.execute("SELECT * FROM locations ORDER BY location_key").fetchall(),
                     db.execute("SELECT * FROM source_links ORDER BY 1, 2").fetchall())
            assert after == before


if __name__ == "__main__":
    unittest.main()
