"""地址與定位｜同一棟各樓層的舊紀錄併成一筆，成交連結不遺失，查到過座標的棟仍有座標；重跑不再改變。"""
import contextlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl
from hypothesis import given, settings, strategies as st

from scripts import geocode_moa_locations as moa

AREA = "臺北市不動產買賣"
DISTRICT = "中山區"
P = "臺北市中山區樣本路"
LEGACY = "sha256-" + "b" * 64


class ClassifyTests(unittest.TestCase):
    def test_floor_is_dropped_but_house_number_suffix_is_kept(self):
        for raw, expected in (
            (P + "4號五樓之２", P + "4號"),
            (P + "4號三樓", P + "4號"),
            (P + "4號地下一層", P + "4號"),
            (P + "4號之1三樓", P + "4號之1"),
            (P + "4之1號二樓", P + "4之1號"),
            (P + "4號", P + "4號"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(moa.classify(raw, AREA, DISTRICT), ("address", expected))
        self.assertNotEqual(moa.classify(P + "4號之1二樓", AREA, DISTRICT), moa.classify(P + "4號之3二樓", AREA, DISTRICT))
        self.assertEqual(moa.classify(P + "4號三樓", "臺北市不動產租賃", DISTRICT), ("address", P + "4號"))

    def test_building_strips_only_a_trailing_floor(self):
        self.assertEqual(moa.building(P + "4號之1三樓之2"), P + "4號之1")
        self.assertEqual(moa.building(P + "4號"), P + "4號")
        self.assertEqual(moa.building(P + "4號之1"), P + "4號之1")


def key(query):
    return moa.location_key("address", query)


# (query, status, lon, lat, epoch, retries, priority); insertion order fixes rowid order.
ROWS = [
    (P + "10號五樓", "matched", 121.5, 25.0, 100.0, 0, 1),
    (P + "10號六樓", "matched", 121.6, 25.1, 50.0, 0, 1),
    (P + "11號", "matched", 121.7, 25.2, 300.0, 0, 1),
    (P + "11號二樓", "matched", 121.8, 25.3, 10.0, 0, 0),
    (P + "12號二樓", "unknown", None, None, 60.0, 3, 1),
    (P + "12號三樓", "review", None, None, 61.0, 0, 1),
    (P + "13號", "unknown", None, None, 5.0, 3, 1),
    (P + "13號二樓", "matched", 121.9, 25.4, 70.0, 0, 1),
    (P + "14號之1二樓", "matched", 121.1, 25.1, 20.0, 0, 1),
    (P + "14號之3二樓", "matched", 121.2, 25.2, 30.0, 0, 1),
    (P + "15號二樓", "matched", 121.3, 25.3, 40.0, 0, 1),
    (P + "15號三樓", "matched", 121.4, 25.4, 40.0, 0, 1),
    (P + "16號", "pending", None, None, 9.0, 1, 1),
    (P + "16號二樓", "pending", None, None, None, 0, 0),
    (P + "17號地下一層", "pending", None, None, None, 0, 1),
    (P + "18號", "unknown", None, None, 8.0, 3, 1),
    (P + "18號二樓", "pending", None, None, None, 0, 1),
    (P + "19號", "review", None, None, 7.0, 0, 1),
    (P + "19號二樓", "pending", None, None, None, 0, 1),
    (P + "20號", "review", None, None, 6.0, 0, 1),
    (P + "20號二樓", "unknown", None, None, 6.5, 3, 1),
]


def write_main(root, rows):
    release_id = "sha256-" + "a" * 64
    path = root / release_id / "main.parquet"
    path.parent.mkdir()
    pl.DataFrame({moa.COLUMNS[0]: [release_id] * len(rows), moa.COLUMNS[1]: [r[0] for r in rows],
                  moa.COLUMNS[2]: [r[1] for r in rows], moa.COLUMNS[3]: [AREA] * len(rows),
                  moa.COLUMNS[4]: [DISTRICT] * len(rows)}, schema={n: pl.String for n in moa.COLUMNS}).write_parquet(path)
    return path


def legacy_state(root: Path) -> Path:
    """A prepared state plus pre-change floor-level rows, as the live state holds them."""
    path = root / "state" / "state.sqlite3"
    with moa.open_writer(path) as db:
        moa.prepare(db, [write_main(root, [("0", P + "99號")])])
        with db:
            db.execute("ALTER TABLE locations ADD COLUMN retries INTEGER NOT NULL DEFAULT 0")
            moa.prepare_priority_schema(db)
            for i, (query, status, lon, lat, epoch, retries, priority) in enumerate(ROWS):
                db.execute("INSERT INTO locations (location_key, method, query, status, longitude, latitude, "
                           "checked_epoch, retries, priority) VALUES (?, 'address', ?, ?, ?, ?, ?, ?, ?)",
                           (key(query), query, status, lon, lat, epoch, retries, priority))
                db.execute("INSERT INTO source_links VALUES (?, ?, ?, 'queued')", (LEGACY, str(i), key(query)))
            for query, lon, lat in ((P + "10號五樓", 121.5, 25.0), (P + "11號", 121.7, 25.2)):
                db.execute(moa.VILLAGE_UPSERT, (key(query), "0" * 64, lon, lat, "63000040001", "assigned"))
    return path


def dump(db):
    return (db.execute("SELECT * FROM locations ORDER BY location_key").fetchall(),
            db.execute("SELECT * FROM source_links ORDER BY 1, 2").fetchall(),
            db.execute("SELECT * FROM location_villages ORDER BY 1, 2").fetchall())


class MergeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = legacy_state(Path(temp.name))

    def row(self, db, query):
        return db.execute("SELECT status, longitude, latitude, checked_epoch, retries, priority FROM locations "
                          "WHERE location_key = ?", (key(query),)).fetchone()

    def test_floor_rows_merge_into_one_building_row_with_earliest_point(self):
        with moa.open_writer(self.path) as db:
            links_before = db.execute("SELECT count(*) FROM source_links").fetchone()[0]
            counts = moa.merge_floors(db)
            self.assertEqual(counts, {"floor_rows": 15, "bases_seeded": 5, "bases_pending": 4, "links_moved": 15})
            self.assertEqual(self.row(db, P + "10號"), ("matched", 121.6, 25.1, 50.0, 0, 1))
            self.assertEqual(self.row(db, P + "11號"), ("matched", 121.7, 25.2, 300.0, 0, 0))
            self.assertEqual(self.row(db, P + "12號"), ("pending", None, None, None, 0, 1))
            self.assertEqual(self.row(db, P + "13號"), ("matched", 121.9, 25.4, 70.0, 0, 1))
            self.assertEqual(self.row(db, P + "14號之1"), ("matched", 121.1, 25.1, 20.0, 0, 1))
            self.assertEqual(self.row(db, P + "14號之3"), ("matched", 121.2, 25.2, 30.0, 0, 1))
            self.assertEqual(self.row(db, P + "15號"), ("matched", 121.3, 25.3, 40.0, 0, 1))
            self.assertEqual(self.row(db, P + "16號"), ("pending", None, None, 9.0, 1, 0))
            self.assertEqual(self.row(db, P + "17號"), ("pending", None, None, None, 0, 1))
            # A failed building query must not swallow floors that were never tried.
            self.assertEqual(self.row(db, P + "18號"), ("pending", None, None, None, 0, 1))
            self.assertEqual(self.row(db, P + "19號"), ("pending", None, None, None, 0, 1))
            self.assertEqual(self.row(db, P + "20號"), ("review", None, None, 6.0, 0, 1))
            self.assertEqual(self.row(db, P + "99號")[0], "pending")
            # Every link now points at its building; nothing was added or lost.
            links = dict(db.execute("SELECT source_row_id, location_key FROM source_links WHERE source_release_id = ?",
                                    (LEGACY,)))
            self.assertEqual(links, {str(i): key(moa.building(q)) for i, (q, *_) in enumerate(ROWS)})
            self.assertEqual(db.execute("SELECT count(*) FROM source_links").fetchone()[0], links_before)
            queries = [q for (q,) in db.execute("SELECT query FROM locations WHERE method = 'address'")]
            self.assertEqual([q for q in queries if moa.building(q) != q], [])
            self.assertEqual(db.execute("SELECT location_key FROM location_villages").fetchall(), [(key(P + "11號"),)])
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_digit_section_rows_fold_into_the_han_spelling(self):
        # (query, status, lon, lat, epoch)
        rows = [(P + "2段5號", "matched", 121.5, 25.0, 1.0), (P + "3段6號", "pending", None, None, None),
                (P + "三段6號", "matched", 121.6, 25.1, 2.0)]
        with moa.open_writer(self.path) as db:
            with db:
                for i, (query, status, lon, lat, epoch) in enumerate(rows):
                    db.execute("INSERT INTO locations (location_key, method, query, status, longitude, latitude, "
                               "checked_epoch) VALUES (?, 'address', ?, ?, ?, ?, ?)", (key(query), query, status, lon, lat, epoch))
                    db.execute("INSERT INTO source_links VALUES (?, ?, ?, 'queued')", (LEGACY, f"s{i}", key(query)))
            moa.merge_floors(db)
            self.assertEqual(self.row(db, P + "二段5號")[:4], ("matched", 121.5, 25.0, 1.0))
            self.assertEqual(self.row(db, P + "三段6號")[:4], ("matched", 121.6, 25.1, 2.0))
            self.assertIsNone(self.row(db, P + "2段5號"))
            self.assertIsNone(self.row(db, P + "3段6號"))
            links = dict(db.execute("SELECT source_row_id, location_key FROM source_links WHERE source_row_id LIKE 's%'"))
            self.assertEqual(links, {"s0": key(P + "二段5號"), "s1": key(P + "三段6號"), "s2": key(P + "三段6號")})
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_merge_is_idempotent(self):
        with moa.open_writer(self.path) as db:
            moa.merge_floors(db)
            before = dump(db)
            self.assertEqual(moa.merge_floors(db),
                             {"floor_rows": 0, "bases_seeded": 0, "bases_pending": 0, "links_moved": 0})
            self.assertEqual(dump(db), before)

    def test_state_that_never_ran_the_worker_can_be_merged(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "state" / "state.sqlite3"
            with moa.open_writer(path) as db:
                moa.prepare(db, [write_main(Path(temp), [("0", P + "99號")])])
                self.assertEqual(moa.merge_floors(db),
                                 {"floor_rows": 0, "bases_seeded": 0, "bases_pending": 0, "links_moved": 0})

    def test_cli_reports_counts_without_addresses(self):
        with (patch.object(moa, "STATE", self.path), contextlib.redirect_stdout(io.StringIO()) as out):
            self.assertEqual(moa.main(["--merge-floors"]), 0)
        self.assertIn("Floor merge: floor_rows=15 bases_seeded=5 bases_pending=4 links_moved=15", out.getvalue())
        self.assertNotIn("樣本路", out.getvalue())
        missing = self.path.parent / "absent" / "state.sqlite3"
        with (patch.object(moa, "STATE", missing), contextlib.redirect_stderr(io.StringIO()) as err):
            self.assertEqual(moa.main(["--merge-floors"]), 1)
        self.assertIn("not prepared", err.getvalue())


# Few doors and spellings, so floor and 2段/二段 rows of one building collide often.
MEMBER = st.tuples(st.sampled_from(["", "2段", "二段"]), st.integers(1, 3), st.sampled_from(["", "之1"]),
                   st.sampled_from(["", "二樓", "3樓", "地下一層"]),
                   st.sampled_from(["pending", "matched", "review", "unknown", "no_match"]))
ZERO = {"floor_rows": 0, "bases_seeded": 0, "bases_pending": 0, "links_moved": 0}


def member_query(section, number, unit, floor):
    return f"{P}{section}{number}號{unit}{floor}"


def member_point(i, status):
    return (121.0 + i / 100, 25.0) if status == "matched" else (None, None)


class MergePropertyTests(unittest.TestCase):
    @settings(max_examples=60, deadline=None)
    @given(st.lists(MEMBER, max_size=12, unique_by=lambda member: member[:4]))
    def test_any_row_mix_merges_once_without_losing_a_link_or_a_match(self, members):
        queries = [member_query(*member[:4]) for member in members]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with moa.open_writer(root / "state" / "state.sqlite3") as db:
                moa.prepare(db, [write_main(root, [("0", P + "99號")])])
                with db:
                    moa.prepare_column_schema(db)
                    for i, (query, member) in enumerate(zip(queries, members)):
                        db.execute("INSERT INTO locations (location_key, method, query, status, longitude, latitude, "
                                   "checked_epoch) VALUES (?, 'address', ?, ?, ?, ?, ?)",
                                   (key(query), query, member[4], *member_point(i, member[4]), float(i)))
                        db.execute("INSERT INTO source_links VALUES (?, ?, ?, 'queued')", (LEGACY, str(i), key(query)))
                moa.merge_floors(db)
                merged = dump(db)
                self.assertEqual(moa.merge_floors(db), ZERO)
                self.assertEqual(dump(db), merged)
                links = dict(db.execute("SELECT source_row_id, location_key FROM source_links WHERE source_release_id = ?",
                                        (LEGACY,)))
                points = {k: rest for k, *rest in db.execute("SELECT location_key, status, longitude, latitude FROM locations")}
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(links, {str(i): key(moa.building(query)) for i, query in enumerate(queries)})
        for base in {moa.building(query) for query in queries}:
            matched = {member_point(i, member[4]) for i, (query, member) in enumerate(zip(queries, members))
                       if moa.building(query) == base and member[4] == "matched"}
            status, longitude, latitude = points[key(base)]
            # A building is matched exactly when one of its rows was, and keeps one of their points.
            self.assertEqual(status == "matched", bool(matched))
            if matched:
                self.assertIn((longitude, latitude), matched)


if __name__ == "__main__":
    unittest.main()
