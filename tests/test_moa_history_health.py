"""地址與定位｜地號歷史服務的健康檢查能認出座標系、中心點或多邊形有問題的結果，而且只讀不寫。"""
import json
import tempfile
import unittest
from pathlib import Path

from scripts import geocode_moa_parcels as moa
from scripts import moa_history_health as health


CENTER = (121.5, 25.0)
RING = [(121.5, 25.0), (121.51, 25.0), (121.5, 25.01), (121.5, 25.0)]
POLYGON = json.dumps({"rings": [RING]})


class HistoryHealthTests(unittest.TestCase):
    def test_checks_crs_center_and_ring_structure(self):
        self.assertTrue(health.polygon_ok(moa.VERSION, 4326, *CENTER, POLYGON))
        for version, wkid, center, polygon in (
            (moa.VERSION, 3826, CENTER, POLYGON),
            ("112Dec", 4326, CENTER, POLYGON),
            (moa.VERSION, 4326, CENTER[::-1], POLYGON),
            (moa.VERSION, 4326, CENTER, "not JSON"),
            (moa.VERSION, 4326, CENTER, json.dumps({"rings": []})),
            (moa.VERSION, 4326, CENTER, json.dumps({"rings": [RING[:3] + [(121.51, 25.01)]]})),
            (moa.VERSION, 4326, CENTER, json.dumps({"rings": [RING[:3] + [(220000, 2500000)]]})),
            (moa.VERSION, 4326, CENTER, json.dumps({"rings": [[CENTER, (121.51, 25), (121.52, 25), CENTER]]})),
        ):
            with self.subTest(version=version, wkid=wkid, center=center, polygon=polygon):
                self.assertFalse(health.polygon_ok(version, wkid, *center, polygon))

    def test_report_reads_only_recent_rows_and_leaves_db_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parcels.sqlite3"
            rows = [(str(i), moa.VERSION, 4326, "matched", *CENTER, POLYGON if 1 <= i < 48 else "{}", 100)
                    for i in range(49)]
            rows += [("missing", moa.VERSION, 4326, "no_match", None, None, None, 101),
                     ("review", moa.VERSION, 4326, "review", None, None, None, 102)]
            with moa.open_cache(path) as db, db:
                db.executemany("INSERT INTO parcels VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
                db.execute("UPDATE gate SET retry_at=130, failures=2, blocked=1 WHERE singleton=1")
            before = path.read_bytes()
            report = health.cache_report(path, now=110)
            self.assertEqual(path.read_bytes(), before)
        self.assertIn("Checkpoints: 51 | latest: 8s ago", report)
        self.assertIn("in_flight=0 failures=2 retry_in=20s access_blocked=yes", report)
        self.assertIn("Recent 50 outcomes: matched=48 no_match=1 review=1 rejected=0 other=0", report)
        self.assertIn("Recent polygon structure: 47/48 passed; 1 flagged", report)
