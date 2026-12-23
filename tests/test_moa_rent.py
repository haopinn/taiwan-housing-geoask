"""地址與定位｜租賃檔與買賣檔分開存放，欄數或格式變了就拒絕；租賃門牌沿用已有的棟，新的棟才排進定位佇列。"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

import test_parquet_dbt_pipeline as fixture
from scripts import geocode_moa_locations as moa
from scripts import prepare_lvr_parquet as parquet

P = "臺北市中山區樣本路"
RELEASE = "sha256-" + "a" * 64
RENT = {
    "schema": "schema-main-rent.csv",
    "description": "測試市不動產租賃",
    "fields": ["鄉鎮市區", "交易標的", "土地位置建物門牌", "租金元", "編號"],
    "english": ["district", "object", "address", "rent", "id"],
    "values": ["測試區", "房地(土地+建物)", "測試市測試區樣本路1號三樓", "30000", "rent-1"],
}


def rent_zip(path: Path, **overrides) -> None:
    with patch.dict(fixture.TABLES, {"a_lvr_land_c.csv": RENT | overrides}):
        fixture.make_fixture_zip(path)


class RentParquetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_rent_cohort_keeps_only_rent_main_rows_with_lineage(self):
        archive = self.root / "fixture.zip"
        rent_zip(archive)
        first = parquet.convert_archive_to_parquet(archive, self.root / "rent", cohort="rent")
        self.assertEqual(first["status"], "created")
        manifest = json.loads((Path(first["output_dir"]) / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["cohort"], "rent")
        self.assertEqual({name: table["rows"] for name, table in manifest["tables"].items()}, {"main": 1})
        self.assertEqual(sorted(p.name for p in Path(first["output_dir"]).iterdir()), ["main.parquet", "manifest.json"])
        main = pl.read_parquet(Path(first["output_dir"]) / "main.parquet")
        self.assertEqual(main.select("source_row_id", "source_area_description", "土地位置建物門牌", "source_release_id").rows(),
                         [("a_lvr_land_c.csv:1", "測試市不動產租賃", "測試市測試區樣本路1號三樓", first["manifest"]["source_release_id"])])
        self.assertEqual(parquet.convert_archive_to_parquet(archive, self.root / "rent", cohort="rent")["status"], "unchanged")
        sales = parquet.convert_archive_to_parquet(archive, self.root / "sales")
        self.assertEqual(sales["manifest"]["cohort"], "sales")
        self.assertEqual(pl.read_parquet(Path(sales["output_dir"]) / "main.parquet")["source_row_id"].to_list(),
                         ["a_lvr_land_a.csv:1"])

    def test_default_roots_keep_rent_out_of_the_sales_tree(self):
        archive = self.root / "fixture.zip"
        rent_zip(archive)
        with (patch.object(parquet, "DEFAULT_PARQUET_ROOT", self.root / "sales"),
              patch.object(parquet, "DEFAULT_RENT_ROOT", self.root / "rent")):
            rent = parquet.convert_archive_to_parquet(archive, cohort="rent")
            sales = parquet.convert_archive_to_parquet(archive)
        self.assertEqual(Path(rent["output_dir"]).parent, self.root / "rent")
        self.assertEqual(Path(sales["output_dir"]).parent, self.root / "sales")

    def test_rent_rows_fail_closed_on_width_or_schema_change(self):
        for name, overrides in (("width", {"values": RENT["values"] + ["extra"]}),
                                ("schema", {"schema": "schema-main.csv"})):
            with self.subTest(name=name):
                archive = self.root / f"{name}.zip"
                rent_zip(archive, **overrides)
                out = self.root / name
                with self.assertRaises(ValueError):
                    parquet.convert_archive_to_parquet(archive, out, cohort="rent")
                self.assertEqual([p.name for p in out.iterdir() if p.name.startswith("sha256-")], [])

    def test_cli_accepts_the_cohort(self):
        archive = self.root / "fixture.zip"
        rent_zip(archive)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(parquet.main(["--cohort", "rent", "--archive", str(archive),
                                           "--parquet-root", str(self.root / "rent")]), 0)
        self.assertIn("status: created", out.getvalue())
        self.assertIn("main: 1 rows", out.getvalue())


def write_main(root: Path, rows, area):
    path = root / RELEASE / "main.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame({moa.COLUMNS[0]: [RELEASE] * len(rows), moa.COLUMNS[1]: [r[0] for r in rows],
                  moa.COLUMNS[2]: [r[1] for r in rows], moa.COLUMNS[3]: [area] * len(rows),
                  moa.COLUMNS[4]: ["中山區"] * len(rows)}, schema={n: pl.String for n in moa.COLUMNS}).write_parquet(path)
    return path


def key(query):
    return moa.location_key("address", query)


class EnqueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "state" / "state.sqlite3"
        sales = write_main(self.root / "sales", [("a_lvr_land_a.csv:1", P + "4號五樓"), ("a_lvr_land_a.csv:2", P + "5號")],
                           "臺北市不動產買賣")
        self.rent = write_main(self.root / "rent", [("a_lvr_land_c.csv:1", P + "4號三樓"), ("a_lvr_land_c.csv:2", P + "9號"),
                                                    ("a_lvr_land_c.csv:3", "樣本路")], "臺北市不動產租賃")
        with moa.open_writer(self.path) as db:
            moa.prepare(db, [sales])
            with db:
                moa.prepare_priority_schema(db)

    def test_rent_rows_share_building_rows_and_new_buildings_queue_last(self):
        with moa.open_writer(self.path) as db:
            self.assertEqual(moa.enqueue(db, [self.rent]), {"links": 3, "new_locations": 1})
            self.assertEqual(db.execute("SELECT query, priority FROM locations ORDER BY rowid").fetchall(),
                             [(P + "4號", 1), (P + "5號", 1), (P + "9號", 1)])
            self.assertEqual(db.execute("SELECT source_row_id, location_key, input_status FROM source_links "
                                        "ORDER BY source_row_id").fetchall(),
                             [("a_lvr_land_a.csv:1", key(P + "4號"), "queued"), ("a_lvr_land_a.csv:2", key(P + "5號"), "queued"),
                              ("a_lvr_land_c.csv:1", key(P + "4號"), "queued"), ("a_lvr_land_c.csv:2", key(P + "9號"), "queued"),
                              ("a_lvr_land_c.csv:3", None, "review")])
            self.assertEqual(moa.enqueue(db, [self.rent]), {"links": 0, "new_locations": 0})

    def test_cli_enqueues_listed_rent_releases(self):
        listing = self.root / "rent_releases.txt"
        listing.write_text(f"rent/{RELEASE}/main.parquet\n", encoding="utf-8")
        with (patch.object(moa, "STATE", self.path), patch.object(moa, "SOURCE_ROOT", self.root),
              patch.object(moa, "RENT_RELEASES", listing), contextlib.redirect_stdout(io.StringIO()) as out):
            self.assertEqual(moa.main(["--enqueue-rent"]), 0)
            self.assertEqual(moa.main(["--enqueue-rent"]), 0)
        self.assertEqual(out.getvalue().splitlines(), ["Rent queue: links=3 new_locations=1",
                                                       "Rent queue: links=0 new_locations=0"])
        missing = self.root / "absent" / "state.sqlite3"
        with (patch.object(moa, "STATE", missing), patch.object(moa, "SOURCE_ROOT", self.root),
              patch.object(moa, "RENT_RELEASES", listing), contextlib.redirect_stderr(io.StringIO()) as err):
            self.assertEqual(moa.main(["--enqueue-rent"]), 1)
        self.assertIn("not prepared", err.getvalue())


if __name__ == "__main__":
    unittest.main()
