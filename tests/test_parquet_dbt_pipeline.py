"""資料進來｜合成的 ZIP 能轉成 Parquet，再通過 dbt build 與 data tests，算出的行政區成交筆數正確；重跑轉檔不會重做。"""
from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import duckdb

from scripts.prepare_lvr_parquet import convert_archive_to_parquet
from scripts.run_lvr_pipeline import run_dbt_build


TABLES = {
    "a_lvr_land_a.csv": {
        "schema": "schema-main.csv",
        "description": "測試市不動產買賣",
        "fields": [
            "鄉鎮市區", "交易標的", "交易年月日", "建物型態", "總價元",
            "單價元平方公尺", "編號", "移轉編號",
        ],
        "english": [
            "district", "transaction object", "trade date", "building type",
            "total price", "unit price", "serial number", "transfer number",
        ],
        "values": ["測試區", "房地(土地+建物)", "1130101", "住宅大樓", "20000000", "500000", "fixture-1", "transfer-1"],
    },
    "a_lvr_land_a_build.csv": {
        "schema": "schema-build.csv",
        "description": "測試市建物不動產買賣",
        "fields": ["編號", "屋齡", "建物移轉面積平方公尺", "主要用途", "建物分層"],
        "english": ["serial number", "age", "area", "purpose", "floor"],
        "values": ["fixture-1", "10", "80", "住家用", "三層"],
    },
    "a_lvr_land_a_land.csv": {
        "schema": "schema-land.csv",
        "description": "測試市土地不動產買賣",
        "fields": ["編號", "土地移轉面積平方公尺", "使用分區或編定"],
        "english": ["serial number", "land area", "zone"],
        "values": ["fixture-1", "30", "住"],
    },
    "a_lvr_land_a_park.csv": {
        "schema": "schema-park.csv",
        "description": "測試市停車場不動產買賣",
        "fields": ["編號", "車位類別", "車位價格", "車位面積平方公尺"],
        "english": ["serial number", "parking type", "price", "area"],
        "values": ["fixture-1", "坡道平面", "1500000", "10"],
    },
    "a_lvr_land_b.csv": {
        "schema": "schema-main-sale.csv",
        "description": "測試市預售屋買賣",
        "fields": ["交易標的", "總價元", "編號"],
        "english": ["object", "price", "id"],
        "values": ["預售屋", "30000000", "presale-1"],
    },
    "a_lvr_land_c.csv": {
        "schema": "schema-main-rent.csv",
        "description": "測試市不動產租賃",
        "fields": ["交易標的", "租金元", "編號"],
        "english": ["object", "rent", "id"],
        "values": ["房地(土地+建物)", "30000", "rent-1"],
    },
}


def write_csv(rows: list[list[str]]) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerows(rows)
    return stream.getvalue()


def make_fixture_zip(path: Path) -> None:
    manifest_rows = [["name", "schema", "description"]]
    schema_files: dict[str, str] = {}
    data_files: dict[str, str] = {}
    for filename, table in TABLES.items():
        manifest_rows.append([filename, table["schema"], table["description"]])
        schema = [["name", "title"]] + [[field, field] for field in table["fields"]]
        schema_files[table["schema"]] = write_csv(schema)
        data_files[filename] = write_csv([table["fields"], table["english"], table["values"]])
    manifest_rows.append(["build_time.xml", "schema-time.csv", "資料揭露期程"])
    schema_files["schema-time.csv"] = write_csv([["name", "title"], ["lvr_time", "案件資料期程"]])

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.csv", write_csv(manifest_rows).encode("utf-8"))
        for filename, contents in schema_files.items():
            archive.writestr(filename, contents.encode("utf-8"))
        for filename, contents in data_files.items():
            archive.writestr(filename, contents.encode("utf-8"))
        archive.writestr("build_time.xml", "<?xml version='1.0'?><root><period>fixture</period></root>")


class ParquetDbtPipelineTests(unittest.TestCase):
    def test_convert_to_parquet_and_rerun_is_noop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "fixture.zip"
            make_fixture_zip(archive_path)
            first = convert_archive_to_parquet(archive_path, root / "parquet")
            second = convert_archive_to_parquet(archive_path, root / "parquet")

            self.assertEqual(first["status"], "created")
            self.assertEqual(second["status"], "unchanged")
            manifest = json.loads((Path(first["output_dir"]) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual({name: table["rows"] for name, table in manifest["tables"].items()}, {
                "main": 1, "build": 1, "land": 1, "park": 1,
            })
            parquet = Path(first["output_dir"]) / "main.parquet"
            with duckdb.connect() as connection:
                self.assertEqual(
                    connection.execute("select count(*) from read_parquet(?)", [str(parquet)]).fetchone()[0],
                    1,
                )

    def test_dbt_debug_build_and_data_tests_on_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_path = root / "fixture.zip"
            make_fixture_zip(archive_path)
            result = convert_archive_to_parquet(archive_path, root / "parquet")
            warehouse = root / "warehouse" / "smoke.duckdb"

            run_dbt_build(Path(result["output_dir"]), warehouse)

            with duckdb.connect(str(warehouse), read_only=True) as connection:
                rows = connection.execute(
                    "select district, transaction_object, transaction_rows "
                    "from main.mart_sales_counts_by_district"
                ).fetchall()
            self.assertEqual(rows, [("測試區", "房地(土地+建物)", 1)])


if __name__ == "__main__":
    unittest.main()
