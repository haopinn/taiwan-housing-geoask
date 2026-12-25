"""資料進來｜下載的 ZIP 缺檔、欄數不對，或歷史季包沒有成屋主檔時不收；同一份檔案只存一次，存檔後損壞會被發現。"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import tempfile
import unittest
import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import patch

from hypothesis import given, settings, strategies as st

from scripts.download_lvr_sales import (
    ArchiveValidationError,
    canonical_header,
    download_latest,
    validate_archive,
)

LEGACY_SQUARE_METRE_HEADER = "車位移轉總面積(平方公尺)"
CANONICAL_SQUARE_METRE_HEADER = "車位移轉總面積平方公尺"


def make_archive(
    *,
    missing_csv: bool = False,
    bad_data_width: bool = False,
    bad_unrelated_width: bool = False,
    other_format: str | None = None,
) -> bytes:
    output = io.BytesIO()
    listed_name = "absent.csv" if missing_csv else "a_lvr_land_a.csv"
    sales_rows = [
        ["鄉鎮市區", "交易標的"],
        ["district", "transaction sign"],
        ["大安區", "房地(土地+建物)"],
    ]
    if bad_data_width:
        sales_rows[-1] = ["大安區"]

    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest)
    writer.writerow(["name", "schema", "description"])
    writer.writerow([listed_name, "schema-main.csv", "synthetic fixture"])
    writer.writerow(["build_time.xml", "schema-time.csv", "period fixture"])
    if bad_unrelated_width:
        writer.writerow(["a_lvr_land_b.csv", "schema-main-sale.csv", "presale fixture"])
    if other_format:
        writer.writerow([f"a_lvr_land_a{other_format}", "schema-main.csv", "the same table in another format"])

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.csv", manifest.getvalue().encode("utf-8"))
        archive.writestr("schema-main.csv", "name,title\n鄉鎮市區,鄉鎮市區\n交易標的,交易標的\n")
        archive.writestr("schema-time.csv", "name,title\nlvr_time,案件資料期程\n")
        archive.writestr(listed_name if not missing_csv else "sales.csv", "\n".join(",".join(row) for row in sales_rows) + "\n")
        if bad_unrelated_width:
            archive.writestr("schema-main-sale.csv", "name,title\n預售,預售\n")
            archive.writestr("a_lvr_land_b.csv", "預售\npre-sale\n欄位多一欄,資料\n")
        if other_format:
            archive.writestr(f"a_lvr_land_a{other_format}", b"\xff not read")
        archive.writestr("build_time.xml", "<?xml version='1.0'?><root><period>fixture</period></root>")
    return output.getvalue()


class FakeResponse(io.BytesIO):
    def __init__(self, content: bytes):
        super().__init__(content)
        self.status = 200
        self.headers = {
            "Content-Type": "application/zip",
            "Content-Length": str(len(content)),
            "ETag": '"fixture"',
            "Last-Modified": "Tue, 24 Nov 2026 00:00:00 GMT",
        }

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class DownloadArchiveTests(unittest.TestCase):
    def test_valid_archive_counts_data_without_treating_header_alias_as_data(self):
        result = validate_archive(io.BytesIO(make_archive()))
        self.assertEqual(result["manifest_row_count"], 2)
        self.assertEqual(result["data_files_by_type"], {"csv": 1, "xml": 1})
        self.assertEqual(result["csv_data_rows_by_table"], {"main": 1})
        self.assertEqual(result["schema_field_counts"]["schema-main.csv"], 2)

    def test_missing_manifest_file_fails_closed(self):
        with self.assertRaisesRegex(ArchiveValidationError, "absent from ZIP"):
            validate_archive(io.BytesIO(make_archive(missing_csv=True)))

    def test_malformed_csv_row_width_fails_closed(self):
        with self.assertRaisesRegex(ArchiveValidationError, "line 3 has 1 columns"):
            validate_archive(io.BytesIO(make_archive(bad_data_width=True)))

    def test_regular_sales_validation_ignores_malformed_presale_rows(self):
        payload = make_archive(bad_unrelated_width=True)
        with self.assertRaisesRegex(ArchiveValidationError, "line 3 has 2 columns"):
            validate_archive(io.BytesIO(payload))
        result = validate_archive(io.BytesIO(payload), regular_sales_only=True)
        self.assertEqual(result["csv_data_rows_by_table"], {"main": 1})
        self.assertEqual(result["data_files_by_type"]["csv_ignored_by_sales_filter"], 1)

    def test_the_txt_and_xls_copies_in_a_past_package_are_ignored_and_other_formats_refused(self):
        for suffix in (".txt", ".xls"):
            with self.subTest(suffix=suffix):
                payload = make_archive(other_format=suffix)
                result = validate_archive(io.BytesIO(payload), regular_sales_only=True)
                self.assertEqual(result["csv_data_rows_by_table"], {"main": 1})
                self.assertEqual(result["data_files_by_type"]["other_format_ignored"], 1)
                with self.assertRaisesRegex(ArchiveValidationError, "unsupported Manifest file type"):
                    validate_archive(io.BytesIO(payload))
        with self.assertRaisesRegex(ArchiveValidationError, "unsupported Manifest file type"):
            validate_archive(io.BytesIO(make_archive(other_format=".exe")), regular_sales_only=True)

    def test_historical_download_without_resale_main_is_not_persisted(self):
        for filename, schema in (
            ("a_lvr_land_b.csv", "schema-main-sale.csv"),
            ("a_lvr_land_a_build.csv", "schema-build.csv"),
        ):
            with self.subTest(filename=filename):
                payload = io.BytesIO()
                with zipfile.ZipFile(payload, "w") as archive:
                    archive.writestr("manifest.csv", f"name,schema\n{filename},{schema}\n")
                    archive.writestr(schema, "name,title\n編號,編號\n")
                    archive.writestr(filename, "編號\nserial number\nfixture-1\n")
                response = FakeResponse(payload.getvalue())
                response.headers["Content-Type"] = "application/octet-stream"
                with tempfile.TemporaryDirectory() as directory, patch.object(
                    urllib.request, "urlopen", return_value=response
                ):
                    with self.assertRaisesRegex(ArchiveValidationError, "no regular resale main CSV"):
                        download_latest(
                            "https://example.test/season.zip", Path(directory),
                            allow_octet_stream=True, regular_sales_only=True,
                        )
                    self.assertEqual(list(Path(directory).iterdir()), [])

    def test_download_is_content_addressed_and_repeat_is_noop(self):
        payload = make_archive()
        with tempfile.TemporaryDirectory() as directory, patch.object(
            urllib.request, "urlopen", side_effect=[FakeResponse(payload), FakeResponse(payload)]
        ):
            first = download_latest("https://example.test/sales.zip", Path(directory))
            second = download_latest("https://example.test/sales.zip", Path(directory))
            self.assertEqual(first["status"], "downloaded")
            self.assertEqual(second["status"], "unchanged")
            self.assertEqual(first["sha256"], second["sha256"])
            self.assertTrue(Path(first["archive_path"]).is_file())
            metadata = json.loads(Path(first["metadata_path"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["sha256"], first["sha256"])
            self.assertEqual(len(list(Path(directory).glob("*.zip"))), 1)
            self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_existing_content_addressed_file_corruption_is_detected(self):
        payload = make_archive()
        with tempfile.TemporaryDirectory() as directory, patch.object(
            urllib.request, "urlopen", side_effect=[FakeResponse(payload), FakeResponse(payload)]
        ):
            first = download_latest("https://example.test/sales.zip", Path(directory))
            Path(first["archive_path"]).write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "existing content-addressed archive is corrupt"):
                download_latest("https://example.test/sales.zip", Path(directory))

    @settings(deadline=None, max_examples=20)
    @given(
        fields=st.lists(
            st.one_of(
                st.sampled_from([
                    LEGACY_SQUARE_METRE_HEADER,
                    CANONICAL_SQUARE_METRE_HEADER,
                    "總面積(平方公尺)",  # near miss: must not be rewritten
                    "交易標的",
                    "",
                ]),
                st.text(max_size=12),
            ),
            max_size=12,
        )
    )
    def test_canonical_header_only_renames_the_legacy_column(self, fields):
        result = canonical_header(fields)
        self.assertEqual(len(result), len(fields))
        for original, renamed in zip(fields, result):
            if original == LEGACY_SQUARE_METRE_HEADER:
                self.assertEqual(renamed, CANONICAL_SQUARE_METRE_HEADER)
            else:
                self.assertEqual(renamed, original)
        self.assertEqual(canonical_header(result), result)

    @settings(deadline=None, max_examples=20)
    @given(
        first_rows=st.lists(st.text(alphabet="0123456789abcdef", min_size=1, max_size=6), max_size=4),
        second_rows=st.one_of(
            st.lists(st.text(alphabet="0123456789abcdef", min_size=1, max_size=6), max_size=4),
            st.sampled_from([[], ["0"]]),
        ),
    )
    def test_same_bytes_are_stored_once_at_their_digest(self, first_rows, second_rows):
        def sales_archive(data_rows: list[str]) -> bytes:
            # Start from the fixture archive and vary only its sales CSV data rows.
            source = zipfile.ZipFile(io.BytesIO(make_archive()))
            output = io.BytesIO()
            with source, zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for info in source.infolist():
                    content = source.read(info)
                    if info.filename == "a_lvr_land_a.csv":
                        rows = ["鄉鎮市區,交易標的", "district,transaction sign", "大安區,房地(土地+建物)"]
                        rows += [f"區{value},房地(土地+建物)" for value in data_rows]
                        content = ("\n".join(rows) + "\n").encode("utf-8")
                    archive.writestr(info.filename, content)
            return output.getvalue()

        first = sales_archive(first_rows)
        second = sales_archive(second_rows)
        url = "https://example.test/sales.zip"
        # Each FakeResponse is a BytesIO consumed by one download, so build one per call.
        with tempfile.TemporaryDirectory() as directory, patch.object(
            urllib.request, "urlopen",
            side_effect=[FakeResponse(first), FakeResponse(first), FakeResponse(second)],
        ):
            output_dir = Path(directory)
            stored = download_latest(url, output_dir)
            self.assertEqual(stored["status"], "downloaded")
            self.assertEqual(stored["release_id"], f"sha256-{hashlib.sha256(first).hexdigest()}")
            self.assertEqual(Path(stored["archive_path"]).read_bytes(), first)
            metadata_before = Path(stored["metadata_path"]).read_bytes()

            repeat = download_latest(url, output_dir)
            self.assertEqual(repeat["status"], "unchanged")
            self.assertEqual(repeat["release_id"], stored["release_id"])
            self.assertEqual(Path(stored["metadata_path"]).read_bytes(), metadata_before)

            other = download_latest(url, output_dir)
            self.assertEqual(other["status"], "unchanged" if first == second else "downloaded")
            self.assertEqual(other["release_id"] != stored["release_id"], first != second)
            self.assertEqual(
                sorted(path.name for path in output_dir.glob("*.zip")),
                sorted(f"sha256-{hashlib.sha256(data).hexdigest()}.zip" for data in {first, second}),
            )
            self.assertEqual(list(output_dir.glob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
