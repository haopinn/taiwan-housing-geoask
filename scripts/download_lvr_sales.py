"""Download and validate the latest MOI real-estate sales CSV archive.

The source URL is a moving "latest release" endpoint. Each local artifact is
content-addressed by SHA-256 so repeated downloads do not overwrite history.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

DEFAULT_URL = "https://plvr.land.moi.gov.tw/opendata/lvr_landAcsv.zip"
DEFAULT_OUTPUT_DIR = Path("data/raw/moi_lvr/sales")
MAX_DOWNLOAD_BYTES = 128 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
CHUNK_SIZE = 64 * 1024


class ArchiveValidationError(ValueError):
    """The downloaded archive does not match the expected official structure."""


def _normalized_name(name: str) -> str:
    return PurePosixPath(name.replace("\\", "/")).name.casefold()


def _is_regular_resale_file(name: str) -> bool:
    return re.fullmatch(
        r"[a-z]_lvr_land_a(?:_(?:build|land|park))?\.csv",
        PurePosixPath(name).name,
        flags=re.IGNORECASE,
    ) is not None


def canonical_header(fields: list[str]) -> list[str]:
    """Observed legacy spelling of the same square-metre column."""
    return ["車位移轉總面積平方公尺" if field == "車位移轉總面積(平方公尺)" else field
            for field in fields]


def validate_archive(
    fileobj: BinaryIO,
    *,
    regular_sales_only: bool = False,
    sales_main_only: bool = False,
) -> dict[str, Any]:
    """Validate ZIP integrity, Manifest references, schemas, and CSV row widths."""
    try:
        archive = zipfile.ZipFile(fileobj)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ArchiveValidationError(f"not a readable ZIP archive: {exc}") from exc

    with archive:
        infos = archive.infolist()
        expanded_size = sum(info.file_size for info in infos)
        if expanded_size > MAX_UNCOMPRESSED_BYTES:
            raise ArchiveValidationError(
                f"ZIP expanded size exceeds limit ({MAX_UNCOMPRESSED_BYTES} bytes)"
            )
        bad_entry = archive.testzip()
        if bad_entry is not None:
            raise ArchiveValidationError(f"ZIP CRC check failed for {bad_entry!r}")

        by_name: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            if info.is_dir():
                continue
            key = _normalized_name(info.filename)
            if key in by_name:
                raise ArchiveValidationError(f"duplicate ZIP filename (case-insensitive): {info.filename}")
            by_name[key] = info

        manifest_info = by_name.get("manifest.csv")
        if manifest_info is None:
            raise ArchiveValidationError("Manifest file not found at ZIP root")
        if PurePosixPath(manifest_info.filename.replace("\\", "/")).parent != PurePosixPath("."):
            raise ArchiveValidationError("Manifest must be at ZIP root")

        try:
            manifest_text = archive.read(manifest_info).decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ArchiveValidationError("Manifest is not valid UTF-8") from exc

        manifest_reader = csv.DictReader(io.StringIO(manifest_text, newline=""))
        columns = {name.strip().casefold(): name for name in (manifest_reader.fieldnames or [])}
        if "name" not in columns:
            raise ArchiveValidationError("Manifest is missing required 'name' column")
        name_col = columns["name"]
        schema_col = columns.get("schema")

        manifest_rows: list[dict[str, str]] = []
        seen: set[str] = set()
        for row in manifest_reader:
            name = (row.get(name_col) or "").strip()
            if not name:
                raise ArchiveValidationError("Manifest contains an empty name")
            # The public Manifest describes archive-root files. Refuse paths rather
            # than allowing a future extraction step to accidentally traverse dirs.
            if PurePosixPath(name.replace("\\", "/")).name != name:
                raise ArchiveValidationError(f"Manifest entry is not a root-level filename: {name!r}")
            key = name.casefold()
            if key in seen:
                raise ArchiveValidationError(f"duplicate Manifest entry: {name!r}")
            seen.add(key)
            schema_name = (row.get(schema_col) or "").strip() if schema_col else ""
            manifest_rows.append({"name": name, "schema": schema_name})

        if not manifest_rows:
            raise ArchiveValidationError("Manifest has no data rows")

        schemas: dict[str, list[str]] = {}
        for key, info in by_name.items():
            if not key.startswith("schema-") or not key.endswith(".csv"):
                continue
            try:
                text = archive.read(info).decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ArchiveValidationError(f"schema {info.filename!r} is not valid UTF-8") from exc
            reader = csv.DictReader(io.StringIO(text, newline=""))
            schema_columns = {name.strip().casefold(): name for name in (reader.fieldnames or [])}
            if not {"name", "title"}.issubset(schema_columns):
                raise ArchiveValidationError(f"schema {info.filename!r} must have name/title columns")
            names = [
                (row.get(schema_columns["name"]) or "").strip()
                for row in reader
            ]
            if not names or any(not name for name in names):
                raise ArchiveValidationError(f"schema {info.filename!r} has no valid field names")
            schemas[key] = names

        counts: Counter[str] = Counter()
        row_counts: Counter[str] = Counter()
        data_file_count = 0
        for item in manifest_rows:
            info = by_name.get(item["name"].casefold())
            if info is None:
                raise ArchiveValidationError(f"Manifest file is absent from ZIP: {item['name']!r}")
            schema_name = item["schema"]
            schema_fields = schemas.get(schema_name.casefold()) if schema_name else None
            if schema_name and schema_fields is None:
                raise ArchiveValidationError(
                    f"schema {schema_name!r} referenced by {item['name']!r} is absent or invalid"
                )

            suffix = Path(item["name"]).suffix.casefold()
            if suffix == ".csv":
                if schema_fields is None:
                    raise ArchiveValidationError(f"CSV {item['name']!r} has no usable schema")
                if regular_sales_only and (not _is_regular_resale_file(item["name"]) or
                                           (sales_main_only and not item["name"].lower().endswith("_a.csv"))):
                    counts["csv_ignored_by_sales_filter"] += 1
                    data_file_count += 1
                    continue
                try:
                    with archive.open(info) as binary:
                        text_stream = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
                        reader = csv.reader(text_stream)
                        chinese_header = next(reader, None)
                        english_header = next(reader, None)
                        if not chinese_header or not english_header:
                            raise ArchiveValidationError(f"CSV {item['name']!r} is missing its two header rows")
                        if len(chinese_header) != len(english_header):
                            raise ArchiveValidationError(f"CSV {item['name']!r} has mismatched header widths")
                        if len(chinese_header) != len(schema_fields):
                            raise ArchiveValidationError(
                                f"CSV {item['name']!r} has {len(chinese_header)} columns; "
                                f"schema {schema_name!r} has {len(schema_fields)}"
                            )
                        if canonical_header(chinese_header) != canonical_header(schema_fields):
                            raise ArchiveValidationError(
                                f"CSV {item['name']!r} Chinese header differs from {schema_name!r}"
                            )
                        data_rows = 0
                        for line_number, row in enumerate(reader, start=3):
                            if len(row) != len(chinese_header):
                                raise ArchiveValidationError(
                                    f"CSV {item['name']!r} line {line_number} has {len(row)} columns; "
                                    f"expected {len(chinese_header)}"
                                )
                            data_rows += 1
                except UnicodeDecodeError as exc:
                    raise ArchiveValidationError(f"CSV {item['name']!r} is not valid UTF-8") from exc
                stem = Path(item["name"]).stem.casefold()
                table_type = next(
                    (kind for kind in ("build", "land", "park") if stem.endswith(f"_{kind}")),
                    "main",
                )
                counts["csv"] += 1
                row_counts[table_type] += data_rows
                data_file_count += 1
            elif suffix == ".xml":
                try:
                    ET.fromstring(archive.read(info))
                except (ET.ParseError, UnicodeDecodeError) as exc:
                    raise ArchiveValidationError(f"XML {item['name']!r} is not well-formed") from exc
                counts["xml"] += 1
                data_file_count += 1
            elif regular_sales_only and suffix in {".txt", ".xls"}:
                # Past ten-day packages repeat every table in these formats; only the CSV files are read.
                counts["other_format_ignored"] += 1
                data_file_count += 1
            else:
                raise ArchiveValidationError(f"unsupported Manifest file type: {item['name']!r}")

        if data_file_count != len(manifest_rows):
            raise ArchiveValidationError("not all Manifest entries were validated")
        if regular_sales_only and "main" not in row_counts:
            raise ArchiveValidationError("Manifest has no regular resale main CSV")

        return {
            "zip_entry_count": len(infos),
            "manifest_row_count": len(manifest_rows),
            "data_files_by_type": dict(sorted(counts.items())),
            "csv_data_rows_by_table": dict(sorted(row_counts.items())),
            "schema_field_counts": {name: len(fields) for name, fields in sorted(schemas.items())},
        }


def download_latest(
    url: str = DEFAULT_URL,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    allow_octet_stream: bool = False,
    regular_sales_only: bool = False,
    sales_main_only: bool = False,
) -> dict[str, Any]:
    """Download, validate, and atomically persist a content-addressed ZIP snapshot."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".lvr-download-", suffix=".part", dir=output_dir)
    temp_path = Path(temp_name)
    digest = hashlib.sha256()
    byte_count = 0
    response_headers: dict[str, str | None] = {}

    try:
        with os.fdopen(fd, "wb") as destination:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "house-pricing-data-poc/0.1"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                status = response.status if hasattr(response, "status") else response.getcode()
                if status != 200:
                    raise RuntimeError(f"download returned HTTP {status}, expected 200")
                content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().casefold()
                accepted_content_types = {"application/zip", "application/x-zip-compressed"}
                if allow_octet_stream:
                    accepted_content_types.add("application/octet-stream")
                if content_type not in accepted_content_types:
                    raise RuntimeError(f"unexpected Content-Type: {content_type or '(missing)'}")
                content_length = response.headers.get("Content-Length")
                response_headers = {
                    "content_type": content_type,
                    "content_length": content_length,
                    "etag": response.headers.get("ETag"),
                    "last_modified": response.headers.get("Last-Modified"),
                    "date": response.headers.get("Date"),
                }
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    byte_count += len(chunk)
                    if byte_count > max_bytes:
                        raise RuntimeError(f"download exceeded size limit ({max_bytes} bytes)")
                    digest.update(chunk)
                    destination.write(chunk)
            destination.flush()
            os.fsync(destination.fileno())

        if content_length is not None and int(content_length) != byte_count:
            raise RuntimeError(
                f"download size mismatch: Content-Length={content_length}, received={byte_count}"
            )

        with temp_path.open("rb") as archive_file:
            inspection = validate_archive(archive_file, regular_sales_only=regular_sales_only, sales_main_only=sales_main_only)

        sha256 = digest.hexdigest()
        release_id = f"sha256-{sha256}"
        archive_path = output_dir / f"{release_id}.zip"
        metadata_path = output_dir / f"{release_id}.json"
        downloaded_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "release_id": release_id,
            "source_url": url,
            "downloaded_at_utc": downloaded_at,
            "http_status": 200,
            "response_headers": response_headers,
            "bytes": byte_count,
            "sha256": sha256,
            "inspection": inspection,
        }

        if archive_path.exists():
            existing_digest = _sha256_file(archive_path)
            if existing_digest != sha256:
                raise RuntimeError(
                    f"existing content-addressed archive is corrupt: {archive_path}"
                )
            temp_path.unlink()
            status_text = "unchanged"
        else:
            os.replace(temp_path, archive_path)
            status_text = "downloaded"
        if metadata_path.exists():
            try:
                existing_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"existing metadata is unreadable: {metadata_path}") from exc
            if existing_metadata.get("sha256") != sha256:
                raise RuntimeError(f"existing metadata checksum mismatch: {metadata_path}")
        else:
            _atomic_write_json(metadata_path, metadata)
        return {**metadata, "status": status_text, "archive_path": str(archive_path), "metadata_path": str(metadata_path)}
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL, help="official CSV ZIP URL")
    parser.add_argument("--season", help="historical season code, e.g. 112S1; enables official octet-stream ZIP response")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.season and not re.fullmatch(r"1\d{2}S[1-4]", args.season):
        parser.error("--season must look like 112S1")
    url = (
        f"https://plvr.land.moi.gov.tw/DownloadSeason?season={args.season}&type=zip&fileName=lvr_landcsv.zip"
        if args.season else args.url
    )
    output_dir = args.output_dir / f"season={args.season}" if args.season else args.output_dir
    try:
        result = download_latest(
            url,
            output_dir,
            allow_octet_stream=bool(args.season),
            regular_sales_only=bool(args.season),
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"status: {result['status']}")
    print(f"release: {result['release_id']}")
    print(f"archive: {result['archive_path']} ({result['bytes']} bytes)")
    print(f"sha256: {result['sha256']}")
    print(f"validated files: {result['inspection']['manifest_row_count']} Manifest entries")
    print(f"CSV data rows: {result['inspection']['csv_data_rows_by_table']}")
    print(f"metadata: {result['metadata_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
