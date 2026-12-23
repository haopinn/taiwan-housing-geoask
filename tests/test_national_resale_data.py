"""研究回測｜全國成屋研究快照排除特殊關係、解約、版本衝突與沒有座標的成交，公開日算成交後 90 天；不改動來源，也不覆寫既有快照。"""
import json
import sqlite3
from contextlib import closing
from datetime import date

import polars as pl
import pytest

pytest.importorskip("pyproj")

from research.national_resale_data import build_snapshot
from scripts.prepare_lvr_parquet import sha256_file


def test_national_snapshot_preserves_cutoff_and_filters(tmp_path):
    first, later = "sha256-" + "a" * 64, "sha256-" + "b" * 64
    state_dir = tmp_path / "state"
    state_dir.mkdir(mode=0o700)
    state = state_dir / "fixture.sqlite3"
    with closing(sqlite3.connect(state)) as db:
        db.executescript("""
            CREATE TABLE request_gate (x INTEGER);
            CREATE TABLE locations (location_key TEXT, method TEXT, status TEXT,
                                    longitude REAL, latitude REAL, checked_epoch REAL);
            CREATE TABLE source_links (source_release_id TEXT, source_row_id TEXT, location_key TEXT);
        """)
        db.executemany(
            "INSERT INTO locations VALUES (?, 'address', 'matched', ?, ?, 1800000000)",
            [("central", 120.6, 24.1), ("west", 120.2, 23.0)],
        )
        db.executemany(
            "INSERT INTO source_links VALUES (?, ?, ?)",
            [(first, str(i), "central") for i in (1, 2, 4, 5, 6, 7, 8, 9)]
            + [(later, "1", "central"), (later, "2", "west"), (later, "4", "central"),
               (later, "6", "central")],
        )
        db.commit()

    def main(release, rows):
        folder = tmp_path / release
        folder.mkdir()
        path = folder / "main.parquet"
        pl.DataFrame(rows).write_parquet(path)
        return path

    def row(release, i, record, **changes):
        return {
            "source_release_id": release, "source_row_id": str(i),
            "source_area_description": "臺中市不動產買賣",
            "交易標的": "房地(土地+建物)+車位", "主要用途": "住家用",
            "建物型態": "住宅大樓(11層含以上有電梯)",
            "交易年月日": "1111231", "編號": record,
            "總價元": "22000000", "單價元平方公尺": "123",
            "建物移轉總面積平方公尺": str(50 * 400 / 121),
            "車位總價元": "2000000", "車位移轉總面積平方公尺": str(10 * 400 / 121),
            "建築完成年月": "1000101", "建物現況格局-房": "3", "備註": "", "解約情形": "",
            **changes,
        }

    paths = [
        main(first, [
            row(first, 1, "001"),
            row(first, 2, "invalid-parking", 車位總價元=""),
            row(first, 3, "missing-location"),
            row(first, 4, "special", 備註="特殊關係"),
            row(first, 5, "conflict"),
            row(first, 6, "cancelled"),
            row(first, 7, "ignore", 交易年月日="1101231"),
            row(first, 8, "duplicate-unlocated-conflict"),
            row(first, 9, "cancelled-without-coordinates"),
        ]),
        main(later, [
            row(later, 1, "001"),
            row(later, 2, "001", source_area_description="臺南市不動產買賣",
                交易年月日="1120101", **{"建物現況格局-房": "0"}),
            row(later, 4, "conflict", 總價元="24000000"),
            row(later, 6, "cancelled", 解約情形="解約"),
            row(later, 7, "duplicate-unlocated-conflict", 總價元="23000000"),
            row(later, 8, "cancelled-without-coordinates", 解約情形="解約"),
        ]),
    ]
    out = tmp_path / "pack"
    before = sha256_file(state)
    build_snapshot(paths, state, out)
    assert sha256_file(state) == before
    rows = pl.read_parquet(out / "transactions.parquet").sort("trade_date").to_dicts()
    assert [(r["county"], r["trade_date"], r["available_on"]) for r in rows] == [
        ("臺中市", date(2022, 12, 31), date(2023, 3, 31)),
        ("臺南市", date(2023, 1, 1), date(2023, 4, 1)),
    ]
    assert [r["price_wan_ping"] for r in rows] == pytest.approx([50.0, 50.0])
    assert [r["area_ping"] for r in rows] == pytest.approx([40.0, 40.0])
    assert [r["rooms"] for r in rows] == [3, 0]
    assert len({r["location_group"] for r in rows}) == 2
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["transactions_sha256"] == sha256_file(out / "transactions.parquet")
    assert len(manifest["geocode_sha256"]) == 64
    assert manifest["rows"] == 2
    with pytest.raises(FileExistsError):
        build_snapshot(paths, state, out)
