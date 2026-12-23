"""資料進來｜早期（P0a）的定位快照雜湊不符、鍵重複或經緯度對調時拒絕計算；資料列的順序不影響結果。"""
import json
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings, strategies as st

from scripts.p0a_data import FILES, digest, load_slice, pin, summarize


def fixture(tmp_path: Path):
    main = tmp_path / 'main.parquet'
    rows = []
    for key, price in [('01', '100'), ('1', '200'), ('03', '300'), ('04', '0'), ('05', None)]:
        rows.append({'鄉鎮市區': '中山區', '交易標的': '房地(土地+建物)', '交易年月日': '1111001',
                     '建物型態': '', '總價元': '1000', '單價元平方公尺': price, '編號': '', '移轉編號': '',
                     'source_release_id': 'r', 'source_row_id': key, 'source_row_number': 1,
                     'source_file': 'x', 'source_area_description': '臺北市不動產買賣',
                     'parser_version': '1', 'ingested_at_utc': 'now'})
    rows.append({**rows[0], 'source_row_id': '06', '交易年月日': '1110230'})
    pl.DataFrame(rows).write_parquet(main)
    snapshot = tmp_path / 'snapshot'
    snapshot.mkdir()
    pl.DataFrame({'source_release_id': ['r', 'r'], 'source_row_id': ['01', '1'],
                  'location_key': ['a', 'b'], 'input_status': ['queued', 'queued']}).write_parquet(snapshot / 'links.parquet')
    pl.DataFrame({'location_key': ['a', 'b'], 'method': ['address', 'parcel'],
                  'status': ['matched', 'parcel_center'], 'wkid': [4326, 4326],
                  'longitude': [121.234567, 121.3], 'latitude': [25.123456, 25.2],
                  }).write_parquet(snapshot / 'geocodes.parquet')
    refresh(snapshot)
    return main, snapshot


def refresh(snapshot):
    (snapshot / 'manifest.json').write_text(json.dumps({name: digest(snapshot / name) for name in FILES}))


def test_cohort_coverage_and_empty_quarters(tmp_path):
    main, snapshot = fixture(tmp_path)
    result = summarize(main, snapshot, 'r')
    assert result['valid_price_geocode_coverage'] == {'matched_address': 1, 'eligible': 3, 'ratio': 1/3, 'in_scope_before_price_filter': 5}
    assert result['quarters'][3] == {'quarter': 4, 'n': 1, 'median': 100}
    assert result['quarters'][0] == {'quarter': 1, 'n': 0, 'median': None}
    assert result['quality'] == {'invalid_date_candidates': 1, 'invalid_price_2022': 2}
    geo = pl.read_parquet(snapshot / 'geocodes.parquet').with_columns(pl.lit('address').alias('method'), pl.lit('matched').alias('status'))
    geo.write_parquet(snapshot / 'geocodes.parquet')
    refresh(snapshot)
    result = summarize(main, snapshot, 'r')
    assert result['quarters'][3] == {'quarter': 4, 'n': 2, 'median': 150}


def test_slice_has_exactly_one_point_and_rejects_swapped_axes(tmp_path):
    main, snapshot = fixture(tmp_path)
    summary, points = load_slice(main, snapshot, 'r')
    assert summary == summarize(main, snapshot, 'r')
    assert points == [(121.234567, 25.123456)]
    path = snapshot / 'geocodes.parquet'
    pl.read_parquet(path).with_columns(
        pl.col('longitude').alias('latitude'), pl.col('latitude').alias('longitude'),
    ).write_parquet(path)
    refresh(snapshot)
    with pytest.raises(ValueError, match='Invalid matched coordinate'):
        load_slice(main, snapshot, 'r')


def test_duplicate_keys_and_hash_mismatch_fail(tmp_path):
    main, snapshot = fixture(tmp_path)
    links = pl.read_parquet(snapshot / 'links.parquet')
    pl.concat([links, links.head(1)]).write_parquet(snapshot / 'links.parquet')
    with pytest.raises(ValueError, match='hashes'):
        summarize(main, snapshot, 'r')
    refresh(snapshot)
    with pytest.raises(ValueError, match='Duplicate keys'):
        summarize(main, snapshot, 'r')


def test_duplicate_transaction_and_geocode_keys(tmp_path):
    main, snapshot = fixture(tmp_path)
    rows = pl.read_parquet(main)
    pl.concat([rows, rows.head(1)]).write_parquet(main)
    with pytest.raises(ValueError, match='Duplicate keys in staged'):
        summarize(main, snapshot, 'r')
    rows.write_parquet(main)
    geo = pl.read_parquet(snapshot / 'geocodes.parquet')
    pl.concat([geo, geo.head(1)]).write_parquet(snapshot / 'geocodes.parquet')
    refresh(snapshot)
    with pytest.raises(ValueError, match='Duplicate keys in geo'):
        summarize(main, snapshot, 'r')


def test_pin_immutable_private_snapshot(tmp_path, monkeypatch):
    db = sqlite3.connect(':memory:')
    db.execute('CREATE TABLE locations (location_key TEXT, method TEXT, status TEXT, longitude REAL, latitude REAL, checked_epoch REAL)')
    db.execute('CREATE TABLE source_links (source_release_id TEXT, source_row_id TEXT, location_key TEXT, input_status TEXT)')
    db.execute("INSERT INTO locations VALUES ('a', 'address', 'matched', 121, 25, 1)")
    db.execute("INSERT INTO source_links VALUES ('r', '01', 'a', 'queued')")
    db.execute("INSERT INTO locations VALUES ('b', 'address', 'matched', 121, 25, 1)")
    db.execute("INSERT INTO source_links VALUES ('other', '02', 'b', 'queued')")

    @contextmanager
    def fake_snapshot(_):
        yield db
    monkeypatch.setattr('scripts.p0a_data.read_snapshot', fake_snapshot)
    path = tmp_path / 'pinned'
    pin(tmp_path / 'state', path, 'r')
    assert pl.read_parquet(path / 'links.parquet')['source_release_id'].to_list() == ['r']
    assert pl.read_parquet(path / 'geocodes.parquet')['location_key'].to_list() == ['a']
    assert path.stat().st_mode & 0o077 == 0
    assert all((path / name).stat().st_mode & 0o077 == 0 for name in [*FILES, 'manifest.json'])
    assert json.loads((path / 'manifest.json').read_text()) == {name: digest(path / name) for name in FILES}
    with pytest.raises(FileExistsError):
        pin(tmp_path / 'state', path, 'r')
    db.close()








def row_orders(n):
    # identity and reversal are the boundary orders; the rest are random
    return st.one_of(st.just(list(range(n))), st.just(list(range(n))[::-1]), st.permutations(list(range(n))))


@settings(deadline=None, max_examples=20)
@given(st.data())
def test_row_order_never_changes_the_summary(data):
    with tempfile.TemporaryDirectory() as tmp:
        main, snapshot = fixture(Path(tmp))
        expected = summarize(main, snapshot, 'r')
        rows = pl.read_parquet(main)
        geo_path = snapshot / 'geocodes.parquet'
        geo = pl.read_parquet(geo_path)
        main_order = data.draw(row_orders(rows.height))
        geo_order = data.draw(row_orders(geo.height))
        pl.concat([rows.slice(i, 1) for i in main_order]).write_parquet(main)
        pl.concat([geo.slice(i, 1) for i in geo_order]).write_parquet(geo_path)
        refresh(snapshot)
        actual = summarize(main, snapshot, 'r')
    # The file hashes in the result describe the rewritten bytes, so they differ by design.
    file_hashes = {'main_sha256', 'geocode_snapshot'}
    assert {k: v for k, v in actual.items() if k not in file_hashes} == \
        {k: v for k, v in expected.items() if k not in file_hashes}


@settings(deadline=None, max_examples=20)
@given(st.data())
def test_any_duplicate_key_is_refused(data):
    with tempfile.TemporaryDirectory() as tmp:
        main, snapshot = fixture(Path(tmp))
        table = data.draw(st.sampled_from(['main', 'geo']))
        path = main if table == 'main' else snapshot / 'geocodes.parquet'
        rows = pl.read_parquet(path)
        index = data.draw(st.one_of(st.sampled_from([0, rows.height - 1]), st.integers(0, rows.height - 1)))
        pl.concat([rows, rows.slice(index, 1)]).write_parquet(path)
        refresh(snapshot)
        with pytest.raises(ValueError, match='Duplicate keys'):
            summarize(main, snapshot, 'r')
