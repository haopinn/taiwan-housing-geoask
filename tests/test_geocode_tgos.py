"""地址與定位｜TGOS 試點只採完全比對的座標；預設試跑不連網，正式查詢有間隔並沿用已查過的結果，被限流就停。"""
from __future__ import annotations

import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs
from xml.sax.saxutils import escape

from scripts import geocode_tgos as geo


def body(rows: list[dict], *, match: str = "完全比對", crs: str = geo.CRS) -> bytes:
    return json.dumps({
        "Info": [{"OutTotal": str(len(rows)), "OutMatchType": match, "InSRS": crs}], "AddressList": rows,
    }, ensure_ascii=False).encode()


class TgosPilotTests(unittest.TestCase):
    def test_exact_match_crs_and_aspnet_wrapper(self):
        payload = body([{"X": 300000, "Y": 2700000}])
        wrapper = f'<string xmlns="http://tempuri.org/">{escape(payload.decode())}</string>'
        self.assertEqual(geo.parse_response(wrapper.encode()), ("exact", 300000.0, 2700000.0))
        self.assertEqual(geo.parse_response(body([], match="找不到")), ("no_match", None, None))
        self.assertEqual(geo.parse_response(body([{"X": 1, "Y": 2}], match="模糊比對")), ("review", None, None))
        self.assertEqual(geo.parse_response(body([{}, {}])), ("review", None, None))
        for invalid in (
            body([{"X": 1, "Y": 2}], crs="EPSG:4326"), body([{"X": "NaN", "Y": 2}]),
            body([], match="未授權"), b"<html/>"
        ):
            with self.subTest(invalid=invalid), self.assertRaises(geo.PilotError):
                geo.parse_response(invalid)

    def test_post_sends_only_address_and_api_parameters(self):
        opener = Mock(return_value=io.BytesIO(body([{"X": 300000, "Y": 2700000}])))
        self.assertEqual(geo.lookup("測試門牌1號", "app", "key", opener)[0], "exact")
        request, = opener.call_args.args
        self.assertEqual(request.full_url, geo.ENDPOINT)
        self.assertEqual(request.get_method(), "POST")
        params = parse_qs(request.data.decode())
        self.assertEqual(params["oAddress"], ["測試門牌1號"])
        self.assertEqual(params["oIsOnlyFullMatch"], ["true"])
        self.assertEqual(params["oSRS"], [geo.CRS])

    def test_dry_run_deduplicates_without_network_or_database(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.csv"
            db = Path(temp) / "cache.sqlite3"
            path.write_text("address,price\n測試路１號,123\n測試路 1號,456\n", encoding="utf-8")
            with patch.object(geo, "build_opener") as opener, redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(geo.main(["--input", str(path), "--db", str(db)]), 0)
            opener.assert_not_called()
            self.assertFalse(db.exists())
            self.assertIn("unique normalized addresses: 1", stdout.getvalue())
            self.assertNotIn("測試路", stdout.getvalue())

    def test_rate_limit_and_cache_resume(self):
        now = 100.0
        calls = []
        def sleep(seconds):
            nonlocal now
            now += seconds
        def query(address):
            calls.append((address, now))
            return ("no_match", None, None) if address == "B" else ("exact", 300000.0, 2700000.0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cache.sqlite3"
            queue = {geo.address_key(a): a for a in "ABC"}
            for limit, expected in [(1, {"requests": 1, "exact": 1}),
                                    (2, {"cached": 1, "requests": 2, "no_match": 1, "exact": 1}),
                                    (3, {"cached": 3})]:
                with closing(sqlite3.connect(path)) as db:
                    geo.initialize(db)
                    self.assertEqual(geo.execute_queue(db, queue, query, limit, 3,
                                                        clock=lambda: now, sleep=sleep), expected)
            self.assertEqual(calls, [("A", 100.0), ("B", 103.0), ("C", 106.0)])

    def test_http_retry_after_stops_without_cache_poisoning(self):
        opener = Mock(side_effect=HTTPError(geo.ENDPOINT, 429, "rate limit", {"Retry-After": "120"}, None))
        query = Mock(side_effect=lambda address: geo.lookup(address, "app", "key", opener))
        queue = {geo.address_key("A"): "A", geo.address_key("B"): "B"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cache.sqlite3"
            with closing(sqlite3.connect(path)) as db:
                geo.initialize(db)
                with self.assertRaisesRegex(geo.PilotError, "HTTP 429"):
                    geo.execute_queue(db, queue, query, 50, 3, clock=lambda: 100.0)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM geocodes").fetchone()[0], 0)
                self.assertEqual(db.execute("SELECT retry_at FROM request_gate").fetchone()[0], 220)
            with closing(sqlite3.connect(path)) as db, self.assertRaisesRegex(geo.PilotError, "cooldown"):
                geo.execute_queue(db, queue, query, 50, 3, clock=lambda: 219.0)
        opener.assert_called_once()

    def test_execute_requires_credentials_without_opening_network(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.csv"
            path.write_text("address\n測試路1號\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True), patch.object(geo, "build_opener") as opener:
                with redirect_stdout(io.StringIO()), patch("sys.stderr", new_callable=io.StringIO) as stderr:
                    self.assertEqual(geo.main(["--input", str(path), "--execute"]), 1)
            opener.assert_not_called()
            self.assertIn("TGOS_APP_ID", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
