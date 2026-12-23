"""地址與定位｜地號要與回傳的段名、母子號相符才給中心點與多邊形；限流、連續出錯或憑證失效就停下，憑證不會跟著轉址送出。"""
import contextlib
import io
import json
import math
import os
import sqlite3
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from email.utils import format_datetime
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from ssl import CERT_REQUIRED, PROTOCOL_TLS_CLIENT, SSLContext, SSLCertVerificationError, VERIFY_X509_PARTIAL_CHAIN
from unittest.mock import patch
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPSHandler, build_opener

from hypothesis import given, strategies as st

from scripts import geocode_moa_parcels as moa
from scripts import moa_http_transport as http


ADDRESS = "測試市樣本區虛構段一小段2號"
CENTER = (121.25, 24.25)
RING = [CENTER, (121.26, 24.25), (121.25, 24.26), CENTER]


def payload(address=ADDRESS):
    return {
        "Status": True, "ExceptionMessage": "", "ReturnDescription": "回傳查詢地籍",
        "ReturnResult": [{
            "ReturnLandAddress": moa.parcel_id(address) + "地號", "ReturnLandVersion": "",
            "ReturnCenterX": str(CENTER[0]), "ReturnCenterY": str(CENTER[1]),
            "ReturnPolygon": json.dumps({"rings": [RING]}),
        }],
    }


def mock_fetch(_fields):
    return http.HttpReply(200, json.dumps(payload()).encode())


class ParseTests(unittest.TestCase):
    def test_match_center_and_polygon(self):
        result = moa.lookup_parcel(ADDRESS, mock_fetch)
        self.assertEqual(result[:3], ("matched", *CENTER))
        self.assertEqual(json.loads(result[3])["rings"][0], [list(point) for point in RING])

    def test_parcel_response_comparison_ignores_only_number_padding(self):
        section = ADDRESS.removesuffix("2號")
        for requested, returned, expected in (
            ("0002-0000", "2", "matched"),
            ("0002-0000", "2-0", "matched"),
            ("0002-0003", "2-3", "matched"),
            ("0002-0003", "2", "review"),
            ("0002-0000", "2-3", "review"),
            ("0002-0000", "3", "review"),
            ("0002-0000", "別小段2", "review"),
        ):
            with self.subTest(requested=requested, returned=returned):
                raw = json.dumps(payload(f"{section}{returned}地號")).encode()
                result = moa.parse_result(raw, f"{section}{requested}號")
                if expected == "matched":
                    self.assertEqual(result[:3], (expected, *CENTER))
                    self.assertEqual(json.loads(result[3])["rings"], [[list(point) for point in RING]])
                else:
                    self.assertEqual(result, (expected, None, None, None))

    def test_mismatch_and_ambiguous_have_no_coordinates(self):
        for rows in ([], payload("測試市樣本區別段2號")["ReturnResult"], payload()["ReturnResult"] * 2):
            with self.subTest(rows=len(rows)):
                self.assertEqual(moa.parse_result(json.dumps(payload() | {"ReturnResult": rows}).encode(), ADDRESS),
                                 ("review", None, None, None))

    def test_contract_change_fails_closed(self):
        for body in (b"not JSON", b'{"Status":"false"}', b"{}", b" " * (moa.MAX_BODY + 1)):
            with self.assertRaises(moa.SourceError) as raised:
                moa.parse_result(body, ADDRESS)
            self.assertNotIsInstance(raised.exception, moa.ParcelReview)

    def test_unexpected_description_requires_a_success_shaped_parcel_response(self):
        unexpected = payload() | {"ReturnDescription": "unknown"}
        for count in (0, 1, 4):
            with self.subTest(count=count), self.assertRaisesRegex(moa.ParcelReview, f"candidates={count}"):
                body = unexpected | {"ReturnResult": unexpected["ReturnResult"] * count}
                moa.parse_result(json.dumps(body).encode(), ADDRESS)
        for changed in ({"ExceptionMessage": "error"}, {"ReturnResult": [None]}, {"ReturnResult": {}},
                        {"ReturnResult": unexpected["ReturnResult"] + [False]}):
            with self.subTest(changed=changed), self.assertRaises(moa.SourceError) as raised:
                moa.parse_result(json.dumps(unexpected | changed).encode(), ADDRESS)
            self.assertNotIsInstance(raised.exception, moa.ParcelReview)
        with self.assertRaises(moa.SourceError) as raised:
            moa.parse_result(json.dumps(unexpected | {"error": {"code": 498}}).encode(), ADDRESS)
        self.assertTrue(raised.exception.blocked)
        self.assertNotIsInstance(raised.exception, moa.ParcelReview)

    def test_well_formed_provider_rejection_is_parcel_specific(self):
        rejection = {"Status": False, "ExceptionMessage": "parcel unavailable",
                     "ReturnDescription": "查詢失敗"}
        for body in (rejection, {"Status": False},
                     {"Status": False, "ExceptionMessage": "", "ReturnDescription": "查詢失敗"}):
            with self.subTest(body=body), self.assertRaises(moa.ParcelRejected):
                moa.parse_result(json.dumps(body).encode(), ADDRESS)
        with self.assertRaises(moa.SourceError) as error:
            moa.parse_result(b'{"Status":"false"}', ADDRESS)
        self.assertNotIsInstance(error.exception, moa.ParcelRejected)
        for geometry in ({"rings": [RING], "spatialReference": {"wkid": 3826}},
                         {"rings": [RING[:-1]]}, {"rings": [RING[:3] + [(220000, 2500000)]]}):
            data = payload()
            data["ReturnResult"][0]["ReturnPolygon"] = json.dumps(geometry)
            with self.assertRaises(moa.SourceError):
                moa.parse_result(json.dumps(data).encode(), ADDRESS)

    def test_status_and_arcgis_error_classification(self):
        cases = ((200, "499", "credential required", True, False),
                 (400, 498, "credential invalid", True, False),
                 (429, None, "unavailable or throttled", False, True),
                 (200, 503, "unavailable or throttled", False, True),
                 (403, 400, "access refused", True, False),
                 (200, 500, "request failed", False, False),
                 (302, None, "request failed", False, False))
        for status, code, message, blocked, throttled in cases:
            with self.subTest(status=status, code=code):
                body = b"<html>gateway</html>" if code is None else json.dumps({"error": {"code": code}}).encode()
                with self.assertRaisesRegex(moa.SourceError, message) as error:
                    moa.parse_result(body, ADDRESS, status=status, retry_after="30")
                self.assertEqual(error.exception.blocked, blocked)
                self.assertEqual(error.exception.throttled, throttled)
                self.assertIn(f"HTTP {status}", str(error.exception))
                if code is not None:
                    self.assertIn(f"ArcGIS {code}", str(error.exception))
                if throttled:
                    self.assertEqual(error.exception.retry_after, "30")

    def test_retryability_distinguishes_transient_and_terminal_provider_errors(self):
        for status, code, retryable, blocked in ((408, None, True, False), (429, None, True, False),
                                                  (503, None, True, False), (200, 500, True, False),
                                                  (404, None, False, False), (200, 498, False, True)):
            with self.subTest(status=status, code=code):
                error = moa.response_error(status, arcgis_code=code)
                self.assertEqual((error.retryable, error.blocked), (retryable, blocked))

    @patch.object(http, "build_opener")
    @patch.object(http, "create_default_context")
    def test_official_endpoint_request_matches_reference(self, create_context, opener):
        context = SSLContext(PROTOCOL_TLS_CLIENT)
        context.verify_flags |= VERIFY_X509_PARTIAL_CHAIN
        create_context.return_value = context
        opened = opener.return_value.open
        response = opened.return_value.__enter__.return_value
        response.status = 200
        response.read.return_value = json.dumps(payload()).encode()
        transport = http.ArcGISHttp("fixture-only+&%", timeout=10)

        self.assertEqual(moa.lookup_parcel(ADDRESS, transport.fetch, land_version="112Dec")[:3], ("matched", *CENTER))
        create_context.assert_called_once_with(cafile=http.MOA_CA_BUNDLE)
        self.assertIs(opener.call_args.args[1]._context, context)
        self.assertEqual(context.verify_mode, CERT_REQUIRED)
        self.assertTrue(context.check_hostname)
        self.assertFalse(context.verify_flags & VERIFY_X509_PARTIAL_CHAIN)
        request, = opened.call_args.args
        self.assertEqual(opened.call_args.kwargs, {"timeout": 10})
        self.assertEqual((request.get_method(), request.host), ("GET", "coagis.colife.org.tw"))
        base, query = request.full_url.split("?", 1)
        self.assertEqual(base, http.ENDPOINT)
        self.assertEqual(request.get_header("Origin"), "https://map.moa.gov.tw")
        self.assertEqual(request.get_header("Referer"), "https://map.moa.gov.tw/")
        self.assertEqual(parse_qs(query), {
            "token": ["fixture-only+&%"], "LandAddress": [ADDRESS], "LandVersion": ["112Dec"],
            "CodeVersion": ["112Dec"], "SpatialRefZone": ["本島"], "SpatialRefOutput": ["4326"], "f": ["json"],
        })

    @patch.object(http, "create_default_context", side_effect=FileNotFoundError)
    def test_missing_official_ca_bundle_fails_closed(self, create_context):
        with self.assertRaisesRegex(http.HttpFailure, "Could not load the MOA CA bundle"):
            http.ArcGISHttp("fixture-only")
        http.ArcGISHttp("fixture-only", endpoint="https://example.test/lookup")
        create_context.assert_called_once_with(cafile=http.MOA_CA_BUNDLE)

    @patch.object(http, "build_opener")
    def test_tls_verification_failure_is_not_retried(self, opener):
        transport = http.ArcGISHttp("fixture-only", endpoint="https://example.test/lookup")
        for reason, label, retryable in (
            (SSLCertVerificationError("fixture-only"), "TLS certificate verification failed", False),
            (TimeoutError("fixture-only"), "HTTP request failed or timed out", True),
        ):
            with self.subTest(retryable=retryable):
                opener.return_value.open.side_effect = URLError(reason)
                with self.assertRaisesRegex(moa.SourceError, label) as error:
                    moa.lookup_parcel(ADDRESS, transport.fetch)
                self.assertEqual(error.exception.retryable, retryable)
                self.assertNotIn("fixture-only", str(error.exception))

    def test_rejects_unsafe_endpoint_and_bad_timeout(self):
        for endpoint in ("http://example.test/lookup", "https://example.test", "https://example.test:bad/lookup",
                         "https://user:fixture-secret@example.test/lookup", "https://example.test/lookup?token=fixture-secret",
                         "https://example.test/lookup#fixture-secret"):
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(http.HttpFailure, "HTTPS URL") as error:
                http.ArcGISHttp("fixture-only", endpoint=endpoint)
            self.assertNotIn("fixture-secret", str(error.exception))
        for timeout in (0, -1, float("inf"), float("nan")):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(http.HttpFailure, "timeout"):
                http.ArcGISHttp("fixture-only", timeout=timeout)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "pilot.sqlite3"
        self.now = 1000.0
        self.calls = []
        self.queue = {"key1": ADDRESS, "key2": "測試市樣本區虛構段一小段3號"}

    def lookup(self, address):
        self.calls.append((address, self.now))
        return "matched", *CENTER, "{}"

    def sleep(self, seconds):
        self.now += seconds

    def run_queue(self, db, lookup=None, *, limit=10):
        return moa.execute_queue(db, self.queue, lookup or self.lookup, limit=limit, interval=3,
                                 clock=lambda: self.now, monotonic=lambda: self.now, sleep=self.sleep, cooldown=60)

    def test_cap_resume_spacing_persists_and_single_worker(self):
        with moa.open_cache(self.path) as db:
            self.assertEqual(self.run_queue(db, limit=1)["matched"], 1)
            with self.assertRaisesRegex(moa.PilotError, "Another worker"), moa.open_cache(self.path):
                self.fail("Lock was not exclusive")
        with moa.open_cache(self.path) as db:
            counts = self.run_queue(db)
            self.assertEqual((counts["matched"], counts["cached"]), (1, 1))
            self.assertEqual(self.run_queue(db)["attempts"], 0)
        self.assertEqual([t for _, t in self.calls], [1000.0, 1003.0])
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        self.assertNotIn(ADDRESS.encode(), self.path.read_bytes())

    def test_single_parcel_rejection_is_checkpointed_and_queue_continues(self):
        attempts = []

        def reject_first(address):
            attempts.append(address)
            if address == ADDRESS:
                raise moa.ParcelRejected("MOA rejected this parcel lookup")
            return "matched", *CENTER, "{}"

        with moa.open_cache(self.path) as db:
            counts = self.run_queue(db, reject_first)
            rows = db.execute("SELECT parcel_key, status, x, y, arcgis_polygon FROM parcels ORDER BY rowid").fetchall()
        self.assertEqual((counts["rejected"], counts["matched"], counts["attempts"]), (1, 1, 2))
        self.assertEqual([(row[1], row[2:]) for row in rows],
                         [("rejected", (None, None, None)), ("matched", (*CENTER, "{}"))])
        self.assertEqual(attempts, list(self.queue.values()))

    def test_unknown_description_checkpoints_review_and_next_parcel_succeeds(self):
        def fetch(fields):
            address = fields["LandAddress"]
            self.calls.append((address, self.now))
            data = payload(address)
            if address == ADDRESS:
                data["ReturnDescription"] = "unverified description"
            return http.HttpReply(200, json.dumps(data).encode())

        def lookup(address):
            return moa.lookup_parcel(address, fetch)

        with moa.open_cache(self.path) as db, self.assertLogs(moa.LOGGER, level="WARNING"):
            with db:
                db.execute("UPDATE gate SET failures=4")
            counts = self.run_queue(db, lookup)
            self.assertEqual((counts["review"], counts["matched"]), (1, 1))
        with moa.open_cache(self.path) as db:
            self.assertEqual(self.run_queue(db, lookup)["attempts"], 0)
            self.assertEqual(db.execute("SELECT status,x,y,arcgis_polygon FROM parcels WHERE parcel_key='key1'").fetchone(),
                             ("review", None, None, None))
        self.assertEqual(self.calls, [(ADDRESS, 1000), (self.queue["key2"], 1003)])

    def test_repeated_parcel_rejections_cool_down_then_resume(self):
        third = "測試市樣本區虛構段一小段4號"
        queue = {"key1": ADDRESS, "key2": "測試市樣本區虛構段一小段3號", "key3": third}

        def reject_until_third(address):
            if address != third:
                raise moa.ParcelRejected("MOA rejected this parcel lookup")
            return "matched", *CENTER, "{}"

        with moa.open_cache(self.path) as db:
            with self.assertRaisesRegex(moa.SourceError, "repeated parcel rejections") as error:
                moa.execute_queue(db, queue, reject_until_third, limit=3, interval=0, threshold=2, cooldown=60,
                                  clock=lambda: self.now, monotonic=lambda: self.now, sleep=self.sleep)
            self.assertTrue(error.exception.retryable)
            self.assertEqual(db.execute("SELECT status FROM parcels ORDER BY rowid").fetchall(),
                             [("rejected",), ("rejected",)])
            with self.assertRaisesRegex(moa.CircuitOpen, "circuit is open") as circuit:
                moa.execute_queue(db, queue, reject_until_third, limit=3, interval=0, threshold=2, cooldown=60,
                                  clock=lambda: self.now, monotonic=lambda: self.now, sleep=self.sleep)
            self.assertEqual(circuit.exception.retry_at, self.now + 60)
            self.now += 60
            counts = moa.execute_queue(db, queue, reject_until_third, limit=3, interval=0, threshold=2, cooldown=60,
                                       clock=lambda: self.now, monotonic=lambda: self.now, sleep=self.sleep)
        self.assertEqual((counts["cached"], counts["matched"], counts["rejected"]), (2, 1, 0))

    def test_throttle_honors_retry_after_across_runs(self):
        def throttle(_):
            raise moa.response_error(429, "90")

        with moa.open_cache(self.path) as db:
            with self.assertRaises(moa.SourceError):
                self.run_queue(db, throttle)
            self.assertEqual(db.execute("SELECT count(*) FROM parcels").fetchone()[0], 0)
        self.now = 1089
        with moa.open_cache(self.path) as db:
            with self.assertRaisesRegex(moa.PilotError, "circuit is open"):
                self.run_queue(db)
            self.assertEqual(self.calls, [])
            self.now = 1090
            self.assertEqual(self.run_queue(db, limit=1)["matched"], 1)
        self.assertEqual(moa.retry_at(1000, "Thu, 01 Jan 1970 00:20:00 GMT", 60), 1200)
        self.assertEqual(moa.retry_at(1000, "bad header", 60), 1060)

    def test_consecutive_errors_then_access_refusal(self):
        def fail(_):
            raise moa.SourceError("test failure")

        def block(_):
            raise moa.response_error(498)

        with moa.open_cache(self.path) as db:
            for _ in range(2):
                with self.assertRaisesRegex(moa.SourceError, "test failure"):
                    self.run_queue(db, fail)
            with self.assertRaisesRegex(moa.PilotError, "circuit is open"):
                self.run_queue(db)
            self.now += 60
            with self.assertRaisesRegex(moa.SourceError, "credential invalid"):
                self.run_queue(db, block)
        self.now += 9e6
        with moa.open_cache(self.path) as db, self.assertRaisesRegex(moa.PilotError, "circuit is open"):
            self.run_queue(db)

    def test_interruption_marks_unknown_then_cools_down(self):
        def interrupt(_):
            raise KeyboardInterrupt

        with moa.open_cache(self.path) as db:
            with self.assertRaises(KeyboardInterrupt):
                self.run_queue(db, interrupt)
        with moa.open_cache(self.path) as db:
            with self.assertRaisesRegex(moa.PilotError, "interrupted"):
                self.run_queue(db)
            with self.assertRaisesRegex(moa.PilotError, "circuit is open"):
                self.run_queue(db)
        self.assertEqual(self.calls, [])

    def test_supervised_worker_retries_transient_error_and_checkpoints_success(self):
        calls, sleeps = [], []

        def lookup(address):
            calls.append(address)
            if len(calls) == 1:
                raise moa.SourceError("temporary failure", retryable=True)
            return "matched", *CENTER, json.dumps({"rings": [[list(point) for point in RING]]})

        counts = moa.run_queue_worker(self.path, {"queue-key": ADDRESS}, lookup, limit=1, interval=0,
                                      concurrency=1, threshold=1, cooldown=0, supervise=True,
                                      clock=lambda: self.now, sleep=sleeps.append)
        self.assertEqual(calls, [ADDRESS, ADDRESS])
        self.assertEqual(sleeps, [1.0])
        self.assertEqual(counts["matched"], 1)
        with moa.open_cache(self.path) as db:
            self.assertEqual(db.execute("SELECT status FROM parcels").fetchone()[0], "matched")

    def test_supervised_worker_waits_after_shutdown_in_flight_marker(self):
        with moa.open_cache(self.path) as db, db:
            db.execute("UPDATE gate SET in_flight=1 WHERE singleton=1")
        sleeps = []

        def resume_sleep(delay):
            sleeps.append(delay)
            self.now += delay

        counts = moa.run_queue_worker(self.path, {"queue-key": ADDRESS},
                                      lambda _: ("matched", *CENTER, json.dumps({"rings": [RING]})),
                                      limit=1, interval=0, concurrency=1, threshold=2, cooldown=60,
                                      supervise=True, clock=lambda: self.now, sleep=resume_sleep)
        self.assertEqual(sleeps, [60.0])
        self.assertEqual(counts["matched"], 1)

    def test_supervised_worker_does_not_retry_terminal_error(self):
        calls = []

        def blocked(_):
            calls.append(True)
            raise moa.SourceError("credential required", blocked=True)

        with self.assertRaisesRegex(moa.SourceError, "credential required"):
            moa.run_queue_worker(self.path, {"queue-key": ADDRESS}, blocked, limit=1, interval=0,
                                 concurrency=1, threshold=1, cooldown=0, supervise=True,
                                 clock=lambda: self.now, sleep=lambda _: self.fail("terminal error retried"))
        self.assertEqual(calls, [True])

    def test_private_file_permissions(self):
        self.path.touch(mode=0o644)
        os.chmod(self.path, 0o644)
        with self.assertRaisesRegex(moa.PilotError, "private"), moa.open_cache(self.path):
            self.fail("Non-private SQLite file accepted")

    def test_csv_dedupe_and_dry_run_does_not_create_cache(self):
        csv_path = self.path.with_suffix(".csv")
        csv_path.write_text(f"parcel_address,ignored\n{ADDRESS},discarded\n測試市樣本區虛構段一小段 ２ 地號,also discarded\n")
        rows, queue = moa.read_queue(csv_path)
        self.assertEqual((rows, list(queue.values())), (2, [ADDRESS]))
        with patch.object(moa, "CACHE_PATH", self.path), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(moa.main(["--input", str(csv_path)]), 0)
        self.assertIn("unique parcels: 1", out.getvalue())
        self.assertNotIn(ADDRESS, out.getvalue())
        self.assertFalse(self.path.exists())
        with (patch.object(moa, "ROOT", self.path.parent), patch.object(moa, "CACHE_PATH", self.path),
              patch.dict(os.environ, {"MOA_API_TOKEN": ""}),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            self.assertEqual(moa.main(["--input", str(csv_path), "--execute"]), 1)
        self.assertFalse(self.path.exists())


class HttpIntegrationTests(unittest.TestCase):
    TOKEN = "fixture-only+&%.not-a-real-token"

    def setUp(self):
        self.requests = []
        self.timeouts = []
        self.respond = lambda params: (200, {}, payload(params["LandAddress"][0]))
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                url = urlsplit(self.path)
                params = parse_qs(url.query)
                fixture.requests.append((url.path, params, self.headers))
                status, headers, body = fixture.respond(params)
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                if body is not None:
                    self.wfile.write(json.dumps(body).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        self.base = f"https://127.0.0.1:{server.server_port}"
        self.endpoint = self.base + "/lookup"

        class LoopbackHandler(HTTPSHandler):
            def https_open(self, req):
                if urlsplit(req.full_url).netloc != urlsplit(fixture.base).netloc:
                    raise AssertionError("Test attempted a non-loopback request")
                fixture.timeouts.append(req.timeout)
                # Run real local HTTP without introducing a test CA or a production TLS override.
                return self.do_open(HTTPConnection, req)

        self.enterContext(patch.object(http, "build_opener", lambda *handlers: build_opener(*handlers, LoopbackHandler())))
        self.enterContext(patch.dict(os.environ, {"no_proxy": "127.0.0.1"}))

        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.csv = self.root / "input.csv"
        self.csv.write_text(f"parcel_address\n{ADDRESS}\n", encoding="utf-8")
        (self.root / ".env").write_text(f"MOA_API_TOKEN={self.TOKEN}\nMOA_API_ENDPOINT={self.endpoint}\n"
                                        "MOA_API_TIMEOUT=9\nMOA_REQUEST_INTERVAL=0\n", encoding="utf-8")
        self.enterContext(patch.object(moa, "ROOT", self.root))
        self.enterContext(patch.object(moa, "CACHE_PATH", self.root / "cache.sqlite3"))
        self.db = moa.cache_path(self.endpoint)
        for name in tuple(os.environ):
            if name.startswith("MOA_"):
                os.environ.pop(name)

    def cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            status = moa.main(["--input", str(self.csv), "--execute", *args])
        self.stderr = err.getvalue()
        for text in (out.getvalue(), err.getvalue()):
            self.assertNotIn(self.TOKEN, text)
            self.assertNotIn(ADDRESS, text)
        return status

    def test_dotenv_query_encoding_and_checkpoint(self):
        self.assertEqual(self.cli("--batch-size", "20"), 0)
        self.assertEqual(self.cli(), 0)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.timeouts, [9])
        path, params, headers = self.requests[0]
        self.assertEqual(path, "/lookup")
        self.assertEqual(params, {
            "token": [self.TOKEN], "LandAddress": [ADDRESS], "LandVersion": [moa.VERSION],
            "CodeVersion": [moa.VERSION], "SpatialRefZone": ["本島"], "SpatialRefOutput": ["4326"], "f": ["json"],
        })
        for key in ("Cookie", "Origin", "Referer", "Authorization"):
            self.assertNotIn(key, headers)
        self.assertNotIn(self.TOKEN.encode(), self.db.read_bytes())
        with moa.open_cache(self.db) as db:
            self.assertEqual(db.execute("SELECT status, x, y FROM parcels").fetchone(), ("matched", *CENTER))

    def test_single_parcel_geometry_uses_dotenv_without_creating_cache(self):
        with patch.dict(os.environ, {"MOA_API_TOKEN": "not-the-dotenv-token"}):
            result = moa.get_land_serial_no_geometry("測試市樣本區虛構段一小段 ０００２-００００ 地號", "112Dec")
        self.assertEqual(result, {"wkid": 4326, "center": list(CENTER),
                                  "geometry": {"rings": [[list(point) for point in RING]]},
                                  "return_land_address": moa.parcel_id(ADDRESS) + "地號", "return_14_sec_no": None})
        self.assertEqual(len(self.requests), 1)
        path, params, _ = self.requests[0]
        self.assertEqual(path, "/lookup")
        self.assertEqual(params["token"], [self.TOKEN])
        self.assertEqual(params["LandAddress"], [ADDRESS])
        self.assertEqual(params["LandVersion"], ["112Dec"])
        self.assertEqual(params["CodeVersion"], ["112Dec"])
        self.assertFalse(self.db.exists())

    def test_single_parcel_geometry_preserves_auth_error(self):
        self.respond = lambda _: (200, {}, {"error": {"code": 498}})
        with self.assertLogs(moa.LOGGER, "INFO") as log, self.assertRaisesRegex(moa.SourceError, "credential invalid"):
            moa.get_land_serial_no_geometry(ADDRESS)
        self.assertTrue(any("outcome=error elapsed_seconds=" in entry for entry in log.output))
        self.assertNotIn(self.TOKEN, repr(log.output))
        self.assertEqual(len(self.requests), 1)
        self.assertFalse(self.db.exists())

    def test_single_parcel_only_returns_none_for_explicit_empty_success(self):
        success = payload() | {"ReturnResult": []}
        self.respond = lambda _: (200, {}, success)
        with self.assertLogs(moa.LOGGER, "INFO") as log:
            self.assertIsNone(moa.get_land_serial_no_geometry(ADDRESS))
        self.assertTrue(any("outcome=no_match elapsed_seconds=" in entry for entry in log.output))
        failures = (success | {"Status": False}, success | {"ReturnDescription": "unknown"},
                    payload("測試市樣本區虛構段一小段3號"), payload() | {"ReturnResult": None}, "not an object")
        with self.assertLogs(moa.LOGGER, "WARNING"):
            for body in failures:
                self.respond = lambda _, value=body: (200, {}, value)
                with self.subTest(body=body), self.assertRaises(moa.SourceError):
                    moa.get_land_serial_no_geometry(ADDRESS)
        self.assertFalse(self.db.exists())

    def test_header_modes_leave_token_out_of_url(self):
        for mode, header in [("bearer", "Authorization"), ("esri", "X-Esri-Authorization")]:
            with self.subTest(mode=mode):
                transport = http.ArcGISHttp(self.TOKEN, mode, endpoint=self.endpoint)
                self.assertEqual(moa.lookup_parcel(ADDRESS, transport.fetch)[:3], ("matched", *CENTER))
                _, params, headers = self.requests[-1]
                self.assertNotIn("token", params)
                self.assertEqual(headers[header], "Bearer " + self.TOKEN)

    def test_credential_never_follows_redirect(self):
        self.respond = lambda _: (302, {"Location": self.base + "/redirected"}, None)
        self.assertEqual(self.cli(), 1)
        self.assertEqual([req[0] for req in self.requests], ["/lookup"])

    def test_arcgis_auth_error_stops_until_explicit_reset(self):
        for status, code, label in ((200, 499, "required"), (400, 498, "invalid"), (499, None, "required")):
            endpoint = f"{self.base}/error-{status}"
            with self.subTest(status=status, code=code):
                self.respond = lambda _: (status, {}, {"error": {"code": code, "message": self.TOKEN}})
                before = len(self.requests)
                self.assertEqual(self.cli("--endpoint", endpoint), 1)
                self.assertIn(f"credential {label}", self.stderr)
                self.assertEqual(self.cli("--endpoint", endpoint), 1)
                self.assertEqual(len(self.requests), before + 1)
                self.assertIn("circuit is open", self.stderr)
                self.respond = lambda _: (200, {}, payload())
                self.assertEqual(self.cli("--endpoint", endpoint, "--reset-auth-block"), 0)
                self.assertEqual(len(self.requests), before + 2)

    def test_cli_overrides_process_and_dotenv_without_sharing_endpoint_cache(self):
        self.assertEqual(self.cli(), 0)
        env = {"MOA_API_ENDPOINT": self.base + "/from-process", "MOA_API_TIMEOUT": "7"}
        with patch.dict(os.environ, env):
            self.assertEqual(self.cli(), 0)
            self.assertEqual(self.cli("--endpoint", self.base + "/from-cli", "--timeout", "0.75"), 0)
        self.assertEqual([req[0] for req in self.requests], ["/lookup", "/from-process", "/from-cli"])
        self.assertEqual(self.timeouts, [9, 7, 0.75])
        self.assertEqual(self.cli(), 0)
        self.assertEqual(len(self.requests), 3)

    def test_invalid_runtime_settings_do_not_make_a_request(self):
        for flag, value, error in (("--batch-size", "0", "MOA_BATCH_SIZE"),
                                   ("--concurrency", "1.5", "MOA_CONCURRENCY"),
                                   ("--interval", "NaN", "MOA_REQUEST_INTERVAL")):
            with self.subTest(flag=flag):
                self.assertEqual(self.cli(flag, value), 1)
                self.assertIn(error, self.stderr)
        self.assertFalse(self.requests)
        self.assertFalse(self.db.exists())

    def test_http_throttled_retry_after_survives_restart(self):
        self.respond = lambda _: (429, {"Retry-After": "30"}, None)
        self.assertEqual(self.cli("--cooldown", "0"), 1)
        self.assertEqual(self.cli("--cooldown", "0"), 1)
        self.assertEqual(len(self.requests), 1)

    def test_concurrency_is_bounded_and_drains_completed_requests_on_error(self):
        started = threading.Barrier(2, timeout=3)
        other = "測試市樣本區虛構段一小段3號"
        self.csv.write_text(f"parcel_address\n{ADDRESS}\n{other}\n測試市樣本區虛構段一小段4號\n",
                            encoding="utf-8")

        def respond(params):
            address = params["LandAddress"][0]
            started.wait()
            if address == ADDRESS:
                return 503, {"Retry-After": "30"}, None
            # First two overlap; the third must not start while the 503 is handled.
            # Waiting until the cooldown is committed makes the test deterministic.
            with contextlib.closing(sqlite3.connect(self.db, timeout=1)) as conn:
                tick = threading.Event()
                for _ in range(200):
                    if conn.execute("SELECT retry_at FROM gate").fetchone()[0] > 0:
                        return 200, {}, payload(address)
                    tick.wait(0.01)
            return 500, {}, None

        self.respond = respond
        with (self.root / ".env").open("a", encoding="utf-8") as env:
            env.write("MOA_BATCH_SIZE=3\nMOA_CONCURRENCY=2\n")
        self.assertEqual(self.cli(), 1)
        self.assertEqual(len(self.requests), 2)
        with moa.open_cache(self.db) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM parcels").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT in_flight FROM gate").fetchone()[0], 0)


class HistoryParquetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.parquet_root = self.root / "data/parquet/moi_lvr"
        self.db_path = self.root / "data/geocoding/moa-parcels.sqlite3"
        self.place = "示範市中區甲段"
        self.releases = (
            ("sha256-" + "a" * 64, "sales", [
                ("0007", self.place, "00120000", "land:1", "0"),
                ("0008", self.place, "00120000", "land:2", ""),
            ]),
            ("sha256-" + "b" * 64, "sales_history/season=115S1", [
                ("0007", self.place, "00120001", "land:1", "10"),
                ("0009", "", "00000000", "land:2", "0"),
                ("0009", self.place, "1200", "land:3", "0"),
            ]),
        )
        for release_id, folder, rows in self.releases:
            directory = self.parquet_root / folder / release_id
            directory.mkdir(parents=True)
            table_rows = [{"編號": number, "土地位置": place, "地號": parcel,
                           "source_release_id": release_id, "source_row_id": row_id,
                           "土地移轉面積平方公尺": area}
                          for number, place, parcel, row_id, area in rows]
            moa.pl.DataFrame(table_rows).write_parquet(directory / "land.parquet")
            main_rows = [{"編號": number, "鄉鎮市區": "中區", "source_area_description": "示範市",
                          "source_release_id": release_id} for number in dict.fromkeys(row[0] for row in rows)]
            moa.pl.DataFrame(main_rows).write_parquet(directory / "main.parquet")
            (directory / "manifest.json").write_text(json.dumps({
                "source_release_id": release_id,
                "tables": {"land": {"file": "land.parquet"}},
            }), encoding="utf-8")

    def test_history_queue_preserves_source_rows_and_parcel_identity(self):
        count, queue, links = moa.read_history_queue(self.parquet_root)
        self.assertEqual(count, 5)
        self.assertEqual(len(queue), 2)
        self.assertEqual(list(queue.values()), ["示範市中區" + self.place + "0012-0000號",
                                                "示範市中區" + self.place + "0012-0001號"])
        self.assertEqual([link["status"] for link in links],
                         ["pending", "pending", "pending", "invalid_input", "invalid_input"])
        self.assertEqual(links[0]["parcel_key"], links[1]["parcel_key"])
        self.assertNotEqual(links[0]["parcel_key"], links[2]["parcel_key"])
        self.assertEqual((links[0]["source_release_id"], links[2]["source_release_id"]),
                         (self.releases[0][0], self.releases[1][0]))

    def test_outputs_keep_unique_geocode_grain_and_all_source_links(self):
        count, queue, links = moa.read_history_queue(self.parquet_root)
        output = self.root / "data/geocoding/moa-history"
        with moa.open_cache(self.db_path) as db:
            first, second = queue
            db.executemany("INSERT INTO parcels VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
                (first, moa.VERSION, moa.WKID, "matched", 121.5, 25.0,
                 json.dumps({"rings": [[[121.49, 24.99], [121.51, 24.99], [121.51, 25.01],
                                         [121.49, 25.01], [121.49, 24.99]]]}), 1000.0),
                (second, moa.VERSION, moa.WKID, "no_match", None, None, None, 1000.0),
            ])
            moa.write_history_outputs(output, queue, links, db)
        geocodes = moa.pl.read_parquet(output / "moa_parcel_geocodes.parquet").sort("parcel_key")
        source_links = moa.pl.read_parquet(output / "land_parcel_links.parquet")
        self.assertEqual((geocodes.height, source_links.height), (2, count))
        matched = geocodes.filter(moa.pl.col("status") == "matched").row(0, named=True)
        self.assertEqual((matched["wkid"], matched["center_x"], matched["center_y"]), (4326, 121.5, 25.0))
        self.assertEqual(json.loads(matched["geometry_rings_json"])["rings"][0][0], [121.49, 24.99])
        self.assertEqual(geocodes.get_column("status").to_list().count("no_match"), 1)
        self.assertEqual(source_links.get_column("status").to_list().count("matched"), 2)
        self.assertEqual(source_links.get_column("status").to_list().count("invalid_input"), 2)
        self.assertEqual((output / "moa_parcel_geocodes.parquet").stat().st_mode & 0o077, 0)

    def test_dry_run_reads_history_without_creating_cache_or_outputs(self):
        output = io.StringIO()
        with (patch.object(moa, "ROOT", self.root), patch.object(moa, "CACHE_PATH", self.db_path),
              contextlib.redirect_stdout(output)):
            self.assertEqual(moa.main(["--all-history"]), 0)
        self.assertIn("Input rows: 5; unique parcels: 2; invalid rows: 2", output.getvalue())
        self.assertIn("Estimated minimum at 3-second spacing", output.getvalue())
        self.assertIn("Dry run: no requests or cache writes", output.getvalue())
        self.assertFalse(self.db_path.exists())
        self.assertFalse((self.root / "data/geocoding/moa-history").exists())

    def test_history_execution_requires_policy_confirmation(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            moa.main(["--all-history", "--execute"])
        self.assertFalse(self.db_path.exists())

    def test_explicit_empty_provider_result_is_no_match(self):
        body = json.dumps({"Status": True, "ExceptionMessage": "", "ReturnDescription": "回傳查詢地籍",
                           "ReturnResult": []}).encode()
        result = moa.lookup_parcel(self.place + "0012-0000號",
                                   lambda _: http.HttpReply(200, body))
        self.assertEqual(result, ("no_match", None, None, None))

    def test_supervised_auth_failure_uses_systemd_stop_exit_status(self):
        class FakeTransport:
            def fetch(self, _fields):
                return http.HttpReply(200, b'{"error":{"code":498}}')

        with (patch.object(moa, "ROOT", self.root), patch.object(moa, "CACHE_PATH", self.db_path),
              patch.object(moa, "ArcGISHttp", lambda *args, **kwargs: FakeTransport()),
              patch.dict(os.environ, {"MOA_API_TOKEN": "fixture-only"}),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            result = moa.main(["--all-history", "--execute", "--confirm-batch-policy", "--supervise", "--interval", "0"])
        self.assertEqual(result, 78)
        with moa.open_cache(self.db_path) as db:
            self.assertEqual(db.execute("SELECT blocked FROM gate").fetchone()[0], 1)

    def test_confirmed_mock_batch_exports_geocodes_and_source_links(self):
        requested = []

        class FakeTransport:
            def fetch(self, fields):
                address = fields["LandAddress"]
                requested.append(address)
                if address.endswith("0012-0000號"):
                    body = payload(address.removesuffix("0012-0000號") + "12地號")
                else:
                    body = {"Status": True, "ExceptionMessage": "", "ReturnDescription": "回傳查詢地籍",
                            "ReturnResult": []}
                return http.HttpReply(200, json.dumps(body).encode())

        with (patch.object(moa, "ROOT", self.root), patch.object(moa, "CACHE_PATH", self.db_path),
              patch.object(moa, "ArcGISHttp", lambda *args, **kwargs: FakeTransport()),
              patch.dict(os.environ, {"MOA_API_TOKEN": "fixture-only"}),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            args = ["--all-history", "--execute", "--confirm-batch-policy", "--batch-size", "10", "--interval", "0"]
            self.assertEqual(moa.main(args), 0)
            self.assertEqual(moa.main(args), 0)
        self.assertEqual(len(requested), 2)
        self.assertEqual(requested, ["示範市中區" + self.place + "0012-0000號",
                                     "示範市中區" + self.place + "0012-0001號"])
        output = self.root / "data/geocoding/moa-history"
        geocodes = moa.pl.read_parquet(output / "moa_parcel_geocodes.parquet")
        links = moa.pl.read_parquet(output / "land_parcel_links.parquet")
        self.assertEqual(geocodes.get_column("status").to_list().count("matched"), 1)
        self.assertEqual(geocodes.get_column("status").to_list().count("no_match"), 1)
        self.assertEqual(links.height, 5)
        self.assertEqual(links.get_column("status").to_list().count("matched"), 2)
        self.assertEqual(links.get_column("status").to_list().count("no_match"), 1)
        self.assertEqual(links.get_column("status").to_list().count("invalid_input"), 2)


HTTP_DATE = st.datetimes(datetime(1970, 1, 2), datetime(2100, 1, 1), timezones=st.just(timezone.utc))


class RetryAtPropertyTests(unittest.TestCase):
    @given(st.floats(0, 4e9), st.none() | st.text(max_size=40) | st.integers(0, 10**7).map(str), st.floats(0, 86400))
    def test_retry_never_resumes_before_the_cooldown_or_the_requested_seconds(self, now, header, cooldown):
        at = moa.retry_at(now, header, cooldown)
        self.assertTrue(math.isfinite(at))
        self.assertGreaterEqual(at, now + cooldown)
        if header and header.isascii() and header.isdecimal():
            self.assertGreaterEqual(at, now + float(header))

    @given(st.floats(0, 4e9), HTTP_DATE, st.floats(0, 86400))
    def test_retry_never_resumes_before_the_requested_http_date(self, now, day, cooldown):
        at = moa.retry_at(now, format_datetime(day, usegmt=True), cooldown)
        self.assertGreaterEqual(at, max(now + cooldown, day.replace(microsecond=0).timestamp()))


if __name__ == "__main__":
    unittest.main()
