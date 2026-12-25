"""地址與定位｜回傳地址相符、座標系正確，門牌才給座標；查詢不超過每日額度，中斷後接著做，結果不明的查詢不會重送；新一期還沒有座標的成屋成交排在最前面。"""
import contextlib
import io
import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

import polars as pl
from hypothesis import given, settings, strategies as st

from scripts import geocode_moa_locations as moa
from scripts import moa_http_transport as http


AREA = "臺北市不動產買賣"
DISTRICT = "中山區"
ADDRESS = "臺北市中山區樣本路4號"
SECOND = "臺北市中山區樣本路6號"
THIRD = "臺北市中山區樣本路7號"
PARCEL = "臺北市中山區樣本段三小段0006-0000號"


def write_main(root, release_char, rows):
    release_id = "sha256-" + release_char * 64
    path = root / release_id / "main.parquet"
    path.parent.mkdir()
    pl.DataFrame({moa.COLUMNS[0]: [release_id] * len(rows), moa.COLUMNS[1]: [row[0] for row in rows],
                  moa.COLUMNS[2]: [row[1] for row in rows], moa.COLUMNS[3]: [AREA] * len(rows),
                  moa.COLUMNS[4]: [DISTRICT] * len(rows)}, schema={name: pl.String for name in moa.COLUMNS}).write_parquet(path)
    return path


class SourceTests(unittest.TestCase):
    def test_only_single_known_house_numbers_or_explicit_parcels_are_queued(self):
        for raw, expected in (
            (" 臺北市 中山區樣本路４號 ", ("address", ADDRESS)),
            (ADDRESS + "五樓之２", ("address", ADDRESS)),
            ("臺北市中山區樣本路三段6號", ("address", "臺北市中山區樣本路三段6號")),
            ("樣本段三小段０００６-００００地號", ("parcel", PARCEL)),
            (PARCEL, ("parcel", PARCEL)),
            ("臺北市大安區樣本段三小段6地號", ("review", None)),
            ("樣本街5號", ("review", None)),
            (ADDRESS + "等共有部分", ("review", None)),
            ("臺北市中山區樣本路4至6號", ("review", None)),
            ("臺北市中山區樣本路4-6號", ("review", None)),
            ("臺北市中山區樣本段6號", ("review", None)),
            (None, ("excluded", None)),
            (" 　", ("excluded", None)),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(moa.classify(raw, AREA, DISTRICT), expected)
        self.assertEqual(moa.classify("樣本段6地號", "金門縣不動產買賣", "金城鎮"), ("review", None))
        self.assertNotEqual(moa.location_key("parcel", PARCEL), moa.location_key("parcel", PARCEL.replace("0006", "6")))
        self.assertNotEqual(moa.location_key("address", ADDRESS), moa.location_key("address", ADDRESS + "五樓"))
        self.assertNotEqual(moa.location_key("address", ADDRESS), moa.location_key("parcel", ADDRESS))

    def test_dry_run_deduplicates_across_releases_without_losing_row_lineage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = [write_main(root, "a", [("01", ADDRESS), ("02", "樣本段三小段0006-0000地號")]),
                     write_main(root, "b", [("01", "臺北市 中山區樣本路４號"), ("02", None), ("03", "樣本路")])]
            report = moa.dry_run(paths)
            links = list(moa.classified_rows(paths))
            self.assertEqual(len(set((release, row) for release, row, _, _ in links)), 5)
            self.assertEqual(links[0][2:], links[2][2:])
            self.assertIn("2 releases; 5 source rows; zero requests", report)
            self.assertIn("address=2 parcel=1 review=1 excluded=1", report)
            self.assertIn("Distinct queries: 2 (address=1, parcel=1)", report)
            self.assertNotIn(ADDRESS, report)
            duplicate = write_main(root, "c", [("01", ADDRESS), ("01", ADDRESS)])
            with self.assertRaisesRegex(moa.PilotError, "lineage"):
                moa.dry_run([duplicate])


def reply(payload, status=200, retry_after=None):
    return http.HttpReply(status, json.dumps(payload).encode(), retry_after)


ADDRESS_LOOKUP_FAILED = {"Status": "定位失敗", "ErrMsg": "查無結果, 地址定位失敗:\nTGOS: fixture-only Unauthorized\nESRI: error 500"}


def parcel_match():
    return {"Status": True, "ExceptionMessage": "", "ReturnDescription": "回傳查詢地籍", "ReturnResult": [{
        "ReturnLandAddress": PARCEL.removesuffix("號").replace("0006-0000", "6") + "地號",
        "ReturnCenterX": "121.5", "ReturnCenterY": "25.0",
        "ReturnPolygon": '{"rings":[[[121.5,25],[121.51,25],[121.5,25.01],[121.5,25]]]}'
    }]}


class ParserTests(unittest.TestCase):
    def test_address_match_requires_exact_returned_identity_and_4326_axes(self):
        here = {"Status": "定位成功", "Method": "ESRI", "address": ADDRESS.replace("4", "４"),
                "wkid": 4326, "x": 121.534197434, "y": 25.066311781}
        self.assertEqual(moa.parse_address(reply(here), ADDRESS), ("matched", 121.534197434, 25.066311781, "ESRI"))
        self.assertEqual(moa.parse_address(reply(here), ADDRESS + "五樓"), ("review", None, None, None))
        self.assertEqual(moa.parse_address(reply({"Status": "查無資料"}), ADDRESS), ("no_match", None, None, None))
        for bad, reason in ((here | {"wkid": 3826}, "wkid_ok=False"),
                            (here | {"x": here["y"], "y": here["x"]}, "coordinates_ok=False"),
                            (here | {"x": float("nan")}, "coordinates_ok=False")):
            with self.subTest(bad=bad), self.assertRaisesRegex(moa.AddressReview, reason):
                moa.parse_address(reply(bad), ADDRESS)
        for malformed in (here | {"address": ""}, here | {"x": None, "address": ADDRESS + "二樓"},
                          here | {"Status": "定位失敗"}, here | {"Status": "查無資料"},
                          {k: v for k, v in here.items() if k != "x"}):
            with self.subTest(malformed=malformed), self.assertRaises(moa.SourceError) as error:
                moa.parse_address(reply(malformed), ADDRESS)
            self.assertNotIsInstance(error.exception, moa.AddressReview)
        with self.assertRaisesRegex(moa.SourceError, "HTTP 304"):
            moa.parse_address(http.HttpReply(304, b""), ADDRESS)
        with self.assertRaises(moa.SourceError) as error:
            moa.parse_address(reply({"error": {"code": "498"}}), ADDRESS)
        self.assertTrue(error.exception.blocked)

    def test_recognized_address_provider_failure_is_review_not_no_match(self):
        with self.assertRaises(moa.AddressReview) as error:
            moa.parse_address(reply(ADDRESS_LOOKUP_FAILED), ADDRESS)
        self.assertNotIn("fixture-only", str(error.exception))
        for bad, status in ((ADDRESS_LOOKUP_FAILED | {"ErrMsg": "Unauthorized"}, 200),
                            (ADDRESS_LOOKUP_FAILED | {"error": {"code": 498}}, 200),
                            (ADDRESS_LOOKUP_FAILED | {"x": None}, 200), (ADDRESS_LOOKUP_FAILED, 429)):
            with self.subTest(status=status, keys=tuple(bad)), self.assertRaises(moa.SourceError) as error:
                moa.parse_address(reply(bad, status=status), ADDRESS)
            self.assertNotIsInstance(error.exception, moa.AddressReview)

    def test_route_choice_and_parcel_center_are_not_address_matches(self):
        def parcel_fetch(fields):
            self.assertEqual(fields, {"LandAddress": PARCEL, "LandVersion": moa.VERSION, "CodeVersion": moa.VERSION,
                                      "SpatialRefZone": "本島", "SpatialRefOutput": "4326", "f": "json"})
            return reply(parcel_match())

        self.assertEqual(moa.lookup("parcel", PARCEL, lambda _: self.fail("called address API"), parcel_fetch),
                         ("parcel_center", 121.5, 25.0, None))
        with self.assertRaises(moa.ParcelReview):
            moa.lookup("parcel", PARCEL, None, lambda _: reply({"Status": False}))
        empty = {"Status": True, "ExceptionMessage": "", "ReturnDescription": "回傳查詢地籍", "ReturnResult": []}
        self.assertEqual(moa.lookup("parcel", PARCEL, None, lambda _: reply(empty)), ("no_match", None, None, None))

        def address_fetch(fields):
            self.assertEqual(fields, {"address": ADDRESS, "wkid": "4326", "f": "pjson"})
            return reply({"Status": "查無資料"})

        self.assertEqual(moa.lookup("address", ADDRESS, address_fetch, lambda _: self.fail("called parcel fallback")),
                         ("no_match", None, None, None))

    def test_parcel_contract_errors_do_not_echo_untrusted_labels_or_results(self):
        data = parcel_match() | {"ReturnDescription": "fixture-only: " + PARCEL}
        for rows, category in ((data["ReturnResult"], moa.ParcelReview), ([PARCEL], moa.SourceError)):
            with self.assertRaises(category) as error:
                moa.lookup("parcel", PARCEL, None, lambda _: reply(data | {"ReturnResult": rows}))
            self.assertIs(type(error.exception), category)
            self.assertNotIn(PARCEL, str(error.exception))
            self.assertNotIn("fixture-only", str(error.exception))

    @patch.object(http, "build_opener")
    def test_official_address_transport_is_uncached_and_uses_one_query_credential(self, opener):
        context = opener.return_value.open.return_value.__enter__.return_value
        context.status, context.read.return_value, context.headers = 200, b"{}", {}
        transport = http.ArcGISHttp("fixture-only", endpoint=http.ADDRESS_ENDPOINT)
        self.assertEqual(transport.fetch({"address": ADDRESS}).status, 200)
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(urlsplit(request.full_url).hostname, "newmap.moa.gov.tw")
        self.assertEqual(parse_qs(urlsplit(request.full_url).query), {"address": [ADDRESS], "token": ["fixture-only"]})
        self.assertEqual(request.get_header("Origin"), "https://map.moa.gov.tw")
        self.assertFalse(request.has_header("If-none-match"))


class Clock:
    def __init__(self):
        self.now = 2 * moa.SECONDS_PER_DAY - moa.TAIPEI_OFFSET - 60
        self.sleeps = []

    def __call__(self):
        return self.now

    def wait(self, delay):
        if delay:
            self.sleeps.append(delay)
            self.now += delay
        return False


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "state" / "state.sqlite3"
        self.clock = Clock()

    def prepare(self, addresses):
        source = write_main(self.root, "a", [(str(i), address) for i, address in enumerate(addresses)])
        with moa.open_writer(self.path) as db:
            self.assertTrue(moa.prepare(db, [source]))
            self.assertFalse(moa.prepare(db, [source]))
            with self.assertRaisesRegex(moa.PilotError, "Another"):
                with moa.open_writer(self.path):
                    self.fail("worker lock was not exclusive")

    def run_queue(self, db, lookup, cap=100, wait=None, **kwargs):
        return moa.run_queue(db, lookup, cap=cap, interval=3, wait=wait or self.clock.wait, clock=self.clock, **kwargs)

    def test_attempt_cap_is_shared_between_methods_and_survives_restart(self):
        self.prepare([ADDRESS, PARCEL, SECOND])
        calls = []

        def lookup(kind, address):
            calls.append((kind, address, self.clock()))
            return "no_match", None, None

        start = self.clock()
        with moa.open_writer(self.path) as db:
            self.assertFalse(self.run_queue(db, lookup, cap=1, wait=lambda delay: delay > 0))
            self.assertEqual(moa.used_today(db, moa.quota_day(start)), 1)
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup, cap=1))
            self.assertEqual(db.execute("SELECT attempts FROM daily_usage ORDER BY day").fetchall(), [(1,), (1,), (1,)])
        self.assertEqual(calls, [("address", ADDRESS, start), ("parcel", PARCEL, start + 60),
                                 ("address", SECOND, start + 60 + moa.SECONDS_PER_DAY)])

    def test_ambiguous_parcel_is_reviewed_once_and_next_parcel_is_matched(self):
        second = PARCEL.replace("0006", "0007")
        self.prepare([PARCEL, second])
        calls = []

        def fetch(fields):
            address = fields["LandAddress"]
            calls.append((address, self.clock()))
            result = parcel_match()
            if address == PARCEL:
                result["ReturnDescription"] = "unverified description"
                result["ReturnResult"] *= 4
            else:
                result["ReturnResult"][0]["ReturnLandAddress"] = address
            return reply(result)

        def lookup(kind, address):
            return moa.lookup(kind, address, None, fetch)

        start = self.clock()
        with moa.open_writer(self.path) as db, self.assertLogs(moa.LOGGER, level="WARNING"):
            self.assertTrue(self.run_queue(db, lookup))
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status, longitude, latitude FROM locations ORDER BY rowid").fetchall(),
                             [("review", None, None), ("parcel_center", 121.5, 25.0)])
        self.assertEqual(calls, [(PARCEL, start), (second, start + 3)])

    def test_repeated_parcel_anomalies_cool_only_parcel_and_persist_across_reopen(self):
        second, third = PARCEL.replace("0006", "0007"), PARCEL.replace("0006", "0008")
        self.prepare([PARCEL, second, third, ADDRESS])
        start = self.clock()
        calls = []

        def lookup(kind, query):
            calls.append((kind, self.clock()))
            if kind == "address":
                return "matched", 121.5, 25.0
            if query == third:
                return "parcel_center", 121.5, 25.0
            raise moa.ParcelReview("Unexpected description")

        with moa.open_writer(self.path) as db, self.assertLogs(moa.LOGGER, level="WARNING"):
            # Stop at the long parcel-cooldown wait; the address row must run during it.
            self.assertFalse(self.run_queue(db, lookup, wait=lambda delay: delay >= 100 or self.clock.wait(delay)))
            self.assertEqual(db.execute("SELECT resume_at FROM kind_gate WHERE method='parcel'").fetchone()[0],
                             start + 3 + moa.COOLDOWN)
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status FROM locations ORDER BY rowid").fetchall(),
                             [("review",), ("review",), ("parcel_center",), ("matched",)])
        self.assertEqual(calls, [("parcel", start), ("parcel", start + 3), ("address", start + 6),
                                 ("parcel", start + 3 + moa.COOLDOWN)])

    def test_address_arcgis_500_defers_only_that_row(self):
        other = ADDRESS.replace("4號", "5號")
        self.prepare([ADDRESS, other, PARCEL])
        start = self.clock()
        calls = []

        def lookup(kind, _):
            calls.append((kind, self.clock()))
            if kind == "address" and len(calls) == 1:
                raise moa.response_error(200, arcgis_code=500)
            return ("parcel_center", 121.5, 25.0) if kind == "parcel" else ("matched", 121.5, 25.0)

        with moa.open_writer(self.path) as db:
            self.assertFalse(self.run_queue(db, lookup, wait=lambda delay: delay >= 100 or self.clock.wait(delay)))
            self.assertEqual(db.execute("SELECT status, retries FROM locations WHERE method='address' ORDER BY rowid").fetchall(),
                             [("pending", 1), ("matched", 0)])
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status FROM locations ORDER BY rowid").fetchall(),
                             [("matched",), ("matched",), ("parcel_center",)])
        self.assertEqual(calls, [("address", start), ("address", start + 3), ("parcel", start + 6), ("address", start + 300)])

    def test_failed_address_row_becomes_unknown_after_max_retries(self):
        self.prepare([ADDRESS])
        start = self.clock()
        calls = []

        def lookup(kind, _):
            calls.append(self.clock())
            raise moa.response_error(200, arcgis_code=500)

        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status, retries FROM locations").fetchall(), [("unknown", 3)])
        self.assertEqual(calls, [start, start + 300, start + 600])

    def test_live_kinds_leave_parcel_rows_pending(self):
        self.prepare([PARCEL, ADDRESS])
        calls = []

        def lookup(kind, _):
            calls.append(kind)
            return "matched", 121.5, 25.0

        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup, kinds=("address",)))
            self.assertEqual(db.execute("SELECT method, status FROM locations ORDER BY rowid").fetchall(),
                             [("parcel", "pending"), ("address", "matched")])
        self.assertEqual(calls, ["address"])

    def test_legacy_state_without_kind_gate_is_readable_and_migrated_on_run(self):
        self.prepare([ADDRESS])
        with moa.read_snapshot(self.path) as db:
            self.assertNotIn("kind cooldown", moa.status_report(db, self.clock()))
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='kind_gate'").fetchone())
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lambda kind, _: ("no_match", None, None)))
            self.assertEqual(db.execute("SELECT method, resume_at FROM kind_gate ORDER BY method").fetchall(),
                             [("address", 0), ("parcel", 0)])

    def test_address_review_does_not_stop_queue_and_repeated_reviews_persist_cooldown(self):
        addresses = (ADDRESS, SECOND, THIRD)
        self.prepare(addresses)
        start = self.clock()
        calls = []

        def fetch(fields):
            address = fields["address"]
            calls.append((address, self.clock()))
            if address == addresses[0]:
                return reply(ADDRESS_LOOKUP_FAILED)
            return reply({"Status": "定位成功", "address": address, "wkid": 4326,
                          "x": 121.5 if address == addresses[-1] else None, "y": 25.0})

        def lookup(kind, address):
            return moa.lookup(kind, address, fetch, None)

        with moa.open_writer(self.path) as db, self.assertLogs(moa.LOGGER, level="WARNING") as logs:
            self.assertFalse(self.run_queue(db, lookup, wait=lambda delay: delay >= moa.COOLDOWN or self.clock.wait(delay)))
        self.assertTrue(any("coordinates_ok=False" in line for line in logs.output))
        self.assertNotIn(ADDRESS, "\n".join(logs.output))
        self.assertNotIn("fixture-only", "\n".join(logs.output))
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status, longitude, latitude FROM locations ORDER BY rowid").fetchall(),
                             [("review", None, None), ("review", None, None), ("matched", 121.5, 25.0)])
        self.assertEqual(calls, list(zip(addresses, (start, start + 3, start + 3 + moa.COOLDOWN))))

    def test_parcel_throttle_reserves_one_attempt_and_delays_next_address(self):
        self.prepare([PARCEL, ADDRESS])
        calls = []

        def lookup(kind, _):
            calls.append((kind, self.clock()))
            if kind == "parcel":
                raise moa.response_error(429, "600")
            return "matched", 121.5, 25.0

        start = self.clock()
        with moa.open_writer(self.path) as db:
            self.assertFalse(self.run_queue(db, lookup, wait=lambda delay: delay > 0))
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status FROM locations ORDER BY rowid").fetchall(),
                             [("review",), ("matched",)])
        self.assertEqual(calls, [("parcel", start), ("address", start + 600)])

    def test_known_address_transient_retries_but_timeout_does_not_retry_same_target(self):
        self.prepare([ADDRESS, SECOND])
        calls = []

        def lookup(_, address):
            calls.append((address, self.clock()))
            if len(calls) == 1:
                raise moa.response_error(503, "350")
            if address == ADDRESS:
                raise http.HttpFailure("MOA timed out", retryable=True)
            return "matched", 121.5, 25.0

        start = self.clock()
        with moa.open_writer(self.path) as db:
            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status FROM locations ORDER BY rowid").fetchall(),
                             [("unknown",), ("matched",)])
        self.assertEqual(calls, [(ADDRESS, start), (ADDRESS, start + 350), (SECOND, start + 650)])

    def test_interrupted_reservation_is_not_replayed_and_remains_charged(self):
        self.prepare([PARCEL, ADDRESS])
        start = self.clock()

        def crash(*_):
            raise KeyboardInterrupt

        with moa.open_writer(self.path) as db, self.assertRaises(KeyboardInterrupt):
            self.run_queue(db, crash)
        with moa.open_writer(self.path) as db:
            self.assertEqual(moa.used_today(db, moa.quota_day(start)), 1)
            self.assertEqual(db.execute("SELECT status FROM locations WHERE method='parcel'").fetchone(), ("in_flight",))

            def lookup(kind, address):
                self.assertEqual((kind, address, self.clock()), ("address", ADDRESS, start + moa.COOLDOWN))
                return "matched", 121.5, 25.0

            self.assertTrue(self.run_queue(db, lookup))
            self.assertEqual(db.execute("SELECT status FROM locations WHERE method='parcel'").fetchone(), ("unknown",))
            self.assertEqual(db.execute("SELECT sum(attempts) FROM daily_usage").fetchone(), (2,))

    def test_auth_failure_pauses_without_consuming_the_rest_of_the_queue(self):
        self.prepare([ADDRESS, PARCEL])
        calls = []

        def lookup(kind, _):
            calls.append(kind)
            raise moa.response_error(200, arcgis_code=498)

        with moa.open_writer(self.path) as db:
            with self.assertRaisesRegex(moa.SourceError, "credential invalid"):
                self.run_queue(db, lookup)
            self.assertEqual(db.execute("SELECT status FROM locations").fetchall(), [("pending",), ("pending",)])
            self.assertEqual(moa.used_today(db, moa.quota_day(self.clock())), 1)
        self.assertEqual(calls, ["address"])

    def test_live_settings_require_private_file_token_and_confirmed_budget(self):
        env_file = self.root / ".env"
        self.enterContext(patch.object(moa, "ROOT", self.root))
        env_file.touch(mode=0o600)
        good = {"MOA_LOCATION_DAILY_CAP": "10", "MOA_LOCATION_BATCH_POLICY_CONFIRMED": "yes",
                "MOA_API_TOKEN": "fixture-only"}
        for settings, name in (({}, "MOA_LOCATION_DAILY_CAP"),
                               ({"MOA_LOCATION_DAILY_CAP": "1"}, "MOA_LOCATION_BATCH_POLICY_CONFIRMED"),
                               (good | {"MOA_LOCATION_INTERVAL": "2"}, "MOA_LOCATION_INTERVAL"),
                               (good | {"MOA_API_TOKEN": ""}, "MOA_API_TOKEN")):
            with patch.object(moa, "dotenv_values", return_value=settings), self.assertRaisesRegex(moa.PilotError, name):
                moa.live_settings()
        with patch.object(moa, "dotenv_values", return_value=good) as read_env:
            self.assertEqual(moa.live_settings(), (10, 3, 20, "fixture-only"))
            read_env.reset_mock()
            env_file.chmod(0o644)
            with self.assertRaisesRegex(moa.PilotError, "private regular file"):
                moa.live_settings()
            read_env.assert_not_called()

    def test_prioritized_addresses_run_first_and_unmatched_input_fails_closed(self):
        second = SECOND
        self.prepare([ADDRESS, PARCEL, second, second])
        release = "sha256-" + "a" * 64
        calls = []

        def lookup(kind, query):
            calls.append((kind, query))
            return ("parcel_center" if kind == "parcel" else "matched"), 121.5, 25.0

        with moa.open_writer(self.path) as db:
            self.assertEqual(moa.set_priorities(db, [(release, "3")]), {0: 1, 1: 1})
            with self.assertRaises(moa.PilotError):
                moa.set_priorities(db, [(release, "missing")])
            self.assertTrue(self.run_queue(db, lookup))
        self.assertEqual(calls, [("address", second), ("address", ADDRESS), ("parcel", PARCEL)])


class ServiceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / "private" / "state.sqlite3"
        (self.root / ".env").touch(mode=0o600)
        self.enterContext(patch.object(moa, "STATE", self.state))
        self.enterContext(patch.object(moa, "ROOT", self.root))
        self.recent = self.root / "recent_releases.json"  # absent unless a test writes it, whatever this machine has
        self.enterContext(patch.object(moa, "RECENT_RELEASES", self.recent))
        self.enterContext(patch.object(moa.logging, "basicConfig"))

    def test_no_budget_is_a_non_restartable_preflight_failure(self):
        with (patch.object(moa, "dotenv_values", return_value={}), patch.object(moa, "ArcGISHttp") as transport,
              contextlib.redirect_stderr(io.StringIO()) as error):
            self.assertEqual(moa.main(["--execute"]), 78)
        transport.assert_not_called()
        self.assertIn("MOA_LOCATION_DAILY_CAP", error.getvalue())
        self.assertFalse(self.state.parent.exists())

    def test_prepare_mock_resume_and_publish_semantically_correct_snapshots(self):
        other_address = ADDRESS.replace("4號", "5號")
        paths = [write_main(self.root, "a", [("01", ADDRESS), ("02", "樣本段三小段0006-0000地號"),
                                              ("03", ADDRESS + "等共有部分"), ("04", None)]),
                 write_main(self.root, "b", [("01", "臺北市中山區樣本路４號"), ("02", PARCEL),
                                              ("03", other_address), ("04", SECOND)])]
        calls = []

        def transport(token, *, endpoint, timeout):
            self.assertEqual((token, timeout), ("fixture-only", 20))

            def fetch(fields):
                if endpoint == http.ENDPOINT:
                    calls.append((endpoint, fields["LandAddress"]))
                    return reply(parcel_match())
                self.assertEqual(endpoint, http.ADDRESS_ENDPOINT)
                calls.append((endpoint, fields["address"]))
                if fields["address"] == other_address:
                    return reply({"Status": "查無資料"})
                return reply({"Status": "定位成功", "address": ADDRESS, "wkid": 4326,
                              "x": 121.534197434, "y": 25.066311781})

            return SimpleNamespace(fetch=fetch)

        clock = Clock()
        run = moa.run_queue

        def run_part(db, query, **cfg):
            wait = (lambda delay: delay > 0) if not calls else clock.wait
            return run(db, query, cap=cfg["cap"], interval=cfg["interval"], wait=wait, clock=clock)

        with (patch.object(moa, "release_paths", return_value=paths),
              patch.object(moa, "live_settings", return_value=(10, 3, 20, "fixture-only")),
              patch.object(moa, "ArcGISHttp", side_effect=transport), patch.object(moa, "run_queue", side_effect=run_part),
              patch.object(moa, "checked_boundary", return_value=SimpleNamespace(sha="0" * 64, villages=[], assigner=None)),
              contextlib.redirect_stdout(io.StringIO()) as out):
            self.assertEqual(moa.main(["--dry-run"]), 0)
            self.assertFalse(self.state.exists())
            self.assertEqual(moa.main(["--prepare"]), 0)
            self.assertEqual(moa.main(["--execute"]), 0)
            self.assertEqual(calls, [(http.ADDRESS_ENDPOINT, ADDRESS)])
            self.assertEqual(moa.main(["--status"]), 0)
            self.assertIn("pending=3 in_flight=0 matched=1", out.getvalue())
            self.assertEqual(moa.main(["--export"]), 0)
            parquet = self.state.parent / "moa_location_geocodes.parquet"
            self.assertEqual(pl.read_parquet(parquet).filter(pl.col("status") == "pending").height, 3)
            self.assertEqual(moa.main(["--execute"]), 0)
        self.assertEqual(calls, [(http.ADDRESS_ENDPOINT, ADDRESS), (http.ENDPOINT, PARCEL),
                                 (http.ADDRESS_ENDPOINT, other_address), (http.ADDRESS_ENDPOINT, SECOND)])
        self.assertNotIn(ADDRESS, out.getvalue())
        self.assertNotIn("fixture-only", out.getvalue())
        geocodes = pl.read_parquet(parquet)
        self.assertEqual(geocodes.height, 4)
        self.assertEqual(geocodes["location_key"].n_unique(), 4)
        self.assertEqual(geocodes["wkid"].to_list(), [4326] * 4)
        self.assertEqual({row["status"]: (row["method"], row["longitude"], row["latitude"])
                          for row in geocodes.iter_rows(named=True)},
                         {"matched": ("address", 121.534197434, 25.066311781),
                          "parcel_center": ("parcel", 121.5, 25.0), "no_match": ("address", None, None),
                          "review": ("address", None, None)})
        links_path = self.state.parent / "location_source_links.parquet"
        links = pl.read_parquet(links_path)
        self.assertEqual(links.height, 8)
        self.assertEqual(links.unique(["source_release_id", "source_row_id"]).height, 8)
        self.assertEqual(links["source_row_id"].sort().to_list(), ["01", "01", "02", "02", "03", "03", "04", "04"])
        joint = links.join(geocodes, on="location_key", how="left", validate="m:1")
        self.assertEqual(joint["status"].value_counts().sort("status").rows(),
                         [(None, 2), ("matched", 2), ("no_match", 1), ("parcel_center", 2), ("review", 1)])
        self.assertEqual(joint.filter(pl.col("input_status") != "queued")["input_status"].sort().to_list(),
                         ["excluded", "review"])
        for path in (parquet, links_path, self.state):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.state.parent.stat().st_mode & 0o777, 0o700)


    def recent_world(self):
        """One recent release and a served build: row 01 is located, 02 and 03 (not a resale deal) are not, 05 is no deal."""
        path = write_main(self.root, "c", [("01", ADDRESS), ("02", SECOND), ("03", THIRD), ("05", ADDRESS.replace("4", "9"))])
        release = path.parent.name
        self.recent.write_text(json.dumps({market: [f"{release}/main.parquet"] for market in ("sales", "presale", "rent")}))
        self.enterContext(patch("app.analysis_history.SOURCE_ROOT", self.root))
        build = self.root / "silver" / "build-1"
        build.mkdir(parents=True)
        (build.parent / "CURRENT").write_text("build-1\n")
        (build / "manifest.json").write_text("{}")
        pl.DataFrame({"deal_id": [1, 2, 3], "market": ["resale", "resale", "rent"]}).write_parquet(build / "fct_deals.parquet")
        pl.DataFrame({"deal_id": [1]}).write_parquet(build / "fct_located_deals.parquet")
        pl.DataFrame({"deal_id": [1, 2, 3, 2], "release": [release] * 3 + ["sha256-" + "a" * 64],
                      "row_id": ["01", "02", "03", "01"]}).write_parquet(build / "fct_deal_members.parquet")
        return build.parent

    def test_only_unlocated_resale_deals_of_recent_releases_are_queued_first(self):
        silver = self.recent_world()
        older = write_main(self.root, "a", [("01", ADDRESS.replace("4", "8"))])
        with moa.open_writer(self.state) as db:
            moa.prepare(db, [older])
            with db:
                moa.prepare_column_schema(db)
            self.assertEqual(moa.enqueue_recent(db, silver), {"links": 1, "new_locations": 1})
            queue = "SELECT query, priority FROM locations ORDER BY priority, rowid"
            expected = [(SECOND, 0), (ADDRESS.replace("4", "8"), 1)]
            self.assertEqual(db.execute(queue).fetchall(), expected)
            self.assertEqual(moa.enqueue_recent(db, silver), {"links": 0, "new_locations": 0})
            self.assertEqual(db.execute(queue).fetchall(), expected)

    def test_a_recent_deal_moves_a_waiting_address_forward_and_leaves_finished_ones_alone(self):
        silver = self.recent_world()
        waiting = write_main(self.root, "a", [("01", SECOND)])
        for status, priority in (("pending", 0), ("review", 1)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                with moa.open_writer(Path(directory) / "private" / "state.sqlite3") as db:
                    moa.prepare(db, [waiting])
                    with db:
                        moa.prepare_column_schema(db)
                        db.execute("UPDATE locations SET status = ?", (status,))
                    self.assertEqual(moa.enqueue_recent(db, silver), {"links": 1, "new_locations": 0})
                    self.assertEqual(db.execute("SELECT status, priority FROM locations").fetchall(), [(status, priority)])

    def test_the_worker_queues_recent_deals_at_start_and_goes_on_when_it_cannot(self):
        silver = self.recent_world()
        older = write_main(self.root, "a", [("01", ADDRESS.replace("4", "8"))])
        with moa.open_writer(self.state) as db:
            moa.prepare(db, [older])
        asked = []

        def run(db, query, **cfg):
            asked.append([row[0] for row in db.execute("SELECT query FROM locations ORDER BY priority, rowid")])
            return False

        with (patch.object(moa, "live_settings", return_value=(10, 3, 20, "fixture-only")), patch.object(moa, "ArcGISHttp"),
              patch.object(moa, "run_queue", side_effect=run), patch("scripts.build_silver.OUTPUT_ROOT", silver),
              patch.object(moa, "checked_boundary", return_value=SimpleNamespace(sha="0" * 64, villages=[], assigner=None))):
            listing = self.recent.read_text()
            self.recent.write_text("{")
            with self.assertLogs(moa.LOGGER, "WARNING") as logs:
                self.assertEqual(moa.main(["--execute"]), 0)
            self.assertIn("not queued (JSONDecodeError)", logs.output[0])
            self.recent.write_text(listing)
            self.assertEqual(moa.main(["--execute"]), 0)
        self.assertEqual(asked, [[ADDRESS.replace("4", "8")], [SECOND, ADDRESS.replace("4", "8")]])


# Hypothesis: the reply parser and the worker over random MOA behaviour, not only the replies above.
JSON_VALUE = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=12),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=6), inner, max_size=3), max_leaves=8)
PAYLOAD = st.fixed_dictionaries({}, optional={
    "Status": st.sampled_from(["定位成功", "查無資料", "定位失敗"]) | JSON_VALUE,
    "address": st.sampled_from([ADDRESS, ADDRESS.replace("4", "４"), SECOND]) | JSON_VALUE,
    "wkid": st.just(4326) | JSON_VALUE, "x": st.floats(115, 128) | JSON_VALUE, "y": st.floats(18, 28) | JSON_VALUE,
    "Method": JSON_VALUE, "ErrMsg": st.just(ADDRESS_LOOKUP_FAILED["ErrMsg"]) | JSON_VALUE,
    "error": st.fixed_dictionaries({"code": st.sampled_from([498, "500", 400]) | JSON_VALUE}) | JSON_VALUE,
})
# Well-formed matches reach the identity check, which fully random payloads almost never do.
MATCH = st.fixed_dictionaries({"Status": st.just("定位成功"), "address": st.sampled_from([ADDRESS, ADDRESS.replace("4", "４"), SECOND]),
                               "wkid": st.just(4326), "x": st.floats(115, 128), "y": st.floats(18, 28)},
                              optional={"Method": JSON_VALUE})
BODY = st.one_of(st.binary(max_size=64), (PAYLOAD | MATCH).map(lambda payload: json.dumps(payload).encode()))
# One MOA outcome per lookup, in call order; once used up, every lookup is a plain no-match.
OUTCOMES = st.lists(st.sampled_from(["matched", "no_match", "review", "deferred", "throttled", "unknown", "fatal"]),
                    max_size=30)
FINAL = {"matched": "matched", "no_match": "no_match", "review": "review", "unknown": "unknown"}


def outcome(name):
    if name == "matched":
        return "matched", 121.5, 25.0, "ESRI"
    if name == "no_match":
        return "no_match", None, None, None
    raise {"review": moa.AddressReview("fixture"), "deferred": moa.SourceError("fixture", retryable=True),
           "throttled": moa.SourceError("fixture", retryable=True, throttled=True),
           "unknown": http.HttpFailure("fixture", retryable=True), "fatal": moa.SourceError("fixture")}[name]


class PropertyTests(unittest.TestCase):
    @settings(max_examples=500)
    @given(BODY, st.sampled_from([200, 304, 408, 429, 498, 500, 503]) | st.integers(100, 599), st.none() | st.text(max_size=12))
    def test_any_reply_is_a_known_outcome_or_a_source_error(self, body, status, retry_after):
        try:
            result, longitude, latitude, provider = moa.parse_address(http.HttpReply(status, body, retry_after), ADDRESS)
        except moa.SourceError:
            return
        self.assertIn(result, {"matched", "no_match", "review"})
        self.assertEqual(status, 200)
        if result == "matched":
            self.assertTrue(115 <= longitude <= 128 and 18 <= latitude <= 28)
            self.assertEqual(moa.normalize_address(json.loads(body)["address"]), ADDRESS)
        else:
            self.assertEqual((longitude, latitude, provider), (None, None, None))

    @given(st.integers(315532800, 4102444800))  # 1980 to 2100: Asia/Taipei stays UTC+8 throughout
    def test_quota_day_is_the_asia_taipei_calendar_day(self, epoch):
        taipei = datetime.fromtimestamp(epoch, ZoneInfo("Asia/Taipei")).date()
        self.assertEqual(moa.quota_day(epoch), (taipei - date(1970, 1, 1)).days)

    @settings(max_examples=60, deadline=None)
    @given(st.integers(1, 5), st.integers(1, 3), OUTCOMES)
    def test_any_outcome_sequence_keeps_quota_and_row_states_consistent(self, count, cap, outcomes):
        addresses = [f"臺北市中山區樣本路{i}號" for i in range(1, count + 1)]
        queue, calls, clock = iter(outcomes), [], Clock()

        def lookup(kind, address):
            name = next(queue, "no_match")
            calls.append((address, name))
            return outcome(name)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with moa.open_writer(root / "state" / "state.sqlite3") as db:
                moa.prepare(db, [write_main(root, "a", [(str(i), address) for i, address in enumerate(addresses)])])
                try:
                    drained = moa.run_queue(db, lookup, cap=cap, interval=3, wait=clock.wait, clock=clock)
                except (moa.SourceError, http.HttpFailure):
                    drained = None  # a non-retryable failure stops the worker after its checkpoint
                usage = [attempts for (attempts,) in db.execute("SELECT attempts FROM daily_usage")]
                rows = {query: (status, retries) for query, status, retries in
                        db.execute("SELECT query, status, retries FROM locations")}
        # Each request is debited before it is sent, and no Asia/Taipei day goes over the cap.
        self.assertEqual(sum(usage), len(calls))
        self.assertLessEqual(max(usage, default=0), cap)
        self.assertEqual(drained, None if calls and calls[-1][1] == "fatal" else True)
        for address in addresses:
            seen = [name for called, name in calls if called == address]
            status, retries = rows[address]
            self.assertLessEqual(retries, moa.MAX_RETRIES)
            # A row is asked again only after a retryable outcome.
            self.assertTrue(all(name in ("deferred", "throttled") for name in seen[:-1]))
            expected = FINAL.get(seen[-1], "pending") if seen else "pending"
            if seen and seen.count("deferred") >= moa.MAX_RETRIES:
                expected = "unknown"
            self.assertEqual(status, expected)
