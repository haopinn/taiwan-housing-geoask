"""資料進來｜同一來源的每則新聞或公告只存一次，保留第一次看到的版本；一個來源壞掉不影響其他來源，可能漏收時會標示。"""
import contextlib
import io
import json
import re
import sqlite3
import stat
import tempfile
import unittest
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from xml.sax.saxutils import escape

from hypothesis import example, given, settings, strategies as st

from scripts import fetch_news_rss as news


NOW = datetime(2026, 12, 21, 4, 0, tzinfo=timezone.utc)
OLD = "Mon, 14 Dec 2026 02:00:00 GMT"
FEEDS = {"cna_local", "cna_finance", "ettoday_house", "moi_news", "taipei_bulletin", "ntpc_renewal", "cbc_press"}
CSV_HEADER = '\ufeff"title","pubDate","source","description","link"\n'


def item(title="標題", link="https://example.invalid/1", guid=None, date=OLD, summary="摘要"):
    parts = {"title": title, "link": link, "guid": guid, "pubDate": date, "description": summary}
    return "<item>" + "".join(f"<{k}>{escape(v)}</{k}>" for k, v in parts.items() if v is not None) + "</item>"


def rss(*items):
    return ('\ufeff<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel><title>頻道</title>'
            + "".join(items) + "</channel></rss>").encode()


def ntpc(*rows):
    return (CSV_HEADER + "".join(rows)).encode()


NTPC_ROW = '"公告,含逗號","12/17/2026 00:00:00 GMT","來源","第一行\n第二行","https://example.invalid/n1"\n'


def source(**overrides):
    """A fake fetch: every feed returns one good item unless overridden with a body or an exception."""
    def get(url, timeout=None):
        feed = next(name for name, value in news.FEEDS.items() if value == url)
        default = ntpc(NTPC_ROW) if feed == "ntpc_renewal" else rss(item(title="都市更新公告"))
        body = overrides.get(feed, default)
        if isinstance(body, Exception):
            raise body
        return body
    return get


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "news" / "rss.sqlite"
        # No test may reach the network, even one that forgets to pass a fake source.
        blocked = mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used in a test"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def collect(self, now=NOW, **overrides):
        return {row["feed"]: row for row in news.collect(self.db, source(**overrides), now)}

    def rows(self, sql, *args):
        with contextlib.closing(sqlite3.connect(self.db)) as db:
            return db.execute(sql, args).fetchall()

    def items(self, feed):
        return self.rows("SELECT key, title, summary, link, published_at, first_seen_at FROM items "
                         "WHERE feed = ? ORDER BY key", feed)


class CollectTests(Base):
    def test_feed_list(self):
        self.assertEqual(set(news.FEEDS), FEEDS)
        self.assertTrue(all(url.startswith("https://") for url in news.FEEDS.values()))
        self.assertEqual(set(news.KEEP), {"taipei_bulletin"})

    def test_exact_row_and_counts(self):
        body = rss(item("標題", "https://example.invalid/a", "A/1", "Mon,21 Dec 2026 10:10:00  +0800", "<p>內文 &amp;</p>"))
        result = self.collect(ettoday_house=body)
        self.assertEqual(self.items("ettoday_house"), [
            ("A/1", "標題", "<p>內文 &amp;</p>", "https://example.invalid/a",
             "2026-12-21T02:10:00+00:00", "2026-12-21T04:00:00+00:00")])
        counts = {k: result["ettoday_house"][k] for k in ("total", "new", "known", "skipped", "invalid", "error")}
        self.assertEqual(counts, dict(total=1, new=1, known=0, skipped=0, invalid=0, error=None))
        self.assertEqual({name for name, row in result.items() if row["error"] is None}, FEEDS)

    def test_ntpc_csv(self):
        self.collect()
        [(_, title, summary, link, published, _)] = self.items("ntpc_renewal")
        self.assertEqual((title, summary, link, published),
                         ("公告,含逗號", "第一行\n第二行", "https://example.invalid/n1", "2026-12-17T00:00:00+00:00"))

    def test_items_sharing_one_link_are_all_kept(self):
        body = rss(item("甲案都市更新", "https://example.invalid/same"), item("乙案都市更新", "https://example.invalid/same"))
        self.assertEqual(self.collect(taipei_bulletin=body)["taipei_bulletin"]["new"], 2)
        self.assertEqual({row[1] for row in self.items("taipei_bulletin")}, {"甲案都市更新", "乙案都市更新"})

    def test_same_guid_in_two_feeds_is_two_rows(self):
        self.collect(cna_local=rss(item(guid="A/1")), cna_finance=rss(item(guid="A/1")))
        self.assertEqual(self.rows("SELECT count(*) FROM items WHERE key = 'A/1'"), [(2,)])

    def test_unrelated_taipei_notices_are_counted_but_never_written(self):
        kept = ["都市更新", "都更", "都市計畫", "都市設計", "徵收", "重劃", "地上權", "容積", "危老"]
        body = rss(*(item(f"某案{word}公告") for word in kept), item("某人死亡公告", summary="不應落地的內文"))
        row = self.collect(taipei_bulletin=body)["taipei_bulletin"]
        self.assertEqual((row["total"], row["new"], row["skipped"], row["error"]), (10, 9, 1, None))
        stored = self.db.read_bytes()
        self.assertNotIn("某人死亡公告".encode(), stored)
        self.assertNotIn("不應落地的內文".encode(), stored)

    def test_rerun_adds_nothing_and_keeps_the_first_version(self):
        first = rss(item("原標題", guid="A/1", summary="原摘要"))
        self.collect(cna_local=first)
        before = self.rows("SELECT * FROM items ORDER BY feed, key")
        again = self.collect(NOW + timedelta(hours=24), cna_local=first)
        self.assertEqual(set(again), FEEDS)
        self.assertEqual({(row["new"], row["known"]) for row in again.values()}, {(0, 1)})
        self.collect(NOW + timedelta(hours=48), cna_local=rss(item("改過的標題", guid="A/1", summary="改過")))
        self.assertEqual(self.rows("SELECT * FROM items ORDER BY feed, key"), before)
        self.assertEqual(self.rows("SELECT count(*) FROM fetches"), [(3 * len(FEEDS),)])

    def test_feeds_with_months_of_history_are_asked_once_a_day_and_every_hour_while_they_fail(self):
        asked = []

        def get(url, timeout):
            feed = next(name for name, value in news.FEEDS.items() if value == url)
            asked.append((feed, timeout))
            return source(cbc_press=TimeoutError())(url)
        for hours in (0, 1, 22, 23, 24):
            news.collect(self.db, get, NOW + timedelta(hours=hours))
        daily = {"cbc_press", "ntpc_renewal"}
        self.assertEqual({feed: sum(name == feed for name, _ in asked) for feed in FEEDS},
                         {feed: 2 if feed == "ntpc_renewal" else 5 for feed in FEEDS})
        self.assertEqual({(feed, timeout) for feed, timeout in asked}, {(feed, 120 if feed in daily else 30) for feed in FEEDS})

    def test_store_is_private(self):
        self.collect()
        self.assertEqual(stat.S_IMODE(self.db.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.db.parent.stat().st_mode), 0o700)


class FailureTests(Base):
    def assert_only_failed(self, feed, body, error, stored=0):
        result = self.collect(**{feed: body})
        self.assertEqual(result[feed]["error"], error)
        self.assertEqual({name for name, row in result.items() if row["error"]}, {feed})
        self.assertEqual(len(self.items(feed)), stored)
        for other in FEEDS - {feed}:
            self.assertEqual(len(self.items(other)), 1, other)
        self.assertEqual(self.rows("SELECT error FROM fetches WHERE feed = ?", feed), [(error,)])
        return result[feed]

    def test_timeout(self):
        self.assert_only_failed("cna_local", TimeoutError("timed out"), "TimeoutError")

    def test_http_error(self):
        error = urllib.error.HTTPError("https://example.invalid/x", 503, "busy", {}, None)
        self.assert_only_failed("cna_local", error, "HTTPError 503")

    def test_error_text_never_carries_the_url(self):
        self.assert_only_failed("moi_news", ValueError("https://example.invalid/secret"), "ValueError")

    def test_malformed_xml(self):
        self.assert_only_failed("moi_news", b"<rss><channel><item>", "ParseError")

    def test_empty_feed(self):
        self.assert_only_failed("cbc_press", rss(), "empty feed")

    def test_empty_csv(self):
        self.assert_only_failed("ntpc_renewal", ntpc(), "empty feed")

    def test_csv_without_the_expected_columns(self):
        self.assert_only_failed("ntpc_renewal", b'"title","date"\n"a","b"\n', "missing columns")

    def test_every_item_blank_like_the_udn_feed(self):
        row = self.assert_only_failed("ettoday_house", rss(item("", ""), item(" ", " ")), "2 without title or link")
        self.assertEqual((row["total"], row["invalid"], row["new"]), (2, 2, 0))

    def test_one_blank_item_does_not_lose_the_good_one(self):
        self.assert_only_failed("ettoday_house", rss(item("好的", guid="g"), item("沒有連結", None)),
                                "1 without title or link", stored=1)

    def test_bad_or_zoneless_date_is_stored_without_a_date(self):
        body = rss(item("甲", guid="1", date="昨天"), item("乙", guid="2", date="Mon, 14 Dec 2026 02:00:00"),
                   item("丙", guid="3", date=None), item("丁", guid="4"))
        self.assert_only_failed("moi_news", body, "3 bad dates", stored=4)
        self.assertEqual([row[4] for row in self.items("moi_news")], [None, None, None, "2026-12-14T02:00:00+00:00"])

    def test_gap_when_no_item_was_seen_before(self):
        self.collect()
        self.collect(NOW + timedelta(hours=3), cna_local=TimeoutError())  # a failed fetch neither sets nor clears a gap
        # Published before the last good fetch but shown only now: feeds lag, so times cannot prove coverage.
        late = rss(item("新", guid="n", date="Mon, 21 Dec 2026 03:30:00 GMT"))
        result = self.collect(NOW + timedelta(hours=6), cna_local=late)
        self.assertEqual({name: row["error"] for name, row in result.items() if row["error"]}, {"cna_local": "gap"})
        self.assertIn("新", {row[1] for row in self.items("cna_local")})
        again = self.collect(NOW + timedelta(hours=9), cna_local=late)
        self.assertIsNone(again["cna_local"]["error"])

    def test_no_gap_when_one_item_was_seen_before_or_all_are_skipped(self):
        self.collect()
        overlap = rss(item("新", guid="n", date="Mon, 21 Dec 2026 05:00:00 GMT"), item(title="都市更新公告"))
        result = self.collect(NOW + timedelta(hours=3), cna_local=overlap, taipei_bulletin=rss(item("無關公告")))
        self.assertEqual((result["cna_local"]["new"], result["cna_local"]["known"]), (1, 1))
        self.assertEqual({row["error"] for row in result.values()}, {None})


class Response(io.BytesIO):
    def __init__(self, body, status=200, missing=0):
        super().__init__(body)
        self.status = status
        self.length = missing  # http.client: bytes still owed after the read; None when chunked


class CommandTests(Base):
    def run_main(self, **overrides):
        get, requests = source(**overrides), []

        def urlopen(request, timeout=None):
            requests.append((request, timeout))
            return Response(get(request.full_url))

        out = io.StringIO()
        with mock.patch("urllib.request.urlopen", urlopen), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(out):
            code = news.main(["--db", str(self.db)])
        *lines, summary = out.getvalue().splitlines()
        return code, lines, json.loads(summary), requests

    def test_success_prints_one_line_per_feed(self):
        code, lines, summary, requests = self.run_main()
        self.assertEqual(code, 0)
        self.assertEqual({line.split()[0]: line.split()[1:] for line in lines},
                         {feed: ["total=1", "new=1", "known=0", "skipped=0", "invalid=0"] for feed in FEEDS})
        self.assertEqual(summary, {"event": "crawler_run", "new": len(FEEDS),
                                   "feeds": {feed: {"new": 1, "error": None, "daily": feed in {"cbc_press", "ntpc_renewal"}}
                                             for feed in FEEDS}})
        self.assertEqual({timeout for _, timeout in requests}, {30, 120})
        self.assertEqual({request.get_header("User-agent") for request, _ in requests}, {"rss-fetch/1.0"})

    def test_a_daily_feed_reports_its_failure_without_failing_the_run(self):
        code, lines, summary, _ = self.run_main(cbc_press=TimeoutError())
        self.assertEqual(code, 0)
        self.assertIn("cbc_press        FAILED TimeoutError", lines)
        self.assertEqual(summary["feeds"]["cbc_press"], {"new": 0, "error": "TimeoutError", "daily": True})

    def test_failure_exits_nonzero_without_leaking_content(self):
        code, printed, summary, _ = self.run_main(cna_local=TimeoutError("https://example.invalid/t"),
                                     moi_news=rss(item("機密標題", guid="1"), item("", guid="2")))
        self.assertEqual(code, 1)
        lines = {line.split()[0]: line.split(maxsplit=1)[1] for line in printed}
        self.assertEqual(lines["cna_local"], "FAILED TimeoutError")
        self.assertEqual(lines["moi_news"],
                         "total=2 new=1 known=0 skipped=0 invalid=1 FAILED 1 without title or link")
        self.assertEqual(len(lines), len(FEEDS))
        self.assertEqual({feed: row["error"] for feed, row in summary["feeds"].items() if row["error"]},
                         {"cna_local": "TimeoutError", "moi_news": "1 without title or link"})
        self.assertIsNone(re.search(r"https?:|機密標題|摘要", "\n".join(printed) + json.dumps(summary, ensure_ascii=False)))

    def test_fetch_rejects_a_body_cut_short(self):
        with mock.patch("urllib.request.urlopen", lambda *a, **k: Response(b"half", missing=4)):
            self.assertRaises(ValueError, news.fetch, "https://example.invalid")
        with mock.patch("urllib.request.urlopen", lambda *a, **k: Response(b"all", missing=None)):
            self.assertEqual(news.fetch("https://example.invalid"), b"all")

    def test_fetch_rejects_oversized_and_non_200_responses(self):
        with mock.patch.object(news, "MAX_BYTES", 10):
            with mock.patch("urllib.request.urlopen", lambda *a, **k: Response(b"x" * 10)):
                self.assertEqual(news.fetch("https://example.invalid"), b"x" * 10)
            with mock.patch("urllib.request.urlopen", lambda *a, **k: Response(b"x" * 11)):
                self.assertRaises(ValueError, news.fetch, "https://example.invalid")
        with mock.patch("urllib.request.urlopen", lambda *a, **k: Response(b"x", 206)):
            self.assertRaises(ValueError, news.fetch, "https://example.invalid")


# (guid or None, link number, title); guid items are keyed by guid, the rest by link and title together.
ENTRY = st.tuples(st.one_of(st.none(), st.integers(0, 3)), st.integers(0, 2), st.sampled_from("甲乙丙"))


class StoreProperties(unittest.TestCase):
    @settings(max_examples=60, deadline=None)
    @given(st.lists(st.tuples(st.integers(1, 24), st.sampled_from(["good", "bad date", "empty", "error"])), min_size=1, max_size=12))
    @example([(1, "error"), (1, "good"), (22, "good"), (1, "good")])
    def test_a_daily_feed_is_asked_until_it_answers_then_left_alone_for_23_hours(self, runs):
        bodies = {"good": rss(item()), "bad date": rss(item(date="?")), "empty": rss()}
        now, answered = NOW, None
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(news.FEEDS, {"cbc_press": "https://example.invalid/feed"}, clear=True):
            for hours, outcome in runs:
                now += timedelta(hours=hours)
                due = answered is None or now - answered >= timedelta(hours=23)
                get = mock.Mock(side_effect=[bodies.get(outcome, TimeoutError())])
                news.collect(Path(folder) / "rss.sqlite", get, now)
                self.assertEqual(get.call_count, int(due))
                if due and outcome in ("good", "bad date"):
                    answered = now

    @settings(max_examples=60, deadline=None)
    @given(st.lists(st.lists(ENTRY, min_size=1, max_size=6), min_size=1, max_size=5))
    def test_each_distinct_item_is_stored_once_as_first_seen(self, snapshots):
        expected = {}
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(news.FEEDS, {"cna_local": "https://example.invalid/feed"}, clear=True):
            db_path = Path(folder) / "rss.sqlite"
            for step, snapshot in enumerate(snapshots):
                now = NOW + timedelta(hours=3 * step)
                body = rss(*(item(title, f"https://example.invalid/{link}", None if guid is None else f"G{guid}")
                             for guid, link, title in snapshot))
                known_before = len(expected)
                for guid, link, title in snapshot:
                    identity = ("link", link, title) if guid is None else ("guid", guid)
                    expected.setdefault(identity, (title, f"https://example.invalid/{link}", now.isoformat()))
                [row] = news.collect(db_path, lambda url, timeout: body, now)
                self.assertEqual(row["new"], len(expected) - known_before)
                self.assertEqual(row["new"] + row["known"] + row["skipped"] + row["invalid"], len(snapshot))
            with contextlib.closing(sqlite3.connect(db_path)) as db:
                stored = db.execute("SELECT title, link, first_seen_at FROM items").fetchall()
        self.assertEqual(sorted(stored), sorted(expected.values()))

    @given(st.text(st.characters(exclude_categories=("C", "Z")), min_size=1), st.text(st.characters(exclude_categories=("C", "Z"))))
    def test_text_survives_parsing(self, title, summary):
        [row] = news.parse("moi_news", rss(item(title, summary=summary)))
        self.assertEqual((row["title"], row["summary"]), (title, summary))

    @given(st.one_of(
        st.text(st.characters(exclude_categories=("C",))),
        st.builds("Mon, {:02d} {} {:04d} {:02d}:00:00 {}{:04d}".format, st.integers(0, 32), st.sampled_from(["Jan", "Dec"]),
                  st.integers(0, 9999), st.integers(0, 25), st.sampled_from("+-"), st.integers(0, 9999))))
    @example("Fri, 31 Dec 9999 23:00:00 -0800")
    def test_no_date_text_can_fail_a_whole_feed(self, date):
        for feed, body in (("moi_news", rss(item(date=date))),
                           ("ntpc_renewal", ntpc('"t","{}","s","d","https://example.invalid/1"\n'.format(date.replace('"', '""'))))):
            [row] = news.parse(feed, body)
            if row["published_at"] is not None:
                self.assertEqual(datetime.fromisoformat(row["published_at"]).utcoffset(), timedelta(0))
