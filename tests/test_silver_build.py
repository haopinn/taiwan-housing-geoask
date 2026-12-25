"""成交底表｜dbt 算出的成交底表與凍結的舊 Python 結果逐列一致，同一份輸入重建會得到相同結果；建置失敗不會換掉使用中的版本；每日新批次只給網站用，不進估價訓練。

P2a Silver: the dbt deal book reproduces the Python deal book row for row, on edge cases chosen to break it.
"""
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import polars as pl
import pytest

pytest.importorskip("dbt")
pytest.importorskip("geopandas")

from app.analysis_query import DEAL_SCHEMA, DealBook  # noqa: E402
from app.silver import load_silver, load_training  # noqa: E402
from scripts import build_silver  # noqa: E402
from scripts.build_silver import build, current_build, prune  # noqa: E402
from scripts.geocode_moa_locations import classify, location_key  # noqa: E402
from scripts.moa_villages import BuildError, load_boundary  # noqa: E402
from scripts.pin_valuation_data import _TO_3826  # noqa: E402
from test_p0b_data import P_V1, P_V2, boundary as make_boundary, wgs  # noqa: E402

AS_OF = date(2024, 6, 30)
PING = 400 / 121
# Release capture days in Asia/Taipei: A and B are public by AS_OF, C only after it.
CAPTURED = {"A": "2024-03-31T16:00:00+00:00", "B": "2024-04-30T16:00:00+00:00", "C": "2024-07-14T16:00:00+00:00"}


def sale(row_id, record, **changes):
    """A 臺北市 high-rise home without parking: 40 ping for 20,000,000 is 50 萬元/坪."""
    return {"source_row_id": row_id, "source_area_description": "臺北市不動產買賣", "鄉鎮市區": "信義區",
            "交易標的": "房地(土地+建物)", "主要用途": "住家用", "建物型態": "住宅大樓(11層含以上有電梯)",
            "交易年月日": "1130315", "編號": record, "總價元": "20000000", "建物移轉總面積平方公尺": str(40 * PING),
            "車位總價元": "0", "車位移轉總面積平方公尺": "0", "建築完成年月": "1000101", "建物現況格局-房": "3",
            "備註": "", "解約情形": "", "土地位置建物門牌": f"臺北市信義區松仁路{row_id}號", **changes}


def lease(row_id, record, **changes):
    return {"source_row_id": row_id, "source_area_description": "臺北市不動產租賃", "鄉鎮市區": "信義區",
            "交易標的": "租賃房屋", "主要用途": "住家用", "建物型態": "住宅大樓(11層含以上有電梯)",
            "租賃年月日": "1130301", "建築完成年月": "1050801", "建物總面積平方公尺": str(28 * PING),
            "建物現況格局-房": "3", "總額元": "25000", "備註": "", "編號": record, "出租型態": "整棟(戶)出租",
            "租賃住宅服務": "", **changes}


ZONED = {"都市土地使用分區": "住", "非都市土地使用分區": "", "非都市土地使用編定": ""}
# Release B carries the zoning columns, release A does not (a file without them adds NULLs, never an error).
B_ZONES = {"21": {**ZONED, "都市土地使用分區": "都市：其他:第參種商業區(原屬第參種住宅區)。"},
           "22": {"都市土地使用分區": "", "非都市土地使用分區": "鄉村區", "非都市土地使用編定": "乙種建築用地"},
           "23": {"都市土地使用分區": " \u3000", "非都市土地使用分區": "", "非都市土地使用編定": ""}}
# Release B also carries the floor columns; the sales of release A do not.
B_FLOORS = {"21": {"移轉層次": "八層，陽台", "總樓層數": "十五層"}, "22": {"移轉層次": "二十層", "總樓層數": "十五層"},
            "23": {"移轉層次": "地下一層", "總樓層數": "12"}}


PARKING = {"交易標的": "房地(土地+建物)+車位", "總價元": "12000000", "建物移轉總面積平方公尺": "100",
           "車位總價元": "2000000", "車位移轉總面積平方公尺": "20"}
SALES = {
    "A": [sale("1", "0001", **PARKING),
          sale("2", "0002"),
          sale("3", "0003", 總價元="10000000"),
          sale("4", "0004"),
          sale("5", "0005", 總價元="300000", 建物移轉總面積平方公尺=str(20 * PING)),           # 1.5 萬元/坪
          sale("6", "0006", 車位總價元="", 車位移轉總面積平方公尺=""),                         # no parking: blank is 0
          sale("7", "0007", 交易標的="房地(土地+建物)+車位", 車位總價元="", 車位移轉總面積平方公尺=""),
          sale("8", "0008", source_area_description="台北市不動產買賣", 鄉鎮市區="\u3000信義區\u3000"),
          sale("10", "0010", 建築完成年月="1150101"),                                      # completed after the trade
          sale("11", "0011", source_area_description="桃園市不動產買賣", 鄉鎮市區="中壢區"),
          sale("12", "0012", source_area_description="澎湖縣不動產買賣", 鄉鎮市區="馬公市"),
          sale("13", "0013", 建物型態="公寓(5樓含以下無電梯)"),
          sale("14", "0014", 建物型態="店面(店鋪)"),
          sale("15", "0015", 總價元="20_000_000", 建物移轉總面積平方公尺="１３２.２３１４０４９５８６７７"),
          sale("16", "0016", 交易年月日="1130230"),
          sale("17", ""),
          sale("18", "0018"),
          sale("19", "0019", **{"建物現況格局-房": "", "建築完成年月": ""})],
    "B": [sale("1", "0001", **PARKING, **ZONED, 移轉層次="四層", 總樓層數="十層"),
          sale("2", "0002", 備註="\u3000親友間交易"),
          sale("3", "0003", 總價元="10500000"),
          sale("4", "0004", 解約情形="113年5月解約"),
          sale("20", "0020", 總價元="20000000", 備註="債務抵償"),
          *(sale(str(i), f"00{i}", 鄉鎮市區="中正區", 土地位置建物門牌=f"臺北市中正區仁愛路一段{i}號", **B_ZONES[str(i)],
                 **B_FLOORS[str(i)])
            for i in (21, 22, 23))],
    "C": [sale("9", "0009"),
          sale("18", "0018", 備註="特殊關係")],                                           # flags 0018 though C is future
}
PRESALES = {"A": [{k: v for k, v in sale("p1", "P001", 建築完成年月="", 鄉鎮市區="中正區",
                                          土地位置建物門牌="臺北市中正區仁愛路一段99號", 移轉層次="三層",
                                          總樓層數="十層").items() if k != "建築完成年月"},
                  {k: v for k, v in sale("p2", "P002", 總價元="100000").items() if k != "建築完成年月"}]}
RENTS = {"A": [lease("c1", "L001", 租賃層次="五層", 總樓層數="7"), lease("c2", "L002", 出租型態="分租套房"),
               lease("c3", "L003", 租賃住宅服務="社會住宅包租代管"), lease("c5", "L005", 總額元="168000")],
         "B": [lease("c1", "L001", 租賃層次="六層", 總樓層數="7")]}         # respelled later: still the same lease
# An old lease file: no lease type, though it has zoning. The zoning columns must not make it a verified lease.
OLD_RENTS = {"B": [{k: v for k, v in lease("c4", "L004", **ZONED).items() if k not in ("出租型態", "租賃住宅服務")}]}


def key(address, district="中正區"):
    return location_key(*classify(address, "臺北市", district))


def moa_state(tmp_path, releases, sha):
    """Queue links for release A; history rows of release B and the presale register reuse current matches."""
    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    state = private / "state.sqlite3"
    a, b = wgs(*P_V1), wgs(*P_V2)
    live, late = 1718000000.0, 1735000000.0        # 2024-06-10 and 2024-12-24 in Asia/Taipei
    locations = [  # key, status, point, checked, query
        ("k1", "matched", a, live, "臺北市信義區松仁路1號"), ("k6", "matched", b, live, "臺北市信義區松仁路6號"),
        ("k11", "matched", a, live, "桃園市中壢區中正路11號"), ("k13", "pending", (None, None), None, ""),
        ("k30", "matched", a, live, "臺北市信義區松仁路30號"),           # a fifth address on point a: a road centre
        (key("臺北市中正區仁愛路一段21號"), "matched", a, live, "臺北市中正區仁愛路一段21號"),
        (key("臺北市中正區仁愛路一段22號"), "matched", b, live, "臺北市中正區仁愛路一段22號"),
        (key("臺北市中正區仁愛路一段23號"), "matched", a, late, "臺北市中正區仁愛路一段23號"),
        (key("臺北市中正區仁愛路一段99號"), "matched", b, live, "臺北市中正區仁愛路一段99號")]
    villages = {key("臺北市中正區仁愛路一段21號"): ("1000101001", "assigned", a),
                key("臺北市中正區仁愛路一段22號"): ("1000102001", "no_hit", b),          # not usable for history
                key("臺北市中正區仁愛路一段23號"): ("1000101001", "assigned", a),        # checked after AS_OF
                key("臺北市中正區仁愛路一段99號"): ("1000101001", "assigned", b),
                "k1": ("1000101001", "assigned", a)}
    with closing(sqlite3.connect(state)) as db, db:
        db.executescript("""
            CREATE TABLE request_gate (id INTEGER PRIMARY KEY);
            CREATE TABLE source_links (source_release_id TEXT, source_row_id TEXT, location_key TEXT,
                PRIMARY KEY (source_release_id, source_row_id));
            CREATE TABLE locations (location_key TEXT PRIMARY KEY, method TEXT, status TEXT,
                longitude REAL, latitude REAL, checked_epoch REAL, query TEXT);
            CREATE TABLE location_villages (location_key TEXT, boundary_sha256 TEXT, longitude REAL, latitude REAL,
                village_code TEXT, status TEXT);
        """)
        for k, status, (lon, lat), checked, query in locations:
            db.execute("INSERT INTO locations VALUES (?, 'address', ?, ?, ?, ?, ?)", (k, status, lon, lat, checked, query))
        for k, (code, status, (lon, lat)) in villages.items():
            db.execute("INSERT INTO location_villages VALUES (?, ?, ?, ?, ?, ?)", (k, sha, lon, lat, code, status))
        for row in ("1", "6", "11", "13"):
            db.execute("INSERT INTO source_links VALUES (?, ?, ?)", (releases["A"], row, f"k{row}"))
    return state


def world(tmp_path):
    archives, releases = [], {}
    for name, stamp in CAPTURED.items():
        payload = f"archive {name}".encode()
        digest = hashlib.sha256(payload).hexdigest()
        archive = tmp_path / "raw" / f"sha256-{digest}.zip"
        archive.parent.mkdir(exist_ok=True)
        archive.write_bytes(payload)
        archive.with_suffix(".json").write_text(json.dumps({"downloaded_at_utc": stamp, "sha256": digest}))
        archives.append(archive)
        releases[name] = archive.stem

    def files(kind, batches):
        paths = []
        for name, rows in batches.items():
            path = tmp_path / kind / releases[name] / "main.parquet"
            path.parent.mkdir(parents=True)
            frame = pl.DataFrame([{**r, "source_release_id": releases[name]} for r in rows])
            frame.select(pl.all().cast(pl.String)).write_parquet(path)
            paths.append(path)
        return paths

    sales = files("sales", SALES)
    rents = files("rent", RENTS) + files("rent-old", OLD_RENTS)
    presales = files("presale", PRESALES)
    boundary = load_boundary(make_boundary(tmp_path / "boundary"))
    state = moa_state(tmp_path, releases, boundary.sha)
    history = [p for p in sales if p.parent.name == releases["B"]] + presales
    return {"sales": sales, "presale": presales, "rent": rents, "history": history}, archives, state, boundary


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("silver")
    sources, archives, state, boundary = world(tmp_path)
    options = {"archives": archives, "update_current": False, "threads": 1, "state": state, "boundary": boundary}
    app = build("app", AS_OF, tmp_path / "out", sources=sources, **options)
    training = build("training", AS_OF, tmp_path / "out", sources={**sources, "history": []}, **options)
    return sources, archives, app, training, state, boundary


def mart(build_dir, name):
    return pl.read_parquet(build_dir / f"{name}.parquet")


GOLDEN = json.loads((Path(__file__).parent / "silver_golden.json").read_text(encoding="utf-8"))
DATES = {"trade_date"}


def golden(name, columns=None):
    rows = [{k: date.fromisoformat(v) if k in DATES and v else v for k, v in r.items()} for r in GOLDEN[name]]
    return rows if columns is None else [{k: r[k] for k in columns} for r in rows]


def silver_book(mains, archives, as_of, counties=None, rents=(), clean=True, *, presales=None) -> DealBook:
    """The deal book of a real dbt build of these files, called the way load_book was.

    presales given selects the app profile (reported leases kept); none selects training (verified leases only).
    """
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        private = root / "private"
        private.mkdir(mode=0o700)
        state = private / "state.sqlite3"
        with closing(sqlite3.connect(state)) as db, db:
            db.executescript("""CREATE TABLE request_gate (id INTEGER PRIMARY KEY);
                CREATE TABLE source_links (source_release_id TEXT, source_row_id TEXT, location_key TEXT);
                CREATE TABLE locations (location_key TEXT, method TEXT, status TEXT, longitude REAL, latitude REAL,
                    checked_epoch REAL);""")
        built = build("app" if presales is not None else "training", as_of, root / "out", archives=archives,
                      sources={"sales": list(mains), "presale": list(presales or []), "rent": list(rents), "history": []},
                      update_current=False, threads=1, state=state, docs=False,
                      boundary=load_boundary(make_boundary(root / "boundary")))
        book = load_silver(built).book if clean else load_training(built)[1]
    if counties is not None:
        deals = book.deals.filter(pl.col("county").is_in(list(counties)))
        book = DealBook(deals=deals, members=book.members.join(deals.select("deal_id"), on="deal_id"),
                        excluded=book.excluded.filter(pl.col("county").is_in(list(counties))),
                        releases=book.releases, captured_on=book.captured_on)
    return book


def same(dbt_frame, python_frame, keys):
    """Equal as row sets, every column exact (floats included)."""
    left = dbt_frame.select(python_frame.columns).sort(keys)
    right = python_frame.sort(keys)
    assert left.schema == right.schema
    assert left.to_dicts() == right.to_dicts()


def test_app_build_equals_the_frozen_python_deal_book(built):
    """tests/silver_golden.json is load_book's output on this fixture, frozen before the Python path was deleted."""
    _, _, app, *_ = built
    columns = list(GOLDEN["deals"][0])
    assert mart(app, "fct_deals").select(columns).to_dicts() == golden("deals")
    assert mart(app, "fct_deal_members").to_dicts() == golden("members")
    assert mart(app, "fct_deal_exclusions").to_dicts() == golden("excluded")
    manifest = json.loads((app / "manifest.json").read_text())
    assert manifest["status"] == "passed" and manifest["archives"] == {"releases": GOLDEN["releases"],
                                                                       "captured_on": GOLDEN["captured_on"]}
    assert manifest["lineage_docs"] == "dbt-target/index.html" and (app / "dbt-target" / "index.html").is_file()


def test_training_build_keeps_verified_leases_and_the_presale_registers(built):
    """Training reads the app's presale registers but only verified whole-home leases (decided 2026-12-18)."""
    _, _, app, training, *_ = built
    app_deals = mart(app, "fct_deals")
    reported = set(app_deals.filter(pl.col("kind") == "rent_reported")["record_id"])
    assert reported == {"L002", "L003", "L004"}
    assert set(mart(training, "fct_deals")["record_id"]) == set(app_deals["record_id"]) - reported
    columns = list(GOLDEN["uncleaned_deals"][0])
    assert mart(training, "fct_deals_uncleaned").select(columns).to_dicts() == golden("uncleaned_deals")
    assert mart(training, "fct_deal_members_uncleaned").to_dicts() == golden("uncleaned_members")


def test_hand_worked_rows(built):
    _, _, app, *_ = built
    deals = {r["record_id"]: r for r in mart(app, "fct_deals").to_dicts()}
    first = deals["0001"]   # 12,000,000 - 2,000,000 over 80 m² = 24.2 ping
    assert (first["trade_date"], first["area_ping"], first["age_years"], first["total_wan"]) == (
        date(2024, 3, 15), 24.2, 13.0, 1200.0)
    # 10,000,000 / 24.2 / 10,000 by hand; the code divides in two steps, so allow one ulp
    assert first["price_wan_ping"] == pytest.approx(1000 / 24.2, rel=1e-15)
    members = mart(app, "fct_deal_members").filter(pl.col("deal_id") == first["deal_id"])
    assert members.height == 2
    assert {"0006", "0011", "0013", "0015", "0019", "P001", "L001", "L002", "L003", "L004"} <= set(deals)
    for gone in ("0002", "0003", "0004", "0005", "0007", "0009", "0010", "0012", "0014", "0016", "0018", "0020"):
        assert gone not in deals, gone
    assert (deals["0008"]["county"], deals["0008"]["town"]) == ("臺北市", "信義區")
    assert deals["0015"]["price_wan_ping"] == pytest.approx(50.0) and deals["0013"]["building_type"] == "apartment"
    assert (deals["0019"]["rooms"], deals["0019"]["age_years"]) == (None, None)
    assert deals["P001"]["kind"] == "presale" and deals["L002"]["kind"] == deals["L004"]["kind"] == "rent_reported"
    excluded = mart(app, "fct_deal_exclusions")
    assert sorted(excluded["reason"].to_list()) == ["price_range", "price_range", "price_range", "special", "special",
                                                    "special"]


def test_deals_carry_the_zoning_of_the_release_row_that_won(built):
    _, _, app, training, *_ = built
    zones = {r["record_id"]: (r["urban_zone"], r["rural_zone"], r["land_use"], r["zone_group"])
             for r in mart(app, "fct_deals").to_dicts()}
    assert zones["0021"] == ("都市：其他:第參種商業區(原屬第參種住宅區)。", None, None, "commercial")
    assert zones["0022"] == (None, "鄉村區", "乙種建築用地", "non_urban")
    assert zones["0023"] == (None, None, None, None)                  # blank text is unknown, not "other"
    # 0001 is in release A without zoning and in B with it: still one deal, and the first release's row is kept as is
    assert zones["0001"] == (None, None, None, None)
    assert zones["L004"] == ("住", None, None, "residential") and zones["L001"][3] is None and zones["P001"][3] is None
    assert "L004" not in set(mart(training, "fct_deals")["record_id"])   # zoning does not verify a lease


def test_deals_carry_the_floors_of_the_release_row_that_won(built):
    _, _, app, training, *_ = built
    for build_dir in (app, training):
        deals = mart(build_dir, "fct_deals")
        assert deals.schema["floor"] == deals.schema["total_floors"] == pl.Int64
        floors = {record: (floor, total) for record, floor, total in
                  deals.select("record_id", "floor", "total_floors").iter_rows()}
        assert floors["0021"] == (8, 15) and floors["0023"] == (-1, 12) and floors["P001"] == (3, 10)
        assert floors["0022"] == (None, 15)              # above the roof: the floor is a typing error, the total is kept
        assert floors["0001"] == (None, None)            # release A won, and it has no floor columns
        assert floors["L001"] == (5, 7)                  # the later spelling is no conflict and does not replace the first
        assert floors["0006"] == (None, None)
    uncleaned = mart(training, "fct_deals_uncleaned")
    assert uncleaned.filter(pl.col("record_id") == "0021").select("floor", "total_floors").row(0) == (8, 15)


def test_only_training_reads_the_floors(built):
    _, _, app, training, *_ = built
    assert load_silver(app).book.deals.columns == list(DEAL_SCHEMA)          # the served book stays as small as it was
    book, uncleaned, _points = load_training(training)
    for deals in (book.deals, uncleaned.deals):
        assert deals.columns == [*DEAL_SCHEMA, "floor", "total_floors"]
        assert deals.schema["floor"] == deals.schema["total_floors"] == pl.Int64
        assert deals["floor"].drop_nulls().len() > 0


def test_the_build_checks_the_floors(built):
    _, _, app, *_ = built
    log = (app / "dbt-build.log").read_text()
    assert "PASS silver_floor_is_within_total" in log and "PASS silver_floors_are_mostly_filled" in log


@pytest.mark.parametrize(("rows", "filled", "fails"), [(2000, 0.90, True), (2000, 0.97, False), (20, 0.0, False)])
def test_the_filled_floor_check_fires_when_a_real_build_loses_the_column(rows, filled, fails):
    """A raw column renamed in the newest release would arrive as NULL; the check stops the build even though the older
    years are full, and leaves the tiny fixture alone."""
    path = Path(__file__).resolve().parents[1] / "dbt/tests/silver_floors_are_mostly_filled.sql"
    sql = path.read_text(encoding="utf-8").replace("{{ ref('fct_deals') }}", "deals")
    full = 100_000
    floors = [i < rows * filled for i in range(rows)] + [True] * full
    deals = pl.DataFrame({"kind": ["resale"] * (rows + full), "trade_date": [date(2026, 3, 1)] * rows + [date(2024, 3, 1)] * full,
                          "floor": [3 if has else None for has in floors], "total_floors": [9 if has else None for has in floors]},
                         schema={"kind": pl.String, "trade_date": pl.Date, "floor": pl.Int64, "total_floors": pl.Int64})
    with closing(duckdb.connect()) as con:
        con.register("deals", deals)
        assert bool(con.execute(sql).fetchall()) is fails


def test_release_dq_summary_counts_zoned_deals(built):
    _, _, app, *_ = built
    summary = mart(app, "dq_release_summary").sort("kind")
    assert dict(summary.select("kind", "zoned").rows()) == {"presale": 0, "rent": 0, "rent_reported": 1, "resale": 2}


def test_both_profiles_drop_sales_rows_that_are_presale_contracts(built):
    _, _, app, training, *_ = built
    for build_dir in (app, training):
        kinds = dict(mart(build_dir, "fct_deals").select("record_id", "kind").iter_rows())
        assert "0010" not in kinds and kinds["P001"] == "presale"
    assert dict(mart(training, "fct_deals_uncleaned").select("record_id", "kind").iter_rows())["0010"] == "presale"


def test_a_failed_build_never_moves_current(tmp_path):
    sources, archives, state, boundary = world(tmp_path)
    options = {"archives": archives, "update_current": True, "threads": 1, "state": state, "boundary": boundary}
    good = build("app", AS_OF, tmp_path / "out", sources=sources, **options)
    assert current_build(tmp_path / "out") == good
    broken = {**sources, "sales": [tmp_path / "missing" / "main.parquet"]}
    with pytest.raises(BuildError):
        build("app", AS_OF, tmp_path / "out", sources=broken, **options)
    assert current_build(tmp_path / "out") == good
    failed = [p for p in (tmp_path / "out").iterdir() if p.is_dir() and p != good]
    assert [json.loads((p / "manifest.json").read_text())["status"] for p in failed] == ["failed"]


def test_prune_keeps_the_newest_builds_current_and_recent_failures(tmp_path):
    now = datetime(2026, 12, 18, tzinfo=UTC)

    def made(name, status, days_ago):
        path = tmp_path / name
        path.mkdir()
        created = (now - timedelta(days=days_ago)).isoformat()
        (path / "manifest.json").write_text(json.dumps({"status": status, "created_at_utc": created}))
        return path

    passed = [made(f"2026120{i}T000000Z-app", "passed", 10 - i) for i in range(1, 10)]   # nine passed builds
    old_failure, recent_failure = made("20261214T000000Z-app", "failed", 4), made("20261216T000000Z-app", "failed", 2)
    (tmp_path / "CURRENT").write_text(passed[0].name + "\n")                          # the oldest is still served
    deleted = prune(tmp_path, now, keep=7)
    assert deleted == sorted([passed[1].name, old_failure.name])
    assert all(p.exists() for p in [passed[0], *passed[2:], recent_failure])


def test_located_deals_equal_the_points_the_app_read_before(built):
    _, _, app, *_ = built
    located = mart(app, "fct_located_deals")
    xs, ys = _TO_3826.transform(located["longitude"].to_list(), located["latitude"].to_list())
    assert [[d, x, y] for d, x, y in zip(located["deal_id"].to_list(), xs, ys)] == GOLDEN["located"]
    deals = dict(mart(app, "fct_deals").select("record_id", "deal_id").iter_rows())
    by_record = {r["deal_id"]: r for r in located.to_dicts()}
    assert by_record[deals["0021"]]["source"] == "history" and by_record[deals["P001"]]["source"] == "history"
    assert deals["0022"] not in by_record and deals["0023"] not in by_record   # no village / checked too late
    assert (by_record[deals["0001"]]["village_code"], by_record[deals["0001"]]["village_status"]) == (
        "1000101001", "assigned")
    assert by_record[deals["0006"]]["village_code"] is None                    # nothing cached for that point
    assert by_record[deals["P001"]]["village_code"] == "1000101001"              # history needs the cached point


def test_two_builds_of_the_same_inputs_are_identical(built, tmp_path):
    sources, archives, app, _, state, boundary = built
    again = build("app", AS_OF, tmp_path / "again", sources=sources, archives=archives, update_current=False,
                  threads=1, state=state, boundary=boundary, docs=False)
    assert json.loads((again / "manifest.json").read_text())["lineage_docs"] == "skipped"
    assert not (again / "dbt-target" / "index.html").exists()
    for name in ("fct_deals", "fct_deal_members", "fct_deal_exclusions", "fct_located_deals"):
        assert mart(again, name).equals(mart(app, name)), name


def test_release_dq_summary_counts_located_deals_per_kind_and_year(built):
    """Hand count over the fixture: every deal trades in 2024; points come from k1, k6, k11 and two history matches."""
    _, _, app, *_ = built
    summary = mart(app, "dq_release_summary").sort("kind")
    assert summary.select("kind", "year", "deals", "located", "coverage").rows() == [
        ("presale", 2024, 1, 1, 1.0), ("rent", 2024, 1, 0, 0.0), ("rent_reported", 2024, 3, 0, 0.0),
        ("resale", 2024, 10, 4, 0.4)]


def test_precision_marks_points_shared_by_five_addresses_as_road_centres(built):
    _, _, app, *_ = built
    deals = dict(mart(app, "fct_deals").select("record_id", "deal_id").iter_rows())
    located = {r["deal_id"]: r for r in mart(app, "fct_located_deals").to_dicts()}
    assert {record: located[deals[record]]["precision"] for record in ("0001", "0011", "0021", "0006", "P001")} == {
        "0001": "road_center", "0011": "road_center", "0021": "road_center", "0006": "building", "P001": "building"}
    assert {r["provider"] for r in located.values()} == {"moa"}


SILVER_STAGING = {
    "sales": "stg_silver__sales",
    "presale": "stg_silver__presale",
    "rent": "stg_silver__rent",
    "inputs": "stg_silver__inputs",
    "moa_locations": "stg_moa__locations",
    "moa_source_links": "stg_moa__source_links",
    "moa_location_villages": "stg_moa__location_villages",
    "history_links": "stg_history__links",
}


def test_silver_manifest_sources_exposures_and_row_counts(built):
    _, _, app, training, *_ = built
    model = "model.house_pricing."
    source = "source.house_pricing.silver_raw."
    exposure = "exposure.house_pricing."
    test_id = "test.house_pricing.assert_silver_source_staging_counts"
    app_dependencies = {model + name for name in ("fct_deals", "fct_deal_exclusions", "fct_located_deals")}
    app_dependencies |= {source + name for name in ("inputs", "sales", "rent")}
    training_dependencies = {model + name for name in (
        "fct_deals", "fct_deal_members", "fct_deal_exclusions", "fct_located_deals",
        "fct_deals_uncleaned", "fct_deal_members_uncleaned", "fct_points",
    )} | {source + "inputs"}
    for build_dir in (app, training):
        target = build_dir / "dbt-target"
        manifest = json.loads((target / "manifest.json").read_text())
        assert {key for key in manifest["sources"] if key.startswith(source)} == {
            source + name for name in SILVER_STAGING
        }
        for name, staging in SILVER_STAGING.items():
            assert manifest["nodes"][model + staging]["depends_on"]["nodes"] == [source + name]
        dependencies = manifest["nodes"][test_id]["depends_on"]["nodes"]
        assert set(dependencies) == {source + name for name in SILVER_STAGING} | {
            model + name for name in SILVER_STAGING.values()
        }
        assert set(manifest["exposures"]) == {exposure + "valuation_training", exposure + "p0b_application"}
        assert set(manifest["exposures"][exposure + "p0b_application"]["depends_on"]["nodes"]) == app_dependencies
        assert set(manifest["exposures"][exposure + "valuation_training"]["depends_on"]["nodes"]) == training_dependencies
        assert "PASS assert_silver_source_staging_counts" in (build_dir / "dbt-build.log").read_text()


def test_main_reports_the_row_counts_of_the_build_in_its_last_line(tmp_path, monkeypatch, capsys):
    pl.DataFrame({"id": [1, 2, 3]}).write_parquet(tmp_path / "fct_deals.parquet")
    pl.DataFrame({"id": [1, 2]}).write_parquet(tmp_path / "fct_located_deals.parquet")
    monkeypatch.setattr(build_silver, "build", lambda *args: tmp_path)
    assert build_silver.main([]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"event": "crawler_run", "deals": 3, "located": 2}


def test_only_the_app_reads_recent_releases_and_each_release_once(tmp_path, monkeypatch):
    """The real pinned lists, with a history manifest and a recent list of our own."""
    from app import analysis_history
    from scripts import geocode_moa_locations as moa
    from scripts.update_lvr import LAST_PINNED_SEASON

    def listing(name, **markets):
        for path in (path for paths in markets.values() for path in paths):
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).touch()
        (tmp_path / name).write_text(json.dumps(markets))
        return tmp_path / name

    monkeypatch.setattr(moa, "SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(analysis_history, "SOURCE_ROOT", tmp_path)
    monkeypatch.setattr(build_silver, "RECENT_RELEASES", tmp_path / "recent_releases.json")
    old = {market: [f"{market}_history/season=111S4/x/main.parquet"] for market in ("sales", "presale", "rent")}
    monkeypatch.setattr(build_silver, "HISTORY_MANIFEST", listing("p0b_history.json", **old))
    before = {profile: build_silver.profile_sources(profile) for profile in ("app", "training")}
    pinned = [path.relative_to(tmp_path).as_posix() for path in before["training"]["sales"]]
    for paths in (pinned, [path.as_posix() for path in before["training"]["rent"]]):
        assert any(f"season={LAST_PINNED_SEASON}/" in path for path in paths)  # recent releases start right after it
    ten_days = [path for path in pinned if "season=" not in path]
    assert len(ten_days) == 1 and tmp_path / ten_days[0] in before["app"]["sales"]

    recent = {market: [f"recent/{market}/published=2026-11-21/y/main.parquet"] for market in old}
    recent["sales"].append(next(path for path in pinned if f"season={LAST_PINNED_SEASON}/" in path))  # pinned meanwhile
    listing("recent_releases.json", **recent)
    after = {profile: build_silver.profile_sources(profile) for profile in ("app", "training")}
    assert after["training"] == before["training"]
    for market, paths in after["app"].items():
        assert len(set(paths)) == len(paths)
        assert set(paths) == ({p for p in before["app"][market] if p != tmp_path / ten_days[0]}
                              | {tmp_path / p for name in (old if market == "history" else [market]) for p in recent[name]})


def test_the_manifest_dates_the_archives_the_build_read(tmp_path):
    """A newer archive on disk that the build does not read must not make the data look fresher."""
    sources, archives, state, boundary = world(tmp_path)
    only_a = {market: paths[:1] for market, paths in sources.items() if market != "history"} | {"history": []}
    app = build("app", AS_OF, tmp_path / "out", sources=only_a, archives=archives, update_current=False, threads=1,
                state=state, boundary=boundary, docs=False)
    assert json.loads((app / "manifest.json").read_text())["archives"] == {"releases": 1, "captured_on": "2024-04-01"}


def test_unlabelled_main_use_counts_as_a_home_only_before_107s1(tmp_path):
    """Until season 106S4 the register wrote 見其他登記事項 or nothing for many homes; from 107S1 it wrote 住家用."""
    _, archives, state, boundary = world(tmp_path)
    releases = {name: archive.stem for name, archive in zip(CAPTURED, archives)}

    def season(name, code, prefix):
        path = tmp_path / "seasons" / f"season={code}" / releases[name] / "main.parquet"
        path.parent.mkdir(parents=True)
        uses = {"home": "住家用", "other": "見其他登記事項", "variant": "見其它登記事項", "blank": "", "shop": "商業用"}
        rows = [sale(f"{prefix}-{use}", f"{prefix}-{use}", 主要用途=text) for use, text in uses.items()]
        rows.append(sale(f"{prefix}-store", f"{prefix}-store", 主要用途="見其他登記事項", 建物型態="店面(店鋪)"))
        pl.DataFrame([{**r, "source_release_id": releases[name]} for r in rows]).write_parquet(path)
        return path

    app = build("app", AS_OF, tmp_path / "out-seasons", archives=archives, update_current=False, threads=1, state=state,
                boundary=boundary, docs=False,
                sources={"sales": [season("A", "106S4", "old"), season("B", "107S1", "new")], "presale": [], "rent": [],
                         "history": []})
    assert set(mart(app, "fct_deals")["record_id"]) == {"old-home", "old-other", "old-variant", "old-blank", "new-home"}
