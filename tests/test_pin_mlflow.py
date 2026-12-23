"""估價模型｜模型登錄後要升為 champion 才會上線，可以退回前一版，內容被改過就拒用；估價監測按天累計次數與區間寬度。

The served single model in the local MLflow registry, and aggregate monitoring of /api/ask estimates.
"""
import json
import sqlite3
from argparse import Namespace
from contextlib import closing

import pytest

pytest.importorskip("mlflow")

import app.analysis_query as analysis_query  # noqa: E402
import app.p0b as p0b  # noqa: E402
import scripts.hedonic_model as hedonic_model  # noqa: E402
import scripts.pin_mlflow as registry  # noqa: E402
from app.analysis_query import LiveAnalysis  # noqa: E402
from test_analysis_query import PLACE, TODAY, book, points, query  # noqa: E402
from test_hedonic_model import DEALS, MODEL as RIDGE, WANTED  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    data = tmp_path / "mlflow"
    db = data / "mlflow.db"
    monkeypatch.setattr(registry, "DATA", data)
    monkeypatch.setattr(registry, "MLFLOW_DB", db)
    monkeypatch.setattr(registry, "ARTIFACTS", data / "artifacts")
    monkeypatch.setattr(registry, "MONITOR_DB", data / "monitor.db")
    monkeypatch.setattr(registry, "TRACKING_URI", f"sqlite:///{db}")
    # The monitor path is also a default argument; pin it too so no test can reach data/mlflow/monitor.db.
    monkeypatch.setattr(registry.record_pin, "__defaults__", (data / "monitor.db",))
    monkeypatch.setattr(registry.monitor_sync, "__defaults__", (data / "monitor.db",))
    return data


def test_the_served_process_never_writes_beside_the_registry():
    """The public sandbox mounts data/mlflow read-only; only data/p0b is writable there."""
    assert registry.MONITOR_DB == registry.ROOT / "data" / "p0b" / "valuation_monitor.db"
    assert registry.DATA == registry.ROOT / "data" / "mlflow" and registry.DATA not in registry.MONITOR_DB.parents


def test_mlflow_sends_no_telemetry():
    import os
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"


def model_file(tmp_path, name="single.json", **changes):
    """A published hedonic payload that load_hedonic accepts, saved as the served JSON file."""
    payload = {**RIDGE, "schema_version": hedonic_model.SCHEMA_VERSION, "kind": hedonic_model.KIND, **changes}
    payload["version"] = hedonic_model._version(payload)
    path = tmp_path / name
    hedonic_model.save(payload, path)
    assert hedonic_model.load_hedonic(path) == payload
    return path, payload


def test_the_served_file_is_registered_once_promoted_and_loaded_back(store, tmp_path):
    path, payload = model_file(tmp_path)
    assert registry.register_single(path) == "1"
    assert registry.register_single(path) == "1"             # the same bytes are not registered twice
    assert registry.load_champion() is None                  # registered is not served until promoted
    assert registry.promote("1") is None
    champion = registry.load_champion()
    assert champion["version"] == "1" and champion["payload"] == payload


def test_a_new_version_can_be_promoted_and_rolled_back(store, tmp_path):
    first, _ = model_file(tmp_path, "a.json")
    second, newer = model_file(tmp_path, "b.json", as_of="2026-12-17")
    assert registry.register_single(first) == "1" and registry.register_single(second) == "2"
    registry.promote("1")
    assert registry.promote("2") == "1"
    assert registry.load_champion()["payload"] == newer
    assert registry.rollback() == "1"
    assert registry.load_champion()["version"] == "1"


def test_unpublished_or_tampered_models_are_refused(store, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**RIDGE, "version": "000000000000"}), encoding="utf-8")
    with pytest.raises(registry.RegistryError):
        registry.register_single(bad)
    path, _ = model_file(tmp_path)
    registry.register_single(path)
    registry.promote("1")
    copies = [p for p in store.rglob(registry.PAYLOAD_NAME) if p.is_file()]   # the run artifact and the pyfunc copy
    assert copies
    for artifact in copies:
        artifact.write_text(artifact.read_text(encoding="utf-8").replace("2026-12-10", "2030-01-01"), encoding="utf-8")
    assert registry.load_champion() is None                  # a changed artifact is never served
    with pytest.raises(registry.RegistryError):
        registry.promote("1")


def test_the_service_serves_either_the_file_or_the_champion(store, tmp_path, monkeypatch):
    path, payload = model_file(tmp_path)
    assert p0b.load_valuation_model(path, False) == payload
    assert p0b.load_valuation_model(None, True) is None      # nothing promoted: estimates are switched off
    registry.register_single(path)
    registry.promote("1")
    assert p0b.load_valuation_model(None, True) == payload
    assert p0b.load_valuation_model(None, False) is None


def test_the_file_and_registry_options_exclude_each_other(monkeypatch, capsys):
    def refuse(*_args, **_kwargs):
        raise AssertionError("argument parsing must reject the pair before any data is loaded")
    monkeypatch.setattr(p0b, "load_boundary", refuse)
    with pytest.raises(SystemExit) as stopped:
        p0b.main(["--hedonic", "model.json", "--hedonic-registry"])
    assert stopped.value.code == 2 and "not allowed with argument" in capsys.readouterr().err


def monitored(store):
    with closing(sqlite3.connect(store / "monitor.db")) as db:
        return {(market, version, status): (n, width) for market, version, status, n, width in db.execute(
            "SELECT market, model_version, status, n, width_sum FROM pin_daily WHERE day = ?", (TODAY.isoformat(),))}


def test_each_estimate_answer_is_counted_without_place_or_values(store, monkeypatch):
    monkeypatch.setattr(analysis_query, "locate_pin", lambda boundary, lon, lat: PLACE)
    monkeypatch.setattr(LiveAnalysis, "_points", lambda *_: (points([]), None))
    monkeypatch.setattr(LiveAnalysis, "_book", lambda self, today: book(DEALS, ()))
    _, payload = model_file(store.parent)
    served = LiveAnalysis(None, None, model=payload)
    estimate = served(query(**WANTED), 121.5, 25.0, TODAY)["estimate"]
    served(query(**WANTED, kind="rent"), 121.5, 25.0, TODAY)            # a Ridge model has no rent: abstains
    served(query(analysis="summary"), 121.5, 25.0, TODAY)              # not an estimate: not counted
    LiveAnalysis(None, None)(query(**WANTED), 121.5, 25.0, TODAY)   # no model at all
    rows = monitored(store)
    assert set(rows) == {("ask-resale", payload["version"], "ok"), ("ask-rent", payload["version"], "abstain"),
                         ("ask-resale", "none", "abstain")}
    n, width = rows[("ask-resale", payload["version"], "ok")]
    assert n == 1 and width == pytest.approx(estimate["high"] - estimate["low"])


def test_monitor_sync_logs_completed_days_of_ask_markets_once(store):
    registry.record_pin("ask-resale", "abc", "ok", 2.0, 10.0, TODAY)
    assert (store / "monitor.db").exists()
    tomorrow = TODAY.fromordinal(TODAY.toordinal() + 1)
    assert registry.monitor_sync(tomorrow) == 3
    assert registry.monitor_sync(tomorrow) == 0
