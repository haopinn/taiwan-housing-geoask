"""Local MLflow registry for the served single valuation model, plus aggregate serving monitoring of /api/ask.

Stores (under data/mlflow, not in Git):
  mlflow.db      MLflow tracking and registry (SQLite)
  artifacts/     MLflow artifact root
The aggregate request counts (data/p0b/valuation_monitor.db) live outside data/mlflow: the public sandbox
mounts the registry read-only, while the served process still has to write them. They hold no coordinates,
identifiers or values.

Commands (run from the repo root):
  python -m scripts.pin_mlflow register-single --model PATH
  python -m scripts.pin_mlflow promote --version N
  python -m scripts.pin_mlflow rollback
  python -m scripts.pin_mlflow status
  python -m scripts.pin_mlflow monitor-sync [--today YYYY-MM-DD]

Serving reads only the structured JSON artifact of the champion; no pyfunc model is loaded and nothing is unpickled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts.hedonic_model import load_hedonic

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mlflow"
MLFLOW_DB = DATA / "mlflow.db"
ARTIFACTS = DATA / "artifacts"
MONITOR_DB = ROOT / "data" / "p0b" / "valuation_monitor.db"
TRACKING_URI = f"sqlite:///{MLFLOW_DB}"
EXPERIMENT = "valuation-single"
MONITOR_EXPERIMENT = "valuation-monitor"
MODEL_NAME = "valuation-single"
PAYLOAD_NAME = "single_model.json"
ALIAS = "champion"
TAIPEI = ZoneInfo("Asia/Taipei")

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # MLflow phones home by default; serving must not
try:  # the mlflow extra is optional; the serving path must still import without it
    from mlflow.models import set_model as _set_model
    from mlflow.pyfunc import PythonModel as _PythonModel
except Exception:  # noqa: BLE001
    _set_model = None
    _PythonModel = None

_BASE = _PythonModel or object


class JsonModel(_BASE):
    """Pyfunc wrapper around the structured JSON artifact. Logged as models-from-code: no pickle is stored."""

    def load_context(self, context):
        with open(context.artifacts["model_json"], encoding="utf-8") as handle:
            self.entry = json.load(handle)

    def predict(self, context, model_input, params=None):
        # Identity only; pricing is done by app.analysis_query from the same JSON.
        return {"kind": self.entry["kind"], "version": self.entry["version"], "as_of": self.entry["as_of"]}


if _set_model is not None:
    _set_model(JsonModel())


class RegistryError(Exception):
    """Carries a fixed, value-free reason."""


def _mlflow():
    import mlflow

    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    ARTIFACTS.mkdir(parents=True, exist_ok=True, mode=0o700)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(TRACKING_URI)
    return mlflow


def _client():
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=TRACKING_URI, registry_uri=TRACKING_URI)


def _use_experiment(mlflow, name: str = EXPERIMENT) -> str:
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=ARTIFACTS.as_uri())
    return mlflow.set_experiment(name).experiment_id


def git_commit() -> str:
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10, check=True)
        return done.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _numeric_leaves(value, prefix: str = "") -> dict[str, float]:
    """Every numeric leaf under a dotted key. None, bools, strings and lists are skipped."""
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for key, item in value.items():
            out.update(_numeric_leaves(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return {}
    return {prefix: float(value)}


def _version_with_sha(client, sha: str) -> str | None:
    """A registered version whose source run carries this payload hash, if any."""
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if client.get_run(mv.run_id).data.tags.get("payload_sha256") == sha:
            return str(mv.version)
    return None


def register_single(path: Path) -> str:
    """Register a published single-model file as a new version of MODEL_NAME, unless its bytes are already registered."""
    path = Path(path)
    data = path.read_bytes()
    payload = load_hedonic(path)
    if payload is None:
        raise RegistryError("not a published single model")
    sha = hashlib.sha256(data).hexdigest()
    client = _client()
    existing = _version_with_sha(client, sha)
    if existing is not None:
        return existing

    mlflow = _mlflow()
    _use_experiment(mlflow)
    with tempfile.TemporaryDirectory() as tmp:
        artifact = Path(tmp) / PAYLOAD_NAME
        artifact.write_bytes(data)
        with mlflow.start_run(run_name=f"single-{payload['as_of']}") as run:
            run_id = run.info.run_id
            mlflow.set_tags({"payload_sha256": sha, "qualified": "true", "status": "published",
                             "kind": payload["kind"], "model_version": payload["version"],
                             "git_commit": git_commit()})
            mlflow.log_params({"as_of": payload["as_of"], "kind": payload["kind"],
                               "model_version": payload["version"]})
            mlflow.log_metrics(_numeric_leaves(payload.get("metrics") or {}))
            mlflow.log_artifact(str(artifact))
            mlflow.pyfunc.log_model(
                name="model",
                python_model=str(Path(__file__).resolve()),
                artifacts={"model_json": str(artifact)},
                registered_model_name=MODEL_NAME,
                pip_requirements=["mlflow"],
            )
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if mv.run_id == run_id:
            return str(mv.version)
    raise RegistryError("registered version not found")


def _verified_payload(client, run_id: str, expected_sha: str | None) -> dict:
    """Fetch the JSON artifact from the version's source run, check its hash, and accept it only if load_hedonic does."""
    if not expected_sha:
        raise RegistryError("source run has no payload hash")
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(client.download_artifacts(run_id, PAYLOAD_NAME, tmp)).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha:
            raise RegistryError("artifact hash does not match the run")
        candidate = Path(tmp) / "candidate.json"
        candidate.write_bytes(data)
        payload = load_hedonic(candidate)
    if payload is None:
        raise RegistryError("payload is not a published single model")
    return payload


def _qualified_version(client, version: str):
    mv = client.get_model_version(MODEL_NAME, str(version))
    tags = client.get_run(mv.run_id).data.tags
    if tags.get("qualified") != "true" or tags.get("status") != "published":
        raise RegistryError("version is not a qualified published model")
    return mv, tags


def _alias_version(client, name: str) -> str | None:
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(name, ALIAS).version)
    except MlflowException:
        return None


def promote(version: str) -> str | None:
    """Point champion at a qualified version. Rejects absent, unqualified or tampered artifacts."""
    client = _client()
    mv, tags = _qualified_version(client, version)
    _verified_payload(client, mv.run_id, tags.get("payload_sha256"))
    previous = _alias_version(client, MODEL_NAME)
    if previous == str(version):
        return previous
    client.set_model_version_tag(MODEL_NAME, str(version), "previous_champion", previous or "")
    client.set_model_version_tag(MODEL_NAME, str(version), "promoted_at",
                                 datetime.now(UTC).isoformat(timespec="seconds"))
    client.set_registered_model_alias(MODEL_NAME, ALIAS, str(version))
    return previous


def rollback() -> str:
    """Restore the champion recorded on the current champion's previous_champion tag."""
    client = _client()
    current = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    target = current.tags.get("previous_champion")
    if not target:
        raise RegistryError("no previous champion recorded")
    mv, tags = _qualified_version(client, target)
    _verified_payload(client, mv.run_id, tags.get("payload_sha256"))
    client.set_model_version_tag(MODEL_NAME, target, "rolled_back_from", str(current.version))
    client.set_registered_model_alias(MODEL_NAME, ALIAS, target)
    return target


def load_champion() -> dict | None:
    """The served single model: version, run, payload hash and payload. None (with a type-name warning) if unavailable."""
    if not MLFLOW_DB.exists():
        print("WARNING: MLflow registry not found; estimates are off", file=sys.stderr)
        return None
    try:
        client = _client()
        mv = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
        tags = client.get_run(mv.run_id).data.tags
        if tags.get("qualified") != "true" or tags.get("status") != "published":
            raise RegistryError("champion is not qualified")
        payload = _verified_payload(client, mv.run_id, tags.get("payload_sha256"))
    except Exception as error:  # estimates are switched off; the reason is a type name only
        print(f"WARNING: champion unavailable ({type(error).__name__}); estimates are off", file=sys.stderr)
        return None
    return {"version": str(mv.version), "run_id": mv.run_id, "payload_sha256": tags["payload_sha256"],
            "payload": payload}


MONITOR_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS pin_daily (day TEXT NOT NULL, market TEXT NOT NULL, "
    "model_version TEXT NOT NULL, status TEXT NOT NULL, n INTEGER NOT NULL, width_sum REAL NOT NULL, "
    "elapsed_ms_sum REAL NOT NULL, PRIMARY KEY (day, market, model_version, status))",
    "CREATE TABLE IF NOT EXISTS synced_day (day TEXT NOT NULL, market TEXT NOT NULL, run_id TEXT NOT NULL, "
    "PRIMARY KEY (day, market))",
    "CREATE TABLE IF NOT EXISTS monitor_run (market TEXT PRIMARY KEY, run_id TEXT NOT NULL)",
)
MONITOR_UPSERT = (
    "INSERT INTO pin_daily (day, market, model_version, status, n, width_sum, elapsed_ms_sum) "
    "VALUES (?, ?, ?, ?, 1, ?, ?) ON CONFLICT (day, market, model_version, status) DO UPDATE SET "
    "n = n + 1, width_sum = width_sum + excluded.width_sum, elapsed_ms_sum = elapsed_ms_sum + excluded.elapsed_ms_sum"
)


def record_pin(market: str, version: str, status: str, width: float, elapsed_ms: float, day: date,
               path: Path | None = None) -> None:
    """Add one request to its day aggregate. Never raises: on lock contention or any failure the count is dropped."""
    target = path or MONITOR_DB
    try:
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        con = sqlite3.connect(target, timeout=0.2, isolation_level=None)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            for statement in MONITOR_SCHEMA:
                con.execute(statement)
            con.execute("BEGIN IMMEDIATE")
            con.execute(MONITOR_UPSERT, (day.isoformat(), market, str(version), status, float(width),
                                         float(elapsed_ms)))
            con.execute("COMMIT")
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - monitoring must never block or fail a request
        return


def _monitor_run(client, con: sqlite3.Connection, experiment_id: str, market: str) -> str:
    row = con.execute("SELECT run_id FROM monitor_run WHERE market = ?", (market,)).fetchone()
    if row:
        return row[0]
    run = client.create_run(experiment_id, run_name=f"pin-monitor-{market}",
                            tags={"market": market, "kind": "aggregate-monitor"})
    con.execute("INSERT INTO monitor_run (market, run_id) VALUES (?, ?)", (market, run.info.run_id))
    return run.info.run_id


def monitor_sync(today: date, path: Path | None = None) -> int:
    """Log each completed (day, market) aggregate once. Steps are day ordinals, so they increase per run."""
    target = path or MONITOR_DB
    if not target.exists():
        return 0
    mlflow = _mlflow()
    client = _client()
    experiment_id = _use_experiment(mlflow, MONITOR_EXPERIMENT)
    logged = 0
    con = sqlite3.connect(target, timeout=5, isolation_level=None)
    try:
        for statement in MONITOR_SCHEMA:
            con.execute(statement)
        pending = con.execute(
            "SELECT DISTINCT day, market FROM pin_daily WHERE day < ? AND NOT EXISTS ("
            "SELECT 1 FROM synced_day s WHERE s.day = pin_daily.day AND s.market = pin_daily.market) "
            "ORDER BY day, market", (today.isoformat(),)).fetchall()
        for day, market in pending:
            run_id = _monitor_run(client, con, experiment_id, market)
            step = date.fromisoformat(day).toordinal()
            rows = con.execute("SELECT model_version, status, n, width_sum, elapsed_ms_sum FROM pin_daily "
                               "WHERE day = ? AND market = ? ORDER BY model_version, status",
                               (day, market)).fetchall()
            for version, status, n, width, elapsed in rows:
                prefix = f"{status}.{version}"
                for key, value in ((f"{prefix}.n", n), (f"{prefix}.width_sum", width),
                                   (f"{prefix}.elapsed_ms_sum", elapsed)):
                    client.log_metric(run_id, key, float(value), step=step)
                    logged += 1
            con.execute("INSERT INTO synced_day (day, market, run_id) VALUES (?, ?, ?)", (day, market, run_id))
    finally:
        con.close()
    return logged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("register-single", help="register a published single-model file as a new version")
    s.add_argument("--model", type=Path, required=True)
    p = sub.add_parser("promote", help="point champion at a qualified version")
    p.add_argument("--version", required=True)
    sub.add_parser("rollback", help="restore the previous champion")
    sub.add_parser("status", help="show the champion")
    m = sub.add_parser("monitor-sync", help="log completed-day monitoring aggregates to MLflow")
    m.add_argument("--today", type=date.fromisoformat, help="default: today in Asia/Taipei")
    args = parser.parse_args(argv)
    try:
        if args.command == "register-single":
            print(register_single(args.model))
        elif args.command == "promote":
            previous = promote(args.version)
            print(f"champion -> {args.version} (previous: {previous or 'none'})")
        elif args.command == "rollback":
            print(f"champion -> {rollback()}")
        elif args.command == "status":
            champion = load_champion()
            if champion is None:
                print("none")
            else:
                print(json.dumps({"version": champion["version"], "payload_sha256": champion["payload_sha256"],
                                  "as_of": champion["payload"]["as_of"],
                                  "model_version": champion["payload"]["version"]}, indent=2, sort_keys=True))
        elif args.command == "monitor-sync":
            today = args.today or datetime.now(TAIPEI).date()
            print(f"logged {monitor_sync(today)} monitor values")
    except RegistryError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # type name only; messages may contain local paths
        print(f"ERROR: {args.command} failed ({type(error).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
