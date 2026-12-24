"""Serve the P0b explorer over loopback from the Silver build that CURRENT names (one build, one revision)."""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import threading
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlsplit

import polars as pl
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.analysis_chat import STARTERS, Conversation, interpret_question
from app.chat_trace import ChatTrace
from app.analysis_query import LiveAnalysis, _months_before
from app.chart_regions import GRID_CELL_M
from app.pin_overview import TO_4326
from app import qwen
from app.llm import ChatFailure
from app.silver import Silver, SilverSource
from scripts.hedonic_model import load_hedonic
from scripts.p0b_data import BOUNDARY, BuildError, load_boundary, taipei_today
from scripts.pin_valuation_data import PING_SQM, _number, _text, age_years, roc_date

ASSETS = Path(__file__).resolve().parent
logger = logging.getLogger("uvicorn.error")
YEARS = tuple(range(2022, 2027))
MIN_CELL_N = 5
CELL_MONTHS = 36  # the public map covers the last three years
UNAVAILABLE = "成交資料尚未建置或暫時無法讀取，請先執行 python -m scripts.build_silver。"
# A drawn dot is rounded to its map tile, so a click is matched to the nearest located deal within about 50 m.
DEAL_REACH_DEG = 0.0005
DEAL_COLUMNS = ("source_row_id", "土地位置建物門牌", "交易年月日", "總價元", "建物移轉總面積平方公尺", "土地移轉總面積平方公尺",
                "建物型態", "移轉層次", "總樓層數", "建物現況格局-房", "建物現況格局-廳", "建物現況格局-衛",
                "建築完成年月", "主要用途", "主要建材", "電梯", "有無管理組織", "備註")


def apply_private_headers(response, explorer: bool) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin" if explorer else "no-referrer"
    tiles = " https://tile.openstreetmap.org" if explorer else ""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        f"img-src 'self' data: blob:{tiles}; worker-src blob:; connect-src 'self'{tiles}; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
    )


def require_same_origin_json(request: Request, public_origin: str | None = None) -> None:
    origin = request.headers.get("origin")
    allowed = [str(request.base_url).rstrip("/")] + ([public_origin] if public_origin is not None else [])
    # A missing Origin is refused explicitly: it must never match an unset public_origin.
    if origin is None or origin not in allowed:
        raise HTTPException(403, "只接受頁面送出的同源請求。")
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "只接受 JSON。")


def point_collection(points: list[tuple[float, float]]) -> dict:
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": position}, "properties": {}}
        for position in points
    ]}


class PinPoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)
    latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)


class AskRequest(PinPoint):
    thread_id: str | None = Field(default=None, max_length=64)
    question: str

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not 1 <= len(value) <= 200:
            raise ValueError("問題需為 1 到 200 字。")
        return value


class SuggestionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    thread_id: str = Field(min_length=1, max_length=64)
    turn: int = Field(ge=1)


Reason = Literal["wrong_numbers", "misunderstood", "bad_chart", "wrongly_refused", "slow"]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: str = Field(min_length=1, max_length=64)
    turn: int = Field(ge=1, le=2**31 - 1, strict=True)  # strict: true is not turn 1; bounded: SQLite binds it
    rating: Literal["up", "down"]
    reasons: list[Reason] = Field(default_factory=list, max_length=5)
    comment: str = ""

    @field_validator("reasons")
    @classmethod
    def sort_reasons(cls, value: list[Reason]) -> list[Reason]:
        return sorted(set(value))

    @field_validator("comment")
    @classmethod
    def strip_comment(cls, value: str) -> str:
        value = value.strip()
        if len(value) > 500:
            raise ValueError("留言最多 500 字。")
        return value

    @model_validator(mode="after")
    def up_has_no_details(self):
        if self.rating == "up" and (self.reasons or self.comment):
            raise ValueError("讚不需要原因或留言。")
        return self


@dataclass(frozen=True)
class MapView:
    """What the map and the dot details show for one build: located resale deals of YEARS and the overview body,
    serialized once."""
    revision: str
    rows: pl.DataFrame
    body: bytes
    sales: dict[str, Path]


def cell_body(rows: pl.DataFrame, end: date) -> dict:
    """The public map: the count of each 500 m cell with at least 5 deals in the window, at the centre of the cell.
    No deal, no price and no coordinate of a deal."""
    start = _months_before(end, CELL_MONTHS)
    cells = (rows.filter(pl.col("trade_date").is_between(start, end))
             .group_by((pl.col("x") / GRID_CELL_M).floor().cast(pl.Int64), (pl.col("y") / GRID_CELL_M).floor().cast(pl.Int64))
             .agg(pl.len().alias("n")).filter(pl.col("n") >= MIN_CELL_N).sort("x", "y"))
    features = []
    for x, y, n in cells.iter_rows():
        centre = [round(v, 6) for v in TO_4326.transform((x + 0.5) * GRID_CELL_M, (y + 0.5) * GRID_CELL_M)]
        features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": centre}, "properties": {"n": n}})
    return {"window": {"start": start.isoformat(), "end": end.isoformat()}, "count": sum(cells["n"]),
            "cells": {"type": "FeatureCollection", "features": features}}


def map_view(silver: Silver, public: bool = False) -> MapView:
    rows = silver.located.filter((pl.col("kind") == "resale") & pl.col("trade_date").dt.year().is_in(list(YEARS)))
    shown = cell_body(rows, silver.as_of) if public else {
        "points": point_collection(list(rows.select("longitude", "latitude").iter_rows())), "count": rows.height}
    body = json.dumps({"revision": silver.build_id, **shown}, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return MapView(revision=silver.build_id, rows=rows, body=body, sales=silver.sales)


class SilverMap:
    """The map view of the served build, made once per build. A public one sends cells instead of single deals."""

    def __init__(self, source: SilverSource, *, public: bool = False):
        self.public = public
        self._source = source
        self._lock = threading.Lock()
        self._view: MapView | None = None

    def view(self) -> MapView:
        try:
            silver = self._source.current()
            with self._lock:
                if self._view is None or self._view.revision != silver.build_id:
                    self._view = None
                    self._view = map_view(silver, self.public)
                return self._view
        except Exception as error:
            logger.warning("map view unavailable error=%s", type(error).__name__)
            raise HTTPException(503, UNAVAILABLE) from None


def ping_wan(price: float | None) -> str | None:
    """A 萬元/坪 unit price, one decimal, rounded half up."""
    if price is None:
        return None
    return str(Decimal(str(price)).quantize(Decimal("0.1"), ROUND_HALF_UP))


def _trimmed(value: float) -> str:
    return f"{round(value, 1):,}".removesuffix(".0")


def deal_view(row: dict) -> dict:
    """One deal as the page shows it. Anything the source left blank is omitted."""
    trade, built = roc_date(_text(row, "交易年月日")), roc_date(_text(row, "建築完成年月"))
    total = _number(_text(row, "總價元"))
    areas = {name: _number(_text(row, column)) for name, column in
             (("建物面積", "建物移轉總面積平方公尺"), ("土地面積", "土地移轉總面積平方公尺"))}
    counts = [(_text(row, f"建物現況格局-{unit}"), unit) for unit in "房廳衛"]
    floor, floors = _text(row, "移轉層次"), _text(row, "總樓層數")
    age = age_years(built, trade) if trade else None
    items = [("門牌", _text(row, "土地位置建物門牌")),
             *((name, f"{_trimmed(area / PING_SQM)} 坪" if area else "") for name, area in areas.items()),
             ("屋型", _text(row, "建物型態")),
             ("樓層", f"{floor}（共{floors}）" if floor and floors else floor),
             ("格局", "".join(n + unit for n, unit in counts) if any(n not in ("", "0") for n, _ in counts) else ""),
             ("屋齡", f"{age:.0f} 年（{built} 完工）" if age is not None else ""),
             ("用途", _text(row, "主要用途")), ("建材", _text(row, "主要建材")), ("電梯", _text(row, "電梯")),
             ("管理組織", _text(row, "有無管理組織")), ("備註", _text(row, "備註"))]
    return {"date": trade.isoformat() if trade else None,
            "total": f"{_trimmed(total / 10000)} 萬元" if total else None,
            "unit": f"{ping_wan(row['price_wan_ping'])} 萬元/坪", "items": [[label, value] for label, value in items if value]}


def deal_lookup(source: SilverMap) -> Callable[[float, float], dict]:
    """The deals drawn as one dot, newest first: every located deal at the coordinate nearest to the click."""

    def lookup(longitude: float, latitude: float) -> dict:
        view = source.view()
        near = view.rows.filter(pl.col("longitude").is_between(longitude - DEAL_REACH_DEG, longitude + DEAL_REACH_DEG)
                                & pl.col("latitude").is_between(latitude - DEAL_REACH_DEG, latitude + DEAL_REACH_DEG))
        distance = (pl.col("longitude") - longitude) ** 2 + (pl.col("latitude") - latitude) ** 2
        spot = near.sort(distance).select("longitude", "latitude").head(1)
        here = near.join(spot, on=["longitude", "latitude"])
        rows = []
        for (release,), group in here.group_by("release"):
            details = (pl.scan_parquet(view.sales[release])
                       .filter(pl.col("source_row_id").is_in(group["row_id"].to_list()))
                       .select(DEAL_COLUMNS).collect())
            rows += details.join(group.select(pl.col("row_id").alias("source_row_id"), "price_wan_ping"),
                                 on="source_row_id").to_dicts()
        deals = sorted((deal_view(row) for row in rows), key=lambda deal: deal["date"] or "", reverse=True)
        return {"revision": view.revision, "n": len(deals), "deals": deals}

    return lookup


def load_valuation_model(hedonic: Path | None, registry: bool) -> dict | None:
    """The served single model: the registry champion, or a published JSON file, or nothing (estimates off)."""
    if registry:
        import scripts.pin_mlflow
        champion = scripts.pin_mlflow.load_champion()
        return None if champion is None else champion["payload"]
    if hedonic is not None:
        return load_hedonic(hedonic)
    return None


def create_app(source: SilverMap, *,
               conversation: Conversation | None = None,
               pin_overview: Callable[[float, float, date], dict | None] | None = None,
               deals: Callable[[float, float], dict] | None = None,
               public_origin: str | None = None) -> FastAPI:
    if public_origin is not None and not source.public:
        raise ValueError("a public instance needs SilverMap(public=True): it must not send single deals")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    allowed_hosts = ["127.0.0.1", "localhost"]
    if public_origin is not None:
        allowed_hosts.append(urlsplit(public_origin).hostname)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=3)
    app.mount("/static", StaticFiles(directory=ASSETS / "static"), name="static")
    templates = Environment(loader=FileSystemLoader(ASSETS / "templates"), autoescape=select_autoescape(("html",)))
    @app.middleware("http")
    async def private_response(request: Request, call_next):
        response = await call_next(request)
        apply_private_headers(response, request.url.path == "/")
        return response

    @app.get("/", response_class=HTMLResponse)
    def page():
        return templates.get_template("p0b.html").render(
            starters=list(STARTERS), public=public_origin is not None, local_qwen=conversation is not None and conversation.model == qwen.MODEL)

    @app.get("/api/overview")
    def overview():
        return Response(source.view().body, media_type="application/json")

    if public_origin is None:  # single deals with their addresses are for the private instance only
        @app.post("/api/deals")
        def deals_at_dot(body: PinPoint, request: Request):
            require_same_origin_json(request, public_origin)
            if deals is None:
                raise HTTPException(503, "尚未設定成交明細。")
            try:
                return deals(body.longitude, body.latitude)
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(503, "成交明細暫時無法使用。") from None

    @app.post("/api/pin-overview")
    def overview_of_pin(body: PinPoint, request: Request):
        require_same_origin_json(request, public_origin)
        if pin_overview is None:
            raise HTTPException(503, "尚未設定落釘摘要。")
        try:
            result = pin_overview(body.longitude, body.latitude, taipei_today())
        except Exception:
            raise HTTPException(503, "落釘摘要暫時無法使用。") from None
        return {"status": "outside"} if result is None else {"status": "ok", **result}

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request):
        require_same_origin_json(request, public_origin)
        if conversation is None:
            raise HTTPException(503, "尚未設定問答。")
        try:
            return conversation.ask(body.thread_id, body.question, body.longitude, body.latitude)
        except ChatFailure as error:
            raise HTTPException(error.status, str(error)) from None
        except Exception:
            raise HTTPException(503, "查詢資料暫時無法使用。") from None

    @app.post("/api/suggestions")
    def suggestions(body: SuggestionsRequest, request: Request):
        require_same_origin_json(request, public_origin)
        if conversation is None:
            raise HTTPException(503, "尚未設定問答。")
        try:
            return {"suggestions": conversation.suggestions(body.thread_id, body.turn)}
        except Exception:
            raise HTTPException(503, "建議問題暫時無法使用。") from None

    @app.post("/api/feedback")
    def feedback(body: FeedbackRequest, request: Request):
        require_same_origin_json(request, public_origin)
        trace = conversation.trace if conversation is not None else None
        if trace is None:
            raise HTTPException(503, "尚未設定回饋。")
        try:
            saved = trace.feedback(body.thread_id, body.turn, body.rating, body.reasons, body.comment)
        except sqlite3.Error:
            raise HTTPException(503, "回饋暫時無法儲存。") from None
        if not saved:
            raise HTTPException(404, "找不到這一輪問答。")
        return {"status": "saved"}

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the P0b map and pin investigation over loopback.")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--public-origin", help="public https origin served through a tunnel, e.g. https://example.com")
    parser.add_argument("--local-qwen", action="store_true", help="use local qwen35-server for pin questions")
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument("--hedonic", type=Path, help="valuation model JSON from scripts.hedonic_model or scripts.tree_model")
    model_source.add_argument("--hedonic-registry", action="store_true",
                              help="serve the champion of the single model from data/mlflow")
    # shortcut: accepted and ignored so older start commands keep working; drop it when none are left
    parser.add_argument("--history", type=Path, help="ignored: the Silver build already includes the history")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    public_origin = None
    if args.public_origin is not None:
        try:
            parts = urlsplit(args.public_origin)
            port = parts.port
        except ValueError:
            parser.error("--public-origin is not a valid URL")
        if parts.scheme != "https" or not parts.hostname:
            parser.error("--public-origin must be an https origin with a host name")
        if parts.username is not None or parts.password is not None or parts.path not in ("", "/") \
                or parts.query or parts.fragment:
            parser.error("--public-origin must not contain credentials, a path, a query, or a fragment")
        if not args.local_qwen:
            parser.error("--public-origin requires --local-qwen (a public instance must not use the cloud model)")
        public_origin = f"https://{parts.hostname}" + (f":{port}" if port is not None else "")
    try:
        boundary = load_boundary(BOUNDARY)
        silver = SilverSource()
        silver.current()  # fail closed at start when there is no passed build
        public = public_origin is not None
        source = SilverMap(silver, public=public)
        source.view()
        model = load_valuation_model(args.hedonic, args.hedonic_registry)
        if (args.hedonic is not None or args.hedonic_registry) and model is None:
            print("WARNING: 估價模型無法使用，估價功能停用。", file=sys.stderr)
        live = LiveAnalysis(silver, boundary, model=model, public=public)
        trace = ChatTrace()
        if args.local_qwen:
            conversation = Conversation(qwen.interpret_local, live, taipei_today, model=qwen.MODEL, trace=trace, pick=qwen.pick)
        else:
            conversation = Conversation(interpret_question, live, taipei_today, trace=trace)
    except BuildError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    except HTTPException as error:
        print(f"ERROR: {error.detail}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"ERROR: P0b 資料無法載入（{type(error).__name__}）。", file=sys.stderr)
        return 1
    uvicorn.run(create_app(source, conversation=conversation,
                           pin_overview=live.overview, deals=deal_lookup(source), public_origin=public_origin),
                host="127.0.0.1", port=args.port,
                proxy_headers=False, access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
