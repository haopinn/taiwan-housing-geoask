"""Shared P0b helpers: the Taipei date and the boundary re-exports.

The village-coded transactions this module used to assemble now come from the Silver dbt build
(scripts/build_silver.py, app/silver.py).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from scripts.moa_villages import (  # noqa: F401  (re-exported for existing callers and tests)
    BOUNDARY, EXCLUDED_COUNTIES, EXCLUDED_TOWNS, Boundary, BuildError, assign, excluded_area, load_boundary,
    load_villages, verify_boundary,
)
from scripts.p0a_data import read_matched

ROOT = Path(__file__).resolve().parents[1]
TAIPEI = timezone(timedelta(hours=8))


def taipei_today() -> date:
    return datetime.now(TAIPEI).date()


def _matched_geocodes(state: Path, releases: list[str]) -> list[tuple[str, str, float, float]]:
    """One read transaction over the private geocode state; only address/matched coordinates."""
    try:
        return read_matched(state, releases)
    except ValueError as error:
        raise BuildError(str(error)) from None
