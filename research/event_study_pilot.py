"""P2-R event study pilot: after an announcement, do the affected districts keep beating the rest of their county?

The events, rules and thresholds were fixed in event_study_pilot.md before any result. Descriptive, not causal.

    .venv/bin/python -m research.event_study_pilot --build <silver build dir> --output research/event_study_pilot.results.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

PRE, POST = 8, 12
MIN_N, MIN_QUARTERS, MIN_CONTROLS = 20, 17, 3
MAX_SLOPE = 0.00375   # log points per quarter
LATE = range(5, POST + 1)
MIN_EXCESS_PCT, MIN_EVENTS, MIN_SHARE = 3.0, 5, 2 / 3
DRAWS, SEED = 10_000, 20261222
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Event:
    event_id: str
    name: str
    day: date
    treated: dict[str, frozenset[str]]   # county -> affected towns
    excluded: frozenset[str]             # towns that are neither affected nor controls

    @property
    def quarter(self) -> int:
        return quarter_index(self.day)

    def overlaps(self, other: Event) -> bool:
        return self.quarter - PRE <= other.quarter + POST and other.quarter - PRE <= self.quarter + POST


def quarter_index(day: date) -> int:
    return day.year * 4 + (day.month - 1) // 3


def load_events(path: Path) -> list[Event]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["status"] == "use"]
    return [Event(r["event_id"], r["name"], date.fromisoformat(r["announced_on"]),
                  {part.split(":")[0]: frozenset(part.split(":")[1].split(";")) for part in r["treated_towns"].split("|")},
                  frozenset(t for t in r["excluded_towns"].split(";") if t)) for r in rows]


def load_deals(build: Path) -> pl.DataFrame:
    return duckdb.sql(f"""SELECT county, town, building_type, age_years, area_ping, rooms, ln(price_wan_ping) AS y,
        CAST(year(trade_date) * 4 + quarter(trade_date) - 1 AS BIGINT) AS q
        FROM '{build}/fct_deals.parquet' WHERE kind = 'resale' AND trade_date BETWEEN '2016-10-01' AND '2026-06-30'
        ORDER BY deal_id""").pl()


def adjust(deals: pl.DataFrame) -> pl.DataFrame:
    """`r`: log price less the effect of type, age, area and rooms. Coefficients come from within town and quarter."""
    age, rooms = deals["age_years"], deals["rooms"].cast(pl.Float64).clip(0, 6)
    columns = [(deals["building_type"] == "apartment"), (deals["building_type"] == "midrise"), age.fill_null(0),
               age.fill_null(0) ** 2, age.is_null(), deals["area_ping"].log(), deals["area_ping"].log() ** 2,
               rooms.fill_null(0), rooms.is_null()]
    x = np.column_stack([c.cast(pl.Float64).to_numpy() for c in columns])
    y = deals["y"].to_numpy()
    town = deals.select(pl.struct("county", "town").rank("dense")).to_series().to_numpy().astype(int) - 1
    quarter = deals["q"].to_numpy() - deals["q"].min()
    within = np.column_stack([x, y])
    for _ in range(30):   # alternating projections; the change is far below rounding after this many
        for groups in (town, quarter):
            counts = np.maximum(np.bincount(groups), 1)
            for j in range(within.shape[1]):
                within[:, j] -= (np.bincount(groups, weights=within[:, j]) / counts)[groups]
    beta = np.linalg.lstsq(within[:, :-1], within[:, -1], rcond=None)[0]
    return deals.select("county", "town", "q", pl.Series("r", y - x @ beta))


def controls(cells: dict, event: Event, county: str, events: list[Event]) -> list[str]:
    """Towns of the county with enough deals that no event overlapping this one affects."""
    out = set(event.excluded)
    for other in events:
        if other.event_id == event.event_id or event.overlaps(other):
            out |= other.treated.get(county, frozenset())
    window = range(event.quarter - PRE, event.quarter + POST + 1)
    towns = {town for (c, town, _q) in cells if c == county} - out
    return sorted(t for t in towns if sum(cells.get((county, t, q), (0, 0.0))[0] >= MIN_N for q in window) >= MIN_QUARTERS)


def path_of(cells: dict, county: str, towns, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """(mean residual, deals) per quarter of the pooled towns, each town centred on its own mean over the window."""
    sums, counts = np.zeros(stop - start + 1), np.zeros(stop - start + 1)
    for town in towns:
        n = np.array([cells.get((county, town, q), (0, 0.0))[0] for q in range(start, stop + 1)], dtype=float)
        s = np.array([cells.get((county, town, q), (0, 0.0))[1] for q in range(start, stop + 1)])
        if n.sum():
            sums += s - n * s.sum() / n.sum()
            counts += n
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts >= MIN_N, sums / counts, np.nan), counts


def pct(log_points: float) -> float:
    return 100 * (float(np.exp(log_points)) - 1)


def measure(gap: np.ndarray) -> dict:
    """gap: treated less controls for quarters -PRE..POST. Everything is relative to the mean before the event."""
    pre = gap[:PRE]
    base = float(np.nanmean(pre))
    keep = ~np.isnan(pre)
    slope = float(np.polyfit(np.arange(PRE)[keep], pre[keep], 1)[0])
    late = float(np.nanmean([gap[PRE + k] for k in LATE])) - base
    return {"pre_slope_pct_per_quarter": 100 * slope, "parallel": abs(slope) <= MAX_SLOPE,
            "early_excess_pct": pct(float(np.nanmean(gap[PRE + 1:PRE + 5])) - base), "late_excess_pct": pct(late),
            "late_excess_log": late, "path_pct": [None if np.isnan(g) else round(pct(g - base), 2) for g in gap]}


def study(cells: dict, event: Event, events: list[Event]) -> dict:
    start, stop = event.quarter - PRE, event.quarter + POST
    gaps, weights, used, placebos = [], [], {}, []
    for county, towns in event.treated.items():
        control = controls(cells, event, county, events)
        if len(control) < MIN_CONTROLS:
            raise ValueError(f"{event.event_id}: {county} has {len(control)} control towns")
        treated, n = path_of(cells, county, towns, start, stop)
        if np.isnan(treated).any():
            raise ValueError(f"{event.event_id}: {county} has a quarter below {MIN_N} deals")
        gaps.append(treated - path_of(cells, county, control, start, stop)[0])
        weights.append(n.sum())
        used[county] = control
        for town in control:   # one control at a time plays the affected town
            others = [t for t in control if t != town]
            placebos.append(measure(path_of(cells, county, [town], start, stop)[0]
                                    - path_of(cells, county, others, start, stop)[0]))
    result = measure(np.average(np.array(gaps), axis=0, weights=weights))
    flat = [p["late_excess_pct"] for p in placebos if p["parallel"]]
    return {"event_id": event.event_id, "name": event.name, "announced_on": event.day.isoformat(),
            "treated": {c: sorted(t) for c, t in event.treated.items()}, "controls": used,
            "treated_deals": int(sum(weights)), **result,
            "placebo": {"towns": len(placebos), "parallel": len(flat),
                        "at_least_3pct": sum(v >= MIN_EXCESS_PCT for v in flat)}}


def verdict(results: list[dict]) -> dict:
    kept = [r for r in results if r["parallel"]]
    if not kept:
        return {"parallel_events": 0, "passed": False}
    late = np.array([r["late_excess_log"] for r in kept])
    rng = np.random.default_rng(SEED)
    means = late[rng.integers(0, len(late), size=(DRAWS, len(late)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    hits = sum(r["late_excess_pct"] >= MIN_EXCESS_PCT for r in kept)
    checks = {"enough_events": len(kept) >= MIN_EVENTS, "two_thirds_at_least_3pct": hits / len(kept) >= MIN_SHARE,
              "interval_above_zero": bool(low > 0)}
    return {"parallel_events": len(kept), "at_least_3pct": hits, "mean_late_excess_pct": pct(late.mean()),
            "interval_95_pct": [pct(low), pct(high)], "checks": checks, "passed": all(checks.values())}


def town_quarters(adjusted: pl.DataFrame) -> dict:
    grouped = adjusted.group_by("county", "town", "q").agg(pl.len().alias("n"), pl.col("r").sum().alias("s")).sort("county", "town", "q")
    return {(c, t, q): (n, s) for c, t, q, n, s in grouped.iter_rows()}


def run(deals: pl.DataFrame, events: list[Event]) -> dict:
    cells = town_quarters(adjust(deals))
    results = [study(cells, event, events) for event in events]
    return {"events": results, "verdict": verdict(results),
            "leave_one_out": {r["event_id"]: verdict([o for o in results if o is not r]) for r in results}}


def rounded(value):
    """Threaded sums differ in the last bits between runs; six decimals make the file reproducible."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 6) if isinstance(value, float) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=Path, required=True, help="Silver build with the 2017 main-use fix")
    parser.add_argument("--build-unfixed", type=Path, help="Silver build without the fix, for the sensitivity run")
    parser.add_argument("--events", type=Path, default=HERE / "event_study_events.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    events = load_events(args.events)
    deals = load_deals(args.build)
    report = {"build_id": args.build.name, "deals": deals.height,
              "fct_deals_sha256": hashlib.sha256((args.build / "fct_deals.parquet").read_bytes()).hexdigest(),
              "events_sha256": hashlib.sha256(args.events.read_bytes()).hexdigest(), "primary": run(deals, events)}
    # Rail lines whose plan approval also leaves 12 quarters of data; the other events keep their dates.
    plan = {"R6": date(2022, 3, 21), "R7": date(2022, 9, 23)}
    report["plan_approval_dates"] = run(deals, [replace(e, day=plan.get(e.event_id, e.day)) for e in events])
    if args.build_unfixed:
        report["without_main_use_fix"] = run(load_deals(args.build_unfixed), events)
    args.output.write_text(json.dumps(rounded(report), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
