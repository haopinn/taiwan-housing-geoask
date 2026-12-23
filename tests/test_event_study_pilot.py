"""研究回測｜事件研究找得回已知的漲幅，沒有變化時不會算出漲幅；事件前走勢不平行的不採計，受影響的行政區不當對照組。

The event study recovers a known jump, rejects a pre-trend and keeps contaminated towns out of the controls.
"""
from datetime import date

import numpy as np
import polars as pl
import pytest

from research.event_study_pilot import Event, adjust, controls, measure, run, town_quarters, verdict

EVENTS = [Event("A", "a", date(2019, 5, 1), {"甲市": frozenset({"T"})}, frozenset({"X"})),
          Event("B", "b", date(2020, 5, 1), {"甲市": frozenset({"U"})}, frozenset())]


def deals(jump=0.0, trend=0.0, n=25):
    """Towns with their own price level, a shared market path and an age effect; T changes from five quarters on."""
    rng, rows, start = np.random.default_rng(1), [], 2019 * 4 + 1
    for i, town in enumerate(["T", "U", "X", "C1", "C2", "C3", "C4"]):
        for q in range(start - 8, start + 17):
            for _ in range(n):
                age = float(rng.integers(0, 40))
                y = 3 + 0.1 * i + 0.01 * (q - start) - 0.01 * age
                if town == "T":
                    y += trend * (q - start) + (jump if q - start >= 5 else 0)
                rows.append(("甲市", town, "highrise", age, float(rng.integers(20, 50)), 3, y, q))
    return pl.DataFrame(rows, orient="row", schema=["county", "town", "building_type", "age_years", "area_ping", "rooms", "y", "q"])


def test_a_known_jump_is_recovered_net_of_the_market_and_of_age():
    result = run(deals(jump=0.05), EVENTS)["events"][0]
    assert result["parallel"] and result["late_excess_pct"] == pytest.approx(100 * (np.exp(0.05) - 1), abs=0.3)
    assert result["early_excess_pct"] == pytest.approx(0, abs=0.3)
    assert result["placebo"]["at_least_3pct"] == 0


def test_no_change_gives_no_excess_and_a_trend_is_not_parallel():
    assert run(deals(), EVENTS)["events"][0]["late_excess_pct"] == pytest.approx(0, abs=0.3)
    assert not run(deals(trend=0.01), EVENTS)["events"][0]["parallel"]


def test_controls_leave_out_affected_excluded_and_thin_towns():
    cells = town_quarters(adjust(deals()))
    assert controls(cells, EVENTS[0], "甲市", EVENTS) == ["C1", "C2", "C3", "C4"]
    thin = {k: ((5, v[1]) if k[1] == "C4" else v) for k, v in cells.items()}
    assert controls(thin, EVENTS[0], "甲市", EVENTS) == ["C1", "C2", "C3"]


def event(late, parallel=True):
    return {"parallel": parallel, "late_excess_log": np.log1p(late / 100), "late_excess_pct": late}


@pytest.mark.parametrize("late, passed", [([4, 5, 4, 5, 4], True), ([4, 5, 4, 5], False), ([9, 9, 9, 1, 1], False),
                                          ([4, 4, 4, 4, -30], False)])
def test_every_threshold_must_hold(late, passed):
    assert verdict([event(v) for v in late])["passed"] is passed


def test_events_without_a_parallel_run_up_do_not_count():
    assert verdict([event(5) for _ in range(4)] + [event(5, parallel=False)])["passed"] is False


def test_the_slope_limit_is_three_percent_over_eight_quarters():
    ramp = np.concatenate([np.arange(8) * 0.0037, np.zeros(13)])
    assert measure(ramp)["parallel"] and not measure(ramp * 1.03)["parallel"]
