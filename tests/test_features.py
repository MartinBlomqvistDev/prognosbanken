from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from prognos.baselines import score, skill_table
from prognos.config import load_sources
from prognos.features import (
    build_features,
    dayahead_available_utc,
    issue_utc_for,
    leakage_violations,
    target_frame,
)


@pytest.fixture(scope="module")
def sources():
    return load_sources()


def _synthetic(start: datetime, days: int):
    """Hourly day-ahead prices and quarter-hour settlement for ``days`` days."""
    hours = pd.date_range(start, periods=days * 24, freq="1h", tz=UTC)
    quarters = pd.date_range(start, periods=days * 96, freq="15min", tz=UTC)
    dayahead = pd.DataFrame(
        {
            "time_utc": hours,
            "end_utc": hours + pd.Timedelta(hours=1),
            "eur_per_mwh": np.arange(len(hours), dtype=float),
            "sek_per_mwh": np.arange(len(hours), dtype=float) * 11,
        }
    )
    volumes = pd.DataFrame(
        {
            "time_utc": quarters,
            "mba": "SE4",
            "wind": 1.0,
            "windOffshore": 0.5,
            "hydro": 0.0,
            "nuclear": None,
            "solar": 0.0,
            "thermal": 0.0,
            "energyStorage": 0.0,
            "other": 0.0,
            "total": 1.5,
        }
    )
    consumption = pd.DataFrame(
        {
            "time_utc": quarters,
            "mba": "SE4",
            "flex": None,
            "metered": -2.0,
            "profiled": -0.5,
            "total": -2.5,
        }
    )
    return dayahead, volumes, consumption


def test_issue_time_is_ten_local(sources):
    # 2026-07-01 is CEST (UTC+2), so 10:00 local is 08:00 UTC
    assert issue_utc_for(date(2026, 7, 1), sources) == datetime(
        2026, 7, 1, 8, tzinfo=UTC
    )
    # 2026-01-15 is CET (UTC+1)
    assert issue_utc_for(date(2026, 1, 15), sources) == datetime(
        2026, 1, 15, 9, tzinfo=UTC
    )


def test_target_frame_covers_dst_days(sources):
    frame = target_frame(date(2026, 3, 28), date(2026, 3, 28), sources)
    assert len(frame) == 23  # 2026-03-29 has 23 local hours
    frame = target_frame(date(2026, 10, 24), date(2026, 10, 24), sources)
    assert len(frame) == 25  # 2026-10-25 has 25 local hours


def test_dayahead_availability_is_1300_day_before(sources):
    delivery = pd.Series(pd.to_datetime(["2026-07-02T10:00:00Z"]))
    avail = dayahead_available_utc(delivery, sources)
    assert avail.iloc[0] == pd.Timestamp("2026-07-01T11:00:00Z")


def test_build_features_has_no_leakage_and_correct_lags(sources):
    start = datetime(2026, 6, 1, tzinfo=UTC)
    dayahead, volumes, consumption = _synthetic(start, 30)
    frame = build_features(dayahead, volumes, consumption, sources)
    assert leakage_violations(frame).empty
    assert frame["issue_day"].min() >= date(2026, 6, 9)
    row = frame.iloc[40]
    expected_lag1 = dayahead.set_index("time_utc")["eur_per_mwh"].get(
        row["target_utc"] - timedelta(days=1)
    )
    assert row["price_lag1d"] == expected_lag1
    assert row["wind_lag5d"] == pytest.approx(6.0)  # 4 quarters of 1.5 MWh
    assert row["consumption_lag5d"] == pytest.approx(10.0)


def test_leakage_test_catches_a_bad_shift(sources):
    start = datetime(2026, 6, 1, tzinfo=UTC)
    dayahead, volumes, consumption = _synthetic(start, 20)
    frame = build_features(dayahead, volumes, consumption, sources)
    frame["avail_price_lag1d"] = frame["issue_utc"] + pd.Timedelta(minutes=1)
    bad = leakage_violations(frame)
    assert len(bad) == len(frame)
    assert set(bad["feature"]) == {"price_lag1d"}


def test_baseline_scores_have_intervals_and_skill(sources):
    start = datetime(2026, 6, 1, tzinfo=UTC)
    dayahead, volumes, consumption = _synthetic(start, 30)
    frame = build_features(dayahead, volumes, consumption, sources)
    scores = skill_table(score(frame, "unit"))
    price = scores[(scores["target"] == "price") & (scores["segment"] == "all")]
    assert set(price["baseline"]) == {"persistence", "seasonal", "mean"}
    persistence = price[price["baseline"] == "persistence"].iloc[0]
    assert persistence["mae"] == pytest.approx(24.0)  # synthetic ramp: 24 per day
    assert persistence["mae_ci_low"] <= persistence["mae"] <= persistence["mae_ci_high"]
    assert persistence["skill_vs_persistence"] == pytest.approx(0.0)


def test_shift_local_days_steps_back_calendar_days_on_dst_day(sources):
    from prognos.features import shift_local_days

    # 2026-10-25 23:00 local (CET) is the last hour of the 25-hour day.
    target = pd.Series(pd.to_datetime(["2026-10-25T22:00:00Z"]))
    back_one = shift_local_days(target, 1, sources.tz)
    # One local day earlier at 23:00 local is 2026-10-24 23:00 CEST = 21:00 UTC,
    # not 22:00 UTC, which would be 2026-10-25 00:00 local on the target day.
    assert back_one.iloc[0] == pd.Timestamp("2026-10-24T21:00:00Z")
    # 2026-03-29 02:30 local does not exist; shifting onto it yields NaT.
    target = pd.Series(pd.to_datetime(["2026-03-30T00:30:00Z"]))
    assert pd.isna(shift_local_days(target, 1, sources.tz).iloc[0])


def test_lagged_columns_are_float_even_with_nat_lookups(sources):
    start = datetime(2026, 3, 20, tzinfo=UTC)
    dayahead, volumes, consumption = _synthetic(start, 20)
    frame = build_features(dayahead, volumes, consumption, sources)
    lagged = [c for c in frame.columns if "_lag" in c and not c.startswith("avail_")]
    assert lagged
    for col in lagged:
        assert frame[col].dtype.kind == "f", col
