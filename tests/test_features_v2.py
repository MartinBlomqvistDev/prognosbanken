from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from prognos.config import load_sources
from prognos.features import (
    add_neighbour_prices,
    add_reservoirs,
    add_weather,
    build_features_v2,
    build_features_v3,
    leakage_violations,
    reservoir_table,
    target_frame,
)
from prognos.inputs import allowed_run, run_utc_for
from prognos.live import MODEL_NAME, eras, summary
from tests.test_features import _synthetic


@pytest.fixture(scope="module")
def sources():
    return load_sources()


def _weather(sources, first_run: datetime, days: int) -> pd.DataFrame:
    source = sources.sources["openmeteo_ifs"]
    length = source.forecast_days * 24
    frames = []
    for offset in range(days):
        run = first_run + timedelta(days=offset)
        hours = pd.date_range(run, periods=length, freq="1h", tz=UTC)
        for point in source.points:
            frame = pd.DataFrame({"run_utc": run, "point": point, "time_utc": hours})
            for i, var in enumerate(source.variables):
                frame[var] = np.arange(length, dtype=float) + i * 1000 + offset
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _neighbours(start: datetime, days: int) -> pd.DataFrame:
    hours = pd.date_range(start, periods=days * 24, freq="1h", tz=UTC)
    frames = []
    for i, zone in enumerate(("DK2", "SE3", "DE_LU")):
        frames.append(
            pd.DataFrame(
                {
                    "time_utc": hours,
                    "zone": zone,
                    "psr_type": None,
                    "resolution_minutes": 60,
                    "value": np.arange(len(hours), dtype=float) * (i + 2),
                    "first_seen_utc": start,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _reservoir() -> pd.DataFrame:
    weeks = pd.date_range("2022-01-03", periods=200, freq="7D", tz=UTC)
    frames = []
    for zone, base in (("SE", 20e6), ("NO", 60e6)):
        frames.append(
            pd.DataFrame(
                {
                    "time_utc": weeks,
                    "zone": zone,
                    "psr_type": None,
                    "resolution_minutes": 10080,
                    "value": base + np.arange(200) * 1e4,
                    "first_seen_utc": weeks[0],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_weather_joins_the_run_of_the_day_before_at_the_target_hour(sources):
    first_run = datetime(2025, 6, 1, 12, tzinfo=UTC)
    weather = _weather(sources, first_run, 5)
    frame = target_frame(date(2025, 6, 3), date(2025, 6, 3), sources)
    frame = add_weather(frame, weather, sources)
    run = run_utc_for(date(2025, 6, 3), sources.sources["openmeteo_ifs"])
    assert run == datetime(2025, 6, 2, 12, tzinfo=UTC)
    # Target 2025-06-04 00:00 local is 2025-06-03 22:00 UTC: 34 hours after the run,
    # run offset 1 in the synthetic series.
    first = frame.iloc[0]
    assert first["t2m_malmo"] == pytest.approx(34 + 1)
    assert first["ws100_kalmar"] == pytest.approx(34 + 2000 + 1)
    assert first["avail_t2m_malmo"] == pd.Timestamp(run) + pd.Timedelta(hours=7)
    assert frame["ws100_mean_day"].nunique() == 1
    assert leakage_violations(frame).empty


def test_weather_falls_back_to_an_older_run_of_the_same_day(sources):
    source = sources.sources["openmeteo_ifs"]
    first_run = datetime(2025, 6, 1, 12, tzinfo=UTC)
    weather = _weather(sources, first_run, 5)
    # Drop the 12 UTC run of 2025-06-02 and add a 00 UTC run of that day.
    gone = pd.Timestamp("2025-06-02T12:00Z")
    weather = weather[weather["run_utc"] != gone]
    older = _weather(sources, datetime(2025, 6, 2, 0, tzinfo=UTC), 1)
    weather = pd.concat([weather, older], ignore_index=True)
    archived = {t.to_pydatetime() for t in weather["run_utc"].drop_duplicates()}
    assert allowed_run(date(2025, 6, 3), source, archived) == datetime(
        2025, 6, 2, 0, tzinfo=UTC
    )
    assert allowed_run(date(2025, 6, 2), source, archived) == datetime(
        2025, 6, 1, 12, tzinfo=UTC
    )
    assert allowed_run(date(2025, 6, 20), source, archived) is None
    # No run at all on 2025-06-04: the 12 UTC run of 2025-06-03 is the fallback.
    without = {r for r in archived if r.date() != date(2025, 6, 4)}
    assert allowed_run(date(2025, 6, 5), source, without) == datetime(
        2025, 6, 3, 12, tzinfo=UTC
    )
    frame = target_frame(date(2025, 6, 3), date(2025, 6, 3), sources)
    frame = add_weather(frame, weather, sources)
    assert frame["t2m_malmo"].notna().all()
    assert frame["avail_t2m_malmo"].iloc[0] == pd.Timestamp("2025-06-02T07:00Z")
    assert leakage_violations(frame).empty


def test_weather_is_missing_when_the_run_is_absent(sources):
    weather = _weather(sources, datetime(2025, 6, 1, 12, tzinfo=UTC), 2)
    frame = target_frame(date(2025, 6, 10), date(2025, 6, 10), sources)
    frame = add_weather(frame, weather, sources)
    assert frame["t2m_malmo"].isna().all()


def test_neighbour_prices_lag_one_local_day_with_price_availability(sources):
    start = datetime(2025, 5, 20, tzinfo=UTC)
    dayahead, _, _ = _synthetic(start, 20)
    from prognos.features import add_lagged, dayahead_available_utc, hourly_price

    frame = target_frame(date(2025, 6, 1), date(2025, 6, 1), sources)
    price = hourly_price(dayahead)
    frame = add_lagged(
        frame,
        price,
        "price",
        (1,),
        lambda at: dayahead_available_utc(at, sources),
        sources.tz,
    )
    frame = add_neighbour_prices(frame, _neighbours(start, 20), sources)
    assert {
        "price_dk2_lag1d",
        "price_se3_spread_lag1d",
        "avail_price_de_lu_lag1d",
    } <= set(frame.columns)
    # DK2 is 2x the SE4 synthetic price, so the spread equals SE4's lag-1 price.
    assert np.allclose(frame["price_dk2_spread_lag1d"], frame["price_lag1d"])
    assert (frame["avail_price_dk2_lag1d"] == frame["avail_price_lag1d"]).all()
    assert leakage_violations(frame).empty


def test_reservoir_uses_only_weeks_public_two_weeks_after_they_start(sources):
    table = reservoir_table(_reservoir())
    se = table[table["zone"] == "SE"].sort_values("time_utc")
    # The first year has no earlier years, so no prior mean.
    assert se["prior_mean"].iloc[0] != se["prior_mean"].iloc[0]  # NaN
    # Week 2 of 2024 sees the mean of week 2 in 2022 and 2023, nothing later.
    row = se[(se["year"] == 2024) & (se["week"] == 2)].iloc[0]
    earlier = se[(se["year"] < 2024) & (se["week"] == 2)]["value"]
    assert row["prior_mean"] == pytest.approx(earlier.mean())
    frame = target_frame(date(2024, 2, 1), date(2024, 2, 1), sources)
    frame = add_reservoirs(frame, _reservoir(), sources)
    chosen = frame["avail_res_se"].iloc[0]
    assert chosen <= frame["issue_utc"].iloc[0]
    assert chosen > frame["issue_utc"].iloc[0] - pd.Timedelta(days=7)
    assert leakage_violations(frame).empty
    assert frame["res_no"].iloc[0] > frame["res_se"].iloc[0]


def test_build_features_v2_starts_at_the_first_issue_day_with_a_run(sources):
    start = datetime(2025, 5, 1, tzinfo=UTC)
    dayahead, volumes, consumption = _synthetic(start, 40)
    first_run = datetime(2025, 5, 20, 12, tzinfo=UTC)
    frame = build_features_v2(
        dayahead,
        volumes,
        consumption,
        _weather(sources, first_run, 15),
        _neighbours(start, 40),
        _reservoir(),
        sources,
    )
    assert frame["issue_day"].min() == date(2025, 5, 21)
    assert leakage_violations(frame).empty
    with_runs = frame[frame["issue_day"] <= date(2025, 6, 4)]
    assert with_runs["t2m_malmo"].notna().all()
    # The day after the last run still gets that run as fallback; later days nothing.
    assert frame[frame["issue_day"] > date(2025, 6, 5)]["t2m_malmo"].isna().all()
    assert {"price_dk2_lag1d", "res_se_anom", "ws100_max"} <= set(frame.columns)


def test_eras_split_the_scorecard_by_model_and_keep_v1_for_unnamed_rows():
    rows = []
    for i, model in enumerate([None, None, "lgbm_l1_conformal_v2"]):
        row = {
            "issue_day": f"2026-11-0{i + 1}",
            "status": "scored",
            "mae_model": 10.0 + i,
            "mae_persistence": 20.0,
            "model_beat_persistence": True,
            "coverage_10_90": 0.8,
        }
        if model:
            row["model"] = model
        rows.append(row)
    scorecard = pd.DataFrame(rows)
    out = eras(scorecard)
    assert [e["model"] for e in out] == [MODEL_NAME, "lgbm_l1_conformal_v2"]
    assert out[0]["days_scored"] == 2 and out[1]["days_scored"] == 1
    assert summary(scorecard)["eras"] == out
    assert summary(pd.DataFrame())["eras"] == []


def test_version_3_keeps_the_days_before_the_first_run(sources):
    start = datetime(2025, 5, 1, tzinfo=UTC)
    dayahead, volumes, consumption = _synthetic(start, 40)
    first_run = datetime(2025, 5, 20, 12, tzinfo=UTC)
    frame = build_features_v3(
        dayahead, volumes, consumption, _weather(sources, first_run, 15), sources
    )
    assert frame["issue_day"].min() < date(2025, 5, 21)
    before = frame[frame["issue_day"] < date(2025, 5, 21)]
    after = frame[frame["issue_day"].between(date(2025, 5, 21), date(2025, 6, 4))]
    assert before["t2m_malmo"].isna().all()
    assert before["ws100_mean_day"].isna().all()
    assert after["t2m_malmo"].notna().all()
    assert not [c for c in frame.columns if c.startswith(("res_", "price_dk2"))]
    assert leakage_violations(frame).empty
