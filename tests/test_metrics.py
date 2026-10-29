import numpy as np
import pandas as pd
import pytest

from prognos.metrics import (
    ROUND_TRIP_EFFICIENCY,
    battery_schedule,
    battery_value,
    day_metrics,
    extreme_hour_hits,
    negative_hours,
    tail_summary,
)


def _day(values):
    return pd.Series(np.asarray(values, dtype=float))


def test_extreme_hours_within_one_hour_count_as_hits():
    truth = _day([5, 1, 2, 9, 4])
    assert extreme_hour_hits(truth, _day([4, 2, 1, 8, 9])) == {
        "peak_hit": True,  # forecast peak at 4, truth at 3
        "trough_hit": True,  # forecast trough at 2, truth at 1
    }
    assert extreme_hour_hits(truth, _day([9, 8, 7, 6, 1])) == {
        "peak_hit": False,
        "trough_hit": False,
    }


def test_negative_hours_counts():
    truth = _day([-1, -2, 3, 4])
    assert negative_hours(truth, _day([-1, 5, -3, 4])) == {
        "neg_truth": 2,
        "neg_forecast": 2,
        "neg_both": 1,
    }


def test_battery_charges_before_it_discharges_at_the_best_spread():
    forecast = _day([50, 10, 80, 20, 100])
    assert battery_schedule(forecast) == (1, 4)
    truth = _day([50, 30, 80, 20, 60])
    assert battery_value(truth, (1, 4)) == pytest.approx(
        60 * ROUND_TRIP_EFFICIENCY - 30
    )
    # Perfect foresight on the truth itself picks the true spread.
    assert battery_schedule(truth) == (3, 4) or battery_value(
        truth, battery_schedule(truth)
    ) >= battery_value(truth, (1, 4))
    assert battery_schedule(_day([5])) is None
    assert battery_value(truth, None) == 0.0


def test_day_metrics_and_summary_roll_up():
    truth = _day([-5, 10, 20, 90, 30])
    model = _day([-2, 12, 25, 80, 40])
    persistence = _day([30, 20, 10, 5, 0])
    day = day_metrics(truth, model, persistence)
    assert day["peak_hit_model"] and not day["peak_hit_persistence"]
    assert day["neg_truth"] == 1 and day["neg_both_model"] == 1
    assert day["battery_eur_perfect"] >= day["battery_eur_model"]
    summary = tail_summary(pd.DataFrame([day, day]))
    assert summary["days_with_tail_metrics"] == 2
    assert summary["peak_hit_rate_model"] == 1.0
    assert summary["neg_recall_model"] == 1.0
    assert summary["neg_precision_persistence"] is None
    assert summary["battery_share_of_perfect_model"] <= 1.0
    assert tail_summary(pd.DataFrame({"mae_model": [1.0]})) == {}
