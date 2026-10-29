"""Metrics that say what mean absolute error hides.

- The tails: whether the forecast puts the day's peak and trough at the right
  hour, and whether it sees the hours that clear below zero. SE4's cost lives
  there, and MAE averages it away.
- The value of the shape: a toy battery, 1 MW and 1 MWh, one cycle a day,
  round-trip efficiency 0.9. It charges in the hour the forecast calls
  cheapest and discharges in a later hour the forecast calls dearest; the
  realised value is settled at the true prices. Perfect foresight gives the
  ceiling, persistence the floor, and the forecast's worth is where it lands
  between them, in EUR per day. Not a trading result; a unit the buyer uses.
"""

import numpy as np
import pandas as pd

ROUND_TRIP_EFFICIENCY = 0.9
HOUR_TOLERANCE = 1


def _argmax_hour(values: pd.Series) -> int:
    return int(np.argmax(values.to_numpy()))


def _argmin_hour(values: pd.Series) -> int:
    return int(np.argmin(values.to_numpy()))


def extreme_hour_hits(truth: pd.Series, forecast: pd.Series) -> dict[str, bool]:
    """Whether the forecast's peak and trough fall within one hour of the truth's."""
    return {
        "peak_hit": abs(_argmax_hour(truth) - _argmax_hour(forecast)) <= HOUR_TOLERANCE,
        "trough_hit": abs(_argmin_hour(truth) - _argmin_hour(forecast))
        <= HOUR_TOLERANCE,
    }


def negative_hours(truth: pd.Series, forecast: pd.Series) -> dict[str, int]:
    """Counts behind precision and recall on hours that clear below zero."""
    truth_neg = truth.to_numpy() < 0
    forecast_neg = forecast.to_numpy() < 0
    return {
        "neg_truth": int(truth_neg.sum()),
        "neg_forecast": int(forecast_neg.sum()),
        "neg_both": int((truth_neg & forecast_neg).sum()),
    }


def battery_schedule(forecast: pd.Series) -> tuple[int, int] | None:
    """Charge hour and later discharge hour that maximise the forecast's spread."""
    values = forecast.to_numpy(dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        return None
    best = None
    best_value = -np.inf
    running_min = 0
    for hour in range(1, len(values)):
        if values[hour - 1] < values[running_min]:
            running_min = hour - 1
        value = values[hour] * ROUND_TRIP_EFFICIENCY - values[running_min]
        if value > best_value:
            best_value = value
            best = (running_min, hour)
    return best


def battery_value(truth: pd.Series, schedule: tuple[int, int] | None) -> float:
    """EUR earned by one MWh cycled on ``schedule`` at the true prices."""
    if schedule is None:
        return 0.0
    charge, discharge = schedule
    values = truth.to_numpy(dtype=float)
    return float(values[discharge] * ROUND_TRIP_EFFICIENCY - values[charge])


def day_metrics(
    truth: pd.Series, model: pd.Series, persistence: pd.Series
) -> dict[str, float | int | bool]:
    """Every tail and value metric for one delivery day, model beside persistence."""
    out: dict[str, float | int | bool] = {}
    for name, forecast in (("model", model), ("persistence", persistence)):
        hits = extreme_hour_hits(truth, forecast)
        out[f"peak_hit_{name}"] = hits["peak_hit"]
        out[f"trough_hit_{name}"] = hits["trough_hit"]
        neg = negative_hours(truth, forecast)
        out[f"neg_forecast_{name}"] = neg["neg_forecast"]
        out[f"neg_both_{name}"] = neg["neg_both"]
        out[f"battery_eur_{name}"] = round(
            battery_value(truth, battery_schedule(forecast)), 3
        )
    out["neg_truth"] = negative_hours(truth, model)["neg_truth"]
    out["battery_eur_perfect"] = round(battery_value(truth, battery_schedule(truth)), 3)
    return out


def tail_summary(scored: pd.DataFrame) -> dict[str, float | int]:
    """Rates over scored days; NaN-safe for days scored before these columns existed."""
    out: dict[str, float | int] = {}
    if "peak_hit_model" not in scored.columns:
        return out
    days = scored.dropna(subset=["peak_hit_model"])
    if days.empty:
        return out
    out["days_with_tail_metrics"] = int(len(days))
    for name in ("model", "persistence"):
        out[f"peak_hit_rate_{name}"] = round(float(days[f"peak_hit_{name}"].mean()), 3)
        out[f"trough_hit_rate_{name}"] = round(
            float(days[f"trough_hit_{name}"].mean()), 3
        )
        predicted = float(days[f"neg_forecast_{name}"].sum())
        both = float(days[f"neg_both_{name}"].sum())
        out[f"neg_precision_{name}"] = round(both / predicted, 3) if predicted else None
        out[f"battery_eur_{name}"] = round(float(days[f"battery_eur_{name}"].sum()), 1)
    truth_neg = float(days["neg_truth"].sum())
    out["neg_hours_truth"] = int(truth_neg)
    for name in ("model", "persistence"):
        both = float(days[f"neg_both_{name}"].sum())
        out[f"neg_recall_{name}"] = round(both / truth_neg, 3) if truth_neg else None
    perfect = float(days["battery_eur_perfect"].sum())
    out["battery_eur_perfect"] = round(perfect, 1)
    for name in ("model", "persistence"):
        out[f"battery_share_of_perfect_{name}"] = (
            round(out[f"battery_eur_{name}"] / perfect, 3) if perfect else None
        )
    return out
