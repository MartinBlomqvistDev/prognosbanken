"""Naive baselines and the scoring they are held to.

Three baselines per target, all built from columns the leakage test has
already cleared:

- persistence: the most recent available same-hour value
- seasonal: the same hour on the same weekday one week earlier
- mean: the mean over the same hour on the available lagged days

Scores are reported per target, per segment and per test window, with a
bootstrap interval over days so a difference between two baselines is never
read from a bare point estimate.
"""

from datetime import date

import numpy as np
import pandas as pd

BASELINES = {
    "price": {
        "persistence": "price_lag1d",
        "seasonal": "price_lag7d",
        "mean": "price_mean_samehour",
    },
    "wind": {"persistence": "wind_lag5d", "seasonal": "wind_lag7d"},
    "consumption": {
        "persistence": "consumption_lag5d",
        "seasonal": "consumption_lag7d",
    },
}

TEST_START = date(2025, 7, 1)
BOOTSTRAP_SAMPLES = 1000
RANDOM_SEED = 20261026


def daily_errors(frame: pd.DataFrame, target: str, column: str) -> pd.DataFrame:
    """Absolute and squared error per issue day, averaged over the day's hours."""
    err = (frame[column] - frame[target]).dropna()
    sub = frame.loc[err.index, ["issue_day"]].assign(ae=err.abs(), se=err**2)
    return sub.groupby("issue_day")[["ae", "se"]].mean()


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def score(frame: pd.DataFrame, window: str) -> pd.DataFrame:
    """Score every baseline on every target within ``frame``.

    Args:
        frame: Feature table rows already restricted to the window.
        window: Label written into the output.

    Returns:
        One row per target, baseline and segment.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for segment, seg in [("all", frame)] + list(frame.groupby("segment")):
        for target, baselines in BASELINES.items():
            for name, column in baselines.items():
                daily = daily_errors(seg, target, column)
                if daily.empty:
                    continue
                lo, hi = bootstrap_mean(daily["ae"].to_numpy(), rng)
                rows.append(
                    {
                        "window": window,
                        "segment": segment,
                        "target": target,
                        "baseline": name,
                        "column": column,
                        "days": int(len(daily)),
                        "mae": float(daily["ae"].mean()),
                        "mae_ci_low": lo,
                        "mae_ci_high": hi,
                        "rmse": float(np.sqrt(daily["se"].mean())),
                    }
                )
    return pd.DataFrame(rows)


def skill_table(scores: pd.DataFrame) -> pd.DataFrame:
    """MAE of each baseline relative to persistence, per window, segment, target."""
    keys = ["window", "segment", "target"]
    ref = scores[scores["baseline"] == "persistence"].set_index(keys)["mae"]
    out = scores.set_index(keys).join(ref.rename("mae_persistence"))
    out["skill_vs_persistence"] = 1 - out["mae"] / out["mae_persistence"]
    return out.reset_index()
