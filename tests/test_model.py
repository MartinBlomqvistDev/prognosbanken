from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from prognos.config import load_sources
from prognos.features import build_features
from prognos.model import (
    CALIBRATION_DAYS,
    MIN_TRAIN_DAYS,
    add_derived,
    feature_columns,
    fit,
    month_folds,
    paired_skill,
    pinball,
    rolling_backtest,
)
from tests.test_features import _synthetic


@pytest.fixture(scope="module")
def frame():
    sources = load_sources()
    start = datetime(2024, 1, 1, tzinfo=UTC)
    dayahead, volumes, consumption = _synthetic(
        start, MIN_TRAIN_DAYS + CALIBRATION_DAYS + 80
    )
    rng = np.random.default_rng(1)
    dayahead["eur_per_mwh"] = (
        50
        + 20 * np.sin(np.arange(len(dayahead)) * 2 * np.pi / 24)
        + rng.normal(0, 3, len(dayahead))
    )
    return build_features(dayahead, volumes, consumption, sources)


def test_feature_columns_exclude_targets_meta_and_availability(frame):
    cols = feature_columns(add_derived(frame))
    assert "price" not in cols and "wind" not in cols
    assert not any(c.startswith("avail_") for c in cols)
    assert "issue_utc" not in cols and "segment" not in cols
    assert {"price_lag1d", "d_mean", "d_rank", "hour_local"} <= set(cols)


def test_month_folds_cover_test_window(frame):
    folds = month_folds(frame, date(2025, 2, 10))
    assert folds[0] == (date(2025, 2, 1), date(2025, 3, 1))
    assert folds[-1][1] > frame["issue_day"].max()


def test_rolling_backtest_never_trains_on_the_fold(frame):
    test_start = frame["issue_day"].min() + pd.Timedelta(
        days=MIN_TRAIN_DAYS + CALIBRATION_DAYS + 45
    )
    test_start = pd.Timestamp(test_start).date()
    preds = rolling_backtest(frame, "price", test_start)
    assert preds["issue_day"].min() >= test_start.replace(day=1)
    assert {"pred", "q10", "q50", "q90", "fold", "train_days"} <= set(preds.columns)
    # train_days grows fold by fold because each fold adds the previous month
    per_fold = preds.groupby("fold")["train_days"].first()
    assert per_fold.is_monotonic_increasing
    assert preds["pred"].notna().all()
    assert (preds["q10"] <= preds["q50"]).all() and (preds["q50"] <= preds["q90"]).all()
    assert (preds["q50"] == preds["pred"]).all()


def test_refit_learns_the_held_out_days_and_keeps_their_offsets(frame):
    data = add_derived(frame).dropna(subset=["price"])
    features = feature_columns(data)
    days = sorted(data["issue_day"].unique())
    recent = data["issue_day"] >= days[-CALIBRATION_DAYS]
    data = data.assign(price=data["price"].where(~recent, data["price"] + 500))

    held = fit(data, features, "price")
    full = fit(data, features, "price", refit=True)

    assert held.point_days == len(days) - CALIBRATION_DAYS
    assert full.point_days == full.train_days == len(days)
    assert (full.offset_low, full.offset_high) == (held.offset_low, held.offset_high)
    truth = data.loc[recent, "price"]
    error_full = (full.predict(data[recent])["pred"] - truth).abs().mean()
    error_held = (held.predict(data[recent])["pred"] - truth).abs().mean()
    assert error_full < error_held / 3


def test_pinball_and_paired_skill():
    y = pd.Series([10.0, 10.0])
    assert pinball(y, pd.Series([8.0, 12.0]), 0.9).tolist() == pytest.approx([1.8, 0.2])
    model = pd.Series([1.0, 1.0, 1.0, 1.0])
    base = pd.Series([2.0, 2.0, 2.0, 2.0])
    skill, lo, hi = paired_skill(model, base)
    assert skill == pytest.approx(0.5)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.5)
