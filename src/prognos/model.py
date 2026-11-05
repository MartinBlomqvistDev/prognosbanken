"""Gradient-boosted price model with rolling monthly retrain and conformal intervals.

Hyperparameters are fixed here before the first run and are not tuned on the
test window. Each test month is predicted by a model trained only on issue
days before that month began; the fold boundary is asserted, not assumed.

Derived features are built from columns the leakage test has already cleared,
so they inherit the clearance by construction: the shape of day D's curve
(mean, spread, position of the target hour within it) is a function of
``price_lag1d`` over the same issue day.
"""

from dataclasses import dataclass
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd

from prognos.baselines import BOOTSTRAP_SAMPLES, RANDOM_SEED, daily_errors
from prognos.fetch import next_month
from prognos.metrics import day_metrics, tail_summary

QUANTILES = (0.1, 0.5, 0.9)
MIN_TRAIN_DAYS = 365
CALIBRATION_DAYS = 90

NUM_ROUNDS = 800
PARAMS = {
    "learning_rate": 0.03,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": RANDOM_SEED,
    "num_threads": 4,
}

META_COLUMNS = {"issue_day", "target_utc", "issue_utc", "segment"}
TARGET_COLUMNS = {"price", "wind", "consumption"}


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Every column that is neither metadata, target nor availability."""
    return [
        c
        for c in frame.columns
        if c not in META_COLUMNS
        and c not in TARGET_COLUMNS
        and not c.startswith("avail_")
    ]


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Shape of day D's curve, from ``price_lag1d`` grouped by issue day."""
    out = frame.copy()
    group = out.groupby("issue_day")["price_lag1d"]
    out["d_mean"] = group.transform("mean")
    out["d_std"] = group.transform("std")
    out["d_min"] = group.transform("min")
    out["d_max"] = group.transform("max")
    out["d_rel"] = out["price_lag1d"] - out["d_mean"]
    out["d_rank"] = group.rank(pct=True)
    out["lag1_minus_lag7"] = out["price_lag1d"] - out["price_lag7d"]
    return out


def month_folds(frame: pd.DataFrame, test_start: date) -> list[tuple[date, date]]:
    """(fold_start, fold_end) for every calendar month from ``test_start``."""
    last = frame["issue_day"].max()
    folds = []
    start = test_start.replace(day=1)
    while start <= last:
        end = next_month(start)
        folds.append((start, end))
        start = end
    return folds


@dataclass(frozen=True)
class Fitted:
    """A point model plus the signed residual quantiles that widen it.

    Split conformal: the model is fitted on all training days except the last
    ``CALIBRATION_DAYS``, the residuals on those held-out days give the 10th
    and 90th percentile offsets, and the interval is the point forecast plus
    those offsets. Residuals come from days the model never saw, which is why
    the interval is honest where the quantile models of the first run were not.
    From version 4 the point model is then trained again on all the training
    days, so ``point_days`` equals ``train_days``. In earlier versions
    ``point_days`` leaves out the held-out days. The offsets still come from the
    model that never saw those days, so for version 4 the interval is no longer
    split conformal in the strict sense.
    """

    booster: lgb.Booster
    features: list[str]
    offset_low: float
    offset_high: float
    train_days: int
    calibration_days: int
    point_days: int

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        pred = self.booster.predict(frame[self.features].astype(float))
        return pd.DataFrame(
            {
                "pred": pred,
                "q10": pred + self.offset_low,
                "q50": pred,
                "q90": pred + self.offset_high,
            },
            index=frame.index,
        )


def _train(frame: pd.DataFrame, features: list[str], target: str) -> lgb.Booster:
    train_set = lgb.Dataset(frame[features].astype(float), label=frame[target])
    return lgb.train({**PARAMS, "objective": "l1"}, train_set, NUM_ROUNDS)


def fit(
    train: pd.DataFrame, features: list[str], target: str, refit: bool = False
) -> Fitted:
    """Fit the point model and calibrate its interval on held-out recent days.

    With ``refit`` the point model is trained again on all the training days,
    the held-out ones included, once the offsets are known.
    """
    days = sorted(train["issue_day"].unique())
    if len(days) < MIN_TRAIN_DAYS + CALIBRATION_DAYS:
        raise ValueError(
            f"need {MIN_TRAIN_DAYS + CALIBRATION_DAYS} days, have {len(days)}"
        )
    split = days[-CALIBRATION_DAYS]
    core = train[train["issue_day"] < split]
    calib = train[train["issue_day"] >= split]
    booster = _train(core, features, target)
    residual = calib[target] - booster.predict(calib[features].astype(float))
    point_days = core["issue_day"].nunique()
    if refit:
        booster = _train(train, features, target)
        point_days = len(days)
    return Fitted(
        booster=booster,
        features=features,
        offset_low=float(np.quantile(residual, QUANTILES[0])),
        offset_high=float(np.quantile(residual, QUANTILES[2])),
        train_days=len(days),
        calibration_days=calib["issue_day"].nunique(),
        point_days=point_days,
    )


def fit_predict_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str,
    refit: bool = False,
) -> pd.DataFrame:
    """Fit on the training days and predict the fold with intervals."""
    out = test[["issue_day", "target_utc", "segment", target, f"{target}_lag1d"]].copy()
    fitted = fit(train, features, target, refit)
    return pd.concat([out, fitted.predict(test)], axis=1)


def rolling_backtest(
    frame: pd.DataFrame, target: str, test_start: date, refit: bool = False
) -> pd.DataFrame:
    """Predict every test month with a model trained on issue days before it.

    Raises:
        AssertionError: If any training row's issue day is not before the fold.
    """
    data = add_derived(frame).dropna(subset=[target])
    features = feature_columns(data)
    predictions = []
    for fold_start, fold_end in month_folds(data, test_start):
        train = data[data["issue_day"] < fold_start]
        test = data[(data["issue_day"] >= fold_start) & (data["issue_day"] < fold_end)]
        if test.empty:
            continue
        assert train["issue_day"].max() < fold_start
        assert train["issue_day"].nunique() >= MIN_TRAIN_DAYS
        fold = fit_predict_fold(train, test, features, target, refit)
        fold["fold"] = f"{fold_start:%Y-%m}"
        fold["train_days"] = train["issue_day"].nunique()
        predictions.append(fold)
    return pd.concat(predictions, ignore_index=True)


# Scoring


def pinball(y: pd.Series, q_pred: pd.Series, q: float) -> pd.Series:
    diff = y - q_pred
    return np.maximum(q * diff, (q - 1) * diff)


def paired_skill(
    model_daily: pd.Series, baseline_daily: pd.Series
) -> tuple[float, float, float]:
    """Skill 1 - MAE_model / MAE_baseline with a bootstrap interval over days.

    The interval is on the paired daily difference, so the same days enter both
    sides of every resample.
    """
    joined = pd.concat(
        [model_daily.rename("m"), baseline_daily.rename("b")], axis=1
    ).dropna()
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.integers(0, len(joined), size=(BOOTSTRAP_SAMPLES, len(joined)))
    m = joined["m"].to_numpy()[idx].mean(axis=1)
    b = joined["b"].to_numpy()[idx].mean(axis=1)
    skills = 1 - m / b
    point = 1 - joined["m"].mean() / joined["b"].mean()
    return (
        float(point),
        float(np.percentile(skills, 2.5)),
        float(np.percentile(skills, 97.5)),
    )


def score_predictions(
    predictions: pd.DataFrame, baselines_frame: pd.DataFrame, target: str
) -> pd.DataFrame:
    """Score the model per segment against persistence on the same days."""
    rows = []
    merged = predictions
    for segment, seg in [("all", merged)] + list(merged.groupby("segment")):
        model_daily = daily_errors(seg, target, "pred")
        base_daily = daily_errors(seg, target, f"{target}_lag1d")
        skill, lo, hi = paired_skill(model_daily["ae"], base_daily["ae"])
        covered = ((seg[target] >= seg["q10"]) & (seg[target] <= seg["q90"])).mean()
        pin = {
            f"pinball_q{int(q * 100):02d}": float(
                pinball(seg[target], seg[f"q{int(q * 100):02d}"], q).mean()
            )
            for q in QUANTILES
        }
        days = pd.DataFrame(
            [
                day_metrics(day[target], day["pred"], day[f"{target}_lag1d"])
                for _, day in seg.sort_values("target_utc").groupby("issue_day")
            ]
        )
        tails = tail_summary(days)
        rows.append(
            {
                "segment": segment,
                "target": target,
                "days": int(len(model_daily)),
                "mae_model": float(model_daily["ae"].mean()),
                "mae_persistence": float(base_daily["ae"].mean()),
                "bias_model": float((seg["pred"] - seg[target]).mean()),
                "bias_persistence": float(
                    (seg[f"{target}_lag1d"] - seg[target]).mean()
                ),
                "rmse_model": float(np.sqrt(model_daily["se"].mean())),
                "skill_vs_persistence": skill,
                "skill_ci_low": lo,
                "skill_ci_high": hi,
                "coverage_10_90": float(covered),
                **pin,
                **{
                    k: v
                    for k, v in tails.items()
                    if k.startswith(
                        ("peak_hit_rate", "trough_hit_rate", "neg_", "battery_")
                    )
                },
            }
        )
    return pd.DataFrame(rows)


def monthly_table(predictions: pd.DataFrame, target: str) -> pd.DataFrame:
    """MAE per fold for the model and persistence, for the write-up."""
    merged = predictions.copy()
    merged["ae_model"] = (merged["pred"] - merged[target]).abs()
    merged["ae_persistence"] = (merged[f"{target}_lag1d"] - merged[target]).abs()
    merged["error_model"] = merged["pred"] - merged[target]
    return (
        merged.groupby("fold")
        .agg(
            days=("issue_day", "nunique"),
            train_days=("train_days", "first"),
            mae_model=("ae_model", "mean"),
            mae_persistence=("ae_persistence", "mean"),
            bias_model=("error_model", "mean"),
        )
        .reset_index()
    )
