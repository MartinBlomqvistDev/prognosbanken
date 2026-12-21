"""Version 5 candidates, run beside the live forecast without touching it.

A candidate issues its own forecast every morning from the same inputs the live
job fetched, and its record lives on the ``shadow`` branch, never in
``forecasts/`` or ``scorecard/``. The live code path does not import this
module.

The candidate in the shadow is version 4 with a second set of weather
columns: the same ECMWF IFS run at points in SE3, Denmark and Germany, where the
price SE4 couples to is set (``openmeteo_ifs_wide`` in ``config/sources.yaml``).
The columns are built under version 4's availability rule and the model is
version 4's, refitted on the same days.

Two earlier candidates are kept here because ``pipeline/09_select_v5.py``
reruns them: a normalised target (each price centred on the median of the last
``window`` days of SE4 prices and divided by their median absolute deviation)
and an average of version 4 with models trained on shorter windows. Neither
passed the gate below, so neither issues.

Before a candidate may enter the shadow it has to pass a gate on the rule's
year, issue days 2024-07-01 to 2025-06-30, which lie before the test window: its
MAE there must be lower than version 4's, refitted on the same folds from the
same feature table (``pipeline/09_select_v5.py``). The gate was written on
2026-12-18, after the median/MAD and window-averaging candidates had failed it
and before the wide-weather candidate was run. The rule that then decides
between a candidate and version 4 on forward days was written before the first
shadow forecast and is stated in the README.

A fourth candidate adds the German gas price and the EU allowance auction price
to the wide weather (``add_fuel``). Its gate, written on 2026-12-21 before any
run with these prices, is stricter: its MAE on the rule's year must be lower
than both version 4's and the wide-weather candidate's on the same folds. Both
prices are used with their owners' written permission, on the condition that
they are not published, so they stay in the local cache and the run-time
feature table and never reach a committed file. It did not pass, so it does
not issue.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from prognos.config import Sources
from prognos.features import (
    add_weather,
    archived_runs,
    build_features_v3,
    hourly_price,
    leakage_violations,
)
from prognos.inputs import allowed_run
from prognos.live import LateIssueError, gate_closure_utc
from prognos.metrics import battery_schedule, battery_value
from prognos.model import (
    Fitted,
    _train,
    add_derived,
    feature_columns,
    fit,
    paired_skill,
)

TARGET = "price"
NORMALISED = "price_norm"
MAD_FLOOR = 1.0
WINDOWS = (28, 56, 91)
WINDOW = 91
DECISION_DAYS = 60

# Price columns that carry a level are centred and scaled; differences and
# spreads are only scaled; ranks and every non-price feature are left alone.
LEVEL_COLUMNS = (
    "price_lag1d",
    "price_lag2d",
    "price_lag3d",
    "price_lag6d",
    "price_lag7d",
    "price_mean_samehour",
    "d_mean",
    "d_min",
    "d_max",
)
SPREAD_COLUMNS = ("d_std", "d_rel", "lag1_minus_lag7")


def level_and_scale(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    """Median and MAD of the last ``window`` days of prices, per issue day.

    Day ``d`` uses ``price_lag1d`` of issue days ``d - window + 1`` to ``d``,
    every hour of each. Days with fewer than ``window`` days behind them get
    NaN and are left out of training.
    """
    days = (
        frame.groupby("issue_day")["price_lag1d"]
        .apply(lambda s: s.to_numpy())
        .sort_index()
    )
    values = list(days.to_numpy())
    level = np.full(len(values), np.nan)
    scale = np.full(len(values), np.nan)
    for i in range(window - 1, len(values)):
        pooled = np.concatenate(values[i - window + 1 : i + 1])
        pooled = pooled[np.isfinite(pooled)]
        if pooled.size == 0:
            continue
        median = float(np.median(pooled))
        level[i] = median
        scale[i] = max(float(np.median(np.abs(pooled - median))), MAD_FLOOR)
    return pd.DataFrame({"issue_day": days.index, "level": level, "scale": scale})


def normalise(data: pd.DataFrame, window: int) -> pd.DataFrame:
    """``data`` with prices in units of the recent MAD around the recent median."""
    stats = level_and_scale(data, window).set_index("issue_day")
    out = data.copy()
    out["level"] = out["issue_day"].map(stats["level"])
    out["scale"] = out["issue_day"].map(stats["scale"])
    for col in LEVEL_COLUMNS:
        out[col] = (out[col] - out["level"]) / out["scale"]
    for col in SPREAD_COLUMNS:
        out[col] = out[col] / out["scale"]
    out[NORMALISED] = (out[TARGET] - out["level"]) / out["scale"]
    return out


def candidate_features(data: pd.DataFrame) -> list[str]:
    """Version 4's features; the level and scale themselves stay out."""
    return [c for c in feature_columns(data) if c not in {NORMALISED, "level", "scale"}]


@dataclass(frozen=True)
class FittedNormalised:
    """Version 4's model fitted on normalised prices, mapped back to EUR/MWh.

    The interval offsets are quantiles of normalised residuals, so they widen
    and narrow with the recent MAD.
    """

    inner: Fitted

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        norm = self.inner.predict(frame)
        level, scale = frame["level"], frame["scale"]
        return norm.mul(scale, axis=0).add(level, axis=0)


def fit_normalised(train: pd.DataFrame, features: list[str]) -> FittedNormalised:
    """Fit on normalised rows; the point model is refitted on all days, as in v4."""
    usable = train.dropna(subset=[NORMALISED, "level"])
    return FittedNormalised(fit(usable, features, NORMALISED, refit=True))


def rolling_backtest_normalised(
    frame: pd.DataFrame, first: date, end: date, window: int
) -> pd.DataFrame:
    """Monthly folds from ``first`` to ``end``, each trained on days before it."""
    raw = add_derived(frame).dropna(subset=[TARGET])
    data = normalise(raw, window)
    features = candidate_features(data)
    parts = []
    start = first
    while start < end:
        stop = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        train = data[data["issue_day"] < start]
        test = data[(data["issue_day"] >= start) & (data["issue_day"] < stop)]
        if not test.empty:
            assert train["issue_day"].max() < start
            pred = fit_normalised(train, features).predict(test)
            keys = test[["issue_day", "target_utc", TARGET]]
            parts.append(pd.concat([keys, pred], axis=1))
        start = stop
    return pd.concat(parts, ignore_index=True)


# Candidate 3: calibration-window averaging (Marcjasz, Serafin and Weron 2018).
# Version 4 is kept and averaged with models trained on only the newest days,
# so a change of regime reaches the forecast within weeks.

SHORT_WINDOWS = ((112,), (56, 112))
FOLD_DAYS = 7


def averaged_backtest(
    frame: pd.DataFrame, first: date, end: date, fold_days: int = FOLD_DAYS
) -> pd.DataFrame:
    """Version 4 and each averaged variant, refitted every ``fold_days`` days.

    Weekly folds instead of monthly ones, because a model trained on the last
    56 days goes stale within a month; version 4 is refitted on the same days,
    so the comparison is paired. Every variant is an equal-weight mean of
    version 4 and the short-window models.
    """
    data = add_derived(frame).dropna(subset=[TARGET])
    features = feature_columns(data)
    widths = sorted({w for combo in SHORT_WINDOWS for w in combo})
    parts = []
    start = first
    while start < end:
        stop = min(start + timedelta(days=fold_days), end)
        train = data[data["issue_day"] < start]
        test = data[(data["issue_day"] >= start) & (data["issue_day"] < stop)]
        fold_start, start = start, stop
        if test.empty:
            continue
        assert train["issue_day"].max() < fold_start
        days = sorted(train["issue_day"].unique())
        x = test[features].astype(float)
        out = test[["issue_day", "target_utc", TARGET]].copy()
        out["pred_v4"] = fit(train, features, TARGET, refit=True).booster.predict(x)
        short = {}
        for width in widths:
            recent = train[train["issue_day"] >= days[-width]]
            short[width] = _train(recent, features, TARGET).predict(x)
        for combo in SHORT_WINDOWS:
            stack = [out["pred_v4"].to_numpy(), *(short[w] for w in combo)]
            out[f"pred_avg_{'_'.join(map(str, combo))}"] = np.mean(stack, axis=0)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


# Candidate 4: tomorrow's weather where the price SE4 follows is set. SE4's
# daily price changes move with SE3's and Germany's, and the weather for the
# target day is the only input that has ever improved the model; version 4 sees
# it at six points in and around SE4 only.

WIDE_SOURCE = "openmeteo_ifs_wide"
WIDE_PREFIX = "w_"
CANDIDATES = {"wide_weather": "lgbm_l1_conformal_v5_wide_weather"}


def add_wide_weather(
    frame: pd.DataFrame, weather: pd.DataFrame, sources: Sources
) -> pd.DataFrame:
    """``frame`` with the wide run joined under the same availability rule.

    The columns are built exactly as version 4's weather columns and prefixed
    with ``w_``, so neither set overwrites the other.
    """
    swapped = sources.model_copy(
        update={
            "sources": {
                **sources.sources,
                "openmeteo_ifs": sources.sources[WIDE_SOURCE],
            }
        }
    )
    keys = ["issue_day", "target_utc"]
    joined = add_weather(frame[keys].copy(), weather, swapped).drop(columns=keys)
    joined.columns = [
        f"avail_{WIDE_PREFIX}{c.removeprefix('avail_')}"
        if c.startswith("avail_")
        else f"{WIDE_PREFIX}{c}"
        for c in joined.columns
    ]
    return pd.concat([frame, joined], axis=1)


# Candidate 4: the gas and carbon prices, on top of the wide weather.

GAS_SOURCE = "the_gas"
EUA_SOURCE = "eex_eua"
FUEL_COLUMNS = {GAS_SOURCE: "gas_vtp", EUA_SOURCE: "eua_auction"}


def add_fuel(
    frame: pd.DataFrame, fuel: dict[str, pd.DataFrame], sources: Sources
) -> pd.DataFrame:
    """``frame`` with the newest gas and carbon price public at each issue time.

    A day's value is public ``hours`` after its interval ends, by the source's
    availability rule, and each row takes the newest value public by its
    ``issue_utc``: the gas day two days before the issue day, and the last
    auction on or before the day before, carried over weekends and holidays.
    One value per issue day, the same for every hour.
    """
    out = frame.copy()
    order = out["issue_utc"].sort_values()
    for name, column in FUEL_COLUMNS.items():
        hours = sources.sources[name].availability.hours
        values = fuel[name][["end_utc", column]].copy()
        values[f"avail_{column}"] = values["end_utc"] + pd.Timedelta(hours=hours)
        values = values.drop(columns="end_utc").sort_values(f"avail_{column}")
        joined = pd.merge_asof(
            order.to_frame().reset_index(),
            values,
            left_on="issue_utc",
            right_on=f"avail_{column}",
            direction="backward",
        ).set_index("index")
        out[column] = joined[column]
        out[f"avail_{column}"] = joined[f"avail_{column}"]
    return out


# The live shadow


def _rows_hash(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def forecast_path(records: Path, candidate: str, day: date) -> Path:
    return records / "forecasts" / candidate / f"{day:%Y-%m-%d}.json"


def scorecard_path(records: Path, candidate: str, day: date) -> Path:
    return records / "scorecard" / candidate / f"{day:%Y-%m-%d}.json"


def issue(
    records: Path,
    candidate: str,
    today: date,
    now_utc: datetime,
    dayahead: pd.DataFrame,
    volumes: pd.DataFrame,
    consumption: pd.DataFrame,
    weather: pd.DataFrame,
    wide: pd.DataFrame,
    sources: Sources,
) -> Path:
    """Write the candidate's forecast for ``today``, under the live job's rules.

    Raises:
        FileExistsError: If the candidate already issued for ``today``.
        LateIssueError: If ``now_utc`` is at or after gate closure.
        RuntimeError: If a feature of today's row became public after now, or a
            source did not arrive.
    """
    path = forecast_path(records, candidate, today)
    if path.exists():
        raise FileExistsError(f"{candidate} already issued for {today}: {path}")
    gate = gate_closure_utc(today, sources)
    if now_utc.astimezone(UTC) >= gate:
        raise LateIssueError(f"past gate closure {gate:%H:%M} UTC for {today}")
    run = allowed_run(today, sources.sources["openmeteo_ifs"], archived_runs(weather))
    wide_run = allowed_run(today, sources.sources[WIDE_SOURCE], archived_runs(wide))
    if wide_run is None:
        # Without it the candidate would be version 4 under another name.
        raise RuntimeError(f"no wide weather run allowed for {today}")
    frame = build_features_v3(
        dayahead, volumes, consumption, weather, sources, end=today
    )
    data = add_derived(add_wide_weather(frame, wide, sources))
    features = feature_columns(data)
    train = data[data["issue_day"] < today].dropna(subset=[TARGET])
    row = data[data["issue_day"] == today].copy()
    if row.empty:
        raise RuntimeError(f"no feature row for issue day {today}")
    row["issue_utc"] = pd.Timestamp(now_utc)
    bad = leakage_violations(row)
    if not bad.empty:
        raise RuntimeError(f"features public after issue time:\n{bad.to_string()}")
    gaps = row[features].isna().sum()
    if (gaps > 1).any():
        raise RuntimeError(f"missing features for {today}: {gaps[gaps > 1].to_dict()}")
    pred = fit(train, features, TARGET, refit=True).predict(row)
    rows = [
        {
            "target_utc": t.isoformat(),
            "pred": round(float(p), 3),
            "q10": round(float(lo), 3),
            "q90": round(float(hi), 3),
            "persistence": round(float(b), 3),
        }
        for t, p, lo, hi, b in zip(
            row["target_utc"],
            pred["pred"],
            pred["q10"],
            pred["q90"],
            row["price_lag1d"],
            strict=True,
        )
    ]
    runs = {"weather_run_utc": run, "wide_weather_run_utc": wide_run}
    document = {
        "issue_day": today.isoformat(),
        "issued_utc": now_utc.astimezone(UTC).isoformat(timespec="seconds"),
        "target_day": (today + timedelta(days=1)).isoformat(),
        "area": sources.area,
        "unit": "EUR/MWh",
        "model": CANDIDATES[candidate],
        **{k: v.isoformat(timespec="minutes") for k, v in runs.items() if v},
        "rows_sha256": _rows_hash(rows),
        "rows": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


def _frame(document: dict) -> pd.DataFrame:
    rows = pd.DataFrame(document["rows"])
    rows["target_utc"] = pd.to_datetime(rows["target_utc"], utc=True)
    if _rows_hash(document["rows"]) != document["rows_sha256"]:
        raise ValueError(f"rows hash mismatch in forecast {document['issue_day']}")
    return rows.set_index("target_utc")


def _on_time(document: dict, sources: Sources) -> bool:
    issued = datetime.fromisoformat(document["issued_utc"])
    return issued < gate_closure_utc(date.fromisoformat(document["issue_day"]), sources)


def score_pair(
    candidate_doc: dict, v4_doc: dict, truth: pd.Series, sources: Sources
) -> dict | None:
    """Candidate against version 4 on one day's hours; None until the truth is in."""
    cand, live = _frame(candidate_doc), _frame(v4_doc)
    hours = cand.index.intersection(live.index)
    actual = truth.reindex(hours)
    if len(hours) == 0 or actual.isna().any():
        return None
    both_on_time = _on_time(candidate_doc, sources) and _on_time(v4_doc, sources)
    record = {
        "issue_day": candidate_doc["issue_day"],
        "target_day": candidate_doc["target_day"],
        "status": "scored" if both_on_time else "late",
        "candidate": candidate_doc["model"],
        "live": v4_doc["model"],
        "hours": int(len(hours)),
        "truth_mean": round(float(actual.mean()), 3),
    }
    for name, rows in (("candidate", cand), ("v4", live)):
        pred = rows.loc[hours, "pred"]
        record[f"mae_{name}"] = round(float((pred - actual).abs().mean()), 3)
        record[f"bias_{name}"] = round(float((pred - actual).mean()), 3)
        record[f"battery_eur_{name}"] = round(
            battery_value(actual, battery_schedule(pred)), 3
        )
    persistence = live.loc[hours, "persistence"]
    record["mae_persistence"] = round(float((persistence - actual).abs().mean()), 3)
    record["scored_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    return record


def score_all(
    records: Path,
    candidate: str,
    live_forecasts: Path,
    dayahead: pd.DataFrame,
    sources: Sources,
) -> list[Path]:
    """Score every candidate day that has a live forecast and complete truth."""
    truth = hourly_price(dayahead)
    written = []
    for src in sorted((records / "forecasts" / candidate).glob("*.json")):
        day = date.fromisoformat(src.stem)
        out = scorecard_path(records, candidate, day)
        live = live_forecasts / src.name
        if out.exists() or not live.exists():
            continue
        record = score_pair(
            json.loads(src.read_text(encoding="utf-8")),
            json.loads(live.read_text(encoding="utf-8")),
            truth,
            sources,
        )
        if record is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(record, indent=1), encoding="utf-8")
            written.append(out)
    return written


def verdict(records: Path, candidate: str) -> dict:
    """The rule: the candidate's first ``DECISION_DAYS`` scored days against version 4.

    The candidate replaces version 4 only if its paired 95 % interval of the
    MAE gain lies above zero and its battery value over the same days is not
    lower. Until the last of those days is scored the verdict is pending, and
    later days never enter.
    """
    files = sorted((records / "scorecard" / candidate).glob("*.json"))
    days = pd.DataFrame([json.loads(f.read_text(encoding="utf-8")) for f in files])
    out = {
        "candidate": candidate,
        "days_needed": DECISION_DAYS,
        "days_scored": 0,
        "verdict": "pending",
    }
    if days.empty:
        return out
    days = days[days["status"] == "scored"].sort_values("issue_day").head(DECISION_DAYS)
    out["days_scored"] = int(len(days))
    if len(days) < DECISION_DAYS:
        return out
    gain, low, high = paired_skill(days["mae_candidate"], days["mae_v4"])
    battery_candidate = float(days["battery_eur_candidate"].mean())
    battery_v4 = float(days["battery_eur_v4"].mean())
    if low > 0 and battery_candidate >= battery_v4:
        decision = "replaces version 4"
    elif high < 0:
        decision = "worse than version 4"
    else:
        decision = "version 4 stays"
    out.update(
        {
            "first_issue_day": str(days["issue_day"].iloc[0]),
            "last_issue_day": str(days["issue_day"].iloc[-1]),
            "mae_candidate": round(float(days["mae_candidate"].mean()), 3),
            "mae_v4": round(float(days["mae_v4"].mean()), 3),
            "gain": round(gain, 3),
            "gain_ci_low": round(low, 3),
            "gain_ci_high": round(high, 3),
            "battery_eur_candidate": round(battery_candidate, 3),
            "battery_eur_v4": round(battery_v4, 3),
            "verdict": decision,
        }
    )
    return out
