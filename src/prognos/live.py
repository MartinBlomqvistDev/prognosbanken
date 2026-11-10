"""The live loop: issue one forecast a day, score it when the truth arrives.

Two rules make the record trustworthy:

- A forecast file is written once and never rewritten. ``issue`` refuses to
  run twice for the same day. The file carries the issue time and a sha256 of
  its rows, and the commit that adds it is the timestamp a reader can check
  against the auction's publication time.
- A scorecard file is written once per forecast when every target hour has a
  truth value. Days with no forecast file get a scorecard row that says so.
  Summaries are recomputed from the files, never edited by hand.
- A forecast only counts if it was issued before the auction's gate closure.
  ``issue`` refuses to run after it, and a forecast file whose issue time is
  at or after it is scored with status ``late`` and excluded from every
  summary number. The file stays in the record either way.
"""

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from prognos.config import Sources
from prognos.features import (
    archived_runs,
    build_features,
    build_features_v2,
    build_features_v3,
    hourly_price,
    leakage_violations,
)
from prognos.inputs import allowed_run
from prognos.metrics import day_metrics, tail_summary
from prognos.model import add_derived, feature_columns, fit, paired_skill

ROOT = Path(__file__).resolve().parents[2]
FORECASTS_DIR = ROOT / "forecasts"
SCORECARD_DIR = ROOT / "scorecard"
MODEL_NAMES = {
    1: "lgbm_l1_conformal",
    2: "lgbm_l1_conformal_v2",
    3: "lgbm_l1_conformal_v3",
    4: "lgbm_l1_conformal_v4",
}
MODEL_NAME = MODEL_NAMES[1]
FEATURE_GROUPS = {
    1: ["calendar", "price_lags", "settlement_lags", "day_shape"],
    2: [
        "calendar",
        "price_lags",
        "settlement_lags",
        "day_shape",
        "ifs_run_12utc_d-1",
        "neighbour_prices",
        "reservoirs",
    ],
    3: [
        "calendar",
        "price_lags",
        "settlement_lags",
        "day_shape",
        "ifs_run_12utc_d-1",
        "full_history",
    ],
    4: [
        "calendar",
        "price_lags",
        "settlement_lags",
        "day_shape",
        "ifs_run_12utc_d-1",
        "full_history",
    ],
}
TARGET = "price"
DRIVERS_SHOWN = 5
READING_DAYS = 30


class LateIssueError(RuntimeError):
    """The clock is past gate closure; a forecast now would not be a forecast."""


def gate_closure_utc(day: date, sources: Sources) -> datetime:
    """When the day-ahead auction for ``day + 1`` stops accepting bids."""
    return datetime.combine(
        day, sources.gate_closure_local, tzinfo=sources.tz
    ).astimezone(UTC)


def _rows_hash(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def forecast_path(day: date) -> Path:
    return FORECASTS_DIR / f"{day:%Y-%m-%d}.json"


def forecast_missing(now_utc: datetime, sources: Sources) -> bool:
    """True when today's gate has passed and no forecast was issued for today.

    Today is the local calendar day, so a run after local midnight looks at a
    day whose auction is still open and finds nothing missing.
    """
    today = now_utc.astimezone(sources.tz).date()
    passed = now_utc.astimezone(UTC) >= gate_closure_utc(today, sources)
    return passed and not forecast_path(today).exists()


def scorecard_path(day: date) -> Path:
    return SCORECARD_DIR / f"{day:%Y-%m-%d}.json"


def issue(
    today: date,
    now_utc: datetime,
    dayahead: pd.DataFrame,
    volumes: pd.DataFrame,
    consumption: pd.DataFrame,
    sources: Sources,
    inputs: dict[str, pd.DataFrame] | None = None,
) -> Path:
    """Fit on every issue day before ``today`` and write today's forecast.

    ``sources.model_version`` picks the feature table. Versions 3 and 4 need
    ``inputs`` with the frame ``weather``, and version 2 also ``neighbours`` and
    ``reservoir``. From version 4 the point model trains on the calibration
    days too.

    Raises:
        FileExistsError: If a forecast for ``today`` already exists.
        LateIssueError: If ``now_utc`` is at or after gate closure.
        RuntimeError: If any feature of today's row became public after now.
    """
    path = forecast_path(today)
    if path.exists():
        raise FileExistsError(f"forecast for {today} already issued: {path}")
    gate = gate_closure_utc(today, sources)
    if now_utc.astimezone(UTC) >= gate:
        raise LateIssueError(
            f"{now_utc.astimezone(UTC):%Y-%m-%d %H:%M} UTC is past gate closure "
            f"{gate:%H:%M} UTC for {today}; not issued"
        )
    version = sources.model_version
    weather_run: dict[str, str] = {}
    if version == 1:
        frame = build_features(dayahead, volumes, consumption, sources, end=today)
    else:
        if inputs is None:
            raise RuntimeError(f"model version {version} needs the forecast inputs")
        run = allowed_run(
            today, sources.sources["openmeteo_ifs"], archived_runs(inputs["weather"])
        )
        if run is not None:
            weather_run = {"weather_run_utc": run.isoformat(timespec="minutes")}
        if version == 2:
            frame = build_features_v2(
                dayahead,
                volumes,
                consumption,
                inputs["weather"],
                inputs["neighbours"],
                inputs["reservoir"],
                sources,
                end=today,
            )
        else:
            frame = build_features_v3(
                dayahead, volumes, consumption, inputs["weather"], sources, end=today
            )
    data = add_derived(frame)
    features = feature_columns(data)
    train = data[data["issue_day"] < today].dropna(subset=[TARGET])
    row = data[data["issue_day"] == today].copy()
    if row.empty:
        raise RuntimeError(f"no feature row for issue day {today}")
    row["issue_utc"] = pd.Timestamp(now_utc)
    bad = leakage_violations(row)
    if not bad.empty:
        raise RuntimeError(f"features public after issue time:\n{bad.to_string()}")
    # One empty hour per column is the DST shift (a lag landing on the
    # ambiguous or nonexistent wall time) and LightGBM takes it as missing.
    # More than one means a source did not arrive, and nothing is issued.
    gaps = row[features].isna().sum()
    if (gaps > 1).any():
        missing = gaps[gaps > 1].to_dict()
        raise RuntimeError(f"missing features for {today}: {missing}")
    fitted = fit(train, features, TARGET, refit=version >= 4)
    pred = fitted.predict(row)
    drivers = top_drivers(fitted, row)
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
    document = {
        "issue_day": today.isoformat(),
        "issued_utc": now_utc.astimezone(UTC).isoformat(timespec="seconds"),
        "target_day": (today + timedelta(days=1)).isoformat(),
        "area": sources.area,
        "unit": "EUR/MWh",
        "model": MODEL_NAMES[version],
        "feature_groups": FEATURE_GROUPS[version],
        **weather_run,
        "train_days": fitted.train_days,
        "calibration_days": fitted.calibration_days,
        "point_model_days": fitted.point_days,
        "interval_offsets": [round(fitted.offset_low, 3), round(fitted.offset_high, 3)],
        "drivers": drivers,
        "rows_sha256": _rows_hash(rows),
        "rows": rows,
    }
    FORECASTS_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


def top_drivers(fitted, row: pd.DataFrame) -> list[dict]:
    """The features that moved tomorrow's forecast most, as mean EUR/MWh over the day.

    LightGBM's per-feature contributions for each hour are averaged over the
    24 rows; the largest by absolute value are kept, with the base value the
    rest are added to. They explain this forecast, not the model in general.
    """
    contrib = fitted.booster.predict(
        row[fitted.features].astype(float), pred_contrib=True
    )
    mean = contrib.mean(axis=0)
    base = float(mean[-1])
    per_feature = pd.Series(mean[:-1], index=fitted.features)
    top = per_feature.reindex(per_feature.abs().sort_values(ascending=False).index)
    out = [
        {"feature": name, "mean_contribution": round(float(value), 3)}
        for name, value in top.head(DRIVERS_SHOWN).items()
    ]
    return [{"feature": "base", "mean_contribution": round(base, 3)}, *out]


def score_one(document: dict, truth: pd.Series, sources: Sources) -> dict | None:
    """Score one forecast document against hourly truth; None if truth is incomplete.

    A forecast issued at or after gate closure is scored like any other but
    carries status ``late``, so the summary can leave it out.
    """
    rows = pd.DataFrame(document["rows"])
    rows["target_utc"] = pd.to_datetime(rows["target_utc"], utc=True)
    rows["truth"] = truth.reindex(rows["target_utc"]).to_numpy()
    if rows["truth"].isna().any():
        return None
    if _rows_hash(document["rows"]) != document["rows_sha256"]:
        raise ValueError(f"rows hash mismatch in forecast {document['issue_day']}")
    ae_model = (rows["pred"] - rows["truth"]).abs()
    ae_persistence = (rows["persistence"] - rows["truth"]).abs()
    covered = (rows["truth"] >= rows["q10"]) & (rows["truth"] <= rows["q90"])
    issued = datetime.fromisoformat(document["issued_utc"])
    gate = gate_closure_utc(date.fromisoformat(document["issue_day"]), sources)
    return {
        "issue_day": document["issue_day"],
        "target_day": document["target_day"],
        "status": "late" if issued >= gate else "scored",
        "model": document.get("model", MODEL_NAME),
        "issued_utc": issued.astimezone(UTC).isoformat(timespec="seconds"),
        "gate_closure_utc": gate.isoformat(timespec="seconds"),
        "hours": int(len(rows)),
        "mae_model": round(float(ae_model.mean()), 3),
        "mae_persistence": round(float(ae_persistence.mean()), 3),
        "model_beat_persistence": bool(ae_model.mean() < ae_persistence.mean()),
        "coverage_10_90": round(float(covered.mean()), 3),
        "truth_mean": round(float(rows["truth"].mean()), 3),
        **day_metrics(rows["truth"], rows["pred"], rows["persistence"]),
        "scored_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def score_all(
    today: date,
    dayahead: pd.DataFrame,
    sources: Sources,
    now_utc: datetime | None = None,
) -> list[Path]:
    """Write one scorecard file per forecast with complete truth, and per missed day.

    A day without a forecast file is marked ``no_forecast`` only once its gate
    closure has passed, since until then the morning job may still issue.
    """
    now_utc = now_utc or datetime.now(UTC)
    truth = hourly_price(dayahead)
    SCORECARD_DIR.mkdir(exist_ok=True)
    written: list[Path] = []
    forecast_days = sorted(
        date.fromisoformat(p.stem) for p in FORECASTS_DIR.glob("*.json")
    )
    if not forecast_days:
        return written
    day = forecast_days[0]
    while day < today:
        out = scorecard_path(day)
        if out.exists():
            day += timedelta(days=1)
            continue
        src = forecast_path(day)
        if src.exists():
            record = score_one(
                json.loads(src.read_text(encoding="utf-8")), truth, sources
            )
        elif now_utc < gate_closure_utc(day, sources):
            record = None
        else:
            record = {
                "issue_day": day.isoformat(),
                "target_day": (day + timedelta(days=1)).isoformat(),
                "status": "no_forecast",
                "scored_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        if record is not None:
            out.write_text(json.dumps(record, indent=1), encoding="utf-8")
            written.append(out)
        day += timedelta(days=1)
    return written


def _signed_error(record: dict) -> dict:
    """Mean forecast minus truth for one day; negative means forecast too low.

    Recomputed from the forecast file and the scorecard's truth mean, so that it
    covers every scored day without rewriting a scorecard.
    """
    path = forecast_path(date.fromisoformat(record["issue_day"]))
    if "truth_mean" not in record or not path.exists():
        return {}
    rows = pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["rows"])
    return {
        "bias_model": round(float(rows["pred"].mean()) - record["truth_mean"], 3),
        "bias_persistence": round(
            float(rows["persistence"].mean()) - record["truth_mean"], 3
        ),
    }


def load_scorecard() -> pd.DataFrame:
    files = sorted(SCORECARD_DIR.glob("*.json"))
    if not files:
        return pd.DataFrame()
    records = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    return pd.DataFrame([{**r, **_signed_error(r)} for r in records])


def _scored_totals(scored: pd.DataFrame) -> dict:
    bias = {
        c: round(float(scored[c].mean()), 3)
        for c in ("bias_model", "bias_persistence")
        if c in scored.columns and scored[c].notna().any()
    }
    return {
        "days_scored": int(len(scored)),
        "mae_model": round(float(scored["mae_model"].mean()), 3),
        "mae_persistence": round(float(scored["mae_persistence"].mean()), 3),
        "skill_vs_persistence": round(
            float(1 - scored["mae_model"].mean() / scored["mae_persistence"].mean()),
            3,
        ),
        "days_model_beat_persistence": int(scored["model_beat_persistence"].sum()),
        "coverage_10_90": round(float(scored["coverage_10_90"].mean()), 3),
        "first_issue_day": str(scored["issue_day"].min()),
        "last_issue_day": str(scored["issue_day"].max()),
        **bias,
        **tail_summary(scored),
    }


def eras(scorecard: pd.DataFrame) -> list[dict]:
    """One row of totals per model name, in order of first issue day.

    Scorecard files written before the model name was recorded belong to
    version 1. Two versions are never averaged into one number.
    """
    if scorecard.empty:
        return []
    scored = scorecard[scorecard["status"] == "scored"].copy()
    if scored.empty:
        return []
    if "model" not in scored.columns:
        scored["model"] = MODEL_NAME
    scored["model"] = scored["model"].fillna(MODEL_NAME)
    out = []
    for model, part in scored.groupby("model", sort=False):
        out.append({"model": model, **_scored_totals(part)})
    return sorted(out, key=lambda e: e["first_issue_day"])


def reading(scorecard: pd.DataFrame, model: str) -> dict:
    """The test written in advance: ``model``'s skill over its first 30 scored days.

    The model counts as better than persistence only if the 95 % bootstrap
    interval of its skill over those days excludes zero. Until the 30th scored
    day the verdict is pending, and days after it never enter.
    """
    out = {
        "model": model,
        "days_needed": READING_DAYS,
        "days_scored": 0,
        "verdict": "pending",
    }
    if scorecard.empty:
        return out
    scored = scorecard[scorecard["status"] == "scored"].copy()
    if "model" not in scored.columns:
        scored["model"] = MODEL_NAME
    scored = scored[scored["model"].fillna(MODEL_NAME) == model]
    scored = scored.sort_values("issue_day").head(READING_DAYS)
    out["days_scored"] = int(len(scored))
    if len(scored) < READING_DAYS:
        return out
    skill, low, high = paired_skill(scored["mae_model"], scored["mae_persistence"])
    out.update(
        {
            "first_issue_day": str(scored["issue_day"].iloc[0]),
            "last_issue_day": str(scored["issue_day"].iloc[-1]),
            "mae_model": round(float(scored["mae_model"].mean()), 3),
            "mae_persistence": round(float(scored["mae_persistence"].mean()), 3),
            "skill": round(skill, 3),
            "skill_ci_low": round(low, 3),
            "skill_ci_high": round(high, 3),
            "verdict": "better" if low > 0 else "worse" if high < 0 else "not shown",
        }
    )
    return out


def summary(scorecard: pd.DataFrame) -> dict:
    """Running totals from the scorecard files; recomputed, never edited."""
    if scorecard.empty:
        return {"days_scored": 0, "days_missed": 0, "days_late": 0, "eras": []}
    scored = scorecard[scorecard["status"] == "scored"]
    out = {
        "days_scored": int(len(scored)),
        "days_missed": int((scorecard["status"] == "no_forecast").sum()),
        "days_late": int((scorecard["status"] == "late").sum()),
        "eras": eras(scorecard),
    }
    if not scored.empty:
        out.update(_scored_totals(scored))
    return out
