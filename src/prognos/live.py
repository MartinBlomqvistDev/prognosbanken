"""The live loop: issue one forecast a day, score it when the truth arrives.

Two rules make the record trustworthy:

- A forecast file is written once and never rewritten. ``issue`` refuses to
  run twice for the same day. The file carries the issue time and a sha256 of
  its rows, and the commit that adds it is the timestamp a reader can check
  against the auction's publication time.
- A scorecard file is written once per forecast when every target hour has a
  truth value. Days with no forecast file get a scorecard row that says so.
  Summaries are recomputed from the files, never edited by hand.
"""

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from prognos.config import Sources
from prognos.features import build_features, hourly_price, leakage_violations
from prognos.model import add_derived, feature_columns, fit

ROOT = Path(__file__).resolve().parents[2]
FORECASTS_DIR = ROOT / "forecasts"
SCORECARD_DIR = ROOT / "scorecard"
MODEL_NAME = "lgbm_l1_conformal"
TARGET = "price"


def _rows_hash(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def forecast_path(day: date) -> Path:
    return FORECASTS_DIR / f"{day:%Y-%m-%d}.json"


def scorecard_path(day: date) -> Path:
    return SCORECARD_DIR / f"{day:%Y-%m-%d}.json"


def issue(
    today: date,
    now_utc: datetime,
    dayahead: pd.DataFrame,
    volumes: pd.DataFrame,
    consumption: pd.DataFrame,
    sources: Sources,
) -> Path:
    """Fit on every issue day before ``today`` and write today's forecast.

    Raises:
        FileExistsError: If a forecast for ``today`` already exists.
        RuntimeError: If any feature of today's row became public after now.
    """
    path = forecast_path(today)
    if path.exists():
        raise FileExistsError(f"forecast for {today} already issued: {path}")
    frame = build_features(dayahead, volumes, consumption, sources, end=today)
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
    if row[features].isna().any().any():
        missing = row[features].columns[row[features].isna().any()].tolist()
        raise RuntimeError(f"missing features for {today}: {missing}")
    fitted = fit(train, features, TARGET)
    pred = fitted.predict(row)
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
        "model": MODEL_NAME,
        "train_days": fitted.train_days,
        "calibration_days": fitted.calibration_days,
        "interval_offsets": [round(fitted.offset_low, 3), round(fitted.offset_high, 3)],
        "rows_sha256": _rows_hash(rows),
        "rows": rows,
    }
    FORECASTS_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return path


def score_one(document: dict, truth: pd.Series) -> dict | None:
    """Score one forecast document against hourly truth; None if truth is incomplete."""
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
    return {
        "issue_day": document["issue_day"],
        "target_day": document["target_day"],
        "status": "scored",
        "hours": int(len(rows)),
        "mae_model": round(float(ae_model.mean()), 3),
        "mae_persistence": round(float(ae_persistence.mean()), 3),
        "model_beat_persistence": bool(ae_model.mean() < ae_persistence.mean()),
        "coverage_10_90": round(float(covered.mean()), 3),
        "truth_mean": round(float(rows["truth"].mean()), 3),
        "scored_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def score_all(today: date, dayahead: pd.DataFrame) -> list[Path]:
    """Write one scorecard file per forecast with complete truth, and per missed day."""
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
            record = score_one(json.loads(src.read_text(encoding="utf-8")), truth)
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


def load_scorecard() -> pd.DataFrame:
    files = sorted(SCORECARD_DIR.glob("*.json"))
    if not files:
        return pd.DataFrame()
    return pd.DataFrame([json.loads(f.read_text(encoding="utf-8")) for f in files])


def summary(scorecard: pd.DataFrame) -> dict:
    """Running totals from the scorecard files; recomputed, never edited."""
    if scorecard.empty:
        return {"days_scored": 0, "days_missed": 0}
    scored = scorecard[scorecard["status"] == "scored"]
    out = {
        "days_scored": int(len(scored)),
        "days_missed": int((scorecard["status"] == "no_forecast").sum()),
    }
    if not scored.empty:
        out.update(
            {
                "mae_model": round(float(scored["mae_model"].mean()), 3),
                "mae_persistence": round(float(scored["mae_persistence"].mean()), 3),
                "skill_vs_persistence": round(
                    float(
                        1
                        - scored["mae_model"].mean() / scored["mae_persistence"].mean()
                    ),
                    3,
                ),
                "days_model_beat_persistence": int(
                    scored["model_beat_persistence"].sum()
                ),
                "coverage_10_90": round(float(scored["coverage_10_90"].mean()), 3),
                "first_issue_day": str(scored["issue_day"].min()),
                "last_issue_day": str(scored["issue_day"].max()),
            }
        )
    return out
