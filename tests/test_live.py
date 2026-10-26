import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from prognos import live
from prognos.config import load_sources
from prognos.model import CALIBRATION_DAYS, MIN_TRAIN_DAYS
from tests.test_features import _synthetic


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "FORECASTS_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(live, "SCORECARD_DIR", tmp_path / "scorecard")
    return tmp_path


@pytest.fixture(scope="module")
def data():
    start = datetime(2024, 1, 1, tzinfo=UTC)
    days = MIN_TRAIN_DAYS + CALIBRATION_DAYS + 30
    dayahead, volumes, consumption = _synthetic(start, days)
    rng = np.random.default_rng(2)
    dayahead["eur_per_mwh"] = (
        50
        + 20 * np.sin(np.arange(len(dayahead)) * 2 * np.pi / 24)
        + rng.normal(0, 3, len(dayahead))
    )
    return dayahead, volumes, consumption


def test_issue_writes_once_and_refuses_twice(sandbox, data):
    sources = load_sources()
    dayahead, volumes, consumption = data
    last_price_day = dayahead["time_utc"].max().tz_convert(sources.tz).date()
    # The last full local day with prices is D; tomorrow's prices are not in the data.
    today = last_price_day - timedelta(days=1)
    now = datetime.combine(
        today, sources.issue_time_local, tzinfo=sources.tz
    ).astimezone(UTC)
    path = live.issue(today, now, dayahead, volumes, consumption, sources)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["issue_day"] == today.isoformat()
    assert doc["target_day"] == (today + timedelta(days=1)).isoformat()
    assert len(doc["rows"]) in (23, 24, 25)
    assert doc["rows_sha256"] == live._rows_hash(doc["rows"])
    assert all(r["q10"] <= r["pred"] <= r["q90"] for r in doc["rows"])
    with pytest.raises(FileExistsError):
        live.issue(today, now, dayahead, volumes, consumption, sources)


def test_score_all_scores_and_marks_missed_days(sandbox, data):
    sources = load_sources()
    dayahead, volumes, consumption = data
    last_price_day = dayahead["time_utc"].max().tz_convert(sources.tz).date()
    issue_day = last_price_day - timedelta(days=3)
    now = datetime.combine(
        issue_day, sources.issue_time_local, tzinfo=sources.tz
    ).astimezone(UTC)
    live.issue(issue_day, now, dayahead, volumes, consumption, sources)
    written = live.score_all(last_price_day, dayahead)
    names = sorted(p.stem for p in written)
    assert names[0] == issue_day.isoformat()
    scored = json.loads(written[0].read_text(encoding="utf-8"))
    assert scored["status"] == "scored"
    assert scored["hours"] in (23, 24, 25)
    assert 0 <= scored["coverage_10_90"] <= 1
    missed = [
        p for p in written if json.loads(p.read_text())["status"] == "no_forecast"
    ]
    assert len(missed) == 2  # the two days after the forecast had no file
    # second run writes nothing: files are never rewritten
    assert live.score_all(last_price_day, dayahead) == []
    s = live.summary(live.load_scorecard())
    assert s["days_scored"] == 1 and s["days_missed"] == 2


def test_score_one_rejects_tampered_rows():
    doc = {
        "issue_day": "2026-01-01",
        "target_day": "2026-01-02",
        "rows_sha256": "0" * 64,
        "rows": [
            {
                "target_utc": "2026-01-02T00:00:00+00:00",
                "pred": 1.0,
                "q10": 0.0,
                "q90": 2.0,
                "persistence": 1.0,
            }
        ],
    }
    truth = pd.Series([1.0], index=pd.to_datetime(["2026-01-02T00:00:00Z"]))
    with pytest.raises(ValueError):
        live.score_one(doc, truth)


def test_score_one_waits_for_complete_truth():
    rows = [
        {
            "target_utc": "2026-01-02T00:00:00+00:00",
            "pred": 1.0,
            "q10": 0.0,
            "q90": 2.0,
            "persistence": 1.0,
        }
    ]
    doc = {
        "issue_day": "2026-01-01",
        "target_day": "2026-01-02",
        "rows_sha256": live._rows_hash(rows),
        "rows": rows,
    }
    truth = pd.Series([], dtype=float, index=pd.DatetimeIndex([], tz=UTC))
    assert live.score_one(doc, truth) is None
    assert date(2026, 1, 2).isoformat() == doc["target_day"]
