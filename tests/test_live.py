import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from prognos import live
from prognos.config import load_sources
from prognos.inputs import run_utc_for
from prognos.model import CALIBRATION_DAYS, MIN_TRAIN_DAYS
from tests.test_features import _synthetic


def _v1():
    """The configuration pinned to version 1, whatever the file says."""
    return load_sources().model_copy(update={"model_version": 1})


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "FORECASTS_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(live, "SCORECARD_DIR", tmp_path / "scorecard")
    return tmp_path


@pytest.fixture(scope="module")
def data():
    start = datetime(2023, 12, 15, tzinfo=UTC)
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
    sources = _v1()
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
    sources = _v1()
    dayahead, volumes, consumption = data
    last_price_day = dayahead["time_utc"].max().tz_convert(sources.tz).date()
    issue_day = last_price_day - timedelta(days=3)
    now = datetime.combine(
        issue_day, sources.issue_time_local, tzinfo=sources.tz
    ).astimezone(UTC)
    live.issue(issue_day, now, dayahead, volumes, consumption, sources)
    written = live.score_all(last_price_day, dayahead, sources)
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
    assert live.score_all(last_price_day, dayahead, sources) == []
    s = live.summary(live.load_scorecard())
    assert s["days_scored"] == 1 and s["days_missed"] == 2


def _card(model: str, n: int, model_mae: float, persistence_mae: float, start=0):
    return pd.DataFrame(
        [
            {
                "issue_day": (
                    date(2026, 11, 6) + timedelta(days=start + i)
                ).isoformat(),
                "status": "scored",
                "model": model,
                "mae_model": model_mae + (i % 5),
                "mae_persistence": persistence_mae + (i % 7),
            }
            for i in range(n)
        ]
    )


def test_reading_waits_for_thirty_days_of_the_live_model_only():
    older = _card("lgbm_l1_conformal_v3", 40, 10.0, 30.0, start=-60)
    newer = _card("lgbm_l1_conformal_v4", 29, 10.0, 30.0)
    out = live.reading(pd.concat([older, newer]), "lgbm_l1_conformal_v4")
    assert out["verdict"] == "pending" and out["days_scored"] == 29
    assert live.reading(pd.DataFrame(), "lgbm_l1_conformal_v4")["days_scored"] == 0


def test_reading_judges_the_first_thirty_days_by_the_interval():
    v4 = "lgbm_l1_conformal_v4"
    good = _card(v4, 30, 10.0, 30.0)
    late_disaster = _card(v4, 1, 500.0, 1.0, start=30)
    out = live.reading(pd.concat([good, late_disaster]), v4)
    assert out["verdict"] == "better" and out["skill_ci_low"] > 0
    assert out["last_issue_day"] == "2026-12-05"
    assert live.reading(_card(v4, 30, 30.0, 10.0), v4)["verdict"] == "worse"
    mixed = _card(v4, 30, 20.0, 20.0)
    mixed["mae_model"] = [5.0, 35.0] * 15
    assert live.reading(mixed, v4)["verdict"] == "not shown"


def test_forecast_missing_waits_for_the_gate(sandbox):
    sources = load_sources()
    day = date(2026, 11, 10)
    gate = live.gate_closure_utc(day, sources)
    after_midnight = datetime(2026, 11, 9, 23, 9, tzinfo=UTC)
    assert not live.forecast_missing(after_midnight, sources)
    assert not live.forecast_missing(gate - timedelta(minutes=1), sources)
    assert live.forecast_missing(gate, sources)
    live.FORECASTS_DIR.mkdir()
    live.forecast_path(day).write_text("{}")
    assert not live.forecast_missing(gate + timedelta(hours=8), sources)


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
        live.score_one(doc, truth, _v1())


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
    assert live.score_one(doc, truth, _v1()) is None
    assert date(2026, 1, 2).isoformat() == doc["target_day"]


def test_issue_refuses_after_gate_closure(sandbox, data):
    sources = _v1()
    dayahead, volumes, consumption = data
    today = dayahead["time_utc"].max().tz_convert(sources.tz).date() - timedelta(days=1)
    gate = live.gate_closure_utc(today, sources)
    with pytest.raises(live.LateIssueError):
        live.issue(today, gate, dayahead, volumes, consumption, sources)
    assert not live.forecast_path(today).exists()
    before = gate - timedelta(minutes=1)
    assert live.issue(today, before, dayahead, volumes, consumption, sources).exists()


def test_late_forecast_is_scored_late_and_excluded():
    sources = _v1()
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
    truth = pd.Series([1.5], index=pd.to_datetime(["2026-01-02T00:00:00Z"]))
    gate = live.gate_closure_utc(date(2026, 1, 1), sources)
    doc["issued_utc"] = gate.isoformat()
    late = live.score_one(doc, truth, sources)
    doc["issued_utc"] = (gate - timedelta(hours=2)).isoformat()
    ok = live.score_one(doc, truth, sources)
    assert late["status"] == "late" and ok["status"] == "scored"
    assert late["mae_model"] == ok["mae_model"] == 0.5
    s = live.summary(pd.DataFrame([late, ok]))
    assert s["days_scored"] == 1 and s["days_late"] == 1


def test_issue_tolerates_the_one_hour_the_dst_shift_leaves_empty(sandbox, data):
    sources = _v1()
    dayahead, volumes, consumption = data
    # Target day 2025-04-04; the five-day settlement lag lands on 2025-03-30,
    # the 23-hour day, whose nonexistent 02:00 becomes one missing hour.
    today = date(2025, 4, 3)
    now = live.gate_closure_utc(today, sources) - timedelta(hours=3)
    path = live.issue(today, now, dayahead, volumes, consumption, sources)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert len(doc["rows"]) == 24
    assert all(np.isfinite(r["pred"]) for r in doc["rows"])


def test_score_all_waits_for_gate_closure_before_marking_missed(sandbox, data):
    sources = _v1()
    dayahead, volumes, consumption = data
    last_price_day = dayahead["time_utc"].max().tz_convert(sources.tz).date()
    issue_day = last_price_day - timedelta(days=3)
    now = live.gate_closure_utc(issue_day, sources) - timedelta(hours=2)
    live.issue(issue_day, now, dayahead, volumes, consumption, sources)
    # Pretend it is the morning of the day after: that day's gate is still open.
    next_day = issue_day + timedelta(days=1)
    early = live.gate_closure_utc(next_day, sources) - timedelta(hours=1)
    written = live.score_all(next_day + timedelta(days=1), dayahead, sources, early)
    assert [p.stem for p in written] == [issue_day.isoformat()]
    late = live.gate_closure_utc(next_day, sources)
    written = live.score_all(next_day + timedelta(days=1), dayahead, sources, late)
    assert [p.stem for p in written] == [next_day.isoformat()]
    assert json.loads(written[0].read_text())["status"] == "no_forecast"


def test_issue_version_2_needs_inputs_and_records_model_and_drivers(sandbox, data):
    from tests.test_features_v2 import _neighbours, _reservoir, _weather

    sources = load_sources().model_copy(update={"model_version": 2})
    dayahead, volumes, consumption = data
    today = dayahead["time_utc"].max().tz_convert(sources.tz).date() - timedelta(days=1)
    now = live.gate_closure_utc(today, sources) - timedelta(hours=3)
    with pytest.raises(RuntimeError):
        live.issue(today, now, dayahead, volumes, consumption, sources)
    start = dayahead["time_utc"].min()
    days = int((dayahead["time_utc"].max() - start).days) + 1
    inputs = {
        "weather": _weather(sources, start.replace(hour=12), days),
        "neighbours": _neighbours(start, days),
        "reservoir": _reservoir(),
    }
    path = live.issue(today, now, dayahead, volumes, consumption, sources, inputs)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["model"] == "lgbm_l1_conformal_v2"
    assert doc["weather_run_utc"] == (today - timedelta(days=1)).strftime(
        "%Y-%m-%dT12:00+00:00"
    )
    assert "ifs_run_12utc_d-1" in doc["feature_groups"]
    assert doc["drivers"][0]["feature"] == "base"
    assert len(doc["drivers"]) == live.DRIVERS_SHOWN + 1
    assert all(np.isfinite(d["mean_contribution"]) for d in doc["drivers"])
    assert len(doc["rows"]) == 24


def test_issue_version_3_trains_on_the_days_before_the_weather(sandbox, data):
    from tests.test_features_v2 import _weather

    dayahead, volumes, consumption = data
    last = dayahead["time_utc"].max()
    today = last.tz_convert(UTC).date() - timedelta(days=1)
    now = datetime(today.year, today.month, today.day, 7, 20, tzinfo=UTC)
    # Weather for the last 60 days only: far too few to train on alone.
    first_run = (last - pd.Timedelta(days=60)).replace(hour=12).to_pydatetime()
    inputs = {"weather": _weather(load_sources(), first_run, 61)}
    sources = load_sources().model_copy(update={"model_version": 3})
    with pytest.raises(RuntimeError):
        live.issue(today, now, dayahead, volumes, consumption, sources)
    path = live.issue(today, now, dayahead, volumes, consumption, sources, inputs)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["model"] == "lgbm_l1_conformal_v3"
    assert doc["train_days"] > 400
    assert doc["point_model_days"] == doc["train_days"] - doc["calibration_days"]
    assert "full_history" in doc["feature_groups"]
    assert "reservoirs" not in doc["feature_groups"]
    assert doc["weather_run_utc"].endswith("T12:00+00:00")


def test_issue_version_4_trains_the_point_model_on_every_day(sandbox, data):
    from tests.test_features_v2 import _weather

    dayahead, volumes, consumption = data
    last = dayahead["time_utc"].max()
    today = last.tz_convert(UTC).date() - timedelta(days=1)
    now = datetime(today.year, today.month, today.day, 7, 20, tzinfo=UTC)
    first_run = (last - pd.Timedelta(days=60)).replace(hour=12).to_pydatetime()
    inputs = {"weather": _weather(load_sources(), first_run, 61)}
    sources = load_sources().model_copy(update={"model_version": 4})
    path = live.issue(today, now, dayahead, volumes, consumption, sources, inputs)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["model"] == "lgbm_l1_conformal_v4"
    assert doc["point_model_days"] == doc["train_days"]
    assert doc["calibration_days"] == 90
    assert doc["interval_offsets"][0] < 0 < doc["interval_offsets"][1]


def test_issue_uses_the_run_before_when_the_rules_run_never_came(sandbox, data):
    from tests.test_features_v2 import _weather

    dayahead, volumes, consumption = data
    last = dayahead["time_utc"].max()
    today = last.tz_convert(UTC).date() - timedelta(days=1)
    now = datetime(today.year, today.month, today.day, 7, 20, tzinfo=UTC)
    sources = load_sources().model_copy(update={"model_version": 3})
    first_run = (last - pd.Timedelta(days=60)).replace(hour=12).to_pydatetime()
    weather = _weather(sources, first_run, 61)
    rule = run_utc_for(today, sources.sources["openmeteo_ifs"])
    older = rule - timedelta(days=1)

    both_gone = weather[weather["run_utc"].dt.date < older.date()]
    with pytest.raises(RuntimeError, match="missing features"):
        live.issue(
            today, now, dayahead, volumes, consumption, sources, {"weather": both_gone}
        )

    gone = weather[weather["run_utc"] != pd.Timestamp(rule)]
    path = live.issue(
        today, now, dayahead, volumes, consumption, sources, {"weather": gone}
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["weather_run_utc"] == older.isoformat(timespec="minutes")
    assert len(doc["rows"]) == 24


def test_scorecard_carries_the_signed_error_for_days_already_on_file(sandbox):
    rows = [
        {
            "target_utc": "2026-01-02T00:00:00+00:00",
            "pred": 100.0,
            "q10": 90.0,
            "q90": 110.0,
            "persistence": 240.0,
        },
        {
            "target_utc": "2026-01-02T01:00:00+00:00",
            "pred": 120.0,
            "q10": 110.0,
            "q90": 130.0,
            "persistence": 260.0,
        },
    ]
    live.FORECASTS_DIR.mkdir()
    live.SCORECARD_DIR.mkdir()
    live.forecast_path(date(2026, 1, 1)).write_text(json.dumps({"rows": rows}))
    live.scorecard_path(date(2026, 1, 1)).write_text(
        json.dumps(
            {
                "issue_day": "2026-01-01",
                "status": "scored",
                "mae_model": 140.0,
                "mae_persistence": 10.0,
                "model_beat_persistence": False,
                "coverage_10_90": 0.0,
                "truth_mean": 250.0,
            }
        )
    )
    live.scorecard_path(date(2026, 1, 2)).write_text(
        json.dumps({"issue_day": "2026-01-02", "status": "no_forecast"})
    )
    totals = live.summary(live.load_scorecard())
    assert totals["bias_model"] == pytest.approx(-140.0)
    assert totals["bias_persistence"] == pytest.approx(0.0)
    assert totals["eras"][0]["bias_model"] == pytest.approx(-140.0)
