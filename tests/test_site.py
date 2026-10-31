import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / "pipeline" / "08_build_site.py"


@pytest.fixture(scope="module")
def site():
    spec = importlib.util.spec_from_file_location("build_site", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DOCUMENT = {
    "issue_day": "2026-11-02",
    "target_day": "2026-11-03",
    "weather_run_utc": "2026-11-01T12:00+00:00",
}
BEFORE_GATE = datetime(2026, 11, 2, 7, 25, tzinfo=UTC)
AFTER_GATE = datetime(2026, 11, 2, 13, 50, tzinfo=UTC)


def test_status_before_the_gate_says_the_auction_is_open(site):
    text = site.forecast_status(DOCUMENT, BEFORE_GATE, pd.DataFrame())
    assert text == "The auction has not closed yet."


def test_status_after_the_gate_never_says_the_auction_is_open(site):
    text = site.forecast_status(DOCUMENT, AFTER_GATE, pd.DataFrame())
    assert "not closed" not in text
    assert "not scored yet" in text


def test_status_reports_the_score_once_it_exists(site):
    card = pd.DataFrame(
        [
            {
                "issue_day": "2026-11-02",
                "status": "scored",
                "mae_model": 100.49,
                "mae_persistence": 24.38,
            }
        ]
    )
    text = site.forecast_status(DOCUMENT, AFTER_GATE, card)
    assert text == "Scored: MAE 100.5 against 24.4 for yesterday's curve."


def test_status_of_a_late_forecast(site):
    card = pd.DataFrame([{"issue_day": "2026-11-02", "status": "late"}])
    assert "counts for nothing" in site.forecast_status(DOCUMENT, AFTER_GATE, card)


def test_weather_line_names_the_run_and_flags_an_older_one(site):
    assert "2026-11-01 12:00" in site.weather_line(DOCUMENT)
    assert "older" not in site.weather_line(DOCUMENT)
    older = {**DOCUMENT, "weather_run_utc": "2026-11-01T00:00+00:00"}
    assert "older" in site.weather_line(older)
    assert site.weather_line({"issue_day": "2026-10-28"}) == ""


def test_the_page_renders_from_the_committed_record(site):
    page = site.render()
    assert "<h2>Latest forecast</h2>" in page
    assert "Tomorrow</h2>" not in page
