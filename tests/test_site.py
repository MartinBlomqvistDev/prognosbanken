import importlib.util
import shutil
import subprocess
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
    assert "scored this afternoon" in text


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
    assert text == (
        "Scored: an average error of 100.5 EUR/MWh, against 24.4 for the previous "
        "day's prices."
    )


def test_status_of_a_late_forecast(site):
    card = pd.DataFrame([{"issue_day": "2026-11-02", "status": "late"}])
    assert "counts for nothing" in site.forecast_status(DOCUMENT, AFTER_GATE, card)


def test_weather_line_names_the_run_and_flags_an_older_one(site):
    assert "2026-11-01 12:00" in site.weather_line(DOCUMENT)
    assert "older" not in site.weather_line(DOCUMENT)
    older = {**DOCUMENT, "weather_run_utc": "2026-11-01T00:00+00:00"}
    assert "older" in site.weather_line(older)
    assert site.weather_line({"issue_day": "2026-10-28"}) == ""


def test_every_results_file_the_page_reads_is_committed():
    source = PATH.read_text(encoding="utf-8")
    names = {
        part
        for part in source.split('"')
        if part.endswith(".csv") and not any(c in part for c in "/ {")
    }
    assert "rule_v4.csv" in names
    root = PATH.parents[1]
    ignored = [
        name
        for name in sorted(names)
        if subprocess.run(
            ["git", "check-ignore", "-q", f"results/{name}"], cwd=root
        ).returncode
        == 0
    ]
    assert ignored == []


def test_version_4_section_reads_the_rule_and_survives_a_missing_row(site, tmp_path):
    for name in site.VERSION_4_FILES:
        shutil.copy(site.RESULTS / name, tmp_path / name)
    text = site.version_4_section(tmp_path)
    assert "decided against version 4" in text
    assert "depends on the seed" in text
    assert "Retrained every morning" in text
    rule = pd.read_csv(tmp_path / "rule_v4.csv")
    rule[rule["period"] != "autumn, retrained daily"].to_csv(
        tmp_path / "rule_v4.csv", index=False
    )
    text = site.version_4_section(tmp_path)
    assert "decided against version 4" in text
    assert "Retrained every morning" not in text
    (tmp_path / "rule_v4.csv").unlink()
    assert site.version_4_section(tmp_path) == ""


def test_headline_reports_the_live_version_and_never_a_pooled_total(site):
    era = {
        "model": "lgbm_l1_conformal_v4",
        "first_issue_day": "2026-11-06",
        "days_scored": 3,
        "mae_model": 12.0,
        "mae_persistence": 24.0,
        "skill_vs_persistence": 0.5,
        "days_model_beat_persistence": 2,
    }
    record = {"days_missed": 1, "days_late": 1, "mae_model": 999.0}
    pending = {"verdict": "pending", "days_scored": 3}
    text = site.live_headline(record, era, 4, pending)
    assert "Version 4 has run since 2026-11-06" in text and "3 are in" in text
    assert "999" not in text
    done = {
        "verdict": "not shown",
        "days_scored": 30,
        "first_issue_day": "2026-11-06",
        "last_issue_day": "2026-12-05",
        "skill": 0.05,
        "skill_ci_low": -0.1,
        "skill_ci_high": 0.2,
    }
    assert "not shown to be better" in site.live_headline(record, era, 4, done)
    assert "no scored day yet" in site.live_headline(record, None, 4, pending)


def test_the_page_renders_from_the_committed_record(site):
    page = site.render()
    assert "<h2>Latest forecast</h2>" in page
    assert "Tomorrow</h2>" not in page
