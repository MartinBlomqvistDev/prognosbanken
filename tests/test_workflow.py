"""The rules the daily workflow has to keep. Each one comes from a failed run."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _steps() -> list[dict]:
    text = (ROOT / ".github" / "workflows" / "daily.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["jobs"]["run"]["steps"]


def _named() -> dict[str, dict]:
    return {step["name"]: step for step in _steps() if "name" in step}


def test_the_scorer_fetches_only_what_it_reads():
    fetch = _named()["Fetch the prices to score"]
    assert fetch["run"].split("--only")[1].split() == ["dayahead_prices"]


def test_no_fetch_can_stop_a_run_or_hang_it_past_gate_closure():
    fetches = [s for s in _steps() if "01_fetch.py" in s.get("run", "")]
    assert len(fetches) == 4
    for step in fetches:
        assert step["continue-on-error"] is True
        assert step["timeout-minutes"] <= 45


def test_a_broken_page_cannot_stop_the_forecast_being_committed():
    steps = _named()
    names = list(steps)
    assert names.index("Issue today's forecast") < names.index("Rebuild the page")
    assert names.index("Rebuild the page") < names.index("Commit the record")
    assert steps["Rebuild the page"]["continue-on-error"] is True
    assert "08_build_site" not in steps["Issue today's forecast"]["run"]


def test_a_missing_forecast_counts_only_after_the_gate():
    # GitHub's own cron ran at 00:09 local on 2026-11-10 and failed on a day
    # whose forecast was not due until the morning.
    assert "forecast_missing" in _named()["Check that today's forecast exists"]["run"]


def test_a_lost_push_race_rebases_over_the_files_the_fetch_left_modified():
    assert "--autostash" in _named()["Commit the record"]["run"]
