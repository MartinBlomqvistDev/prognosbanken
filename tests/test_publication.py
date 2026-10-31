from datetime import date

import pandas as pd
import pytest

from prognos import publication
from prognos.config import load_sources


@pytest.fixture(scope="module")
def sources():
    return load_sources()


def _cache(rows):
    return pd.DataFrame(
        rows, columns=["time_utc", "psr_type", "first_seen_utc"]
    ).assign(
        time_utc=lambda f: pd.to_datetime(f["time_utc"], utc=True),
        first_seen_utc=lambda f: pd.to_datetime(f["first_seen_utc"], utc=True),
    )


@pytest.fixture
def cached(monkeypatch):
    frames = {
        "entsoe_load_forecast": _cache(
            [
                # Stamped by the backfill: says when the backfill ran, nothing else.
                ("2026-10-20T12:00Z", None, "2026-10-29T19:04Z"),
                # Seen by the morning run of the day before.
                ("2026-11-02T12:00Z", None, "2026-11-01T07:21Z"),
                # First seen in the afternoon.
                ("2026-11-03T12:00Z", None, "2026-11-02T13:46Z"),
            ]
        ),
        "entsoe_generation_forecast": _cache(
            [("2026-11-02T12:00Z", "solar", "2026-11-01T13:46Z")]
        ),
    }
    monkeypatch.setattr(publication, "load_source", lambda name: frames[name])
    return frames


def test_the_report_starts_when_the_job_started_watching(cached, sources):
    report = publication.publication_report(sources)
    assert pd.to_datetime(report["delivery_day"]).dt.date.min() >= date(2026, 10, 31)
    assert "2026-10-20" not in set(report["delivery_day"])


def test_seen_by_morning_run_compares_against_the_day_before(cached, sources):
    report = publication.publication_report(sources).set_index(
        ["source", "psr_type", "delivery_day"]
    )
    load = "entsoe_load_forecast"
    assert report.loc[(load, "", "2026-11-02"), "seen_by_morning_run"]
    assert not report.loc[(load, "", "2026-11-03"), "seen_by_morning_run"]
    solar = ("entsoe_generation_forecast", "solar", "2026-11-02")
    assert not report.loc[solar, "seen_by_morning_run"]


def test_the_earlier_sighting_survives_a_lost_cache(cached, sources):
    first = publication.publication_report(sources)
    # The cache is rebuilt, so the same delivery day now looks newly seen.
    cached["entsoe_load_forecast"]["first_seen_utc"] = pd.Timestamp("2026-11-20T07:21Z")
    merged = publication.publication_report(sources, first)
    row = merged[
        (merged["source"] == "entsoe_load_forecast")
        & (merged["delivery_day"] == "2026-11-02")
    ].iloc[0]
    assert row["first_seen_utc"].startswith("2026-11-01T07:21")
    assert bool(row["seen_by_morning_run"])


def test_a_report_from_before_this_schema_still_merges(cached, sources):
    old = pd.DataFrame(
        {
            "source": ["entsoe_load_forecast"],
            "psr_type": [None],
            "delivery_day": ["2026-10-31"],
            "first_seen_utc": ["2026-10-30T13:47:11+00:00"],
            "gate_closure_utc": ["2026-10-30T11:00:00+00:00"],
            "seen_before_gate": [False],
        }
    )
    report = publication.publication_report(sources, old)
    assert "2026-10-31" in set(report["delivery_day"])
    assert "seen_before_gate" not in report.columns
