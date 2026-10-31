"""The cache across a month end.

The live loop runs through the same few days every month, and no other test
walked it: the last settled day, the last evening's weather run and the first
of the month's auction result all belong to a month in a way that differs from
the day they are published.
"""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from prognos import fetch, inputs
from prognos.config import load_sources


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW_DIR", tmp_path / "raw")
    return tmp_path


@pytest.fixture(scope="module")
def sources():
    return load_sources()


def _hours(first: datetime, last: datetime) -> pd.DataFrame:
    times = pd.date_range(first, last, freq="1h", inclusive="left")
    return pd.DataFrame({"time_utc": times, "total": 1.0})


def _settled_until(clock: dict):
    """eSett as it behaves: everything up to the end of yesterday, month by month."""

    def reply(client, source, kind, month):
        if month < date(2026, 1, 1):
            return pd.DataFrame()
        first = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
        last = datetime.combine(
            fetch.next_month(month), datetime.min.time(), tzinfo=UTC
        )
        horizon = datetime.combine(clock["today"], datetime.min.time(), tzinfo=UTC)
        return _hours(first, min(last, horizon)) if horizon > first else pd.DataFrame()

    return reply


def test_the_last_settled_day_of_a_month_reaches_the_cache(cache, monkeypatch, sources):
    clock = {"today": date(2026, 1, 30)}
    monkeypatch.setattr(fetch, "fetch_esett_month", _settled_until(clock))
    while clock["today"] <= date(2026, 2, 3):
        fetch.fetch_source("esett_volumes", sources, today=clock["today"])
        clock["today"] += timedelta(days=1)
    frame = fetch.load_source("esett_volumes")
    assert frame["time_utc"].max() == pd.Timestamp("2026-02-02T23:00Z")
    expected = pd.date_range(
        "2026-01-01", "2026-02-03", freq="1h", tz=UTC, inclusive="left"
    )
    assert frame["time_utc"].tolist() == expected.tolist()


def test_a_month_stops_being_fetched_once_it_has_settled(cache, monkeypatch, sources):
    calls = []

    def reply(client, source, kind, month):
        calls.append(month)
        return _hours(
            datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 2, tzinfo=UTC)
        )

    monkeypatch.setattr(fetch, "fetch_esett_month", reply)
    settled = date(2026, 2, 1) + timedelta(days=fetch.SETTLE_DAYS)
    fetch.fetch_source("esett_volumes", sources, today=settled - timedelta(days=1))
    calls.clear()
    fetch.fetch_source("esett_volumes", sources, today=settled - timedelta(days=1))
    assert date(2026, 1, 1) in calls
    calls.clear()
    fetch.fetch_source("esett_volumes", sources, today=settled)
    assert date(2026, 1, 1) not in calls


def test_tomorrows_auction_is_fetched_on_the_last_day_of_a_month(
    cache, monkeypatch, sources
):
    asked = []

    def reply(source, month, area, today):
        asked.append(month)
        return pd.DataFrame()

    monkeypatch.setattr(fetch, "fetch_dayahead_month", reply)
    fetch.fetch_source("dayahead_prices", sources, today=date(2026, 1, 31))
    assert asked[-1] == date(2026, 2, 1)
    asked.clear()
    fetch.fetch_source("dayahead_prices", sources, today=date(2026, 1, 30))
    assert asked[-1] == date(2026, 1, 1)


def test_an_empty_reply_leaves_the_cached_month_alone(cache, monkeypatch, sources):
    full = _hours(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 3, tzinfo=UTC))
    monkeypatch.setattr(
        fetch,
        "fetch_esett_month",
        lambda client, source, kind, month: (
            full if month == date(2026, 1, 1) else pd.DataFrame()
        ),
    )
    fetch.fetch_source("esett_volumes", sources, today=date(2026, 1, 3))
    monkeypatch.setattr(
        fetch, "fetch_esett_month", lambda client, source, kind, month: pd.DataFrame()
    )
    written = fetch.fetch_source("esett_volumes", sources, today=date(2026, 1, 4))
    assert written == []
    assert len(fetch.load_source("esett_volumes")) == len(full)


def test_an_older_run_is_asked_for_only_when_the_day_is_over(monkeypatch, sources):
    source = sources.sources["openmeteo_ifs"]
    asked = []

    def reply(client, source, run_utc):
        asked.append(run_utc)
        if run_utc == datetime(2026, 1, 2, 0, tzinfo=UTC):
            return pd.DataFrame({"run_utc": [run_utc]})
        if run_utc.hour == 12 and run_utc.day == 1:
            return pd.DataFrame({"run_utc": [run_utc]})
        return pd.DataFrame()

    monkeypatch.setattr(inputs, "fetch_openmeteo_run", reply)
    monkeypatch.setattr(inputs.time_module, "sleep", lambda seconds: None)
    frame = inputs.fetch_openmeteo_month(
        None, source, date(2026, 1, 1), date(2026, 1, 3)
    )
    # 2 January has no 12 UTC run, so the 00 UTC one is taken. The 12 UTC run of
    # 3 January, today, is not out yet, and today's 00 UTC run is not asked for.
    assert asked == [
        datetime(2026, 1, 1, 12, tzinfo=UTC),
        datetime(2026, 1, 2, 12, tzinfo=UTC),
        datetime(2026, 1, 2, 0, tzinfo=UTC),
        datetime(2026, 1, 3, 12, tzinfo=UTC),
    ]
    assert len(frame) == 2


def test_no_run_is_asked_for_a_month_that_has_not_begun(monkeypatch, sources):
    source = sources.sources["openmeteo_ifs"]

    def reply(client, source, run_utc):
        raise AssertionError("no run should be requested")

    monkeypatch.setattr(inputs, "fetch_openmeteo_run", reply)
    assert inputs.fetch_openmeteo_month(
        None, source, date(2026, 2, 1), date(2026, 1, 31)
    ).empty
