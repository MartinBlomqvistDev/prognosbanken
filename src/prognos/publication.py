"""When the day-ahead generation and load forecasts reach the platform.

The ENTSO-E documents carry no publication time, so the job measures it. Each
row remembers the first fetch that saw it, and the report keeps the earliest
such moment per delivery day. The job fetches at about 07:20 and 13:45 UTC, so
a delivery day seen by the morning run was public when the forecast was
issued, and one first seen in the afternoon appeared at some point between the
two runs. Rows from the backfill say only when the backfill ran, so the report
starts at the first delivery day the job was watching.

The report is kept in git and merged on every run, so the measurement survives
the loss of the runner's cache.
"""

from datetime import date, timedelta

import pandas as pd

from prognos.config import Sources
from prognos.fetch import load_source
from prognos.live import gate_closure_utc

FORECAST_SOURCES = ("entsoe_generation_forecast", "entsoe_load_forecast")
FIRST_MEASURED_DAY = date(2026, 10, 31)
KEYS = ["source", "psr_type", "delivery_day"]
COLUMNS = [*KEYS, "first_seen_utc", "gate_closure_utc", "seen_by_morning_run"]


def _from_cache(name: str, sources: Sources) -> pd.DataFrame:
    frame = load_source(name)
    if frame.empty:
        return frame
    return frame.assign(
        source=name,
        psr_type=frame["psr_type"].fillna(""),
        delivery_day=frame["time_utc"].dt.tz_convert(sources.tz).dt.date,
    )[[*KEYS, "first_seen_utc"]]


def _from_report(previous: pd.DataFrame) -> pd.DataFrame:
    return previous.assign(
        psr_type=previous["psr_type"].fillna(""),
        delivery_day=pd.to_datetime(previous["delivery_day"]).dt.date,
        first_seen_utc=pd.to_datetime(previous["first_seen_utc"], utc=True),
    )[[*KEYS, "first_seen_utc"]]


def publication_report(
    sources: Sources, previous: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Earliest sighting per source and delivery day, merged with the last report.

    Args:
        sources: The validated configuration.
        previous: The report from the last run, if any.

    Returns:
        One row per delivery day from ``FIRST_MEASURED_DAY`` on. ``False`` in
        ``seen_by_morning_run`` means the forecast was not public at the
        morning run, not that it arrived after gate closure.
    """
    parts = [_from_cache(name, sources) for name in FORECAST_SOURCES]
    if previous is not None and not previous.empty:
        parts.append(_from_report(previous))
    parts = [part for part in parts if not part.empty]
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    merged = pd.concat(parts, ignore_index=True)
    merged = merged[merged["delivery_day"] >= FIRST_MEASURED_DAY]
    earliest = merged.groupby(KEYS, as_index=False)["first_seen_utc"].min()
    rows = []
    for row in earliest.itertuples(index=False):
        gate = gate_closure_utc(row.delivery_day - timedelta(days=1), sources)
        rows.append(
            {
                "source": row.source,
                "psr_type": row.psr_type,
                "delivery_day": row.delivery_day.isoformat(),
                "first_seen_utc": row.first_seen_utc.isoformat(timespec="seconds"),
                "gate_closure_utc": gate.isoformat(timespec="seconds"),
                "seen_by_morning_run": bool(row.first_seen_utc < gate),
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)
