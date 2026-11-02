"""Fetch every source into monthly Parquet files under ``data/raw``.

Each source is cached one file per calendar month. A month is refetched on
every run until it has been over for ``SETTLE_DAYS``, because its last days
arrive after it ends. The cache makes every pipeline step reproducible offline
and keeps the daily job cheap.

All timestamps are converted to UTC at the boundary. Parsing is separated from
fetching so that tests run against fixtures without network access.
"""

import asyncio
import time
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from prognos.config import Source, Sources
from prognos.inputs import fetch_entsoe_month, fetch_openmeteo_month, keep_first_seen
from prognos.models import (
    DAYAHEAD_PRICES,
    ESETT_CONSUMPTION,
    ESETT_PRICES,
    ESETT_VOLUMES,
    MFRR_ROWS,
    MfrrEnergyRow,
)

USER_AGENT = "prognosbanken/0.1 (research, public data; cm.blomqvist@gmail.com)"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
ESETT_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.000Z"
MIMER_TIME_FORMAT = "%m/%d/%Y 00:00:00"
MIMER_AREAS = {"SN1": "SE1", "SN2": "SE2", "SN3": "SE3", "SN4": "SE4"}
DAYAHEAD_CONCURRENCY = 8
SETTLE_DAYS = 10
CONNECT_TIMEOUT_SECONDS = 20.0
PATIENT_ATTEMPTS = 3
PATIENT_PAUSE_SECONDS = 900.0

# Month arithmetic


def month_start(day: date) -> date:
    return day.replace(day=1)


def next_month(day: date) -> date:
    first = month_start(day)
    return (first + timedelta(days=32)).replace(day=1)


def months_between(start: date, end: date) -> Iterator[date]:
    """Yield the first day of every month from ``start`` to ``end`` inclusive."""
    current = month_start(start)
    while current <= end:
        yield current
        current = next_month(current)


def cache_path(source: str, month: date) -> Path:
    return RAW_DIR / source / f"{month:%Y-%m}.parquet"


def is_complete(month: date, today: date) -> bool:
    """A month is complete once it has been over for ``SETTLE_DAYS``.

    Its end arrives late: the last settled day, the last evening's weather run
    and the last reservoir week are all published in the following month.
    """
    return next_month(month) + timedelta(days=SETTLE_DAYS) <= today


# Parsers


def parse_esett(body: bytes, kind: str) -> pd.DataFrame:
    """Validate an eSett JSON body and return a UTC-indexed frame."""
    adapter = {
        "esett_prices": ESETT_PRICES,
        "esett_volumes": ESETT_VOLUMES,
        "esett_consumption": ESETT_CONSUMPTION,
    }[kind]
    rows = adapter.validate_json(body)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame([r.model_dump() for r in rows])
    frame = frame.rename(columns={"timestampUTC": "time_utc"})
    frame["time_utc"] = pd.to_datetime(frame["time_utc"], utc=True)
    return frame.sort_values("time_utc").reset_index(drop=True)


def parse_dayahead(body: bytes) -> pd.DataFrame:
    """Validate one day of day-ahead prices and return a UTC frame."""
    rows = DAYAHEAD_PRICES.validate_json(body)
    frame = pd.DataFrame(
        {
            "time_utc": [r.time_start.astimezone(UTC) for r in rows],
            "end_utc": [r.time_end.astimezone(UTC) for r in rows],
            "eur_per_mwh": [r.EUR_per_kWh * 1000 for r in rows],
            "sek_per_mwh": [r.SEK_per_kWh * 1000 for r in rows],
        }
    )
    frame["time_utc"] = pd.to_datetime(frame["time_utc"], utc=True)
    frame["end_utc"] = pd.to_datetime(frame["end_utc"], utc=True)
    return frame


def _mimer_float(text: str) -> float | None:
    text = text.strip()
    if not text:
        return None
    return float(text.replace(",", "."))


def parse_mimer_mfrr(text: str, tz: ZoneInfo) -> pd.DataFrame:
    """Parse the mFRR energy activation export (semicolon text, decimal comma).

    Args:
        text: The body of ``DownloadText``, possibly with a BOM.
        tz: Local timezone of the ``Period`` and publication columns.

    Returns:
        One row per hour and area with UTC timestamps.
    """
    lines = [ln for ln in text.lstrip("﻿").splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("Period;"):
        return pd.DataFrame()
    header = [h.strip() for h in lines[0].split(";") if h.strip()]
    expected = [
        "Period",
        "Elområde",
        "mFRR Upp Volym SA (MW)",
        "mFRR Upp Volym DA (MW)",
        "mFRR Upp Pris",
        "mFRR Ner Volym SA (MW)",
        "mFRR Ner Volym DA (MW)",
        "mFRR Ner Pris",
        "Publiceringstidpunkt",
    ]
    if header != expected:
        raise ValueError(f"unexpected Mimer header: {header}")
    rows: list[MfrrEnergyRow] = []
    for line in lines[1:]:
        cells = line.split(";")
        if len(cells) < 9 or cells[0].startswith("Summa"):
            continue
        period = datetime.strptime(cells[0], "%Y-%m-%d %H:%M").replace(tzinfo=tz)
        published = datetime.strptime(cells[8], "%Y-%m-%d %H:%M").replace(tzinfo=tz)
        rows.append(
            MfrrEnergyRow(
                period_utc=period.astimezone(UTC),
                area=MIMER_AREAS.get(cells[1], cells[1]),
                up_volume_sa_mw=_mimer_float(cells[2]),
                up_volume_da_mw=_mimer_float(cells[3]),
                up_price=_mimer_float(cells[4]),
                down_volume_sa_mw=_mimer_float(cells[5]),
                down_volume_da_mw=_mimer_float(cells[6]),
                down_price=_mimer_float(cells[7]),
                published_utc=published.astimezone(UTC),
            )
        )
    MFRR_ROWS.validate_python(rows)
    frame = pd.DataFrame([r.model_dump() for r in rows])
    if frame.empty:
        return frame
    frame = frame.rename(columns={"period_utc": "time_utc"})
    frame["time_utc"] = pd.to_datetime(frame["time_utc"], utc=True)
    frame["published_utc"] = pd.to_datetime(frame["published_utc"], utc=True)
    return frame.sort_values(["time_utc", "area"]).reset_index(drop=True)


# Fetchers


def _client(timeout: float = 120.0) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT_SECONDS),
    )


def fetch_esett_month(
    client: httpx.Client, source: Source, kind: str, month: date
) -> pd.DataFrame:
    start = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
    end = datetime.combine(next_month(month), datetime.min.time(), tzinfo=UTC)
    params = {
        "start": start.strftime(ESETT_TIME_FORMAT),
        "end": end.strftime(ESETT_TIME_FORMAT),
        "mba": source.mba,
    }
    response = client.get(source.url, params=params)
    response.raise_for_status()
    return parse_esett(response.content, kind)


def fetch_mimer_month(
    client: httpx.Client, source: Source, month: date, tz: ZoneInfo
) -> pd.DataFrame:
    params = {
        "periodFrom": month.strftime(MIMER_TIME_FORMAT),
        "periodTo": next_month(month).strftime(MIMER_TIME_FORMAT),
        "ConstraintAreaId": str(source.constraint_area_id),
    }
    response = client.get(source.url, params=params)
    response.raise_for_status()
    return parse_mimer_mfrr(response.text, tz)


async def _fetch_dayahead_day(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    url: str,
    day: date,
    area: str,
) -> pd.DataFrame:
    target = url.format(year=day.year, md=f"{day:%m-%d}", area=area)
    async with semaphore:
        response = await client.get(target)
    if response.status_code == 404:
        return pd.DataFrame()
    response.raise_for_status()
    return parse_dayahead(response.content)


async def _fetch_dayahead_month_async(
    source: Source, month: date, area: str, today: date
) -> pd.DataFrame:
    last = min(next_month(month) - timedelta(days=1), today + timedelta(days=1))
    days = [month + timedelta(days=i) for i in range((last - month).days + 1)]
    semaphore = asyncio.Semaphore(DAYAHEAD_CONCURRENCY)
    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT}, timeout=60.0
    ) as client:
        frames = await asyncio.gather(
            *(_fetch_dayahead_day(client, semaphore, source.url, d, area) for d in days)
        )
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("time_utc")
        .reset_index(drop=True)
    )


def fetch_dayahead_month(
    source: Source, month: date, area: str, today: date
) -> pd.DataFrame:
    return asyncio.run(_fetch_dayahead_month_async(source, month, area, today))


# Orchestration


def fetch_source(
    name: str, sources: Sources, today: date | None = None, force: bool = False
) -> list[Path]:
    """Bring one source's monthly cache up to date.

    Args:
        name: Key in ``sources.sources``.
        sources: The validated configuration.
        today: Override for tests; defaults to the current UTC date.
        force: Refetch complete months too.

    Returns:
        Paths written on this run.
    """
    today = today or datetime.now(UTC).date()
    source = sources.sources[name]
    start = source.first_day or sources.history_start
    written: list[Path] = []
    with _client() as client:
        # Tomorrow may open a new month, and its auction result is out today.
        for month in months_between(start, today + timedelta(days=1)):
            path = cache_path(name, month)
            if path.exists() and is_complete(month, today) and not force:
                continue
            if name.startswith("esett_"):
                frame = fetch_esett_month(client, source, name, month)
            elif name == "dayahead_prices":
                frame = fetch_dayahead_month(source, month, sources.area, today)
            elif name == "mimer_mfrr_energy":
                frame = fetch_mimer_month(client, source, month, sources.tz)
            elif name.startswith("openmeteo_"):
                frame = fetch_openmeteo_month(client, source, month, today)
            elif name.startswith("entsoe_"):
                old = pd.read_parquet(path) if path.exists() else None
                frame = fetch_entsoe_month(client, source, month, datetime.now(UTC))
                frame = keep_first_seen(frame, old)
            else:
                raise ValueError(f"no fetcher for source {name}")
            if frame.empty:
                # An empty reply says nothing about what the cache already holds.
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path, index=False)
            written.append(path)
    return written


def fetch_patiently(name: str, sources: Sources, force: bool = False) -> list[Path]:
    """``fetch_source``, tried again across an outage.

    The morning run has hours before gate closure and a missed day can never be
    made up, so it waits out what the retries on a single request cannot.
    """
    for attempt in range(1, PATIENT_ATTEMPTS):
        try:
            return fetch_source(name, sources, force=force)
        except (RuntimeError, httpx.HTTPError) as exc:
            print(f"{name}: attempt {attempt} failed, waiting: {exc}", flush=True)
            time.sleep(PATIENT_PAUSE_SECONDS)
    return fetch_source(name, sources, force=force)


def load_source(name: str) -> pd.DataFrame:
    """Concatenate every cached month of a source, deduplicated on time and area."""
    files = sorted((RAW_DIR / name).glob("*.parquet"))
    frames = [pd.read_parquet(f) for f in files]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    keys = [
        c
        for c in (
            "run_utc",
            "point",
            "zone",
            "psr_type",
            "resolution_minutes",
            "area",
            "time_utc",
        )
        if c in frame.columns
    ]
    return (
        frame.drop_duplicates(keys, keep="last")
        .sort_values(keys)
        .reset_index(drop=True)
    )
