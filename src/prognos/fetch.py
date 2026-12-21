"""Fetch every source into monthly Parquet files under ``data/raw``.

Each source is cached one file per calendar month. A month is refetched on
every run until it has been over for ``SETTLE_DAYS``, because its last days
arrive after it ends. The cache makes every pipeline step reproducible offline
and keeps the daily job cheap.

All timestamps are converted to UTC at the boundary. Parsing is separated from
fetching so that tests run against fixtures without network access.
"""

import asyncio
import io
import time
import warnings
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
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
)

USER_AGENT = "prognosbanken/0.1 (research, public data; cm.blomqvist@gmail.com)"
FUEL_USER_AGENT = "prognosbanken/0.1 (non-commercial research)"
# Used with their owners' permission, so fetched only when named.
ON_REQUEST = frozenset({"the_gas", "eex_eua"})
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
ESETT_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.000Z"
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


# Version 5 candidate: gas and carbon prices, one value per day

GERMAN_TZ = ZoneInfo("Europe/Berlin")
GAS_DAY_START_HOUR = 6
EUA_CONTRACT = "T3PA"


def _day_rows(
    days: list[date], values: list[float], column: str, hour: int
) -> pd.DataFrame:
    """One row per day, its interval starting at ``hour`` German time, in UTC."""
    start = [datetime(d.year, d.month, d.day, hour, tzinfo=GERMAN_TZ) for d in days]
    frame = pd.DataFrame({"time_utc": start, column: values})
    frame["time_utc"] = pd.to_datetime(frame["time_utc"], utc=True)
    frame["end_utc"] = [
        pd.Timestamp(
            datetime(d.year, d.month, d.day, hour, tzinfo=GERMAN_TZ) + timedelta(days=1)
        ).tz_convert("UTC")
        for d in days
    ]
    return frame.sort_values("time_utc").reset_index(drop=True)


def parse_the(body: bytes) -> pd.DataFrame:
    """THE's XML export: the VTP daily average price per gas day.

    A gas day runs from 06:00 to 06:00 German time, so that is the interval
    the availability rule is counted from.
    """
    root = ET.fromstring(body)
    days, values = [], []
    for item in root.iter("PricesEnergyImbalance"):
        day, price = item.findtext("Gasday"), item.findtext("VTPDailyAveragePrice")
        if day and price:
            days.append(date.fromisoformat(day[:10]))
            values.append(float(price))
    if not days:
        return pd.DataFrame(columns=["time_utc", "gas_vtp", "end_utc"])
    return _day_rows(days, values, "gas_vtp", GAS_DAY_START_HOUR)


def parse_eex(body: bytes) -> pd.DataFrame:
    """EEX's yearly auction report: mean clearing price of the day's EUA auctions.

    Only successful auctions of the general allowance (``T3PA``) count; the
    aviation allowances and cancelled auctions are left out.
    """
    with warnings.catch_warnings():
        # openpyxl warns that the file carries no default style.
        warnings.simplefilter("ignore", UserWarning)
        raw = pd.read_excel(io.BytesIO(body), header=5).iloc[:, 1:7]
    raw.columns = ["date", "time", "name", "contract", "status", "price"]
    keep = raw[(raw["contract"] == EUA_CONTRACT) & (raw["status"] == "successful")]
    daily = (
        keep.assign(date=pd.to_datetime(keep["date"]).dt.date)
        .groupby("date")["price"]
        .mean()
    )
    return _day_rows(list(daily.index), [float(v) for v in daily], "eua_auction", 0)


@lru_cache(maxsize=8)
def _download(url: str) -> bytes:
    """A file that covers many months, downloaded once per run."""
    with _client(user_agent=FUEL_USER_AGENT) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.content


def _month_of(frame: pd.DataFrame, month: date) -> pd.DataFrame:
    """The rows whose German calendar day lies in ``month``."""
    if frame.empty:
        return frame
    local = frame["time_utc"].dt.tz_convert(GERMAN_TZ)
    mask = (local.dt.year == month.year) & (local.dt.month == month.month)
    return frame[mask].reset_index(drop=True)


def fetch_gas_month(
    source: Source, month: date, first: date, today: date
) -> pd.DataFrame:
    """The month's gas days, cut from one request for ``first`` to ``today``."""
    url = f"{source.url}?startDate={first:%Y-%m-%d}&endDate={today:%Y-%m-%d}"
    return _month_of(parse_the(_download(url)), month)


def fetch_eua_month(source: Source, month: date) -> pd.DataFrame:
    """The month's auctions, cut from the year's report."""
    return _month_of(parse_eex(_download(source.url.format(year=month.year))), month)


def _client(timeout: float = 120.0, user_agent: str = USER_AGENT) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent},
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
    first_open: date | None = None
    with _client() as client:
        # Tomorrow may open a new month, and its auction result is out today.
        for month in months_between(start, today + timedelta(days=1)):
            path = cache_path(name, month)
            if path.exists() and is_complete(month, today) and not force:
                continue
            first_open = first_open or month
            if name.startswith("esett_"):
                frame = fetch_esett_month(client, source, name, month)
            elif name == "dayahead_prices":
                frame = fetch_dayahead_month(source, month, sources.area, today)
            elif name.startswith("openmeteo_"):
                frame = fetch_openmeteo_month(client, source, month, today)
            elif name == "the_gas":
                frame = fetch_gas_month(source, month, first_open, today)
            elif name == "eex_eua":
                frame = fetch_eua_month(source, month)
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
