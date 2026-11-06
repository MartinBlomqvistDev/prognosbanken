"""Fetch and parse the version 2 inputs: archived weather runs and ENTSO-E documents.

Same contract as ``fetch``: one Parquet file per calendar month under
``data/raw/<source>``, UTC at the boundary, parsing separated from fetching so
tests run on fixtures. Two things differ from the version 1 sources:

- Weather is cached by the run that produced it, ``run_utc``, not by the hour
  it is valid for. The feature step picks the run the availability rule allows
  and joins its values at the target hour. A forecast stored by valid time
  would lose the one fact the leakage test needs.
- ENTSO-E rows carry ``first_seen_utc``, the time this pipeline first fetched
  them. A month that is refetched keeps the earlier stamp. For the day-ahead
  generation and load forecasts this is the measurement of when Svenska
  kraftnät publishes, which no column in the documents gives.
"""

import os
import time as time_module
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, timedelta

import httpx
import pandas as pd
from pydantic import ValidationError

from prognos.config import Source
from prognos.models import ENTSOE_ROWS, OPENMETEO_LOCATIONS, EntsoeRow

ENTSOE_TIME_FORMAT = "%Y%m%d%H%M"
ENTSOE_PAUSE_SECONDS = 0.2
OPENMETEO_PAUSE_SECONDS = 0.15
RESOLUTIONS = {"PT15M": 15, "PT30M": 30, "PT60M": 60, "P1D": 1440, "P7D": 10080}
RETRIES = 4
RETRY_PAUSE_SECONDS = 3.0


def _get_with_retries(
    client: httpx.Client, url: str, params: dict[str, str]
) -> httpx.Response:
    """GET with retries on server errors, rate limits and transport failures.

    Open-Meteo answers a backend timeout with HTTP 200 and a plain-text body,
    so a 200 whose body is not JSON or XML counts as a failure too.
    """
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            response = client.get(url, params=params)
        except httpx.TransportError as exc:
            last = exc
        else:
            body = response.content.lstrip()[:1]
            if response.status_code < 500 and response.status_code != 429:
                if response.status_code != 200 or body in (b"[", b"{", b"<"):
                    return response
            last = RuntimeError(f"{response.status_code}: {response.content[:120]!r}")
        time_module.sleep(RETRY_PAUSE_SECONDS * (attempt + 1))
    raise RuntimeError(f"{url} failed after {RETRIES} attempts: {last}")


# Open-Meteo


def run_utc_for(issue_day: date, source: Source) -> datetime:
    """The run the rule allows for ``issue_day``: ``run_day_offset`` days back."""
    assert source.run_day_offset is not None and source.run_hour_utc is not None
    run_day = issue_day + timedelta(days=source.run_day_offset)
    return datetime(
        run_day.year, run_day.month, run_day.day, source.run_hour_utc, tzinfo=UTC
    )


def allowed_run(issue_day: date, source: Source, runs: set) -> datetime | None:
    """The rule's run for ``issue_day``, or an older one when the archive lacks it."""
    preferred = run_utc_for(issue_day, source)
    if preferred in runs:
        return preferred
    for hour in range(preferred.hour - 1, -1, -1):
        candidate = preferred.replace(hour=hour)
        if candidate in runs:
            return candidate
    day_before = preferred - timedelta(days=1)
    return day_before if day_before in runs else None


def parse_openmeteo(
    body: bytes, point_names: list[str], run_utc: datetime
) -> pd.DataFrame:
    """Validate a multi-location single-run reply: one row per point and hour."""
    locations = OPENMETEO_LOCATIONS.validate_json(body)
    if len(locations) != len(point_names):
        raise ValueError(f"expected {len(point_names)} locations, got {len(locations)}")
    frames = []
    for name, loc in zip(point_names, locations, strict=True):
        frame = pd.DataFrame(loc.hourly)
        frame["time_utc"] = pd.to_datetime(frame.pop("time"), utc=True)
        frame.insert(0, "point", name)
        frame.insert(0, "run_utc", pd.Timestamp(run_utc))
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["run_utc", "point", "time_utc"]).reset_index(drop=True)


def fetch_openmeteo_run(
    client: httpx.Client, source: Source, run_utc: datetime
) -> pd.DataFrame:
    """One archived run for every configured point; empty if the run does not exist."""
    assert source.points and source.variables
    names = list(source.points)
    params = {
        "latitude": ",".join(f"{p.lat:.2f}" for p in source.points.values()),
        "longitude": ",".join(f"{p.lon:.2f}" for p in source.points.values()),
        "run": run_utc.strftime("%Y-%m-%dT%H:%M"),
        "models": source.model,
        "hourly": ",".join(source.variables),
        "timezone": "UTC",
        "forecast_days": str(source.forecast_days),
    }
    last: Exception | None = None
    for attempt in range(RETRIES):
        response = _get_with_retries(client, source.url, params)
        if response.status_code == 400 and b"not available" in response.content:
            return pd.DataFrame()
        response.raise_for_status()
        try:
            return parse_openmeteo(response.content, names, run_utc)
        except ValidationError as exc:
            # A backend timeout can arrive as HTTP 200 with the JSON cut off
            # and a plain-text reason appended; the next attempt usually works.
            last = exc
            time_module.sleep(RETRY_PAUSE_SECONDS * (attempt + 1))
    raise RuntimeError(f"run {run_utc:%Y-%m-%dT%H:%M} failed {RETRIES} times: {last}")


def fetch_openmeteo_month(
    client: httpx.Client, source: Source, month: date, today: date
) -> pd.DataFrame:
    """Every run whose run day falls in ``month`` up to and including ``today``."""
    from prognos.fetch import next_month

    assert source.first_day and source.run_hour_utc is not None
    first = max(month, source.first_day)
    last = min(next_month(month) - timedelta(days=1), today)
    frames = []
    day = first
    while day <= last:
        run = datetime(day.year, day.month, day.day, source.run_hour_utc, tzinfo=UTC)
        frame = fetch_openmeteo_run(client, source, run)
        if frame.empty and source.run_hour_utc and day < today:
            # Two days in the archive have no 12 UTC run; the 00 UTC run of the
            # same day is older, so using it leaks nothing. Today's run is not
            # missing, it is not out yet.
            frame = fetch_openmeteo_run(client, source, run.replace(hour=0))
        if not frame.empty:
            frames.append(frame)
        time_module.sleep(OPENMETEO_PAUSE_SECONDS)
        day += timedelta(days=1)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ENTSO-E


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str | None:
    for child in element:
        if _local(child.tag) == name:
            return (child.text or "").strip()
    return None


def _find(element: ET.Element, name: str) -> ET.Element | None:
    for child in element.iter():
        if _local(child.tag) == name:
            return child
    return None


def _parse_time(text: str | None) -> datetime:
    return datetime.strptime(text or "", "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)


def parse_entsoe(
    body: bytes, zone: str, first_seen_utc: datetime, psr_name: str | None = None
) -> pd.DataFrame:
    """Parse any ENTSO-E market document into rows of (time_utc, zone, value).

    Handles every resolution the platform uses and curve type A03, where a
    position that is not listed holds the previous value until the next one.
    A reply with no matching data returns an empty frame; any other
    acknowledgement is an error.
    """
    root = ET.fromstring(body)
    if _local(root.tag) == "Acknowledgement_MarketDocument":
        reason = _find(root, "text")
        text = reason.text if reason is not None else ""
        if "No matching data" in (text or ""):
            return pd.DataFrame()
        raise ValueError(f"ENTSO-E acknowledgement: {text}")
    rows: list[EntsoeRow] = []
    for series in root:
        if _local(series.tag) != "TimeSeries":
            continue
        curve = _child_text(series, "curveType") or "A01"
        psr_node = _find(series, "psrType")
        psr = psr_node.text.strip() if psr_node is not None and psr_node.text else None
        for period in series:
            if _local(period.tag) != "Period":
                continue
            interval = _find(period, "timeInterval")
            assert interval is not None
            start = _parse_time(_child_text(interval, "start"))
            end = _parse_time(_child_text(interval, "end"))
            resolution = RESOLUTIONS[_child_text(period, "resolution") or ""]
            step = timedelta(minutes=resolution)
            points: dict[int, float] = {}
            for point in period:
                if _local(point.tag) != "Point":
                    continue
                position = int(_child_text(point, "position") or 0)
                value = _child_text(point, "quantity")
                if value is None:
                    value = _child_text(point, "price.amount")
                points[position] = float(value or "nan")
            count = int((end - start) / step)
            last = None
            for position in range(1, count + 1):
                if position in points:
                    last = points[position]
                elif curve != "A03":
                    continue
                if last is None:
                    continue
                rows.append(
                    EntsoeRow(
                        time_utc=start + step * (position - 1),
                        zone=zone,
                        psr_type=psr_name or psr,
                        resolution_minutes=resolution,
                        value=last,
                        first_seen_utc=first_seen_utc,
                    )
                )
    ENTSOE_ROWS.validate_python(rows)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame([r.model_dump() for r in rows])
    frame["time_utc"] = pd.to_datetime(frame["time_utc"], utc=True)
    frame["first_seen_utc"] = pd.to_datetime(frame["first_seen_utc"], utc=True)
    keys = ["time_utc", "zone", "psr_type", "resolution_minutes"]
    return (
        frame.drop_duplicates(keys, keep="last")
        .sort_values(keys)
        .reset_index(drop=True)
    )


def entsoe_token() -> str:
    token = os.environ.get("ENTSOE_TOKEN", "")
    if not token:
        raise RuntimeError(
            "ENTSOE_TOKEN is not set; put it in .env or the job's secrets"
        )
    return token


def _entsoe_get(client: httpx.Client, url: str, params: dict[str, str]) -> bytes:
    response = _get_with_retries(
        client, url, {**params, "securityToken": entsoe_token()}
    )
    time_module.sleep(ENTSOE_PAUSE_SECONDS)
    if response.status_code == 400 and b"No matching data" in response.content:
        return response.content
    if response.is_error:
        # The request URL carries the token, so the error names the bare URL.
        raise RuntimeError(f"ENTSO-E answered {response.status_code} for {url}")
    return response.content


def fetch_entsoe_month(
    client: httpx.Client, source: Source, month: date, now_utc: datetime
) -> pd.DataFrame:
    """Every zone (and PSR type) of one document type for one month."""
    from prognos.fetch import next_month

    assert source.zones and source.document_type
    start = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
    end = datetime.combine(next_month(month), datetime.min.time(), tzinfo=UTC)
    base = {
        "documentType": source.document_type,
        "periodStart": start.strftime(ENTSOE_TIME_FORMAT),
        "periodEnd": end.strftime(ENTSOE_TIME_FORMAT),
    }
    if source.process_type:
        base["processType"] = source.process_type
    frames = []
    for zone, eic in source.zones.items():
        if source.document_type == "A44":
            domain = {"in_Domain": eic, "out_Domain": eic}
        elif source.document_type == "A65":
            domain = {"outBiddingZone_Domain": eic}
        else:
            domain = {"in_Domain": eic}
        for psr_name, psr in (source.psr_types or {None: None}).items():
            params = {**base, **domain}
            if psr:
                params["psrType"] = psr
            body = _entsoe_get(client, source.url, params)
            frame = parse_entsoe(body, zone, now_utc, psr_name)
            if not frame.empty:
                frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def keep_first_seen(new: pd.DataFrame, old: pd.DataFrame | None) -> pd.DataFrame:
    """Merge a refetched month over the cached one, keeping the earlier stamps."""
    if old is None or old.empty:
        return new
    if new.empty:
        return old
    keys = ["time_utc", "zone", "psr_type", "resolution_minutes"]
    merged = pd.concat([old, new], ignore_index=True)
    merged = merged.sort_values(keys + ["first_seen_utc"])
    stamps = merged.groupby(keys, dropna=False)["first_seen_utc"].transform("min")
    merged["first_seen_utc"] = stamps
    return merged.drop_duplicates(keys, keep="last").reset_index(drop=True)
