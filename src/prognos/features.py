"""Build the feature table: one row per issue day and target hour of D+1.

Every feature column ``x`` has a sibling ``avail_x`` holding the UTC time at
which the value became public. The leakage test asserts, over every row, that
no ``avail_*`` exceeds the row's ``issue_utc``. Shifts are chosen so the rule
holds by construction; the test is what proves it.

Targets are for delivery day D+1 in local time. Issue time is 10:00 local on
day D, so a row's features may use day-ahead prices up to and including day D
(published 13:00 on D-1) and settlement data up to the availability lag.
"""

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import holidays
import pandas as pd

from prognos.config import LagHours, PublishedAtLocal, Sources

FEATURES_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "features" / "features.parquet"
)

TARGETS = ("price", "wind", "consumption")
PRICE_LAG_DAYS = (1, 2, 3, 6, 7)
SETTLEMENT_LAG_DAYS = (5, 6, 7)
ROLLING_DAYS = 7


def hourly_price(dayahead: pd.DataFrame) -> pd.Series:
    """Hourly mean of the day-ahead price in EUR/MWh, UTC index."""
    series = dayahead.set_index("time_utc")["eur_per_mwh"].sort_index()
    return series.resample("1h").mean().rename("price")


def hourly_settlement(volumes: pd.DataFrame, consumption: pd.DataFrame) -> pd.DataFrame:
    """Hourly wind production and consumption in MWh, UTC index."""
    vol = volumes.set_index("time_utc").sort_index()
    wind = (
        (vol["wind"].fillna(0) + vol["windOffshore"].fillna(0))
        .resample("1h")
        .sum(min_count=1)
    )
    con = consumption.set_index("time_utc").sort_index()["total"].abs()
    cons = con.resample("1h").sum(min_count=1)
    return pd.DataFrame({"wind": wind, "consumption": cons})


def issue_utc_for(day: date, sources: Sources) -> datetime:
    return datetime.combine(
        day, sources.issue_time_local, tzinfo=sources.tz
    ).astimezone(UTC)


def dayahead_available_utc(delivery_utc: pd.Series, sources: Sources) -> pd.Series:
    """When the day-ahead price for each delivery hour became public."""
    rule = sources.sources["dayahead_prices"].availability
    assert isinstance(rule, PublishedAtLocal)
    local_days = delivery_utc.dt.tz_convert(sources.tz).dt.normalize()
    published = local_days + pd.Timedelta(days=rule.day_offset)
    published = published + pd.Timedelta(hours=rule.time.hour, minutes=rule.time.minute)
    return published.dt.tz_convert(UTC)


def settlement_available_utc(
    interval_end_utc: pd.Series, name: str, sources: Sources
) -> pd.Series:
    rule = sources.sources[name].availability
    assert isinstance(rule, LagHours)
    return interval_end_utc + pd.Timedelta(hours=rule.hours)


def target_frame(start: date, end: date, sources: Sources) -> pd.DataFrame:
    """One row per issue day D in [start, end] and each hour of local day D+1."""
    rows = []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        delivery = day + timedelta(days=1)
        first = datetime.combine(delivery, time(0), tzinfo=sources.tz)
        last = datetime.combine(
            delivery + timedelta(days=1), time(0), tzinfo=sources.tz
        )
        hours = pd.date_range(
            first.astimezone(UTC), last.astimezone(UTC), freq="1h", inclusive="left"
        )
        rows.append(pd.DataFrame({"issue_day": day, "target_utc": hours}))
    frame = pd.concat(rows, ignore_index=True)
    frame["issue_utc"] = [issue_utc_for(d, sources) for d in frame["issue_day"]]
    frame["issue_utc"] = pd.to_datetime(frame["issue_utc"], utc=True)
    return frame


def add_calendar(frame: pd.DataFrame, sources: Sources) -> pd.DataFrame:
    local = frame["target_utc"].dt.tz_convert(sources.tz)
    swedish = holidays.country_holidays(
        "SE", years=range(local.dt.year.min(), local.dt.year.max() + 1)
    )
    frame["hour_local"] = local.dt.hour
    frame["weekday"] = local.dt.day_of_week
    frame["month"] = local.dt.month
    frame["is_holiday"] = local.dt.date.map(lambda d: d in swedish).astype(int)
    frame["is_weekend_or_holiday"] = (
        (frame["weekday"] >= 5) | (frame["is_holiday"] == 1)
    ).astype(int)
    return frame


def shift_local_days(target_utc: pd.Series, days: int, tz: ZoneInfo) -> pd.Series:
    """Step back ``days`` local calendar days at the same wall-clock time.

    A fixed 24-hour shift crosses a local day boundary on the 25-hour autumn
    day, landing on an hour whose price was published after the issue time.
    Wall times that do not exist or are ambiguous on the shifted day become
    NaT, so the lookup yields a missing value rather than a wrong one.
    """
    wall = target_utc.dt.tz_convert(tz).dt.tz_localize(None)
    local = wall - pd.Timedelta(days=days)
    shifted = local.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT")
    return shifted.dt.tz_convert(UTC)


def add_lagged(
    frame: pd.DataFrame,
    series: pd.Series,
    name: str,
    lags_days: tuple[int, ...],
    avail_fn,
    tz: ZoneInfo,
) -> pd.DataFrame:
    """Join ``series`` at ``target_utc`` shifted back whole local days."""
    lookup = series.dropna()
    for lag in lags_days:
        at = shift_local_days(frame["target_utc"], lag, tz)
        values = pd.to_numeric(lookup.reindex(at), errors="coerce").to_numpy(
            dtype=float
        )
        col = f"{name}_lag{lag}d"
        frame[col] = values
        frame[f"avail_{col}"] = avail_fn(at).to_numpy()
    return frame


def add_rolling_mean(
    frame: pd.DataFrame,
    series: pd.Series,
    name: str,
    lags_days: tuple[int, ...],
    avail_fn,
) -> pd.DataFrame:
    """Mean over the same hour on the lagged days; available when the last one is."""
    cols = [f"{name}_lag{lag}d" for lag in lags_days]
    frame[f"{name}_mean_samehour"] = frame[cols].mean(axis=1)
    frame[f"avail_{name}_mean_samehour"] = frame[[f"avail_{c}" for c in cols]].max(
        axis=1
    )
    return frame


def build_features(
    dayahead: pd.DataFrame,
    volumes: pd.DataFrame,
    consumption: pd.DataFrame,
    sources: Sources,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Assemble targets, calendar and lagged features with availability columns."""
    price = hourly_price(dayahead)
    settlement = hourly_settlement(volumes, consumption)
    first = max(price.index.min(), settlement.index.min()).tz_convert(sources.tz).date()
    start = start or first + timedelta(days=8)
    end = end or price.index.max().tz_convert(sources.tz).date() - timedelta(days=1)

    frame = target_frame(start, end, sources)
    frame = add_calendar(frame, sources)

    frame["price"] = price.reindex(frame["target_utc"]).to_numpy()
    frame["wind"] = settlement["wind"].reindex(frame["target_utc"]).to_numpy()
    frame["consumption"] = (
        settlement["consumption"].reindex(frame["target_utc"]).to_numpy()
    )

    def price_avail(at: pd.Series) -> pd.Series:
        return dayahead_available_utc(at, sources)

    def volume_avail(at: pd.Series) -> pd.Series:
        return settlement_available_utc(
            at + pd.Timedelta(hours=1), "esett_volumes", sources
        )

    def consumption_avail(at: pd.Series) -> pd.Series:
        return settlement_available_utc(
            at + pd.Timedelta(hours=1), "esett_consumption", sources
        )

    frame = add_lagged(frame, price, "price", PRICE_LAG_DAYS, price_avail, sources.tz)
    frame = add_rolling_mean(frame, price, "price", PRICE_LAG_DAYS, price_avail)
    frame = add_lagged(
        frame,
        settlement["wind"],
        "wind",
        SETTLEMENT_LAG_DAYS,
        volume_avail,
        sources.tz,
    )
    frame = add_lagged(
        frame,
        settlement["consumption"],
        "consumption",
        SETTLEMENT_LAG_DAYS,
        consumption_avail,
        sources.tz,
    )
    frame["segment"] = (
        frame["target_utc"]
        .dt.tz_convert(sources.tz)
        .dt.date.map(lambda d: "15min" if d >= date(2025, 10, 1) else "hourly")
    )
    return frame


def leakage_violations(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows and columns where a feature's availability is after the issue time."""
    avail_cols = [c for c in frame.columns if c.startswith("avail_")]
    bad = []
    for col in avail_cols:
        mask = frame[col] > frame["issue_utc"]
        if mask.any():
            bad.append(
                pd.DataFrame(
                    {
                        "issue_day": frame.loc[mask, "issue_day"],
                        "feature": col.removeprefix("avail_"),
                        "available_utc": frame.loc[mask, col],
                        "issue_utc": frame.loc[mask, "issue_utc"],
                    }
                )
            )
    return pd.concat(bad, ignore_index=True) if bad else pd.DataFrame()
