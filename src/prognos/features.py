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
import numpy as np
import pandas as pd

from prognos.config import LagHours, PublishedAtLocal, Sources

FEATURES_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "features" / "features.parquet"
)
FEATURES_PATH_V2 = FEATURES_PATH.with_name("features_v2.parquet")
FEATURES_PATH_V3 = FEATURES_PATH.with_name("features_v3.parquet")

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


# Version 2 inputs: forecast runs, neighbour prices, reservoirs

WEATHER_SHORT = {
    "temperature_2m": "t2m",
    "wind_speed_10m": "ws10",
    "wind_speed_100m": "ws100",
    "wind_direction_100m": "wd100",
    "precipitation": "precip",
    "snowfall": "snow",
    "cloud_cover": "cloud",
    "shortwave_radiation": "rad",
}
RESERVOIR_LAG_DAYS = 14  # a week ends 7 days after it starts and is public 7 days later


def archived_runs(weather: pd.DataFrame) -> set[datetime]:
    """Every forecast run the cache holds."""
    return {t.to_pydatetime() for t in weather["run_utc"].drop_duplicates()}


def add_weather(
    frame: pd.DataFrame, weather: pd.DataFrame, sources: Sources
) -> pd.DataFrame:
    """Join the allowed run at every target hour, one column per variable and point.

    The run for issue day D is fixed by the source rule (the 12 UTC run of D-1)
    and every value from it becomes public ``run_lag_hours`` after
    initialisation, so one availability column covers each variable.
    """
    from prognos.config import RunLagHours
    from prognos.inputs import allowed_run

    source = sources.sources["openmeteo_ifs"]
    rule = source.availability
    assert isinstance(rule, RunLagHours) and source.variables and source.points
    archived = archived_runs(weather)
    chosen = {d: allowed_run(d, source, archived) for d in frame["issue_day"].unique()}
    runs = pd.to_datetime(pd.Series([chosen[d] for d in frame["issue_day"]]), utc=True)
    frame["weather_run_utc"] = runs.to_numpy()
    wide = weather.pivot_table(
        index=["run_utc", "time_utc"],
        columns="point",
        values=source.variables,
        aggfunc="first",
    )
    wide.columns = [f"{WEATHER_SHORT[v]}_{p}" for v, p in wide.columns]
    key = pd.MultiIndex.from_arrays([frame["weather_run_utc"], frame["target_utc"]])
    joined = wide.reindex(key)
    joined.index = frame.index
    avail = frame["weather_run_utc"] + pd.Timedelta(hours=rule.hours)
    new: dict[str, pd.Series] = {}
    for col in joined.columns:
        new[col] = joined[col]
        new[f"avail_{col}"] = avail
    points = list(source.points)
    aggregates = {
        "ws100_mean": joined[[f"ws100_{p}" for p in points]].mean(axis=1),
        "ws100_max": joined[[f"ws100_{p}" for p in points]].max(axis=1),
        "t2m_mean": joined[[f"t2m_{p}" for p in points]].mean(axis=1),
        "rad_mean": joined[[f"rad_{p}" for p in points]].mean(axis=1),
        "precip_mean": joined[[f"precip_{p}" for p in points]].mean(axis=1),
    }
    for name, values in aggregates.items():
        new[name] = values
        new[f"avail_{name}"] = avail
    for name in ("ws100_mean", "t2m_mean"):
        day = aggregates[name].groupby(frame["issue_day"]).transform("mean")
        new[f"{name}_day"] = day
        new[f"avail_{name}_day"] = avail
    frame = pd.concat([frame, pd.DataFrame(new, index=frame.index)], axis=1)
    return frame.drop(columns=["weather_run_utc"])


def add_neighbour_prices(
    frame: pd.DataFrame, prices: pd.DataFrame, sources: Sources
) -> pd.DataFrame:
    """Same-hour day D prices of the neighbour zones, and their spread to SE4's."""
    for zone, series in prices.groupby("zone"):
        hourly = (
            series.set_index("time_utc")["value"].sort_index().resample("1h").mean()
        )
        name = f"price_{zone.lower()}"
        frame = add_lagged(
            frame,
            hourly,
            name,
            (1,),
            lambda at: dayahead_available_utc(at, sources),
            sources.tz,
        )
        frame[f"{name}_spread_lag1d"] = frame[f"{name}_lag1d"] - frame["price_lag1d"]
        frame[f"avail_{name}_spread_lag1d"] = frame[
            [f"avail_{name}_lag1d", "avail_price_lag1d"]
        ].max(axis=1)
    return frame


def reservoir_table(reservoir: pd.DataFrame) -> pd.DataFrame:
    """Weekly fillings and the mean of the same ISO week over strictly earlier years."""
    table = reservoir[["time_utc", "zone", "value"]].copy()
    iso = table["time_utc"].dt.isocalendar()
    table["year"] = iso["year"].astype(int)
    table["week"] = iso["week"].astype(int)
    table = table.sort_values(["zone", "week", "year"])
    group = table.groupby(["zone", "week"])["value"]
    prior_sum = group.cumsum() - table["value"]
    prior_count = group.cumcount()
    table["prior_mean"] = prior_sum / prior_count.replace(0, np.nan)
    table["available_utc"] = table["time_utc"] + pd.Timedelta(days=RESERVOIR_LAG_DAYS)
    return table.sort_values(["zone", "time_utc"]).reset_index(drop=True)


def add_reservoirs(
    frame: pd.DataFrame, reservoir: pd.DataFrame, sources: Sources
) -> pd.DataFrame:
    """Latest public weekly filling per zone and its deviation from earlier years."""
    table = reservoir_table(reservoir)
    for zone, weeks in table.groupby("zone"):
        weeks = weeks.sort_values("available_utc")
        latest = pd.merge_asof(
            frame[["issue_utc"]].reset_index(),
            weeks[["available_utc", "value", "prior_mean"]],
            left_on="issue_utc",
            right_on="available_utc",
            direction="backward",
        ).set_index("index")
        name = f"res_{zone.lower()}"
        frame[name] = latest["value"].to_numpy()
        frame[f"avail_{name}"] = latest["available_utc"].to_numpy()
        frame[f"{name}_anom"] = (latest["value"] - latest["prior_mean"]).to_numpy()
        frame[f"avail_{name}_anom"] = latest["available_utc"].to_numpy()
    return frame


def build_features_v2(
    dayahead: pd.DataFrame,
    volumes: pd.DataFrame,
    consumption: pd.DataFrame,
    weather: pd.DataFrame,
    neighbours: pd.DataFrame,
    reservoir: pd.DataFrame,
    sources: Sources,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Version 1 features plus the forecast inputs, from the first day with a run."""
    from prognos.inputs import run_utc_for

    source = sources.sources["openmeteo_ifs"]
    first_run = weather["run_utc"].min()
    first_issue = first_run.date() - timedelta(days=source.run_day_offset or 0)
    while run_utc_for(first_issue, source) < first_run:
        first_issue += timedelta(days=1)
    frame = build_features(
        dayahead,
        volumes,
        consumption,
        sources,
        start=max(start or first_issue, first_issue),
        end=end,
    )
    frame = add_weather(frame, weather, sources)
    frame = add_neighbour_prices(frame, neighbours, sources)
    frame = add_reservoirs(frame, reservoir, sources)
    return frame


def build_features_v3(
    dayahead: pd.DataFrame,
    volumes: pd.DataFrame,
    consumption: pd.DataFrame,
    weather: pd.DataFrame,
    sources: Sources,
    start: date | None = None,
    end: date | None = None,
) -> pd.DataFrame:
    """Version 1 features plus the weather run, on the full price history.

    Days before the first archived run keep their row with the weather missing,
    which LightGBM takes as missing, so the model still sees the price levels
    of 2022 and 2023.
    """
    frame = build_features(dayahead, volumes, consumption, sources, start, end)
    return add_weather(frame, weather, sources)
