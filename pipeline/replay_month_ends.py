"""Replay the live loop day by day against recorded sources.

Every fetch is answered from the real caches, cut to what was public at the
simulated moment, so the real fetch_source, issue and score_all run exactly as
they do on the runner, in a sandbox: morning job 07:22 UTC, afternoon job
13:46 UTC. What a source shows at a given moment is taken from measurements:

- eSett: everything up to the end of yesterday, local time (runner logs,
  2026-10-31: last row 22:45 UTC of the day before, at 07:20 and at 13:45).
- day-ahead prices: delivery days up to today, tomorrow from 13:00 local.
- IFS runs: from 7 hours after initialisation (12 UTC run out by 18:52 UTC,
  not at 17:50 UTC). The caches hold 12 UTC runs only, so a 00 UTC request is
  answered with that day's 12 UTC values relabelled: plumbing, not skill.
- reservoirs: 10 days after the week starts.
- generation and load forecasts: tomorrow from 13:00 UTC.

A day is a defect if it is refused, uses another weather run than the rule's,
or is not scored the same afternoon.
"""

import argparse
import sys
import tempfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import prognos.fetch as F
import prognos.inputs as I
from prognos import live, model
from prognos.config import load_sources

SOURCES = [
    "dayahead_prices",
    "esett_volumes",
    "esett_consumption",
    "openmeteo_ifs",
    "entsoe_dayahead_prices",
    "entsoe_reservoir",
    "entsoe_generation_forecast",
    "entsoe_load_forecast",
]
WINDOWS = {
    "dec-jan": (date(2025, 12, 27), date(2026, 1, 6)),
    "feb-mar-cet": (date(2026, 2, 24), date(2026, 3, 10)),
    "mar-apr-dst": (date(2026, 3, 26), date(2026, 4, 9)),
    "sep-oct-cest": (date(2026, 9, 28), date(2026, 10, 9)),
    "oct-dst": (date(2026, 10, 21), date(2026, 10, 28)),
}

sources = load_sources()
TZ = sources.tz
real = {name: F.load_source(name) for name in SOURCES}
for frame in (real["dayahead_prices"], real["entsoe_dayahead_prices"]):
    frame["local_day"] = frame["time_utc"].dt.tz_convert(TZ).dt.date
for name in ("entsoe_generation_forecast", "entsoe_load_forecast"):
    real[name]["local_day"] = real[name]["time_utc"].dt.tz_convert(TZ).dt.date
runs = {run: part for run, part in real["openmeteo_ifs"].groupby("run_utc")}
document_source = {
    "A44": "entsoe_dayahead_prices",
    "A72": "entsoe_reservoir",
    "A69": "entsoe_generation_forecast",
    "A65": "entsoe_load_forecast",
}
clock = {"now": None}


def now() -> datetime:
    return clock["now"]


def local_midnight(moment: datetime) -> pd.Timestamp:
    return pd.Timestamp(moment).tz_convert(TZ).normalize().tz_convert(UTC)


def price_horizon(moment: datetime) -> date:
    local = pd.Timestamp(moment).tz_convert(TZ)
    return local.date() + timedelta(days=1 if local.hour >= 13 else 0)


def month_bounds(month: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(month, tz=UTC)
    return start, pd.Timestamp(F.next_month(month), tz=UTC)


def fake_esett(client, source, kind, month):
    start, end = month_bounds(month)
    frame = real[kind]
    t = frame["time_utc"]
    return frame[(t >= start) & (t < end) & (t < local_midnight(now()))].reset_index(
        drop=True
    )


def fake_dayahead(source, month, area, today):
    frame = real["dayahead_prices"]
    last = min(F.next_month(month) - timedelta(days=1), price_horizon(now()))
    mask = (frame["local_day"] >= month) & (frame["local_day"] <= last)
    return frame[mask].drop(columns="local_day").reset_index(drop=True)


def fake_run(client, source, run_utc):
    stamp = pd.Timestamp(run_utc)
    if now() < run_utc + timedelta(hours=7):
        return pd.DataFrame()
    if stamp in runs:
        return runs[stamp].copy()
    twelve = stamp.replace(hour=12)
    if stamp.hour == 0 and twelve in runs:
        return runs[twelve].assign(run_utc=stamp)
    return pd.DataFrame()


def fake_entsoe(client, source, month, seen):
    name = document_source[source.document_type]
    start, end = month_bounds(month)
    frame = real[name]
    t = frame["time_utc"]
    mask = (t >= start) & (t < end)
    if name == "entsoe_reservoir":
        mask &= t + pd.Timedelta(days=10) <= pd.Timestamp(now())
    elif name == "entsoe_dayahead_prices":
        mask &= frame["local_day"] <= price_horizon(now())
    else:
        moment = pd.Timestamp(now())
        horizon = moment.date() + timedelta(days=1 if moment.hour >= 13 else 0)
        mask &= frame["local_day"] <= horizon
    out = frame[mask].drop(columns="local_day", errors="ignore").reset_index(drop=True)
    return out.assign(first_seen_utc=pd.Timestamp(now()))


def rule_run(day: date) -> datetime:
    return I.run_utc_for(day, sources.sources["openmeteo_ifs"])


def run_window(name: str, first: date, last: date) -> list[str]:
    box = Path(tempfile.mkdtemp())
    F.RAW_DIR = box / "raw"
    live.FORECASTS_DIR = box / "forecasts"
    live.SCORECARD_DIR = box / "scorecard"
    live.FORECASTS_DIR.mkdir()
    live.SCORECARD_DIR.mkdir()
    # The first ever run, the evening before the window.
    clock["now"] = datetime.combine(first, datetime.min.time(), tzinfo=UTC) - timedelta(
        hours=5
    )
    for source in SOURCES:
        F.fetch_source(source, sources, today=clock["now"].date())
    defects: list[str] = []
    print(f"== {name}: {first} to {last}")
    day = first
    while day <= last:
        clock["now"] = datetime(day.year, day.month, day.day, 7, 22, tzinfo=UTC)
        for source in SOURCES:
            F.fetch_source(source, sources, today=day)
        weather = F.load_source("openmeteo_ifs")
        archived = {t.to_pydatetime() for t in weather["run_utc"].drop_duplicates()}
        used = I.allowed_run(day, sources.sources["openmeteo_ifs"], archived)
        status = "issued"
        try:
            live.issue(
                day,
                clock["now"],
                F.load_source("dayahead_prices"),
                F.load_source("esett_volumes"),
                F.load_source("esett_consumption"),
                sources,
                {
                    "weather": weather,
                    "neighbours": F.load_source("entsoe_dayahead_prices"),
                    "reservoir": F.load_source("entsoe_reservoir"),
                },
            )
        except RuntimeError as exc:
            status = "REFUSED " + str(exc)[:70]
            defects.append(f"{day} refused")
        wrong_run = status == "issued" and used != rule_run(day)
        if wrong_run:
            defects.append(f"{day} weather run {used:%m-%d %H:%M}")
        clock["now"] = datetime(day.year, day.month, day.day, 13, 46, tzinfo=UTC)
        for source in SOURCES:
            F.fetch_source(source, sources, today=day)
        written = live.score_all(
            day + timedelta(days=1),
            F.load_source("dayahead_prices"),
            sources,
            clock["now"],
        )
        card = live.scorecard_path(day)
        scored = card.exists() and status == "issued"
        if status == "issued" and not scored:
            defects.append(f"{day} not scored same afternoon")
        print(
            f"{day} {status:12s} run {used:%m-%d %H:%M} "
            f"{'WRONG RUN' if wrong_run else 'rule run '} "
            f"scored {'yes' if scored else 'NO '} wrote {[p.stem for p in written]}"
        )
        day += timedelta(days=1)
    return defects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", nargs="*", default=list(WINDOWS))
    args = parser.parse_args()
    F.fetch_esett_month = fake_esett
    F.fetch_dayahead_month = fake_dayahead
    F.fetch_entsoe_month = fake_entsoe
    I.fetch_openmeteo_run = fake_run
    I.time_module = SimpleNamespace(sleep=lambda seconds: None)
    model.NUM_ROUNDS = 40  # plumbing, not skill
    defects = {}
    for name in args.windows:
        first, last = WINDOWS[name]
        defects[name] = run_window(name, first, last)
    print()
    total = sum(len(v) for v in defects.values())
    for name, found in defects.items():
        print(f"{name}: {len(found)} defects {found}")
    print("REPLAY", "GREEN" if total == 0 else f"RED, {total} defects")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
