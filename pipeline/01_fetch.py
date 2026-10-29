"""Step 1: bring every source's monthly cache up to date and write a gap report.

For the ENTSO-E day-ahead generation and load forecasts the step also writes
``results/forecast_publication.csv``: per delivery day, when this pipeline
first saw the document, against the gate closure of the day before. Fetched
every morning before issue, that file becomes the measurement of when the
forecasts are published, which decides whether they can ever be features.
"""

import argparse
from datetime import UTC, datetime, timedelta

import pandas as pd

from prognos.config import Sources, load_env, load_sources
from prognos.fetch import RAW_DIR, fetch_source, load_source
from prognos.live import gate_closure_utc

RESULTS = RAW_DIR.parents[1] / "results"
FORECAST_SOURCES = ("entsoe_generation_forecast", "entsoe_load_forecast")


def publication_report(sources: Sources) -> pd.DataFrame:
    """Earliest time each day-ahead forecast document was seen, per delivery day."""
    rows = []
    for name in FORECAST_SOURCES:
        frame = load_source(name)
        if frame.empty:
            continue
        frame = frame.copy()
        frame["delivery_day"] = frame["time_utc"].dt.tz_convert(sources.tz).dt.date
        group = ["delivery_day"] + (
            ["psr_type"] if frame["psr_type"].notna().any() else []
        )
        seen = frame.groupby(group)["first_seen_utc"].min().reset_index()
        for row in seen.itertuples(index=False):
            gate = gate_closure_utc(row.delivery_day - timedelta(days=1), sources)
            rows.append(
                {
                    "source": name,
                    "psr_type": getattr(row, "psr_type", None),
                    "delivery_day": row.delivery_day.isoformat(),
                    "first_seen_utc": row.first_seen_utc.isoformat(timespec="seconds"),
                    "gate_closure_utc": gate.isoformat(timespec="seconds"),
                    "seen_before_gate": bool(row.first_seen_utc < gate),
                }
            )
    return pd.DataFrame(rows)


def gap_report(name: str, frame: pd.DataFrame, resolution_minutes: int | None) -> dict:
    if frame.empty:
        return {"source": name, "rows": 0}
    times = frame["time_utc"].drop_duplicates().sort_values()
    report = {
        "source": name,
        "rows": int(len(frame)),
        "first": times.iloc[0].isoformat(),
        "last": times.iloc[-1].isoformat(),
    }
    if resolution_minutes:
        expected = pd.date_range(
            times.iloc[0], times.iloc[-1], freq=f"{resolution_minutes}min"
        )
        missing = expected.difference(pd.DatetimeIndex(times))
        report["missing_intervals"] = int(len(missing))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="source names to fetch; default all")
    parser.add_argument("--force", action="store_true", help="refetch complete months")
    args = parser.parse_args()

    load_env()
    sources = load_sources()
    names = args.only or list(sources.sources)
    reports = []
    for name in names:
        written = fetch_source(name, sources, force=args.force)
        frame = load_source(name)
        report = gap_report(name, frame, sources.sources[name].resolution_minutes)
        report["files_written"] = len(written)
        reports.append(report)
        print(report)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "data_gaps.csv"
    pd.DataFrame(reports).assign(run_utc=datetime.now(UTC).isoformat()).to_csv(
        out, index=False
    )
    print(f"wrote {out}")
    if any(n in names for n in FORECAST_SOURCES):
        report = publication_report(sources)
        if not report.empty:
            pub = RESULTS / "forecast_publication.csv"
            report.to_csv(pub, index=False)
            print(
                f"wrote {pub}: {int(report['seen_before_gate'].sum())} of "
                f"{len(report)} documents first seen before their gate closure"
            )


if __name__ == "__main__":
    main()
