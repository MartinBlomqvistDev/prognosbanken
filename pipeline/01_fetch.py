"""Step 1: bring every source's monthly cache up to date and write a gap report.

For the ENTSO-E day-ahead generation and load forecasts the step also updates
``results/forecast_publication.csv``, the measurement of when they appear; see
``prognos.publication``.
"""

import argparse
from datetime import UTC, datetime

import pandas as pd

from prognos.config import load_env, load_sources
from prognos.fetch import (
    ON_REQUEST,
    RAW_DIR,
    fetch_patiently,
    fetch_source,
    load_source,
)
from prognos.publication import FORECAST_SOURCES, publication_report

RESULTS = RAW_DIR.parents[1] / "results"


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
    parser.add_argument(
        "--only",
        nargs="*",
        help="source names to fetch; default all but those used by permission",
    )
    parser.add_argument("--force", action="store_true", help="refetch complete months")
    parser.add_argument(
        "--patient", action="store_true", help="wait out an outage before failing"
    )
    args = parser.parse_args()

    load_env()
    sources = load_sources()
    names = args.only or [n for n in sources.sources if n not in ON_REQUEST]
    fetch = fetch_patiently if args.patient else fetch_source
    reports = []
    for name in names:
        written = fetch(name, sources, force=args.force)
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
        pub = RESULTS / "forecast_publication.csv"
        previous = pd.read_csv(pub) if pub.exists() else None
        report = publication_report(sources, previous)
        report.to_csv(pub, index=False)
        print(
            f"wrote {pub}: {int(report['seen_by_morning_run'].sum())} of "
            f"{len(report)} forecasts public at the morning run"
        )


if __name__ == "__main__":
    main()
