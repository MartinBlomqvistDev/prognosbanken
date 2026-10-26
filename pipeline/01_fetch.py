"""Step 1: bring every source's monthly cache up to date and write a gap report."""

import argparse
from datetime import UTC, datetime

import pandas as pd

from prognos.config import load_sources
from prognos.fetch import RAW_DIR, fetch_source, load_source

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
    parser.add_argument("--only", nargs="*", help="source names to fetch; default all")
    parser.add_argument("--force", action="store_true", help="refetch complete months")
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
