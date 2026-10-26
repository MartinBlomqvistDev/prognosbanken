"""Step 6: issue today's forecast for every hour of tomorrow, once.

Run after step 1. Refuses to overwrite an existing forecast. The issue time
recorded is the actual wall-clock time of the run, and the leakage test is run
against it for the issued row.
"""

import argparse
from datetime import UTC, date, datetime

from prognos.config import load_sources
from prognos.fetch import load_source
from prognos.live import issue


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--today", type=date.fromisoformat, help="issue day; default today"
    )
    args = parser.parse_args()
    sources = load_sources()
    now = datetime.now(UTC)
    today = args.today or now.astimezone(sources.tz).date()
    path = issue(
        today,
        now,
        load_source("dayahead_prices"),
        load_source("esett_volumes"),
        load_source("esett_consumption"),
        sources,
    )
    print(f"issued {path}")


if __name__ == "__main__":
    main()
