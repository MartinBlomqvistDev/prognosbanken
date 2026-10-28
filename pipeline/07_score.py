"""Step 7: score every forecast whose truth has arrived; mark missed days.

Day-ahead prices for D+1 are published about 13:00 on D, so a forecast issued
in the morning can be scored the same afternoon. Scorecard files are written
once and never changed.
"""

import argparse
from datetime import UTC, date, datetime, timedelta

from prognos.config import load_sources
from prognos.fetch import load_source
from prognos.live import load_scorecard, score_all, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--today", type=date.fromisoformat, help="scoring day; default today"
    )
    args = parser.parse_args()
    sources = load_sources()
    today = args.today or datetime.now(UTC).astimezone(sources.tz).date()
    # Forecasts for today's target day can be scored once today's auction is out,
    # so the scorer walks up to and including today.
    written = score_all(
        today + timedelta(days=1), load_source("dayahead_prices"), sources
    )
    for path in written:
        print(f"wrote {path}")
    print(summary(load_scorecard()))


if __name__ == "__main__":
    main()
