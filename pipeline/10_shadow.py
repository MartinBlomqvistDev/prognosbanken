"""Step 10: the version 5 shadow. Issue, score and judge each candidate.

Run by ``.github/workflows/shadow.yml`` after every run of the daily workflow,
on the inputs that run left in the cache, plus the wide weather the shadow
fetches and caches for itself. A candidate issues only on a day
version 4 has already issued, so both forecasts come from the same data and the
same morning. Everything is written under ``--records``, a checkout of the
``shadow`` branch; nothing in ``forecasts/``, ``scorecard/`` or ``docs/`` is
touched. A candidate that fails does not stop the others: the rest issue and
score, and the step fails at the end.

The step also keeps ``load_forecast_seen.csv``: when the ENTSO-E load forecast
for SE4 first appears, sampled after each daily run. The live job looks only at
about 07:20 and 13:45 UTC; the run after the 09:05 dispatch fills the gap.
"""

import argparse
import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from prognos.config import load_sources
from prognos.fetch import load_source
from prognos.live import LateIssueError
from prognos.live import forecast_path as live_forecast_path
from prognos.publication import publication_report
from prognos.shadow import CANDIDATES, WIDE_SOURCE, issue, score_all, verdict

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--today", type=date.fromisoformat)
    args = parser.parse_args()
    sources = load_sources()
    now = datetime.now(UTC)
    today = args.today or now.astimezone(sources.tz).date()
    records = args.records
    dayahead = load_source("dayahead_prices")
    failed = []
    for candidate in CANDIDATES:
        if not live_forecast_path(today).exists():
            print(f"{candidate}: version 4 has not issued for {today}; nothing issued")
        else:
            try:
                path = issue(
                    records,
                    candidate,
                    today,
                    now,
                    dayahead,
                    load_source("esett_volumes"),
                    load_source("esett_consumption"),
                    load_source("openmeteo_ifs"),
                    load_source(WIDE_SOURCE),
                    sources,
                )
                print(f"{candidate}: issued {path}")
            except (FileExistsError, LateIssueError) as exc:
                print(f"{candidate}: {exc}")
            except Exception as exc:
                failed.append(candidate)
                print(f"{candidate}: not issued, {type(exc).__name__}: {exc}")
        written = score_all(records, candidate, ROOT / "forecasts", dayahead, sources)
        print(f"{candidate}: scored {len(written)} days")
        result = verdict(records, candidate)
        (records / f"verdict_{candidate}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8"
        )
        print(f"{candidate}: {result['verdict']} ({result['days_scored']} days)")
    seen = records / "load_forecast_seen.csv"
    previous = [
        pd.read_csv(p)
        for p in (ROOT / "results" / "forecast_publication.csv", seen)
        if p.exists()
    ]
    report = publication_report(
        sources, pd.concat(previous, ignore_index=True) if previous else None
    )
    report = report[report["source"] == "entsoe_load_forecast"]
    report.to_csv(seen, index=False)
    print(f"wrote {seen}: {len(report)} delivery days")
    if failed:
        raise SystemExit(f"candidates that did not issue: {', '.join(failed)}")


if __name__ == "__main__":
    main()
