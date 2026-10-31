"""Step 2: build the feature table and run the leakage test over every row."""

import argparse
import sys

from prognos.config import load_sources
from prognos.features import (
    FEATURES_PATH,
    FEATURES_PATH_V2,
    FEATURES_PATH_V3,
    build_features,
    build_features_v2,
    build_features_v3,
    leakage_violations,
)
from prognos.fetch import load_source


def check_and_write(frame, path) -> None:
    violations = leakage_violations(frame)
    if not violations.empty:
        print(violations.head(20).to_string())
        print(f"LEAKAGE: {len(violations)} feature values available after issue time")
        sys.exit(1)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    avail = [c for c in frame.columns if c.startswith("avail_")]
    print(
        f"rows={len(frame)} issue_days={frame['issue_day'].nunique()} "
        f"features_with_availability={len(avail)} leakage_violations=0"
    )
    print(f"issue days {frame['issue_day'].min()} to {frame['issue_day'].max()}")
    print(
        "missing targets:",
        frame[["price", "wind", "consumption"]].isna().sum().to_dict(),
    )
    values = frame[[c for c in frame.columns if not c.startswith("avail_")]]
    share = values.isna().mean()
    print("columns missing more than 5 %:", share[share > 0.05].round(3).to_dict())
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", type=int, choices=[1, 2, 3], default=None, help="default: all"
    )
    args = parser.parse_args()
    sources = load_sources()
    dayahead = load_source("dayahead_prices")
    volumes = load_source("esett_volumes")
    consumption = load_source("esett_consumption")
    if args.version in (None, 1):
        check_and_write(
            build_features(dayahead, volumes, consumption, sources), FEATURES_PATH
        )
    if args.version in (None, 2):
        check_and_write(
            build_features_v2(
                dayahead,
                volumes,
                consumption,
                load_source("openmeteo_ifs"),
                load_source("entsoe_dayahead_prices"),
                load_source("entsoe_reservoir"),
                sources,
            ),
            FEATURES_PATH_V2,
        )
    if args.version in (None, 3):
        check_and_write(
            build_features_v3(
                dayahead,
                volumes,
                consumption,
                load_source("openmeteo_ifs"),
                sources,
            ),
            FEATURES_PATH_V3,
        )


if __name__ == "__main__":
    main()
