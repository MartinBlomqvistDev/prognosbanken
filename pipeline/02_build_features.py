"""Step 2: build the feature table and run the leakage test over every row."""

import argparse
import sys

from prognos.config import load_sources
from prognos.features import FEATURES_PATH, build_features, leakage_violations
from prognos.fetch import load_source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    sources = load_sources()
    frame = build_features(
        load_source("dayahead_prices"),
        load_source("esett_volumes"),
        load_source("esett_consumption"),
        sources,
    )
    violations = leakage_violations(frame)
    if not violations.empty:
        print(violations.head(20).to_string())
        print(f"LEAKAGE: {len(violations)} feature values available after issue time")
        sys.exit(1)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(FEATURES_PATH, index=False)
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
    print(f"wrote {FEATURES_PATH}")


if __name__ == "__main__":
    main()
