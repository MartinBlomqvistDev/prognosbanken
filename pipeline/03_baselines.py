"""Step 3: score the naive baselines on the full history and on the test window.

Written before any model is trained. The output is the table every later model
is compared against.
"""

import argparse
from pathlib import Path

import pandas as pd

from prognos.baselines import TEST_START, score, skill_table
from prognos.features import FEATURES_PATH

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    frame = pd.read_parquet(FEATURES_PATH)
    full = score(frame, "full")
    test = score(frame[frame["issue_day"] >= TEST_START], "test")
    scores = skill_table(pd.concat([full, test], ignore_index=True))
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "baselines.csv"
    scores.to_csv(out, index=False)
    cols = [
        "window",
        "segment",
        "target",
        "baseline",
        "days",
        "mae",
        "mae_ci_low",
        "mae_ci_high",
        "rmse",
        "skill_vs_persistence",
    ]
    pd.set_option("display.width", 200)
    print(scores[cols].round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
