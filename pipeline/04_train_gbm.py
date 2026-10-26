"""Step 4: rolling monthly backtest of the gradient-boosted price model.

Each test month is predicted by a model trained on issue days before it. The
output is scored against persistence on the same days, with a bootstrap
interval on the paired difference. Hyperparameters are fixed in
``prognos.model`` and are not tuned here.
"""

import argparse
from pathlib import Path

import pandas as pd

from prognos.baselines import TEST_START
from prognos.features import FEATURES_PATH
from prognos.model import monthly_table, rolling_backtest, score_predictions

RESULTS = Path(__file__).resolve().parents[1] / "results"
PREDICTIONS = FEATURES_PATH.parent / "predictions_price.parquet"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="price", choices=["price"])
    args = parser.parse_args()
    frame = pd.read_parquet(FEATURES_PATH)
    predictions = rolling_backtest(frame, args.target, TEST_START)
    predictions.to_parquet(PREDICTIONS, index=False)

    scores = score_predictions(predictions, frame, args.target)
    scores.insert(0, "model", "lgbm_l1_fixed")
    monthly = monthly_table(predictions, args.target)
    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / "backtest.csv", index=False)
    monthly.to_csv(RESULTS / "backtest_monthly.csv", index=False)
    pd.set_option("display.width", 200)
    print(scores.round(3).to_string(index=False))
    print()
    print(monthly.round(2).to_string(index=False))
    print(f"wrote {RESULTS / 'backtest.csv'} and {RESULTS / 'backtest_monthly.csv'}")


if __name__ == "__main__":
    main()
