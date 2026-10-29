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
from prognos.features import FEATURES_PATH, FEATURES_PATH_V2
from prognos.model import (
    monthly_table,
    paired_skill,
    rolling_backtest,
    score_predictions,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
PREDICTIONS = FEATURES_PATH.parent / "predictions_price.parquet"
PREDICTIONS_V2 = FEATURES_PATH.parent / "predictions_price_v2.parquet"


def compare(v1: pd.DataFrame, v2: pd.DataFrame, target: str) -> pd.DataFrame:
    """Version 2 against version 1 on identical days, paired bootstrap on the gap."""
    keys = ["issue_day", "target_utc"]
    both = v1[keys + [target, "pred"]].merge(
        v2[keys + ["pred"]], on=keys, suffixes=("_v1", "_v2")
    )
    both["ae_v1"] = (both["pred_v1"] - both[target]).abs()
    both["ae_v2"] = (both["pred_v2"] - both[target]).abs()
    daily = both.groupby("issue_day")[["ae_v1", "ae_v2"]].mean()
    skill, lo, hi = paired_skill(daily["ae_v2"], daily["ae_v1"])
    return pd.DataFrame(
        [
            {
                "days": int(len(daily)),
                "mae_v1": float(daily["ae_v1"].mean()),
                "mae_v2": float(daily["ae_v2"].mean()),
                "skill_v2_vs_v1": skill,
                "skill_ci_low": lo,
                "skill_ci_high": hi,
                "days_v2_better": int((daily["ae_v2"] < daily["ae_v1"]).sum()),
            }
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="price", choices=["price"])
    parser.add_argument("--version", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    v2 = args.version == 2
    frame = pd.read_parquet(FEATURES_PATH_V2 if v2 else FEATURES_PATH)
    predictions = rolling_backtest(frame, args.target, TEST_START)
    predictions.to_parquet(PREDICTIONS_V2 if v2 else PREDICTIONS, index=False)

    scores = score_predictions(predictions, frame, args.target)
    scores.insert(0, "model", "lgbm_l1_fixed_v2" if v2 else "lgbm_l1_fixed")
    monthly = monthly_table(predictions, args.target)
    RESULTS.mkdir(exist_ok=True)
    suffix = "_v2" if v2 else ""
    scores.to_csv(RESULTS / f"backtest{suffix}.csv", index=False)
    monthly.to_csv(RESULTS / f"backtest_monthly{suffix}.csv", index=False)
    pd.set_option("display.width", 200)
    print(scores.round(3).to_string(index=False))
    print()
    print(monthly.round(2).to_string(index=False))
    if v2 and PREDICTIONS.exists():
        comparison = compare(pd.read_parquet(PREDICTIONS), predictions, args.target)
        comparison.to_csv(RESULTS / "backtest_compare.csv", index=False)
        print()
        print(comparison.round(3).to_string(index=False))
    print(f"wrote {RESULTS / f'backtest{suffix}.csv'}")


if __name__ == "__main__":
    main()
