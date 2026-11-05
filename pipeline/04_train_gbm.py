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
from prognos.features import FEATURES_PATH, FEATURES_PATH_V2, FEATURES_PATH_V3
from prognos.model import (
    monthly_table,
    paired_skill,
    rolling_backtest,
    score_predictions,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
TABLES = {
    1: FEATURES_PATH,
    2: FEATURES_PATH_V2,
    3: FEATURES_PATH_V3,
    4: FEATURES_PATH_V3,
}


def suffix(version: int) -> str:
    return "" if version == 1 else f"_v{version}"


def predictions_path(version: int) -> Path:
    return FEATURES_PATH.parent / f"predictions_price{suffix(version)}.parquet"


def compare(
    before: pd.DataFrame, after: pd.DataFrame, target: str, old: str, new: str
) -> pd.DataFrame:
    """Two versions on identical days, paired bootstrap on the gap."""
    keys = ["issue_day", "target_utc"]
    both = before[keys + [target, "pred"]].merge(
        after[keys + ["pred"]], on=keys, suffixes=("_old", "_new")
    )
    both["ae_old"] = (both["pred_old"] - both[target]).abs()
    both["ae_new"] = (both["pred_new"] - both[target]).abs()
    daily = both.groupby("issue_day")[["ae_old", "ae_new"]].mean()
    skill, lo, hi = paired_skill(daily["ae_new"], daily["ae_old"])
    return pd.DataFrame(
        [
            {
                "days": int(len(daily)),
                f"mae_{old}": float(daily["ae_old"].mean()),
                f"mae_{new}": float(daily["ae_new"].mean()),
                f"skill_{new}_vs_{old}": skill,
                "skill_ci_low": lo,
                "skill_ci_high": hi,
                f"days_{new}_better": int((daily["ae_new"] < daily["ae_old"]).sum()),
            }
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="price", choices=["price"])
    parser.add_argument("--version", type=int, choices=[1, 2, 3, 4], default=1)
    args = parser.parse_args()
    version = args.version
    frame = pd.read_parquet(TABLES[version])
    predictions = rolling_backtest(frame, args.target, TEST_START, refit=version >= 4)
    predictions.to_parquet(predictions_path(version), index=False)

    scores = score_predictions(predictions, frame, args.target)
    scores.insert(0, "model", f"lgbm_l1_fixed{suffix(version)}")
    monthly = monthly_table(predictions, args.target)
    RESULTS.mkdir(exist_ok=True)
    scores.to_csv(RESULTS / f"backtest{suffix(version)}.csv", index=False)
    monthly.to_csv(RESULTS / f"backtest_monthly{suffix(version)}.csv", index=False)
    pd.set_option("display.width", 200)
    print(scores.round(3).to_string(index=False))
    print()
    print(monthly.round(2).to_string(index=False))
    previous = predictions_path(version - 1) if version > 1 else None
    if previous is not None and previous.exists():
        comparison = compare(
            pd.read_parquet(previous),
            predictions,
            args.target,
            f"v{version - 1}",
            f"v{version}",
        )
        name = (
            "backtest_compare.csv"
            if version == 2
            else f"backtest_compare_v{version}.csv"
        )
        comparison.to_csv(RESULTS / name, index=False)
        print()
        print(comparison.round(3).to_string(index=False))
    print(f"wrote {RESULTS / f'backtest{suffix(version)}.csv'}")


if __name__ == "__main__":
    main()
