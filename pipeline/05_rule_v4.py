"""Step 5: version 4 against version 3 on the rule's year and the test window.

The rule is version 3's, written before that run and stated in the README: a
change stays only if it beats its reference on issue days 2024-07-01 to
2025-06-30 with the paired 95 % interval clear of zero. That year lies before
the test window. Both versions are refitted here from the same feature table,
month by month, so the comparison can be rerun. The autumn sits inside the test
window and is shown because the change was found there. It is shown twice:
with monthly folds, and retrained every morning as the live job does. The whole
run takes about 20 minutes.

With ``--seeds`` the monthly part is rerun under other LightGBM seeds instead,
for ``results/rule_v4_seeds.csv``. The bootstrap resamples days only, so this
is the one place the model's own randomness shows in the verdict.
"""

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from prognos.baselines import TEST_START
from prognos.features import FEATURES_PATH_V3
from prognos.model import (
    PARAMS,
    add_derived,
    feature_columns,
    fit,
    paired_skill,
    rolling_backtest,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
RULE_START = date(2024, 7, 1)
AUTUMN_START = date(2026, 9, 1)
TARGET = "price"
KEYS = ["issue_day", "target_utc"]
PERIODS = {
    "rule year": (RULE_START, TEST_START),
    "test window": (TEST_START, date.max),
    "autumn": (AUTUMN_START, date.max),
}


def monthly_runs(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Both versions with monthly folds from the start of the rule's year."""
    return {
        "v3": rolling_backtest(frame, TARGET, RULE_START),
        "v4": rolling_backtest(frame, TARGET, RULE_START, refit=True),
    }


def daily_runs(frame: pd.DataFrame, first: date) -> dict[str, pd.DataFrame]:
    """Both versions retrained every morning from ``first``, as the live job does."""
    data = add_derived(frame).dropna(subset=[TARGET])
    features = feature_columns(data)
    parts: dict[str, list[pd.DataFrame]] = {"v3": [], "v4": []}
    for day in sorted(d for d in data["issue_day"].unique() if d >= first):
        train = data[data["issue_day"] < day]
        test = data[data["issue_day"] == day]
        for name, refit in (("v3", False), ("v4", True)):
            fitted = fit(train, features, TARGET, refit)
            parts[name].append(
                pd.concat([test[KEYS + [TARGET]], fitted.predict(test)], axis=1)
            )
    return {name: pd.concat(runs, ignore_index=True) for name, runs in parts.items()}


def paired(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Errors and interval hits of both versions, one row per target hour."""
    parts = []
    for name, run in runs.items():
        parts.append(
            run[KEYS + [TARGET]].assign(
                **{
                    f"pred_{name}": run["pred"],
                    f"ae_{name}": (run["pred"] - run[TARGET]).abs(),
                    f"covered_{name}": run[TARGET].between(run["q10"], run["q90"]),
                }
            )
        )
    return parts[0].merge(parts[1].drop(columns=TARGET), on=KEYS)


def period_row(both: pd.DataFrame, name: str, first: date, end: date) -> dict:
    """Version 4's gain over version 3 on one period, positive when 4 is better."""
    part = both[(both["issue_day"] >= first) & (both["issue_day"] < end)]
    daily = part.groupby("issue_day")[["ae_v3", "ae_v4"]].mean()
    gain, low, high = paired_skill(daily["ae_v4"], daily["ae_v3"])
    return {
        "period": name,
        "days": int(len(daily)),
        "mae_v3": float(daily["ae_v3"].mean()),
        "mae_v4": float(daily["ae_v4"].mean()),
        "gain_percent": 100 * gain,
        "gain_ci_low": 100 * low,
        "gain_ci_high": 100 * high,
        "bias_v3": float((part["pred_v3"] - part[TARGET]).mean()),
        "bias_v4": float((part["pred_v4"] - part[TARGET]).mean()),
        "coverage_v3": float(part["covered_v3"].mean()),
        "coverage_v4": float(part["covered_v4"].mean()),
    }


def seed_table(frame: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    """The rule year and the test window under each seed in turn."""
    rows = []
    for seed in seeds:
        PARAMS["seed"] = seed
        both = paired(monthly_runs(frame))
        for name in ("rule year", "test window"):
            rows.append({"seed": seed, **period_row(both, name, *PERIODS[name])})
        print(f"seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="rerun the monthly part with these seeds"
    )
    args = parser.parse_args()
    frame = pd.read_parquet(FEATURES_PATH_V3)
    pd.set_option("display.width", 200)
    if args.seeds:
        table = seed_table(frame, args.seeds)
        table.to_csv(RESULTS / "rule_v4_seeds.csv", index=False)
        print(table.round(3).to_string(index=False))
        return
    monthly = paired(monthly_runs(frame))
    rows = [period_row(monthly, name, *span) for name, span in PERIODS.items()]
    daily = paired(daily_runs(frame, AUTUMN_START))
    rows.append(period_row(daily, "autumn, retrained daily", AUTUMN_START, date.max))
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "rule_v4.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
