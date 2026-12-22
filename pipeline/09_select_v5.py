"""Step 9: try each version 5 candidate on the rule's year before the shadow.

Issue days 2024-07-01 to 2025-06-30 lie before the test window and before any
forward day the shadow will be judged on. Every setting a candidate leaves open
is picked here, once, by the lowest MAE, and written into ``prognos.shadow``.

The gate: a candidate enters the shadow only if its MAE on this year is lower
than version 4's on the same folds. The interval is reported and does not
decide. Written on 2026-12-18, after the first two candidates had failed it and
before the third was run. The forward days then decide whether a candidate
replaces version 4.

- ``median_mad``: the normalisation window, 28, 56 or 91 days. Monthly folds,
  as in step 5. Writes ``results/select_v5_window.csv``.
- ``window_average``: version 4 averaged with models trained on the newest 112
  days, or on the newest 56 and 112. Weekly folds, since a short window goes
  stale within a month; version 4 is refitted on the same days. Writes
  ``results/select_v5_average.csv``.
- ``wide_weather``: version 4's features plus the same weather run at eight
  points in SE3, west Jutland and Germany. Monthly folds, as in step 5. Writes
  ``results/select_v5_weather.csv``. Needs ``01_fetch.py --only
  openmeteo_ifs_wide`` first.
- ``gas_carbon``: the wide-weather candidate plus the newest German gas price
  (Trading Hub Europe's VTP daily average) and EU allowance auction price (EEX)
  public at each issue time. Monthly folds. Its gate, written on 2026-12-21
  before any run with these prices: its MAE must be lower than both version
  4's and the wide-weather candidate's on the same folds, so that it cannot
  pass on the weather's gain alone. Writes ``results/select_v5_fuel.csv``,
  which holds errors only; the prices are used with their owners' permission
  and never written out. Needs ``01_fetch.py --only the_gas eex_eua`` first.
- ``weather_change``: the wide-weather candidate plus the change in the weather
  from the issue day to the target day and the issue day's last four prices.
  Monthly folds. Its gate, written on 2026-12-22 before the candidate was run on
  this year, is the one above: its MAE must be lower than both version 4's and
  the wide-weather candidate's on the same folds. It is run once, as one set of
  columns, and it is the last candidate to use this year. Writes
  ``results/select_v5_change.csv``.
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from prognos.baselines import TEST_START
from prognos.config import load_sources
from prognos.features import FEATURES_PATH_V3, leakage_violations
from prognos.fetch import load_source
from prognos.model import paired_skill, rolling_backtest
from prognos.shadow import (
    EUA_SOURCE,
    GAS_SOURCE,
    TARGET,
    WIDE_SOURCE,
    WINDOWS,
    add_fuel,
    add_late_prices,
    add_weather_change,
    add_wide_weather,
    averaged_backtest,
    rolling_backtest_normalised,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
RULE_START = pd.Timestamp("2024-07-01").date()
LIVE_SOURCE = "openmeteo_ifs"


def daily_mae(run: pd.DataFrame, column: str = "pred") -> pd.Series:
    return (run[column] - run[TARGET]).abs().groupby(run["issue_day"]).mean()


def row(name: str, run: pd.DataFrame, column: str, reference: pd.Series) -> dict:
    """MAE, mean error and the paired gain over ``reference``, positive when better."""
    daily = daily_mae(run, column).reindex(reference.index)
    gain, low, high = paired_skill(daily, reference)
    return {
        "model": name,
        "days": int(daily.notna().sum()),
        "mae": float(daily.mean()),
        "bias": float((run[column] - run[TARGET]).mean()),
        "gain_percent": 100 * gain,
        "gain_ci_low": 100 * low,
        "gain_ci_high": 100 * high,
    }


def median_mad(frame: pd.DataFrame) -> pd.DataFrame:
    v4 = rolling_backtest(frame, TARGET, RULE_START, refit=True)
    v4 = v4[v4["issue_day"] >= RULE_START]
    reference = daily_mae(v4)
    rows = [row("version 4", v4, "pred", reference)]
    for window in WINDOWS:
        run = rolling_backtest_normalised(frame, RULE_START, TEST_START, window)
        rows.append(row(f"median/MAD {window} days", run, "pred", reference))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def window_average(frame: pd.DataFrame) -> pd.DataFrame:
    run = averaged_backtest(frame, RULE_START, TEST_START)
    reference = daily_mae(run, "pred_v4")
    rows = [row("version 4, weekly refit", run, "pred_v4", reference)]
    for column in [c for c in run.columns if c.startswith("pred_avg_")]:
        windows = column.removeprefix("pred_avg_").replace("_", " and ")
        rows.append(row(f"average with {windows} days", run, column, reference))
    return pd.DataFrame(rows)


def wide_weather(frame: pd.DataFrame) -> pd.DataFrame:
    v4 = rolling_backtest(frame, TARGET, RULE_START, refit=True)
    reference = daily_mae(v4)
    wide = add_wide_weather(frame, load_source(WIDE_SOURCE), load_sources())
    run = rolling_backtest(wide, TARGET, RULE_START, refit=True)
    rows = [
        row("version 4", v4, "pred", reference),
        row("version 4 with the wide weather", run, "pred", reference),
    ]
    return pd.DataFrame(rows)


def against_wide(
    frame: pd.DataFrame, name: str, extend: Callable[[pd.DataFrame], pd.DataFrame]
) -> pd.DataFrame:
    """Version 4, the wide weather and what ``extend`` adds to it, on the same folds."""
    v4 = rolling_backtest(frame, TARGET, RULE_START, refit=True)
    reference = daily_mae(v4)
    wide = add_wide_weather(frame, load_source(WIDE_SOURCE), load_sources())
    wide_run = rolling_backtest(wide, TARGET, RULE_START, refit=True)
    run = rolling_backtest(extend(wide), TARGET, RULE_START, refit=True)
    rows = [
        row("version 4", v4, "pred", reference),
        row("version 4 with the wide weather", wide_run, "pred", reference),
        row(name, run, "pred", reference),
        row("gain over the wide weather", run, "pred", daily_mae(wide_run)),
    ]
    return pd.DataFrame(rows)


def gas_carbon(frame: pd.DataFrame) -> pd.DataFrame:
    fuel = {name: load_source(name) for name in (GAS_SOURCE, EUA_SOURCE)}
    return against_wide(
        frame,
        "wide weather with gas and carbon",
        lambda wide: add_fuel(wide, fuel, load_sources()),
    )


def weather_change(frame: pd.DataFrame) -> pd.DataFrame:
    sources = load_sources()
    weather = {name: load_source(name) for name in (LIVE_SOURCE, WIDE_SOURCE)}

    def extend(wide: pd.DataFrame) -> pd.DataFrame:
        out = add_late_prices(add_weather_change(wide, weather, sources))
        late = leakage_violations(out)
        if not late.empty:
            raise RuntimeError(f"features public after issue time:\n{late.head()}")
        return out

    return against_wide(frame, "wide weather with change and late prices", extend)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        choices=[
            "median_mad",
            "window_average",
            "wide_weather",
            "gas_carbon",
            "weather_change",
        ],
        required=True,
    )
    args = parser.parse_args()
    frame = pd.read_parquet(FEATURES_PATH_V3)
    frame = frame[frame["issue_day"] < TEST_START]
    if args.candidate == "median_mad":
        table, name = median_mad(frame), "select_v5_window.csv"
    elif args.candidate == "window_average":
        table, name = window_average(frame), "select_v5_average.csv"
    elif args.candidate == "wide_weather":
        table, name = wide_weather(frame), "select_v5_weather.csv"
    elif args.candidate == "gas_carbon":
        table, name = gas_carbon(frame), "select_v5_fuel.csv"
    else:
        table, name = weather_change(frame), "select_v5_change.csv"
    table.to_csv(RESULTS / name, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
