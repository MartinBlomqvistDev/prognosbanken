# Prognosbanken SE4

Daily public forecasts for the SE4 electricity market, scored against naive
baselines on a record that is never edited.

Status 2026-10-26: steps 0 to 3 built. Contracts, fetchers with a monthly
cache, a feature table with a leakage test over every row, and the baselines.
No model has been trained and no forecast has been issued. The baselines below
are the table every later model is held to.

## The task

A forecast is issued at 10:00 local time on day D for every hour of day D+1.
At that moment the day-ahead price for D is public (published about 13:00 on
D-1), settled production and consumption are public up to a lag, and nothing
about D+1 is. Three targets:

| Target | Unit | Source |
|---|---|---|
| price | EUR/MWh, hourly mean of the day-ahead auction | elprisetjustnu.se mirror, 2022-11 onward |
| wind | MWh per hour, onshore plus offshore, settled | eSett `EXP16/Volumes`, 2021-11 onward |
| consumption | MWh per hour, settled | eSett `EXP15/Consumption`, 2021-11 onward |

## Leakage rule

Every feature column `x` has a sibling `avail_x`: the UTC time at which the
value became public under the rule in `config/sources.yaml`. Step 2 refuses to
write the feature table if any `avail_x` exceeds the row's issue time. The rule
caught two of its author's own shifts on the first run: a four-day settlement
lag that turns public one hour after the summer issue time, and a 24-hour UTC
shift that crosses a local day boundary on the 25-hour autumn day. Lags now
step back in local calendar days.

## First measured result: the baselines

Issue days 2022-11-09 to 2026-10-26, 1 448 days, 34 752 target hours. Test
window is issue days from 2025-07-01. The 15-minute day-ahead market begins
2025-10-01 and is reported as its own segment. MAE is the mean over issue days
of the day's mean absolute error, with a 95 % bootstrap interval over days.

| Window | Target | Baseline | Days | MAE | 95 % CI | Skill vs persistence |
|---|---|---|---|---|---|---|
| test | price | persistence (same hour, day D) | 483 | 34.4 | 32.4 to 36.4 | 0 |
| test | price | seasonal (same hour, D-6) | 483 | 42.7 | 40.2 to 45.2 | -0.24 |
| test | price | mean of five lagged days | 483 | 34.6 | 32.8 to 36.5 | 0.00 |
| test | wind | persistence (D-4) | 481 | 514 | 485 to 545 | 0 |
| test | wind | seasonal (D-6) | 481 | 532 | 502 to 561 | -0.03 |
| test | consumption | persistence (D-4) | 481 | 243 | 230 to 257 | 0 |
| test | consumption | seasonal (D-6) | 481 | 157 | 145 to 171 | 0.35 |

What the table says before any model exists:

- For price, the bar is yesterday's curve: 34 EUR/MWh MAE on the test window,
  36 on the 15-minute segment. The weekly seasonal baseline is worse by a
  margin clear of its interval, so weekday structure alone does not help.
- For consumption, the weekly baseline beats persistence by a third. A model
  that does not beat 157 MWh/h has learned less than the calendar.
- For wind, neither baseline knows anything: five-day-old wind is close to
  noise. This is the target where a weather forecast feature must carry the
  whole result, and the one where the backtest cannot yet be honest, because
  archived weather forecasts are not loaded (see the plan, open point 1).

Full table with RMSE and both windows: `results/baselines.csv`.

## Data

Every source is public and needs no key. `config/sources.yaml` lists each with
its availability rule. `results/data_gaps.csv` reports coverage per source;
the "missing intervals" count for eSett before 2023-05-22 is the hourly
settlement period and is expected.

## Run

```bash
uv sync
uv run python pipeline/01_fetch.py
uv run python pipeline/02_build_features.py
uv run python pipeline/03_baselines.py
uv run pytest
```
