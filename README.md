# Prognosbanken SE4

Daily public forecasts for the SE4 electricity market, scored against naive
baselines on a record that is never edited.

Status 2026-10-29: live since 2026-10-28. Contracts, fetchers with a monthly
cache, a feature table with a leakage test over every row, the baselines, a
price model backtested month by month against them with conformal intervals,
and the live loop: a daily job that issues one forecast before the auction,
scores it the same afternoon and rebuilds `docs/index.html`. Version 2, with
forecast inputs, is built and backtested below and waits for the first 30
live days of version 1 before it is switched on.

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

## Second measured result: the price model against the bar

Gradient boosting (LightGBM, L1 objective, 800 rounds, hyperparameters fixed in
`src/prognos/model.py` before the first run and never tuned on the test
window), with a split-conformal interval. Features: the lagged prices and settlement from the table above, the
calendar, and the shape of day D's curve (its mean, spread, and where the
target hour sits in it), all derived from columns the leakage test cleared.
Rolling monthly retrain: every test month is predicted by a model trained only
on issue days before that month began, asserted in code. Skill is 1 minus the
ratio of MAE to persistence, with a 95 % bootstrap interval on the paired
daily difference, so the same days enter both sides of every resample.

| Segment | Days | MAE model | MAE persistence | Skill | 95 % CI | 10 to 90 coverage |
|---|---|---|---|---|---|---|
| all (2025-07 to 2026-10) | 486 | 28.9 | 34.8 | 0.170 | 0.136 to 0.199 | 0.76 |
| 15-minute market (2025-10 on) | 395 | 30.3 | 36.9 | 0.181 | 0.149 to 0.212 | 0.75 |
| hourly market (2025-07 to 09) | 91 | 23.0 | 25.6 | 0.102 | 0.029 to 0.166 | 0.79 |

Rerun 2026-10-29 with issue days through 2026-10-29; the first run, on data
through 2026-10-26, gave 28.4 against 34.4 on 483 days, skill 0.174.

What the table says:

- The model beats yesterday's curve by 17 % on the test window and in each of
  the sixteen months separately (`results/backtest_monthly.csv`). The kill
  criterion in the plan, an interval clear of zero, is met.
- It is a lag-and-calendar model: it knows no weather and no fuel price. The
  18 % is what the recent price history alone is worth. The gap to a real
  trader's desk is the forecasts of wind, load and transfer capacity, which
  wait for the ENTSO-E token.
- Intervals are split conformal: the model is fitted on all training days but
  the last 90, the signed residuals on those 90 held-out days give the 10th and
  90th percentile offsets, and the interval is the point forecast plus them.
  The first run used three separately trained quantile models instead and
  covered 63 % where 80 % was the target; that run is in the git history
  (commit 7979a64). The conformal interval covers 76 %, still under target,
  and costs about one point of skill because 90 days leave the training set.
- The two worst months, September and October 2026, are the two worst for
  persistence as well: 63 and 59 EUR/MWh against 49 and 53 for the model. The
  model's error scales with the market's volatility rather than escaping it.

Predictions per hour are in `data/features/predictions_price.parquet` after a
run; scores in `results/backtest.csv`.

## Third measured result: what the forecast inputs buy

Version 2 keeps the model and adds three inputs, each with its own
availability stamp (`PLAN_V2.md` has the sources and the reasons):

- The ECMWF IFS run of 12 UTC on the day before issue, from Open-Meteo's
  archive of past runs, at six points in and around SE4. Eight variables for
  every target hour: temperature, wind at 10 and 100 m, wind direction,
  precipitation, snowfall, cloud cover and radiation, plus means and maxima
  across points and over the day. The run is public by 19:00 UTC, twelve
  hours before the job. The archive holds it for every day since 2024-03-14,
  so backtest and live forecast see the same 34 to 58 hour lead.
- The day-ahead prices of DK2, SE3 and DE-LU for the issue day, published
  13:00 the day before like SE4's own, and their spread to SE4.
- The weekly reservoir filling of Sweden and Norway, public a week after the
  week ends, and its deviation from the same ISO week in earlier years.

The retrain, the hyperparameters and the test window are the same as in
version 1. The feature table starts 2024-03-15, so the first fold trains on
473 days against version 1's 965; the comparison is on the 486 days both
versions forecast.

| Segment | Days | MAE v2 | MAE persistence | Skill | 95 % CI | 10 to 90 coverage |
|---|---|---|---|---|---|---|
| all (2025-07 to 2026-10) | 486 | 25.9 | 34.8 | 0.257 | 0.217 to 0.293 | 0.74 |
| 15-minute market (2025-10 on) | 395 | 27.0 | 36.9 | 0.268 | 0.225 to 0.310 | 0.74 |
| hourly market (2025-07 to 09) | 91 | 20.8 | 25.6 | 0.185 | 0.091 to 0.267 | 0.76 |

Version 2 against version 1 on the same 486 days: MAE 25.9 against 28.9, a
10 % reduction with a 95 % interval of 7 to 14 % on the paired daily
difference, better on 294 days. Against persistence version 2 wins every one
of the sixteen months (`results/backtest_monthly_v2.csv`); against version 1
it wins twelve and loses four, by at most one EUR/MWh.

What the inputs are worth, by LightGBM's gain on a model fitted through
September 2026: weather 35 %, neighbour prices 8 %, reservoirs 6 %, and the
rest is the price history and the calendar. Yesterday's price at the same
hour is still the single strongest feature. The weather features that carry
most weight are the day's mean wind at 100 m, the same wind at Ljungby and
Malmö, and the day's mean temperature. The model reads the weather mostly as
how windy and how cold tomorrow is as a whole.

What MAE hides, on the same test days: version 2 put the day's peak within an
hour of the true peak on 67 % of days against persistence's 56 %, and the
trough on 52 % against 41 %. Of the 198 hours that cleared below zero it
called 25 %, persistence 22 %; precision on those calls 30 % against 22 %.
The toy battery captured 81 % of what perfect foresight would have earned
when scheduled on the forecast, 76 % on yesterday's curve. Full table in
`results/backtest_v2.csv`.

A fair reading: the inputs cut MAE by 10 % on a model that was already 17 %
under persistence, and the gap to the ceiling is in the tails, where one
negative hour in four is seen coming. A fresher weather run would probably
buy more. The archive cannot reproduce one, so the live forecast would then
be a different model from the one tested.

## The live loop

`.github/workflows/daily.yml` runs twice a day on GitHub's free runners:

- 07:20 UTC: fetch, build features, issue the forecast for tomorrow as
  `forecasts/YYYY-MM-DD.json`, commit it. The file carries the issue time and a
  sha256 of its rows; the commit lands hours before the auction's gate closure
  at 12:00 CET. A second run on the same day is a no-op.
- 13:45 UTC: fetch the auction result, write `scorecard/YYYY-MM-DD.json` for
  every forecast whose truth is complete, write a `no_forecast` row for any day
  the morning job did not run, rebuild `docs/index.html`, commit.

The clock is part of the rule. The issuer refuses to run at or after gate
closure, and a forecast file whose issue time is past it is scored with status
`late`: kept in the record, counted in nothing. That status exists because of
2026-10-28, the first live day, when GitHub's scheduler started the morning job
at 14:07 UTC, six and three quarter hours after its cron time and two hours
after the auction result was public. The forecast it issued is on the record
as late.

Since then the workflow is started on the minute by a Cloudflare Worker with a
cron trigger (`trigger/`), which calls the GitHub `workflow_dispatch` API with a
token scoped to this one repository. GitHub's own cron stays in the file as a
fallback; if it fires first the Worker's call is the no-op, and if it fires
late the issuer refuses.

Nothing is ever rewritten. Summaries are recomputed from the files. The page is
served from `docs/` by GitHub Pages once the repository is public; on a private
repository it is only a committed file.

The page shows tomorrow's forecast while the auction is still open: the curve,
the 10 to 90 band, yesterday's curve beside it, and the five features that
moved the forecast most, as LightGBM's mean contribution over the 24 hours.
The forecast file carries the same list, so the reasons are timestamped with
the numbers.

Beside MAE, every scored day records what MAE hides: whether the model placed
the day's peak and trough within an hour of the truth, and whether it called
the hours that cleared below zero. It also records what a toy battery (1 MW,
1 MWh, one cycle a day, 90 % round trip) earned when scheduled on the
forecast, on yesterday's curve, and with perfect foresight. Persistence is
reported on every one of them.

This paragraph is written before the first 30 days are in, so it cannot be
bent to the result afterwards. Version 1 counts as better than persistence
only if the 95 % bootstrap interval of its skill over the first 30 scored
days excludes zero. If it does not, the page says so, and the version 2 cut
is reported against persistence rather than against version 1.

Running cost: zero. Every source is keyless and free, state lives in the repo,
the runner is GitHub's and the trigger is on Cloudflare's free plan.

## Data

Every source is public. `config/sources.yaml` lists each with its availability
rule. `results/data_gaps.csv` reports coverage per source; the "missing
intervals" count for eSett before 2023-05-22 is the hourly settlement period
and is expected.

ENTSO-E's API needs a free token, `ENTSOE_TOKEN`, in `.env` locally and as a
repository secret for the job. Weather data by Open-Meteo.com, CC BY 4.0,
non-commercial. The archived runs and the ENTSO-E documents are committed
under `data/raw/` (a few MB) so that a fresh runner fetches only the current
month; eSett and the price mirror are refetched from their monthly caches.

The ENTSO-E day-ahead wind, solar and load forecasts for SE4 are fetched but
not used: the documents carry no publication time, and whether they are on
the platform before the morning job is unknown. Each row records when this
pipeline first saw it, and `results/forecast_publication.csv`, rewritten by
the job every morning, is the measurement that will settle it.

## Run

```bash
uv sync
uv run python pipeline/01_fetch.py
uv run python pipeline/02_build_features.py          # both feature tables
uv run python pipeline/03_baselines.py
uv run python pipeline/04_train_gbm.py                # version 1
uv run python pipeline/04_train_gbm.py --version 2    # version 2 and the comparison
uv run python pipeline/06_issue_forecast.py
uv run python pipeline/07_score.py
uv run python pipeline/08_build_site.py
uv run pytest
```
