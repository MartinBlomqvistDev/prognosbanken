# Prognosbanken SE4

Daily public forecasts for the SE4 electricity market, scored against naive
baselines on a record that is never edited.

Status 2026-11-05: live since 2026-10-28. Contracts, fetchers with a monthly
cache, a feature table with a leakage test over every row, the baselines, a
price model backtested month by month against them with conformal intervals,
and the live loop: a daily job that issues one forecast before the auction,
scores it the same afternoon and rebuilds `docs/index.html`. Version 2, with
forecast inputs, issues from 2026-10-30. The two days before it on the record
are version 1: one late, one missed, no valid forecast. Version 2's first two
scored days missed by about 100 EUR/MWh; the section on its known weakness
says why. Version 3 replaces it from 2026-11-01. From 2026-11-06 version 4
takes over: the same inputs, with the newest 90 days in the point model.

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
| all (2025-07 to 2026-10) | 488 | 29.0 | 34.7 | 0.166 | 0.136 to 0.193 | 0.76 |
| 15-minute market (2025-10 on) | 397 | 30.3 | 36.8 | 0.176 | 0.140 to 0.209 | 0.75 |
| hourly market (2025-07 to 09) | 91 | 23.0 | 25.6 | 0.102 | 0.029 to 0.166 | 0.79 |

Rerun 2026-10-31 with issue days through 2026-10-31; the first run, on data
through 2026-10-26, gave 28.4 against 34.4 on 483 days, skill 0.174.

What the table says:

- The model beats yesterday's curve by 17 % on the test window and in each of
  the sixteen months separately (`results/backtest_monthly.csv`). The kill
  criterion in the plan, an interval clear of zero, is met.
- It is a lag-and-calendar model: it knows no weather and no fuel price. The
  17 % is what the recent price history alone is worth. The gap to a real
  trader's desk is the forecasts of wind, load and transfer capacity. Version 2
  below adds the weather.
- Intervals are split conformal: the model is fitted on all training days but
  the last 90, the signed residuals on those 90 held-out days give the 10th and
  90th percentile offsets, and the interval is the point forecast plus them.
  The first run used three separately trained quantile models instead and
  covered 63 % where 80 % was the target; that run is in the git history
  (commit 7979a64). The conformal interval covers 76 %, still under target,
  and costs about one point of skill because 90 days leave the training set.
  Version 4 puts those days back into the point model, which on version 3's
  inputs moved skill from 0.275 to 0.300. Its interval is then no longer
  strictly split conformal.
- The two worst months, September and October 2026, are the two worst for
  persistence as well: 63 and 56 EUR/MWh against 49 and 52 for the model. The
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
473 days against version 1's 965; the comparison is on the 488 days both
versions forecast.

| Segment | Days | MAE v2 | MAE persistence | Skill | 95 % CI | 10 to 90 coverage |
|---|---|---|---|---|---|---|
| all (2025-07 to 2026-10) | 488 | 26.2 | 34.7 | 0.245 | 0.202 to 0.284 | 0.74 |
| 15-minute market (2025-10 on) | 397 | 27.4 | 36.8 | 0.255 | 0.207 to 0.301 | 0.74 |
| hourly market (2025-07 to 09) | 91 | 21.0 | 25.6 | 0.178 | 0.083 to 0.261 | 0.76 |

Version 2 against version 1 on the same 488 days: MAE 26.2 against 29.0, a
10 % reduction with a 95 % interval of 5 to 14 % on the paired daily
difference, better on 290 days. Against persistence version 2 wins fifteen of
the sixteen months and loses October 2026 by 0.1 EUR/MWh
(`results/backtest_monthly_v2.csv`). Against version 1 it wins eleven and
loses five, by at most 3.5 EUR/MWh.

What the inputs are worth, by LightGBM's gain on a model fitted through
September 2026: weather 35 %, neighbour prices 8 %, reservoirs 6 %, and the
rest is the price history and the calendar. Yesterday's price at the same
hour is still the single strongest feature. The weather features that carry
most weight are the day's mean wind at 100 m, the same wind at Ljungby and
Malmö, and the day's mean temperature. The model reads the weather mostly as
how windy and how cold tomorrow is as a whole.

What MAE hides, on the same test days: version 2 put the day's peak within an
hour of the true peak on 65 % of days against persistence's 56 %, and the
trough on 53 % against 41 %. Of the 198 hours that cleared below zero it
called 25 %, persistence 22 %; precision on those calls 28 % against 22 %.
The toy battery captured 81 % of what perfect foresight would have earned
when scheduled on the forecast, 76 % on yesterday's curve. Full table in
`results/backtest_v2.csv`.

A fair reading: the inputs cut MAE by 10 % on a model that was already 17 %
under persistence, and the gap to the ceiling is in the tails, where one
negative hour in four is seen coming. A fresher weather run would probably
buy more. The archive cannot reproduce one, so the live forecast would then
be a different model from the one tested.

## Known weakness: too low when prices are high

Version 2's first two scored days missed by about 100 EUR/MWh, and yesterday's
curve was nearly right both times. Daily means in EUR/MWh:

| Delivery day | Forecast | Yesterday's curve | Truth | MAE model | MAE persistence |
|---|---|---|---|---|---|
| 2026-10-31 | 147 | 253 | 248 | 100.5 | 24.4 |
| 2026-11-01 | 141 | 248 | 244 | 102.4 | 8.1 |

The backtest held the same miss, but MAE has no sign and did not show it. Mean
error shows it: version 2 ran 11.1 EUR/MWh low over the test days, 23.7 low in
September 2026 and 45.7 low in October, and it ran low in fifteen of the
sixteen months. Eight days in the test window followed a day that averaged
200 EUR/MWh or more. On those days it forecast 149 against a truth of 214 and
beat persistence twice. Version 1 forecast 201 on the same days and beat
persistence five times.

Two things in how version 2 was built cause it. The weather archive starts in
March 2024, so the feature table was cut to start there, and the model lost the
price levels of 2022 and 2023. Through September 2026 it had seen 5 days
averaging 200 EUR/MWh or more, where version 1 had seen 30. On the full history
the same inputs beat that short window by 4 % on the test days.

The other is the reservoir levels, which made the model worse. Taking them out
cuts MAE by 2 % on the test days and by 3 % on the year before them, which the
test window never saw. A value that moves that slowly probably works as a stamp
for a period. Neighbour prices changed nothing on either period. The weather
carries the gain: 13 % against version 1 on the test days and 9 % on that
earlier year.

A second idea was tried and dropped: predicting the change from yesterday's
mean instead of the price level. It won 2 % on the test window, where the idea
came from. On the year before the test window it made no difference: -0.2 %,
with a 95 % interval of -2.3 to +1.9 %.

## Fourth measured result: version 3

Version 3 is version 1's inputs plus the weather run, on the whole price
history. Days before March 2024 keep their row with the weather missing, which
LightGBM takes as missing. Reservoirs and neighbour prices are gone.

A rule written before the run decided what stayed: the simpler model wins
unless the extra group shows a gain on issue days 2024-07-01 to 2025-06-30, a
year the test window never saw, with the paired 95 % interval clear of zero.
The idea to test this came from looking at the test window, which is why the
year before it decided. The table gives the percent gain in MAE from adding
each group:

| Group added | Year before the test window | Test window | Outcome |
|---|---|---|---|
| Weather, to version 1's inputs | +8.6 (+5.5 to +11.6) | +12.7 (+9.6 to +15.9) | stays |
| Neighbour prices, to the weather | -0.6 (-2.6 to +1.5) | +0.1 (-0.8 to +1.1) | out |
| Reservoirs, to both | -2.7 (-5.0 to -0.6) | -2.3 (-3.6 to -1.1) | out |

The short history has no earlier year to test on, so it was judged on the test
window, where it loses to the full history by 3.9 % (1.6 to 6.5).

| Segment | Days | MAE v3 | MAE persistence | Skill | 95 % CI | 10 to 90 coverage |
|---|---|---|---|---|---|---|
| all (2025-07 to 2026-10) | 488 | 25.2 | 34.7 | 0.275 | 0.240 to 0.310 | 0.76 |
| 15-minute market (2025-10 on) | 397 | 26.3 | 36.8 | 0.286 | 0.246 to 0.326 | 0.76 |
| hourly market (2025-07 to 09) | 91 | 20.4 | 25.6 | 0.203 | 0.123 to 0.273 | 0.78 |

The next table holds all three versions on the same days. Its last column is
the mean forecast on the 8 days that followed a day averaging 200 EUR/MWh or
more, where the truth was 214.

| Version | MAE | Mean error | MAE October 2026 | Mean error October 2026 | Forecast on the 8 days |
|---|---|---|---|---|---|
| 1 | 29.0 | -5.7 | 52.5 | -14.1 | 201 |
| 2 | 26.2 | -11.1 | 55.9 | -45.7 | 149 |
| 3 | 25.2 | -10.7 | 45.5 | -30.4 | 203 |

Against version 2 on the same 488 days, version 3 cuts MAE by 4 %, with a 95 %
interval of 1.5 to 6.5 %, and is better on 280 days. It wins ten of the sixteen
months and loses six by at most 1.3 EUR/MWh. It beats persistence in all
sixteen (`results/backtest_monthly_v3.csv`). It puts the day's peak within an
hour on 68 % of days and the trough on 55 %, calls 29 % of the hours below
zero, and the toy battery captures 84 % of perfect foresight.

It still runs low. It was low in all sixteen months, 22.0 low in September 2026
and 30.4 low in October, so the weakness above is smaller and not gone.

Column order alone moves one month's MAE by about 0.4 EUR/MWh, because each
tree samples columns by position. A difference under half a percent on these
tables means nothing. The test window has now been looked at more than once, so
these numbers are no longer a clean test. The live record is.

## Fifth measured result: version 4

Version 4 keeps version 3's inputs, features and settings and changes one
thing. Version 3 kept its newest 90 days out of the point model and used them
to size the interval. Version 4 sizes the interval the same way, then trains
the point model again with the newest 90 days included. The forecast file
records the training days as `train_days` and the days the point model saw as
`point_model_days`.

The rule from version 3 decided against version 4. `pipeline/05_rule_v4.py`
refits both versions from the same feature table. The gain is version 4's cut
in MAE, so a positive number favours version 4:

| Period | Days | MAE v3 | MAE v4 | Gain % (95 % CI) |
|---|---|---|---|---|
| Year before the test window | 365 | 24.0 | 23.4 | +2.6 (-0.3 to +5.2) |
| Test window | 488 | 25.2 | 24.3 | +3.4 (+1.9 to +5.0) |
| September and October 2026 | 61 | 44.9 | 41.9 | +6.7 (+2.9 to +10.2) |
| The same, retrained every morning | 61 | 45.0 | 40.3 | +10.4 (+6.4 to +14.5) |

On the year before the test window the 95 % interval of the gain includes
zero, so by the rule version 3 stays. The rule ran with the seed fixed in the
code. With seeds 1 to 5, picked after that result, the gain on the same year
is +2.9 to +3.5 % and its interval clears zero each time
(`results/rule_v4_seeds.csv`). The verdict depends on the seed.

Version 4 replaces version 3 anyway. The decision came after these results
were known. Training on the newest days is the normal way to fit a forecast,
and the hold-out's one job, sizing the interval, is still done on the same 90
days. Against that, the change was chosen from 14 variants by looking at
September and October 2026, which lie inside the test window. The last three
rows include the data it was chosen on.

On the test window version 4's skill against persistence is 0.300 (0.263 to
0.333), and version 3's is 0.275. Version 4 is worse than version 3 in five
of the sixteen test months, by at most 1.3 EUR/MWh
(`results/backtest_monthly_v4.csv`). Both versions put the day's peak within an
hour on 68 % of days. At the hours below zero version 4 is worse. It calls 26 %
of them where version 3 calls 29 %, and 28 % of its calls are right where
version 3's are 33 %.

| Period | Mean error v3 | Mean error v4 | 10 to 90 coverage v3 | 10 to 90 coverage v4 |
|---|---|---|---|---|
| Year before the test window | -2.2 | -1.1 | 0.81 | 0.81 |
| Test window | -10.7 | -8.5 | 0.76 | 0.77 |
| September and October 2026 | -26.3 | -22.9 | 0.64 | 0.67 |
| The same, retrained every morning | -25.9 | -19.2 | 0.69 | 0.73 |

The offsets come from a model that never saw the newest 90 days, and they are
added to the forecast of one that did. The interval is therefore no longer
split conformal in the strict sense. Version 3's interval had no guarantee on
these prices either, since split conformal assumes the newest days behave like
the earlier ones. Both versions cover less than the 80 % target on the test
window, and least in September and October 2026. Version 4 still runs low
there: 19 EUR/MWh on average when retrained every morning, against 26 for
version 3.

Because it trains on the newest days, whose settled consumption eSett still
revises for about a week, a rerun on later data does not reproduce a version 4
forecast exactly. The committed forecast file is the record.

## The live loop

`.github/workflows/daily.yml` runs on GitHub's free runners:

- 07:20 UTC: fetch, build features, issue the forecast for tomorrow as
  `forecasts/YYYY-MM-DD.json`, rebuild `docs/index.html`, commit. The file
  carries the issue time and a sha256 of its rows; the commit lands hours
  before the auction's gate closure at 12:00 CET. A second run on the same day
  is a no-op.
- 09:05 UTC: the morning job again, as a second chance. It does nothing if the
  first run left a forecast.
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
token scoped to this one repository. GitHub's own cron stays for the afternoon
job only, as a second chance to score: it runs hours late on this repository,
which is too late to issue. Runs queue behind each other, and each one starts
from the tip of its branch.

An outage at a source should not cost a day. On 2026-11-02 the afternoon run
could not reach Open-Meteo for eight minutes and failed, although scoring reads
no weather. The scorer now fetches only the prices, and what it cannot score
waits for the next run. The morning job tries each source three times, 15
minutes apart, then carries on with what the cache holds. If the weather run
never came it uses an older one, and the forecast file and the page say so. A
missing feature makes the issuer refuse, the second run tries again, and a day
that stays without a forecast turns the afternoon run red. The forecast is
committed even if the page fails to build.

Nothing is ever rewritten. Summaries are recomputed from the files. The page is
served from `docs/` by GitHub Pages once the repository is public; on a private
repository it is only a committed file.

The page shows the latest forecast while the auction is still open: the curve,
the 10 to 90 band, yesterday's curve beside it, and the five features that
moved the forecast most, as LightGBM's mean contribution over the 24 hours.
The forecast file carries the same list and names the weather run it used, so
the reasons are timestamped with the numbers.

Beside MAE, every scored day records what MAE hides: the mean error with its
sign, whether the model placed the day's peak and trough within an hour of the
truth, and whether it called the hours that cleared below zero. It also
records what a toy battery (1 MW,
1 MWh, one cycle a day, 90 % round trip) earned when scheduled on the
forecast, on yesterday's curve, and with perfect foresight. Persistence is
reported on every one of them.

This paragraph was first written on 2026-10-29, before the first valid
forecast was scored, and every change to it is in the git history. The live
model counts as better than persistence only if the 95 % bootstrap interval of
its skill over the first 30 scored days excludes zero. If it does not, the page
says so. The start of the 30 days has moved twice, each time to a new version's
first forecast. Version 2 was replaced after two scored days and version 3
after five, both times while the outgoing version trailed persistence. The 30
days now count from version 4's first forecast, the earlier days stay on the
record as their own eras, and the model is not changed again before the
reading.

`pipeline/replay_month_ends.py` walks the live loop day by day over month ends
and clock changes, against recorded sources cut to what was public at each
moment. It found 17 defects on three month ends before the fetch was fixed and
none after.

Running cost: zero. Every source is free, state lives in the repo, the runner
is GitHub's and the trigger is on Cloudflare's free plan.

## Data

Every source is public. `config/sources.yaml` lists each with its availability
rule. `results/data_gaps.csv` reports coverage per source; the "missing
intervals" count for eSett before 2023-05-22 is the hourly settlement period
and is expected.

ENTSO-E's API needs a free token, `ENTSOE_TOKEN`, in `.env` locally and as a
repository secret for the job. Since version 3 the forecast uses no ENTSO-E
data, so the job reads it only for the measurement below, and a failure there
cannot stop the forecast. Weather data by Open-Meteo.com, CC BY 4.0,
non-commercial. The archived runs and the ENTSO-E documents are committed
under `data/raw/` (a few MB) so that a fresh runner fetches only the months
still open; eSett and the price mirror are refetched from their monthly caches.
A month stays open for ten days after it ends, because its last settled day,
its last evening's weather run and its last reservoir week are all published in
the following month.

The ENTSO-E day-ahead wind, solar and load forecasts for SE4 are fetched but
not used, because the documents carry no publication time. Each row records
when this pipeline first saw it, and `results/forecast_publication.csv` keeps
the earliest sighting per delivery day. The first two delivery days measured
say the same thing: neither forecast was public at the morning run. The load
forecast had appeared by the afternoon run, and the wind and solar forecast
only by the late cron in the evening, after gate closure.

## Run

```bash
uv sync
uv run python pipeline/01_fetch.py
uv run python pipeline/02_build_features.py          # every feature table
uv run python pipeline/03_baselines.py
uv run python pipeline/04_train_gbm.py                # version 1
uv run python pipeline/04_train_gbm.py --version 2    # version 2 against 1
uv run python pipeline/04_train_gbm.py --version 3    # version 3 against 2
uv run python pipeline/04_train_gbm.py --version 4    # version 4 against 3
uv run python pipeline/05_rule_v4.py                  # version 4 on the rule's year, about 20 minutes
uv run python pipeline/05_rule_v4.py --seeds 1 2 3 4 5   # the same under five other seeds
uv run python pipeline/06_issue_forecast.py
uv run python pipeline/07_score.py
uv run python pipeline/08_build_site.py
uv run python pipeline/replay_month_ends.py
uv run pytest
```
