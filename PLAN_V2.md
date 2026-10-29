# Version 2: forecast inputs

Version 1 is a lag-and-calendar model. It knows the price curve of the last
week and the calendar, and nothing about tomorrow's weather. Version 2 adds
the inputs a desk looks at, each with an availability rule the leakage test
can enforce, and is cut as a dated commit so the scorecard can be read in two
eras. Version 1 keeps issuing until the cut; nothing on the record changes.

## Sources verified 2026-10-29

| Source | What | Archive | Availability rule |
|---|---|---|---|
| Open-Meteo single runs, ECMWF IFS HRES 9 km | hourly temperature 2 m, wind 10 m and 100 m, wind direction 100 m, precipitation, snowfall, cloud cover, shortwave radiation, at six SE4 points | 00 and 12 UTC runs from 2024-03-14; 06 and 18 UTC only from 2025 | the 12:00 UTC run of day D-1, treated as public 7 hours after initialisation, 19:00 UTC on D-1 |
| ENTSO-E A44 | day-ahead prices for DK2, SE3, DE-LU, hourly or 15-minute | 2022 onward | 13:00 local on D-1 for delivery day D, the same rule as SE4 |
| ENTSO-E A72 | weekly reservoir filling, Sweden and Norway, MWh | 2015 onward | 7 days after the week ends |
| ENTSO-E A69 | day-ahead wind (B19) and solar (B16) generation forecast for SE4, 15-minute | years | unknown before issue time, see below |
| ENTSO-E A65 | day-ahead total load forecast for SE4, 15-minute | years | unknown before issue time, see below |

Why the 12 UTC run of the day before, and not the 00 UTC run of the issue
day: the issue job runs at 07:20 UTC and the archive holds 00 and 12 UTC runs
for the whole history. The 12 UTC run is on Open-Meteo by about 19:00 UTC, so
it is public twelve hours before the job starts, and every row in the history
uses the same lead time, 35 to 59 hours to the target hour. Shorter lead
would help the forecast; a lead the backtest cannot reproduce would not be
a forecast.

Why the ENTSO-E generation and load forecasts are fetched but not used: the
regulation requires them by 18:00 on the day before delivery, which for
delivery day D+1 is after our gate closure. Svenska kraftnät may publish
earlier in practice, and on 2026-10-29 at 13:00 UTC the forecast for D+1 was
on the platform and the one for D+2 was not. Whether it is there at 07:20 UTC
is the question. The fetcher records the time each document was first seen,
so after a few weeks of live fetches the rule is a measurement, not a guess.
Until then these columns are not joined into the feature table.

Open-Meteo data is CC BY 4.0 for non-commercial use, 10 000 calls a day, no
key. The site and README carry the attribution line.

Points (latitude, longitude): Malmö 55.60 13.00; Lillgrund offshore 55.52
12.78; Kriegers Flak offshore 55.05 13.05; Karlshamn 56.17 14.86; Kalmar
56.66 16.36; Ljungby inland 56.83 13.94. Two offshore points carry the wind
that sets DK2 and SE4 together, three coastal towns carry the onshore wind
and the load, one inland point carries the temperature the heating load
follows.

## Features added

Per target hour of D+1, from the 12 UTC run of D-1, for each of the six
points: the eight weather variables. Across points: mean and maximum wind
100 m, mean temperature, mean radiation. Per delivery day: mean wind 100 m
and mean temperature over the 24 hours, so a row knows whether the day is
windy as a whole.

Neighbour prices: the same hour on day D for DK2, SE3 and DE-LU, and the
spread of each to SE4's own lag-1 price.

Reservoirs: the latest public weekly filling for Sweden and for Norway, and
its difference from the mean of the same week number over the archive. The
second one is the drought signal: a reservoir at 60 % in May and at 60 % in
October are opposite situations.

Everything existing stays. The feature table starts at the first issue day
with weather, 2024-03-15; rows before it are kept for the baselines and the
version 1 backtest and dropped from version 2 training.

## Model

Unchanged: LightGBM, L1 objective, 800 rounds, the same fixed
hyperparameters, split conformal interval on the last 90 training days.
Changing the inputs and the model at once would leave no way to say which one
moved the number.

## Backtest

Same rolling monthly retrain, same test window from 2025-07-01, same days.
The report is version 1 against version 2 on identical days, with the paired
bootstrap interval on the difference. Training for the first fold is
2024-03-15 to 2025-06-30, 473 issue days, above the 455 the model requires.

## The cut

- Forecast files carry `"model": "lgbm_l1_conformal_v2"` and the list of
  feature groups. Scorecard files carry the model name. The summary and the
  page report per model, so the version 1 era and the version 2 era are two
  rows, never one average.
- The daily job fetches the new sources every morning. ENTSO-E needs the
  token as a repository secret, `ENTSOE_TOKEN`.
- The small raw caches (weather runs, ENTSO-E prices and reservoirs, about
  10 MB) are committed, so a runner whose cache was lost refetches only the
  current month. eSett and the price mirror stay uncommitted as before.
- Rehearsed in a fresh clone before the merge, like every workflow change.

## Reporting added with version 2, era-neutral

These change what is reported, not what is forecast, so they go in before
the cut and apply to both eras:

- Tomorrow's forecast on the page while the auction is open, with the five
  largest LightGBM contributions over the day, also stored in the forecast
  file.
- Tail metrics per scored day: peak and trough hour within one hour of the
  truth, hours below zero called, and a toy battery's earnings on the
  forecast, on persistence and with perfect foresight.
- A pre-registered reading of the first 30 days, in the README.

## Not in version 2

- 15-minute targets. The day-ahead market has run on 15-minute intervals
  since 2025-10-01 and every source is 15-minute capable; 13 months of
  history is too little to train on. Version 3.
- Gas prices. No keyless daily source worth trusting.
- Outages (ENTSO-E A77, A78, A80). Useful and messy; after the forecast
  publication question is settled.
