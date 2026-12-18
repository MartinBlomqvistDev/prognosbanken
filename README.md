# Prognosbanken SE4: the version 5 shadow

This branch holds the record of the version 5 candidates. `.github/workflows/shadow.yml` on `main` writes it after every daily run. None of it is the live forecast, which is in `forecasts/` on `main`. The rule that decides between a candidate and version 4 is in the README on `main`.

- `forecasts/<candidate>/`: one file per issue day, in the same form as the live forecasts.
- `scorecard/<candidate>/`: the candidate and version 4 on the same hours, one file per scored day.
- `verdict_<candidate>.json`: where the rule stands, rebuilt by every run.
- `load_forecast_seen.csv`: when the ENTSO-E load forecast for SE4 first appeared, per delivery day.
