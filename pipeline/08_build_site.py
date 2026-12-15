"""Step 8: render the scorecard as one static page with inline SVG.

No external dependencies, light and dark mode, a table under every chart, and
a section on what the page does not show. Reads only committed files:
``scorecard/*.json``, ``results/backtest.csv`` and ``results/baselines.csv``.
"""

import argparse
import html
import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from prognos.config import load_sources
from prognos.inputs import run_utc_for
from prognos.live import (
    FORECASTS_DIR,
    MODEL_NAMES,
    READING_DAYS,
    ROOT,
    gate_closure_utc,
    load_scorecard,
    reading,
    summary,
)

DOCS = ROOT / "docs"
RESULTS = ROOT / "results"
SOURCES = load_sources()
TZ = SOURCES.tz


def days(count: int) -> str:
    return f"{count} day" + ("" if count == 1 else "s")


VERSION_OF = {name: number for number, name in MODEL_NAMES.items()}
PLACES = {
    "malmo": "Malmö",
    "hanobukten": "Hanöbukten",
    "kriegers_flak": "Kriegers flak",
    "karlshamn": "Karlshamn",
    "kalmar": "Kalmar",
    "ljungby": "Ljungby",
}
WEATHER = {
    "t2m": "temperature",
    "ws100": "wind at 100 m",
    "ws10": "wind at 10 m",
    "wd100": "wind direction",
    "cloud": "cloud cover",
    "precip": "precipitation",
    "rad": "sunshine",
    "snow": "snowfall",
}
FEATURES = {
    "price_lag1d": "today's price at this hour",
    "price_mean_samehour": "this hour's average over five recent days",
    "d_mean": "today's average price",
    "d_min": "today's lowest price",
    "d_max": "today's highest price",
    "d_std": "how much today's price varies",
    "d_rel": "this hour against today's average",
    "d_rank": "this hour's rank within today",
    "lag1_minus_lag7": "this hour's change over the week",
    "weekday": "day of the week",
    "month": "month",
    "hour_local": "hour of the day",
    "is_holiday": "public holiday",
    "is_weekend_or_holiday": "weekend or holiday",
    "price_se3_lag1d": "today's SE3 price at this hour",
    "price_dk2_lag1d": "today's DK2 price at this hour",
    "price_de_lu_lag1d": "today's German price at this hour",
}


def feature_label(name: str) -> str:
    """A model input in words a reader without the code can follow."""
    if name in FEATURES:
        return FEATURES[name]
    for prefix, word in (
        ("price", "price"),
        ("wind", "wind power"),
        ("consumption", "consumption"),
    ):
        if name.startswith(f"{prefix}_lag") and name.endswith("d"):
            lag = name.removeprefix(f"{prefix}_lag").removesuffix("d")
            return f"{word} {lag} days ago at this hour"
    head, _, rest = name.partition("_")
    if head in WEATHER:
        if rest == "mean_day":
            return f"tomorrow's average {WEATHER[head]}"
        if rest == "mean":
            return f"{WEATHER[head]}, average of six places"
        if rest == "max":
            return f"{WEATHER[head]}, highest of six places"
        if rest in PLACES:
            return f"{WEATHER[head]} at {PLACES[rest]}"
    return name.replace("_", " ")


LABELS = {
    "model": "version",
    "first_issue_day": "first day",
    "last_issue_day": "last day",
    "days_scored": "days scored",
    "issue_day": "issued",
    "mae_model": "average error",
    "mae_persistence": "previous day's prices",
    "skill_vs_persistence": "skill",
    "skill_ci_low": "skill, 95 % low",
    "skill_ci_high": "skill, 95 % high",
    "coverage_10_90": "range held",
    "bias_model": "mean error",
    "truth_mean": "actual average price",
    "segment": "segment",
    "days": "days",
    "period": "period",
    "mae_v3": "average error v3",
    "mae_v4": "average error v4",
    "gain_percent": "improvement %",
    "gain_ci_low": "95 % low",
    "gain_ci_high": "95 % high",
    "bias_v3": "mean error v3",
    "bias_v4": "mean error v4",
    "coverage_v3": "range held v3",
    "coverage_v4": "range held v4",
}


def latest_forecast() -> dict | None:
    files = sorted(FORECASTS_DIR.glob("*.json"))
    if not files:
        return None
    return json.loads(files[-1].read_text(encoding="utf-8"))


def svg_forecast(document: dict, width: int = 720, height: int = 240) -> str:
    """Tomorrow's curve: point forecast, 10 to 90 band, persistence dashed."""
    rows = pd.DataFrame(document["rows"])
    n = len(rows)
    lo = min(rows["q10"].min(), rows["persistence"].min(), 0.0)
    hi = max(rows["q90"].max(), rows["persistence"].max()) * 1.05 or 1.0
    pad_l, pad_r, pad_t, pad_b = 60, 8, 8, 44

    def x(i: int) -> float:
        return pad_l + i * (width - pad_l - pad_r) / max(n - 1, 1)

    def y(v: float) -> float:
        return pad_t + (hi - v) / (hi - lo) * (height - pad_t - pad_b)

    def path(col: str) -> str:
        return " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(rows[col]))

    band = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(rows["q90"]))
    band += " " + " ".join(
        f"{x(i):.1f},{y(v):.1f}" for i, v in reversed(list(enumerate(rows["q10"])))
    )
    hours = pd.to_datetime(rows["target_utc"]).dt.tz_convert(TZ).dt.hour
    ticks = "".join(
        f'<text class="tick" x="{x(i):.1f}" y="{height - 26}" text-anchor="middle">{h:02d}</text>'
        for i, h in enumerate(hours)
        if h % 3 == 0
    )
    grid = ""
    for frac in (0.0, 0.5, 1.0):
        v = lo + (hi - lo) * frac
        grid += (
            f'<line class="grid" x1="{pad_l}" x2="{width - pad_r}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
            f'<text class="tick" x="{pad_l - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.0f}</text>'
        )
    zero = ""
    if lo < 0 < hi:
        zero = f'<line class="grid" x1="{pad_l}" x2="{width - pad_r}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke-dasharray="2 2"/>'
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Latest forecast, 10 to 90 band and persistence">'
        f"{grid}{zero}"
        f'<polygon points="{band}" class="band"/>'
        f'<polyline points="{path("persistence")}" class="persistence"/>'
        f'<polyline points="{path("pred")}" class="model"/>'
        f"{ticks}"
        f'<text class="tick" x="{(pad_l + width - pad_r) / 2:.1f}" y="{height - 4}" '
        'text-anchor="middle">Hour of the delivery day, Swedish time</text>'
        f'<text class="tick" x="14" y="{(pad_t + height - pad_b) / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {(pad_t + height - pad_b) / 2:.1f})">EUR/MWh</text>'
        "</svg>"
    )


def forecast_status(document: dict, now_utc: datetime, scorecard: pd.DataFrame) -> str:
    """Where a forecast stands against its auction, from the clock and the files."""
    if now_utc < gate_closure_utc(date.fromisoformat(document["issue_day"]), SOURCES):
        return "The auction has not closed yet."
    card = (
        scorecard[scorecard["issue_day"] == document["issue_day"]]
        if not scorecard.empty
        else scorecard
    )
    if card.empty:
        return "The auction has closed, and the forecast is scored this afternoon."
    row = card.iloc[0]
    if row["status"] == "late":
        return "It was issued after the auction closed and counts for nothing."
    return (
        f"Scored: an average error of {row['mae_model']:.1f} EUR/MWh, against "
        f"{row['mae_persistence']:.1f} for the previous day's prices."
    )


def weather_line(document: dict) -> str:
    """Which forecast run the model saw, and whether it was the one the rule names."""
    run = document.get("weather_run_utc")
    if run is None:
        return ""
    rule = run_utc_for(
        date.fromisoformat(document["issue_day"]), SOURCES.sources["openmeteo_ifs"]
    )
    note = (
        ""
        if datetime.fromisoformat(run) == rule
        else " The rule's run was missing from the archive, so this one is older."
    )
    return (
        f'<p class="muted">Weather: the ECMWF IFS run of {run[:16].replace("T", " ")} UTC. '
        '<a href="https://open-meteo.com/">Weather data by Open-Meteo.com</a>.'
        f"{note}</p>"
    )


def forecast_section(
    document: dict | None, now_utc: datetime, scorecard: pd.DataFrame
) -> str:
    if document is None:
        return "<p>No forecast issued yet.</p>"
    target = document["target_day"]
    issued = document["issued_utc"][:16].replace("T", " ")
    status = forecast_status(document, now_utc, scorecard)
    drivers = document.get("drivers", [])
    driver_items = "".join(
        f"<li>{html.escape(feature_label(d['feature']))}: {d['mean_contribution']:+.1f}</li>"
        for d in drivers
        if d["feature"] != "base"
    )
    base = next(
        (d["mean_contribution"] for d in drivers if d["feature"] == "base"), None
    )
    driver_html = ""
    if driver_items:
        driver_html = (
            f"<p>What moved the forecast, in EUR/MWh over the day, from a starting "
            f"point of {base:.0f}:</p>"
            f'<ul class="drivers">{driver_items}</ul>'
        )
    mean_pred = pd.DataFrame(document["rows"])["pred"].mean()
    version = VERSION_OF.get(document.get("model"), 1)
    return f"""<p class="lead">Forecast for {target}, issued {issued} UTC by version {version}.
It expects an average of {mean_pred:.0f} EUR/MWh over the day. {status}</p>
<p class="legend"><span><i style="border-color: var(--model)"></i>forecast</span>
<span><i style="border-color: var(--band); border-top-width: 8px"></i>10 to 90 % range</span>
<span><i style="border-color: var(--persistence); border-top-style: dashed"></i>previous day's prices</span></p>
{svg_forecast(document)}
{driver_html}
{weather_line(document)}
<p class="muted">Fingerprint of the forecast (sha256 of its rows):
<code>{document["rows_sha256"][:16]}…</code>. The commit that added
<code>forecasts/{document["issue_day"]}.json</code> is its timestamp.</p>"""


VERDICTS = {
    "better": "The whole interval is above zero, so by that rule the model beats the previous "
    "day's prices.",
    "not shown": "The interval includes zero, so by that rule the model is not shown to be "
    "better than the previous day's prices.",
    "worse": "The whole interval is below zero, so the previous day's prices did better.",
}


def live_headline(live: dict, era: dict | None, version: int, test: dict) -> str:
    """The live version's own days and the test written in advance.

    Totals pooled across versions never appear here; each version has its row
    in the table of versions.
    """
    record = (
        f" Across the whole record, {days(live['days_missed'])} had no forecast and "
        f"{days(live['days_late'])} had one issued after the auction closed, which counts "
        "for nothing."
    )
    if era is None:
        return (
            f"Version {version} has no scored day yet. Earlier versions are in the table "
            f"below.{record}"
        )
    bias = ""
    if "bias_model" in era:
        direction = "low" if era["bias_model"] < 0 else "high"
        bias = (
            f" On average it is {abs(era['bias_model']):.1f} EUR/MWh too {direction}."
        )
    text = (
        f"Version {version} has run since {era['first_issue_day']}, with "
        f"{days(era['days_scored'])} scored. Its average error is {era['mae_model']:.1f} "
        f"EUR/MWh, against {era['mae_persistence']:.1f} for the previous day's prices: "
        f"a skill of {era['skill_vs_persistence']:.2f}, the share by which the error is "
        f"smaller.{bias} It beat the previous day's prices on "
        f"{era['days_model_beat_persistence']} of {days(era['days_scored'])}."
    )
    if test["verdict"] == "pending":
        verdict = (
            f" The test written in advance is read after {READING_DAYS} scored days of "
            f"version {version}, and {test['days_scored']} are in."
        )
    else:
        verdict = (
            f" The test written in advance covers its first {READING_DAYS} scored days, "
            f"{test['first_issue_day']} to {test['last_issue_day']}. Over them the skill "
            f"was {test['skill']:.3f}, with a 95&nbsp;% interval of "
            f"{test['skill_ci_low']:.3f} to {test['skill_ci_high']:.3f}. "
            f"{VERDICTS[test['verdict']]}"
        )
    return text + verdict + record


def tails_paragraph(live: dict) -> str:
    if not live.get("days_with_tail_metrics"):
        return ""
    neg = ""
    if live.get("neg_hours_truth"):
        neg = (
            f" Of {live['neg_hours_truth']} hours with a price below zero, the forecast called "
            f"{live['neg_recall_model']:.0%} and the previous day's prices "
            f"{live['neg_recall_persistence']:.0%}."
        )
    return (
        f"<p>What the average error hides, over {days(live['days_with_tail_metrics'])}: the "
        f"forecast placed the day's most expensive hour within an hour of the right one on "
        f"{live['peak_hit_rate_model']:.0%} of days, against "
        f"{live['peak_hit_rate_persistence']:.0%} for the previous day's prices. For the "
        f"cheapest hour the figures are {live['trough_hit_rate_model']:.0%} and "
        f"{live['trough_hit_rate_persistence']:.0%}.{neg} A small battery (1 MW, 1 MWh, "
        f"charged and discharged once a day) scheduled on the forecast earned "
        f"{live['battery_eur_model']:.0f} EUR. Knowing the real prices in advance it would "
        f"have earned {live['battery_eur_perfect']:.0f}, so the forecast captured "
        f"{live['battery_share_of_perfect_model']:.0%} of that. Scheduled on the previous "
        f"day's prices it captured {live['battery_share_of_perfect_persistence']:.0%}.</p>"
    )


def svg_lines(scored: pd.DataFrame, width: int = 720, height: int = 240) -> str:
    """Daily MAE of model and persistence as two polylines."""
    if scored.empty:
        return "<p>No scored days yet.</p>"
    pad = 48
    xs = list(range(len(scored)))
    ymax = max(scored["mae_model"].max(), scored["mae_persistence"].max()) * 1.1 or 1.0

    def x(i: int) -> float:
        return pad + (width - 2 * pad) * (i / max(len(xs) - 1, 1))

    def y(v: float) -> float:
        return pad / 2 + (height - 1.5 * pad - pad / 2) * (1 - v / ymax)

    def path(col: str) -> str:
        return " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(scored[col]))

    def dots(col: str, css: str) -> str:
        # A line needs two days; a dot shows the first one too.
        return "".join(
            f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="3" class="{css}"/>'
            for i, v in enumerate(scored[col])
        )

    ticks = "".join(
        f'<text x="{pad - 6}" y="{y(v):.1f}" text-anchor="end" class="tick">{v:.0f}</text>'
        f'<line x1="{pad}" x2="{width - pad}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="grid"/>'
        for v in [0, ymax / 2, ymax]
    )
    days = list(scored["issue_day"])
    step = max(1, round(len(days) / 6))
    dates = "".join(
        f'<text x="{x(i):.1f}" y="{height - 1.5 * pad + 16:.1f}" text-anchor="middle" '
        f'class="tick">{str(d)[5:]}</text>'
        for i, d in enumerate(days)
        if i % step == 0 or (i == len(days) - 1 and i % step > step / 2)
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Average error per day, forecast against the previous day\'s prices">'
        f"{ticks}"
        f'<polyline points="{path("mae_persistence")}" class="persistence"/>'
        f'<polyline points="{path("mae_model")}" class="model"/>'
        f"{dots('mae_persistence', 'dot-persistence')}{dots('mae_model', 'dot-model')}"
        f"{dates}"
        f'<text class="tick" x="{width / 2:.1f}" y="{height - 4}" text-anchor="middle">'
        "Day the forecast was issued</text>"
        f'<text class="tick" x="14" y="{height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {height / 2:.1f})">Average error, EUR/MWh</text>'
        "</svg>"
    )


def table(frame: pd.DataFrame, columns: list[str]) -> str:
    head = "".join(f"<th>{html.escape(LABELS.get(c, c))}</th>" for c in columns)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in columns)
        + "</tr>"
        for _, r in frame.iterrows()
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


VERSION_4_FILES = (
    "backtest_v3.csv",
    "backtest_v4.csv",
    "backtest_compare_v4.csv",
    "backtest_monthly_v3.csv",
    "backtest_monthly_v4.csv",
    "rule_v4.csv",
    "rule_v4_seeds.csv",
)


def version_4_section(results: Path) -> str:
    """Version 4 against version 3, and the rule's verdict it overrides.

    Empty until every file exists. The sentence on the daily retrain needs the
    last row of ``rule_v4.csv`` and is left out without it.
    """
    if not all((results / name).exists() for name in VERSION_4_FILES):
        return ""
    data = {name: pd.read_csv(results / name) for name in VERSION_4_FILES}
    cover = {
        version: data[f"backtest_{version}.csv"]
        .set_index("segment")
        .loc["all", "coverage_10_90"]
        for version in ("v3", "v4")
    }
    bt4 = data["backtest_v4.csv"].set_index("segment").loc["all"]
    cmp4 = data["backtest_compare_v4.csv"].iloc[0]
    months = data["backtest_monthly_v3.csv"].merge(
        data["backtest_monthly_v4.csv"], on="fold", suffixes=("_v3", "_v4")
    )
    worse = int((months["mae_model_v4"] > months["mae_model_v3"]).sum())
    low = months.loc[months["bias_model_v4"].idxmin()]
    rule = data["rule_v4.csv"].set_index("period")
    year = rule.loc["rule year"]
    seeds = data["rule_v4_seeds.csv"]
    seeds = seeds[seeds["period"] == "rule year"]
    clear = int((seeds["gain_ci_low"] > 0).sum())
    clear_text = "each time" if clear == len(seeds) else f"for {clear} of them"
    daily = ""
    if "autumn, retrained daily" in rule.index:
        row = rule.loc["autumn, retrained daily"]
        daily = (
            f" Retrained every morning from 2026-09-01, as the live job does, version 4"
            f" had an average error of {row['mae_v4']:.1f} EUR/MWh against"
            f" {row['mae_v3']:.1f} for version 3. Its range held the actual price"
            f" {row['coverage_v4']:.0%} of the time, against {row['coverage_v3']:.0%}."
        )
    columns = [
        "period",
        "days",
        "mae_v3",
        "mae_v4",
        "gain_percent",
        "gain_ci_low",
        "gain_ci_high",
        "bias_v3",
        "bias_v4",
        "coverage_v3",
        "coverage_v4",
    ]
    return f"""
<h2>How version 4 was tested before going live</h2>
<p>Version 4 uses the same inputs as version 3: past prices, settled production and
consumption, the calendar and an archived weather forecast. Version 3 left its newest 90 days
out of training and used them to set the width of the 10 to 90 % range. Version 4 sets the
range the same way, then trains again with those 90 days included.</p>
<p>Over {int(cmp4["days"])} test days from July 2025 to October 2026 its average error was
{bt4["mae_model"]:.1f} EUR/MWh, against {bt4["mae_persistence"]:.1f} for the previous day's
prices: a skill of {bt4["skill_vs_persistence"]:.3f}, with a 95&nbsp;% interval of
{bt4["skill_ci_low"]:.3f} to {bt4["skill_ci_high"]:.3f}. Against version 3 on the same days the
error was {cmp4["skill_v4_vs_v3"]:.1%} smaller, with a 95&nbsp;% interval of
{cmp4["skill_ci_low"]:.1%} to {cmp4["skill_ci_high"]:.1%}. Version 4 was better on
{int(cmp4["days_v4_better"])} of the days and worse in {worse} of the {len(months)} months.</p>
<p>The 10 to 90 % range held the actual price {cover["v4"]:.0%} of the time, against
{cover["v3"]:.0%} for version 3 and a target of 80&nbsp;%. Because the range is set by a model
that never saw the newest 90 days, that measured share is the only check on it. The forecast still runs
low: by {abs(bt4["bias_model"]):.1f} EUR/MWh on average, and by {abs(low["bias_model_v4"]):.1f}
in {low["fold"]}.{daily}</p>
<p>A rule written before version 3 decided against version 4. On the year before the test
period the improvement was {year["gain_percent"]:.1f}&nbsp;%, with a 95&nbsp;% interval of
{year["gain_ci_low"]:.1f} to {year["gain_ci_high"]:.1f}, which includes zero. Rerun with random
seeds {", ".join(str(s) for s in seeds["seed"])}, picked after that result, the improvement was
{seeds["gain_percent"].min():.1f} to {seeds["gain_percent"].max():.1f}&nbsp;% and its interval
stayed above zero {clear_text}. The verdict therefore depends on the seed. Version 4 replaced
version 3 anyway, by a decision made after these results were known. The change was picked
from 14 variants by looking at September and October 2026. Those months lie inside the test
period, so the test period cannot confirm it on its own.</p>
<details><summary>Version 4 against version 3 by period</summary>{table(rule.reset_index().round(3), columns)}</details>
"""


def render() -> str:
    scorecard = load_scorecard()
    live = summary(scorecard)
    scored = (
        scorecard[scorecard["status"] == "scored"].sort_values("issue_day")
        if not scorecard.empty
        else pd.DataFrame()
    )
    backtest = pd.read_csv(RESULTS / "backtest.csv")
    bt_all = backtest[backtest["segment"] == "all"].iloc[0]
    built = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    forecast_html = forecast_section(latest_forecast(), datetime.now(UTC), scorecard)
    model = MODEL_NAMES[SOURCES.model_version]
    era = next((e for e in live["eras"] if e["model"] == model), None)
    headline = live_headline(
        live, era, SOURCES.model_version, reading(scorecard, model)
    )
    tails_html = tails_paragraph(era) if era else ""
    scored_live = (
        scored[scored["model"] == model]
        if not scored.empty and "model" in scored.columns
        else scored
    )
    bt_tails = ""
    if "peak_hit_rate_model" in backtest.columns:
        bt_tails = (
            f" It placed the day's most expensive hour within an hour on "
            f"{bt_all['peak_hit_rate_model']:.0%} of days, against "
            f"{bt_all['peak_hit_rate_persistence']:.0%} for the previous day's prices. The "
            f"battery captured {bt_all['battery_share_of_perfect_model']:.0%} of the most it "
            f"could earn on the forecast, against "
            f"{bt_all['battery_share_of_perfect_persistence']:.0%} on the previous day's prices."
        )
    eras_html = ""
    if len(live["eras"]) > 1:
        eras = pd.DataFrame(live["eras"]).round(3)
        eras["model"] = [f"version {VERSION_OF.get(m, 1)}" for m in eras["model"]]
        eras_html = "<p>Each model version is scored only on its own days.</p>" + table(
            eras,
            [
                "model",
                "first_issue_day",
                "last_issue_day",
                "days_scored",
                "mae_model",
                "mae_persistence",
                "skill_vs_persistence",
                "coverage_10_90",
            ],
        )
    v3_html = ""
    compare_v3 = RESULTS / "backtest_compare_v3.csv"
    if (RESULTS / "backtest_v3.csv").exists() and compare_v3.exists():
        bt3 = pd.read_csv(RESULTS / "backtest_v3.csv")
        bt3_all = bt3[bt3["segment"] == "all"].iloc[0]
        cmp3 = pd.read_csv(compare_v3).iloc[0]
        monthly3 = pd.read_csv(RESULTS / "backtest_monthly_v3.csv")
        low3 = monthly3.loc[monthly3["bias_model"].idxmin()]
        v3_html = f"""
<h2>Version 3</h2>
<p>Version 1's inputs plus the weather forecast, on the whole price history since 2022, with
the weather missing before March 2024. Reservoir levels and neighbouring prices were dropped by
a rule written in advance: neither improved the forecast on a year the test period never saw.
Its average error was {bt3_all["mae_model"]:.1f} EUR/MWh, against
{bt3_all["mae_persistence"]:.1f} for the previous day's prices: a skill of
{bt3_all["skill_vs_persistence"]:.3f}, with a 95&nbsp;% interval of
{bt3_all["skill_ci_low"]:.3f} to {bt3_all["skill_ci_high"]:.3f}. Against version 2 on the same
{int(cmp3["days"])} days the error was {cmp3["skill_v3_vs_v2"]:.0%} smaller, with a 95&nbsp;%
interval of {cmp3["skill_ci_low"]:.1%} to {cmp3["skill_ci_high"]:.1%}, and better on
{int(cmp3["days_v3_better"])} days. The 10 to 90 % range held the actual price
{bt3_all["coverage_10_90"]:.0%} of the time. It ran low: by {abs(bt3_all["bias_model"]):.1f}
EUR/MWh on average, and by {abs(low3["bias_model"]):.1f} in {low3["fold"]}.</p>
<details><summary>Version 3 by segment</summary>{table(bt3.round(3), ["segment", "days", "mae_model", "mae_persistence", "bias_model", "skill_vs_persistence", "skill_ci_low", "skill_ci_high", "coverage_10_90"])}</details>
"""
    v4_html = version_4_section(RESULTS)
    bias_note = ""
    monthly_path = RESULTS / "backtest_monthly_v2.csv"
    bt2_path = RESULTS / "backtest_v2.csv"
    if monthly_path.exists() and bt2_path.exists():
        bt2 = pd.read_csv(bt2_path)
        monthly = pd.read_csv(monthly_path)
        if "bias_model" in monthly.columns and "bias_model" in bt2.columns:
            bt2_bias = bt2[bt2["segment"] == "all"]["bias_model"].iloc[0]
            low = monthly.loc[monthly["bias_model"].idxmin()]
            bias_note = (
                f" It ran low: by {abs(bt2_bias):.1f} EUR/MWh on average over the test days, "
                f"and by {abs(low['bias_model']):.1f} in {low['fold']}, when prices stood above "
                "almost all of its training history, which starts in March 2024."
            )
    v2_html = ""
    compare_path = RESULTS / "backtest_compare.csv"
    if (RESULTS / "backtest_v2.csv").exists() and compare_path.exists():
        bt2 = pd.read_csv(RESULTS / "backtest_v2.csv")
        bt2_all = bt2[bt2["segment"] == "all"].iloc[0]
        cmp = pd.read_csv(compare_path).iloc[0]
        v2_html = f"""
<h2>Version 2</h2>
<p>The same monthly retrain and test days, with three new inputs, each stamped with the time it
became public: the ECMWF weather forecast run at 12 UTC the day before, at six places in SE4
(temperature, wind at 10 and 100 m, precipitation, snow, cloud and sunshine), the neighbouring
zones' prices for the issue day, and the weekly Nordic reservoir levels. Its average error was
{bt2_all["mae_model"]:.1f} EUR/MWh, against {bt2_all["mae_persistence"]:.1f} for the previous
day's prices: a skill of {bt2_all["skill_vs_persistence"]:.3f}, with a 95&nbsp;% interval of
{bt2_all["skill_ci_low"]:.3f} to {bt2_all["skill_ci_high"]:.3f}. Against version 1 on the same
{int(cmp["days"])} days the error was {cmp["skill_v2_vs_v1"]:.0%} smaller, with a 95&nbsp;%
interval of {cmp["skill_ci_low"]:.0%} to {cmp["skill_ci_high"]:.0%}, and better on
{int(cmp["days_v2_better"])} days. The 10 to 90 % range held the actual price
{bt2_all["coverage_10_90"]:.0%} of the time.{bias_note}</p>
<details><summary>Version 2 by segment</summary>{table(bt2.round(3), ["segment", "days", "mae_model", "mae_persistence", "skill_vs_persistence", "skill_ci_low", "skill_ci_high", "coverage_10_90"])}</details>
"""

    live_table = (
        table(
            scored[
                [
                    "issue_day",
                    "mae_model",
                    "mae_persistence",
                    "bias_model",
                    "coverage_10_90",
                    "truth_mean",
                ]
            ].round(2),
            [
                "issue_day",
                "mae_model",
                "mae_persistence",
                "bias_model",
                "coverage_10_90",
                "truth_mean",
            ],
        )
        if not scored.empty
        else ""
    )
    missed = (
        scorecard[scorecard["status"] == "no_forecast"]["issue_day"].tolist()
        if not scorecard.empty
        else []
    )
    missed_html = (
        "<p>Days with no forecast: " + ", ".join(missed) + ".</p>" if missed else ""
    )
    late = (
        scorecard[scorecard["status"] == "late"].sort_values("issue_day")
        if not scorecard.empty
        else pd.DataFrame()
    )
    late_html = (
        "<p>Forecasts issued after the auction closed are kept in the record and left out "
        "of every number above: "
        + ", ".join(
            f"{r.issue_day} (issued {r.issued_utc[11:16]} UTC, closed {r.gate_closure_utc[11:16]} UTC)"
            for r in late.itertuples()
        )
        + ".</p><details><summary>Late forecasts, scored for the record only</summary>"
        + table(
            late[
                [
                    "issue_day",
                    "mae_model",
                    "mae_persistence",
                    "coverage_10_90",
                    "truth_mean",
                ]
            ].round(2),
            [
                "issue_day",
                "mae_model",
                "mae_persistence",
                "coverage_10_90",
                "truth_mean",
            ],
        )
        + "</details>"
        if not late.empty
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prognosbanken SE4</title>
<meta name="description" content="Every morning before the auction closes, a model forecasts tomorrow's day-ahead electricity price in southern Sweden (SE4), hour by hour, and is scored against the price staying the same.">
<meta property="og:title" content="Prognosbanken SE4">
<meta property="og:description" content="Every morning before the auction closes, a model forecasts tomorrow's day-ahead electricity price in southern Sweden (SE4), hour by hour, and is scored against the price staying the same.">
<meta property="og:url" content="https://martinblomqvistdev.github.io/prognosbanken/">
<meta property="og:image" content="https://martinblomqvistdev.github.io/prognosbanken/og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="627">
<meta name="twitter:card" content="summary_large_image">
<style>
:root {{ --bg: #ffffff; --fg: #1b1b1b; --muted: #6b6b6b; --grid: #e4e4e4;
  --model: #1f5fbf; --persistence: #7a8089; --band: #d6e3f7; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #121212; --fg: #e8e8e8;
  --muted: #9a9a9a; --grid: #2c2c2c; --model: #7aa7ff; --persistence: #a3a9b2; --band: #233a5e; }} }}
body {{ background: var(--bg); color: var(--fg); font: 16px/1.5 system-ui, sans-serif;
  margin: 0 auto; max-width: 760px; padding: 24px 16px; }}
h1 {{ font-size: 1.6rem; margin: 0 0 4px; }} h2 {{ font-size: 1.15rem; margin-top: 32px; }}
p.lead {{ font-size: 1.05rem; }} .muted {{ color: var(--muted); }}
a {{ color: var(--model); }}
svg {{ width: 100%; height: auto; display: block; margin: 12px 0; }}
.model {{ fill: none; stroke: var(--model); stroke-width: 2; }}
.band {{ fill: var(--band); stroke: none; }} ul.drivers {{ columns: 2; font-size: 0.9rem; }}
.dot-model {{ fill: var(--model); }} .dot-persistence {{ fill: var(--persistence); }}
@media (max-width: 560px) {{ ul.drivers {{ columns: 1; }} }}
.persistence {{ fill: none; stroke: var(--persistence); stroke-width: 2; stroke-dasharray: 4 3; }}
.grid {{ stroke: var(--grid); stroke-width: 1; }} .tick {{ fill: var(--muted); font-size: 11px; }}
table {{ border-collapse: collapse; display: block; overflow-x: auto; font-size: 0.9rem; }}
th, td {{ text-align: right; padding: 4px 8px; border-bottom: 1px solid var(--grid); }}
th:first-child, td:first-child {{ text-align: left; }}
details {{ margin: 8px 0; }} .legend span {{ display: inline-block; margin-right: 16px; }}
.legend i {{ display: inline-block; width: 24px; height: 0; border-top: 3px solid; margin-right: 6px; }}
</style>
</head>
<body>
<h1>Prognosbanken SE4</h1>
<p class="muted">Every morning before the auction closes, a model forecasts tomorrow's day-ahead
electricity price in southern Sweden (SE4), hour by hour. When the prices are published, the
forecast is scored against the simplest alternative: that tomorrow costs the same as today.
Each forecast is committed before the auction. Nothing in the record has been changed
afterwards, apart from one status change described below. Built {built}.</p>
<p>Built and run by Martin Blomqvist:
<a href="https://www.linkedin.com/in/martin-blomqvist">LinkedIn</a>,
<a href="https://github.com/MartinBlomqvistDev">GitHub</a>. The code and every forecast are in
<a href="https://github.com/MartinBlomqvistDev/prognosbanken">the repository</a>.</p>

<h2>Latest forecast</h2>
{forecast_html}

<h2>Live record</h2>
<p class="lead">{headline}</p>
{tails_html}
<p class="legend"><span><i style="border-color: var(--model)"></i>forecast</span>
<span><i style="border-color: var(--persistence); border-top-style: dashed"></i>previous day's prices</span>
<span class="muted">average error per day, version {SOURCES.model_version}</span></p>
{svg_lines(scored_live)}
{missed_html}
{late_html}
{eras_html}
<details><summary>Every scored day</summary>{live_table}</details>
{v4_html}
<details><summary>Earlier versions</summary>
<h2>Version 1</h2>
<p>Version 1 used past prices, settled production and consumption, and the calendar. It was
retrained at the start of every month. Over {int(bt_all["days"])} test days its average error was
{bt_all["mae_model"]:.1f} EUR/MWh, against {bt_all["mae_persistence"]:.1f} for the previous day's
prices: a skill of {bt_all["skill_vs_persistence"]:.3f}, with a 95&nbsp;% interval of
{bt_all["skill_ci_low"]:.3f} to {bt_all["skill_ci_high"]:.3f}. The 10 to 90 % range held the
actual price {bt_all["coverage_10_90"]:.0%} of the time, against a target of 80&nbsp;%.{bt_tails}</p>
<details><summary>Version 1 by segment</summary>{table(backtest.round(3), ["segment", "days", "mae_model", "mae_persistence", "skill_vs_persistence", "skill_ci_low", "skill_ci_high", "coverage_10_90"])}</details>
{v2_html}
{v3_html}
</details>
<h2>What this page does not show</h2>
<ul>
<li>Anything beyond the weather. Version 1 uses past prices, past settled production and
consumption, and the calendar. Versions 3 and 4 add a weather forecast run and nothing
else: no neighbour prices, reservoir levels, transfer capacities, outages or fuel prices.</li>
<li>Whether the forecast would make money. An average error says nothing about trading
profit. The battery above is a simplified example.</li>
<li>A weather forecast fresher than the model had. The live model uses the 12 UTC run of the day
before issue, the newest run that is certain to be public before the job starts and that the
archive holds for every day of the backtest, so the live forecast and the backtest see the
same lead time.</li>
<li>Anything edited after the fact. Forecast files are committed before the auction clears and
carry a hash of their rows; scorecard files are written once. The one exception: on 2026-10-29
the scorecard of 2026-10-28 was changed by hand from scored to late, when that status was
introduced, and its scores stayed as they were. The git history is the audit trail.
A forecast issued after the auction closed (12:00 CET) stays in the record as late and counts
for nothing.</li>
</ul>
<p class="muted">Sources: settled production and consumption from eSett open data (CC0).
Day-ahead prices from <a href="https://www.elprisetjustnu.se">Elpriset just nu.se</a>, as
published on the ENTSO-E Transparency Platform.
<a href="https://open-meteo.com/">Weather data by Open-Meteo.com</a> (CC BY 4.0). This service is
based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF).
Source www.ecmwf.int. This ECMWF data is published under a
<a href="https://creativecommons.org/licenses/by/4.0/">Creative Commons Attribution 4.0
International (CC BY 4.0)</a>.
ECMWF does not accept any liability whatsoever for any error or omission in the data, their
availability, or for any loss or damage arising from their use. Changes: six points and eight
variables of each day's 12 UTC run, turned into model features. Code and every forecast ever
issued: <a href="https://github.com/MartinBlomqvistDev/prognosbanken">github.com/MartinBlomqvistDev/prognosbanken</a>. Martin Blomqvist, <a href="https://www.linkedin.com/in/martin-blomqvist">LinkedIn</a>.</p>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    DOCS.mkdir(exist_ok=True)
    out = DOCS / "index.html"
    out.write_text(render(), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
