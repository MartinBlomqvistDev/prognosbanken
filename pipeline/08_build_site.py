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
        return "The auction has closed and the result is not scored yet."
    row = card.iloc[0]
    if row["status"] == "late":
        return "It was issued after gate closure and counts for nothing."
    return (
        f"Scored: MAE {row['mae_model']:.1f} against {row['mae_persistence']:.1f} "
        "for yesterday's curve."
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
        f'<p class="muted">Weather: ECMWF IFS run of {run[:16].replace("T", " ")} UTC, '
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
        f"<li><code>{html.escape(d['feature'])}</code> {d['mean_contribution']:+.1f}</li>"
        for d in drivers
        if d["feature"] != "base"
    )
    base = next(
        (d["mean_contribution"] for d in drivers if d["feature"] == "base"), None
    )
    driver_html = ""
    if driver_items:
        driver_html = (
            f"<p>What moved it, mean EUR/MWh over the day from a base of {base:.0f}:</p>"
            f'<ul class="drivers">{driver_items}</ul>'
        )
    mean_pred = pd.DataFrame(document["rows"])["pred"].mean()
    return f"""<p class="lead">Forecast for {target}, issued {issued} UTC, model
<code>{html.escape(document["model"])}</code>. Mean {mean_pred:.0f} EUR/MWh over the day. {status}</p>
<p class="legend"><span><i style="border-color: var(--model)"></i>forecast</span>
<span><i style="border-color: var(--band); border-top-width: 8px"></i>10 to 90</span>
<span><i style="border-color: var(--persistence); border-top-style: dashed"></i>yesterday's curve</span>
<span class="muted">EUR/MWh by local hour</span></p>
{svg_forecast(document)}
{driver_html}
{weather_line(document)}
<p class="muted">sha256 of the rows: <code>{document["rows_sha256"][:16]}…</code>; the commit that
added <code>forecasts/{document["issue_day"]}.json</code> is the timestamp.</p>"""


VERDICTS = {
    "better": "The interval is above zero, so by the rule written in advance the model is "
    "better than persistence.",
    "not shown": "The interval includes zero, so by the rule written in advance the model is "
    "not shown to be better than persistence.",
    "worse": "The whole interval is below zero: persistence did better, and by the rule "
    "written in advance the model is not better than it.",
}


def live_headline(live: dict, era: dict | None, version: int, test: dict) -> str:
    """The live version's own days and the test written in advance.

    Totals pooled across versions never appear here; each version has its row
    in the table of eras.
    """
    record = (
        f" Across the whole record: {days(live['days_missed'])} without a forecast, and "
        f"{days(live['days_late'])} with a late forecast, issued after gate closure and "
        "excluded."
    )
    if era is None:
        return (
            f"Version {version} has no scored day yet. Earlier versions are in the table "
            f"below.{record}"
        )
    bias = ""
    if "bias_model" in era:
        bias = (
            f" Mean error {era['bias_model']:+.1f} EUR/MWh against "
            f"{era['bias_persistence']:+.1f} for yesterday's curve; negative is too low."
        )
    text = (
        f"Version {version} since {era['first_issue_day']}: {days(era['days_scored'])} "
        f"scored. Model MAE {era['mae_model']:.1f} against persistence "
        f"{era['mae_persistence']:.1f} EUR/MWh, skill {era['skill_vs_persistence']:.2f}."
        f"{bias} It beat yesterday's curve on {era['days_model_beat_persistence']} of "
        f"{days(era['days_scored'])}."
    )
    if test["verdict"] == "pending":
        verdict = (
            f" The test set in advance needs {READING_DAYS} scored days of version "
            f"{version}, and {test['days_scored']} are in."
        )
    else:
        verdict = (
            f" Its first {READING_DAYS} scored days ran from {test['first_issue_day']} to "
            f"{test['last_issue_day']}. Over them skill was {test['skill']:.3f}, with a "
            f"95&nbsp;% interval of {test['skill_ci_low']:.3f} to "
            f"{test['skill_ci_high']:.3f}. "
            f"{VERDICTS[test['verdict']]}"
        )
    return text + verdict + record


def tails_paragraph(live: dict) -> str:
    if not live.get("days_with_tail_metrics"):
        return ""
    neg = ""
    if live.get("neg_hours_truth"):
        neg = (
            f" Of {live['neg_hours_truth']} hours that cleared below zero, the model called "
            f"{live['neg_recall_model']:.0%} and persistence {live['neg_recall_persistence']:.0%}."
        )
    return (
        f"<p>What MAE hides, over {days(live['days_with_tail_metrics'])}: the model put the day's peak "
        f"within an hour of the true peak on {live['peak_hit_rate_model']:.0%} of days against "
        f"persistence's {live['peak_hit_rate_persistence']:.0%}, and the trough on "
        f"{live['trough_hit_rate_model']:.0%} against {live['trough_hit_rate_persistence']:.0%}.{neg} "
        f"A toy battery (1 MW, 1 MWh, one cycle a day) scheduled on the forecast earned "
        f"{live['battery_eur_model']:.0f} EUR. Perfect foresight would have earned "
        f"{live['battery_eur_perfect']:.0f}, so the forecast captured "
        f"{live['battery_share_of_perfect_model']:.0%} of it. Scheduled on yesterday's curve it "
        f"earned {live['battery_eur_persistence']:.0f} "
        f"({live['battery_share_of_perfect_persistence']:.0%}).</p>"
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
        'aria-label="Daily MAE, model against persistence">'
        f"{ticks}"
        f'<polyline points="{path("mae_persistence")}" class="persistence"/>'
        f'<polyline points="{path("mae_model")}" class="model"/>'
        f"{dots('mae_persistence', 'dot-persistence')}{dots('mae_model', 'dot-model')}"
        f"{dates}"
        f'<text class="tick" x="{width / 2:.1f}" y="{height - 4}" text-anchor="middle">'
        "Day the forecast was issued</text>"
        f'<text class="tick" x="14" y="{height / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {height / 2:.1f})">MAE, EUR/MWh</text>'
        "</svg>"
    )


def table(frame: pd.DataFrame, columns: list[str]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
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
            f" had MAE {row['mae_v4']:.1f} against {row['mae_v3']:.1f} for version 3,"
            f" and its interval covered {row['coverage_v4']:.0%} against"
            f" {row['coverage_v3']:.0%}."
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
<h2>Backtest, version 4: the newest 90 days in the point model</h2>
<p>Version 3's inputs, features and settings, with one change. Version 3 kept its newest 90 days
out of the point model and used them to size the interval. Version 4 sizes the interval the
same way, then trains the point model again with the newest 90 days included. Model MAE
{bt4["mae_model"]:.1f} against persistence {bt4["mae_persistence"]:.1f} EUR/MWh, skill
{bt4["skill_vs_persistence"]:.3f} ({bt4["skill_ci_low"]:.3f} to {bt4["skill_ci_high"]:.3f}).
The change was found in the test window. On its {int(cmp4["days"])} days version 4 had MAE
{cmp4["mae_v4"]:.1f} against {cmp4["mae_v3"]:.1f} for version 3, a {cmp4["skill_v4_vs_v3"]:.1%}
reduction with a 95&nbsp;% interval of {cmp4["skill_ci_low"]:.1%} to
{cmp4["skill_ci_high"]:.1%}. It was better on {int(cmp4["days_v4_better"])} of the
{int(cmp4["days"])} days and worse in {worse} of the {len(months)} months.</p>
<p>The 10 to 90 interval
covered {cover["v4"]:.0%}, against {cover["v3"]:.0%} for version 3 and a target of 80&nbsp;%. Its
offsets come from the model that never saw the newest 90 days and are added to the forecast of
one that did, so the interval rests only on that measured coverage. It still runs low: mean
error {bt4["bias_model"]:+.1f} EUR/MWh over the test days and {low["bias_model_v4"]:+.1f} in
{low["fold"]}.{daily}</p>
<p>The rule from version 3 decided against version 4. On the year before the test window the gain
is {year["gain_percent"]:.1f}&nbsp;%, with a 95&nbsp;% interval of {year["gain_ci_low"]:.1f} to
{year["gain_ci_high"]:.1f}, which includes zero. With seeds
{", ".join(str(s) for s in seeds["seed"])}, picked after that result, the gain on that year is
{seeds["gain_percent"].min():.1f} to {seeds["gain_percent"].max():.1f}&nbsp;% and its interval
clears zero {clear_text}, so the verdict depends on the seed. Version 4 replaces version 3
anyway. The decision came after these results were known. Training on the
newest days is the normal way to fit a forecast, and the hold-out's one job, sizing the interval,
is still done on the same 90 days. The change was chosen from 14 variants by looking at
September and October 2026, which lie inside the test window, so the test window cannot confirm
it on its own.</p>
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
            f" Peak hour within an hour: model {bt_all['peak_hit_rate_model']:.0%}, persistence "
            f"{bt_all['peak_hit_rate_persistence']:.0%}. The toy battery captured "
            f"{bt_all['battery_share_of_perfect_model']:.0%} of perfect foresight's value on the "
            f"forecast against {bt_all['battery_share_of_perfect_persistence']:.0%} on yesterday's curve."
        )
    eras_html = ""
    if len(live["eras"]) > 1:
        eras_html = (
            "<p>The record has more than one model version. Each is scored on its own days "
            "and never averaged with the other.</p>"
            + table(
                pd.DataFrame(live["eras"]).round(3),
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
<h2>Backtest, version 3: weather on the full history</h2>
<p>Version 1's inputs plus the weather run, on the whole price history since 2022, with the
weather missing before March 2024. Reservoirs and neighbour prices were dropped by a rule
written in advance, because neither showed a gain on a year the test window never saw.
Model MAE {bt3_all["mae_model"]:.1f} against persistence {bt3_all["mae_persistence"]:.1f} EUR/MWh,
skill {bt3_all["skill_vs_persistence"]:.3f} ({bt3_all["skill_ci_low"]:.3f} to
{bt3_all["skill_ci_high"]:.3f}). Against version 2 on the same {int(cmp3["days"])} days:
MAE {cmp3["mae_v3"]:.1f} against {cmp3["mae_v2"]:.1f}, a {cmp3["skill_v3_vs_v2"]:.0%} reduction
with a 95&nbsp;% interval of {cmp3["skill_ci_low"]:.1%} to {cmp3["skill_ci_high"]:.1%},
better on {int(cmp3["days_v3_better"])} of {int(cmp3["days"])} days.
The 10 to 90 interval covered {bt3_all["coverage_10_90"]:.0%}. It still runs low: mean error
{bt3_all["bias_model"]:+.1f} EUR/MWh over the test days and {low3["bias_model"]:+.1f} in
{low3["fold"]}.</p>
<details><summary>Version 3 backtest by segment</summary>{table(bt3.round(3), ["segment", "days", "mae_model", "mae_persistence", "bias_model", "skill_vs_persistence", "skill_ci_low", "skill_ci_high", "coverage_10_90"])}</details>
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
                f" The forecast runs low: mean error {bt2_bias:+.1f} EUR/MWh over the test days and "
                f"{low['bias_model']:+.1f} in {low['fold']}, when prices stood above almost all of "
                "its training history, which starts in March 2024."
            )
    v2_html = ""
    compare_path = RESULTS / "backtest_compare.csv"
    if (RESULTS / "backtest_v2.csv").exists() and compare_path.exists():
        bt2 = pd.read_csv(RESULTS / "backtest_v2.csv")
        bt2_all = bt2[bt2["segment"] == "all"].iloc[0]
        cmp = pd.read_csv(compare_path).iloc[0]
        v2_html = f"""
<h2>Backtest, version 2: forecast inputs</h2>
<p>Same rolling monthly retrain and the same test days, with the ECMWF IFS run of the
day before issue at six points in SE4 (temperature, wind at 10 and 100 m, precipitation,
snow, cloud, radiation), the neighbour zones' day-ahead prices for the issue day and the
weekly Nordic reservoir levels joined as features, each with its own availability stamp.
Model MAE {bt2_all["mae_model"]:.1f} against persistence {bt2_all["mae_persistence"]:.1f} EUR/MWh,
skill {bt2_all["skill_vs_persistence"]:.3f} ({bt2_all["skill_ci_low"]:.3f} to
{bt2_all["skill_ci_high"]:.3f}). Against version 1 on the same {int(cmp["days"])} days:
MAE {cmp["mae_v2"]:.1f} against {cmp["mae_v1"]:.1f}, a {cmp["skill_v2_vs_v1"]:.0%} reduction
with a 95&nbsp;% interval of {cmp["skill_ci_low"]:.0%} to {cmp["skill_ci_high"]:.0%},
better on {int(cmp["days_v2_better"])} of {int(cmp["days"])} days.
The 10 to 90 interval covered {bt2_all["coverage_10_90"]:.0%}.{bias_note}</p>
<details><summary>Version 2 backtest by segment</summary>{table(bt2.round(3), ["segment", "days", "mae_model", "mae_persistence", "skill_vs_persistence", "skill_ci_low", "skill_ci_high", "coverage_10_90"])}</details>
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
        "<p>Days with no forecast issued: " + ", ".join(missed) + ".</p>"
        if missed
        else ""
    )
    late = (
        scorecard[scorecard["status"] == "late"].sort_values("issue_day")
        if not scorecard.empty
        else pd.DataFrame()
    )
    late_html = (
        "<p>Forecasts issued after the auction's gate closure, kept in the record and "
        "excluded from every number above: "
        + ", ".join(
            f"{r.issue_day} (issued {r.issued_utc[11:16]} UTC, gate {r.gate_closure_utc[11:16]} UTC)"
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
<style>
:root {{ --bg: #ffffff; --fg: #1b1b1b; --muted: #6b6b6b; --grid: #e4e4e4;
  --model: #1f5fbf; --persistence: #b45309; --band: #d6e3f7; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg: #121212; --fg: #e8e8e8;
  --muted: #9a9a9a; --grid: #2c2c2c; --model: #7aa7ff; --persistence: #f0a04b; --band: #233a5e; }} }}
body {{ background: var(--bg); color: var(--fg); font: 16px/1.5 system-ui, sans-serif;
  margin: 0 auto; max-width: 760px; padding: 24px 16px; }}
h1 {{ font-size: 1.6rem; margin: 0 0 4px; }} h2 {{ font-size: 1.15rem; margin-top: 32px; }}
p.lead {{ font-size: 1.05rem; }} .muted {{ color: var(--muted); }}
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
afterwards, apart from one status change described in the repository. Built {built}.</p>
<p>Built and run by Martin Blomqvist. <a href="https://www.linkedin.com/in/martin-blomqvist">LinkedIn</a>, <a href="https://github.com/MartinBlomqvistDev">GitHub</a>. Code and every forecast: <a href="https://github.com/MartinBlomqvistDev/prognosbanken">github.com/MartinBlomqvistDev/prognosbanken</a>.</p>

<h2>Latest forecast</h2>
{forecast_html}

<h2>Live record</h2>
<p class="lead">{headline}</p>
{tails_html}
<p class="legend"><span><i style="border-color: var(--model)"></i>model</span>
<span><i style="border-color: var(--persistence); border-top-style: dashed"></i>persistence</span>
<span class="muted">version {SOURCES.model_version}, daily mean absolute error</span></p>
{svg_lines(scored_live)}
{missed_html}
{late_html}
{eras_html}
<details><summary>Every scored day</summary>{live_table}</details>

<h2>Backtest, before any live day</h2>
<p>Rolling monthly retrain, issue days 2025-07-01 to 2026-10-29, {int(bt_all["days"])} days.
Model MAE {bt_all["mae_model"]:.1f} against persistence {bt_all["mae_persistence"]:.1f} EUR/MWh,
skill {bt_all["skill_vs_persistence"]:.3f} with a 95&nbsp;% interval of
{bt_all["skill_ci_low"]:.3f} to {bt_all["skill_ci_high"]:.3f} on the paired daily difference.
The 10 to 90 interval covered {bt_all["coverage_10_90"]:.0%} of outcomes against a target of 80&nbsp;%.{bt_tails}</p>
<details><summary>Backtest by segment</summary>{table(backtest.round(3), ["segment", "days", "mae_model", "mae_persistence", "skill_vs_persistence", "skill_ci_low", "skill_ci_high", "coverage_10_90"])}</details>
{v2_html}
{v3_html}
{v4_html}
<h2>What this page does not show</h2>
<ul>
<li>Anything beyond the weather. Version 1 uses past prices, past settled production and
consumption, and the calendar. Versions 3 and 4 add a weather forecast run and nothing
else: no neighbour prices, reservoir levels, transfer capacities, outages or fuel prices.</li>
<li>Whether the forecast would make money. Mean absolute error on the hourly price is not a
trading result.</li>
<li>A weather forecast fresher than the model had. The live model uses the 12 UTC run of the day
before issue, the newest run that is certain to be public before the job starts and that the
archive holds for every day of the backtest, so the live forecast and the backtest see the
same lead time.</li>
<li>Anything edited after the fact. Forecast files are committed before the auction clears and
carry a hash of their rows; scorecard files are written once. The one exception: on 2026-10-29
the scorecard of 2026-10-28 was changed by hand from scored to late, when that status was
introduced, and its scores stayed as they were. The git history is the audit trail.
A forecast that a late runner issued after gate closure (12:00 CET) stays in the record with status
late and counts for nothing.</li>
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
