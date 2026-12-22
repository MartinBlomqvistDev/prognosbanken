"""The version 5 shadow: its own record, the same inputs, and the rule in advance."""

import importlib.util
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from prognos import shadow
from prognos.config import load_sources
from prognos.live import LateIssueError, _rows_hash
from tests.test_live import data  # noqa: F401  (module-scoped fixture)

ROOT = Path(__file__).resolve().parents[1]


def _days(prices: list[list[float]]) -> pd.DataFrame:
    start = date(2025, 1, 1)
    return pd.DataFrame(
        [
            {"issue_day": start + timedelta(days=i), "price_lag1d": p}
            for i, day in enumerate(prices)
            for p in day
        ]
    )


def test_level_and_scale_look_only_at_the_window_up_to_the_day():
    frame = _days([[10, 20, 30]] * 5 + [[1000, 2000, 3000]])
    stats = shadow.level_and_scale(frame, window=3)
    assert stats["level"].isna().sum() == 2
    assert stats["level"].iloc[2] == 20
    assert stats["scale"].iloc[2] == 10
    # A shock on the last day moves that day only.
    assert stats["level"].iloc[4] == 20
    assert stats["level"].iloc[5] > 20


def test_scale_never_falls_below_the_floor():
    frame = _days([[50, 50, 50]] * 3)
    assert shadow.level_and_scale(frame, window=3)["scale"].iloc[-1] == shadow.MAD_FLOOR


def test_normalised_forecast_maps_back_to_eur():
    class Echo:
        def predict(self, frame):
            norm = frame[shadow.NORMALISED]
            return pd.DataFrame(
                {"pred": norm, "q10": norm - 1, "q50": norm, "q90": norm + 1}
            )

    frame = pd.DataFrame(
        {"price": [40.0, 80.0], "level": [50.0, 50.0], "scale": [10.0, 20.0]}
    )
    frame[shadow.NORMALISED] = (frame["price"] - frame["level"]) / frame["scale"]
    out = shadow.FittedNormalised(Echo()).predict(frame)
    assert out["pred"].tolist() == [40.0, 80.0]
    # The interval scales with the recent MAD.
    assert (out["q90"] - out["q10"]).tolist() == [20.0, 40.0]


def _doc(day: date, preds: list[float], issued: datetime, model: str) -> dict:
    hours = pd.date_range(
        datetime.combine(day + timedelta(days=1), datetime.min.time(), UTC),
        periods=len(preds),
        freq="h",
    )
    rows = [
        {
            "target_utc": t.isoformat(),
            "pred": p,
            "q10": p - 5,
            "q90": p + 5,
            "persistence": 50.0,
        }
        for t, p in zip(hours, preds, strict=True)
    ]
    return {
        "issue_day": day.isoformat(),
        "target_day": (day + timedelta(days=1)).isoformat(),
        "issued_utc": issued.isoformat(),
        "model": model,
        "rows_sha256": _rows_hash(rows),
        "rows": rows,
    }


def test_score_pair_compares_the_same_hours_and_marks_late_days():
    sources = load_sources()
    day = date(2026, 12, 1)
    truth = pd.Series(
        [10.0, 100.0, 10.0],
        index=pd.date_range("2026-12-02", periods=3, freq="h", tz=UTC),
    )
    early = datetime(2026, 12, 1, 7, 30, tzinfo=UTC)
    cand = _doc(day, [10.0, 90.0, 10.0], early, "candidate")
    live = _doc(day, [20.0, 50.0, 20.0], early, "v4")
    record = shadow.score_pair(cand, live, truth, sources)
    assert record["status"] == "scored"
    assert record["mae_candidate"] == pytest.approx(10 / 3, abs=1e-3)
    assert record["mae_v4"] == pytest.approx(70 / 3, abs=1e-3)
    late = _doc(day, [10.0, 90.0, 10.0], datetime(2026, 12, 1, 11, 0, tzinfo=UTC), "c")
    assert shadow.score_pair(late, live, truth, sources)["status"] == "late"
    assert shadow.score_pair(cand, live, truth.iloc[:2], sources) is None


def _cards(tmp_path: Path, n: int, candidate: float, battery: float) -> Path:
    out = tmp_path / "scorecard" / "median_mad"
    out.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        day = date(2027, 1, 1) + timedelta(days=i)
        v4 = 40 + rng.normal(0, 5)
        card = {
            "issue_day": day.isoformat(),
            "status": "scored",
            "mae_candidate": v4 - candidate + rng.normal(0, 0.5),
            "mae_v4": v4,
            "battery_eur_candidate": battery,
            "battery_eur_v4": 30.0,
        }
        (out / f"{day}.json").write_text(json.dumps(card), encoding="utf-8")
    return tmp_path


def test_the_rule_waits_for_sixty_days(tmp_path):
    records = _cards(tmp_path, shadow.DECISION_DAYS - 1, 5.0, 30.0)
    assert shadow.verdict(records, "median_mad")["verdict"] == "pending"


def test_a_clear_gain_beats_version_4_only_if_the_battery_holds(tmp_path):
    better = _cards(tmp_path / "a", 70, 5.0, 30.0)
    out = shadow.verdict(better, "median_mad")
    assert out["verdict"] == "beats version 4"
    assert out["days_scored"] == shadow.DECISION_DAYS
    worse_battery = _cards(tmp_path / "b", 70, 5.0, 29.0)
    assert shadow.verdict(worse_battery, "median_mad")["verdict"] == "version 4 stays"


def _wide_only(sources):
    return sources.model_copy(
        update={
            "sources": {
                **sources.sources,
                "openmeteo_ifs": sources.sources[shadow.WIDE_SOURCE],
            }
        }
    )


@pytest.mark.parametrize("candidate", shadow.CANDIDATES)
def test_issue_writes_the_candidate_beside_version_4(tmp_path, data, candidate):  # noqa: F811
    from tests.test_features_v2 import _weather

    dayahead, volumes, consumption = data
    last = dayahead["time_utc"].max()
    today = last.tz_convert(UTC).date() - timedelta(days=1)
    now = datetime(today.year, today.month, today.day, 7, 20, tzinfo=UTC)
    first_run = (last - pd.Timedelta(days=60)).replace(hour=12).to_pydatetime()
    sources = load_sources()
    weather = _weather(sources, first_run, 61)
    wide = _weather(_wide_only(sources), first_run, 61)
    args = (today, now, dayahead, volumes, consumption, weather, wide, sources)
    path = shadow.issue(tmp_path, candidate, *args)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert path.parent == tmp_path / "forecasts" / candidate
    assert doc["model"] == shadow.CANDIDATES[candidate]
    assert doc["wide_weather_run_utc"] == doc["weather_run_utc"]
    assert all(r["q10"] <= r["pred"] <= r["q90"] for r in doc["rows"])
    with pytest.raises(FileExistsError):
        shadow.issue(tmp_path, candidate, *args)
    late = now.replace(hour=11)
    with pytest.raises(LateIssueError):
        shadow.issue(tmp_path, candidate, today - timedelta(days=1), late, *args[2:])
    # Without the wide run the candidate does not issue on version 4's weather alone.
    with pytest.raises(RuntimeError, match="no wide weather run"):
        shadow.issue(tmp_path / "other", candidate, *args[:6], wide.iloc[0:0], sources)


def _shadow_step():
    spec = importlib.util.spec_from_file_location(
        "shadow_step", ROOT / "pipeline" / "10_shadow.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_failing_candidate_does_not_cost_the_other_its_day(tmp_path, monkeypatch):
    step = _shadow_step()
    issued = []

    def issue(records, candidate, *args):
        if candidate == "wide_weather":
            raise RuntimeError("no wide weather run")
        issued.append(candidate)
        return tmp_path / candidate

    monkeypatch.setattr(step, "issue", issue)
    monkeypatch.setattr(step, "load_source", lambda name: None)
    monkeypatch.setattr(step, "score_all", lambda *args: [])
    monkeypatch.setattr(step, "live_forecast_path", lambda day: tmp_path)
    seen = pd.DataFrame({"source": ["entsoe_load_forecast"]})
    monkeypatch.setattr(step, "publication_report", lambda *args: seen)
    monkeypatch.setattr("sys.argv", ["10_shadow.py", "--records", str(tmp_path)])
    # The step still fails, so the run turns red.
    with pytest.raises(SystemExit, match="wide_weather"):
        step.main()
    assert issued == ["weather_change"]
    assert (tmp_path / "verdict_wide_weather.json").exists()
    assert (tmp_path / "load_forecast_seen.csv").exists()


def test_the_record_is_committed_even_when_a_candidate_failed():
    text = (ROOT / ".github" / "workflows" / "shadow.yml").read_text(encoding="utf-8")
    steps = yaml.safe_load(text)["jobs"]["run"]["steps"]
    commit = next(s for s in steps if s.get("name") == "Commit the shadow record")
    run = next(s for s in steps if s.get("name") == "Run the candidates")
    assert run["id"] == "candidates"
    assert "steps.candidates.conclusion == 'failure'" in commit["if"]


def test_the_live_job_never_runs_the_shadow():
    assert "shadow" not in (ROOT / "src" / "prognos" / "live.py").read_text(
        encoding="utf-8"
    )
    daily = (ROOT / ".github" / "workflows" / "daily.yml").read_text(encoding="utf-8")
    assert "shadow" not in daily


def test_the_shadow_writes_only_to_its_own_branch_and_its_own_cache():
    text = (ROOT / ".github" / "workflows" / "shadow.yml").read_text(encoding="utf-8")
    steps = yaml.safe_load(text)["jobs"]["run"]["steps"]
    uses = [s.get("uses", "") for s in steps]
    assert "actions/cache@v4" not in uses
    assert "actions/cache/restore@v4" in uses
    # The only cache it saves is the wide weather, under a key the daily
    # workflow's restore (prefix raw-) can never pick up.
    saves = [s for s in steps if s.get("uses") == "actions/cache/save@v4"]
    assert len(saves) == 1
    assert saves[0]["with"]["path"] == "data/raw/openmeteo_ifs_wide"
    assert not saves[0]["with"]["key"].startswith("raw-")
    commit = next(s for s in steps if s.get("name") == "Commit the shadow record")
    assert commit["working-directory"] == "records"
    assert "HEAD:shadow" in commit["run"]


def test_averaging_trains_each_fold_only_on_earlier_days(monkeypatch):
    seen = []

    class Constant:
        def __init__(self, value):
            self.value = value

        def predict(self, x):
            return np.full(len(x), self.value)

    def fake_train(frame, features, target):
        seen.append(frame["issue_day"].max())
        return Constant(10.0)

    def fake_fit(frame, features, target, refit=False):
        seen.append(frame["issue_day"].max())
        return type("F", (), {"booster": Constant(20.0)})()

    monkeypatch.setattr(shadow, "_train", fake_train)
    monkeypatch.setattr(shadow, "fit", fake_fit)
    days = pd.date_range("2024-01-01", periods=200, freq="D").date
    frame = pd.DataFrame(
        {
            "issue_day": np.repeat(days, 2),
            "target_utc": np.arange(400),
            "price": 15.0,
            "price_lag1d": 15.0,
            "price_lag7d": 15.0,
        }
    )
    run = shadow.averaged_backtest(frame, days[150], days[164])
    assert run["issue_day"].min() == days[150]
    assert max(seen) < days[164]
    assert run["pred_avg_112"].eq(15.0).all()
    assert run["pred_avg_56_112"].round(6).eq(round(40 / 3, 6)).all()


def test_wide_weather_joins_beside_version_4s_weather_without_overwriting():
    from tests.test_features_v2 import _weather

    sources = load_sources()
    wide_only = _wide_only(sources)
    first_run = datetime(2025, 1, 1, 12, tzinfo=UTC)
    weather = _weather(wide_only, first_run, 3)
    day = date(2025, 1, 3)
    frame = pd.DataFrame(
        {
            "issue_day": day,
            "target_utc": pd.date_range(
                "2025-01-03 23:00", periods=24, freq="h", tz=UTC
            ),
            "ws100_mean": 1.0,
        }
    )
    out = shadow.add_wide_weather(frame, weather, sources)
    assert out["ws100_mean"].eq(1.0).all()
    assert "w_ws100_de_bight" in out.columns
    assert "avail_w_ws100_de_bight" in out.columns
    assert out["w_ws100_mean"].notna().all()
    # The run of 12 UTC the day before issue, public seven hours later.
    assert (out["avail_w_ws100_mean"] == pd.Timestamp("2025-01-02 19:00", tz=UTC)).all()


def _the_xml(days: dict[str, float]) -> bytes:
    items = "".join(
        f"<PricesEnergyImbalance><Gasday>{d}</Gasday>"
        f"<VTPDailyAveragePrice>{p}</VTPDailyAveragePrice>"
        "<Unit>EUR/MWh</Unit></PricesEnergyImbalance>"
        for d, p in days.items()
    )
    return f"<PricesEnergyImbalance>{items}</PricesEnergyImbalance>".encode()


def test_a_gas_day_runs_from_six_to_six_german_time():
    from prognos.fetch import parse_the

    frame = parse_the(_the_xml({"2025-01-15": 40.0, "2025-07-15": 35.0}))
    assert frame["gas_vtp"].tolist() == [40.0, 35.0]
    # 06:00 CET is 05:00 UTC in winter, 06:00 CEST is 04:00 UTC in summer.
    assert frame["time_utc"].dt.hour.tolist() == [5, 4]
    assert (frame["end_utc"] - frame["time_utc"]).dt.days.tolist() == [1, 1]


def test_only_successful_general_allowance_auctions_count(tmp_path):
    from prognos.fetch import parse_eex

    head = [[None] * 7 for _ in range(5)]
    cols = [None, "Date", "Time", "Auction Name", "Contract", "Status", "Price"]
    rows = [
        [None, "2025-03-03", "11:00", "EU", "T3PA", "successful", 70.0],
        [None, "2025-03-03", "11:00", "DE", "T3PA", "successful", 72.0],
        [None, "2025-03-04", "11:00", "EUAA", "EAA3", "successful", 99.0],
        [None, "2025-03-05", "11:00", "EU", "T3PA", "cancelled", 99.0],
    ]
    path = tmp_path / "eua.xlsx"
    pd.DataFrame([*head, cols, *rows]).to_excel(path, header=False, index=False)
    frame = parse_eex(path.read_bytes())
    assert frame["eua_auction"].tolist() == [71.0]
    assert frame["time_utc"].iloc[0] == pd.Timestamp("2025-03-02 23:00", tz="UTC")


def test_fuel_prices_are_the_newest_public_at_the_issue_time():
    sources = load_sources()
    days = [date(2025, 3, d) for d in range(3, 8)]  # Monday 3 to Friday 7 March
    issue = pd.DataFrame(
        {
            "issue_day": days,
            "issue_utc": pd.to_datetime(
                [datetime(d.year, d.month, d.day, 9, tzinfo=UTC) for d in days]
            ),
        }
    )
    gas_days = [date(2025, 3, d) for d in range(1, 8)]
    gas = pd.DataFrame(
        {
            "end_utc": pd.to_datetime(
                [datetime(d.year, d.month, d.day, 5, tzinfo=UTC) for d in gas_days]
            )
            + pd.Timedelta(days=1),
            "gas_vtp": [float(d.day) for d in gas_days],
        }
    )
    # Auctions on Monday 3 and Thursday 6 March only.
    eua = pd.DataFrame(
        {
            "end_utc": pd.to_datetime(
                ["2025-03-03 23:00", "2025-03-06 23:00"], utc=True
            ),
            "eua_auction": [3.0, 6.0],
        }
    )
    out = shadow.add_fuel(issue, {"the_gas": gas, "eex_eua": eua}, sources)
    # The gas day two days before the issue day.
    assert out["gas_vtp"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    # The last auction on or before the day before, carried forward.
    assert out["eua_auction"].tolist()[1:] == [3.0, 3.0, 3.0, 6.0]
    assert np.isnan(out["eua_auction"].iloc[0])
    assert (out["avail_gas_vtp"] <= out["issue_utc"]).all()
    assert (out["avail_eua_auction"].dropna() <= out["issue_utc"][1:]).all()


def test_the_fuel_prices_are_never_committed():
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/raw/*" in ignore
    assert not any(line.startswith("!data/raw/the_gas") for line in ignore)
    assert not any(line.startswith("!data/raw/eex_eua") for line in ignore)


def test_the_gas_history_is_one_request_cut_into_months(tmp_path, monkeypatch):
    from prognos import fetch

    urls = []

    def download(url):
        urls.append(url)
        return _the_xml({"2022-10-01": 160.0, "2022-10-31": 120.0, "2022-11-01": 90.0})

    monkeypatch.setattr(fetch, "RAW_DIR", tmp_path)
    monkeypatch.setattr(fetch, "_download", download)
    fetch.fetch_source("the_gas", load_sources(), today=date(2022, 11, 2))
    assert set(urls) == {
        "https://api.tradinghub.eu/api/dataexport/xmlexport/PricesEnergyImbalance"
        "?startDate=2022-10-01&endDate=2022-11-02"
    }
    files = sorted((tmp_path / "the_gas").glob("*.parquet"))
    assert [len(pd.read_parquet(f)) for f in files] == [2, 1]
    # A later run asks only from the first month still open.
    urls.clear()
    fetch.fetch_source("the_gas", load_sources(), today=date(2022, 11, 20))
    assert all("startDate=2022-11-01" in u for u in urls)


def test_prices_used_by_permission_are_fetched_only_by_name():
    from prognos.fetch import ON_REQUEST

    assert ON_REQUEST == {shadow.GAS_SOURCE, shadow.EUA_SOURCE}
    code = (ROOT / "pipeline" / "01_fetch.py").read_text(encoding="utf-8")
    assert "if n not in ON_REQUEST" in code


def _change_frame(day: date, sources) -> pd.DataFrame:
    from prognos.features import add_calendar, target_frame

    frame = add_calendar(target_frame(day - timedelta(days=1), day, sources), sources)
    hours = frame["hour_local"]
    frame["price_lag1d"] = 100.0 * frame["issue_day"].map(lambda d: d.day) + hours
    frame["avail_price_lag1d"] = pd.Timestamp(day - timedelta(days=2), tz=UTC)
    return frame


def test_wind_power_is_zero_below_cut_in_and_one_from_rated_speed():
    ms = pd.Series([0.0, 3.0, 8.0, 12.5, 30.0])
    out = shadow.wind_power(ms * 3.6)
    assert out.iloc[[0, 1, 3, 4]].tolist() == pytest.approx([0, 0, 1, 1])
    assert out.iloc[2] == pytest.approx((8**3 - 27) / (12.5**3 - 27))


def test_the_weather_change_takes_both_days_from_one_run():
    from tests.test_features_v2 import _weather

    sources = load_sources()
    first_run = datetime(2025, 6, 1, 12, tzinfo=UTC)
    # Every run is offset by its number, so a value tells which run it is from.
    weather = {
        "openmeteo_ifs": _weather(sources, first_run, 5),
        shadow.WIDE_SOURCE: _weather(_wide_only(sources), first_run, 5),
    }
    frame = _change_frame(date(2025, 6, 4), sources)
    out = shadow.add_weather_change(frame, weather, sources)
    row = out[out["issue_day"] == date(2025, 6, 4)].iloc[0]
    # 2025-06-04 00:00 local is 10 hours into the run of 2025-06-03, number 2.
    assert row["t2m_se4_today"] == pytest.approx(10 + 2)
    # The same run a day later is 24 higher; two runs would give 25 or 23.
    changes = out.filter(regex="^(t2m|rad).*_change(_day)?$")
    assert changes.shape[1] == 12
    assert changes.eq(24.0).all().all()
    added = [c for c in out.columns if c not in frame.columns]
    assert len([c for c in added if not c.startswith("avail_")]) == 27
    run_public = pd.Timestamp("2025-06-03 19:00", tz=UTC)
    assert all(row[c] == run_public for c in added if c.startswith("avail_"))


def test_the_weather_change_averages_only_its_own_points():
    from tests.test_features_v2 import _weather

    sources = load_sources()
    first_run = datetime(2025, 6, 1, 12, tzinfo=UTC)
    wide = _weather(_wide_only(sources), first_run, 4)
    wide.loc[wide["point"].str.startswith("se3_"), "temperature_2m"] = 7.0
    weather = {"openmeteo_ifs": _weather(sources, first_run, 4)}
    weather[shadow.WIDE_SOURCE] = wide
    frame = _change_frame(date(2025, 6, 4), sources)
    out = shadow.add_weather_change(frame, weather, sources)
    assert out["t2m_se3_today"].eq(7.0).all()
    assert out["t2m_se3_change"].eq(0.0).all()
    assert out["t2m_dk1_de_change"].eq(24.0).all()


def test_late_prices_are_the_issue_days_own_and_the_same_on_every_row():
    sources = load_sources()
    out = shadow.add_late_prices(_change_frame(date(2025, 6, 4), sources))
    for day, rows in out.groupby("issue_day"):
        for hour in shadow.LATE_HOURS:
            assert rows[f"price_today_{hour}"].eq(100.0 * day.day + hour).all()
    assert (out["avail_price_today_23"] == out["avail_price_lag1d"]).all()


def test_the_new_columns_do_not_read_the_target():
    from tests.test_features_v2 import _weather

    sources = load_sources()
    first_run = datetime(2025, 6, 1, 12, tzinfo=UTC)
    weather = {
        "openmeteo_ifs": _weather(sources, first_run, 4),
        shadow.WIDE_SOURCE: _weather(_wide_only(sources), first_run, 4),
    }
    frame = _change_frame(date(2025, 6, 4), sources)
    built = [
        shadow.add_late_prices(
            shadow.add_weather_change(frame.assign(price=price), weather, sources)
        ).drop(columns="price")
        for price in (1.0, 9999.0)
    ]
    pd.testing.assert_frame_equal(*built)
