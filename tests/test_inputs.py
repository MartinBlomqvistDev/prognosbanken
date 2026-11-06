from datetime import UTC, date, datetime, timedelta

import httpx
import pandas as pd
import pytest

from prognos.config import load_sources
from prognos.inputs import keep_first_seen, parse_entsoe, parse_openmeteo, run_utc_for

OPENMETEO_BODY = b"""[
 {"latitude":55.57,"longitude":12.94,"utc_offset_seconds":0,
  "hourly_units":{"time":"iso8601","temperature_2m":"\xc2\xb0C","wind_speed_100m":"km/h"},
  "hourly":{"time":["2024-06-01T12:00","2024-06-01T13:00"],
            "temperature_2m":[15.1,15.4],"wind_speed_100m":[null,30.2]}},
 {"latitude":55.0,"longitude":13.1,"utc_offset_seconds":0,
  "hourly_units":{"time":"iso8601","temperature_2m":"\xc2\xb0C","wind_speed_100m":"km/h"},
  "hourly":{"time":["2024-06-01T12:00","2024-06-01T13:00"],
            "temperature_2m":[14.0,14.2],"wind_speed_100m":[40.0,41.0]}}
]"""

PUBLICATION_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Publication_MarketDocument
 xmlns="urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3">
  <mRID>x</mRID>
  <createdDateTime>2026-10-29T18:49:09Z</createdDateTime>
  <TimeSeries>
    <mRID>1</mRID>
    <curveType>A03</curveType>
    <Period>
      <timeInterval><start>2024-02-29T23:00Z</start><end>2024-03-01T02:00Z</end></timeInterval>
      <resolution>PT60M</resolution>
      <Point><position>1</position><price.amount>10.5</price.amount></Point>
      <Point><position>3</position><price.amount>12.0</price.amount></Point>
    </Period>
  </TimeSeries>
  <TimeSeries>
    <mRID>2</mRID>
    <curveType>A01</curveType>
    <Period>
      <timeInterval><start>2024-03-01T02:00Z</start><end>2024-03-01T02:30Z</end></timeInterval>
      <resolution>PT15M</resolution>
      <Point><position>1</position><price.amount>20.0</price.amount></Point>
      <Point><position>2</position><price.amount>21.0</price.amount></Point>
    </Period>
  </TimeSeries>
</Publication_MarketDocument>"""

GENERATION_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
  <TimeSeries>
    <mRID>1</mRID>
    <MktPSRType><psrType>B19</psrType></MktPSRType>
    <Period>
      <timeInterval><start>2026-10-30T00:00Z</start><end>2026-10-30T00:30Z</end></timeInterval>
      <resolution>PT15M</resolution>
      <Point><position>1</position><quantity>532.4</quantity></Point>
      <Point><position>2</position><quantity>530.6</quantity></Point>
    </Period>
  </TimeSeries>
</GL_MarketDocument>"""

RESERVOIR_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<GL_MarketDocument xmlns="urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0">
  <TimeSeries>
    <Period>
      <timeInterval><start>2026-09-27T22:00Z</start><end>2026-10-11T22:00Z</end></timeInterval>
      <resolution>P7D</resolution>
      <Point><position>1</position><quantity>24956000</quantity></Point>
      <Point><position>2</position><quantity>25250000</quantity></Point>
    </Period>
  </TimeSeries>
</GL_MarketDocument>"""

NO_DATA_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<Acknowledgement_MarketDocument
 xmlns="urn:iec62325.351:tc57wg16:451-1:acknowledgementdocument:8:1">
  <Reason><code>999</code><text>No matching data found for Data item X</text></Reason>
</Acknowledgement_MarketDocument>"""

SEEN = datetime(2026, 10, 29, 7, 20, tzinfo=UTC)


def test_parse_openmeteo_one_row_per_point_and_hour():
    run = datetime(2024, 6, 1, 12, tzinfo=UTC)
    frame = parse_openmeteo(OPENMETEO_BODY, ["malmo", "kriegers_flak"], run)
    assert len(frame) == 4
    assert set(frame["point"]) == {"malmo", "kriegers_flak"}
    assert (frame["run_utc"] == pd.Timestamp(run)).all()
    row = frame[
        (frame["point"] == "malmo")
        & (frame["time_utc"] == pd.Timestamp("2024-06-01T13:00Z"))
    ]
    assert row["wind_speed_100m"].item() == pytest.approx(30.2)
    assert frame["wind_speed_100m"].isna().sum() == 1


def test_parse_openmeteo_rejects_point_count_mismatch():
    with pytest.raises(ValueError):
        parse_openmeteo(
            OPENMETEO_BODY, ["only_one"], datetime(2024, 6, 1, 12, tzinfo=UTC)
        )


def test_parse_entsoe_fills_a03_gaps_and_mixes_resolutions():
    frame = parse_entsoe(PUBLICATION_XML, "DE_LU", SEEN)
    hourly = frame[frame["resolution_minutes"] == 60]
    assert list(hourly["value"]) == [10.5, 10.5, 12.0]  # position 2 holds position 1
    assert hourly["time_utc"].iloc[0] == pd.Timestamp("2024-02-29T23:00Z")
    quarter = frame[frame["resolution_minutes"] == 15]
    assert list(quarter["value"]) == [20.0, 21.0]
    assert (frame["zone"] == "DE_LU").all()
    assert (frame["first_seen_utc"] == pd.Timestamp(SEEN)).all()


def test_parse_entsoe_generation_and_weekly_reservoir():
    gen = parse_entsoe(GENERATION_XML, "SE4", SEEN, "wind_onshore")
    assert list(gen["psr_type"]) == ["wind_onshore", "wind_onshore"]
    assert gen["value"].iloc[1] == pytest.approx(530.6)
    res = parse_entsoe(RESERVOIR_XML, "SE", SEEN)
    assert list(res["time_utc"]) == [
        pd.Timestamp("2026-09-27T22:00Z"),
        pd.Timestamp("2026-10-04T22:00Z"),
    ]
    assert res["resolution_minutes"].iloc[0] == 10080


def test_parse_entsoe_no_data_is_empty_and_other_acks_raise():
    assert parse_entsoe(NO_DATA_XML, "SE4", SEEN).empty
    other = NO_DATA_XML.replace(
        b"No matching data found for Data item X", b"Token invalid"
    )
    with pytest.raises(ValueError):
        parse_entsoe(other, "SE4", SEEN)


def test_keep_first_seen_keeps_the_earlier_stamp_and_newer_value():
    old = parse_entsoe(GENERATION_XML, "SE4", SEEN, "wind_onshore")
    later = SEEN.replace(hour=13)
    new = parse_entsoe(
        GENERATION_XML.replace(b"530.6", b"999.0"), "SE4", later, "wind_onshore"
    )
    merged = keep_first_seen(new, old)
    assert len(merged) == 2
    assert (merged["first_seen_utc"] == pd.Timestamp(SEEN)).all()
    assert merged["value"].iloc[1] == pytest.approx(999.0)
    assert keep_first_seen(pd.DataFrame(), old).equals(old)


def test_the_run_before_the_rules_reaches_the_end_of_the_target_day():
    sources = load_sources()
    source = sources.sources["openmeteo_ifs"]
    # Target 25 October 2026, the 25-hour day, ends latest in UTC.
    older = run_utc_for(date(2026, 10, 24), source) - timedelta(days=1)
    last_hour = older + timedelta(hours=source.forecast_days * 24 - 1)
    assert last_hour >= datetime(2026, 10, 25, 23, tzinfo=sources.tz).astimezone(UTC)


def test_run_for_issue_day_is_noon_the_day_before():
    source = load_sources().sources["openmeteo_ifs"]
    assert run_utc_for(date(2026, 10, 30), source) == datetime(
        2026, 10, 29, 12, tzinfo=UTC
    )


def test_an_entsoe_error_never_shows_the_token(monkeypatch):
    from prognos import inputs

    monkeypatch.setenv("ENTSOE_TOKEN", "not-a-real-token")
    monkeypatch.setattr(inputs.time_module, "sleep", lambda seconds: None)
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(RuntimeError) as error:
        inputs._entsoe_get(client, "https://web-api.tp.entsoe.eu/api", {"a": "b"})
    assert "401" in str(error.value)
    assert "not-a-real-token" not in str(error.value)
