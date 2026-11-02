from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import httpx
import pytest

from prognos import fetch as fetch_module
from prognos.fetch import (
    PATIENT_ATTEMPTS,
    PATIENT_PAUSE_SECONDS,
    fetch_patiently,
    is_complete,
    months_between,
    parse_dayahead,
    parse_esett,
    parse_mimer_mfrr,
)

TZ = ZoneInfo("Europe/Stockholm")

ESETT_PRICE_BODY = b"""[
 {"timestamp":"2026-10-24T02:00:00","timestampUTC":"2026-10-24T00:00:00Z","mba":"SE4",
  "imblSalesPrice":1.53,"imblPurchasePrice":1.53,"upRegPrice":23.89,"downRegPrice":1.53,
  "mainDirRegPowerPerMBA":-1.00,"imblSpotDifferencePrice":-22.36,"upRegPriceFrrA":null,
  "downRegPriceFrrA":null,"valueOfAvoidedActivation":null,"incentivisingComponent":null},
 {"timestamp":"2026-10-24T02:15:00","timestampUTC":"2026-10-24T00:15:00Z","mba":"SE4",
  "imblSalesPrice":8.11,"imblPurchasePrice":8.11,"upRegPrice":20.52,"downRegPrice":8.11,
  "mainDirRegPowerPerMBA":-1.00,"imblSpotDifferencePrice":-12.41,"upRegPriceFrrA":null,
  "downRegPriceFrrA":null,"valueOfAvoidedActivation":null,"incentivisingComponent":null}
]"""

DAYAHEAD_BODY = b"""[
 {"SEK_per_kWh":0.0534,"EUR_per_kWh":0.0048,"EXR":11.125947,
  "time_start":"2026-10-26T00:00:00+01:00","time_end":"2026-10-26T00:15:00+01:00"},
 {"SEK_per_kWh":0.14564,"EUR_per_kWh":0.01309,"EXR":11.125947,
  "time_start":"2026-10-26T00:15:00+01:00","time_end":"2026-10-26T00:30:00+01:00"}
]"""

MIMER_BODY = (
    "﻿Period;Elområde;mFRR Upp Volym SA (MW);mFRR Upp Volym DA (MW);mFRR Upp Pris;"
    "mFRR Ner Volym SA (MW);mFRR Ner Volym DA (MW);mFRR Ner Pris;"
    "Publiceringstidpunkt;\n"
    "2026-10-19 00:00;SN1;0;0;64,770;36;0;1,530;2026-10-21 21:56\n"
    "2026-10-19 00:00;SN4;65;0;156,500;0;0;117,650;2026-10-21 21:56\n"
    "Summa;\n"
)


def test_parse_esett_prices_is_utc_and_sorted():
    frame = parse_esett(ESETT_PRICE_BODY, "esett_prices")
    assert list(frame["time_utc"]) == [
        datetime(2026, 10, 24, 0, 0, tzinfo=UTC),
        datetime(2026, 10, 24, 0, 15, tzinfo=UTC),
    ]
    assert frame.loc[1, "imblSalesPrice"] == pytest.approx(8.11)
    assert "timestamp" not in frame.columns


def test_parse_esett_empty_body():
    assert parse_esett(b"[]", "esett_volumes").empty


def test_parse_dayahead_converts_to_utc_and_mwh():
    frame = parse_dayahead(DAYAHEAD_BODY)
    assert frame.loc[0, "time_utc"] == datetime(2026, 10, 25, 23, 0, tzinfo=UTC)
    assert frame.loc[0, "eur_per_mwh"] == pytest.approx(4.8)
    assert frame.loc[1, "sek_per_mwh"] == pytest.approx(145.64)


def test_parse_mimer_handles_bom_decimal_comma_and_local_time():
    frame = parse_mimer_mfrr(MIMER_BODY, TZ)
    assert len(frame) == 2
    se4 = frame[frame["area"] == "SE4"].iloc[0]
    assert se4["up_price"] == pytest.approx(156.5)
    assert se4["down_price"] == pytest.approx(117.65)
    # 2026-10-19 00:00 CEST is 2026-10-18 22:00 UTC
    assert se4["time_utc"] == datetime(2026, 10, 18, 22, 0, tzinfo=UTC)
    assert se4["published_utc"] == datetime(2026, 10, 21, 19, 56, tzinfo=UTC)


def test_parse_mimer_rejects_unknown_header():
    with pytest.raises(ValueError):
        parse_mimer_mfrr("Period;Other;\n2026-01-01 00:00;x\n", TZ)


def test_months_between_and_completeness():
    months = list(months_between(date(2025, 11, 15), date(2026, 2, 3)))
    assert months == [
        date(2025, 11, 1),
        date(2025, 12, 1),
        date(2026, 1, 1),
        date(2026, 2, 1),
    ]
    assert not is_complete(date(2026, 2, 1), date(2026, 2, 28))
    assert not is_complete(date(2026, 1, 1), date(2026, 2, 1))
    assert not is_complete(date(2026, 1, 1), date(2026, 2, 10))
    assert is_complete(date(2026, 1, 1), date(2026, 2, 11))


def test_fetch_patiently_waits_out_an_outage(monkeypatch):
    calls = []
    pauses = []

    def flaky(name, sources, force=False):
        calls.append(name)
        if len(calls) < PATIENT_ATTEMPTS:
            raise RuntimeError("handshake timed out")
        return ["written"]

    monkeypatch.setattr(fetch_module, "fetch_source", flaky)
    monkeypatch.setattr(fetch_module.time, "sleep", pauses.append)
    assert fetch_patiently("openmeteo_ifs", None) == ["written"]
    assert pauses == [PATIENT_PAUSE_SECONDS] * (PATIENT_ATTEMPTS - 1)


def test_fetch_patiently_gives_up_after_the_last_attempt(monkeypatch):
    calls = []

    def down(name, sources, force=False):
        calls.append(name)
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(fetch_module, "fetch_source", down)
    monkeypatch.setattr(fetch_module.time, "sleep", lambda _: None)
    with pytest.raises(httpx.ConnectError):
        fetch_patiently("openmeteo_ifs", None)
    assert len(calls) == PATIENT_ATTEMPTS
