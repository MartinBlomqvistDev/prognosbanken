"""Row contracts for every source. Mutations fail loudly.

All timestamps are UTC and mark the start of the interval. Values are in the
unit the source publishes; conversions happen in the feature step, never here.
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator


class _Row(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


def _require_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must carry a timezone")
    return value


class EsettPrice(_Row):
    """One quarter hour of single-balance prices for one MBA, EUR/MWh."""

    timestampUTC: datetime
    mba: str
    imblSalesPrice: float | None
    imblPurchasePrice: float | None
    upRegPrice: float | None
    downRegPrice: float | None
    mainDirRegPowerPerMBA: float | None
    imblSpotDifferencePrice: float | None

    _utc = field_validator("timestampUTC")(_require_utc)


class EsettVolume(_Row):
    """Settled production per type for one quarter hour, MWh."""

    timestampUTC: datetime
    mba: str
    hydro: float | None
    nuclear: float | None
    solar: float | None
    thermal: float | None
    wind: float | None
    windOffshore: float | None
    energyStorage: float | None
    other: float | None
    total: float | None

    _utc = field_validator("timestampUTC")(_require_utc)


class EsettConsumption(_Row):
    """Settled consumption for one quarter hour, MWh, negative sign at source."""

    timestampUTC: datetime
    mba: str
    flex: float | None
    metered: float | None
    profiled: float | None
    total: float | None

    _utc = field_validator("timestampUTC")(_require_utc)


class DayAheadPrice(_Row):
    """One day-ahead interval from elprisetjustnu.se."""

    SEK_per_kWh: float
    EUR_per_kWh: float
    time_start: datetime
    time_end: datetime

    _start = field_validator("time_start")(_require_utc)
    _end = field_validator("time_end")(_require_utc)


class MfrrEnergyRow(_Row):
    """One hour of the mFRR energy activation market for one area."""

    period_utc: datetime
    area: str = Field(min_length=3)
    up_volume_sa_mw: float | None
    up_volume_da_mw: float | None
    up_price: float | None
    down_volume_sa_mw: float | None
    down_volume_da_mw: float | None
    down_price: float | None
    published_utc: datetime

    _p = field_validator("period_utc")(_require_utc)
    _q = field_validator("published_utc")(_require_utc)


class OpenMeteoLocation(_Row):
    """One location of a multi-location Open-Meteo reply; ``hourly`` has the series."""

    latitude: float
    longitude: float
    hourly: dict[str, list[float | None] | list[str]]


class EntsoeRow(_Row):
    """One interval of one ENTSO-E time series for one zone."""

    time_utc: datetime
    zone: str = Field(min_length=2)
    psr_type: str | None
    resolution_minutes: int = Field(gt=0)
    value: float
    first_seen_utc: datetime

    _t = field_validator("time_utc")(_require_utc)
    _s = field_validator("first_seen_utc")(_require_utc)


ESETT_PRICES = TypeAdapter(list[EsettPrice])
ESETT_VOLUMES = TypeAdapter(list[EsettVolume])
ESETT_CONSUMPTION = TypeAdapter(list[EsettConsumption])
DAYAHEAD_PRICES = TypeAdapter(list[DayAheadPrice])
MFRR_ROWS = TypeAdapter(list[MfrrEnergyRow])
OPENMETEO_LOCATIONS = TypeAdapter(list[OpenMeteoLocation])
ENTSOE_ROWS = TypeAdapter(list[EntsoeRow])
