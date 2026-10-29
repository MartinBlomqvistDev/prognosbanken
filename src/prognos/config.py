"""Typed, validated source configuration.

Every source carries an availability rule. The rule says when a value for an
interval is treated as public, and the leakage test in the feature step
enforces it over every row.
"""

import os
from datetime import date, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "sources.yaml"
ENV_PATH = ROOT / ".env"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LagHours(_Strict):
    """Public a fixed number of hours after the interval ends."""

    kind: Literal["lag_hours"]
    hours: float = Field(ge=0)


class PublishedAtLocal(_Strict):
    """Public at a wall-clock time on a day relative to the delivery day."""

    kind: Literal["published_at_local"]
    day_offset: int
    time: time


class PublicationColumn(_Strict):
    """Public at the timestamp the source itself prints on each row."""

    kind: Literal["publication_column"]
    column: str = Field(min_length=1)


class RunLagHours(_Strict):
    """Public a fixed number of hours after a forecast run's initialisation."""

    kind: Literal["run_lag_hours"]
    hours: float = Field(ge=0)


Availability = LagHours | PublishedAtLocal | PublicationColumn | RunLagHours


class Point(_Strict):
    lat: float
    lon: float


class Source(_Strict):
    url: str = Field(min_length=1)
    availability: Availability = Field(discriminator="kind")
    note: str = Field(min_length=1)
    mba: str | None = None
    resolution_minutes: int | None = Field(default=None, gt=0)
    first_day: date | None = None
    constraint_area_id: int | None = None
    # Open-Meteo single runs
    model: str | None = None
    run_hour_utc: int | None = Field(default=None, ge=0, le=23)
    run_day_offset: int | None = Field(default=None, le=0)
    forecast_days: int | None = Field(default=None, gt=0)
    points: dict[str, Point] | None = None
    variables: list[str] | None = None
    # ENTSO-E
    document_type: str | None = None
    process_type: str | None = None
    psr_types: dict[str, str] | None = None
    zones: dict[str, str] | None = None


class Sources(_Strict):
    issue_time_local: time
    gate_closure_local: time
    model_version: int = Field(ge=1)
    timezone: str = Field(min_length=1)
    area: str = Field(min_length=1)
    history_start: date
    sources: dict[str, Source]

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


def load_env(path: Path = ENV_PATH) -> None:
    """Put ``KEY=VALUE`` lines of ``.env`` into the environment, never overriding."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


def load_sources(path: Path = CONFIG_PATH) -> Sources:
    """Load and validate the source configuration.

    Args:
        path: YAML file to read.

    Returns:
        The validated configuration.
    """
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Sources.model_validate(raw)
