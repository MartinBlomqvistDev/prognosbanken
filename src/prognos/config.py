"""Typed, validated source configuration.

Every source carries an availability rule. The rule says when a value for an
interval is treated as public, and the leakage test in the feature step
enforces it over every row.
"""

from datetime import date, time
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "sources.yaml"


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


Availability = LagHours | PublishedAtLocal | PublicationColumn


class Source(_Strict):
    url: str = Field(min_length=1)
    availability: Availability = Field(discriminator="kind")
    note: str = Field(min_length=1)
    mba: str | None = None
    resolution_minutes: int | None = Field(default=None, gt=0)
    first_day: date | None = None
    constraint_area_id: int | None = None


class Sources(_Strict):
    issue_time_local: time
    gate_closure_local: time
    timezone: str = Field(min_length=1)
    area: str = Field(min_length=1)
    history_start: date
    sources: dict[str, Source]

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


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
