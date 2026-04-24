"""Class to log informations and display them at the end."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime
    from typing import Any

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


class Loggable:
    """A class to inherit from to log informations."""

    def log(
        self,
        key: str,
        *,
        value: float | bool | datetime | tuple,
    ) -> None:
        """Append a value inside the list key.

        Parameters
        ----------
        key : str
            Name of the list.

        value : float | bool | datetime | tuple
            Value to append.

        """
        # getattr allows to have one method for all lists, not one per list
        getattr(self, key).append(value)


@dataclass
class States(Loggable):
    """A dataclass for storing states information."""

    timestamps: list[datetime] = field(default_factory=list)
    ra: list[float] = field(default_factory=list)
    dec: list[float] = field(default_factory=list)
    alt: list[float] = field(default_factory=list)
    az: list[float] = field(default_factory=list)
    ra_rate: list[float] = field(default_factory=list)
    dec_rate: list[float] = field(default_factory=list)


@dataclass
class Errors(Loggable):
    """A dataclass for storing errors information."""

    timestamps: list[datetime] = field(default_factory=list)
    ra: list[float] = field(default_factory=list)
    dec: list[float] = field(default_factory=list)


@dataclass
class Commands(Loggable):
    """A dataclass for storing closed-loop commands information."""

    timestamps_ra: list[datetime] = field(default_factory=list)
    timestamps_dec: list[datetime] = field(default_factory=list)
    ra_rate: list[float] = field(default_factory=list)
    dec_rate: list[float] = field(default_factory=list)


@dataclass
class ImageAnalysis(Loggable):
    """A dataclass for storing image analysis information."""

    timestamps: list[datetime] = field(default_factory=list)
    estimated_sat_pos: list[tuple] = field(default_factory=list)
    roi_frame: list[tuple] = field(default_factory=list)
    offset_roi: list[tuple] = field(default_factory=list)
    take_when_target_reached: list[bool] = field(default_factory=list)
    files: list[str] = field(default_factory=list)


@dataclass
class Log:
    """A dataclass for logging informations about the run.

    Methods
    -------
    log(self, key: str, value) -> None
        log value inside the list named key.

    """

    csts: Any = None

    telescope: States = field(default_factory=States)
    tle_satellite: States = field(default_factory=States)
    open_loop_errors: Errors = field(default_factory=Errors)
    closed_loop_errors: Errors = field(default_factory=Errors)
    closed_loop_commands: Commands = field(default_factory=Commands)
    image_analysis: ImageAnalysis = field(default_factory=ImageAnalysis)
