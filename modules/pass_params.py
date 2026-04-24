"""Module to fetch and compute satellite pass parameters asynchronously."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

    from skyfield.timelib import Time

import logging
from datetime import timedelta

import aiohttp
import numpy as np
import requests
from skyfield.api import load
from skyfield.framelib import ICRS
from skyfield.sgp4lib import EarthSatellite

logger = logging.getLogger(__name__)


async def fetch_sat(csts: argparse.Namespace) -> None:
    """Fetch satellite OMM (eventually construct the simulated true satellite OMM).

    This functions tries to fetch TLE/OMM data from celestrak.org database, and constructs
    EarthSatellite object from this data. If using a simulated camera, it constructs a
    perturbed satellite orbital data by adding small perturbations to orbital data. It can
    also fetch the orbital data from a local .tle file provided by user instead of NORAD ID.

    Raises
    ------
    FileNotFoundError
        If there exists no orbital data for the provided NORAD ID.

    requests.exceptions.RequestException
        If the asynchronous http request failed.

    ValueError
        If one of the fields has inappropriate data.

    IndexError
        If one field of the OMM data does not exist.

    """
    try:
        # Case 1 : The user has provided a NORAD ID, the OMM needs to be fetched from website.
        if csts.NORAD_ID is not None:
            url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={csts.NORAD_ID}&FORMAT=JSON"
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as sess:
                async with sess.get(url) as resp:
                    resp.raise_for_status()
                    elements = await resp.json()
            if not elements:
                msg = f"No OMM data returned for NORAD : {csts.NORAD_ID}"
                raise FileNotFoundError(msg)
            logger.info("Fetched OMM data for NORAD : %s", str(csts.NORAD_ID))
            element_dict = elements[0]
            satellite_pos = EarthSatellite.from_omm(csts.TS, element_dict)
            # To simulate a slightly stale OMM (i.e self.satellite_pos is not the ground
            # truth OMM), we can generate a perturbed OMM that will represent the actual
            # satellite orbital data. On the simulated image the satellite will then appear
            # where this self.true_satellite_pos data indicates.
            if csts.SIMULATED_CAMERA:
                true_element_dict = element_dict.copy()
                true_element_dict["MEAN_ANOMALY"] = element_dict[
                    "MEAN_ANOMALY"
                ] + np.random.default_rng().uniform(0, 0.01)  # in degrees
                true_element_dict["INCLINATION"] = element_dict[
                    "INCLINATION"
                ] + np.random.default_rng().uniform(0, 0.01)  # in degrees
                true_element_dict["RA_OF_ASC_NODE"] = element_dict[
                    "RA_OF_ASC_NODE"
                ] + np.random.default_rng().uniform(0, 0.01)  # in degrees
                true_satellite_pos = EarthSatellite.from_omm(
                    csts.TS,
                    true_element_dict,
                )
                return csts, satellite_pos, true_satellite_pos
            else:
                return csts, satellite_pos, None
        else:
            # Case 2 : The user has provided a local .tle file to parse for orbital data.
            satellites = load.tle_file(csts.PATH, csts.TS)
            satellite_pos = satellites[0]
            csts.NORAD_ID = str(satellite_pos.model.satnum)
            logger.info("Parsed .tle file for NORAD : %s", str(csts.NORAD_ID))
            return csts, satellite_pos, None

    except (requests.exceptions.RequestException, ValueError, IndexError):
        logger.exception(
            "Failed to fetch OMM for NORAD : %s. Check the NORAD ID. \
                    It may also be a Restricted Object for which \
                    one cannot obtain orbital data.",
            str(csts.NORAD_ID),
        )
        raise


######


######


def compute_rise_event_params(
    csts: argparse.Namespace,
    satellite_pos: EarthSatellite,
) -> None:
    """Compute altitude and azimuth that the target will have in DELTA_TIME_OBS_CHECK seconds.

    The DELTA_TIME_OBS_CHECK delay enables the telescope to pre-orient itself towards the
    meeting point on time (if the satellite is observable) and to initialize rates (latency).

    Raises
    ------
    ValueError
        If there are no rise events for the object.

    """
    time_now_delayed = csts.TS.now() + timedelta(seconds=csts.DELTA_TIME_OBS_CHECK)
    apparent_alt_az_delayed = (
        (csts.EARTH + csts.TELESCOPE)
        .at(time_now_delayed)
        .observe(csts.EARTH + satellite_pos)
        .apparent()
    )
    target_alt_delayed, target_az_delayed, _, _, _, _ = (
        apparent_alt_az_delayed.frame_latlon_and_rates(csts.TELESCOPE)
    )

    # If the future satellite position is below min_altitude, compute next pass
    if target_alt_delayed.degrees < csts.MIN_ALTITUDE_OBS:
        pass_info = _get_next_observable_pass(csts, satellite_pos)
        if pass_info is None:
            logger.warning("Exiting : pass_info is None")
            raise KeyboardInterrupt
        rise_time, rise_az, rise_alt = pass_info
        logger.info(
            "Satellite observable in %.0fs.",
            (rise_time - csts.TS.now()) * 86400,
        )
    else:
        # Else the satellite is already observable
        rise_time = time_now_delayed
        rise_az = target_az_delayed.degrees
        rise_alt = target_alt_delayed.degrees
        logger.info(
            "Satellite already observable or will become so before tracking starts. "
            "Tracking starts in %.0fs.",
            (rise_time - csts.TS.now()) * 86400,
        )

    # Compute initial apparent RA/Dec rates for satellite tracking
    _, _, _, dec_rate_init, ra_rate_init, _ = (
        (csts.EARTH + csts.TELESCOPE)
        .at(rise_time)
        .observe(csts.EARTH + satellite_pos)
        .apparent()
        .frame_latlon_and_rates(ICRS)
    )
    ascom_ra_rate_init = ra_rate_init.degrees.per_second * 240.0 * 0.9972695677
    ascom_dec_rate_init = dec_rate_init.arcseconds.per_second

    return rise_time, rise_az, rise_alt, ascom_ra_rate_init, ascom_dec_rate_init


def _get_next_observable_pass(
    csts: argparse.Namespace,
    satellite_pos: EarthSatellite,
) -> tuple[Time, float, float] | None:
    """Determine the next satellite pass above a specified minimum altitude.

    Uses Skyfield's find_events to search between now and now + duration_hours
    for the next rise (event type 0) above minimum_altitude. Returns the rise
    time and corresponding azimuth/altitude at acquisition.

    Returns
    -------
    Tuple of (rise_time, azimuth_deg, altitude_deg) if a pass is found, otherwise None.

    """
    t0 = csts.TS.now()
    t1 = t0 + csts.IS_OBSERVABLE_HOURS / 24.0
    # find_events returns (times, event types 0=rise, 1=culminate, 2=set)
    times, events = satellite_pos.find_events(
        csts.TELESCOPE,
        t0,
        t1,
        altitude_degrees=csts.MIN_ALTITUDE_OBS,
    )
    for ti, ev in zip(times, events, strict=True):
        if ev == 0:
            # Rise event: compute apparent Alt/Az at acquisition
            apparent_alt_az = (
                (csts.EARTH + csts.TELESCOPE)
                .at(ti)
                .observe(csts.EARTH + satellite_pos)
                .apparent()
            )
            alt, az, _, _, _, _ = apparent_alt_az.frame_latlon_and_rates(csts.TELESCOPE)
            return ti, az.degrees, alt.degrees

    logger.warning(
        "No observable satellite pass within %d hours",
        csts.IS_OBSERVABLE_HOURS,
    )
    return None
