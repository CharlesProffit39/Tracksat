"""Closed-Loop Satellite Tracking Script.

Author:   Charles Proffit
Department: EPFL Space Center and Laboratory of Astrophysics
Institution: École Polytechnique Fédérale de Lausanne
Date:     2025-12-10

This module is part of a multi-file tracking system and cannot be used alone.
It interfaces with Alpaca-compatible devices and uses Skyfield for orbital mechanics to
perform combined :
- Open-Loop tracking based on SGP4 derivation of TLE/OMM data fetched from celestrak.org
- Closed-Loop feedback control based on real-time optical detection of satellite position
    on image plane to correct pointing error.

The script supports two operating modes:
1. **Simulation Mode**
   Utilizes ASCOM OmniSim for both telescope and camera, allowing full testing of
   tracking logic, imaging loops, and control strategies without hardware.

2. **Real Hardware Mode**
   Uses ASCOM Remote Server to control a physical telescope mount and connects locally
   to SharpCap for camera acquisition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

import asyncio
import logging
import os
import time
from datetime import timedelta
from pathlib import Path

import keyboard
import matplotlib.pyplot as plt
import numpy as np
from alpaca.camera import ImageArrayElementTypes
from astropy.io import fits
from skyfield.api import load
from skyfield.framelib import ICRS

from modules.connections import ConnectionManager
from modules.controller import IncrementalPIDController, PIDController
from modules.image_processor import ProcessImage
from modules.log import Log
from modules.parser import parse_arguments
from modules.pass_params import compute_rise_event_params, fetch_sat
from modules.plotting import create_plots
from modules.simcam import SimulatedCam

logger = logging.getLogger(__name__)


class TrackSat:
    """Closed-loop satellite tracker, given sequence of pictures of the camera.

    Attributes
    ----------
    user_input : str
        NORAD identifier of the tracked object.

    args : argparse.ArgumentParser
        Argument parser from CLI or default params from config.py.

    Methods
    -------
    track_sat() -> None
        Launch a tracking sequence of an ASCOM telescope and a camera, \
        either simulated or through SharpCap.

    """

    def __init__(
        self,
        user_input: int,
        args: argparse.Namespace,
    ) -> None:
        """Initialize a satellite tracker."""
        # Construct csts structure with all constants
        self.csts = args
        if Path(user_input).exists() and Path(user_input).is_file():
            if self.csts.SIMULATED_CAMERA:
                msg = "Can't use simulated camera when a local tle file is provided."
                raise NotImplementedError(msg)
            self.csts.NORAD_ID = None
            self.csts.PATH = str(Path(user_input))
            logger.debug("Using local .tle file")
        else:
            self.csts.NORAD_ID = str(user_input)
            logger.debug("Fetching data from celestrak.org")
        self.csts.TS = load.timescale()
        self.csts, self.satellite_pos, self.true_satellite_pos = asyncio.run(fetch_sat(self.csts))
        # Compute rise event parameters
        (
            self.rise_time,
            self.rise_az,
            self.rise_alt,
            self.ascom_ra_rate_init,
            self.ascom_dec_rate_init,
        ) = compute_rise_event_params(self.csts, self.satellite_pos)
        if self.csts.SIMULATED_CAMERA:
            self.simulated_camera = SimulatedCam(
                self.true_satellite_pos,
                self.satellite_pos,
                self.csts,
            )

        # Telescope open-loop control parameters
        self.dynamic_delta_time_for_ra_rate, self.dynamic_delta_time_for_dec_rate = None, None
        self.ra_durations = []
        self.dec_durations = []

        # Telescope closed-loop control parameters
        self.future_time_ra_rate, self.future_time_dec_rate = None, None
        self.controller_ra = IncrementalPIDController(
            kp=self.csts.KP_RA,
            ki=self.csts.KI_RA,
            kd=self.csts.KD_RA,
            setpoint=0,
            output_high_limit=self.csts.FOV_AZIMUTH_DEG / 2,
            output_low_limit=-self.csts.FOV_AZIMUTH_DEG / 2,
            cutoff_freq=self.csts.MAX_ACCEL,
            alpha=self.csts.ALPHA_RA,
        )
        self.controller_dec = IncrementalPIDController(
            kp=self.csts.KP_DEC,
            ki=self.csts.KI_DEC,
            kd=self.csts.KD_DEC,
            setpoint=0,
            output_high_limit=self.csts.FOV_ALTITUDE_DEG / 2,
            output_low_limit=-self.csts.FOV_ALTITUDE_DEG / 2,
            cutoff_freq=self.csts.MAX_ACCEL,
            alpha=self.csts.ALPHA_DEC,
        )
        self.time_last_ra_update, self.time_last_dec_update = None, None

        self.time_start_tracking, self.time_to_reach_target = 0, 0
        self.control_input_ra, self.control_input_dec = 0, 0

        self.last_used_file = None
        self.last_created_file = None

        self.estimated_sat_pos = None
        self.ra_error_deg = 0
        self.dec_error_deg = 0
        self.target_reached = False
        self.end_tracking = False
        self.bad_detection = 0

        self.read_and_process_task = None

        # Logger for plots
        self.info_logger = Log(csts=self.csts)

        # Connections to devices
        self.conn = ConnectionManager(csts=self.csts)

        # Image processing and target detection parameters
        self.img_processor = ProcessImage(csts=self.csts)

        # ASCOM second camera parameters
        self.counter_small_camera_takes = 0

    #####

    def _check_if_q_pressed(self) -> bool:
        """Check if 'q' has been pressed to interrupt the tracking sequence.

        Raises
        ------
        KeyboardInterrupt
            If 'q' has been pressed.

        """
        if keyboard.is_pressed("q"):
            logger.info(
                "'q' detected : returning to NORAD prompt.",
            )
            raise KeyboardInterrupt
        return True

    async def _set_rise_event_params(self) -> None:
        """Apply initial right ascension and declination rates to the telescope.

        This function is needed because of the telescope ACTS problems.
        """
        self.conn.ascom_telescope.Tracking = False

        # Set the initial rates
        logger.info("Initializing RA/Dec rates for satellite tracking...")
        now = time.perf_counter()
        # Convert RA rate from deg/s to mount units (RA-seconds per second) and set rate
        self.conn.ascom_telescope.RightAscensionRate = self.ascom_ra_rate_init
        if self.csts.OMNISIM_MOUNT:
            await asyncio.sleep(
                max(0.001, self.csts.SIMULATED_DELAY - (time.perf_counter() - now)),
            )
        self.dynamic_delta_time_for_ra_rate = time.perf_counter() - now
        self.ra_durations.append(self.dynamic_delta_time_for_ra_rate)
        self.time_last_ra_update = time.perf_counter()

        now = time.perf_counter()
        # Convert Dec rate from deg/s to mount units (arcsec/sec) and set rate
        self.conn.ascom_telescope.DeclinationRate = self.ascom_dec_rate_init
        if self.csts.OMNISIM_MOUNT:
            await asyncio.sleep(
                max(0.001, self.csts.SIMULATED_DELAY - (time.perf_counter() - now)),
            )
        self.dynamic_delta_time_for_dec_rate = time.perf_counter() - now
        logger.info("Tracking rates initialized.")

        # Histories for command response time estimation
        self.dec_durations.append(self.dynamic_delta_time_for_dec_rate)
        self.time_last_dec_update = time.perf_counter()

    ######

    async def move_telescope_to_rise_event(self) -> None:
        """Slew the telescope to a specified azimuth and altitude asynchronously.

        Disables tracking, issues a non-blocking slew command, and polls until the
        mount finishes slewing. Logs each step of the process.
        """
        # Disable tracking before slewing
        try:
            self.conn.ascom_telescope.Tracking = False
            self.conn.ascom_telescope.SlewToAltAzAsync(self.rise_az, self.rise_alt)

            logger.info(
                "Telescope is slewing... (to Azimuth %.3f°, Altitude %.3f°)",
                self.rise_az,
                self.rise_alt,
            )
            # Poll until movement completes
            while self.conn.ascom_telescope.Slewing and self._check_if_q_pressed():
                await asyncio.sleep(1)
            logger.info(
                "Telescope slewed to Azimuth %.3f°, Altitude %.3f°",
                self.conn.ascom_telescope.Azimuth,
                self.conn.ascom_telescope.Altitude,
            )
        except KeyboardInterrupt:
            raise
        except Exception:
            logger.exception("An exception occured during move to rise event.")
            raise
        else:
            if (
                abs(self.conn.ascom_telescope.Azimuth - self.rise_az)
                > self.csts.POINTING_ACCURACY
                or abs(self.conn.ascom_telescope.Altitude - self.rise_alt)
                > self.csts.POINTING_ACCURACY
            ):
                logger.error(
                    "Telescope did not reach the pre-orientation alt|az (tolerance %.2e°).",
                    self.csts.POINTING_ACCURACY,
                )
                msg = "Telescope did not reach pre-orientation alt|az within tolerance"
                raise ValueError(msg)

    async def _wait_until(
        self,
        mode: str,
    ) -> None:
        """Wait until satellite enters the camera FOV.

        This timing is computed beforehand, not real-time image analysis since the telescope
        has some slewing command delay and inertia that would miss the satellite.

        Raises
        ------
        KeyboardInterrupt
            If 'q' as been pressed during the wait.

        """
        try:
            # Initial alignment to point the telescope towards rise event.
            # This procedure takes place as soon as possible, after the user has entered a
            # NORAD ID.
            if mode == "tracking":
                target_time = self.rise_time - timedelta(
                    seconds=self.csts.TIME_DELAY_TRACKING_START,
                )
            # Final alignment to correct the telescope drift due to no sidereal tracking.
            # This procedure takes place DELAY_BEFORE_FINAL_ALIGNMENT seconds before satellite
            # enters FOV of the camera.
            else:
                target_time = self.rise_time - timedelta(
                    seconds=self.csts.DELAY_BEFORE_FINAL_ALIGNMENT,
                )

            while self.csts.TS.now() < target_time and self._check_if_q_pressed():
                wait_sec_final = (target_time - self.csts.TS.now()) * 86400
                logger.info("Time until %s starts: %.1fs", mode, wait_sec_final)
                await asyncio.sleep(max(0.001, min(0.1, wait_sec_final)))

            if mode == "tracking":
                logger.info("Rise time reached. Starting satellite tracking...")
                # Starts the tracking with pre-set tracking rates.
                self.conn.ascom_telescope.Tracking = True
            else:
                logger.info("Starting final alignment...")

        except KeyboardInterrupt:
            raise
        except Exception:
            logger.exception("An exception occurred during waiting for rise event.")
            raise

    ######

    def _pass_is_valid(self) -> bool:
        """Perform safety and observation checks before continuing or stopping the run.

        This function will check that the satellite is still above observability altitude limit
        and above safety altitude.


        Returns
        -------
        True if the next pass is valid or False else.

        """
        # Compute current apparent Altitude to check pass validity
        target_alt_comp, _, _, _, _, _ = (
            (self.csts.EARTH + self.csts.TELESCOPE)
            .at(self.csts.TS.now())
            .observe(self.csts.EARTH + self.satellite_pos)
            .apparent()
            .frame_latlon_and_rates(self.csts.TELESCOPE)
        )
        target_alt_deg_comp = target_alt_comp.degrees

        # If after rise_time and below min_altitude_obs, end tracking
        if (
            self.csts.TS.now() > self.rise_time
            and target_alt_deg_comp < self.csts.MIN_ALTITUDE_OBS
        ):
            logger.warning(
                "Altitude too low: %.3f° < %.3f°. Satellite no longer observable. "
                "Ending tracking.",
                target_alt_deg_comp,
                self.csts.MIN_ALTITUDE_OBS,
            )
            return False

        # If telescope altitude is too low (e.g. divergence issue),
        # end tracking for satefy reasons
        if self.conn.ascom_telescope.Altitude < self.csts.MIN_ALTITUDE_TELESCOPE:
            logger.warning(
                "Telescope altitude is too low: %.3f° < %.3f°. \
                Tracking stopped (safety reasons).",
                self.conn.ascom_telescope.Altitude,
                self.csts.MIN_ALTITUDE_TELESCOPE,
            )
            return False
        return True

    async def _switch_to_small_camera(self) -> None:
        """Switch the Baader IMP85 to secondary camera."""
        # switch to small ROI fast camera on port SMALL_CAM_IMP_PORT
        # [FIXME] This crashes the code for now.
        # self.conn.Imp.set_port(self.csts.SMALL_CAM_IMP_PORT)

    ######

    async def _capture_small_cam(self) -> None:
        """Perform a capture of the secondary ASCOM camera.

        Save a FITS file with the right header.
        """
        # This is the example code from Alpyca documentation.
        # It has not been used in tests, and will need modifications to work with desired camera.
        if self.ascom_small_camera.ImageReady:
            # If image is acquired, grab the image array and the metadata
            img = self.ascom_small_camera.ImageArray
            imginfo = self.ascom_small_camera.ImageArrayInfo
            if imginfo.ImageElementType == ImageArrayElementTypes.Int32:
                if self.ascom_small_camera.MaxADU <= 2 ** (16) - 1:
                    img_data_type = np.uint16  # Required for BZERO & BSCALE to be written
                else:
                    img_data_type = np.int32
            elif imginfo.ImageElementType == ImageArrayElementTypes.Double:
                img_data_type = np.float64

            # Make a numpy array of he correct shape for astropy.io.fits
            mono_image_channels = 2
            if imginfo.Rank == mono_image_channels:
                nda = np.array(img, dtype=img_data_type).transpose()
            else:
                nda = np.array(img, dtype=img_data_type).transpose(2, 1, 0)

            # Create the FITS header and common FITS fields
            hdr = fits.Header()
            hdr["COMMENT"] = "FITS (Flexible Image Transport System) format"
            if img_data_type == np.uint16:
                hdr["BZERO"] = 32768.0
                hdr["BSCALE"] = 1.0
            hdr["OBJECT"] = str(self.csts.NORAD_ID)
            hdr["EXPOSURE"] = self.ascom_small_camera.LastExposureDuration
            hdr["EXPTIME"] = self.ascom_small_camera.LastExposureDuration
            hdr["DATE-OBS"] = self.ascom_small_camera.LastExposureStartTime
            hdr["TIMESYS"] = "UTC"
            hdr["XBINNING"] = self.ascom_small_camera.BinX
            hdr["YBINNING"] = self.ascom_small_camera.BinY

            # Create the final FITS from the numpy array and FITS info
            hdu = fits.PrimaryHDU(nda, header=hdr)
            norad = str(self.csts.NORAD_ID)
            filename = f"{norad}_{self.counter_small_camera_takes:05d}.fits"
            self.counter_small_camera_takes += 1
            hdu.writeto(self.csts.SAVE_PATH_SMALL_CAM / filename, overwrite=True)
            self.ascom_small_camera.StartExposure(Duration=0.3, Light=True)

    ######

    def _log_tracking_data(self) -> None:
        """Log information about the pass."""
        # Record current timestamp for pointing logs
        time_now = self.csts.TS.now()

        # Record satellite target positions
        apparent_dec_ra = (
            (self.csts.EARTH + self.csts.TELESCOPE)
            .at(time_now)
            .observe(self.csts.EARTH + self.satellite_pos)
            .apparent()
        )
        target_dec, target_ra, _, _, _, _ = apparent_dec_ra.frame_latlon_and_rates(ICRS)
        target_ra_deg = target_ra.degrees
        target_dec_deg = target_dec.degrees
        apparent_alt_az = (
            (self.csts.EARTH + self.csts.TELESCOPE)
            .at(time_now)
            .observe(self.csts.EARTH + self.satellite_pos)
            .apparent()
        )
        target_alt, target_az, _, _, _, _ = apparent_alt_az.frame_latlon_and_rates(
            self.csts.TELESCOPE,
        )
        target_az_deg = target_az.degrees
        target_alt_deg = target_alt.degrees

        self.info_logger.tle_satellite.log("timestamps", value=time_now.utc_datetime())
        self.info_logger.tle_satellite.log("ra", value=target_ra_deg)
        self.info_logger.tle_satellite.log("dec", value=target_dec_deg)
        self.info_logger.tle_satellite.log("alt", value=target_alt_deg)
        self.info_logger.tle_satellite.log("az", value=target_az_deg)

        # Read telescope current positions
        telescope_az_deg = self.conn.ascom_telescope.Azimuth
        telescope_alt_deg = self.conn.ascom_telescope.Altitude
        telescope_ra_deg = self.conn.ascom_telescope.RightAscension * 15  # Convert hours to deg
        telescope_dec_deg = self.conn.ascom_telescope.Declination
        telescope_ra_rate = self.conn.ascom_telescope.RightAscensionRate / (240.0 * 0.9972695677)
        telescope_dec_rate = self.conn.ascom_telescope.DeclinationRate / 3600
        self.info_logger.telescope.log("timestamps", value=time_now.utc_datetime())
        self.info_logger.telescope.log("ra", value=telescope_ra_deg)
        self.info_logger.telescope.log("dec", value=telescope_dec_deg)
        self.info_logger.telescope.log("alt", value=telescope_alt_deg)
        self.info_logger.telescope.log("az", value=telescope_az_deg)
        self.info_logger.telescope.log("ra_rate", value=telescope_ra_rate)
        self.info_logger.telescope.log("dec_rate", value=telescope_dec_rate)

        # Record OL pointing errors (wrapped where necessary to avoid discontinuity)
        error_ra = (target_ra_deg - telescope_ra_deg + 180.0) % 360.0 - 180.0
        error_dec = target_dec_deg - telescope_dec_deg
        self.info_logger.open_loop_errors.log("timestamps", value=time_now.utc_datetime())
        self.info_logger.open_loop_errors.log("ra", value=error_ra)
        self.info_logger.open_loop_errors.log("dec", value=error_dec)

        # Record CL pointing errors, control inputs, and telescope rates
        self.info_logger.closed_loop_errors.log("timestamps", value=time_now.utc_datetime())
        self.info_logger.closed_loop_errors.log("ra", value=self.ra_error_deg)
        self.info_logger.closed_loop_errors.log("dec", value=self.dec_error_deg)

        # Record closed-loop commands
        self.info_logger.closed_loop_commands.log("ra_rate", value=self.control_input_ra)
        self.info_logger.closed_loop_commands.log("dec_rate", value=self.control_input_dec)
        self.info_logger.closed_loop_commands.log(
            "timestamps_ra",
            value=self.future_time_ra_rate.utc_datetime(),
        )
        self.info_logger.closed_loop_commands.log(
            "timestamps_dec",
            value=self.future_time_dec_rate.utc_datetime(),
        )

        # Display closed-loop status information
        if not self.end_tracking and self.csts.CLOSED_LOOP:
            logger.info(
                "RA error: %.6f°, Dec error: %.6f°, RA control : %.6f°/s, Dec control : %.6f°/s",
                self.ra_error_deg,
                self.dec_error_deg,
                -self.control_input_ra,
                -self.control_input_dec,
            )

        logger.debug(
            "RA rate at time %s |dRA_dt: %.4f arcsec/h",
            self.future_time_ra_rate.utc_jpl(),
            telescope_ra_rate * 3600.0,
        )
        logger.debug(
            "Ra rate control input: %.4f arcsec/h",
            -self.control_input_ra * 3600.0,
        )
        logger.debug(
            "Dec rate at time %s |dDec_dt: %.4f arcsec/h",
            self.future_time_dec_rate.utc_jpl(),
            telescope_dec_rate * 3600.0,
        )
        logger.debug(
            "Dec rate control input: %.4f arcsec/h",
            -self.control_input_dec * 3600.0,
        )

        # Display basic status information
        if self.end_tracking or not self.csts.CLOSED_LOOP:
            logger.info(
                "Satellite (from TLE): Az: %.4f, Alt: %.4f | Telescope: Az: %.4f, Alt: %.4f",
                target_az_deg,
                target_alt_deg,
                telescope_az_deg,
                telescope_alt_deg,
            )

        logger.debug(
            "%s |TargAz: %.4f |TelAz: %.4f |TargAlt: %.4f |TelAlt: %.4f",
            time_now.utc_jpl(),
            target_az_deg,
            telescope_az_deg,
            target_alt_deg,
            telescope_alt_deg,
        )

    ######

    async def _update_rates(self) -> None:
        """Update the tracking rates of the telescope.

        This function combines open-loop rates computed via OMM data and closed-loop correction
        rates computed via observation of the ra and dec errors between target and telescope
        current pointing.
        """
        # ========== RA ========== #
        # ---- Open-Loop rate ---- #
        self.future_time_ra_rate = self.csts.TS.now() + timedelta(
            seconds=self.dynamic_delta_time_for_ra_rate,
        )
        # self.future_time_ra_rate = self.csts.TS.now() + self.csts.UPDATE_DURATION

        _, _, _, _, ra_rate, _ = (
            (self.csts.EARTH + self.csts.TELESCOPE)
            .at(self.future_time_ra_rate)
            .observe(self.csts.EARTH + self.satellite_pos)
            .apparent()
            .frame_latlon_and_rates(ICRS)
        )

        # --- Closed-Loop rate --- #
        if self.end_tracking:
            self.control_input_ra = 0
        elif self.estimated_sat_pos is not None:
            future_dt_ra = (
                time.perf_counter()
                - self.time_last_ra_update
                # + self.csts.UPDATE_DURATION
                + self.dynamic_delta_time_for_ra_rate
            )
            self.control_input_ra = self.controller_ra.compute(self.ra_error_deg, future_dt_ra)

        ra_total_rate = (
            ra_rate.degrees.per_second * 240.0 * 0.9972695677
            - self.control_input_ra * 240.0 * 0.9972695677
        )

        # Command the mount RA rate (update) and measure response time
        start_perf_counter_ra = time.perf_counter()
        self.conn.ascom_telescope.RightAscensionRate = ra_total_rate
        if self.csts.OMNISIM_MOUNT:
            await asyncio.sleep(
                max(
                    0.001,
                    self.csts.SIMULATED_DELAY - (time.perf_counter() - start_perf_counter_ra),
                ),
            )
        self.time_last_ra_update = time.perf_counter()

        # Update RA response time estimation
        self.dynamic_delta_time_for_ra_rate = sum(self.ra_durations) / len(
            self.ra_durations,
        )

        # ========== DEC ========== #
        # ---- Open-Loop rate ----- #
        self.future_time_dec_rate = self.csts.TS.now() + timedelta(
            seconds=self.dynamic_delta_time_for_dec_rate,
        )
        # self.future_time_dec_rate = self.csts.TS.now() + self.csts.UPDATE_DURATION
        _, _, _, dec_rate, _, _ = (
            (self.csts.EARTH + self.csts.TELESCOPE)
            .at(self.future_time_dec_rate)
            .observe(self.csts.EARTH + self.satellite_pos)
            .apparent()
            .frame_latlon_and_rates(ICRS)
        )

        # --- Closed-Loop rate --- #
        if self.end_tracking:
            self.control_input_dec = 0
        elif self.estimated_sat_pos is not None:
            future_dt_dec = (
                time.perf_counter()
                - self.time_last_dec_update
                # + self.csts.UPDATE_DURATION
                + self.dynamic_delta_time_for_dec_rate
            )
            self.control_input_dec = self.controller_dec.compute(
                self.dec_error_deg,
                future_dt_dec,
            )

        dec_total_rate = dec_rate.arcseconds.per_second - self.control_input_dec * 3600

        # Command the mount Dec rate (update) and measure response time
        start_perf_counter_dec = time.perf_counter()
        self.conn.ascom_telescope.DeclinationRate = dec_total_rate
        if self.csts.OMNISIM_MOUNT:
            await asyncio.sleep(
                max(
                    0.001,
                    self.csts.SIMULATED_DELAY - (time.perf_counter() - start_perf_counter_dec),
                ),
            )
        self.time_last_dec_update = time.perf_counter()

        # Update Dec response time estimation
        self.dynamic_delta_time_for_dec_rate = sum(self.dec_durations) / len(
            self.dec_durations,
        )

    def check_if_end_tracking(self) -> bool:
        """Check if tracking should end based on target reached status.

        Returns
        -------
        bool
            True if tracking should end, False otherwise.

        """
        if self.end_tracking:
            return True
        if self.target_reached:
            self.reached_count += 1
            logger.debug("Target reached for the %d time.", self.reached_count)
            if self.reached_count >= self.csts.REACHED_THRESHOLD:
                self.end_tracking = True
                logger.info(
                    "Satellite aligned with small camera within %.2fx%.2f px. Stopping tracking.",
                    self.csts.TARGET_FOV[0],
                    self.csts.TARGET_FOV[1],
                )
                self.time_to_reach_target = time.perf_counter() - self.time_start_tracking
                logger.debug("It took %.2fs to reach steady-state.", self.time_to_reach_target)
                return True
        else:
            logger.debug("Target not reached")
            self.reached_count = 0
        return False

    def new_file_available(self) -> bool:
        """Check if a new FITS file is available to process."""
        # Find path to the newest image, if any. If a new image is available, starts
        # to read and process it.
        path = Path(self.csts.SAVE_PATH_FIRST_CAM)
        list_of_files = [f for f in path.rglob("*.fits") if str(self.csts.NORAD_ID) in f.name]
        if list_of_files:
            self.last_created_file = max(list_of_files, key=os.path.getctime)
        else:
            logger.warning("No FITS files found.")
            return False
        if self.last_created_file != self.last_used_file and (
            self.read_and_process_task is None or self.read_and_process_task.done()
        ):
            (
                self.estimated_sat_pos,
                self.ra_error_deg,
                self.dec_error_deg,
                self.target_reached,
                self.bad_detection,
            ) = self.img_processor.last_result
            self.last_used_file = self.last_created_file
            return True
        return False

    #######

    async def _run_tracking_loop(self) -> None:
        """Run the closed-loop tracking loop."""
        self.time_start_tracking = time.perf_counter()
        try:
            while self._pass_is_valid() and self._check_if_q_pressed():
                # As long as target is not reached, the last image should be analyzed to
                # update control rates.
                if not self.check_if_end_tracking() and self.csts.CLOSED_LOOP:
                    iteration_start = time.perf_counter()
                    # Starts the creation of a simulated image in simulating mode.
                    if self.csts.SIMULATED_CAMERA and self.simulated_camera.ImageReady:
                        self.simulated_camera.StartExposure(
                            self.csts.TS.now(),
                            self.csts.EXPOSURE,
                            self.conn.ascom_telescope.RightAscension * 15,
                            self.conn.ascom_telescope.Declination,
                            self.conn.ascom_telescope.RightAscensionRate / (240.0 * 0.9972695677),
                            self.conn.ascom_telescope.DeclinationRate / 3600,
                        )

                    # Find path to the newest image, if any. If a new image is available, starts
                    # to read and process it.
                    if self.new_file_available():
                        try:
                            logger.debug(
                                "Reading last created file: %s",
                                str(self.last_created_file),
                            )
                            await self.img_processor.start_read_and_process(
                                path=self.last_created_file,
                                info_logger=self.info_logger,
                            )
                        except Exception:
                            logger.info("An exception occured when trying to read/process image.")
                            raise

                    logger.debug(
                        "Previous iteration lasted %.3f seconds.",
                        time.perf_counter() - iteration_start,
                    )

                # else:
                #     self._capture_small_cam() [TODO] This has not been tested yet

                # In all cases, this loop should update ASCOM rates : the last computed control
                # rates are used in combination with computed open-loop OMMM rates.
                await self._update_rates()
                self._log_tracking_data()
                await asyncio.sleep(0.05)

        except Exception as e:
            logger.info("Exception in tracking loop: %s", e)
            raise

    async def _cleanup(self) -> None:
        self.figures = create_plots(self.info_logger)
        if self.end_tracking:
            logger.info("It took %.2fs to reach steady-state.", self.time_to_reach_target)
        else:
            logger.info("Target not reached during the pass.")
        logger.info("Bad detections: %.1f ", self.bad_detection)
        await self.conn.disconnect_devices()

    async def track_sat(self) -> None:
        """Perform pre-orientation, waiting and closed-loop tracking of the satellite."""
        try:
            # 1. Fetch and compute parameters, establish connexions
            await self.conn.connect_devices()
            # 2. Perform first alignment
            await self.move_telescope_to_rise_event()
            await self._wait_until("alignment")
            # 3. Perform final alignment
            await self._set_rise_event_params()
            await self.move_telescope_to_rise_event()
            await self._wait_until("tracking")
            # 4. Start capture sequence
            if not self.csts.SIMULATED_CAMERA:
                await self.conn.send_sharpcap_command("C")
            # 5. Start tracking
            await self._run_tracking_loop()

        except (KeyboardInterrupt, Exception):
            await self._cleanup()
            raise

        else:
            await self._cleanup()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    args = parse_arguments()

    logger.info("Reminders : before continuing, you should :")
    logger.info("1/ Launch SharpCap if using real hardware.")
    logger.info("2/ Launch ASCOM Remote Server if using real hardware or ASCOM Omnisim else.")
    logger.info("3/ Fill 'config.py' with all parameters. Be careful to choose them well.")
    logger.info("4/ If you didn't yet, run 'offset.py' and 'rates.py' to get parameters.")
    logger.warning("Use 'q' instead of ctrl+c to exit this program at any time.")

    while True:
        try:
            user_input = input("Enter NORAD catalog number: ").strip()
        except (KeyboardInterrupt, EOFError):
            logger.info("Goodbye!")
            break

        try:
            tracker = TrackSat(user_input=user_input, args=args)
            asyncio.run(tracker.track_sat())
        except KeyboardInterrupt:
            pass
        except Exception:
            logger.exception("Tracking interrupted by exception.")
        try:
            if args.SHOW_PLOTS:
                plt.show()  # blocking
                plt.close("all")
            answer = input("Track another satellite pass? ([y]/n): ").strip().lower()
            if answer != "y":
                logger.info("Goodbye!")
                break
            if not args.SIMULATED_CAMERA:
                logger.info("Don't forget to relaunch SharpCap script !")
        except (KeyboardInterrupt, EOFError):
            plt.close("all")
            logger.info("Goodbye!")
            break

# always check in maestro4->tracking->custom rates setting
# ->enter custom rates directly that they are 0.
