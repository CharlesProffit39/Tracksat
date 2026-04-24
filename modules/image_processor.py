"""Module to process FITS images and extract satellite position asynchronously."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse
    from pathlib import Path

    from modules.log import Log

import asyncio
import logging

import astropy.units as u
import numpy as np
from astropy.coordinates import FK5, SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.time import Time as AstropyTime
from astropy.wcs import WCS
from scipy.ndimage import label
from skimage.measure import regionprops
from skimage.morphology import remove_small_objects

logger = logging.getLogger(__name__)


class ProcessImage:
    """Class to process FITS images and extract satellite position asynchronously."""

    def __init__(
        self,
        csts: argparse.Namespace,
    ) -> None:
        """Initialize the image processor with constants."""
        self.csts = csts
        self.data = None  # could be local
        self.current_roi_frame = self.csts.ROI_FRAME_MAX
        self.offset_ROI = None  # could be local
        self.out_of_fov_count = 0
        self.bad_detection = 0
        self.estimated_sat_pos = None
        self.read_and_process_task = None
        self.ra_deg_telescope, self.dec_deg_telescope, self.date_obs = None, None, None  # local ?
        self.ra_error_deg, self.dec_error_deg = 0, 0
        self.target_reached = False
        self.last_result = (None, 0, 0, False, 0)

    async def _read_and_process(
        self,
        path: Path,
        info_logger: Log,
    ) -> None:
        await self._read_fits(path)
        await self._find_satellite(path, info_logger)
        return (
            self.estimated_sat_pos,
            self.ra_error_deg,
            self.dec_error_deg,
            self.target_reached,
            self.bad_detection,
        )

    def _store_result(self, task: asyncio.Task) -> None:
        """Store result after task completes."""
        try:
            self.last_result = task.result()
        except Exception:
            logger.exception("Error in read_and_process_task.")
            self.last_result = None

    async def start_read_and_process(self, path: Path, info_logger: Log) -> None:
        """Create a non-blocking task, result stored automatically."""
        task = asyncio.create_task(self._read_and_process(path, info_logger))
        task.add_done_callback(self._store_result)
        self.read_and_process_task = task

    async def _read_fits(
        self,
        path: Path,
    ) -> None:
        """Extract image data and header from the FITS file.

        This function will crop the image around last estimated satellite position on the image
        plane to save computational time, as the satellite will the most likely be in a small
        region around that point.

        Parameters
        ----------
        path : Path
            The path to the FITS file to process.

        Raises
        ------
        ValueError
            If right ascension and declination are not provided in the FITS header (necessary for
            the closed-loop control).

        """
        with fits.open(path) as hdul:
            self.data = hdul[0].data
            header = hdul[0].header

        # Extract ROI if requested : instead of scanning the whole image, we can reasonably assume
        # that the satellite in the new image will be not too far from where it was in the prevous
        # image. Thus we can scan the new image only in a small ROI around previous detected
        # satellite position.
        if self.estimated_sat_pos is not None:
            y, x = self.estimated_sat_pos
            h, w = self.current_roi_frame
            y1 = max(0, int(y - h // 2))
            y2 = min(self.csts.FULL_FRAME[0], int(y + h // 2))
            x1 = max(0, int(x - w // 2))
            x2 = min(self.csts.FULL_FRAME[1], int(x + w // 2))
            self.offset_ROI = (y1, x1)
            self.data = self.data[y1:y2, x1:x2]
            self.current_roi_frame = [
                max(
                    min(self.current_roi_frame[0] - 20, self.csts.ROI_FRAME_MAX[0]),
                    self.csts.ROI_FRAME_MIN[0],
                ),
                max(
                    min(self.current_roi_frame[1] - 20, self.csts.ROI_FRAME_MAX[1]),
                    self.csts.ROI_FRAME_MIN[1],
                ),
            ]
            logger.debug(
                "Reading FITS with ROI frame: %s offseted by :%s",
                str(self.current_roi_frame),
                str(self.offset_ROI),
            )
        else:
            self.offset_ROI = (0, 0)
            self.current_roi_frame = self.csts.FULL_FRAME
            logger.debug("Reading FITS with full frame.")

        # Store ra, dec and time of when the image was taken : these fields are used to compute
        # ra and dec errors from target position.
        self.ra_deg_telescope = header.get("RA")
        self.dec_deg_telescope = header.get("DEC")
        self.date_obs = header.get("DATE-AVG")
        if (
            self.ra_deg_telescope is None
            or self.dec_deg_telescope is None
            or (not self.csts.SIMULATED_CAMERA and self.date_obs is None)
        ):
            logger.error("RA, DEC and DATE-AVG not found in FITS header.")
            msg = "RA, DEC and DATE-AVG must be specified in FITS headers."
            raise ValueError(msg)

    async def _find_satellite(
        self,
        path: Path,
        info_logger: Log,
        min_sigma: float = 2.0,
        min_area: int = 10,
        max_elongation: float = 3.0,
    ) -> None:
        """Extract estimated satellite position from the data.

        Parameters
        ----------
        path: Path
            Path to the image. Used there to be logged if sat is detected.
        info_logger : Log
            Logger to store information about the detection.
        min_sigma : float
            All features below median + min_sigma * std are erased.
        min_area : int
            All features below min_area area ae erased.
        max_elongation : float
            All features who have an elongation ration of more than max_elongation are erased.

        """
        # Remove all non-significant features (less than 2 sigma above median). We use sigma_
        # clipped_stats to not shift the statistics towards very bright objects such as stars
        # and satellite.
        _, median, std = sigma_clipped_stats(self.data, sigma=3.0)
        threshold = median + min_sigma * std
        mask = remove_small_objects(self.data > threshold, min_size=min_area)

        if np.any(mask):
            # Label each feature blob
            labels, _ = label(mask)
            regions = regionprops(labels, intensity_image=self.data)

            best_score = -np.inf
            best = None
            # Each region is assigned a score. This score function is designed as I*A/e, where :
            # - I is the brightness intensity of the region
            # - A is the area of the region
            # - e is the elongation ratio (1:round, >>1:elongated)
            # The higher the score, the likelier it is the satellite instead of a streak.
            for r in regions:
                if r.minor_axis_length > 0:
                    elongation = r.major_axis_length / r.minor_axis_length
                    if elongation <= max_elongation:
                        score = r.mean_intensity * r.area / elongation
                        if score > best_score:
                            best_score = score
                            best = r

            if best is not None:
                y, x = best.centroid
                pos = (y + self.offset_ROI[0], x + self.offset_ROI[1])
                self.estimated_sat_pos = pos
                time_now = self.csts.TS.now()

                # Log information about the detection
                info_logger.image_analysis.log("timestamps", value=time_now.utc_datetime())
                info_logger.image_analysis.log("files", value=str(path))
                info_logger.image_analysis.log("estimated_sat_pos", value=self.estimated_sat_pos)
                info_logger.image_analysis.log("roi_frame", value=self.current_roi_frame)
                info_logger.image_analysis.log("offset_roi", value=self.offset_ROI)

                logger.debug(
                    "Estimated satellite position at (y, x) = (%.2f, %.2f).",
                    pos[0],
                    pos[1],
                )
                self._compute_ra_dec_errors()
                await self._check_if_target_reached()
                return

        logger.warning("No valid satellite detection in the image.")
        self.estimated_sat_pos = None
        self.bad_detection += 1

    def _compute_ra_dec_errors(self) -> None:
        """Extract right ascension and declination errors between target and actual position."""
        # The camera's center coordinate has the same pointing vector than the telescope at
        # the time of the capture.
        if self.csts.SIMULATED_CAMERA:
            center_coord = SkyCoord(
                ra=self.ra_deg_telescope * u.deg,
                dec=self.dec_deg_telescope * u.deg,
                frame="icrs",
            )
        else:
            center_coord = SkyCoord(
                self.ra_deg_telescope,
                self.dec_deg_telescope,
                unit="deg",
                frame=FK5(equinox=AstropyTime(self.date_obs, format="isot", scale="utc")),
            )
            center_coord = center_coord.transform_to(FK5(equinox=AstropyTime("J2000.0")))

        # We create a WCS object knowing camera parameters.
        w = WCS(naxis=2)
        w.wcs.crpix = [int(self.csts.FULL_FRAME[1] / 2), int(self.csts.FULL_FRAME[0] / 2)]
        w.wcs.cdelt = [
            self.csts.DEG_PER_PX_X * self.csts.XBINNING,
            self.csts.DEG_PER_PX_Y * self.csts.YBINNING,
        ]
        w.wcs.crval = [center_coord.ra.deg, center_coord.dec.deg]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

        sat = w.pixel_to_world(self.estimated_sat_pos[1], self.estimated_sat_pos[0])
        cam = w.pixel_to_world(self.csts.TARGET_CENTER[1], self.csts.TARGET_CENTER[0])
        # Compute RA/Dec differences
        self.ra_error_deg = (sat.ra.deg - cam.ra.deg) * np.cos(np.deg2rad(cam.dec.deg))
        self.dec_error_deg = sat.dec.deg - cam.dec.deg

    async def _check_if_target_reached(self) -> None:
        """Perform a check if should switch to small camera.

        This function will increase a reached counter. Once target is reached (within a small
        region around target), it will activate the switching of the IMP.
        """
        if self.estimated_sat_pos is None:
            self.target_reached = False
            return

        # Check if satellite is in a box around target position.
        self.target_reached = (
            self.estimated_sat_pos[0] < (self.csts.TARGET_CENTER[0] + self.csts.TARGET_FOV[0] / 2)
            and self.estimated_sat_pos[0]
            > (self.csts.TARGET_CENTER[0] - self.csts.TARGET_FOV[0] / 2)
            and self.estimated_sat_pos[1]
            < (self.csts.TARGET_CENTER[1] + self.csts.TARGET_FOV[1] / 2)
            and self.estimated_sat_pos[1]
            > (self.csts.TARGET_CENTER[1] - self.csts.TARGET_FOV[1] / 2)
        )
