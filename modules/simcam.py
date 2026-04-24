"""Code for simulating a realistic take of a satellite with background streaks for stars."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

    from skyfield.timelib import Time

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from photutils.datasets import make_noise_image
from photutils.psf import GaussianPSF
from scipy.ndimage import gaussian_filter
from scipy.stats import norm, uniform
from skimage.draw import line
from skyfield.api import EarthSatellite, load
from skyfield.framelib import ICRS

logger = logging.getLogger(__name__)

# # for 4x4 binning (16 pixels per block)
# IMG_NOISE_MEAN = (2751, 462)  # norm distrib
# IMG_NOISE_STD = (28, 4)  # norm distrib
# SAT_BRIGHTNESS = (8000, 200)  # norm distrib (5800, 462)
# SAT_ELONGATION = (1.198, 0.1068)  # norm distrib
# SAT_RADIUS = (30, 4)  # (24.062, 7.766) # norm distrib
# STARS_BRIGHTNESS_ABOVE_MEAN = (100, 20)  # uniform distrib

# # for 1x1 binning
# E[aX] = aE[x], Var(aX) = a²Var(X), std(aX) = a*std(X), considering they are iid Gaussian
IMG_NOISE_MEAN = (181.8, 3.7)  # norm distrib
IMG_NOISE_STD = (1.9, 0.2)  # norm distrib
SAT_BRIGHTNESS = (500, 12.5)  # (286.6, 80.1)
SAT_ELONGATION = (1.198, 0.1068)  # norm distrib
SAT_RADIUS = (36, 4)  # (36, 14) # norm distrib
STARS_BRIGHTNESS_ABOVE_MEAN = (7.7, 1.8)  # uniform distrib

BITPIX = 16
BZERO = 32768.0
BSCALE = 1.0


class CameraStates(Enum):
    """Available states of the camera."""

    IDLE = "cameraIdle"
    EXPOSING = "cameraExposing"
    DOWNLOADING = "cameraDownloading"
    IMAGE_READY = "cameraImageReady"


class SimulatedCam:
    """A simulated camera for an earth-based telescope.

    Methods
    -------
    StartExposure(time_now: Time, roi_center: tuple, exposure: float,
    ra_deg: float, dec_deg: float,ra_rate_deg_per_sec: float, dec_rate_deg_per_sec: float) -> None
        Perform an asynchronous non-blocking exposure and save the image in a FITS file.

    """

    def __init__(
        self,
        true_satellite: EarthSatellite,
        theoric_satellite: EarthSatellite,
        args: argparse.Namespace,
    ) -> None:
        """Initialize the simulated camera."""
        logger.info("Initializing simulated camera...")
        self.data = None
        self.offset_ROI = None
        self.CameraState = CameraStates.IDLE
        self.ImageReady = True
        self.header_simu = fits.PrimaryHDU().header
        self.header_simu["BITPIX"] = BITPIX
        self.header_simu["BZERO"] = BZERO
        self.header_simu["BSCALE"] = BSCALE
        self.header_simu["XBINNING"] = args.XBINNING
        self.header_simu["YBINNING"] = args.YBINNING
        self.header_simu["OBJECT"] = args.NORAD_ID
        self.DEG_PER_PIXEL_X = args.DEG_PER_PX_X
        self.DEG_PER_PIXEL_Y = args.DEG_PER_PX_Y
        self.full_frame_shape = args.FULL_FRAME
        self.small_camera_center = args.TARGET_CENTER
        planets = load("de421.bsp")
        self.earth_ephemeris = planets["earth"]
        self.telescope_pos = args.TELESCOPE
        self.true_satellite_pos = true_satellite
        self.theoric_satellite_pos = theoric_satellite
        self.sigma_psf = args.SEEING_ARCSEC / (args.ARCSEC_PER_PX_X * args.XBINNING)
        self.path = Path(args.SAVE_PATH_FIRST_CAM) / str(args.NORAD_ID)
        self.path.mkdir(parents=True, exist_ok=True)
        self.filename = None
        self.last_image_path = None
        self.counter = 1
        self.computed_sat_pos = None
        pxs = args.XBINNING * args.YBINNING
        self.image_noise_mean_distrib = norm(
            loc=IMG_NOISE_MEAN[0] * pxs,
            scale=IMG_NOISE_MEAN[1] * pxs,
        )
        self.image_mean = None
        self.image_noise_std_distrib = norm(
            loc=IMG_NOISE_STD[0] * pxs,
            scale=IMG_NOISE_STD[1] * pxs,
        )
        self.image_std = None
        self.satellite_brightness_distrib = norm(
            loc=SAT_BRIGHTNESS[0] * pxs,
            scale=SAT_BRIGHTNESS[1] * pxs,
        )
        self.satellite_elongation_distrib = norm(
            loc=SAT_ELONGATION[0],
            scale=SAT_ELONGATION[1],
        )
        self.satellite_radius_distrib = norm(
            loc=SAT_RADIUS[0],
            scale=SAT_RADIUS[1],
        )
        self.stars_brightness_distrib = uniform(
            loc=STARS_BRIGHTNESS_ABOVE_MEAN[0] * pxs,
            scale=STARS_BRIGHTNESS_ABOVE_MEAN[1] * pxs,
        )
        self.dummy_mean = self.image_noise_mean_distrib.rvs()
        self.dummy_std = self.image_noise_std_distrib.rvs()
        self.dummy_full_data = make_noise_image(
            self.full_frame_shape,
            distribution="gaussian",
            mean=self.dummy_mean,
            stddev=self.dummy_std,
        )
        self._executor = ThreadPoolExecutor(max_workers=1)
        logger.info("Simulated camera initialized.")

    def _save_fits(self) -> None:
        """Save the data created in a FITS file with the right header fields."""
        self._conform_data_to_header()
        hdu = fits.PrimaryHDU(self.data, self.header_simu)
        self.filename = f"{self.header_simu.get('OBJECT', '123456')}_{self.counter:05d}.fits"
        self.counter += 1
        hdu.writeto(self.path / self.filename, overwrite=True)

    def _conform_data_to_header(self) -> None:
        """Handle BITPIX, BZERO, BSCALE FITS parameters."""
        # Map FITS BITPIX to NumPy dtype
        bitpix_map = {
            8: np.uint8,
            16: np.int16,
            32: np.int32,
            64: np.int64,
            -32: np.float32,
            -64: np.float64,
        }

        # FITS unsigned conventions
        bitpix_16 = 16
        unsigned_16_bzero = 32768

        bitpix_32 = 32
        unsigned_32_bzero = 2147483648

        bitpix = self.header_simu.get("BITPIX")
        bzero = self.header_simu.get("BZERO", 0)
        bscale = self.header_simu.get("BSCALE", 1)

        if bitpix not in bitpix_map:
            msg = f"Unsupported BITPIX: {bitpix}"
            raise ValueError(msg)

        target_dtype = bitpix_map[bitpix]

        # Handle unsigned conventions
        if bitpix == bitpix_16 and bzero == unsigned_16_bzero and bscale == 1:
            # unsigned 16-bit convention
            valid_min, valid_max = 0, 65535
            data_clipped = np.clip(self.data, valid_min, valid_max)
            data_out = data_clipped.astype(np.uint16)

        elif bitpix == bitpix_32 and bzero == unsigned_32_bzero and bscale == 1:
            # unsigned 32-bit convention
            valid_min, valid_max = 0, 4294967295
            data_clipped = np.clip(self.data, valid_min, valid_max)
            data_out = data_clipped.astype(np.uint32)

        else:
            # Standard case
            info = None
            if np.issubdtype(target_dtype, np.integer):
                info = np.iinfo(target_dtype)
            elif np.issubdtype(target_dtype, np.floating):
                info = np.finfo(target_dtype)

            if info is not None:
                valid_min, valid_max = info.min, info.max
                data_clipped = np.clip(self.data, valid_min, valid_max)

            data_out = data_clipped.astype(target_dtype)
        self.data = data_out

    def _add_satellite(
        self,
        y_center: int,
        x_center: int,
    ) -> None:
        """Add a simulated satellite blob onto the image."""
        # Satellite parameters are for each new image drawn from a distribution that has been
        # found by analysing test data.
        brightness = self.satellite_brightness_distrib.rvs()
        elongation = self.satellite_elongation_distrib.rvs()
        radius = self.satellite_radius_distrib.rvs() / self.header_simu.get("XBINNING", 1)
        angle = np.random.default_rng().uniform(0, 360)

        sigma_x = np.sqrt(radius**2 + self.sigma_psf**2)
        sigma_y = np.sqrt(
            (radius * elongation) ** 2 + self.sigma_psf**2,
        )  # take into account seeing
        flux = 2 * np.pi * sigma_x * sigma_y * brightness  # convert to total flux

        # Crop patch around the satellite (+/- 3 sigma in each direction)
        half_size_x = int(3 * radius * elongation)
        half_size_y = int(3 * radius * elongation)

        x_min = max(0, int(x_center - half_size_x))
        x_max = min(self.data.shape[1], int(x_center + half_size_x + 1))
        y_min = max(0, int(y_center - half_size_y))
        y_max = min(self.data.shape[0], int(y_center + half_size_y + 1))

        if (y_center > y_max) or (y_center < y_min) or (x_center > x_max) or (x_center < x_min):
            return

        # Coordinate grid for the patch
        yy, xx = np.mgrid[y_min:y_max, x_min:x_max]

        model = GaussianPSF(
            flux=flux,
            x_0=x_center,
            y_0=y_center,
            x_fwhm=sigma_x,
            y_fwhm=sigma_y,
            theta=angle,
        )
        sat_patch = model(xx, yy)
        self.data[y_min:y_max, x_min:x_max] += sat_patch
        return

    def _add_streaks(
        self,
        ra_rate: float,
        dec_rate: float,
        dec: float,
        exposure: float,
        max_streaks: int,
    ) -> None:
        """Add simulated stars streaks to the image data."""
        angle, length = self._compute_streak_params(ra_rate, dec_rate, dec, exposure)
        # Add a random number of streaks
        nb_streaks = np.random.default_rng().integers(0, max_streaks)
        for _ in range(nb_streaks):
            self._add_streak(angle, length)

    def _compute_streak_params(
        self,
        ra_rate: float,
        dec_rate: float,
        dec: float,
        exposure: float,
    ) -> tuple[float, float]:
        """Compute length and angle of streaks."""
        pix_x = self.DEG_PER_PIXEL_X * self.header_simu.get("XBINNING", 1)
        pix_y = self.DEG_PER_PIXEL_Y * self.header_simu.get("YBINNING", 1)
        vx = ra_rate * np.cos(np.deg2rad(dec)) / pix_x
        vy = dec_rate / pix_y
        angle_deg = np.rad2deg(np.arctan2(vy, vx))
        length_px = np.sqrt(vx**2 + vy**2) * exposure

        return angle_deg, length_px

    def _add_streak(
        self,
        angle_deg: float,
        length: float,
        width: int = 2,
    ) -> None:
        """Add a streak defined by angle and length."""
        ny, nx = self.data.shape
        center_y = np.random.default_rng().integers(0, ny)
        center_x = np.random.default_rng().integers(0, nx)
        mean_brightness = self.image_mean + self.stars_brightness_distrib.rvs()
        theta = np.deg2rad(angle_deg)
        dy = (length / 2) * np.sin(theta)
        dx = (length / 2) * np.cos(theta)
        y0 = center_y - dy
        x0 = center_x - dx
        y1 = center_y + dy
        x1 = center_x + dx

        # Compute bounding box for the streak (+ margin for blur)
        margin = int(3 * np.sqrt(self.sigma_psf)) + width + 2
        y_min = max(0, int(min(y0, y1) - margin))
        y_max = min(ny, int(max(y0, y1) + margin))
        x_min = max(0, int(min(x0, x1) - margin))
        x_max = min(nx, int(max(x0, x1) + margin))

        # Create a local mask for this patch
        patch_h, patch_w = y_max - y_min, x_max - x_min
        streak_patch = np.zeros((patch_h, patch_w), dtype=float)

        # Clip coordinates to patch boundaries
        y0_patch = np.clip(round(y0 - y_min), 0, patch_h - 1)
        y1_patch = np.clip(round(y1 - y_min), 0, patch_h - 1)
        x0_patch = np.clip(round(x0 - x_min), 0, patch_w - 1)
        x1_patch = np.clip(round(x1 - x_min), 0, patch_w - 1)

        rr, cc = line(y0_patch, x0_patch, y1_patch, x1_patch)

        # Add width (by shifting the line)
        for w in range(width):
            rr_shifted = np.clip(rr + w, 0, patch_h - 1)
            cc_shifted = np.clip(cc + w, 0, patch_w - 1)
            streak_patch[rr_shifted, cc_shifted] = mean_brightness

        # Apply Gaussian blur locally
        streak_patch = gaussian_filter(streak_patch, sigma=np.sqrt(self.sigma_psf))

        self.data[y_min:y_max, x_min:x_max] += streak_patch

    def _make_background(self) -> None:  # , roi_center):
        """Make a noisy background for the image."""
        # Draw mean and stddev from their Gaussian distributions (computed from test data)
        self.image_mean = self.image_noise_mean_distrib.rvs()
        self.image_std = self.image_noise_std_distrib.rvs()
        self.data = (
            np.copy(self.dummy_full_data) - self.dummy_mean
        ) / self.dummy_std * self.image_std + self.image_mean

    def _map_true_sat_to_pix(
        self,
        time: Time,
        ra_deg: float,
        dec_deg: float,
    ) -> tuple[int, int]:
        """Find position in pixels of the true satellite onto the image."""
        apparent_dec_ra = (
            (self.earth_ephemeris + self.telescope_pos)
            .at(time)
            .observe(self.true_satellite_pos + self.earth_ephemeris)
            .apparent()
        )
        sat_dec, sat_ra, _, _, _, _ = apparent_dec_ra.frame_latlon_and_rates(ICRS)

        center_coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")

        w = WCS(naxis=2)
        w.wcs.crpix = [int(self.full_frame_shape[1] / 2), int(self.full_frame_shape[0] / 2)]
        w.wcs.cdelt = [
            self.DEG_PER_PIXEL_X * self.header_simu.get("XBINNING", 1),
            self.DEG_PER_PIXEL_Y * self.header_simu.get("YBINNING", 1),
        ]
        w.wcs.crval = [center_coord.ra.deg, center_coord.dec.deg]
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

        sat_coord = SkyCoord(ra=sat_ra.degrees * u.deg, dec=sat_dec.degrees * u.deg, frame="icrs")

        x_pix, y_pix = w.world_to_pixel(sat_coord)

        return int(x_pix), int(y_pix)

    def _take_picture(
        self,
        time_now: Time,
        exposure: float,
        ra_deg: float,
        dec_deg: float,
        ra_rate_deg_per_sec: float,
        dec_rate_deg_per_sec: float,
    ) -> None:
        """Simulate the process of taking astronomical picture of the satellite."""
        start = time.perf_counter()
        x, y = self._map_true_sat_to_pix(time_now, ra_deg, dec_deg)
        self.computed_sat_pos = (y, x)
        self.header_simu["RA"] = ra_deg
        self.header_simu["DEC"] = dec_deg
        self.header_simu["EXPTIME"] = exposure
        self._make_background()
        self._add_streaks(ra_rate_deg_per_sec, dec_rate_deg_per_sec, dec_deg, exposure, 6)
        self._add_satellite(y, x)
        self._save_fits()
        time_to_take_pic = time.perf_counter() - start
        time.sleep(max(0, exposure - time_to_take_pic))
        # placed after to simulate that the picture is "saved" only now
        self.last_image_path = self.path / self.filename
        self.CameraState = CameraStates.IDLE
        self.ImageReady = True

    def StartExposure(
        self,
        time_now: Time,
        exposure: float,
        ra_deg: float,
        dec_deg: float,
        ra_rate_deg_per_sec: float,
        dec_rate_deg_per_sec: float,
    ) -> None:
        """Start a non-blocking asynchronous camera take.

        Parameters
        ----------
        time_now: Time
            The time at which the image is taken.
        exposure: float
            The duration of the exposure.
        ra_deg: float
            The right ascension in degrees of the telescope at the start of the take.
        dec_deg: float
            The declination in degrees of the telescope at the start of the take.
        ra_rate_deg_per_sec: float
            The right ascension rate in degrees/sec of the telescope at the start of the take.
        dec_rate_deg_per_sec: float
            The declination rate in degrees/sec of the telescope at the start of the take.

        """
        logger.debug("Creating an image")
        self.CameraState = CameraStates.EXPOSING
        self.ImageReady = False

        self._executor.submit(
            self._take_picture,
            time_now,
            exposure,
            ra_deg,
            dec_deg,
            ra_rate_deg_per_sec,
            dec_rate_deg_per_sec,
        )
        logger.debug("Image created")
