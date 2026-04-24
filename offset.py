"""Code for computing where the center of camera 2 will appear in image of camera 1."""

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

warnings.filterwarnings("ignore", category=FITSFixedWarning)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

fits_first_cam = None
fits_second_cam = None

if __name__ == "__main__":
    # Get WCS for first camera
    input(
        "This is the procedure to get WCS solutions for the satellite track FITS files. \n\
Press Enter to continue...\n",
    )

    input(
        "Go to https://nova.astrometry.net/upload and upload the first camera FITS file.\n\
Go to 'Advanced Settings' and select 'CRPIX in center'. Do not change any other settings.\n\
Press Enter to continue...\n",
    )

    input(
        "Click on 'Go to the results page' when the calibration is done.\n\
Download the 'WCS file' (named 'wcs.fits') and save it as 'wcs1.fits'. \n\
Press Enter to continue...\n",
    )

    fits_first_cam = input(
        "Give the full path to the first camera FITS file \
(i.e. C:/path/to/wcs1.fits) : ",
    )

    fits_first_cam = Path(fits_first_cam)
    if not fits_first_cam.exists():
        logger.error("The provided path does not exist.")
        sys.exit(1)
    try:
        hdulist = fits.open(fits_first_cam)
        w_first_cam = WCS(hdulist[0].header)
    except (MemoryError, ValueError, KeyError):
        logger.exception("The provided file could not be opened or does not contain a valid WCS.")
        sys.exit(1)

    # Get WCS for second camera
    input(
        "\nDo the same procedure for the second camera FITS file : save it as 'wcs2.fits'.\n\
Press Enter to continue...\n",
    )

    fits_second_cam = input(
        "Give the full path to the second camera FITS file \
(i.e. C:/path/to/wcs2.fits) : ",
    )

    fits_second_cam = Path(fits_second_cam)
    if not fits_second_cam.exists():
        logger.error("The provided path does not exist.")
        sys.exit(1)
    try:
        hdulist = fits.open(fits_second_cam)
        w_second_cam = WCS(hdulist[0].header)
    except (MemoryError, ValueError, KeyError):
        logger.exception("The provided file could not be opened or does not contain a valid WCS.")
        sys.exit(1)

    # Compute the offset between the center of both cameras
    px_coords_cam_2_center = np.array(w_second_cam.wcs.crpix).reshape(1, 2)
    ra_dec_center_cam_2 = w_second_cam.wcs_pix2world(px_coords_cam_2_center, 0)
    px_coords_cam_2_center_in_cam_1 = w_first_cam.wcs_world2pix(ra_dec_center_cam_2, 0)
    logger.info("Pixel coordinates of the center of camera 2 in camera 1 frame (unbinned): ")
    logger.info("X : %d", round(px_coords_cam_2_center_in_cam_1[0][0]))
    logger.info("Y : %d", round(px_coords_cam_2_center_in_cam_1[0][1]))
    logger.info(
        "In 'config.py', set : TARGET_CENTER_YX_UNBINNED = (%d, %d)",
        round(px_coords_cam_2_center_in_cam_1[0][1]),
        round(px_coords_cam_2_center_in_cam_1[0][0]),
    )
    logger.info("Goodbye!")
