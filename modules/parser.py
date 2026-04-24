"""Parser for configuring parameters, either default from config.py or at run-time."""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
from skyfield.api import load, wgs84

import config

logger = logging.getLogger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments for the satellite tracking program.

    Returns:
        An argparse.Namespace object containing all parameters.

    """
    # === Argument parser ===
    parser = argparse.ArgumentParser(
        description="Track a satellite pass by NORAD ID using Alpaca and Skyfield.",
    )

    parser.add_argument(
        "--arcsec-per-px",
        type=float,
        dest="ARCSEC_PER_PX_X",
        default=config.ARCSEC_PER_PX_X,
        metavar="",
        help=f"FOV (symmetrical) of a single pixel in arcsec \
                            (default: {config.ARCSEC_PER_PX_X}).",
    )

    # ASCOM connection
    parser.add_argument(
        "--ascom-ip",
        type=str,
        dest="ASCOM_IP",
        default=config.ASCOM_SERVER_IP,
        metavar="",
        help=f"ASCOM server IP (default: {config.ASCOM_SERVER_IP}).",
    )
    parser.add_argument(
        "--ascom-port-hard",
        type=int,
        dest="ASCOM_PORT_HARDWARE",
        default=config.ASCOM_PORT_HARDWARE,
        metavar="",
        help=f"ASCOM server hardware port (default: {config.ASCOM_PORT_HARDWARE}).",
    )
    parser.add_argument(
        "--ascom-port-sim",
        type=int,
        dest="ASCOM_PORT_OMNISIM",
        default=config.ASCOM_PORT_OMNISIM,
        metavar="",
        help=f"ASCOM server Omnisim port (default: {config.ASCOM_PORT_OMNISIM}).",
    )

    parser.add_argument(
        "-b",
        "--binning",
        type=int,
        dest="XBINNING",
        default=config.XBINNING,
        metavar="",
        help=f"Binning b to have symmetrical binning bxb \
                            (default: {config.XBINNING}).",
    )

    # Observation and telescope limits
    parser.add_argument(
        "-d",
        "--dt-alignment",
        type=float,
        dest="DELAY_BEFORE_FINAL_ALIGNMENT",
        default=config.DELAY_BEFORE_FINAL_ALIGNMENT,
        metavar="",
        help=f"Delay (s) before final alignment procedure \
                            (default: {config.DELAY_BEFORE_FINAL_ALIGNMENT}).",
    )
    parser.add_argument(
        "--dt-dome",
        type=float,
        dest="DELTA_TIME_OBS_CHECK",
        default=config.DELAY_BEFORE_DOME_ALIGNED,
        metavar="",
        help=f"Delay (s) to allow dome to align with telescope \
                            (default: {config.DELAY_BEFORE_DOME_ALIGNED}).",
    )
    parser.add_argument(
        "-D",
        "--dt-start-track",
        type=float,
        dest="TIME_DELAY_TRACKING_START",
        default=config.TIME_DELAY_TRACKING_START,
        metavar="",
        help=f"Start tracking this many seconds before theoretical rise\
                            (default: {config.TIME_DELAY_TRACKING_START}).",
    )

    parser.add_argument(
        "--elev",
        type=float,
        default=config.ELEV,
        metavar="",
        help=f"Telescope elevation (m) (default: {config.ELEV}).",
    )

    parser.add_argument(
        "-e",
        "--exposure",
        type=float,
        dest="EXPOSURE",
        default=config.EXPOSURE_TIME_S,
        metavar="",
        help=f"Simulated camera exposure time in sec \
                            (default: {config.EXPOSURE_TIME_S}).",
    )

    parser.add_argument(
        "--fov-alt-deg",
        type=float,
        dest="FOV_ALTITUDE_DEG",
        default=config.FOV_ALTITUDE_DEG,
        metavar="",
        help=f"Field of view along altitude of the camera (°) \
                            (default: {config.FOV_ALTITUDE_DEG}).",
    )

    parser.add_argument(
        "--fov-az-deg",
        type=float,
        dest="FOV_AZIMUTH_DEG",
        default=config.FOV_AZIMUTH_DEG,
        metavar="",
        help=f"Field of view along azimuth of the camera (°) \
                            (default: {config.FOV_AZIMUTH_DEG}).",
    )

    parser.add_argument(
        "--fov-cam2",
        type=tuple,
        dest="TARGET_FOV_YX_UNBINNED",
        default=config.TARGET_FOV_YX_UNBINNED,
        metavar="",
        help=f"small camera field of view \
                            (default: {config.TARGET_FOV_YX_UNBINNED}).",
    )

    parser.add_argument(
        "--full-frame-cam1",
        type=tuple,
        dest="FULL_FRAME_UNBINNED",
        default=config.FULL_FRAME_YX_UNBINNED,
        metavar="",
        help=f"YX full frame in unbinned pixels \
                            (default: {config.FULL_FRAME_YX_UNBINNED}).",
    )

    # IMP configuration
    parser.add_argument(
        "--imp-cam1",
        type=int,
        dest="DEFAULT_CAM_IMP_PORT",
        default=config.IMP_PORT_CAM1,
        metavar="",
        help=f"Large fov camera imp port \
                            (default: {config.IMP_PORT_CAM1}).",
    )
    parser.add_argument(
        "--imp-cam2",
        type=int,
        dest="SMALL_CAM_IMP_PORT",
        default=config.IMP_PORT_CAM2,
        metavar="",
        help=f"Small fov camera imp port \
                            (default: {config.IMP_PORT_CAM2}).",
    )

    parser.add_argument(
        "--is-obs-hours",
        type=int,
        dest="IS_OBSERVABLE_HOURS",
        default=config.IS_OBSERVABLE_HOURS,
        metavar="",
        help=f"Time window (hours) to check satellite observability \
                            (default: {config.IS_OBSERVABLE_HOURS}).",
    )

    # Site info
    parser.add_argument(
        "--lat",
        type=float,
        default=config.LAT,
        metavar="",
        help=f"Telescope latitude (default: {config.LAT}).",
    )
    parser.add_argument(
        "--lon",
        type=float,
        default=config.LON,
        metavar="",
        help=f"Telescope longitude (default: {config.LON}).",
    )

    parser.add_argument(
        "--max-accel",
        type=float,
        dest="MAX_ACCEL",
        default=config.MAX_ACCEL_DEG_PER_SEC2,
        metavar="",
        help=f"Mount maximum acceleration in °/s² \
                            (default: {config.MAX_ACCEL_DEG_PER_SEC2}).",
    )

    # Telescope control limits
    parser.add_argument(
        "--max-misses",
        type=int,
        dest="MAX_FOV_MISSES",
        default=config.MAX_FOV_MISSES,
        metavar="",
        help=f"Maximum tolerated consecutive misses of satellite in FOV\
                            (default: {config.MAX_FOV_MISSES}).",
    )

    parser.add_argument(
        "--max-roi-cam1",
        type=tuple,
        dest="ROI_FRAME_UNBINNED_MAX",
        default=config.ROI_SHAPE_YX_UNBINNED_LARGE,
        metavar="",
        help=f"YX max ROI frame in unbinned pixels \
                            (default: {config.ROI_SHAPE_YX_UNBINNED_LARGE}).",
    )

    parser.add_argument(
        "--max-speed",
        type=float,
        dest="MAX_SPEED",
        default=config.MAX_SLEWING_SPEED_DEG_PER_SEC,
        metavar="",
        help=f"Mount maximum speed in °/s \
                            (default: {config.MAX_SLEWING_SPEED_DEG_PER_SEC}).",
    )

    parser.add_argument(
        "-m",
        "--min-alt-obs",
        type=float,
        dest="MIN_ALTITUDE_OBS",
        default=config.MIN_ALTITUDE_OBS,
        metavar="",
        help=f"Minimum elevation angle (°) to track \
                            (default: {config.MIN_ALTITUDE_OBS}).",
    )
    parser.add_argument(
        "--min-alt-telescope",
        type=float,
        dest="MIN_ALTITUDE_TELESCOPE",
        default=config.MIN_ALTITUDE_TELESCOPE,
        metavar="",
        help=f"Minimum telescope altitude (°) for safety \
                            (default: {config.MIN_ALTITUDE_TELESCOPE}).",
    )

    parser.add_argument(
        "--min-roi-cam1",
        type=tuple,
        dest="ROI_FRAME_UNBINNED_MIN",
        default=config.ROI_SHAPE_YX_UNBINNED_SMALL,
        metavar="",
        help=f"YX min ROI frame in binned pixels \
                            (default: {config.ROI_SHAPE_YX_UNBINNED_SMALL}).",
    )

    # Omni simulator toggle
    parser.add_argument(
        "-O",
        "--omnisim-mount",
        dest="OMNISIM_MOUNT",
        action="store_true",
        help="Enable OMNISIM mount (disabled by default)",
    )
    parser.set_defaults(OMNISIM_MOUNT=False)

    # Operation mode
    parser.add_argument(
        "-o",
        "--open-loop",
        dest="CLOSED_LOOP",
        action="store_false",
        help="Set tracking to open-loop operation (default is closed-loop)",
    )
    parser.set_defaults(CLOSED_LOOP=True)

    # Simulated camera parameters
    parser.add_argument(
        "--seeing-arcsec",
        type=float,
        dest="SEEING_ARCSEC",
        default=config.SEEING_ARCSEC,
        metavar="",
        help=f"Replicate seeing condition of the sky \
                            (default: {config.SEEING_ARCSEC}).",
    )

    # Show plots
    parser.add_argument(
        "-s",
        "--show-plots",
        dest="SHOW_PLOTS",
        action="store_true",
        help="Enable plotting (disabled by default)",
    )
    parser.set_defaults(SHOW_PLOTS=False)

    # SharpCap connection
    parser.add_argument(
        "--sharpcap-ip",
        type=str,
        dest="SHARPCAP_IP",
        default=config.SHARPCAP_IP,
        metavar="",
        help=f"SharpCap server IP \
                            (default: {config.SHARPCAP_IP}).",
    )
    parser.add_argument(
        "--sharpcap-port",
        type=int,
        dest="SHARPCAP_PORT",
        default=config.SHARPCAP_PORT,
        metavar="",
        help=f"SharpCap server port \
                            (default: {config.SHARPCAP_PORT}).",
    )

    parser.add_argument(
        "-S",
        "--sim-cam",
        dest="SIMULATED_CAMERA",
        action="store_true",
        help="Enable simulated cam (disabled by default)",
    )
    parser.set_defaults(SIMULATED_CAMERA=False)

    # Simulated mount parameters
    parser.add_argument(
        "--sim-mount-delay",
        type=float,
        dest="SIMULATED_DELAY",
        default=config.SIMULATED_DELAY,
        metavar="",
        help=f"Simulated mount delay to put ASCOM rates \
                            (default: {config.SIMULATED_DELAY}).",
    )

    # Small camera parameters
    parser.add_argument(
        "-t",
        "--target",
        type=tuple,
        dest="TARGET_CENTER_UNBINNED",
        default=config.TARGET_CENTER_YX_UNBINNED,
        metavar="",
        help=f"Target for closed-loop control. If unsure of this param,\
            run 'offset.py' (default: {config.TARGET_CENTER_YX_UNBINNED}).",
    )

    parser.add_argument(
        "--update-duration",
        type=float,
        dest="UPDATE_DURATION",
        default=config.UPDATE_DURATION,
        metavar="",
        help=f"Duration of http ASCOM requests. If unsure of this param,\
            run 'rates.py' (default: {config.UPDATE_DURATION}).",
    )

    args = parser.parse_args()

    # Process arguments and add ones too important / big to be modified at run-time
    planets = load("de421.bsp")
    args.EARTH = planets["earth"]
    args.TELESCOPE = wgs84.latlon(args.lat, args.lon, args.elev)
    args.MAX_ACCEL = args.MAX_ACCEL * np.pi / 180
    args.REACHED_THRESHOLD = 5
    args.POINTING_ACCURACY = 0.001
    args.SAVE_PATH_SMALL_CAM = config.CAM2_SAVE_FOLDER
    args.SAVE_PATH_FIRST_CAM = config.CAM1_SAVE_FOLDER
    args.NUMBER_OF_PORTS = 65535
    args.DEG_PER_PX_X = args.ARCSEC_PER_PX_X / 3600
    args.DEG_PER_PX_Y = args.DEG_PER_PX_X
    args.YBINNING = args.XBINNING
    args.FULL_FRAME = (
        round(args.FULL_FRAME_UNBINNED[0] / args.YBINNING),
        round(args.FULL_FRAME_UNBINNED[1] / args.XBINNING),
    )
    args.ROI_FRAME_MAX = (
        round(args.ROI_FRAME_UNBINNED_MAX[0] / args.YBINNING),
        round(args.ROI_FRAME_UNBINNED_MAX[1] / args.XBINNING),
    )
    args.ROI_FRAME_MIN = (
        round(args.ROI_FRAME_UNBINNED_MIN[0] / args.YBINNING),
        round(args.ROI_FRAME_UNBINNED_MIN[1] / args.XBINNING),
    )
    args.TARGET_CENTER = (
        round(args.TARGET_CENTER_UNBINNED[0] / args.YBINNING),
        round(args.TARGET_CENTER_UNBINNED[1] / args.XBINNING),
    )
    args.TARGET_FOV = (
        round(args.TARGET_FOV_YX_UNBINNED[0] / args.YBINNING),
        round(args.TARGET_FOV_YX_UNBINNED[1] / args.XBINNING),
    )

    args.KP_RA = config.KP_RA
    args.KI_RA = config.KI_RA
    args.KD_RA = config.KD_RA
    args.ALPHA_RA = config.ALPHA_RA
    args.KP_DEC = config.KP_DEC
    args.KI_DEC = config.KI_DEC
    args.KD_DEC = config.KD_DEC
    args.ALPHA_DEC = config.ALPHA_DEC

    _check_arguments(args)

    return args


def _check_arguments(args: argparse.Namespace) -> None:
    """Check the validity of arguments."""
    if not 0 <= args.ASCOM_PORT_OMNISIM <= args.NUMBER_OF_PORTS:
        logger.error("Invalid port: %d. Port must be in [0,65535].", args.ASCOM_PORT_OMNISIM)
        logger.error("Please change the port provided in config.py : ASCOM_PORT_OMNISIM")
        sys.exit(0)
    if not 0 <= args.ASCOM_PORT_HARDWARE <= args.NUMBER_OF_PORTS:
        logger.error("Invalid port: %d. Port must be in [0,65535].", args.ASCOM_PORT_HARDWARE)
        logger.error("Please change the port provided in config.py : ASCOM_PORT_HARDWARE")
        sys.exit(0)
    if args.OMNISIM_MOUNT:
        logger.info("Using Omnisim mount.")
        logger.warning("Check that you launched ASCOM Omni-Simulators.")
        args.ASCOM_PORT = args.ASCOM_PORT_OMNISIM
    else:
        logger.info("Using real mount.")
        logger.warning("Check that you launched ASCOM Remote Server.")
        args.ASCOM_PORT = args.ASCOM_PORT_HARDWARE
    if args.SIMULATED_CAMERA:
        logger.info("Using simulated camera.")
    else:
        logger.info("Using real camera through SharpCap.")
        logger.warning("Check that you launched SharpCap script sharpcap_server.py")
    if not Path(args.SAVE_PATH_SMALL_CAM).exists():
        logger.error("The provided path to save images of small camera does not exist.")
        logger.error("Please change the path provided in config.py : CAM2_PATH")
        sys.exit(0)
    if not Path(args.SAVE_PATH_FIRST_CAM).exists():
        logger.error("The provided path to save images of main camera does not exist.")
        logger.error("Please change the path provided in config.py : CAM1_PATH")
        sys.exit(0)
    if args.XBINNING != args.YBINNING:
        logger.error("Binning must be symmetrical (asymmetrical binning not implemented for now)")
        logger.error("Please change the binning parameters in config.py : XBINNING and YBINNING")
        sys.exit(0)
    if (args.FULL_FRAME_UNBINNED[0] < args.ROI_FRAME_UNBINNED_MAX[0]) or (
        args.FULL_FRAME_UNBINNED[1] < args.ROI_FRAME_UNBINNED_MAX[1]
    ):
        logger.error("Provided ROI_SHAPE_YX_UNBINNED_LARGE is bigger than FULL_FRAME_YX_UNBINNED")
        logger.error("Please modify accordingly these two parameters in config.py")
        sys.exit(0)
    if (args.FULL_FRAME_UNBINNED[0] < args.ROI_FRAME_UNBINNED_MIN[0]) or (
        args.FULL_FRAME_UNBINNED[1] < args.ROI_FRAME_UNBINNED_MIN[1]
    ):
        logger.error("Provided ROI_SHAPE_YX_UNBINNED_SMALL is bigger than FULL_FRAME_YX_UNBINNED")
        logger.error("Please modify accordingly these two parameters in config.py")
        sys.exit(0)
    if (args.ROI_FRAME_UNBINNED_MAX[0] < args.ROI_FRAME_UNBINNED_MIN[0]) or (
        args.ROI_FRAME_UNBINNED_MAX[1] < args.ROI_FRAME_UNBINNED_MIN[1]
    ):
        logger.error("ROI_SHAPE_YX_UNBINNED_SMALL is bigger than FULL_FRAME_YX_UNBINNED_LARGE")
        logger.error("Please modify accordingly these two parameters in config.py")
        sys.exit(0)
    if (args.FULL_FRAME_UNBINNED[0] < args.TARGET_CENTER_UNBINNED[0]) or (
        args.FULL_FRAME_UNBINNED[1] < args.TARGET_CENTER_UNBINNED[1]
    ):
        logger.error("TARGET_CENTER_YX_UNBINNED is bigger than FULL_FRAME_YX_UNBINNED")
        logger.error("Please modify accordingly these two parameters in config.py")
        sys.exit(0)
    if (args.FULL_FRAME_UNBINNED[0] < args.TARGET_FOV_YX_UNBINNED[0]) or (
        args.FULL_FRAME_UNBINNED[1] < args.TARGET_FOV_YX_UNBINNED[1]
    ):
        logger.error("TARGET_FOV_YX_UNBINNED is bigger than FULL_FRAME_YX_UNBINNED")
        logger.error("Please modify accordingly these two parameters in config.py")
        sys.exit(0)
