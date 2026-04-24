"""Default parameters for running tracksat.py."""

# === START =====================================
# === Alpaca communication ======================
ASCOM_SERVER_IP = "127.0.0.1"
ASCOM_PORT_HARDWARE = 11111
ASCOM_PORT_OMNISIM = 32323
UPDATE_DURATION = 0.5
# === Site info =================================
LAT = 46.309174902108275
LON = 6.134980210616198
ELEV = 459.00
# === Observation parameters ====================
MIN_ALTITUDE_OBS = 40.0
DELAY_BEFORE_DOME_ALIGNED = 60.0
DELAY_BEFORE_FINAL_ALIGNMENT = 15.0
IS_OBSERVABLE_HOURS = 2
TIME_DELAY_TRACKING_START = 1.0
MAX_FOV_MISSES = 1
FOV_AZIMUTH_DEG = 0.9
FOV_ALTITUDE_DEG = 0.6
# === Safety parameters =========================
MIN_ALTITUDE_TELESCOPE = 20.0
MAX_SLEWING_SPEED_DEG_PER_SEC = 5
MAX_ACCEL_DEG_PER_SEC2 = 5
# === Instrument Multi Port 85 parameters =======
IMP_PORT_CAM1 = 1
IMP_PORT_CAM2 = 2
# === SharpCap communication ====================
SHARPCAP_IP = "127.0.0.1"
SHARPCAP_PORT = 9000
CAM1_SAVE_FOLDER = r"C:\Users\Observer\Documents\tracksat_CL_simcam\takes"
CAM1_NAME = "QHY600MPCIE"  # "ZWO ASI2600MC Duo" # "ASCOM OmniSim Camera" # "QHY600MPCIE"
# === Exposure time =============================
EXPOSURE_TIME_S = 0.05
# === Camera physical parameters ================
ARCSEC_PER_PX_X = 0.3
ARCSEC_PER_PX_Y = ARCSEC_PER_PX_X
XBINNING = 4
YBINNING = XBINNING
FULL_FRAME_YX_UNBINNED = (6422, 9600)
ROI_SHAPE_YX_UNBINNED_LARGE = (3200, 3200)
ROI_SHAPE_YX_UNBINNED_SMALL = (1200, 1200)
# === Simulated mount parameters ================
SIMULATED_DELAY = 0.5
# === Simulated camera parameters ===============
SEEING_ARCSEC = 2
# === Small ROI camera parameters ===============
CAM2_SAVE_FOLDER = r"C:\Users\Observer\Documents\tracksat_CL_simcam\takes"
# === Controller parameters =====================
TARGET_CENTER_YX_UNBINNED = (3416, 4558)
TARGET_FOV_YX_UNBINNED = (400, 400)
# FOR INCREMENTAL PID
KP_RA = 0.2
KI_RA = 0.0001
KD_RA = 0.001
ALPHA_RA = 1.0
KP_DEC = 0.2
KI_DEC = 0.0001
KD_DEC = 0.001
ALPHA_DEC = 1.0
# # FOR NORMAL PID
# KP_RA = 0.15
# KI_RA = 0.001
# KD_RA = 0.001
# ALPHA_RA = 1.0
# KP_DEC = 0.15
# KI_DEC = 0.001
# KD_DEC = 0.001
# ALPHA_DEC = 1.0
# # FOR SIMULATED PID
# KP_RA = 0.3
# KI_RA = 0.0001
# KD_RA = 0.001
# ALPHA_RA = 1.0
# KP_DEC = 0.3
# KI_DEC = 0.0001
# KD_DEC = 0.001
# ALPHA_DEC = 1.0
# === END =======================================
