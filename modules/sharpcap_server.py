"""SharpCap script to manage the camera through SharpCap."""

import socket
import sys
import time
from pathlib import Path

import clr

# Add the folder containing this script to sys.path
script_dir = Path(__file__).parent  # current script folder
if script_dir not in sys.path:
    sys.path.append(script_dir)

import config

clr.AddReference("SharpCap")
from SharpCap.UI import CaptureLimitType

# --- CONFIGURATION ---
HOST = config.SHARPCAP_IP
PORT = config.SHARPCAP_PORT
SAVE_PATH = config.CAM1_SAVE_FOLDER
EXPOSURE_MS = config.EXPOSURE_TIME_S * 1000
NAME = config.CAM1_NAME
BINNING_BXB = str(config.XBINNING) + "x" + str(config.YBINNING)
BINNING_B = str(config.XBINNING)
COLOR = "MONO16"
OBJECT = None

if not Path(SAVE_PATH).exists():
    Path(SAVE_PATH).mkdir(parents=True)

# --- Camera setup ---
print("Running setup ...")
SharpCap.SelectedCamera = SharpCap.Cameras.Find(lambda x: x.DeviceName == NAME)
if SharpCap.SelectedCamera is None:
    msg = f"0/6 [ERROR] Camera '{NAME}' not found"
    raise ValueError(msg)
else:
    print(f"0/6 [OK] Camera '{NAME}' found")

if hasattr(SharpCap.Settings, "CaptureFolder"):
    SharpCap.Settings.CaptureFolder = SAVE_PATH
    print(f"1/6 [OK] Set capture folder to {SAVE_PATH}")
else:
    print("1/6 [WARNING] SharpCap.Settings.CaptureFolder not available")

if hasattr(SharpCap.SelectedCamera.Controls.OutputFormat, "Value"):  # normally always available
    if "FITS files (*.fits)" in SharpCap.SelectedCamera.Controls.OutputFormat.AvailableValues:
        SharpCap.SelectedCamera.Controls.OutputFormat.Value = "FITS files (*.fits)"
        print("2/6 [OK] Output format set to FITS")
    else:
        print("2/6 [WARNING] Could not set SharpCap.SelectedCamera.Controls.OutputFormat to FITS")
else:
    print("2/6 [WARNING] Could not set SharpCap.SelectedCamera.Controls.OutputFormat to FITS")

if hasattr(SharpCap.SelectedCamera.CaptureConfig, "CaptureLimitType"):
    SharpCap.SelectedCamera.CaptureConfig.CaptureLimitType = CaptureLimitType.Unlimited
    print("3/6 [OK] SharpCap.SelectedCamera.CaptureConfig.CaptureLimitType set to Unlimited")
else:
    print("3/6 [WARNING] Could not set SharpCap.SelectedCamera.CaptureConfig.CaptureLimitType")

if hasattr(SharpCap.SelectedCamera.Controls.Exposure, "ExposureMs"):  # normally always available
    SharpCap.SelectedCamera.Controls.Exposure.ExposureMs = EXPOSURE_MS
    print("4/6 [OK] Exposure set")
else:
    print("4/6 [WARNING] Could not set SharpCap.SelectedCamera.Controls.Exposure")

if hasattr(SharpCap.SelectedCamera.Controls.Binning, "Value"):
    if BINNING_BXB in SharpCap.SelectedCamera.Controls.Binning.AvailableValues:
        SharpCap.SelectedCamera.Controls.Binning.Value = BINNING_BXB
        print(f"5/6 [OK] Binning set to {BINNING_BXB}")
    elif BINNING_B in SharpCap.SelectedCamera.Controls.Binning.AvailableValues:
        SharpCap.SelectedCamera.Controls.Binning.Value = BINNING_B
        print(f"5/6 [OK] Binning set to {BINNING_B}")
    else:
        print("5/6 [WARNING] Could not set SharpCap.SelectedCamera.Controls.Binning")
else:
    print("5/6 [WARNING] Could not set SharpCap.SelectedCamera.Controls.Binning")

if hasattr(SharpCap.SelectedCamera.Controls.ColourSpace, "Value"):
    if COLOR in SharpCap.SelectedCamera.Controls.ColourSpace.AvailableValues:
        SharpCap.SelectedCamera.Controls.ColourSpace.Value = COLOR
        print(f"6/6 [OK] Colour space set to {COLOR}")
    else:
        print("6/6 [WARNING] Could not set SharpCap.SelectedCamera.Controls.ColourSpace")
else:
    print("6/6 [WARNING] Could not set SharpCap.SelectedCamera.Controls.ColourSpace")

SharpCap.Settings.CreateSubfolderForSequence = False
print("Setup done.")

i = 0
capture_in_progress = False
running = True
c, addr = None, None

try:
    # --- Server setup ---
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    server.settimeout(0.5)

    print(f"SharpCap Socket Listener started on {HOST}:{PORT}")
    print("Waiting for connection...")

    while running:
        try:
            c, addr = server.accept()
            print("Connected by", addr)
            break
        except socket.timeout:
            time.sleep(1)

    while running:
        data = c.recv(1024)
        if not data:
            break

        cmd = data.decode("utf-8").strip().upper()
        print("Received:", cmd)

        # Object
        if cmd.startswith("O:"):
            cmd = cmd.split(":")
            OBJECT = cmd[1]
            if hasattr(SharpCap, "TargetName"):
                SharpCap.TargetName = OBJECT
                print(f"Set target name to {OBJECT}")
                c.send(b"OK\n")
            else:
                c.send(b"Not able to set object name.\n")
                print("SharpCap.TargetName not available")

        # Capture
        elif cmd == "C":
            if not capture_in_progress:
                SharpCap.SelectedCamera.PrepareToCapture()
                SharpCap.SelectedCamera.RunCapture()
                capture_in_progress = True
                print("Capture started.")
                c.send(b"OK\n")
            else:
                print("Capture already in progress.")
                c.send(b"BUSY\n")

        # Stop
        elif cmd == "S":
            if capture_in_progress:
                SharpCap.SelectedCamera.StopCapture()
                capture_in_progress = False
                print("Stopping capture...")
                c.send(b"OK\n")
            else:
                print("Not capturing")
                c.send(b"NOOP\n")

        # Exit
        elif cmd == "E":
            if capture_in_progress:
                SharpCap.SelectedCamera.StopCapture()
            print("Exit command received.")
            c.send(b"BYE\n")
            running = False

        else:
            print("Unknown command:", cmd)
            c.send(b"UNKNOWN\n")

        i += 1

except KeyboardInterrupt:
    print("KeyboardInterrupt received. Exiting...")

finally:
    if capture_in_progress:
        SharpCap.SelectedCamera.StopCapture()
    if c is not None:
        c.close()
    server.close()
    print("SharpCap listener stopping...")
    time.sleep(3)
    print("SharpCap listener stopped.")


# to kill connection process :
# netstat -ano | find ":9000"
# taskkill /PID 4364 /F
