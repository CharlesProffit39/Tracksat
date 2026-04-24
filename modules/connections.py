"""Module to manage connections to ASCOM Alpaca devices and SharpCap."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

    from alpaca.dome import Camera, Dome

import asyncio
import logging

import requests
from alpaca.exceptions import (
    AlpacaRequestException,
    DriverException,
    NotConnectedException,
)
from alpaca.telescope import Telescope

from modules.bp_imp85 import Imp85

logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manage connections to ASCOM Alpaca devices and SharpCap."""

    def __init__(
        self,
        csts: argparse.Namespace,
    ) -> None:
        """Initialize connection manager attributes."""
        self.csts = csts
        self.ascom_telescope = None
        self.ascom_small_camera = None
        self.Imp = None
        self.reader = None
        self.writer = None

    # @property
    # def ascom_telescope(self) -> Telescope:
    #     """Get the connected ASCOM telescope."""
    #     if self.ascom_telescope is None:
    #         raise RuntimeError
    #     return self.ascom_telescope

    # @property
    # def simulated_camera(self) -> SimulatedCam:
    #     """Get the connected simulated camera."""
    #     if self.simulated_camera is None:
    #         raise RuntimeError
    #     return self.simulated_camera

    # @property
    # def Imp(self) -> Imp85:
    #     """Get the connected Instrument Multi Port 85."""
    #     if self.Imp is None:
    #         raise RuntimeError
    #     return self.Imp

    def _initialize_device(
        self,
        device_class: type[Telescope | Camera | Dome],
        index: int,
        name: str,
    ) -> Telescope | Camera | Dome | None:
        """Initialize and connect to an Alpaca device, handling common exceptions.

        This function attempts to create an instance of the specified Alpaca device
        (such as Telescope, Camera, or Dome), sets its Connected property to True, and
        logs success or failure. If the port is invalid or any connection errors occur,
        the function logs an error and returns None.

        Parameters
        ----------
        device_class: type[Telescope | Camera | Dome]
            Alpaca device constructor.

        index: int
            Device index on the Alpaca server (if there are multiple devices on one site).

        name: str
            Friendly name for logging (e.g., "Telescope").

        Returns
        -------
        Instance of the device if successful, or None on failure.

        """
        # Validate port range before attempting connection
        logger.info("Initializing %s on %s:%d...", name, self.csts.ASCOM_IP, self.csts.ASCOM_PORT)
        try:
            address = f"{self.csts.ASCOM_IP}:{self.csts.ASCOM_PORT}"
            device = device_class(address, index)
            device.Connected = True  # Establish connection
        # Handle various Alpaca and network-related exceptions
        except (AlpacaRequestException, NotConnectedException, DriverException):
            logger.exception("Failed to initialize %s.", name)
            raise
        except requests.exceptions.ConnectionError:
            logger.exception("Connection error initializing %s.", name)
            raise
        except requests.exceptions.Timeout:
            logger.exception("Timeout initializing %s.", name)
            raise
        else:
            if not isinstance(device, device_class):
                msg = f"{name} failed to initialize."
                raise ConnectionError(msg)
            logger.info("%s has been successfully initialized.", name)
            return device

    async def _connect_to_sharpcap(self) -> None:
        """Establish connection and return reader/writer pair.

        This function tries to open a local connection on localhost and provided port with the
        SharpCap script. It then proceeds to send a message to this SharpCap script containing
        the NORAD ID in order to create the right saving folder.
        """
        try:
            logger.info(
                "Connecting to SharpCap at %s:%s...",
                str(self.csts.SHARPCAP_IP),
                str(self.csts.SHARPCAP_PORT),
            )
            # Opens a connection with SharpCap script on the LAN to send commands from this script
            # to SharpCap script : name of the object, running the capture sequence and stopping
            # the capture sequence.
            self.reader, self.writer = await asyncio.open_connection(
                self.csts.SHARPCAP_IP,
                self.csts.SHARPCAP_PORT,
            )
        except ConnectionRefusedError:
            logger.exception(
                "Connection refused : no server listening on %s:%s...",
                str(self.csts.SHARPCAP_IP),
                str(self.csts.SHARPCAP_PORT),
            )
            raise
        except TimeoutError:
            logger.exception(
                "Timeout connecting to %s:%s...",
                str(self.csts.SHARPCAP_IP),
                str(self.csts.SHARPCAP_PORT),
            )
            raise
        else:
            logger.info("Connected to SharpCap.")
            await self.send_sharpcap_command("O:" + str(self.csts.NORAD_ID))
            logger.info("SharpCap path set.")

    async def send_sharpcap_command(
        self,
        cmd: str,
    ) -> None:
        """Send one command and wait for response.

        Parameters
        ----------
        cmd : str
            The command to send (either "C" for running the sequence capture, "O:XXXXXX" to
            indicate the object's NORAD ID XXXXXX or "E" to stop the sequence capture and
            stop and disconnect the SharpCap script).

        """
        try:
            # Send command on the opened connection.
            self.writer.write(cmd.encode("utf-8"))
            await self.writer.drain()
            # Wait for response
            data = await self.reader.read(1024)
            response = data.decode("utf-8").strip()
            logger.debug("Received response : %s.", response)
        except Exception:
            logger.exception("An exception occured when sending a command to SharpCap.")

    async def connect_devices(self) -> None:
        """Establish necessary ASCOM, SharpCap and IMP connections.

        Raises
        ------
        ConnectionError
            If one of the instruments cannot establish a connection.

        """
        try:
            # Initialize telescope
            self.ascom_telescope = self._initialize_device(Telescope, 0, "Telescope")

            # Initialize Instrument Multi Port 85
            # [FIXME] Using set_port() method from Baader crashes the code. In the future, if
            # resolved it could be used to automatically switch to the second camera.
            self.Imp = Imp85("192.168.2.100")
            # self.Imp.set_port(1) # Reset to default camera on port 1 # [FIXME]

            # Initialize camera
            if not self.csts.SIMULATED_CAMERA:
                await self._connect_to_sharpcap()

        except Exception:
            logger.info("An exception occured when trying to connect to devices.")
            raise

    async def disconnect_devices(self) -> None:
        """Disconnect cleanly all devices."""
        if self.ascom_telescope is not None:
            # This ensures the telescope is not moving, and erases custom rates set during the
            # tracking loop.
            self.ascom_telescope.RightAscensionRate = 0
            self.ascom_telescope.DeclinationRate = 0
            self.ascom_telescope.Tracking = False
            self.ascom_telescope.Connected = False
        if not self.csts.SIMULATED_CAMERA and self.writer is not None:
            await self.send_sharpcap_command("E")  # Abort exposure in SharpCap
        if self.ascom_small_camera is not None:
            self.ascom_small_camera.Connected = False
        logger.info("Tracking stopped and telescope disconnected.")
        logger.info("All devices disconnected.")
