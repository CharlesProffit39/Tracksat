"""Compute update rates."""

import logging
import time
from statistics import mean

import requests
from alpaca.exceptions import (
    AlpacaRequestException,
    DriverException,
    NotConnectedException,
)
from alpaca.telescope import Telescope

import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

i = 0
i_max = 20
ra_times = []
dec_times = []

logger.info(
    "Computing update rates of telescope on %s:%d...",
    config.ASCOM_SERVER_IP,
    config.ASCOM_PORT_HARDWARE,
)
try:
    address = f"{config.ASCOM_SERVER_IP}:{config.ASCOM_PORT_OMNISIM}"
    t = Telescope(address, 0)
    t.Connected = True  # Establish connection
    t.Tracking = True
# Handle various Alpaca and network-related exceptions
except (AlpacaRequestException, NotConnectedException, DriverException):
    logger.exception("Failed to initialize telescope.")
except requests.exceptions.ConnectionError:
    logger.exception("Connection error initializing telescope.")
except requests.exceptions.Timeout:
    logger.exception("Timeout initializing telescope.")
else:
    logger.info("Telescope has been successfully initialized.")

start_total = time.perf_counter()
while i < i_max:
    start = time.perf_counter()
    t.RightAscensionRate = i / 100000
    ra_times.append(time.perf_counter() - start)
    start = time.perf_counter()
    t.DeclinationRate = i / 100000
    dec_times.append(time.perf_counter() - start)
    i += 1

logger.debug(
    "Total time for %d updates: %.6f seconds",
    (i_max * 2),
    (time.perf_counter() - start_total),
)
logger.debug("RA times : %s", ra_times)
logger.info("RA mean duration %d ms.", round(mean(ra_times) * 1000))
logger.debug("Dec times : %s", dec_times)
logger.info("Dec mean duration %d ms.", round(mean(dec_times) * 1000))

logger.info(
    "In 'config.py', set : UPDATE_DURATION = %.3f",
    max(mean(ra_times), mean(dec_times)),
)

t.RightAscensionRate = 0
t.DeclinationRate = 0
t.Tracking = False
t.Connected = False
