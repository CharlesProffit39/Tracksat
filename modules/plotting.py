"""Functions to create plots from log data."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from log import Log

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import cm

if TYPE_CHECKING:
    from datetime import datetime

    from matplotlib.axes import Axes

logger = logging.getLogger(__name__)


# ===================== Generic helper =====================


def _plot_timeseries(
    ax: Axes,
    timestamps: list[list[datetime]],
    values: list[list[float]],
    legends: list[str],
    title: str,
) -> None:
    plotted = False

    for ts, y, label in zip(timestamps, values, legends, strict=False):
        if ts and y and len(ts) == len(y):
            ax.plot(ts, y, label=label)
            plotted = True
        else:
            logger.warning("Skipping plot '%s' due to missing data", label)

    if plotted:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center")

    ax.set_title(title)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))


# ===================== Plots =====================


def _plot_states_vs_satellite(log: Log, save_dir: Path) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)

    pairs = [
        ("RA", log.telescope.ra, log.tle_satellite.ra),
        ("Dec", log.telescope.dec, log.tle_satellite.dec),
        ("Alt", log.telescope.alt, log.tle_satellite.alt),
        ("Az", log.telescope.az, log.tle_satellite.az),
    ]

    for ax, (name, tel, sat) in zip(axes.flat, pairs, strict=True):
        _plot_timeseries(
            ax,
            [log.telescope.timestamps, log.tle_satellite.timestamps],
            [tel, sat],
            ["Telescope", "Satellite (TLE)"],
            f"{name} - Telescope vs Satellite",
        )

    fig.savefig(save_dir / "states_vs_satellite.png", dpi=150)
    return fig


def _plot_closed_loop_errors(log: Log, save_dir: Path) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))

    _plot_timeseries(
        ax,
        [log.closed_loop_errors.timestamps] * 2,
        [
            log.closed_loop_errors.ra,
            log.closed_loop_errors.dec,
        ],
        ["RA error (deg)", "Dec error (deg)"],
        "Closed-loop pointing errors",
    )

    fig.savefig(save_dir / "closed_loop_errors.png", dpi=150)
    return fig


def _plot_closed_loop_commands(log: Log, save_dir: Path) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))

    _plot_timeseries(
        ax,
        [
            log.closed_loop_commands.timestamps_ra,
            log.closed_loop_commands.timestamps_dec,
        ],
        [
            log.closed_loop_commands.ra_rate,
            log.closed_loop_commands.dec_rate,
        ],
        ["RA command (deg/s)", "Dec command (deg/s)"],
        "Closed-loop control commands",
    )

    fig.savefig(save_dir / "closed_loop_commands.png", dpi=150)
    return fig


def _plot_satellite_trajectory(log: Log, save_dir: Path) -> plt.Figure | None:
    ia = log.image_analysis
    csts = log.csts

    if not ia.estimated_sat_pos or not ia.timestamps:
        logger.warning("No satellite trajectory data")
        return None

    # ---------------- Figure ----------------
    fig, ax = plt.subplots(figsize=(16, 10))
    fig.suptitle(
        f"Migration of Satellite on Image Plane for NORAD ID: {csts.NORAD_ID}",
        fontsize=14,
        fontweight="bold",
    )

    # ---------------- Filter valid data ----------------
    valid_positions = []
    valid_timestamps = []

    for pos, ts in zip(ia.estimated_sat_pos, ia.timestamps, strict=False):
        if pos is not None and ts is not None:
            valid_positions.append(pos)
            valid_timestamps.append(ts)

    if not valid_positions:
        logger.warning("No valid satellite positions")
        return None

    y_pix, x_pix = zip(*valid_positions, strict=True)

    # ---------------- Color mapping (time) ----------------
    tnums = mdates.date2num(valid_timestamps)
    norm = mcolors.Normalize(vmin=min(tnums), vmax=max(tnums))
    cmap = cm.plasma

    # ---------------- Scatter points ----------------
    for x, y, t in zip(x_pix, y_pix, tnums, strict=True):
        ax.scatter(
            x,
            y,
            color=cmap(norm(t)),
            s=50,
            edgecolors="k",
            alpha=0.9,
        )

    # ---------------- Connect trajectory ----------------
    ax.plot(
        x_pix,
        y_pix,
        color="gray",
        linestyle="-",
        linewidth=1,
        alpha=0.5,
    )

    # Start / End labels
    ax.text(x_pix[0], y_pix[0], "Start", color="green", fontsize=10, weight="bold")
    ax.text(x_pix[-1], y_pix[-1], "End", color="red", fontsize=10, weight="bold")

    # ---------------- Colorbar ----------------
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Satellite progression (oldest → newest)", fontsize=12)

    cbar.set_ticks([min(tnums), max(tnums)])
    cbar.set_ticklabels(
        [
            valid_timestamps[0].strftime("%Y-%m-%d %H:%M:%S"),
            valid_timestamps[-1].strftime("%Y-%m-%d %H:%M:%S"),
        ],
    )

    # ---------------- Camera FOV rectangle ----------------
    rect = plt.Rectangle(
        (
            csts.TARGET_CENTER[1] - csts.TARGET_FOV[1] / 2,
            csts.TARGET_CENTER[0] - csts.TARGET_FOV[0] / 2,
        ),
        csts.TARGET_FOV[1],
        csts.TARGET_FOV[0],
        linewidth=2,
        edgecolor="red",
        facecolor="none",
        label="Small Camera FOV",
    )
    ax.add_patch(rect)

    # Target center
    ax.scatter(
        csts.TARGET_CENTER[1],
        csts.TARGET_CENTER[0],
        c="k",
        marker="+",
        linewidths=2,
        s=200,
        label="Target Center",
    )

    # ---------------- Axes formatting ----------------
    ax.invert_yaxis()
    ax.set_xlabel("X (pixels)", fontsize=12)
    ax.set_ylabel("Y (pixels)", fontsize=12)
    ax.set_xlim(0, csts.FULL_FRAME[1])
    ax.set_ylim(0, csts.FULL_FRAME[0])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(visible=False)
    ax.legend(fontsize=12)

    # ---------------- Save ----------------
    fig.tight_layout()
    fig.savefig(save_dir / "satellite_trajectory.png", dpi=200)

    return fig


# ===================== CSV =====================


def _export_image_analysis_csv(log: Log, save_dir: Path) -> None:
    ia = log.image_analysis
    csv_path = save_dir / "satellite_positions.csv"

    with csv_path.open("w") as f:
        f.write("filename,sat_y,sat_x,roi_h,roi_w,offset_y,offset_x\n")

        for fname, pos, roi, off in zip(
            ia.files,
            ia.estimated_sat_pos,
            ia.roi_frame,
            ia.offset_roi,
            strict=False,
        ):
            sat_y, sat_x = pos
            roi_h, roi_w = roi
            off_y, off_x = off
            f.write(f"{fname},{sat_y},{sat_x},{roi_h},{roi_w},{off_y},{off_x}\n")


def create_plots(log: Log) -> list:
    """Create and save plots from log data."""
    save_dir = Path(log.csts.SAVE_PATH_FIRST_CAM) / str(log.csts.NORAD_ID)
    save_dir.mkdir(parents=True, exist_ok=True)

    figures = [
        _plot_states_vs_satellite(log, save_dir),
        _plot_closed_loop_errors(log, save_dir),
        _plot_closed_loop_commands(log, save_dir),
        _plot_satellite_trajectory(log, save_dir),
    ]

    _export_image_analysis_csv(log, save_dir)

    return [f for f in figures if f is not None]
