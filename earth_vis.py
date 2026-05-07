"""
Earth dataset visualizations (no cartopy required).
===================================================
The baseline riemannian-score-sde repo visualizes learned densities on Earth
using cartopy. This module provides a lightweight alternative that:
  - converts S2 Cartesian points to (lat, lon)
  - plots smoothed 2D histograms as density heatmaps
  - optionally overlays scatter points
This keeps fSGM self-contained and runnable in minimal environments.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Tuple, Optional

import numpy as np


def cartesian_to_latlon_deg(points_xyz: np.ndarray) -> np.ndarray:
    """Convert (N,3) unit vectors to (N,2) as (lat_deg, lon_deg)."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    r = np.linalg.norm(pts, axis=-1, keepdims=True)
    r = np.clip(r, 1e-12, None)
    x = pts[:, 0] / r[:, 0]
    y = pts[:, 1] / r[:, 0]
    z = pts[:, 2] / r[:, 0]

    lat = np.arcsin(np.clip(z, -1.0, 1.0))
    lon = np.arctan2(y, x)

    lat_deg = np.rad2deg(lat)
    lon_deg = np.rad2deg(lon)
    # Map lon to [-180, 180)
    lon_deg = (lon_deg + 180.0) % 360.0 - 180.0
    return np.stack([lat_deg, lon_deg], axis=-1)


def _smooth_hist2d_wrap_lon(H: np.ndarray, sigma_bins: float = 1.0) -> np.ndarray:
    """Gaussian-like smoothing via separable 1D convolution; wraps in longitude."""
    if sigma_bins <= 0:
        return H

    radius = int(max(1, round(3 * sigma_bins)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma_bins) ** 2)
    kernel /= np.sum(kernel)

    # Smooth longitude with wrap
    H_pad = np.concatenate([H[:, -radius:], H, H[:, :radius]], axis=1)
    H_lon = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 1, H_pad)
    H_lon = H_lon[:, radius:-radius]

    # Smooth latitude without wrap (reflect at poles)
    H_pad_lat = np.pad(H_lon, ((radius, radius), (0, 0)), mode="reflect")
    H_lat = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, H_pad_lat)
    H_lat = H_lat[radius:-radius, :]
    return H_lat


def plot_earth_density(
    points_xyz: np.ndarray,
    title: str,
    save_path: str,
    bins: Tuple[int, int] = (360, 180),
    smooth_sigma_bins: float = 1.5,
    scatter_xyz: Optional[np.ndarray] = None,
    scatter_alpha: float = 0.15,
    cmap: str = "cubehelix",
) -> None:
    """Plot a lat/lon density heatmap (and optional scatter overlay)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    latlon = cartesian_to_latlon_deg(points_xyz)
    lat = latlon[:, 0]
    lon = latlon[:, 1]

    lon_edges = np.linspace(-180.0, 180.0, bins[0] + 1)
    lat_edges = np.linspace(-90.0, 90.0, bins[1] + 1)

    H, _, _ = np.histogram2d(lat, lon, bins=[lat_edges, lon_edges])
    H = _smooth_hist2d_wrap_lon(H, sigma_bins=smooth_sigma_bins)
    H = H / (H.max() + 1e-12)

    fig, ax = plt.subplots(1, 1, figsize=(6, 3.2), dpi=250)
    im = ax.imshow(
        H,
        extent=[-180, 180, -90, 90],
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        interpolation="bilinear",
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.grid(True, alpha=0.15, linewidth=0.5)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    if scatter_xyz is not None:
        sc = cartesian_to_latlon_deg(scatter_xyz)
        ax.scatter(sc[:, 1], sc[:, 0], s=1.0, c="white", alpha=scatter_alpha, linewidths=0)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def default_pdf_name(dataset_name: str) -> str:
    """Match the baseline repo's naming style: pdf_<dataset>_<ddmmyy>.png"""
    stamp = datetime.now().strftime("%d%m%y")
    ds = str(dataset_name).lower().replace(" ", "_")
    return f"pdf_{ds}_{stamp}.png"


def save_latlon_csv(points_xyz: np.ndarray, path: str) -> None:
    """Save (lat, lon) in degrees as CSV with header."""
    latlon = cartesian_to_latlon_deg(points_xyz)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = "lat_deg,lon_deg"
    np.savetxt(path, latlon, delimiter=",", header=header, comments="")

