"""
AR-DATT v2.2 -- maps
====================

Draws one map per time step: object outlines, the equivalent ellipse of each
object, the landfall area, and the track labels. Kept apart from the detection
code so that a plotting problem never requires touching the science, and so
that `ar_datt_core` can be used without cartopy or ultraplot installed.

Changes in v2.1
---------------
- The title and the file name state the threshold actually used. With a
  monthly threshold field (run.threshold_file) the runner passes a description
  of that month's field (`threshold_label`) and a short tag for the file name
  (`threshold_tag`), instead of `detection.ivt_threshold`, which such a run
  does not use. Without them the v2.0 title and file name are unchanged.

v2.2: no changes.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import numpy as np

from ar_datt_core import R_EARTH_KM

log = logging.getLogger("ar_datt")


@dataclass
class PlotConfig:
    """Everything about the figures.

    make_plots   : write one PNG per time step.
    latlims/lonlims : map limits (degrees). None = the full grid.
    coastlines   : draw cartopy coastlines (downloaded on first use).
    dpi, figsize : figure resolution and size in inches.
    show_ellipse : draw the equivalent ellipse of every object.
    show_labels  : annotate each object with its track id, event, azimuth and
                   aspect ratio.
    """
    make_plots: bool = True
    latlims: tuple | None = None
    lonlims: tuple | None = None
    coastlines: bool = True
    dpi: int = 150
    figsize: tuple = (8, 5)
    show_ellipse: bool = True
    show_labels: bool = True


def ellipse_lonlat(det, n: int = 181):
    """Outline of one object's equivalent ellipse, in lon/lat degrees.

    The ellipse is built in the object's own local azimuthal-equidistant plane
    (x east, y north, in km) from its length, width and azimuth, then converted
    back to geographic coordinates with the inverse projection. Doing it this
    way -- rather than scaling degrees -- keeps the drawn ellipse faithful for
    ARs several thousand km long, at high latitude, and across the dateline.

    `orientation_deg` is the azimuth of the major axis clockwise from north.
    """
    if not np.isfinite([det.length_km, det.width_km, det.orientation_deg]).all():
        return np.array([]), np.array([])
    t = np.linspace(0, 2 * np.pi, n)
    u = 0.5 * det.length_km * np.cos(t)          # along the major axis
    v = 0.5 * det.width_km * np.sin(t)           # across it
    az = np.deg2rad(det.orientation_deg)
    x = u * np.sin(az) + v * np.cos(az)          # east
    y = u * np.cos(az) - v * np.sin(az)          # north

    lat0, lon0 = np.deg2rad(det.centroid_lat), np.deg2rad(det.centroid_lon)
    c = np.hypot(x, y) / R_EARTH_KM              # angular distance
    alpha = np.arctan2(x, y)                     # bearing clockwise from north
    lat = np.arcsin(np.sin(lat0) * np.cos(c) + np.cos(lat0) * np.sin(c) * np.cos(alpha))
    lon = lon0 + np.arctan2(np.sin(alpha) * np.sin(c),
                            np.cos(lat0) * np.cos(c) - np.sin(lat0) * np.sin(c) * np.cos(alpha))
    lon, lat = np.rad2deg(lon), np.rad2deg(lat)
    # Break the outline where it wraps, instead of drawing a streak across the map.
    lon = np.where(np.abs(np.diff(lon, prepend=lon[0])) > 180, np.nan, lon)
    return lon, lat


def draw_detected(time, lat, lon, labels, detections, track_of_label,
                  land_mask, det_cfg, plot_cfg: PlotConfig, output_dir: str,
                  threshold_label: str | None = None,
                  threshold_tag: str | None = None) -> str:
    """Save one map of the objects detected at `time` and return its path.

    Only objects that survived the detection filters are outlined, and only
    tracks whose latest detection is at this time are labelled, so a track that
    is temporarily missing is not annotated at a stale position.

    threshold_label : text for the title, e.g. "p85 field, Jun (231-512 kg m-1
        s-1)". None = the fixed `det_cfg.ivt_threshold`.
    threshold_tag : short text for the file name, e.g. "p85". None = the fixed
        threshold value, as in v2.0 ("th350").
    """
    import cartopy.crs as ccrs
    import matplotlib.axes as maxes
    import ultraplot as pplt
    from matplotlib.colors import ListedColormap

    if threshold_label is None:
        threshold_label = f"{det_cfg.ivt_threshold} kg m-1 s-1"
    if threshold_tag is None:
        threshold_tag = f"{det_cfg.ivt_threshold:g}"

    fig = pplt.figure(figsize=plot_cfg.figsize)
    ax = fig.subplots(proj="eqc")[0]             # a single GeoAxes
    title = (f"AR-DATT output {time:%Y-%m-%d %H:%M} UTC \n"
             f"Threshold: {threshold_label}, Smooth: {det_cfg.smooth_size}")
    fmt = dict(suptitle=title, coast=plot_cfg.coastlines,
               latlines=30, lonlines=30, labels=True)
    if plot_cfg.lonlims:
        fmt["lonlim"] = tuple(plot_cfg.lonlims)
    if plot_cfg.latlims:
        fmt["latlim"] = tuple(plot_cfg.latlims)
    ax.format(**fmt)

    if detections:
        kept = np.isin(labels, [d.label for d in detections])
        ax.contour(lon, lat, kept.astype(float), levels=[0.5], colors="red", linewidths=2)

        if land_mask is not None:
            landfall = kept & land_mask
            if landfall.any():
                # Plain matplotlib call: ultraplot's contourf does not render a
                # single filled level.
                maxes.Axes.pcolormesh(
                    ax, lon, lat, np.ma.masked_where(~landfall, landfall.astype(float)),
                    cmap=ListedColormap(["blue"]), alpha=0.5, shading="nearest",
                    transform=ccrs.PlateCarree())

        for d in detections:
            # An object cut by the edge of the domain is drawn with a dashed
            # ellipse and its edges are named in the label: its centroid, shape
            # and statistics describe only the part inside the domain.
            truncated = getattr(d, "touches_boundary", False)
            if plot_cfg.show_ellipse:
                elon, elat = ellipse_lonlat(d)
                ax.plot(elon, elat, color="blue", lw=1,
                        ls="--" if truncated else "-")
            ax.plot(d.centroid_lon, d.centroid_lat, "o", color="b",
                    mfc="none" if truncated else "b")
            if plot_cfg.show_labels:
                edge = f"  cut:{d.boundary_edges}" if truncated else ""
                ax.text(d.centroid_lon, d.centroid_lat,
                        f"ID {track_of_label.get(d.label, '-')} {d.event[:4]}{edge}\n"
                        f"azim:{d.orientation_deg:.0f}\naspect:{d.aspect_ratio:.1f}",
                        va="bottom")

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(
        output_dir,
        f"ar_datt_objects_{time:%Y%m%d_%H%M}_UTC_th{threshold_tag}.png")
    fig.savefig(path, dpi=plot_cfg.dpi)
    pplt.close(fig)
    return path
