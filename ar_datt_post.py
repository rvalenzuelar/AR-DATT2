"""
AR-DATT -- shared helpers for post-processing
=============================================

Small, dependency-light functions used by the post-processing scripts:
reading an output table together with the run metadata, deciding which
detections count as ARs, aggregating detections into tracks, and rebuilding
the equivalent ellipse of an object on a grid.

Everything works from the `*_objects.csv` table alone, so the analysis can be
repeated and varied without re-running the detection.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from ar_datt_core import R_EARTH_KM, axial_mean_deg, azimuthal_equidistant_km, haversine_km


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def read_metadata(path: str) -> dict:
    """Read the '# key: value' header that AR-DATT writes above every table.

    This is how a figure can state the threshold, period and parameters that
    produced it without the user having to remember them.
    """
    meta = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if ":" in line:
                key, value = line[1:].split(":", 1)
                meta[key.strip()] = value.strip()
    return meta


def load_objects(path: str, exclude_truncated: bool = True):
    """Load an AR-DATT `*_objects.csv` table.

    Returns (DataFrame, metadata, n_truncated_dropped).

    Detections that touched the edge of the domain are dropped by default.
    Those objects are cut by the boundary, so their length, aspect ratio,
    azimuth, area and centroid describe only the part inside the domain; mixing
    them into distributions or trajectory statistics biases everything. Pass
    exclude_truncated=False to keep them (for example to count how often ARs
    leave the domain).
    """
    df = pd.read_csv(path, comment="#")
    meta = read_metadata(path)
    df["time"] = pd.to_datetime(df["time"])

    dropped = 0
    if exclude_truncated and "touches_boundary" in df:
        keep = ~df["touches_boundary"].astype(bool)
        dropped = int((~keep).sum())
        df = df[keep].copy()
    return df.sort_values(["track_id", "time"]).reset_index(drop=True), meta, dropped


def sibling_table(objects_path: str, suffix: str):
    """Load a table AR-DATT wrote beside the objects table, or None.

    A run produces `<stem>_objects.csv`, `<stem>_stats.csv` and
    `<stem>_lineage.csv`. The analysis works from the objects table, because it
    is the only one that still holds every detection and therefore allows the
    AR criteria to be chosen here. The other two are read when they are
    present, for what cannot be recomputed from the detections alone: how each
    track ENDED (lost, left the domain, merged into another) and how it began.
    """
    path = objects_path.replace("_objects.csv", f"_{suffix}.csv")
    if not os.path.exists(path) or path == objects_path:
        return None, None
    try:
        return pd.read_csv(path, comment="#"), path
    except Exception:
        return None, None


# ----------------------------------------------------------------------
# AR criteria
# ----------------------------------------------------------------------
def add_ar_flags(df: pd.DataFrame, min_length_km: float = 2000.0,
                 min_aspect_ratio: float = 2.0, min_area_km2: float = 0.0) -> pd.DataFrame:
    """Mark which detections satisfy the geometric AR criteria.

    AR-DATT keeps every object above the minimum area and only FLAGS the
    geometric criteria, so the criteria can be chosen here, at analysis time,
    and varied without re-running anything. The usual choices in the literature
    are a length of at least ~2000 km and a length-to-width ratio of at least 2
    (Guan & Waliser 2015 and the ARTMIP catalogues), but both are conventions
    rather than physical constants, which is exactly why they deserve a
    sensitivity test (see `sensitivity_table`).
    """
    out = df.copy()
    out["is_ar"] = ((out["length_km"] >= min_length_km)
                    & (out["aspect_ratio"] >= min_aspect_ratio)
                    & (out["area_km2"] >= min_area_km2))
    return out


def track_table(df: pd.DataFrame, min_ar_steps: int = 1) -> pd.DataFrame:
    """Aggregate detections into one row per track.

    A track counts as an AR track when it satisfies the geometric criteria for
    at least `min_ar_steps` time steps: an object that is briefly elongated in
    one frame is weaker evidence than one that keeps AR shape for a day.
    """
    g = df.sort_values("time").groupby("track_id")
    out = g.agg(n_steps=("time", "size"),
                time_start=("time", "first"), time_end=("time", "last"),
                lon_start=("centroid_lon", "first"), lat_start=("centroid_lat", "first"),
                lon_end=("centroid_lon", "last"), lat_end=("centroid_lat", "last"),
                area_max_km2=("area_km2", "max"), area_mean_km2=("area_km2", "mean"),
                length_max_km=("length_km", "max"), aspect_max=("aspect_ratio", "max"),
                ivt_max=("ivt_max", "max"), ivt_mean=("ivt_mean", "mean"),
                landfall_steps=("landfall", "sum"),
                ldf_ivt_max=("ldf_ivt_max", "max"),
                ldf_lat_min=("ldf_lat_min", "min"), ldf_lat_max=("ldf_lat_max", "max"))
    if "is_ar" in df:
        out["ar_steps"] = g["is_ar"].sum()
        out["is_ar_track"] = out["ar_steps"] >= min_ar_steps
    out["orientation_axial_mean_deg"] = g["orientation_deg"].apply(axial_mean_deg)
    out["duration_hours"] = ((out["time_end"] - out["time_start"]).dt.total_seconds() / 3600)

    # Net displacement of the centroid, and the direction it travelled
    # (azimuth clockwise from north, the same convention as the AR axis).
    #
    # These are named "_analysed" because they are computed over the detections
    # LEFT AFTER FILTERING here (truncated steps dropped, AR criteria applied),
    # which is not the same population as the `displacement_km` and
    # `mean_speed_km_h` columns of AR-DATT's own *_stats.csv, computed over
    # every step of the track. Distinct names keep the two from being compared
    # by accident.
    out["displacement_analysed_km"] = haversine_km(out["lon_start"], out["lat_start"],
                                                   out["lon_end"], out["lat_end"])
    out["travel_azimuth_deg"] = travel_azimuth(out["lon_start"], out["lat_start"],
                                               out["lon_end"], out["lat_end"])
    with np.errstate(invalid="ignore", divide="ignore"):
        out["mean_speed_analysed_km_h"] = (out["displacement_analysed_km"]
                                           / out["duration_hours"].replace(0, np.nan))
    if "landfall" in df:
        out["made_landfall"] = out["landfall_steps"] > 0
    return out.reset_index()


def sensitivity_table(df: pd.DataFrame, lengths=(1000, 1500, 2000, 2500, 3000),
                      aspects=(1.5, 2.0, 3.0, 4.0), min_ar_steps: int = 1) -> pd.DataFrame:
    """Number of AR tracks for a grid of length and aspect-ratio criteria.

    AR counts are known to depend strongly on the detection criteria, so a
    single number is much less informative than the way that number responds to
    the thresholds. This table is the cheapest version of that check.
    """
    rows = []
    for L in lengths:
        for A in aspects:
            flagged = add_ar_flags(df, min_length_km=L, min_aspect_ratio=A)
            tracks = track_table(flagged, min_ar_steps=min_ar_steps)
            rows.append({"min_length_km": L, "min_aspect_ratio": A,
                         "ar_tracks": int(tracks["is_ar_track"].sum()),
                         "ar_detections": int(flagged["is_ar"].sum()),
                         "landfalling_ar_tracks": int((tracks["is_ar_track"]
                                                       & tracks.get("made_landfall", False)).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Geometry on a grid
# ----------------------------------------------------------------------
def travel_azimuth(lon1, lat1, lon2, lat2):
    """Initial bearing from one point to another, clockwise from north.

    Same convention as the AR axis azimuth, so a track moving northeast gives
    45 deg. Unlike the axis, this one is directed: it runs over the full circle
    [0, 360), so eastward (90) and westward (270) are distinguished.
    """
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    x = np.cos(lat2) * np.sin(dlon)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.rad2deg(np.arctan2(x, y)) % 360


def analysis_grid(df: pd.DataFrame, resolution: float = 1.0, pad: float = 5.0):
    """Regular lat/lon grid covering the objects, for the frequency maps."""
    lon0 = np.floor((df["centroid_lon"].min() - pad) / resolution) * resolution
    lon1 = np.ceil((df["centroid_lon"].max() + pad) / resolution) * resolution
    lat0 = np.floor((df["centroid_lat"].min() - pad) / resolution) * resolution
    lat1 = np.ceil((df["centroid_lat"].max() + pad) / resolution) * resolution
    return (np.arange(lat0, lat1 + resolution / 2, resolution),
            np.arange(lon0, lon1 + resolution / 2, resolution))


def ellipse_footprint(row, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Boolean (nlat, nlon) mask of the equivalent ellipse of one detection.

    The ellipse is the one with the same second moments as the object, so its
    footprint is a smooth stand-in for the object's own shape. Grid points are
    projected into the local azimuthal-equidistant plane of the object and
    tested against (u/a)^2 + (v/b)^2 <= 1, with the major axis along the stored
    azimuth. Accumulating these masks over many detections gives the fraction
    of time an AR covered each point.
    """
    L, W, az = row["length_km"], row["width_km"], row["orientation_deg"]
    if not np.isfinite([L, W, az]).all() or W <= 0:
        return np.zeros((lat.size, lon.size), bool)

    # Only test the part of the grid that the ellipse can reach.
    reach_deg = 0.5 * L / 111.0 + 1.0
    iy = np.where(np.abs(lat - row["centroid_lat"]) <= reach_deg)[0]
    dlon = (lon - row["centroid_lon"] + 180) % 360 - 180
    ix = np.where(np.abs(dlon) <= reach_deg / max(np.cos(np.deg2rad(row["centroid_lat"])), 0.1))[0]
    mask = np.zeros((lat.size, lon.size), bool)
    if iy.size == 0 or ix.size == 0:
        return mask

    LONg, LATg = np.meshgrid(lon[ix], lat[iy])
    x, y = azimuthal_equidistant_km(LATg, LONg, row["centroid_lat"], row["centroid_lon"])
    a = np.deg2rad(az)
    u = x * np.sin(a) + y * np.cos(a)          # along the major axis
    v = x * np.cos(a) - y * np.sin(a)          # across it
    mask[np.ix_(iy, ix)] = (u / (0.5 * L)) ** 2 + (v / (0.5 * W)) ** 2 <= 1.0
    return mask


def frequency_map(df: pd.DataFrame, lat: np.ndarray, lon: np.ndarray,
                  n_times: int | None = None) -> np.ndarray:
    """Fraction of time steps in which an AR ellipse covered each grid point.

    `n_times` is the number of time steps in the period (not the number of
    detections), so the result is a proper frequency of occurrence rather than
    a count that grows with how many objects happened to be present.
    """
    total = np.zeros((lat.size, lon.size), float)
    for _, row in df.iterrows():
        total += ellipse_footprint(row, lat, lon)
    n = n_times if n_times else max(df["time"].nunique(), 1)
    return total / n


def centroid_density(df: pd.DataFrame, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Counts of centroids per grid cell (a coarse view of where ARs sit)."""
    edges_lat = np.r_[lat - np.diff(lat, prepend=lat[0] - (lat[1] - lat[0])) / 2,
                      lat[-1] + (lat[-1] - lat[-2]) / 2]
    edges_lon = np.r_[lon - np.diff(lon, prepend=lon[0] - (lon[1] - lon[0])) / 2,
                      lon[-1] + (lon[-1] - lon[-2]) / 2]
    counts, _, _ = np.histogram2d(df["centroid_lat"], df["centroid_lon"],
                                  bins=[edges_lat, edges_lon])
    return counts


# ----------------------------------------------------------------------
# Saying what counts as an AR
# ----------------------------------------------------------------------
def criteria_label(min_length_km, min_aspect_ratio, min_ar_steps=None,
                   exclude_truncated=True, all_objects=False, short=False) -> str:
    """One line stating exactly what promoted an object to an AR.

    Every figure and table produced by the post-processing carries this string.
    The AR criteria are a convention applied at analysis time, not a property of
    the data, so a figure that does not state them cannot be interpreted (or
    compared with another group's figure) months later. Plain ">=" is used
    rather than a typeset symbol because the fonts used for maps here do not
    all carry it.
    """
    if all_objects:
        base = "all detected objects (no AR shape criteria applied)"
    else:
        base = f"AR criteria: length >= {min_length_km:g} km and aspect ratio >= {min_aspect_ratio:g}"
        if min_ar_steps is not None:
            base += f", met at >= {min_ar_steps} time step(s) per track"
    if short:
        return base
    edge = ("objects cut by the domain edge excluded" if exclude_truncated
            else "objects cut by the domain edge INCLUDED")
    return f"{base}; {edge}"


def run_label(meta: dict, multiline: bool = False) -> str:
    """Short description of the detection run behind a table.

    multiline=True breaks it before the period, for narrow figures such as the
    maps, where a single line would run past the edge and be clipped.
    """
    period = str(meta.get("period", "period unknown")).replace(":00 ", " ").replace(":00 to", " to")
    settings = (f"IVT threshold {meta.get('detection.ivt_threshold', '?')} kg/m/s, "
                f"min area {meta.get('detection.min_area_km2', '?')} km2")
    return f"{settings}\n{period}" if multiline else f"{settings}, {period}"


def save_table(df: pd.DataFrame, path: str, source: str, criteria: str,
               extra: dict | None = None) -> str:
    """Write a post-processing table with a '# key: value' header.

    Same convention as the tables AR-DATT itself writes, so these files are read
    back the same way (`pd.read_csv(path, comment='#')`) and carry, in the file,
    the criteria and the source table that produced them.
    """
    from ar_datt_core import write_csv_with_metadata

    meta = {"content": "AR-DATT post-processing",
            "source_table": os.path.basename(source),
            "ar_criteria": criteria}
    meta.update(extra or {})
    write_csv_with_metadata(df, path, **meta)
    return path


def save_ar_catalogue(tracks: pd.DataFrame, path: str, source: str, criteria: str,
                      lineage=None, run_stats=None, extra: dict | None = None) -> str:
    """Write the AR catalogue: one row per track, under the stated criteria.

    This is the table a researcher actually works from, and it is deliberately
    NOT a copy of the run's own `*_stats.csv`. The two answer different
    questions:

    `*_stats.csv` (written by the run)
        every track, no AR criteria, every time step included. Its columns are
        lifetime reductions of the whole track.
    this catalogue
        the same tracks classified as AR or not under criteria chosen at
        analysis time, with the aggregates recomputed over the detections that
        survived the filtering, plus `is_ar_track`, `ar_steps`, `made_landfall`
        and `travel_azimuth_deg`, which exist nowhere else.

    What cannot be recomputed from the detections is merged in here rather than
    left in a separate file: how the track ended (from the lineage table) and
    how much of it was cut by the domain edge (from the run summary). The
    result is self-contained: the criteria are in the header, so the file can
    be cited, filtered and shared on its own.
    """
    out = tracks.copy()

    if lineage is not None and "track_id" in lineage:
        cols = [c for c in ("origin", "parent_track_ids", "n_splits_from_this_track",
                            "end_reason") if c in lineage]
        out = out.merge(lineage[["track_id", *cols]], on="track_id", how="left")

    if run_stats is not None and "track_id" in run_stats:
        cols = {c: c for c in ("steps_at_boundary", "edges_touched",
                               "mean_speed_interior_km_h") if c in run_stats}
        if "n_steps" in run_stats:
            cols["n_steps"] = "n_steps_full_track"
        if cols:
            sel = run_stats[["track_id", *cols]].rename(columns=cols)
            out = out.merge(sel, on="track_id", how="left")

    meta = {"aggregation_scope": "columns are computed over the detections left after "
                                 "the filtering stated in ar_criteria, except those "
                                 "suffixed _full_track or taken from the run summary"}
    meta.update(extra or {})
    return save_table(out, path, source, criteria, meta)


def describe(series: pd.Series, unit: str = "") -> str:
    """One-line distribution summary: n, mean, and the usual percentiles."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return "no data"
    q = s.quantile([0.10, 0.50, 0.90])
    return (f"n={len(s):<5d} mean={s.mean():8.1f}  p10={q.iloc[0]:8.1f}  "
            f"median={q.iloc[1]:8.1f}  p90={q.iloc[2]:8.1f}  max={s.max():8.1f} {unit}")
