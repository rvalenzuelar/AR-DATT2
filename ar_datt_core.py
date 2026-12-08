"""
AR-DATT v2.2 -- detection and tracking core
===========================================

Object-based detection and tracking of atmospheric rivers (ARs) on a
latitude/longitude grid of vertically integrated water vapour transport (IVT).

Design principles
-----------------
1. Detection works on the float field. The field is thresholded, connected
   regions are labelled, and every diagnostic is computed from the grid cells
   that belong to the object. There is no image quantization, no polygon /
   raster round trip and no feedback loop on the threshold.
2. Geometry is spherical. Areas are spherical grid-cell areas, distances are
   great-circle distances, and shape metrics are computed in a local
   azimuthal-equidistant tangent plane centred on each object, so results do
   not depend on the grid or on the longitude convention (see the dateline
   note below).
3. One record per detected object per time step (`Detection`), and one list of
   records per track (`Track`). No parallel lists to keep aligned by index.
4. Every algorithmic choice is an explicit field of `DetectionConfig` or
   `TrackingConfig`, so it can be varied in sensitivity experiments and
   written to the output metadata.

Changes relative to v1.2
------------------------
- Dateline / global grids: periodic longitude in smoothing and labelling;
  centroids from area-weighted 3-D unit vectors; second moments in a local
  azimuthal-equidistant plane (`shape_metrics`).
- Tracking gate can be a maximum distance or a maximum propagation speed, the
  latter making the parameter independent of the temporal sampling
  (`TrackingConfig.gate`).
- Optional lineage: each detection is tagged `genesis`, `continuation`,
  `split` or `merge` from the admissible overlaps left over after the optimal
  assignment (`TrackingConfig.lineage`).
- Orientation follows the meteorological convention (azimuth clockwise from
  north: 0 deg = N, 90 deg = E, 180 deg = S, 270 deg = W).

Changes in v2.1 (relative to v2.0)
----------------------------------
Found while testing a 3-hourly ERA5 catalogue of southwestern South America
(1980-2025, 0.25 deg, 27-60S x 180-67W), with cost = "overlap".

1. Overlap tracking ranks candidates by intersection over union
   (`Tracker._cost_and_gate`, `intersection_over_union`).
   Problem: v2.0 used `overlap_fraction` -- shared cells divided by the
   SMALLER object -- both to admit a pair and to rank the admissible pairs.
   A small fragment lying inside the previous AR's footprint, or a small
   parent lying inside a merged object, then scores a perfect 1.0, the same as
   (or better than) the AR's main body. The optimal assignment could follow
   the fragment, or keep the smaller parent's track after a merge, so the
   track's centroid jumped thousands of km (3000-4000 km jumps in 2023), the
   main body was restarted as a "split" track, and one AR could be counted as
   two events.
   Fix: `overlap_fraction >= min_overlap` still decides which pairs are
   admissible, but among them the assignment now minimizes
   1 - intersection-over-union, which is high only when the two objects are
   alike in both size and position. Lineage (split / merge tagging) still uses
   `overlap_fraction`, because that is the measure that reveals a fragment
   contained in its parent.
   Effect on results: only with cost = "overlap", and only on track-level
   quantities (track_id, event, parent_track_ids, and everything aggregated
   per track: counts, durations, displacements, landfalling events). Every
   detection and all its statistics (area, IVT, landfall) are unchanged.

2. Pixel arrays of past detections are released (`Tracker.update`).
   Problem: every `Detection` kept its member grid cells (`pixels`) for the
   whole run, although only the LATEST detection of each active track is ever
   compared again. Memory grew with the length of the period: several GB for a
   multi-decade 3-hourly run at 0.25 deg.
   Fix: a detection's `pixels` are set to None when a newer detection is
   appended to its track, and the last detection's when its track is closed
   (lost or merged). Tracks that left the domain under boundary_policy
   "close" keep theirs, since they remain matchable.
   Effect on results: none.

3. Splits are counted in one pass (`Tracker.lineage_dataframe`).
   Problem: n_splits_from_this_track compared every track with every other
   track, which takes minutes with tens of thousands of tracks.
   Fix: one pass over the tracks with a `collections.Counter`.
   Effect on results: none.

Changes in v2.2 (relative to v2.1)
----------------------------------
Motivated by extending the southwestern South America domain north to 10N,
where tropical moisture transport forms large objects that can join
(“chain”) with real ARs. Every new option is OFF by default: with the default
configuration v2.2 detects and tracks exactly as v2.1 (verified on a
240-step synthetic sequence with both tracking costs: every v2.1 column, the
lineage and the track summary are identical). The only change to the default
output is seven new columns: `lat_min` and `lat_max` (always filled) and
`ivt_dir_mean`, `ivt_poleward_mean`, `dir_coherence`, `passes_direction` and
`ldf_ivt_dir_mean` (empty unless the IVT components are supplied).

1. IVT direction mask before labelling (`DetectionConfig.direction_filter`,
   `min_poleward_ivt`). With the eastward and northward IVT components given
   to `Detector.run`, cells whose poleward IVT component is below
   `min_poleward_ivt` are removed from the object mask BEFORE connected
   regions are labelled. Poleward is southward in the Southern Hemisphere and
   northward in the Northern Hemisphere (v * sign(latitude)). Tropical
   easterly or equatorward transport is then cut away from the AR instead of
   being merged with it. Same idea as the poleward-transport requirement of
   Guan and Waliser (2015) and Viale et al. (2018), applied per grid cell.

2. Per-object IVT direction (`Detection.ivt_dir_mean`, `ivt_poleward_mean`,
   `dir_coherence`, `ldf_ivt_dir_mean`, `passes_direction`). Computed whenever
   the components are supplied. The direction is meteorological: where the
   transport comes FROM, clockwise from north (transport toward the south-east
   comes from 315 deg), the convention of Viale et al. (2018). `ivt_dir_mean`
   is the direction of the area-weighted mean IVT vector; `dir_coherence` is
   the area fraction of cells whose direction is within 45 deg of it (Guan and
   Waliser 2015). `passes_direction` flags (never filters) objects against
   `direction_range` and `min_direction_coherence`; it is empty when neither
   is set.

3. Object latitude extent (`Detection.lat_min`, `lat_max`), so that position
   criteria (e.g. objects reaching south of 30S) can be applied in
   post-processing without the object masks.

4. Splitting chained objects by erosion (`DetectionConfig.split_erosion`).
   The object mask is eroded by that many cells; connected pieces of the
   eroded mask are seeds; each original object holding two or more seeds is
   divided among them, every cell going to its nearest seed. Thin bridges
   between ARs (or between an AR and a tropical band) are cut, while the
   union of the pieces is exactly the original object, so no cell is lost.
   Domain edges do not erode objects. Nearest-seed distances are in grid
   cells and do not wrap across the dateline. This option needs no new data.

Dependencies: numpy, scipy, pandas; shapely >= 2 only for the land mask.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from typing import Literal

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

__version__ = "2.2"

R_EARTH_KM = 6371.0088          # mean (volumetric) Earth radius


# ======================================================================
# Configuration
# ======================================================================
@dataclass
class DetectionConfig:
    """Every choice that affects which grid cells become an object.

    ivt_threshold
        Absolute threshold in kg m-1 s-1. `Detector.run` also accepts a 2-D
        threshold field, which allows percentile-based thresholds (e.g. a
        monthly 85th percentile of IVT with an absolute floor).
    smooth_size
        Side, in grid cells, of the box filter applied before thresholding
        (None = no smoothing). Smoothing removes small-scale noise in the
        object outline; it does not change the reported IVT statistics, which
        always come from the raw field.
    require_raw_above_threshold
        With smoothing, require cells to exceed the threshold in the raw field
        as well. True keeps the object within the physically exceeding area;
        False lets the smoothed field define the outline alone.
    min_area_km2
        Objects smaller than this (spherical area) are discarded.
    min_length_km, min_aspect_ratio
        Optional geometric AR criteria (e.g. 2000 km and 2). Objects that fail
        them are KEPT and flagged `passes_geometry = False`, so the effect of
        the criteria can be explored after a single run.
    connectivity
        4 = cells sharing an edge, 8 = also sharing a corner.
    centroid_lon_max
        Optional domain filter: discard objects whose centroid lies east of
        this longitude (used in v1.1 to keep objects over the ocean upstream of
        the coast). Compared in the grid's own longitude convention; leave at
        None on global runs.
    lon_periodic
        Whether the grid wraps in longitude. None = detect automatically from
        the coordinate spacing (see `Detector._is_periodic`). When True, the
        cells at the first and last longitude are neighbours, so an object
        crossing the dateline (or the 0/360 seam) is a single object.

    v2.2 options (all off by default; see the module notes)
    -------------------------------------------------------
    direction_filter
        Remove cells whose poleward IVT component is below `min_poleward_ivt`
        before labelling. Needs the IVT components in `Detector.run`.
    min_poleward_ivt
        kg m-1 s-1, used by `direction_filter`. Guan and Waliser (2015) used 50
        for the object mean; here it applies to each cell.
    direction_range
        (low, high) in degrees, meteorological direction (where the transport
        comes from). Objects whose mean IVT direction falls outside are
        flagged `passes_direction = False`. A range may wrap through north,
        e.g. (300, 30). Viale et al. (2018) used (270, 360).
    min_direction_coherence
        Minimum area fraction of cells within 45 deg of the object's mean
        direction (Guan and Waliser 2015 used 0.5). Flags, like the range.
    split_erosion
        Erosion depth in grid cells used to split chained objects; 0 = off.
        1-2 cells cut bridges up to 2-4 cells wide.
    """
    ivt_threshold: float = 250.0
    smooth_size: int | None = None
    require_raw_above_threshold: bool = True
    min_area_km2: float = 120e3
    min_length_km: float | None = None
    min_aspect_ratio: float | None = None
    connectivity: Literal[4, 8] = 8
    centroid_lon_max: float | None = None
    lon_periodic: bool | None = None
    direction_filter: bool = False
    min_poleward_ivt: float = 50.0
    direction_range: tuple | None = None
    min_direction_coherence: float | None = None
    split_erosion: int = 0


@dataclass
class TrackingConfig:
    """Every choice that affects which object at time t+1 continues which
    object at time t.

    cost
        "distance" -- centroid great-circle separation. Simple and fast, but a
        long AR whose tail grows or retracts can shift its centroid a lot.
        "overlap"  -- grid cells shared between consecutive objects. More
        robust for large elongated features, but it requires the displacement
        per time step to be smaller than the object, so it needs a sampling of
        a few hours for ARs. A pair is admissible when the shared cells are at
        least `min_overlap` of the smaller object; among admissible pairs the
        assignment prefers the highest intersection over union, i.e. the
        object most alike in size and position (v2.1, see the module notes).
    gate
        How the maximum admissible association is expressed when
        cost == "distance":
        "distance" -- fixed `max_distance_km`.
        "velocity" -- `max_speed_km_h * dt`, with dt the actual time step
        between the two detections. This makes the parameter a physical
        propagation speed and keeps the tracker invariant to the temporal
        sampling (3-hourly, 6-hourly, ...). Typical AR propagation speeds are
        of the order of 10-20 m/s (~40-70 km/h), so the GATE, being an upper
        bound rather than a typical value, is usually set higher (~100 km/h).
        Check `mean_speed_km_h` in the track summary to calibrate it.
    max_distance_km, max_speed_km_h
        The gate value for the two options above.
    min_overlap
        Minimum shared fraction (relative to the smaller object) for an
        association when cost == "overlap". This is only the admission gate:
        it does not rank the admissible pairs.
    max_disappeared
        Number of CONSECUTIVE time steps an object may be missing before its
        track is closed. 0 = a track ends as soon as it is not matched.
    lineage
        If True, tag every detection as genesis / continuation / split / merge
        and record parent track ids (see `Tracker.update`).
    lineage_min_overlap
        Minimum shared fraction used to decide that a track and a detection are
        related when looking for splits and merges. This is deliberately
        independent of `min_overlap`: it can be set lower, since a fragment of
        a splitting AR shares only part of its parent.
    boundary_policy
        What to do when an object touches the edge of a regional domain, where
        it is cut and its diagnostics describe only the visible remnant:
        "flag"  -- keep tracking it; every affected detection carries
                   `touches_boundary` and `boundary_edges`, and the track
                   summary reports motion computed from interior steps only.
        "close" -- record that detection, then end the track ("left the
                   domain"). Use this when an AR leaving the domain should not
                   contribute further positions at all.
        Either way the flags are written, so the decision can also be made
        afterwards from the output tables.
    """
    cost: Literal["distance", "overlap"] = "distance"
    gate: Literal["distance", "velocity"] = "distance"
    max_distance_km: float = 1000.0
    max_speed_km_h: float = 100.0
    min_overlap: float = 0.1
    max_disappeared: int = 1
    lineage: bool = False
    lineage_min_overlap: float = 0.1
    boundary_policy: Literal["flag", "close"] = "flag"


# ======================================================================
# Spherical geometry helpers
# ======================================================================
def cell_area_km2(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Area of every grid cell on the sphere, as a (nlat, nlon) array.

    The area of a cell spanning dlon in longitude and dlat in latitude,
    centred at latitude phi, is R^2 * cos(phi) * dlat * dlon. Cell widths come
    from `np.gradient`, so irregular spacing and either latitude order work.
    Summed over a global grid this reproduces 4*pi*R^2 to ~1e-6 relative error.

    Using true cell areas (rather than counting cells, or a planar projection)
    is what makes the minimum-area criterion mean the same thing at 20 deg and
    at 60 deg latitude.
    """
    dlat = np.deg2rad(np.abs(np.gradient(np.asarray(lat, float))))
    dlon = np.deg2rad(np.abs(np.gradient(np.asarray(lon, float))))
    return R_EARTH_KM**2 * np.outer(dlat * np.cos(np.deg2rad(lat)), dlon)


def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km between points given in degrees.

    Broadcasting-friendly, so a full (n_tracks, n_detections) distance matrix
    is one call. The haversine form is numerically stable for the small
    separations that dominate tracking, and it is immune to the dateline
    because it only uses the longitude difference through sin((dlon)/2).
    """
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon1, lat1, lon2, lat2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def wrap_lon_like(lon_values, lon_grid) -> np.ndarray:
    """Express longitudes in the same convention as the grid.

    Internally the code works with whatever convention comes out of the
    spherical mean (-180..180). Outputs are converted back to the grid's
    convention so that centroids can be compared with the input coordinates
    and plotted without surprises.
    """
    lon_values = np.asarray(lon_values, float)
    return lon_values % 360 if np.max(lon_grid) > 180 else (lon_values + 180) % 360 - 180


def axial_mean_deg(theta_deg) -> float:
    """Mean of an axial quantity with 180 deg period, such as an AR axis.

    An ellipse axis at 179 deg and one at 1 deg are nearly parallel, so their
    mean must be ~0 deg and not the arithmetic 90 deg. Doubling the angles maps
    the axial quantity onto a full circle, where a vector mean is well defined;
    halving the result brings it back to [0, 180).
    """
    t = np.deg2rad(2 * np.asarray(theta_deg, float))
    return float(np.rad2deg(np.arctan2(np.nanmean(np.sin(t)),
                                       np.nanmean(np.cos(t)))) / 2 % 180)


def ivt_direction_deg(u, v):
    """Meteorological direction of IVT: where the transport comes FROM.

    Degrees clockwise from north, in [0, 360): transport toward the south-east
    (u > 0, v < 0) comes from 315 deg (north-west), the convention used by
    Viale et al. (2018) for landfalling ARs in Chile.
    """
    return np.rad2deg(np.arctan2(-np.asarray(u, float), -np.asarray(v, float))) % 360


def poleward_component(v, lat):
    """Poleward part of the meridional IVT component, v * sign(latitude).

    Positive for northward transport in the Northern Hemisphere and for
    southward transport in the Southern Hemisphere; zero on the equator.
    `lat` broadcasts against `v` (e.g. a (nlat, 1) column for a (nlat, nlon) field).
    """
    return np.asarray(v, float) * np.sign(lat)


def direction_in_range(direction, low, high) -> bool:
    """Whether a direction lies in [low, high], allowing ranges through north."""
    d, lo, hi = direction % 360, low % 360, high % 360
    if np.isclose(high - low, 360) or (lo == hi and high != low):
        return True
    return bool(lo <= d <= hi) if lo <= hi else bool(d >= lo or d <= hi)


def spherical_centroid(lat_pts, lon_pts, weights) -> tuple[float, float]:
    """Area-weighted centroid of a set of points on the sphere.

    Each point is converted to a 3-D unit vector, the vectors are averaged with
    the cell areas as weights, and the mean vector is projected back to the
    sphere. This is the standard fix for the dateline problem: no arithmetic is
    ever done on longitude values, so an object spanning 170E to 170W gives a
    centroid near 180 instead of near 0, and objects at high latitude are not
    biased by the convergence of meridians.

    Returns (lon, lat) in degrees, with lon in [-180, 180).
    """
    lat_r = np.deg2rad(lat_pts)
    lon_r = np.deg2rad(lon_pts)
    cos_lat = np.cos(lat_r)
    x = np.average(cos_lat * np.cos(lon_r), weights=weights)
    y = np.average(cos_lat * np.sin(lon_r), weights=weights)
    z = np.average(np.sin(lat_r), weights=weights)
    hyp = np.hypot(x, y)
    if hyp < 1e-12 and abs(z) < 1e-12:
        # Points spread symmetrically over the globe: the mean vector vanishes
        # and no centroid is defined. Cannot happen for a connected AR.
        return float("nan"), float("nan")
    return float(np.rad2deg(np.arctan2(y, x))), float(np.rad2deg(np.arctan2(z, hyp)))


def azimuthal_equidistant_km(lat_pts, lon_pts, lat0: float, lon0: float):
    """Project points to a local azimuthal-equidistant plane centred at
    (lon0, lat0), returning east (x) and north (y) coordinates in km.

    Each point keeps its true great-circle distance from the centre and its
    true azimuth as seen from the centre:

        x = R * c * sin(alpha),   y = R * c * cos(alpha)

    with c the angular distance and alpha the initial bearing. Compared with
    scaling degrees by cos(latitude), this stays accurate for the several
    thousand kilometres an AR can span, is continuous across the dateline and
    does not degenerate near the poles. Distortion grows with distance from the
    centre (areas are stretched by c/sin(c), i.e. ~2% at 2000 km and ~5% at
    3000 km), which is acceptable for shape diagnostics.
    """
    lat_r, lon_r = np.deg2rad(lat_pts), np.deg2rad(lon_pts)
    lat0_r, lon0_r = np.deg2rad(lat0), np.deg2rad(lon0)
    dlon = lon_r - lon0_r
    cos_c = (np.sin(lat0_r) * np.sin(lat_r)
             + np.cos(lat0_r) * np.cos(lat_r) * np.cos(dlon))
    c = np.arccos(np.clip(cos_c, -1.0, 1.0))            # angular distance (rad)
    # Initial bearing from the centre to each point, clockwise from north.
    alpha = np.arctan2(np.cos(lat_r) * np.sin(dlon),
                       np.cos(lat0_r) * np.sin(lat_r)
                       - np.sin(lat0_r) * np.cos(lat_r) * np.cos(dlon))
    r = R_EARTH_KM * c
    return r * np.sin(alpha), r * np.cos(alpha)         # x east, y north


def shape_metrics(lat_pts, lon_pts, weights):
    """Centroid and equivalent-ellipse metrics of one object.

    Method
    ------
    1. Centroid from area-weighted 3-D unit vectors (`spherical_centroid`),
       which is dateline-safe.
    2. Member cells projected into the local azimuthal-equidistant plane
       centred on that centroid (`azimuthal_equidistant_km`), in km.
    3. Area-weighted covariance matrix of the (x, y) coordinates. Its
       eigenvectors give the principal axes of the object and its eigenvalues
       the variance along them.

    Reported quantities
    -------------------
    length_km, width_km
        Full axes of the ellipse with the same second moments as the object:
        4*sqrt(lambda), so that a uniform ellipse of semi-axes (a, b) returns
        exactly (2a, 2b). Using moments rather than a boundary fit means no
        fitting failures, no dependence on the outline's small-scale noise, and
        the same cells as the IVT statistics.
    aspect_ratio
        length / width. Values around 2 or more are the usual AR shape
        criterion.
    orientation_deg
        Azimuth of the MAJOR axis in the meteorological convention: degrees
        clockwise from north, 0 = N, 90 = E, 180 = S, 270 = W. An ellipse axis
        has no head or tail, so the value is reported modulo 180 deg
        (a NE-SW oriented AR gives 45 deg, a NW-SE one 135 deg). Averages over
        time must therefore use `axial_mean_deg`, not a plain mean.

    Objects with fewer than three cells have no defined second moments and
    return NaN shape metrics (their centroid is still valid).
    """
    lon0, lat0 = spherical_centroid(lat_pts, lon_pts, weights)
    if len(np.atleast_1d(lat_pts)) < 3 or not np.isfinite(lon0):
        return lon0, lat0, np.nan, np.nan, np.nan, np.nan

    x, y = azimuthal_equidistant_km(lat_pts, lon_pts, lat0, lon0)
    cov = np.cov(np.vstack([x, y]), aweights=weights)
    if not np.all(np.isfinite(cov)):
        return lon0, lat0, np.nan, np.nan, np.nan, np.nan

    evals, evecs = np.linalg.eigh(cov)                  # ascending eigenvalues
    major = evecs[:, 1]                                 # (east, north) components
    # Azimuth clockwise from north = atan2(east, north); modulo 180 because the
    # axis is bidirectional.
    azimuth = float(np.rad2deg(np.arctan2(major[0], major[1])) % 180)
    length = 4 * np.sqrt(max(evals[1], 0.0))
    width = 4 * np.sqrt(max(evals[0], 0.0))
    aspect = length / width if width > 0 else np.inf
    return lon0, lat0, length, width, aspect, azimuth


# ======================================================================
# Land mask
# ======================================================================
def land_fraction_on_grid(geometry, lat, lon, n_sub: int = 4) -> np.ndarray:
    """Fraction (0-1) of every grid cell covered by a shapely geometry.

    Each cell is sampled at n_sub x n_sub points and the fraction of points
    inside the geometry is returned. The geometry is "prepared" (a spatial
    index is built once) and all points are tested in a single vectorized call,
    so this stays fast even for a coastline with hundreds of thousands of
    vertices -- unlike buffering such a geometry, which can take minutes.

    Build once per grid and reuse. Land features narrower than about 1/n_sub of
    a cell can be missed; increase n_sub if narrow islands matter.
    """
    import shapely

    shapely.prepare(geometry)
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    dlat = np.abs(np.gradient(lat))
    dlon = np.abs(np.gradient(lon))
    minx, miny, maxx, maxy = geometry.bounds
    # Only test rows/columns that can intersect the geometry's bounding box.
    iy = np.where((lat + dlat / 2 >= miny) & (lat - dlat / 2 <= maxy))[0]
    ix = np.where((lon + dlon / 2 >= minx) & (lon - dlon / 2 <= maxx))[0]
    frac = np.zeros((len(lat), len(lon)))
    if len(iy) == 0 or len(ix) == 0:
        return frac
    offsets = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    sub = np.zeros((len(iy), len(ix)))
    for oy in offsets:
        for ox in offsets:
            X = lon[ix][None, :] + ox * dlon[ix][None, :]
            Y = lat[iy][:, None] + oy * dlat[iy][:, None]
            sub += shapely.contains_xy(geometry, *np.broadcast_arrays(X, Y))
    frac[np.ix_(iy, ix)] = sub / n_sub**2
    return frac


def land_mask_from_geometry(geometry, lat, lon, min_fraction: float = 0.0,
                            n_sub: int = 4) -> np.ndarray:
    """Boolean (nlat, nlon) land mask from a shapely geometry.

    min_fraction = 0   -> a cell counts as land if any part of it is land
                          (equivalent to rasterio's all_touched=True, the
                          closest match to v1.1 behaviour).
    min_fraction = 0.5 -> at least half of the cell must be land.

    The choice matters for landfall statistics on coarse grids and should be
    reported with the results.
    """
    frac = land_fraction_on_grid(geometry, lat, lon, n_sub=n_sub)
    return frac > 0 if min_fraction <= 0 else frac >= min_fraction


# ======================================================================
# Detection
# ======================================================================
@dataclass
class Detection:
    """One object at one time step: geometry, IVT statistics and landfall.

    `pixels` holds the flat indices of the member grid cells. They are used for
    overlap-based tracking and for lineage, and are not exported.
    Lineage fields (`event`, `parent_track_ids`) are filled by the tracker.
    """
    time: object
    label: int
    centroid_lon: float
    centroid_lat: float
    area_km2: float
    length_km: float
    width_km: float
    aspect_ratio: float
    orientation_deg: float           # azimuth clockwise from north, [0, 180)
    ivt_max: float
    ivt_min: float
    ivt_mean: float                  # area-weighted
    ivt_median: float
    passes_geometry: bool
    crosses_dateline: bool = False
    touches_boundary: bool = False   # object reaches the edge of the domain
    boundary_edges: str = ""         # which edges, e.g. "E", "NE" ("" = interior)
    lat_min: float = np.nan          # v2.2: latitude extent of the object
    lat_max: float = np.nan
    ivt_dir_mean: float = np.nan     # v2.2: direction of the mean IVT vector (from, deg)
    ivt_poleward_mean: float = np.nan  # v2.2: area-weighted poleward IVT component
    dir_coherence: float = np.nan    # v2.2: area fraction within 45 deg of ivt_dir_mean
    passes_direction: bool | None = None  # v2.2: direction criteria (None = not set)
    landfall: bool = False
    ldf_area_km2: float = np.nan
    ldf_ivt_max: float = np.nan
    ldf_ivt_min: float = np.nan
    ldf_ivt_mean: float = np.nan
    ldf_ivt_median: float = np.nan
    ldf_lat_min: float = np.nan
    ldf_lat_max: float = np.nan
    ldf_ivt_dir_mean: float = np.nan  # v2.2: mean IVT direction over the land part
    event: str = "genesis"           # genesis | continuation | split | merge
    parent_track_ids: tuple = ()
    pixels: np.ndarray | None = field(default=None, repr=False)

    def to_record(self) -> dict:
        """Flat dict for the output table (pixels dropped, parents as text)."""
        rec = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "pixels"}
        rec["parent_track_ids"] = " ".join(str(i) for i in self.parent_track_ids)
        return rec


class Detector:
    """Turns one IVT field into a list of `Detection` objects.

    The grid is fixed at construction: cell areas, the land mask and the
    longitude periodicity are computed once and reused for every time step.
    """

    def __init__(self, lat, lon, config: DetectionConfig, land_mask: np.ndarray | None = None):
        self.cfg = config
        self.lat = np.asarray(lat, float)
        self.lon = np.asarray(lon, float)
        self.cell_area = cell_area_km2(self.lat, self.lon)
        self.land_mask = land_mask
        # 8-connectivity: a 3x3 structuring element of True. 4-connectivity:
        # scipy's default cross-shaped element.
        self.structure = np.ones((3, 3), bool) if config.connectivity == 8 else None
        self.lon_periodic = (self._is_periodic(self.lon) if config.lon_periodic is None
                             else bool(config.lon_periodic))
        # Which geographic edge each array border corresponds to, so that the
        # boundary flag is meaningful for ascending or descending coordinates.
        self._lat_descending = bool(self.lat[0] > self.lat[-1])
        self._lon_ascending = bool(self.lon[0] < self.lon[-1])
        self._lat_col = self.lat[:, None]            # broadcasts against (lat, lon)

    # ------------------------------------------------------------------
    @staticmethod
    def _is_periodic(lon: np.ndarray, rtol: float = 0.5) -> bool:
        """True if the longitude axis wraps around the globe.

        The grid is periodic when the gap between the last and the first
        longitude, taken the short way round, is about one grid spacing. This
        covers both the 0..360 and the -180..180 conventions and stays False
        for regional domains such as -180..-60.
        """
        if lon.size < 3:
            return False
        dlon = np.abs(np.diff(lon)).mean()
        seam = (lon[0] - lon[-1]) % 360
        return bool(abs(seam - dlon) <= rtol * dlon)

    def _label(self, mask: np.ndarray) -> tuple[np.ndarray, int]:
        """Label connected regions, joining the two edges of a periodic grid.

        `ndimage.label` treats the array as a plane, so on a global grid an AR
        crossing the dateline would be cut into two objects with wrong length,
        orientation and centroid. Here the regular labelling is run first and
        then the labels touching across the seam (last column next to first
        column, including the diagonal neighbours when connectivity is 8) are
        merged with a union-find, and the label numbers are made consecutive.
        """
        labels, n = ndimage.label(mask, structure=self.structure)
        if not self.lon_periodic or n < 2:
            return labels, n

        left, right = labels[:, 0], labels[:, -1]
        # Vertical shifts implement the diagonal contacts of 8-connectivity.
        shifts = (0, -1, 1) if self.cfg.connectivity == 8 else (0,)
        parent = np.arange(n + 1)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for s in shifts:
            rs = np.roll(right, s)
            touching = (left > 0) & (rs > 0)
            for a, b in zip(left[touching], rs[touching]):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

        roots = np.array([find(i) for i in range(n + 1)])
        uniq, compact = np.unique(roots[1:], return_inverse=True)
        lut = np.zeros(n + 1, int)
        lut[1:] = compact + 1
        return lut[labels], len(uniq)

    def _boundary_edges(self, iy: np.ndarray, ix: np.ndarray) -> str:
        """Which edges of the domain this object touches, as "N", "S", "E", "W".

        An object touching an edge is CUT BY IT: the cells beyond the edge are
        unknown, so the reported area, length, width, azimuth, centroid and IVT
        statistics describe the visible remnant rather than the feature. As an
        AR leaves the domain its centroid slows, can move backwards, and the
        equivalent ellipse shrinks and rotates, which post-processing would
        otherwise read as a real change of motion or shape. Flagging the
        contact lets those time steps be censored.

        Longitude edges are not boundaries on a periodic grid: there the array
        wraps and the object is complete (see `_label`).
        """
        edges = []
        if iy.min() == 0:
            edges.append("N" if self._lat_descending else "S")
        if iy.max() == self.lat.size - 1:
            edges.append("S" if self._lat_descending else "N")
        if not self.lon_periodic:
            if ix.min() == 0:
                edges.append("W" if self._lon_ascending else "E")
            if ix.max() == self.lon.size - 1:
                edges.append("E" if self._lon_ascending else "W")
        return "".join(sorted(set(edges), key="NSEW".index))

    def object_mask(self, ivt: np.ndarray, threshold, ivt_u=None, ivt_v=None) -> np.ndarray:
        """Boolean mask of cells belonging to any object.

        Missing values are excluded rather than filled, so a NaN can never
        become part of an object. With smoothing, NaNs are replaced by 0 inside
        the box filter only (they then pull the smoothed field down near data
        gaps, which is the conservative choice), and the filter wraps in
        longitude on a periodic grid so objects are not clipped at the seam.

        With `direction_filter` (v2.2), cells whose poleward IVT component
        (raw, not smoothed) is below `min_poleward_ivt` are removed as well.
        """
        mask = self._threshold_mask(ivt, threshold)
        if self.cfg.direction_filter:
            if ivt_u is None or ivt_v is None:
                raise ValueError("direction_filter needs the IVT components (ivt_u, ivt_v)")
            pole = poleward_component(np.asarray(ivt_v, float), self._lat_col)
            mask &= np.isfinite(pole) & (pole >= self.cfg.min_poleward_ivt)
        return mask

    def _split_by_erosion(self, mask: np.ndarray, labels: np.ndarray, n: int):
        """Divide objects joined by thin bridges (v2.2, `split_erosion`).

        The mask is eroded by `split_erosion` cells (domain edges do not erode,
        and the erosion wraps in longitude on a periodic grid). Connected pieces
        of the eroded mask are seeds. An object containing two or more seeds is
        divided among them, each of its cells going to the nearest seed (in grid
        cells, within the object's bounding box); objects with one seed or none
        are kept whole. The pieces partition the original object exactly.
        """
        k = int(self.cfg.split_erosion)
        if k <= 0 or n == 0:
            return labels, n
        struct = (self.structure if self.structure is not None
                  else ndimage.generate_binary_structure(2, 1))
        if self.lon_periodic:
            padded = np.concatenate([mask[:, -k:], mask, mask[:, :k]], axis=1)
            eroded = ndimage.binary_erosion(padded, structure=struct, iterations=k,
                                            border_value=1)[:, k:-k]
        else:
            eroded = ndimage.binary_erosion(mask, structure=struct, iterations=k, border_value=1)
        seeds, _ = self._label(eroded & mask)

        out = np.zeros_like(labels)
        next_id = 1
        for j, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            comp = labels[box] == j
            ids = np.unique(seeds[box][comp])
            ids = ids[ids > 0]
            if len(ids) <= 1:
                out[box][comp] = next_id
                next_id += 1
                continue
            sub = np.where(np.isin(seeds[box], ids) & comp, seeds[box], 0)
            _, (iy, ix) = ndimage.distance_transform_edt(sub == 0, return_indices=True)
            nearest = sub[iy, ix]
            for sid in ids:
                piece = comp & (nearest == sid)
                if piece.any():
                    out[box][piece] = next_id
                    next_id += 1
        return out, next_id - 1

    def _threshold_mask(self, ivt: np.ndarray, threshold) -> np.ndarray:
        """Cells above the threshold (smoothed and raw, as configured)."""
        valid = np.isfinite(ivt)
        below = np.where(valid, ivt, -np.inf)           # NaN can never pass
        if self.cfg.smooth_size:
            mode = ["nearest", "wrap" if self.lon_periodic else "nearest"]
            smooth = ndimage.uniform_filter(np.where(valid, ivt, 0.0),
                                            size=self.cfg.smooth_size, mode=mode)
            mask = smooth >= threshold
            if self.cfg.require_raw_above_threshold:
                mask &= below >= threshold
        else:
            mask = below >= threshold
        return mask & valid

    # ------------------------------------------------------------------
    def run(self, ivt: np.ndarray, time, threshold=None, ivt_u=None, ivt_v=None):
        """Detect all objects in one IVT field.

        Parameters
        ----------
        ivt : 2-D array with dimensions (lat, lon), in kg m-1 s-1.
        time : label for this time step (usually a pandas Timestamp).
        threshold : None to use the configured value, or a scalar, or a 2-D
            field of the same shape (for percentile-based thresholds).
        ivt_u, ivt_v : optional eastward and northward IVT components (v2.2),
            same shape. Required by `direction_filter`; when given, the
            direction columns of every detection are filled.

        Returns
        -------
        (detections, labels) : the list of `Detection` records that passed the
        area and domain filters, and the full label array (useful for plotting
        and for overlap tracking).

        All statistics are computed from the RAW float field over exactly the
        cells of the object, so `ivt_min` is never below the threshold and no
        hole or smoothing artefact contaminates the values.
        """
        ivt = np.asarray(ivt, float)
        if ivt.shape != (self.lat.size, self.lon.size):
            raise ValueError(f"IVT shape {ivt.shape} does not match the grid "
                             f"({self.lat.size}, {self.lon.size})")
        has_dir = ivt_u is not None and ivt_v is not None
        if has_dir:
            ivt_u, ivt_v = np.asarray(ivt_u, float), np.asarray(ivt_v, float)
            if ivt_u.shape != ivt.shape or ivt_v.shape != ivt.shape:
                raise ValueError("ivt_u and ivt_v must have the shape of ivt")
        elif (self.cfg.direction_range is not None
              or self.cfg.min_direction_coherence is not None):
            raise ValueError("direction_range / min_direction_coherence need the IVT components")
        thr = self.cfg.ivt_threshold if threshold is None else threshold
        mask = self.object_mask(ivt, thr, ivt_u, ivt_v)
        labels, n = self._label(mask)
        if self.cfg.split_erosion:
            labels, n = self._split_by_erosion(mask, labels, n)

        detections = []
        for k in range(1, n + 1):
            iy, ix = np.nonzero(labels == k)
            if iy.size == 0:
                continue
            w = self.cell_area[iy, ix]                  # area weights (km2)
            area = float(w.sum())
            if area < self.cfg.min_area_km2:
                continue

            lat_pts, lon_pts = self.lat[iy], self.lon[ix]
            lon0, lat0, L, W, asp, ori = shape_metrics(lat_pts, lon_pts, w)
            lon0 = float(wrap_lon_like(lon0, self.lon))  # report in grid convention
            if self.cfg.centroid_lon_max is not None and lon0 >= self.cfg.centroid_lon_max:
                continue

            vals = ivt[iy, ix]
            ok_geom = ((self.cfg.min_length_km is None or L >= self.cfg.min_length_km) and
                       (self.cfg.min_aspect_ratio is None or asp >= self.cfg.min_aspect_ratio))
            # An object is flagged as crossing the seam when it occupies both
            # the first and the last column of a periodic grid.
            crosses = bool(self.lon_periodic and ix.min() == 0 and ix.max() == self.lon.size - 1)

            det = Detection(
                time=time, label=k,
                centroid_lon=lon0, centroid_lat=float(lat0),
                area_km2=area, length_km=float(L), width_km=float(W),
                aspect_ratio=float(asp), orientation_deg=float(ori),
                ivt_max=float(vals.max()), ivt_min=float(vals.min()),
                ivt_mean=float(np.average(vals, weights=w)),
                ivt_median=float(np.median(vals)),
                passes_geometry=bool(ok_geom), crosses_dateline=crosses,
                pixels=np.ravel_multi_index((iy, ix), labels.shape))
            det.boundary_edges = self._boundary_edges(iy, ix)
            det.touches_boundary = bool(det.boundary_edges)
            det.lat_min, det.lat_max = float(lat_pts.min()), float(lat_pts.max())

            # IVT direction (v2.2), from the components when supplied.
            if has_dir:
                uu, vv = ivt_u[iy, ix], ivt_v[iy, ix]
                um, vm = np.average(uu, weights=w), np.average(vv, weights=w)
                det.ivt_dir_mean = float(ivt_direction_deg(um, vm))
                det.ivt_poleward_mean = float(np.average(
                    poleward_component(vv, lat_pts), weights=w))
                off = np.abs((ivt_direction_deg(uu, vv) - det.ivt_dir_mean + 180) % 360 - 180)
                det.dir_coherence = float(np.sum(w[off <= 45]) / area)
                checks = []
                if self.cfg.direction_range is not None:
                    lo, hi = self.cfg.direction_range
                    checks.append(direction_in_range(det.ivt_dir_mean, lo, hi))
                if self.cfg.min_direction_coherence is not None:
                    checks.append(det.dir_coherence >= self.cfg.min_direction_coherence)
                if checks:
                    det.passes_direction = bool(all(checks))

            # Landfall: the part of the object over land, from the land mask.
            if self.land_mask is not None:
                on_land = self.land_mask[iy, ix]
                if on_land.any():
                    lv, lw = vals[on_land], w[on_land]
                    llat = lat_pts[on_land]
                    det.landfall = True
                    det.ldf_area_km2 = float(lw.sum())
                    det.ldf_ivt_max, det.ldf_ivt_min = float(lv.max()), float(lv.min())
                    det.ldf_ivt_mean = float(np.average(lv, weights=lw))
                    det.ldf_ivt_median = float(np.median(lv))
                    det.ldf_lat_min, det.ldf_lat_max = float(llat.min()), float(llat.max())
                    if has_dir:
                        det.ldf_ivt_dir_mean = float(ivt_direction_deg(
                            np.average(uu[on_land], weights=lw),
                            np.average(vv[on_land], weights=lw)))
            detections.append(det)
        return detections, labels


# ======================================================================
# Tracking
# ======================================================================
@dataclass
class Track:
    """The life history of one object: its detections in chronological order."""
    id: int
    detections: list[Detection] = field(default_factory=list)
    disappeared: int = 0             # CONSECUTIVE missed steps
    active: bool = True
    parent_track_ids: tuple = ()     # tracks this one came from (split/merge)
    end_reason: str = ""             # "" | "lost" | "merged into <id>" | "left the domain"
    exited: bool = False             # left through a domain edge: no longer measured

    @property
    def was_interior(self) -> bool:
        """True once the object has been fully inside the domain at least once.

        Used to tell an AR LEAVING the domain from one ENTERING it: a track born
        in contact with the upstream edge is arriving and must keep growing,
        while a track that was interior and now touches an edge is on its way
        out and its diagnostics stop being meaningful.
        """
        return any(not d.touches_boundary for d in self.detections)

    @property
    def last(self) -> Detection:
        return self.detections[-1]


def overlap_fraction(pix_a: np.ndarray, pix_b: np.ndarray) -> float:
    """Shared cells as a fraction of the SMALLER of the two objects.

    Normalizing by the smaller object means a small fragment fully contained in
    a large AR scores 1, which is what a split or merge looks like. Dividing by
    the union instead (Jaccard) would penalize the size difference and hide
    those events.
    """
    if pix_a is None or pix_b is None or pix_a.size == 0 or pix_b.size == 0:
        return 0.0
    shared = np.intersect1d(pix_a, pix_b, assume_unique=True).size
    return shared / min(pix_a.size, pix_b.size)


def intersection_over_union(pix_a: np.ndarray, pix_b: np.ndarray) -> float:
    """Shared cells as a fraction of the UNION of the two objects (Jaccard).

    High only when the two objects are alike in both size and position: a
    small fragment inside a large AR scores its size ratio, not 1. This is the
    measure used to RANK admissible pairs in overlap tracking (v2.1), while
    `overlap_fraction` remains the measure used to ADMIT them and to detect
    splits and merges.

    Example: a 100-cell AR splits into a 70-cell main body and a 30-cell
    fragment, both inside its previous footprint. `overlap_fraction` scores
    both 1.0 (a tie); intersection over union scores 0.7 and 0.3, so the
    track follows the main body.
    """
    if pix_a is None or pix_b is None or pix_a.size == 0 or pix_b.size == 0:
        return 0.0
    shared = np.intersect1d(pix_a, pix_b, assume_unique=True).size
    return shared / (pix_a.size + pix_b.size - shared)


class Tracker:
    """Associates detections across time steps into tracks.

    At each time step the tracker solves a global optimal assignment (Hungarian
    algorithm) between the active tracks and the new detections, restricted to
    admissible pairs. Optimal assignment avoids the failure of greedy matching,
    where the first track processed can take a detection that belongs to
    another one.

    Then, optionally, it inspects the admissible overlaps that the one-to-one
    assignment could not use, and tags those as splits and merges.
    """

    def __init__(self, config: TrackingConfig):
        self.cfg = config
        self.tracks: list[Track] = []
        self._next_id = 0

    # ------------------------------------------------------------------
    @staticmethod
    def _dt_hours(t_from, t_to) -> float:
        """Elapsed time in hours between two detection time labels."""
        dt = pd.Timestamp(t_to) - pd.Timestamp(t_from)
        return abs(dt.total_seconds()) / 3600.0

    def _cost_and_gate(self, active: list[Track], dets: list[Detection]):
        """Cost matrix and boolean matrix of admissible associations.

        cost == "distance"
            Cost is the great-circle distance between the last centroid of each
            track and each new centroid. The gate is either a fixed distance or
            max_speed * dt. With the velocity gate the admissible radius grows
            with the actual time step, so the same configuration behaves
            consistently for hourly, 3-hourly or 6-hourly data, and a track that
            has been missing for two steps is allowed to have travelled twice
            as far.

        cost == "overlap"
            The gate is `overlap_fraction >= min_overlap` (shared cells over
            the smaller object). The cost is 1 - intersection_over_union, so
            among admissible pairs the object most alike in size and position
            wins and identical objects cost 0.
            v2.0 used 1 - overlap_fraction as the cost too, which scores a
            fragment contained in the previous footprint as a perfect match
            and could make the track follow the fragment, or keep the smaller
            parent's track after a merge (see the module notes, fix 1).
        """
        n_t, n_d = len(active), len(dets)
        if self.cfg.cost == "overlap":
            cost = np.ones((n_t, n_d))
            ok = np.zeros((n_t, n_d), bool)
            for i, t in enumerate(active):
                for j, d in enumerate(dets):
                    ok[i, j] = overlap_fraction(t.last.pixels, d.pixels) >= self.cfg.min_overlap
                    cost[i, j] = 1.0 - intersection_over_union(t.last.pixels, d.pixels)
            return cost, ok

        plon = np.array([t.last.centroid_lon for t in active])[:, None]
        plat = np.array([t.last.centroid_lat for t in active])[:, None]
        nlon = np.array([d.centroid_lon for d in dets])[None, :]
        nlat = np.array([d.centroid_lat for d in dets])[None, :]
        cost = haversine_km(plon, plat, nlon, nlat)

        if self.cfg.gate == "velocity":
            # One gate per track: the time since that track's last detection.
            dt = np.array([[self._dt_hours(t.last.time, d.time) for d in dets]
                           for t in active])
            limit = self.cfg.max_speed_km_h * dt
        else:
            limit = np.full(cost.shape, self.cfg.max_distance_km)
        return cost, cost <= limit

    # ------------------------------------------------------------------
    def update(self, detections: list[Detection]) -> None:
        """Advance the tracker by one time step.

        Steps
        -----
        1. Optimal one-to-one assignment between active tracks and detections,
           over admissible pairs only. Inadmissible pairs get a prohibitive
           cost so `linear_sum_assignment` (which needs a full matrix) never
           prefers them; any pair it still returns outside the gate is dropped.
        2. Matched tracks are extended and their `disappeared` counter is RESET
           (it counts consecutive misses, so a track that reappears starts
           again from zero).
        3. Unmatched tracks age; past `max_disappeared` they are closed.
        4. Lineage (optional): the admissible overlaps not used by the
           assignment are examined.
             - A detection matched to no track but overlapping an already
               matched track is a SPLIT: a new track starts with that track as
               parent.
             - A track matched to no detection but overlapping a detection that
               another track took is a MERGE: the surviving detection records
               both tracks as parents and the absorbed track is closed with
               `end_reason = "merged into <id>"`.
           Lineage uses cell overlap even when the assignment used distances,
           because splits and merges are about shared area.
        5. Remaining unmatched detections start new tracks (genesis).

        Memory (v2.1): only the latest detection of a track is ever compared
        again, so the `pixels` of the previous one are released when a new
        detection is appended, and those of the last one when the track is
        closed. All overlaps of this step are computed before any release.
        """
        active = [t for t in self.tracks if t.active]
        pairs: list[tuple[int, int]] = []
        if active and detections:
            cost, ok = self._cost_and_gate(active, detections)
            big = cost[np.isfinite(cost)].max(initial=0.0) + 1.0
            rows, cols = linear_sum_assignment(np.where(ok, cost, big * 1e6))
            pairs = [(i, j) for i, j in zip(rows, cols) if ok[i, j]]

        matched_t = {i for i, _ in pairs}
        matched_d = {j for _, j in pairs}
        track_of_det = {j: i for i, j in pairs}

        # Overlap between every active track's PREVIOUS detection and every new
        # detection, computed once, before the matched tracks are extended (the
        # comparison must be with the previous time step, not with the
        # detection just appended).
        ov = None
        if self.cfg.lineage and active and detections:
            ov = np.array([[overlap_fraction(t.last.pixels, d.pixels) for d in detections]
                           for t in active])

        # --- 2. extend matched tracks ---------------------------------
        for i, j in pairs:
            det = detections[j]
            track = active[i]
            det.event = "continuation"
            det.parent_track_ids = (track.id,)
            track.disappeared = 0
            if track.exited:
                # The track already left the domain. Its remnants are still
                # matched here, so that they do not spawn spurious new tracks,
                # but they are no longer recorded: everything they would
                # contribute is an artefact of the truncation.
                continue
            track.last.pixels = None        # v2.1: no longer compared (memory)
            track.detections.append(det)

        # --- 4. lineage ------------------------------------------------
        if ov is not None:
            thr = self.cfg.lineage_min_overlap

            # Splits: unmatched detection overlapping a matched track.
            for j in range(len(detections)):
                if j in matched_d:
                    continue
                parents = [i for i in range(len(active)) if ov[i, j] >= thr and i in matched_t]
                if parents:
                    best = max(parents, key=lambda i: ov[i, j])
                    detections[j].event = "split"
                    detections[j].parent_track_ids = (active[best].id,)

            # Merges: unmatched track overlapping a detection taken by another.
            for i in range(len(active)):
                if i in matched_t:
                    continue
                cands = [j for j in range(len(detections)) if ov[i, j] >= thr and j in matched_d]
                if cands:
                    j = max(cands, key=lambda j: ov[i, j])
                    survivor = detections[j]
                    keeper = active[track_of_det[j]]
                    survivor.event = "merge"
                    survivor.parent_track_ids = tuple(dict.fromkeys(
                        survivor.parent_track_ids + (active[i].id,)))
                    active[i].active = False
                    active[i].end_reason = f"merged into {keeper.id}"
                    active[i].last.pixels = None    # v2.1: closed (memory)
                    matched_t.add(i)        # do not also age it as a miss

        # --- 3. age unmatched tracks -----------------------------------
        for i, t in enumerate(active):
            if i not in matched_t:
                t.disappeared += 1
                if t.disappeared > self.cfg.max_disappeared:
                    t.active = False
                    t.end_reason = t.end_reason or "lost"
                    t.last.pixels = None            # v2.1: closed (memory)

        # --- 5. new tracks ---------------------------------------------
        for j, d in enumerate(detections):
            if j in matched_d:
                continue
            if d.event != "split":
                d.event = "genesis"
                d.parent_track_ids = ()
            self.tracks.append(Track(id=self._next_id, detections=[d],
                                     parent_track_ids=d.parent_track_ids))
            self._next_id += 1

        # --- 6. domain boundary ----------------------------------------
        # An object touching the edge of a regional domain is cut by it: from
        # here on its centroid and shape describe the remnant, not the AR. With
        # policy "close" the track stops being measured at the first contact
        # after having been interior; it stays matchable for a while so that
        # its remnants are absorbed instead of becoming new tracks, and it is
        # closed normally by the ageing rule once they are gone.
        if self.cfg.boundary_policy == "close":
            for t in self.tracks:
                if not t.exited and t.last.touches_boundary and t.was_interior:
                    t.exited = True
                    t.end_reason = f"left the domain ({t.last.boundary_edges})"

    # ------------------------------------------------------------------
    def to_dataframe(self) -> pd.DataFrame:
        """Tidy table: one row per track and time step."""
        rows = [{"track_id": t.id, **d.to_record()} for t in self.tracks for d in t.detections]
        return pd.DataFrame(rows)

    def lineage_dataframe(self) -> pd.DataFrame:
        """One row per track with its family relations and how it ended.

        Splits are counted per parent in a single pass (v2.1). v2.0 compared
        every track with every other track, which is quadratic and took
        minutes for multi-decade catalogues.
        """
        n_splits = Counter(pid for other in self.tracks
                           if other.detections[0].event == "split"
                           for pid in other.parent_track_ids)
        return pd.DataFrame([
            {"track_id": t.id,
             "time_start": t.detections[0].time,
             "time_end": t.last.time,
             "n_steps": len(t.detections),
             "origin": t.detections[0].event,
             "parent_track_ids": " ".join(str(i) for i in t.parent_track_ids),
             "n_splits_from_this_track": n_splits[t.id],
             "end_reason": t.end_reason or "still active at end of period"}
            for t in self.tracks])


# ======================================================================
# Output
# ======================================================================
def interior_motion(group: pd.DataFrame) -> pd.Series:
    """Displacement and mean speed of one track, ignoring truncated steps.

    Steps in which the object touched the edge of the domain are dropped first,
    because there the centroid follows the visible remnant rather than the AR:
    it slows down as the feature leaves and can even move backwards, which
    would otherwise be read as a real reversal of the propagation. What is left
    is the part of the life cycle that the domain actually resolves.

    Returns NaN when fewer than two interior steps remain, which is itself
    informative: the track was never fully inside the domain.
    """
    g = group.sort_values("time")
    if "touches_boundary" in g:
        g = g[~g["touches_boundary"].astype(bool)]
    if len(g) < 2:
        return pd.Series({"displacement_interior_km": np.nan,
                          "duration_interior_hours": np.nan,
                          "mean_speed_interior_km_h": np.nan})
    first, last = g.iloc[0], g.iloc[-1]
    disp = float(haversine_km(first["centroid_lon"], first["centroid_lat"],
                              last["centroid_lon"], last["centroid_lat"]))
    hours = np.nan
    try:
        hours = (pd.Timestamp(last["time"]) - pd.Timestamp(first["time"])).total_seconds() / 3600
    except (TypeError, ValueError):
        pass
    speed = disp / hours if hours and np.isfinite(hours) and hours > 0 else np.nan
    return pd.Series({"displacement_interior_km": disp,
                      "duration_interior_hours": hours,
                      "mean_speed_interior_km_h": speed})


def summarize_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Per-track summary. Column names state the aggregation explicitly.

    Lifetime extremes are extremes; means of per-step values are named as such.
    Orientation uses the axial circular mean, and track duration is computed
    from the time stamps, which can exceed n_steps * dt when a track had gaps.

    Two displacement columns are reported. `displacement_km` uses the first and
    last detection of the track, whatever they are; `displacement_interior_km`
    and `mean_speed_interior_km_h` use only the steps in which the object was
    entirely inside the domain, and are the ones to use for propagation
    statistics on a regional domain (see `interior_motion`).
    """
    g = df.sort_values("time").groupby("track_id")
    out = g.agg(n_steps=("time", "size"), time_start=("time", "first"), time_end=("time", "last"),
                lon_start=("centroid_lon", "first"), lat_start=("centroid_lat", "first"),
                lon_end=("centroid_lon", "last"), lat_end=("centroid_lat", "last"),
                ivt_max_lifetime=("ivt_max", "max"), ivt_mean_of_means=("ivt_mean", "mean"),
                area_max_km2=("area_km2", "max"), area_mean_km2=("area_km2", "mean"),
                length_max_km=("length_km", "max"), aspect_ratio_mean=("aspect_ratio", "mean"),
                steps_passing_geometry=("passes_geometry", "sum"),
                landfall_steps=("landfall", "sum"), ldf_ivt_max_lifetime=("ldf_ivt_max", "max"),
                ldf_lat_min_lifetime=("ldf_lat_min", "min"),
                ldf_lat_max_lifetime=("ldf_lat_max", "max"))
    out["orientation_axial_mean_deg"] = g["orientation_deg"].apply(axial_mean_deg)

    # Domain-boundary bookkeeping: how much of this track is truncated, and
    # through which edges. A track with steps_at_boundary == n_steps was never
    # fully resolved by the domain.
    if "touches_boundary" in df:
        touch = df["touches_boundary"].astype(bool)
        out["steps_at_boundary"] = touch.groupby(df["track_id"]).sum()
        edges = (df.loc[touch].groupby("track_id")["boundary_edges"]
                 .apply(lambda e: "".join(sorted(set("".join(e.astype(str))),
                                                 key="NSEW".index))))
        out["edges_touched"] = edges.reindex(out.index).fillna("")

    # Works whether the times are timestamps (fresh from a run) or strings (a
    # table read back from CSV), so a summary can be recomputed from any
    # *_objects.csv without converting the column first.
    start = pd.to_datetime(out["time_start"], errors="coerce")
    end = pd.to_datetime(out["time_end"], errors="coerce")
    if start.notna().any():
        out["duration_hours"] = (end - start).dt.total_seconds() / 3600

    # Net displacement and mean propagation speed of the centroid.
    out["displacement_km"] = haversine_km(out["lon_start"], out["lat_start"],
                                          out["lon_end"], out["lat_end"])
    if "duration_hours" in out:
        with np.errstate(invalid="ignore", divide="ignore"):
            out["mean_speed_km_h"] = out["displacement_km"] / out["duration_hours"].replace(0, np.nan)

    # Motion computed from the steps that the domain fully resolves.
    cols = [c for c in ("time", "centroid_lon", "centroid_lat", "touches_boundary")
            if c in df]
    out = out.join(df.groupby("track_id")[cols].apply(interior_motion))
    return out.reset_index()


def write_csv_with_metadata(df: pd.DataFrame, path: str, decimals: int = 5, **metadata) -> None:
    """CSV preceded by '# key: value' lines recording how the run was made.

    Read back with pd.read_csv(path, comment='#'). Keeping the configuration
    with the data is what makes a run reproducible and comparable with runs
    made with different parameters.

    Float columns are rounded to `decimals` decimal places. Full double
    precision is meaningless here -- an area is good to a few km2 at best, and
    a centroid to 5 decimals is about one metre -- and it makes the tables
    hard to read. Rounding (rather than formatting) keeps the numbers plain:
    no scientific notation and no trailing zeros.
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# ar_datt_version: {__version__}\n")
        for key, value in metadata.items():
            f.write(f"# {key}: {value}\n")
        out = df
        if decimals is not None and not df.empty:
            # Only the numeric columns: rounding a datetime column does nothing
            # and warns about it.
            out = df.copy()
            numeric = out.select_dtypes(include="number").columns
            out[numeric] = out[numeric].round(decimals)
        out.to_csv(f, index=False)


# ======================================================================
# Self-test: synthetic ARs, including one crossing the dateline
# ======================================================================
if __name__ == "__main__":
    from shapely.geometry import box

    lat = np.arange(60, -60.01, -0.5)          # descending, ERA5-like
    lon = np.arange(-180, 179.99, 0.5)         # global (periodic)
    LON, LAT = np.meshgrid(lon, lat)

    def band(lon_c, lat_c, azimuth_deg, L=1500, W=250, amp=600):
        """Gaussian band whose major axis has the given meteorological azimuth."""
        x, y = azimuthal_equidistant_km(LAT, LON, lat_c, lon_c)
        th = np.deg2rad(azimuth_deg)
        u = x * np.sin(th) + y * np.cos(th)     # along the axis
        v = x * np.cos(th) - y * np.sin(th)     # across it
        return amp * np.exp(-(u / L) ** 2 - (v / W) ** 2)

    det_cfg = DetectionConfig(ivt_threshold=250, min_length_km=2000, min_aspect_ratio=2)
    trk_cfg = TrackingConfig(cost="distance", gate="velocity", max_speed_km_h=70,
                             lineage=True, max_disappeared=1)
    land = land_mask_from_geometry(box(-75, -56, -68, -17), lat, lon)
    detector = Detector(lat, lon, det_cfg, land_mask=land)
    tracker = Tracker(trk_cfg)
    print(f"longitude grid detected as periodic: {detector.lon_periodic}")

    for step in range(4):
        f = 100 + band(178 + 2 * step, 35, 60)              # crosses the dateline
        f += band(-95 + 4 * step, -35, 120)                 # approaches Chile
        if step >= 2:
            f += band(-120, 20, 20, L=900, W=200, amp=500)  # appears later
        dets, _ = detector.run(f, time=pd.Timestamp("2023-06-20") + pd.Timedelta(hours=6 * step))
        tracker.update(dets)

    df = tracker.to_dataframe()
    pd.set_option("display.precision", 1)
    print(df[["track_id", "time", "centroid_lon", "centroid_lat", "length_km", "aspect_ratio",
              "orientation_deg", "crosses_dateline", "event", "landfall"]].to_string(index=False))
    print(summarize_tracks(df)[["track_id", "n_steps", "duration_hours", "displacement_km",
                                "mean_speed_km_h", "orientation_axial_mean_deg"]].to_string(index=False))
    print(tracker.lineage_dataframe().to_string(index=False))

    # ------------------------------------------------------------------
    # Lineage demonstration: two ARs that merge and then split again.
    # ------------------------------------------------------------------
    print("\nLineage demo (merge then split)")
    dlat = np.arange(-20, -50.01, -0.5)
    dlon = np.arange(-120, -69.99, 0.5)

    def blobs(boxes, value=500.0):
        f = np.full((dlat.size, dlon.size), 100.0)
        for la0, la1, lo0, lo1 in boxes:
            iy = (dlat >= min(la0, la1)) & (dlat <= max(la0, la1))
            ix = (dlon >= lo0) & (dlon <= lo1)
            f[np.ix_(iy, ix)] = value
        return f

    d2 = Detector(dlat, dlon, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    t2 = Tracker(TrackingConfig(cost="overlap", min_overlap=0.3,
                                lineage=True, lineage_min_overlap=0.2, max_disappeared=0))
    sequence = [[(-25, -30, -110, -100), (-35, -40, -110, -100)],   # two ARs
                [(-25, -40, -110, -100)],                           # merged
                [(-25, -30, -110, -100), (-35, -40, -110, -100)]]   # split again
    for k, boxes in enumerate(sequence):
        dets, _ = d2.run(blobs(boxes), time=pd.Timestamp("2023-07-01") + pd.Timedelta(hours=6 * k))
        t2.update(dets)
    print(t2.to_dataframe()[["track_id", "time", "centroid_lat", "area_km2",
                             "event", "parent_track_ids"]].to_string(index=False))
    print(t2.lineage_dataframe()[["track_id", "origin", "parent_track_ids",
                                  "n_splits_from_this_track", "end_reason"]].to_string(index=False))
