"""
AR-DATT v2.2 -- input and output
================================

Everything that touches files: reading ERA5 IVT, loading a coastline
shapefile, and writing the result tables. No detection or tracking code lives
here, and nothing here is needed to use `ar_datt_core` on arrays you already
have in memory.

Changes in v2.2
---------------
- `open_ivt_dataset` reads the IVT magnitude AND, when present, the eastward
  and northward components, as a Dataset with variables `ivt`, `ivt_u`,
  `ivt_v`. Recognised names: `ivt_u`/`ivt_v` (era5_ivt_download.py),
  `viwve`/`viwvn` and `p71.162`/`p72.162` (Copernicus CDS), and the long ARCO
  names. When only the components are stored, the magnitude is computed.
- Fixed: v2.0/v2.1 took the first variable whose name was in a preferred list,
  which included `p71.162`, the EASTWARD component. A CDS file holding both
  `p71.162` and `p72.162` was therefore read as eastward IVT instead of the
  magnitude. Such files now give the magnitude and the components, and a file
  holding only ONE component is refused, and so is a file with several 3-D
  variables none of which has a recognised name (v2.1 took the first one
  with a warning).
- `open_ivt_file` (v2.0 interface) still returns the magnitude as a DataArray.
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
import xarray as xr

log = logging.getLogger("ar_datt")

MAGNITUDE_NAMES = ("ivt", "IVT", "ivt_magnitude")
EASTWARD_NAMES = ("ivt_u", "viwve", "p71.162", "vertical_integral_of_eastward_water_vapour_flux")
NORTHWARD_NAMES = ("ivt_v", "viwvn", "p72.162", "vertical_integral_of_northward_water_vapour_flux")


# ----------------------------------------------------------------------
# IVT input
# ----------------------------------------------------------------------
def standardize_ivt(da: xr.DataArray) -> xr.DataArray:
    """Return the IVT array with dimensions named (time, lat, lon), in that order.

    ERA5 files differ between download vintages: coordinates may be called
    latitude/longitude or lat/lon, time may be called valid_time, and older
    downloads that mix ERA5 with ERA5T carry an extra `expver` dimension in
    which only one value is present at each time. Normalizing all of that here,
    once, keeps those quirks out of the detection code.
    """
    rename = {}
    for old, new in [("latitude", "lat"), ("longitude", "lon"), ("valid_time", "time")]:
        if old in da.dims:
            rename[old] = new
    da = da.rename(rename)

    if "expver" in da.dims:
        # Collapse ERA5 / ERA5T: at any time only one expver holds data.
        log.info("Collapsing the 'expver' dimension (mixed ERA5 / ERA5T file)")
        da = da.max("expver", skipna=True)

    missing = {"time", "lat", "lon"} - set(da.dims)
    if missing:
        raise ValueError(f"IVT array is missing dimension(s) {sorted(missing)}; "
                         f"found {da.dims}. Expected time, lat/latitude and lon/longitude.")
    return da.transpose("time", "lat", "lon")


def _first(ds: xr.Dataset, names) -> str | None:
    for n in names:
        if n in ds.data_vars:
            return n
    return None


def open_ivt_dataset(path: str) -> xr.Dataset:
    """Open one NetCDF file of IVT as a Dataset with `ivt` and, if available,
    `ivt_u` and `ivt_v`, all with dimensions (time, lat, lon).

    - magnitude and components stored: all three are returned;
    - only the components: the magnitude is computed from them;
    - only a magnitude, or a single unnamed 3-D variable: `ivt` alone;
    - a single component without the other: error (it is not the magnitude).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"IVT file not found: {path}")
    ds = xr.open_dataset(path)
    u, v, m = _first(ds, EASTWARD_NAMES), _first(ds, NORTHWARD_NAMES), _first(ds, MAGNITUDE_NAMES)
    if (u is None) != (v is None):
        one = u or v
        raise ValueError(f"{path} holds only one IVT component ('{one}'); AR-DATT needs the "
                         f"magnitude, or both components")
    out = {}
    if u is not None:
        out["ivt_u"] = standardize_ivt(ds[u])
        out["ivt_v"] = standardize_ivt(ds[v])
    if m is not None:
        out["ivt"] = standardize_ivt(ds[m])
    elif u is not None:
        out["ivt"] = np.hypot(out["ivt_u"], out["ivt_v"]).rename("ivt")
    else:
        names = [n for n in ds.data_vars if ds[n].ndim >= 3]
        if not names:
            raise ValueError(f"No 3-D variable found in {path}")
        if len(names) > 1:
            raise ValueError(f"{path} holds several 3-D variables {names} and none is a "
                             f"recognised IVT name ({', '.join(MAGNITUDE_NAMES)})")
        out["ivt"] = standardize_ivt(ds[names[0]])
    result = xr.Dataset(out)
    result.set_close(ds.close)
    return result


def open_ivt_file(path: str) -> xr.DataArray:
    """Open one NetCDF file of IVT and return the magnitude (v2.0 interface)."""
    return open_ivt_dataset(path)["ivt"]


def iter_ivt_files(dates: pd.DatetimeIndex, pattern: str):
    """Yield (file path, dates requested from it), one entry per calendar month.

    `pattern` is an strftime template such as '.../ivt_%Y_%m.nc'. Grouping the
    requested dates by month means each file is opened once, however many time
    steps are taken from it. A pattern with no date codes simply yields that
    single file with all the dates.
    """
    if pattern == pd.Timestamp(dates[0]).strftime(pattern):   # no %Y/%m codes
        yield pattern, dates
        return
    months = dates.to_period("M")
    for month in months.unique():
        month_dates = dates[months == month]
        yield month_dates[0].strftime(pattern), month_dates


# ----------------------------------------------------------------------
# Coastline input
# ----------------------------------------------------------------------
def load_land_geometry(path: str):
    """Union of all shapefile features as one valid shapely geometry in lon/lat.

    All features are used (not just the first), self-intersections are repaired
    with `make_valid`, and the geometry is reprojected to EPSG:4326 if the file
    declares a different CRS, because the detection grid is in degrees.
    """
    import fiona
    import pyproj
    import shapely
    from shapely.geometry import shape
    from shapely.ops import transform as shapely_transform

    if not os.path.exists(path):
        raise FileNotFoundError(f"Shapefile not found: {path}")
    with fiona.open(path, "r") as src:
        geoms = [shape(feature["geometry"]) for feature in src]
        crs = pyproj.CRS.from_user_input(src.crs_wkt) if src.crs_wkt else None
    if not geoms:
        raise ValueError(f"Shapefile has no features: {path}")

    geom = shapely.make_valid(shapely.union_all(geoms))
    if crs is None:
        log.warning("Shapefile has no CRS; assuming lon/lat WGS84")
    elif not crs.equals(pyproj.CRS.from_epsg(4326), ignore_axis_order=True):
        log.info("Reprojecting shapefile from %s to EPSG:4326", crs.name)
        to_geo = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        geom = shapely_transform(to_geo.transform, geom)
    return geom


def match_lon_convention(geom, lon: np.ndarray):
    """Shift a lon/lat geometry to 0-360 when the IVT grid uses that convention.

    Without this the land polygon and the grid would not overlap and every
    object would be reported as not making landfall.
    """
    from shapely.affinity import translate

    if np.max(lon) > 180 and geom.bounds[0] < 0:
        log.info("Grid uses 0-360 longitudes; shifting the land geometry by +360")
        return translate(geom, xoff=360)
    return geom


# ----------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------
def write_table(df: pd.DataFrame, path: str, metadata: dict) -> str:
    """Write one result table as a CSV preceded by '# key: value' metadata.

    Read back with pd.read_csv(path, comment='#'). The metadata records the
    full configuration of the run, which is what makes two runs comparable.
    """
    from ar_datt_core import write_csv_with_metadata

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_csv_with_metadata(df, path, **metadata)
    log.info("Wrote %s (%d rows)", path, len(df))
    return path
