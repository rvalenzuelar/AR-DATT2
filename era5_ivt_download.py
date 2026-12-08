"""
ERA5 IVT downloader for AR-DATT (Google Colab, unattended, resumable)
=====================================================================

Reads the ERA5 vertical integrals of eastward and northward water-vapour flux
from Google's public ARCO-ERA5 store, computes the IVT magnitude

    ivt = sqrt(viwve**2 + viwvn**2)      [kg m-1 s-1]

on a regional lat/lon window, and writes ONE NetCDF FILE PER MONTH to Google
Drive, named ivt_YYYY_MM.nc. That is exactly the layout AR-DATT reads with

    run:
      ivt_file: "<OUT_DIR>/ivt_%Y_%m.nc"

Design
------
- Resumable: a month whose file already exists on Drive (and has the expected
  number of time steps) is skipped, so after a Colab disconnect you simply run
  the notebook again and it continues where it stopped.
- Safe writes: each month is written to the VM's local disk, re-opened and
  checked, then copied to Drive under a temporary name and renamed. A
  half-written file can never be mistaken for a finished one.
- Parallel reads: ARCO-ERA5 stores one GLOBAL field per hour per variable, so
  the regional window does not reduce what is downloaded; time steps are read
  in parallel threads to hide network latency.
- Compact output: IVT is packed as int16 with scale_factor 0.1 (0.1 kg m-1 s-1
  resolution, range 0-3276.7) and zlib compression. xarray unpacks it
  transparently, so AR-DATT sees float values.
- A log (download_log.csv) and a description of the dataset
  (dataset_info.json) are written next to the data, so the next notebook can
  check what it is reading.

Changes for AR-DATT v2.2
------------------------
- `store` chooses what is written: "magnitude" (variable `ivt`, as before),
  "components" (`ivt_u`, `ivt_v`: eastward and northward IVT, from which
  AR-DATT computes the magnitude) or "both". The components are needed by the
  v2.2 direction options; they double the disk use ("both" triples it).
  Components are packed like the magnitude (int16, 0.1 kg m-1 s-1, +/-3276.6).
- Python < 3.12 compatibility of two f-strings.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

# ======================================================================
# Configuration -- edit here
# ======================================================================
CONFIG = dict(
    # Period and sampling. freq: "3h", "6h", "1h", ... (taken from hourly ERA5)
    start="1980-01-01 00:00",
    end="2025-12-31 21:00",
    freq="3h",

    # Domain, in degrees (lon in -180..180). North-east corner 27S, 67W.
    lat_north=-27.0,
    lat_south=-60.0,
    lon_west=-180.0,
    lon_east=-67.0,

    # Where the monthly files go (Google Drive, mounted at /content/drive)
    out_dir="/content/drive/MyDrive/ERA5_IVT/swsa_3h_0p25",
    local_tmp="/content/ivt_tmp",      # VM disk, used before copying to Drive

    # ARCO-ERA5 analysis-ready store (hourly, 0.25 deg, one hour per chunk)
    store="gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
    var_u="vertical_integral_of_eastward_water_vapour_flux",
    var_v="vertical_integral_of_northward_water_vapour_flux",

    # Performance and robustness
    n_threads=32,          # parallel time-step reads (I/O bound; 16-48 is fine)
    max_retries=5,         # per time step, with exponential back-off
    verify_existing=True,  # re-check time-step count of files already on Drive
    test_months=None,      # e.g. 1 = process only the first missing month, then stop

    # What to write: "magnitude" (ivt), "components" (ivt_u, ivt_v; needed by the
    # AR-DATT v2.2 direction options, ~2x disk) or "both" (~3x disk)
    store_vars="magnitude",
)

# int16 packing: 0.1 kg m-1 s-1 resolution, 0 .. 3276.6 kg m-1 s-1
SCALE = 0.1
FILL = -32768
VMAX = (32767 - 1) * SCALE

log = logging.getLogger("era5_ivt")


# ======================================================================
# Helpers
# ======================================================================
def setup_logging(out_dir: str) -> None:
    """Log to the notebook output and to a file on Drive."""
    os.makedirs(out_dir, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(), logging.FileHandler(os.path.join(out_dir, "download.log"))):
        h.setFormatter(fmt)
        log.addHandler(h)


def open_store(cfg: dict) -> xr.Dataset:
    """Open ARCO-ERA5 lazily (no dask) and keep only the two IVT components."""
    t0 = time.time()
    remote = str(cfg["store"]).startswith("gs://")
    ds = xr.open_zarr(cfg["store"], chunks=None, consolidated=True,
                      storage_options=dict(token="anon") if remote else None)
    missing = [v for v in (cfg["var_u"], cfg["var_v"]) if v not in ds]
    if missing:
        cands = [v for v in ds.data_vars if "water_vapour_flux" in v]
        raise KeyError(f"Variables {missing} not in the store. Candidates: {cands}")
    log.info("Opened %s in %.0f s", cfg["store"], time.time() - t0)
    return ds


def available_period(ds: xr.Dataset) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last time with valid data (the store's time axis may run ahead)."""
    t_first = pd.Timestamp(ds.attrs.get("valid_time_start", ds.time.values[0]))
    t_last = pd.Timestamp(ds.attrs.get("valid_time_stop", ds.time.values[-1]))
    return t_first, t_last


def domain_indices(lat: np.ndarray, lon: np.ndarray, cfg: dict):
    """Row/column indices of the window and the output coordinates.

    ARCO-ERA5 uses latitude 90..-90 (descending) and longitude 0..359.75.
    The output keeps descending latitude and uses -180..180 longitude when the
    window is contiguous in that convention (true for any window west of the
    Americas that does not cross the dateline into the eastern hemisphere);
    a window crossing 180 is written in 0..360 instead, so that the longitude
    axis is always monotonic, which AR-DATT requires.
    """
    eps = 1e-6
    iy = np.where((lat <= cfg["lat_north"] + eps) & (lat >= cfg["lat_south"] - eps))[0]
    if cfg["lat_north"] <= cfg["lat_south"] or iy.size == 0:
        raise ValueError("lat_north must be north of lat_south and inside -90..90")

    w, e = cfg["lon_west"], cfg["lon_east"]
    lon180 = (lon + 180.0) % 360.0 - 180.0
    if w <= e:                                   # contiguous in -180..180
        ix = np.where((lon180 >= w - eps) & (lon180 <= e + eps))[0]
        ix = ix[np.argsort(lon180[ix])]
        lon_out = lon180[ix]
    else:                                        # crosses the dateline -> 0..360
        w360, e360 = w % 360.0, e % 360.0
        if not w360 < e360:
            raise ValueError("Window crosses both the dateline and Greenwich; not supported")
        ix = np.where((lon >= w360 - eps) & (lon <= e360 + eps))[0]
        lon_out = lon[ix]
    if ix.size == 0:
        raise ValueError("Longitude window selects no grid points")
    return iy, ix, lat[iy], lon_out


def read_step(ds, cfg, itime: int, iy, ix) -> np.ndarray:
    """Eastward and northward IVT for one time index, with retries
    (float32, shape (2, lat, lon))."""
    for attempt in range(cfg["max_retries"]):
        try:
            u = ds[cfg["var_u"]].isel(time=itime).values   # whole global chunk
            v = ds[cfg["var_v"]].isel(time=itime).values
            return np.stack([u[np.ix_(iy, ix)], v[np.ix_(iy, ix)]]).astype(np.float32)
        except Exception as err:                           # network hiccups
            wait = 2 ** attempt
            log.warning("time index %d: %s (retry %d in %d s)", itime, err, attempt + 1, wait)
            time.sleep(wait)
    raise RuntimeError(f"time index {itime}: failed after {cfg['max_retries']} attempts")


def month_times(period: pd.DatetimeIndex) -> dict:
    """Requested time steps grouped by calendar month."""
    months = period.to_period("M")
    return {m: period[months == m] for m in months.unique()}


def file_is_complete(path: str, n_expected: int) -> bool:
    if not os.path.exists(path):
        return False
    try:
        with xr.open_dataset(path) as f:
            return f.sizes.get("time", 0) == n_expected and ("ivt" in f or "ivt_u" in f)
    except Exception:
        return False


def write_month(uv: np.ndarray, times, lat, lon, path_local: str, cfg: dict) -> int:
    """Write one month as packed int16 NetCDF. `uv` has shape (time, 2, lat, lon).
    Returns the number of clipped values."""
    store = cfg.get("store_vars", "magnitude")
    if store not in ("magnitude", "components", "both"):
        raise ValueError(f"store_vars must be magnitude, components or both, not {store!r}")
    dims = ("time", "latitude", "longitude")
    coords = {"time": times, "latitude": lat, "longitude": lon}
    data, n_clip = {}, 0
    if store in ("magnitude", "both"):
        ivt = np.hypot(uv[:, 0], uv[:, 1])
        n_clip += int((ivt > VMAX).sum())
        data["ivt"] = xr.DataArray(np.minimum(ivt, VMAX), dims=dims, coords=coords, attrs={
            "units": "kg m-1 s-1", "long_name": "Integrated water vapour transport (magnitude)",
            "definition": f"sqrt({cfg['var_u']}^2 + {cfg['var_v']}^2)"})
    if store in ("components", "both"):
        for k, (name, src, long) in enumerate((("ivt_u", cfg["var_u"], "eastward"),
                                               ("ivt_v", cfg["var_v"], "northward"))):
            x = uv[:, k]
            n_clip += int((np.abs(x) > VMAX).sum())
            data[name] = xr.DataArray(np.clip(x, -VMAX, VMAX), dims=dims, coords=coords, attrs={
                "units": "kg m-1 s-1", "long_name": f"Integrated water vapour transport, {long}",
                "source_variable": src})
    ds = xr.Dataset(data)
    ds.latitude.attrs = {"units": "degrees_north", "standard_name": "latitude"}
    ds.longitude.attrs = {"units": "degrees_east", "standard_name": "longitude"}
    ds.attrs = {"source": "ERA5 via Google ARCO-ERA5 (" + cfg["store"] + ")",
                "history": f"created {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by era5_ivt_download.py",
                "sampling": cfg["freq"]}
    pack = {"dtype": "int16", "scale_factor": SCALE, "add_offset": 0.0,
            "_FillValue": FILL, "zlib": True, "complevel": 4, "shuffle": True,
            "chunksizes": (min(8, len(times)), len(lat), len(lon))}
    enc = {name: dict(pack) for name in data}
    enc["time"] = {"units": "hours since 1900-01-01 00:00:00", "calendar": "gregorian"}
    ds.to_netcdf(path_local, encoding=enc, engine="netcdf4")
    return n_clip


def append_log(out_dir: str, row: dict) -> None:
    path = os.path.join(out_dir, "download_log.csv")
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


# ======================================================================
# Main loop
# ======================================================================
def run(cfg: dict = CONFIG) -> None:
    setup_logging(cfg["out_dir"])
    os.makedirs(cfg["local_tmp"], exist_ok=True)

    ds = open_store(cfg)
    t_first, t_last = available_period(ds)
    period = pd.date_range(cfg["start"], cfg["end"], freq=cfg["freq"])
    beyond = period[(period < t_first) | (period > t_last)]
    if len(beyond):
        log.warning("%d requested steps are outside the store's valid period %s .. %s; "
                    "they are skipped (e.g. %s)", len(beyond), t_first, t_last, beyond[0])
        period = period[(period >= t_first) & (period <= t_last)]

    store_times = pd.DatetimeIndex(ds.time.values)
    iy, ix, lat_out, lon_out = domain_indices(ds.latitude.values, ds.longitude.values, cfg)
    log.info("Domain %g..%g N, %g..%g E -> %d x %d cells | %d steps (%s) | output %s",
             cfg["lat_south"], cfg["lat_north"], cfg["lon_west"], cfg["lon_east"],
             len(lat_out), len(lon_out), len(period), cfg["freq"], cfg["out_dir"])

    # Description of the dataset, for the notebooks that read it later.
    with open(os.path.join(cfg["out_dir"], "dataset_info.json"), "w") as f:
        json.dump({k: v for k, v in cfg.items() if k not in ("local_tmp", "test_months")}
                  | {"file_pattern": "ivt_%Y_%m.nc",
                     "variables": {"magnitude": ["ivt"], "components": ["ivt_u", "ivt_v"],
                                   "both": ["ivt", "ivt_u", "ivt_v"]}[cfg.get("store_vars", "magnitude")],
                     "units": "kg m-1 s-1",
                     "packing": {"dtype": "int16", "scale_factor": SCALE, "_FillValue": FILL},
                     "n_lat": int(len(lat_out)), "n_lon": int(len(lon_out)),
                     "lat_first": float(lat_out[0]), "lat_last": float(lat_out[-1]),
                     "lon_first": float(lon_out[0]), "lon_last": float(lon_out[-1]),
                     "store_valid_period": [str(t_first), str(t_last)]}, f, indent=2)

    months = month_times(period)
    todo = []
    for m, times in months.items():
        final = os.path.join(cfg["out_dir"], f"ivt_{m.year:04d}_{m.month:02d}.nc")
        done = (file_is_complete(final, len(times)) if cfg["verify_existing"]
                else os.path.exists(final))
        if not done:
            todo.append((m, times, final))
    log.info("%d of %d months already on Drive; %d to do",
             len(months) - len(todo), len(months), len(todo))
    if cfg["test_months"]:
        todo = todo[: cfg["test_months"]]
        log.info("TEST MODE: processing %d month(s) only", len(todo))

    failed, durations = [], []
    with ThreadPoolExecutor(max_workers=cfg["n_threads"]) as pool:
        for k, (m, times, final) in enumerate(todo, 1):
            t0 = time.time()
            try:
                itimes = store_times.get_indexer(times)
                if (itimes < 0).any():
                    raise RuntimeError(f"{(itimes < 0).sum()} time step(s) not in the store")
                fields = list(pool.map(lambda i: read_step(ds, cfg, int(i), iy, ix), itimes))
                uv = np.stack(fields)                       # (time, 2, lat, lon)
                ivt = np.hypot(uv[:, 0], uv[:, 1])
                n_nan = int(np.isnan(uv).sum())
                if n_nan:
                    # ERA5 IVT has no gaps: NaN means the store is not filled yet.
                    raise RuntimeError(f"{n_nan} missing values (data not yet available?)")

                local = os.path.join(cfg["local_tmp"], os.path.basename(final))
                n_clip = write_month(uv, times, lat_out, lon_out, local, cfg)
                if not file_is_complete(local, len(times)):
                    raise RuntimeError("local file failed verification")
                part = final + ".part"
                shutil.copyfile(local, part)
                os.replace(part, final)            # atomic: no half-written finals
                size_mb = os.path.getsize(local) / 1e6
                os.remove(local)

                dt = time.time() - t0
                durations.append(dt)
                eta_h = np.mean(durations[-12:]) * (len(todo) - k) / 3600
                log.info("%s  %d steps  %.1f MB  %.0f s  IVT max %.0f  clipped %d  "
                         "[%d/%d, ETA %.1f h]", m, len(times), size_mb, dt,
                         float(ivt.max()), n_clip, k, len(todo), eta_h)
                append_log(cfg["out_dir"], {"month": str(m), "status": "ok",
                                            "steps": len(times), "mb": round(size_mb, 2),
                                            "seconds": round(dt, 1),
                                            "ivt_max": round(float(ivt.max()), 1),
                                            "clipped": n_clip,
                                            "finished_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}"})
            except Exception as err:
                failed.append(str(m))
                log.error("%s FAILED: %s", m, err)
                append_log(cfg["out_dir"], {"month": str(m), "status": f"failed: {err}",
                                            "finished_utc": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}"})

    if failed:
        log.warning("%d month(s) failed: %s. Run again to retry them.", len(failed), ", ".join(failed))
    elif cfg["test_months"]:
        log.info("Test finished. Set test_months=None to run the full period.")
    else:
        log.info("All %d months are on Drive in %s", len(months), cfg["out_dir"])


if __name__ == "__main__":
    run(CONFIG)
