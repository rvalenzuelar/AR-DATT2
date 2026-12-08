#!/usr/bin/env python
"""
    IVT percentile thresholds for AR-DATT (Viale et al. 2018)
    =========================================================

    For every calendar month and grid cell, the q-th percentile of IVT over all
    time steps that fall in a window of months centred on it (target month
    +/- W) and in a range of years. Viale et al. (2018, J. Hydrometeor.) used
    q = 85 and W = 2 (a 5-month window), from 6-hourly CFSR over 2001-2016,
    with no fixed lower limit. The window wraps around the year: the field for
    January uses November-March.

    The result is the file AR-DATT reads with

        run:
          threshold_file: "./thresholds/ivt_p85_w2_1980-2025.nc"

    Method
    ------
    One pass over the monthly IVT files (ivt_YYYY_MM.nc, as written by
    era5_ivt_download.py). Each file's values are counted into a histogram per
    calendar month and grid cell, with bins of --bin-width kg m-1 s-1; the
    percentile is then read from the summed histograms of the window, with
    linear interpolation inside the bin. Memory stays around 3 GB whatever the
    length of the period (1 kg m-1 s-1 bins up to 1500, 0.25 deg, 27-60S x
    180-67W), where sorting all samples would need the whole dataset in memory
    (16 GB for 1980-2025 at 3-hourly). In a test against numpy.percentile with
    2 years of 3-hourly data, the difference was at most 1.2 kg m-1 s-1 (mean
    0.2); it shrinks as the number of samples grows, and is far below the
    uncertainty of IVT itself (~10%).

    Input files may hold the magnitude (`ivt`) or only the eastward and northward
    components (`ivt_u`, `ivt_v`), from which the magnitude is computed
    (AR-DATT v2.2 downloads with store_vars="components").

    Usage
    -----
        python ivt_percentile_climatology.py --ivt-dir /content/ivt \\
            --start-year 1980 --end-year 2025 --percentile 85 --window 2 \\
            --out thresholds/ivt_p85_w2_1980-2025.nc
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr


def open_ivt(path: str) -> xr.DataArray:
    """The IVT magnitude of one monthly file as (time, latitude, longitude)."""
    ds = xr.open_dataset(path)
    if "ivt" in ds:
        da = ds["ivt"]
    elif "ivt_u" in ds and "ivt_v" in ds:          # files written with store_vars="components"
        da = np.hypot(ds["ivt_u"], ds["ivt_v"]).rename("ivt")
    else:
        names = [n for n in ds.data_vars if ds[n].ndim == 3]
        if len(names) != 1:
            raise ValueError(f"{path}: no 'ivt' (or 'ivt_u' and 'ivt_v') variable; found {names}")
        da = ds[names[0]]
    da = da.rename({k: v for k, v in (("lat", "latitude"), ("lon", "longitude"),
                                      ("valid_time", "time")) if k in da.dims})
    return da.transpose("time", "latitude", "longitude")


def percentile_from_histogram(hist: np.ndarray, q: float, bin_width: float) -> np.ndarray:
    """q-th percentile per column of a (n_bins, n_cells) histogram.

    The percentile is located in the first bin where the cumulative count
    reaches q% of the total, and interpolated linearly inside that bin.
    """
    hist = hist.astype(np.int64)
    total = hist.sum(axis=0)
    target = q / 100.0 * total
    cum = np.cumsum(hist, axis=0)
    k = np.argmax(cum >= target[None, :], axis=0)              # bin index per cell
    cols = np.arange(hist.shape[1])
    below = np.where(k > 0, cum[np.maximum(k - 1, 0), cols], 0)
    inbin = hist[k, cols]
    frac = np.where(inbin > 0, (target - below) / np.maximum(inbin, 1), 0.0)
    return (k + np.clip(frac, 0, 1)) * bin_width, k


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ivt-dir", required=True, help="folder with the monthly IVT files")
    p.add_argument("--pattern", default="ivt_%Y_%m.nc", help="file name pattern (strftime)")
    p.add_argument("--start-year", type=int, required=True)
    p.add_argument("--end-year", type=int, required=True)
    p.add_argument("--percentile", type=float, default=85.0)
    p.add_argument("--window", type=int, default=2,
                   help="months on each side of the target month (2 = 5-month window)")
    p.add_argument("--bin-width", type=float, default=1.0, help="histogram bin, kg m-1 s-1")
    p.add_argument("--max-ivt", type=float, default=1500.0,
                   help="values above this go into the last bin (must exceed any percentile)")
    p.add_argument("--out", required=True, help="output NetCDF file")
    args = p.parse_args(argv)

    if not 0 < args.percentile < 100:
        print("--percentile must be between 0 and 100", file=sys.stderr)
        return 2
    if not 0 <= args.window <= 5:
        print("--window must be between 0 and 5", file=sys.stderr)
        return 2

    months = pd.period_range(f"{args.start_year}-01", f"{args.end_year}-12", freq="M")
    paths = [os.path.join(args.ivt_dir, m.strftime(args.pattern)) for m in months]
    missing = [os.path.basename(f) for f, m in zip(paths, months) if not os.path.exists(f)]
    if missing:
        print(f"{len(missing)} monthly file(s) missing, e.g. {missing[:5]}. A percentile "
              f"climatology with gaps would be biased; copy them first.", file=sys.stderr)
        return 1

    first = open_ivt(paths[0])
    lat, lon = first["latitude"].values, first["longitude"].values
    n_cells = lat.size * lon.size
    n_bins = int(np.ceil(args.max_ivt / args.bin_width))
    # Counts per calendar month never exceed n_years * steps per month; uint16
    # holds up to 65535, enough for e.g. 46 years of 3-hourly data (11 408).
    max_count = (args.end_year - args.start_year + 1) * 31 * 24
    dtype = np.uint16 if max_count < 65535 else np.uint32
    hist = np.zeros((12, n_bins, n_cells), dtype=dtype)
    n_steps = np.zeros(12, dtype=np.int64)
    n_clipped = 0
    cell = np.arange(n_cells, dtype=np.int64)
    print(f"Grid {lat.size} x {lon.size} | {len(paths)} monthly files | "
          f"{n_bins} bins of {args.bin_width:g} kg m-1 s-1 | histogram memory "
          f"{hist.nbytes / 1e9:.2f} GB", flush=True)

    t0 = time.time()
    for k, (path, m) in enumerate(zip(paths, months), 1):
        da = open_ivt(path)
        if da.sizes["latitude"] != lat.size or da.sizes["longitude"] != lon.size \
                or not np.allclose(da["latitude"].values, lat) \
                or not np.allclose(da["longitude"].values, lon):
            print(f"{os.path.basename(path)} is on a different grid", file=sys.stderr)
            return 1
        x = da.values.reshape(da.sizes["time"], n_cells)
        da.close()
        valid = np.isfinite(x)
        b = np.floor(np.where(valid, x, 0.0) / args.bin_width).astype(np.int64)
        n_clipped += int((b >= n_bins).sum())
        np.clip(b, 0, n_bins - 1, out=b)
        idx = (b * n_cells + cell[None, :])[valid]
        counts = np.bincount(idx, minlength=n_bins * n_cells).reshape(n_bins, n_cells)
        hist[m.month - 1] += counts.astype(dtype)
        n_steps[m.month - 1] += x.shape[0]
        if k % 24 == 0 or k == len(paths):
            el = time.time() - t0
            print(f"  {m}  [{k}/{len(paths)}]  {el / 60:.1f} min elapsed, "
                  f"~{el / k * (len(paths) - k) / 60:.1f} min left", flush=True)

    field = np.empty((12, lat.size, lon.size), dtype=np.float32)
    n_window = np.zeros(12, dtype=np.int64)
    top_bin_cells = 0
    for target in range(12):
        win = [(target + d) % 12 for d in range(-args.window, args.window + 1)]
        h = hist[win].sum(axis=0, dtype=np.uint32)
        value, kbin = percentile_from_histogram(h, args.percentile, args.bin_width)
        top_bin_cells += int((kbin == n_bins - 1).sum())
        field[target] = value.reshape(lat.size, lon.size)
        n_window[target] = n_steps[win].sum()
    if top_bin_cells:
        print(f"WARNING: in {top_bin_cells} cell-months the percentile fell in the last "
              f"bin; increase --max-ivt", file=sys.stderr)

    q, w = args.percentile, args.window
    ds = xr.Dataset(
        {"ivt_threshold": (("month", "latitude", "longitude"), field,
                           {"units": "kg m-1 s-1",
                            "long_name": f"{q:g}th percentile of IVT, {2 * w + 1}-month window",
                            "description": (f"p{q:g} of all time steps in the target month "
                                            f"+/- {w} months, {args.start_year}-{args.end_year}")}),
         "n_samples": (("month",), n_window,
                       {"long_name": "time steps per grid cell used for each month's percentile"})},
        coords={"month": np.arange(1, 13), "latitude": lat, "longitude": lon},
        attrs={"title": "IVT percentile thresholds for AR-DATT",
               "method": ("Viale et al. (2018, J. Hydrometeor., 19, 1671-1687): monthly "
                          "percentile at each grid cell over a window of months, no floor"),
               "percentile": q, "window_months_each_side": w,
               "base_period": f"{args.start_year}-{args.end_year}",
               "bin_width_kg_m-1_s-1": args.bin_width,
               "values_above_max_ivt": n_clipped,
               "source_files": os.path.join(os.path.abspath(args.ivt_dir), args.pattern),
               "history": f"created {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC "
                          f"by ivt_percentile_climatology.py"})
    ds.latitude.attrs = {"units": "degrees_north", "standard_name": "latitude"}
    ds.longitude.attrs = {"units": "degrees_east", "standard_name": "longitude"}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ds.to_netcdf(args.out, encoding={"ivt_threshold": {"zlib": True, "complevel": 4}})

    print(f"\nWrote {args.out}")
    print(f"p{q:g}, window +/-{w} months, {args.start_year}-{args.end_year}, "
          f"{n_window.min()}-{n_window.max()} time steps per cell and month")
    for target in (0, 3, 6, 9):
        f = field[target]
        print(f"  month {target + 1:2d}: min {f.min():6.0f}  median {np.median(f):6.0f}  "
              f"max {f.max():6.0f} kg m-1 s-1")
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
