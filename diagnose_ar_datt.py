#!/usr/bin/env python
"""
    AR-DATT -- stage-by-stage diagnostic

    Runs every stage of an experiment ONCE, for a single time step, printing
    the elapsed time and peak memory of each. Use it when a run is slow, seems
    frozen, or gives unexpected results: it reads the SAME configuration file
    as run_ardatt.py, so what it reports is what your run does.

    If a stage takes longer than --watchdog seconds, the Python stack of the
    running code is printed every --watchdog seconds, so a freeze shows the
    exact line it is stuck on.

    Usage:
        python diagnose_ar_datt.py config_chile.yml
        python diagnose_ar_datt.py config_chile.yml --time "2023-06-22 12:00"
        python diagnose_ar_datt.py config_chile.yml --watchdog 60 --no-plot
"""
import argparse
import faulthandler
import logging
import os
import resource
import sys
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
import shapely
import xarray as xr

from ar_datt_core import Detector, Tracker, land_fraction_on_grid
from ar_datt_io import iter_ivt_files, load_land_geometry, match_lon_convention, standardize_ivt
from ar_datt_plot import draw_detected
from ar_datt_run import load_config


def peak_memory_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6   # bytes on macOS, kB on Linux


@contextmanager
def stage(name: str, watchdog: int):
    print(f"\n=== {name} ===", flush=True)
    faulthandler.dump_traceback_later(watchdog, repeat=True, file=sys.stderr)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()
        print(f"--- {name}: {time.perf_counter() - t0:.2f} s, peak memory {peak_memory_gb():.2f} GB",
              flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", nargs="?", default="config.yml", help="YAML configuration file")
    p.add_argument("--set", dest="overrides", action="append", metavar="section.key=value")
    p.add_argument("--time", default=None, help="time step to test (default: the first one)")
    p.add_argument("--n-steps", type=int, default=3, help="steps used for the loop timing")
    p.add_argument("--watchdog", type=int, default=30, help="seconds before printing stack traces")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        cfg = load_config(args.config, args.overrides)
    except (FileNotFoundError, ValueError) as err:
        print(f"\nConfiguration error:\n{err}\n", file=sys.stderr)
        return 2

    t = pd.Timestamp(args.time) if args.time else cfg.dates[0]
    ncfile = next(iter(iter_ivt_files(pd.DatetimeIndex([t]), cfg.ivt_file)))[0]
    print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | shapely "
          f"{shapely.__version__} | GEOS {shapely.geos_version_string} | xarray {xr.__version__}")
    print(f"config: {os.path.abspath(args.config)}")

    # ------------------------------------------------------------------
    land = None
    if cfg.shapefile:
        with stage("1. Shapefile: read", args.watchdog):
            import fiona
            from shapely.geometry import shape

            print("file:", os.path.abspath(cfg.shapefile))
            with fiona.open(cfg.shapefile) as src:
                print("features:", len(src), "| CRS:", (src.crs_wkt or "none")[:70])
                geoms = [shape(f["geometry"]) for f in src]
            n_vertices = int(shapely.get_num_coordinates(geoms).sum())
            print(f"polygon parts: {sum(len(getattr(g, 'geoms', [g])) for g in geoms)} | "
                  f"vertices: {n_vertices:,}")
            if n_vertices > 100_000:
                print(f"!! {n_vertices:,} vertices: union/make_valid on this geometry takes a while")

        with stage("2. Shapefile: union_all + make_valid", args.watchdog):
            land = load_land_geometry(cfg.shapefile)
            print("bounds (lon/lat):", np.round(land.bounds, 3), "| valid:", land.is_valid)

    # ------------------------------------------------------------------
    with stage("3. NetCDF: open and inspect", args.watchdog):
        print("file:", ncfile)
        raw = xr.open_dataarray(ncfile)
        print(raw)
        gb = raw.size * raw.dtype.itemsize / 1e9
        print(f"full array in memory: {gb:.2f} GB")
        enc = raw.encoding
        print("encoding: chunksizes", enc.get("chunksizes"), "| zlib", enc.get("zlib"),
              "| dtype on disk", enc.get("dtype"))
        if "expver" in raw.dims:
            print(f"!! 'expver' present: standardizing loads the whole file ({gb:.2f} GB)")

    with stage("4. NetCDF: standardize (names, order, expver)", args.watchdog):
        ivt_3d = standardize_ivt(raw)
        lat, lon = ivt_3d["lat"].values, ivt_3d["lon"].values
        times = pd.DatetimeIndex(ivt_3d["time"].values)
        print(f"grid {len(lat)}x{len(lon)} | lat {lat[0]}..{lat[-1]} | lon {lon[0]}..{lon[-1]} | "
              f"{len(times)} steps {times[0]} .. {times[-1]}")
        if t not in times:
            print(f"!! {t} is not in this file; using the first available step {times[0]}")
            t = times[0]
        if land is not None:
            land = match_lon_convention(land, lon)
            lb = land.bounds
            if lb[2] < lon.min() or lb[0] > lon.max() or lb[3] < lat.min() or lb[1] > lat.max():
                print("!! the shapefile does not overlap the IVT grid "
                      "(longitude convention or CRS?)")

    with stage("5. NetCDF: read one time step", args.watchdog):
        ivt = ivt_3d.sel(time=t).values
        print(f"min {np.nanmin(ivt):.1f} | max {np.nanmax(ivt):.1f} | "
              f"NaNs {int(np.isnan(ivt).sum())}")

    # ------------------------------------------------------------------
    land_mask = None
    if land is not None:
        with stage("6. Land mask on the IVT grid", args.watchdog):
            frac = land_fraction_on_grid(land, lat, lon, n_sub=cfg.land_subsamples)
            land_mask = frac > 0 if cfg.land_min_fraction <= 0 else frac >= cfg.land_min_fraction
            print(f"land cells: fraction>0: {int((frac > 0).sum())} | "
                  f"fraction>=0.5: {int((frac >= 0.5).sum())} | "
                  f"used (min_fraction={cfg.land_min_fraction}): {int(land_mask.sum())}")

    with stage("7. Detection: one time step", args.watchdog):
        detector = Detector(lat, lon, cfg.detection, land_mask=land_mask)
        print("longitude grid periodic (dateline handled):", detector.lon_periodic)
        if cfg.domain_filter == "auto" and land is not None and not detector.lon_periodic:
            cfg.detection.centroid_lon_max = float(land.bounds[2])
            print(f"domain filter: centroids kept west of {cfg.detection.centroid_lon_max:.2f} deg")
        dets, labels = detector.run(ivt, time=t)
        print(f"labelled regions: {labels.max()} | kept objects: {len(dets)} | "
              f"landfalling: {sum(d.landfall for d in dets)}")
        for d in dets[:5]:
            print(f"   area {d.area_km2:>10,.0f} km2 | length {d.length_km:>6.0f} km | "
                  f"aspect {d.aspect_ratio:4.1f} | azim {d.orientation_deg:5.1f} | "
                  f"centroid ({d.centroid_lon:.1f}, {d.centroid_lat:.1f})")

    with stage(f"8. Loop: read + detect + track, {args.n_steps} steps", args.watchdog):
        tracker = Tracker(cfg.tracking)
        for tt in times[times >= t][: args.n_steps]:
            t0 = time.perf_counter(); f = ivt_3d.sel(time=tt).values
            t1 = time.perf_counter(); d, _ = detector.run(f, time=tt)
            t2 = time.perf_counter(); tracker.update(d)
            t3 = time.perf_counter()
            print(f"{tt}: read {t1-t0:.2f} s | detect {t2-t1:.2f} s | "
                  f"track {t3-t2:.3f} s | objects {len(d)}")

    if not args.no_plot and cfg.plot.make_plots:
        with stage("9. Plot one time step (coastlines download on first use)", args.watchdog):
            from ar_datt_run import png_dir

            out = os.path.join(png_dir(cfg), "diagnose")
            path = draw_detected(t, lat, lon, labels, dets,
                                 {d.label: i for i, d in enumerate(dets)},
                                 land_mask, cfg.detection, cfg.plot, out)
            print("saved:", path)

    print("\nDiagnostic finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
