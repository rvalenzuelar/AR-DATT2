#!/usr/bin/env python
"""
    AR-DATT post-processing 2 -- spatial analysis

    Where the ARs were, where they went, and where they hit the coast:
    centroid trajectories, an ellipse-footprint frequency map, a centroid
    density map, the distribution of propagation directions and axis
    orientations, and the latitudes of landfall.

    Usage
    -----
        python postprocess_spatial.py output_Chile/run_..._objects.csv
        python postprocess_spatial.py out/run_..._objects.csv --resolution 0.5
        python postprocess_spatial.py out/run_..._objects.csv --all-objects

    Writes into --output-dir (default: beside the input table)
        <stem>_trajectories.png     map of centroid tracks, genesis and landfall
        <stem>_frequency.png        AR frequency of occurrence and centroid density
        <stem>_directions.png       propagation-direction and axis-orientation roses
        <stem>_spatial_report.txt   the printed summary
        <stem>_frequency.nc         the frequency and density fields, for reuse

    The per-track table is NOT written here: postprocess_stats.py already
    writes it as <stem>_ar_tracks.csv, including the trajectory columns, and
    two near-identical tables in one folder invite mistakes. Pass
    --write-catalogue to produce it from this script when running it alone.

    By default only detections that satisfy the AR criteria are mapped, and
    objects cut by the edge of the domain are excluded, because their centroid
    and shape belong to the visible remnant rather than to the AR.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from ar_datt_core import axial_mean_deg
from ar_datt_post import (
    add_ar_flags, analysis_grid, centroid_density, criteria_label, describe,
    frequency_map, load_objects, run_label, save_ar_catalogue, sibling_table, track_table,
)

LAND_COLOR = "#d9d0c3"


# ----------------------------------------------------------------------
def _basemap(fig_or_ax, lat, lon, coastlines=True, title=""):
    """A plain equirectangular map covering the analysis grid."""
    import ultraplot as pplt

    fig = pplt.figure(figsize=(7.2, 6.4))
    ax = fig.subplots(proj="eqc")[0]
    ax.format(suptitle=title, coast=coastlines, latlines=10, lonlines=15, labels=True,
              lonlim=(float(lon.min()), float(lon.max())),
              latlim=(float(lat.min()), float(lat.max())))
    return fig, ax


def plot_trajectories(df, tracks, lat, lon, args, path, subtitle="", left_domain=frozenset()):
    """Centroid path of every track, with its start, end and landfall points.

    Each track is drawn as a line through its centroids, coloured by the peak
    IVT it reached, so the busiest corridors and the strongest events are
    visible at once. Open circles mark where a track was first detected, arrows
    where it was last seen, and squares the time steps in which it was over
    land.

    Tracks that the run recorded as leaving the domain (from the lineage table)
    end with a cross instead of an arrow: their path stops because the AR left
    the analysis area, not because the AR ended.
    """
    import matplotlib as mpl
    import ultraplot as pplt

    fig, ax = _basemap(None, lat, lon, args.coastlines,
                       f"AR centroid trajectories{subtitle}")
    ax.format(suptitlesize=9.5)
    vmin, vmax = np.nanpercentile(tracks["ivt_max"], [5, 95]) if len(tracks) else (0, 1)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=max(vmax, vmin + 1))
    cmap = mpl.colormaps["plasma"]

    for tid, g in df.groupby("track_id"):
        g = g.sort_values("time")
        colour = cmap(norm(g["ivt_max"].max()))
        # Break the line if it would wrap across the map edge.
        x = g["centroid_lon"].to_numpy(dtype=float)
        y = g["centroid_lat"].to_numpy(dtype=float)
        x = np.where(np.abs(np.diff(x, prepend=x[0])) > 180, np.nan, x)
        ax.plot(x, y, color=colour, lw=1.6, alpha=0.9, zorder=3)
        ax.plot(x[0], y[0], marker="o", ms=5.5, mfc="none", mec=colour, mew=1.4,
                ls="none", zorder=4)
        end_marker = "X" if tid in left_domain else ">"
        ax.plot(x[-1], y[-1], marker=end_marker, ms=6.0 if end_marker == "X" else 5.5,
                color=colour, ls="none", zorder=4)
        if "landfall" in g:
            lf = g[g["landfall"].astype(bool)]
            if len(lf):
                ax.plot(lf["centroid_lon"], lf["centroid_lat"], marker="s", ms=4.2,
                        color=colour, mec="k", mew=0.4, ls="none", zorder=5)
        if args.label_tracks:
            ax.text(x[0], y[0], f" {tid}", fontsize=6, color="k", zorder=6)

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label="peak IVT of the track (kg m$^{-1}$ s$^{-1}$)",
                 shrink=0.7, loc="b")
    # Proxy handles: a real legend instead of unicode symbols, which are
    # missing from many of the fonts used for figures.
    handles = [mpl.lines.Line2D([], [], marker="o", mfc="none", mec="0.3", ls="none",
                                ms=5.5, label="first detection"),
               mpl.lines.Line2D([], [], marker=">", color="0.3", ls="none",
                                ms=5.5, label="last detection"),
               mpl.lines.Line2D([], [], marker="s", color="0.3", mec="k", ls="none",
                                ms=4.2, label="over land")]
    if left_domain:
        handles.insert(2, mpl.lines.Line2D([], [], marker="X", color="0.3", ls="none",
                                           ms=6.0, label="left the domain"))
    ax.legend(handles=handles, loc="lower left", ncols=1, fontsize=7, frameon=True)
    fig.savefig(path, dpi=args.dpi)
    pplt.close(fig)
    return path


def plot_frequency(freq, density, lat, lon, dlat, dlon, args, path, subtitle=""):
    """Two maps: AR frequency of occurrence, and where the centroids sit.

    The frequency field is the fraction of analysed time steps in which an AR's
    equivalent ellipse covered each point, which is the standard way of showing
    an AR corridor. The centroid density is coarser but complementary: it shows
    where the middles of the objects concentrate, without the smoothing that
    the ellipse footprint introduces.
    """
    import ultraplot as pplt

    fig = pplt.figure(figsize=(12, 5.4))
    axs = fig.subplots(ncols=2, proj="eqc")
    for ax in axs:
        ax.format(coast=args.coastlines, latlines=10, lonlines=15, labels=True,
                  lonlim=(float(lon.min()), float(lon.max())),
                  latlim=(float(lat.min()), float(lat.max())))
    fig.format(suptitle=f"AR frequency of occurrence and centroid density{subtitle}",
               suptitlesize=10)

    m = axs[0].pcolormesh(lon, lat, 100 * freq, cmap="YlOrRd", levels=11)
    axs[0].colorbar(m, loc="b", label="% of time steps with an AR present")
    axs[0].format(title="Ellipse footprint frequency")

    d = np.where(density > 0, density, np.nan)
    dmax = int(np.nanmax(d)) if np.isfinite(d).any() else 1
    # Counts are integers and often small, so use one level per count rather
    # than a continuous scale (which degenerates when every cell holds one).
    # Trim the pale end of the colormap so that a single centroid is visible.
    m2 = axs[1].pcolormesh(dlon, dlat, d, cmap=pplt.Colormap("Blues", left=0.35),
                           levels=np.arange(0.5, max(dmax, 2) + 1.0, 1.0))
    axs[1].colorbar(m2, loc="b", ticks=np.arange(1, max(dmax, 2) + 1),
                    label=f"centroids per {args.density_resolution:g}° cell")
    axs[1].format(title="Centroid density")

    fig.savefig(path, dpi=args.dpi)
    pplt.close(fig)
    return path


def plot_directions(df, tracks, args, path, subtitle=""):
    """Roses of AR propagation direction, axis orientation, and landfall latitude.

    The propagation rose is directed over the full circle (an AR moving east
    appears at 90 deg). The orientation rose is axial: the AR axis has no head,
    so each detection is plotted in both opposite sectors and the figure is
    symmetric by construction. Both use the meteorological convention, with
    north at the top and angles increasing clockwise.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13.5, 4.6))
    fig.suptitle(f"AR propagation, orientation and landfall{subtitle}", fontsize=10)

    def rose(ax, angles, weights, title, axial=False, colour="#1f4e79"):
        angles = pd.to_numeric(angles, errors="coerce").dropna().to_numpy()
        if axial:
            angles = np.r_[angles % 360, (angles + 180) % 360]
            weights = None if weights is None else np.r_[weights, weights]
        bins = np.arange(0, 361, 22.5)
        counts, _ = np.histogram(angles, bins=bins, weights=weights)
        theta = np.deg2rad(bins[:-1] + 11.25)
        ax.bar(theta, counts, width=np.deg2rad(22.5), color=colour,
               edgecolor="white", lw=0.6, align="center")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)                      # clockwise = meteorological
        ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)))
        ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW"], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=10, pad=14)

    ax1 = fig.add_subplot(131, projection="polar")
    rose(ax1, tracks["travel_azimuth_deg"], None, "Direction of travel (per track)")

    ax2 = fig.add_subplot(132, projection="polar")
    rose(ax2, df["orientation_deg"], None, "AR axis orientation (per detection)",
         axial=True, colour="#2a7f62")

    ax3 = fig.add_subplot(133)
    if "landfall" in df and df["landfall"].any():
        lf = df[df["landfall"].astype(bool)]
        lat_mid = (lf["ldf_lat_min"] + lf["ldf_lat_max"]) / 2
        bins = np.arange(np.floor(lat_mid.min()) - 1, np.ceil(lat_mid.max()) + 2, args.landfall_bin)
        ax3.hist(lat_mid, bins=bins, orientation="horizontal", color="#8a4420")
        ax3.set_xlabel("AR detections over land", fontsize=9)
        ax3.set_ylabel("latitude (deg)", fontsize=9)
    else:
        ax3.text(0.5, 0.5, "no landfall in this run", ha="center", va="center",
                 transform=ax3.transAxes)
    ax3.set_title("Landfall latitude", fontsize=10)
    ax3.tick_params(labelsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", help="AR-DATT *_objects.csv table")
    p.add_argument("--min-length-km", type=float, default=2000.0)
    p.add_argument("--min-aspect-ratio", type=float, default=2.0)
    p.add_argument("--min-ar-steps", type=int, default=1,
                   help="time steps a track must satisfy the criteria to count as an AR")
    p.add_argument("--all-objects", action="store_true",
                   help="map every detected object, not only those meeting the AR criteria")
    p.add_argument("--include-truncated", action="store_true",
                   help="keep objects cut by the domain edge (excluded by default)")
    p.add_argument("--resolution", type=float, default=1.0,
                   help="grid spacing of the frequency map, in degrees")
    p.add_argument("--density-resolution", type=float, default=None,
                   help="grid spacing of the centroid-density map, in degrees "
                        "(default: 2x --resolution, since centroids are sparse)")
    p.add_argument("--landfall-bin", type=float, default=1.0,
                   help="latitude bin width of the landfall histogram, in degrees")
    p.add_argument("--coastlines", action="store_true", default=True)
    p.add_argument("--no-coastlines", dest="coastlines", action="store_false")
    p.add_argument("--label-tracks", action="store_true", help="write the track id on the map")
    p.add_argument("--write-catalogue", action="store_true",
                   help="also write the per-track AR catalogue (<stem>_ar_tracks.csv); "
                        "postprocess_stats.py writes the same file, so this is only "
                        "needed when running this script on its own")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--png-dir", default="png",
                   help="folder for the figures; relative paths are taken inside "
                        "--output-dir. Use '.' to write them beside the tables")
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args(argv)

    if not os.path.exists(args.objects):
        print(f"Table not found: {args.objects}", file=sys.stderr)
        return 2

    df, meta, dropped = load_objects(args.objects, exclude_truncated=not args.include_truncated)
    if df.empty:
        print("The table holds no usable detections.", file=sys.stderr)
        return 1
    df = add_ar_flags(df, args.min_length_km, args.min_aspect_ratio)
    n_steps_total = df["time"].nunique()
    # Kept unfiltered for the catalogue: the maps show AR detections only, but
    # the per-track table must describe every track (AR or not) exactly as
    # postprocess_stats.py does, so that both scripts write the same file.
    df_all = df.copy()
    if not args.all_objects:
        df = df[df["is_ar"]].copy()
        if df.empty:
            print("No detection satisfies the AR criteria; try --all-objects "
                  "or looser criteria.", file=sys.stderr)
            return 1
    tracks = track_table(df, min_ar_steps=1)

    if args.density_resolution is None:
        args.density_resolution = 2 * args.resolution
    # The lineage table records how each track ended; a track that left the
    # domain is drawn differently, because its path stops for a reason that has
    # nothing to do with the AR itself.
    lineage, _ = sibling_table(args.objects, "lineage")
    left_domain = set()
    if lineage is not None and "end_reason" in lineage:
        left_domain = set(lineage.loc[lineage["end_reason"].astype(str)
                                      .str.startswith("left the domain"), "track_id"])

    lat, lon = analysis_grid(df, resolution=args.resolution)
    freq = frequency_map(df, lat, lon, n_times=n_steps_total)
    dlat, dlon = analysis_grid(df, resolution=args.density_resolution)
    density = centroid_density(df, dlat, dlon)

    # Stated on every figure: what the detection used, and what promoted an
    # object to an AR here in the analysis.
    criteria = criteria_label(args.min_length_km, args.min_aspect_ratio,
                              args.min_ar_steps,
                              exclude_truncated=not args.include_truncated,
                              all_objects=args.all_objects)
    subtitle = f"\ndetection: {run_label(meta, multiline=True)}\n{criteria}"

    out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.objects))
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(args.objects).replace("_objects.csv", "")
    stem = os.path.join(out_dir, name)
    # Figures live in their own folder so that they do not bury the tables.
    fig_dir = args.png_dir if os.path.isabs(args.png_dir) else os.path.join(out_dir, args.png_dir)
    os.makedirs(fig_dir, exist_ok=True)
    fig_stem = os.path.join(fig_dir, name)

    # ---------------------------------------------------------------- report
    lines: list[str] = []

    def say(text=""):
        """Print a line and keep it for the saved report."""
        lines.append(text)
        print(text)

    say("=" * 78)
    say("AR-DATT — spatial analysis")
    say("=" * 78)
    say(f"table             : {os.path.abspath(args.objects)}")
    say(f"detection         : {run_label(meta)}")
    say(f"promoted to AR by : {criteria}")
    say(f"detections mapped : {len(df)} in {len(tracks)} track(s)")
    if dropped:
        say(f"excluded          : {dropped} detection(s) cut by the domain edge")
    say(f"grid              : {len(lat)}x{len(lon)} at {args.resolution:g}°")
    if lineage is not None:
        say(f"lineage table     : read ({len(left_domain)} track(s) left the domain)")
    say("")
    say(f"track displacement (km)  {describe(tracks['displacement_analysed_km'], 'km')}")
    say(f"track mean speed (km/h)  {describe(tracks['mean_speed_analysed_km_h'], 'km/h')}")
    say(f"start longitude (deg)    {describe(tracks['lon_start'], 'deg')}")
    say(f"end longitude (deg)      {describe(tracks['lon_end'], 'deg')}")
    say(f"latitude drift (deg)     {describe(tracks['lat_end'] - tracks['lat_start'], 'deg')}")

    azim = tracks["travel_azimuth_deg"].dropna()
    if len(azim):
        rad = np.deg2rad(azim)
        mean_dir = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
        # Circular concentration: 1 = all tracks in the same direction, 0 = isotropic.
        conc = np.hypot(np.sin(rad).mean(), np.cos(rad).mean())
        say("")
        say(f"mean direction of travel : {mean_dir:.0f}° "
            f"(clockwise from north; concentration {conc:.2f})")
    say(f"mean AR axis orientation : {axial_mean_deg(df['orientation_deg']):.0f}° (axial)")

    peak = np.unravel_index(np.argmax(freq), freq.shape)
    say("")
    say(f"most frequently covered point: {lat[peak[0]]:.1f}°, {lon[peak[1]]:.1f}° "
        f"— an AR was present there in {100 * freq[peak]:.1f}% of the {n_steps_total} steps")
    if "landfall" in df and df["landfall"].any():
        lf = df[df["landfall"].astype(bool)]
        mid = (lf["ldf_lat_min"] + lf["ldf_lat_max"]) / 2
        say(f"landfall latitude        {describe(mid, 'deg')}")
        band = pd.cut(mid, bins=np.arange(np.floor(mid.min()), np.ceil(mid.max()) + 5, 5))
        counts = band.value_counts().sort_index()
        say("")
        say("landfalling AR detections by 5° latitude band:")
        for interval, n in counts.items():
            say(f"   {interval}  {n:4d}  {'#' * int(30 * n / max(counts.max(), 1))}")

    # --------------------------------------------------------------- outputs
    written = [plot_trajectories(df, tracks, lat, lon, args,
                                 f"{fig_stem}_trajectories.png", subtitle, left_domain),
               plot_frequency(freq, density, lat, lon, dlat, dlon, args,
                              f"{fig_stem}_frequency.png", subtitle),
               plot_directions(df, tracks, args, f"{fig_stem}_directions.png", subtitle)]

    if args.write_catalogue:
        run_stats, _ = sibling_table(args.objects, "stats")
        written.append(save_ar_catalogue(
            track_table(df_all, min_ar_steps=args.min_ar_steps),
            f"{stem}_ar_tracks.csv", args.objects, criteria,
            lineage=lineage, run_stats=run_stats,
            extra={"detection.ivt_threshold": meta.get("detection.ivt_threshold", "?"),
                   "truncated_detections_dropped": dropped,
                   "grid_resolution_deg": args.resolution}))

    with open(f"{stem}_spatial_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    written.append(f"{stem}_spatial_report.txt")

    try:
        import xarray as xr

        ds = xr.Dataset(
            {"ar_frequency": (("lat", "lon"), freq),
             "centroid_count": (("lat_coarse", "lon_coarse"), density)},
            coords={"lat": lat, "lon": lon, "lat_coarse": dlat, "lon_coarse": dlon},
            attrs={"description": "AR-DATT spatial analysis",
                   "n_time_steps": n_steps_total,
                   "ar_criteria": criteria,
                   **{k: str(v) for k, v in meta.items()}})
        ds["ar_frequency"].attrs["units"] = "fraction of time steps"
        ds.to_netcdf(f"{stem}_frequency.nc")
        written.append(f"{stem}_frequency.nc")
    except Exception as err:                                  # optional output
        print(f"(NetCDF field not written: {err})")

    print("\nWritten:")
    for path in written:
        print(f"   {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
