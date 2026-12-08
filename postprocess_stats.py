#!/usr/bin/env python
"""
    AR-DATT post-processing 1 -- statistics of the detected objects

    Answers the counting questions: how many IVT objects were detected, how
    many of them are ARs, how many ARs reached land, how long they lasted, how
    intense they were, and how sensitive those numbers are to the AR criteria.

    Usage
    -----
        python postprocess_stats.py output_Chile/run_..._objects.csv
        python postprocess_stats.py out/run_..._objects.csv --min-length-km 1500
        python postprocess_stats.py out/run_..._objects.csv --min-ar-steps 2 --no-figure

    Writes into --output-dir (default: beside the input table)
        <stem>_report.txt          the printed report
        <stem>_ar_tracks.csv       the AR catalogue: one row per track, classified
                                   under the criteria used, with how each track
                                   ended and how much of it the domain edge cut
        <stem>_sensitivity.csv     AR counts for a grid of criteria
        <stem>_stats.png           distributions and the sensitivity map

    The geometric AR criteria are applied HERE, not during detection, so they
    can be changed without re-running anything.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from ar_datt_post import (
    add_ar_flags, criteria_label, describe, load_objects, run_label, save_ar_catalogue,
    save_table, sensitivity_table, sibling_table, track_table,
)

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


# ----------------------------------------------------------------------
def build_report(df, tracks, meta, args, dropped, lineage=None, run_stats=None) -> str:
    """The whole report as text, so it can be printed and saved unchanged."""
    out = []
    add = out.append
    ar = df[df["is_ar"]]
    ar_tracks = tracks[tracks["is_ar_track"]] if "is_ar_track" in tracks else tracks.iloc[0:0]
    n_times = df["time"].nunique()

    add("=" * 78)
    add("AR-DATT — object statistics")
    add("=" * 78)
    add(f"Table          : {os.path.abspath(args.objects)}")
    for key in ("ar_datt_version", "period", "detection.ivt_threshold",
                "detection.smooth_size", "detection.min_area_km2", "shapefile"):
        if key in meta:
            add(f"{key:<15}: {meta[key]}")
    add(f"AR criteria    : length >= {args.min_length_km:g} km, "
        f"aspect ratio >= {args.min_aspect_ratio:g}, "
        f"AR for >= {args.min_ar_steps} time step(s)")
    if dropped:
        add(f"Excluded       : {dropped} detection(s) touching the domain edge "
            f"(cut objects: their shape and position are not measurable)")
    extra_tables = [n for n, t in [("lineage table", lineage), ("run summary", run_stats)]
                    if t is not None]
    add(f"Also read      : {', '.join(extra_tables) if extra_tables else 'nothing besides the objects table'}")

    # ---------------------------------------------------------------- counts
    add("\n" + "-" * 78)
    add("COUNTS")
    add("-" * 78)
    add(f"time steps with at least one object : {n_times}")
    add(f"IVT objects detected (contours)     : {len(df)}")
    add(f"  of which satisfy the AR criteria  : {len(ar)} "
        f"({100 * len(ar) / max(len(df), 1):.1f}%)")
    add(f"tracks (objects followed in time)   : {len(tracks)}")
    add(f"  of which are AR tracks            : {len(ar_tracks)} "
        f"({100 * len(ar_tracks) / max(len(tracks), 1):.1f}%)")
    if "made_landfall" in tracks:
        lf = ar_tracks[ar_tracks["made_landfall"]]
        add(f"  AR tracks reaching land           : {len(lf)} "
            f"({100 * len(lf) / max(len(ar_tracks), 1):.1f}% of AR tracks)")
        add(f"detections over land                : {int(df['landfall'].sum())} "
            f"({int(ar['landfall'].sum())} of them AR)")

    # AR time steps: how much of the period had an AR present somewhere
    ar_times = ar["time"].nunique()
    add(f"time steps with an AR present       : {ar_times} "
        f"({100 * ar_times / max(n_times, 1):.1f}% of steps with objects)")
    if "landfall" in ar:
        add(f"time steps with a landfalling AR    : {ar[ar['landfall']]['time'].nunique()}")

    # ------------------------------------------------------------- lifecycle
    add("\n" + "-" * 78)
    add("AR TRACK LIFE CYCLE")
    add("-" * 78)
    if len(ar_tracks):
        add(f"duration (h)        {describe(ar_tracks['duration_hours'], 'h')}")
        add(f"time steps          {describe(ar_tracks['n_steps'])}")
        add(f"displacement (km)   {describe(ar_tracks['displacement_analysed_km'], 'km')}")
        add(f"mean speed (km/h)   {describe(ar_tracks['mean_speed_analysed_km_h'], 'km/h')}")
        if "landfall_steps" in ar_tracks:
            lf_steps = ar_tracks.loc[ar_tracks["landfall_steps"] > 0, "landfall_steps"]
            add(f"landfall steps      {describe(lf_steps)}")
    else:
        add("no AR tracks with these criteria")

    # -------------------------------------------------------------- geometry
    add("\n" + "-" * 78)
    add("GEOMETRY AND INTENSITY, per detection")
    add("-" * 78)
    for name, col, unit in [("area", "area_km2", "km2"), ("length", "length_km", "km"),
                            ("width", "width_km", "km"), ("aspect ratio", "aspect_ratio", ""),
                            ("IVT max", "ivt_max", "kg/m/s"), ("IVT mean", "ivt_mean", "kg/m/s")]:
        add(f"AR      {name:<13}{describe(ar[col], unit)}")
    non_ar = df[~df["is_ar"]]
    if len(non_ar):
        add("")
        for name, col, unit in [("area", "area_km2", "km2"), ("length", "length_km", "km"),
                                ("aspect ratio", "aspect_ratio", ""), ("IVT max", "ivt_max", "kg/m/s")]:
            add(f"non-AR  {name:<13}{describe(non_ar[col], unit)}")

    # -------------------------------------------------------------- landfall
    if "landfall" in df and df["landfall"].any():
        add("\n" + "-" * 78)
        add("LANDFALL (AR detections over the coastline)")
        add("-" * 78)
        lf = ar[ar["landfall"]]
        if len(lf):
            add(f"IVT max at landfall {describe(lf['ldf_ivt_max'], 'kg/m/s')}")
            add(f"area over land      {describe(lf['ldf_area_km2'], 'km2')}")
            add(f"southern edge (lat) {describe(lf['ldf_lat_min'], 'deg')}")
            add(f"northern edge (lat) {describe(lf['ldf_lat_max'], 'deg')}")
            span = lf["ldf_lat_max"] - lf["ldf_lat_min"]
            add(f"latitude span       {describe(span, 'deg')}")
            # A simple intensity scale: the strongest IVT reached at the coast.
            bins = [0, 500, 750, 1000, 1250, np.inf]
            names = ["<500", "500-750", "750-1000", "1000-1250", ">1250"]
            counts = pd.cut(lf["ldf_ivt_max"], bins=bins, labels=names).value_counts().sort_index()
            add("\nlandfalling AR detections by peak coastal IVT (kg/m/s):")
            for label, n in counts.items():
                add(f"   {label:<10} {n:4d}  {'#' * int(40 * n / max(counts.max(), 1))}")
        else:
            add("no landfalling AR detections")

    # ------------------------------------------------------------------ time
    add("\n" + "-" * 78)
    add("TIME DISTRIBUTION (AR detections)")
    add("-" * 78)
    if len(ar):
        by_month = ar.groupby(ar["time"].dt.to_period("M")).size()
        for period, n in by_month.items():
            add(f"   {period}   {n:5d}  {'#' * int(40 * n / max(by_month.max(), 1))}")
        by_season = ar.groupby(ar["time"].dt.month.map(SEASONS)).size()
        add("\nby season: " + ", ".join(f"{k}={v}" for k, v in by_season.items()))

    # --------------------------------------------------------------- lineage
    if "event" in df:
        add("\n" + "-" * 78)
        add("LINEAGE")
        add("-" * 78)
        for event, n in df["event"].value_counts().items():
            add(f"   {event:<14}{n:5d}")
        add("   (split = a track born out of another; merge = two tracks joining)")

    # -------------------------------------------------- how tracks ended
    # `event` in the objects table says what happened at each time step; the
    # lineage table written by the run says how each TRACK began and ended,
    # which cannot be recovered from the detections alone.
    if lineage is not None:
        add("\n" + "-" * 78)
        add("HOW THE AR TRACKS BEGAN AND ENDED (from the run's lineage table)")
        add("-" * 78)
        ids = set(ar_tracks["track_id"]) if len(ar_tracks) else set()
        lin = lineage[lineage["track_id"].isin(ids)] if ids else lineage.iloc[0:0]
        if len(lin):
            for origin, n in lin["origin"].value_counts().items():
                add(f"   began as {origin:<14}{n:4d}")
            for reason, n in lin["end_reason"].value_counts().items():
                add(f"   ended {reason:<17}{n:4d}")
            left = lin["end_reason"].astype(str).str.startswith("left the domain").sum()
            if left:
                add(f"\n   {left} AR track(s) left the domain: their last positions are cut by the")
                add("   boundary, so their full life cycle is not resolved by this domain.")
            splits = int(lin.get("n_splits_from_this_track", pd.Series(dtype=float)).fillna(0).sum())
            if splits:
                add(f"   {splits} split(s) came out of these AR tracks")
        else:
            add("   no AR tracks to report")

    # ------------------------------------------- cross-check with the run
    # The run's own summary covers every track with no AR criteria applied and
    # no truncated steps removed, so its numbers SHOULD differ from those
    # above. It is still worth checking that both describe the same tracks.
    if run_stats is not None:
        add("\n" + "-" * 78)
        add("CROSS-CHECK AGAINST THE RUN'S OWN SUMMARY (*_stats.csv)")
        add("-" * 78)
        add(f"tracks in the run summary          : {len(run_stats)}")
        add(f"tracks seen in this analysis       : {len(tracks)}")
        missing = set(run_stats["track_id"]) - set(tracks["track_id"])
        if missing:
            add(f"tracks absent here                 : {len(missing)} "
                f"(every one of their steps was dropped as truncated)")
        if "mean_speed_interior_km_h" in run_stats and len(ar_tracks):
            sel = run_stats[run_stats["track_id"].isin(ar_tracks["track_id"])]
            add(f"speed over all steps (run)         {describe(sel['mean_speed_km_h'], 'km/h')}")
            add(f"speed, interior steps only (run)   {describe(sel['mean_speed_interior_km_h'], 'km/h')}")
            add(f"speed over the analysed steps      {describe(ar_tracks['mean_speed_analysed_km_h'], 'km/h')}")
            add("the three differ by construction: all steps, steps away from the domain")
            add("edge, and the steps left after the filters applied in this report")
        if "steps_at_boundary" in run_stats:
            n_edge = int((run_stats["steps_at_boundary"] > 0).sum())
            add(f"tracks that touched the domain edge: {n_edge} of {len(run_stats)}")

    # ----------------------------------------------------------- sensitivity
    add("\n" + "-" * 78)
    add("SENSITIVITY OF THE AR COUNT TO THE CRITERIA")
    add("-" * 78)
    sens = sensitivity_table(df, min_ar_steps=args.min_ar_steps)
    pivot = sens.pivot(index="min_length_km", columns="min_aspect_ratio", values="ar_tracks")
    add("AR tracks, rows = minimum length (km), columns = minimum aspect ratio")
    add(pivot.to_string())
    add("\nCounts depend on conventions as much as on the atmosphere: quote the")
    add("criteria with any number taken from this report.")
    return "\n".join(out), sens


# ----------------------------------------------------------------------
def make_figure(df, tracks, sens, meta, args, path):
    """Six distribution panels plus the criteria-sensitivity map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ar = df[df["is_ar"]]
    non_ar = df[~df["is_ar"]]
    ar_tracks = tracks[tracks["is_ar_track"]]

    criteria = criteria_label(args.min_length_km, args.min_aspect_ratio,
                              args.min_ar_steps, not args.include_truncated)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.0))
    fig.suptitle(f"AR-DATT statistics — detection: {run_label(meta)}", fontsize=12, y=0.985)
    # What promoted an object to an AR, stated on the figure itself.
    fig.text(0.5, 0.945, criteria, ha="center", fontsize=9.5, color="#8a2c2c")

    def hist(ax, ar_values, other_values, title, xlabel, bins=25, log=False):
        data = [pd.to_numeric(v, errors="coerce").dropna() for v in (ar_values, other_values)]
        if log:
            allv = pd.concat(data)
            allv = allv[allv > 0]
            bins = np.logspace(np.log10(allv.min()), np.log10(allv.max()), bins) if len(allv) else bins
        ax.hist([d for d in data], bins=bins, stacked=True,
                color=["#1f4e79", "#c9d3de"],
                label=[f"AR (length >= {args.min_length_km:g} km\nand aspect >= "
                       f"{args.min_aspect_ratio:g})", "candidates failing the criteria"])
        if log:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("detections", fontsize=9)
        ax.tick_params(labelsize=8)

    hist(axes[0, 0], ar["length_km"], non_ar["length_km"], "Length", "km")
    axes[0, 0].axvline(args.min_length_km, color="#a03030", lw=1.2, ls="--")
    axes[0, 0].annotate(f"AR criterion\n>= {args.min_length_km:g} km", color="#a03030",
                        fontsize=7.5, xy=(args.min_length_km, 0.04), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", va="bottom")
    hist(axes[0, 1], ar["aspect_ratio"], non_ar["aspect_ratio"], "Aspect ratio", "length / width")
    axes[0, 1].axvline(args.min_aspect_ratio, color="#a03030", lw=1.2, ls="--")
    axes[0, 1].annotate(f"AR criterion\n>= {args.min_aspect_ratio:g}", color="#a03030",
                        fontsize=7.5, xy=(args.min_aspect_ratio, 0.04), xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points", va="bottom")
    hist(axes[0, 2], ar["area_km2"], non_ar["area_km2"], "Area", "km$^2$", log=True)
    hist(axes[0, 3], ar["ivt_max"], non_ar["ivt_max"], "Peak IVT", "kg m$^{-1}$ s$^{-1}$")
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper right")

    ax = axes[1, 0]
    ax.hist(ar_tracks["duration_hours"].dropna(), bins=20, color="#1f4e79")
    ax.set_title(f"AR track duration (AR at >= {args.min_ar_steps} step(s))", fontsize=10)
    ax.set_xlabel("hours", fontsize=9); ax.set_ylabel("tracks", fontsize=9)
    ax.tick_params(labelsize=8)

    ax = axes[1, 1]
    lf = ar[ar["landfall"]] if "landfall" in ar else ar.iloc[0:0]
    if len(lf):
        ax.hist(lf["ldf_ivt_max"].dropna(), bins=20, color="#2a7f62")
        ax.set_xlabel("kg m$^{-1}$ s$^{-1}$", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no landfall", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Peak IVT at the coast (AR detections)", fontsize=10)
    ax.set_ylabel("detections", fontsize=9); ax.tick_params(labelsize=8)

    ax = axes[1, 2]
    if len(lf):
        mid = (lf["ldf_lat_min"] + lf["ldf_lat_max"]) / 2
        ax.hist(mid.dropna(), bins=20, orientation="horizontal", color="#2a7f62")
        ax.set_xlabel("detections", fontsize=9); ax.set_ylabel("latitude (deg)", fontsize=9)
    else:
        ax.text(0.5, 0.5, "no landfall", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Where ARs reach the coast", fontsize=10)
    ax.tick_params(labelsize=8)

    ax = axes[1, 3]
    pivot = sens.pivot(index="min_length_km", columns="min_aspect_ratio", values="ar_tracks")
    im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto", origin="lower")
    ax.set_xticks(range(len(pivot.columns)), [f"{c:g}" for c in pivot.columns], fontsize=8)
    ax.set_yticks(range(len(pivot.index)), [f"{i:g}" for i in pivot.index], fontsize=8)
    ax.set_xlabel("min aspect ratio", fontsize=9); ax.set_ylabel("min length (km)", fontsize=9)
    ax.set_title("AR tracks vs criteria (red box = the criteria used)", fontsize=10)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, int(pivot.values[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if pivot.values[i, j] > pivot.values.max() * 0.6 else "black")
    # Mark the cell corresponding to the criteria actually used for this report.
    if args.min_length_km in list(pivot.index) and args.min_aspect_ratio in list(pivot.columns):
        i = list(pivot.index).index(args.min_length_km)
        j = list(pivot.columns).index(args.min_aspect_ratio)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="#a03030", lw=2.2))
    fig.colorbar(im, ax=ax, fraction=0.045)

    fig.tight_layout(rect=(0, 0, 1, 0.935))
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
    p.add_argument("--include-truncated", action="store_true",
                   help="keep objects cut by the domain edge (excluded by default)")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--png-dir", default="png",
                   help="folder for the figures; relative paths are taken inside "
                        "--output-dir. Use '.' to write them beside the tables")
    p.add_argument("--no-figure", action="store_true")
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
    tracks = track_table(df, min_ar_steps=args.min_ar_steps)

    lineage, lineage_path = sibling_table(args.objects, "lineage")
    run_stats, stats_path = sibling_table(args.objects, "stats")
    report, sens = build_report(df, tracks, meta, args, dropped, lineage, run_stats)
    print(report)

    out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.objects))
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(args.objects).replace("_objects.csv", "")
    stem = os.path.join(out_dir, name)
    # Figures live in their own folder so that they do not bury the tables.
    fig_dir = args.png_dir if os.path.isabs(args.png_dir) else os.path.join(out_dir, args.png_dir)
    os.makedirs(fig_dir, exist_ok=True)
    fig_stem = os.path.join(fig_dir, name)

    written = []
    with open(f"{stem}_report.txt", "w", encoding="utf-8") as f:
        f.write(report + "\n")
    written.append(f"{stem}_report.txt")
    criteria = criteria_label(args.min_length_km, args.min_aspect_ratio,
                              args.min_ar_steps, not args.include_truncated)
    written.append(save_ar_catalogue(
        tracks, f"{stem}_ar_tracks.csv", args.objects, criteria,
        lineage=lineage, run_stats=run_stats,
        extra={"detection.ivt_threshold": meta.get("detection.ivt_threshold", "?"),
               "truncated_detections_dropped": dropped}))
    written.append(save_table(sens, f"{stem}_sensitivity.csv", args.objects,
                              "each row is a different pair of AR criteria",
                              {"criteria_used_in_the_report": criteria}))
    if not args.no_figure:
        written.append(make_figure(df, tracks, sens, meta, args, f"{fig_stem}_stats.png"))

    print("\nWritten:")
    for path in written:
        print(f"   {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
