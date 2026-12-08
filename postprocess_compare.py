#!/usr/bin/env python
"""
    AR-DATT post-processing 3 -- compare runs

    Puts several runs side by side: how many ARs each one found, how long they
    lasted, how many reached land, and how much the populations overlap in time.
    The natural use is a threshold sweep, but any set of runs over the same
    period works (different smoothing, tracking gate, land-mask rule, or
    reanalysis).

    Because every AR-DATT table carries its own configuration in the '#' header,
    the comparison labels itself: nothing has to be typed twice.

    Usage
    -----
        python postprocess_compare.py output_Chile/*_objects.csv
        python postprocess_compare.py runs/*/*_objects.csv --by detection.ivt_threshold
        python postprocess_compare.py a_objects.csv b_objects.csv --labels 250 300

    Writes into --output-dir (default: the folder of the first table)
        compare_runs.csv   one row per run, with the settings that differ
        compare_runs.png   counts, durations and time series side by side

    A sweep is made with the runner's --set option, e.g.

        for t in 200 250 300 350; do
            python run_ardatt.py config_chile.yml \\
                --set detection.ivt_threshold=$t --set run.label=Chile_th$t
        done
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from ar_datt_post import add_ar_flags, criteria_label, load_objects, save_table, track_table


def differing_settings(metas: list) -> list:
    """Which metadata keys actually differ between the runs.

    Reporting only these keeps the comparison honest: it shows what was varied
    and, just as usefully, reveals when two runs differ in something the user
    did not intend to change.
    """
    keys = set().union(*[set(m) for m in metas]) - {"content", "period", "ivt_file",
                                                    "tool", "steps_processed"}
    return sorted(k for k in keys if len({m.get(k) for m in metas}) > 1)


def summarize_run(path, args):
    """Load one run and reduce it to a single row of headline numbers."""
    df, meta, dropped = load_objects(path, exclude_truncated=not args.include_truncated)
    if df.empty:
        return None, meta, None
    df = add_ar_flags(df, args.min_length_km, args.min_aspect_ratio)
    tracks = track_table(df, min_ar_steps=args.min_ar_steps)
    ar = df[df["is_ar"]]
    ar_tracks = tracks[tracks["is_ar_track"]]
    row = {
        "file": os.path.basename(path),
        "detections": len(df),
        "ar_detections": int(df["is_ar"].sum()),
        "tracks": len(tracks),
        "ar_tracks": int(tracks["is_ar_track"].sum()),
        "landfalling_ar_tracks": int((tracks["is_ar_track"]
                                      & tracks.get("made_landfall", False)).sum()),
        "ar_time_steps": ar["time"].nunique(),
        "median_duration_h": float(ar_tracks["duration_hours"].median()) if len(ar_tracks) else np.nan,
        "median_length_km": float(ar["length_km"].median()) if len(ar) else np.nan,
        "median_ivt_max": float(ar["ivt_max"].median()) if len(ar) else np.nan,
        "median_speed_km_h": float(ar_tracks["mean_speed_analysed_km_h"].median()) if len(ar_tracks) else np.nan,
        "truncated_dropped": dropped,
    }
    return row, meta, ar


def make_figure(table, series, criteria, args, path):
    """Counts, durations, and the AR time series of every run.

    The criteria line matters even more here than in a single-run figure: the
    runs differ in their DETECTION settings, but they are all promoted to ARs
    by the same criteria, applied here. Without that stated, the comparison
    could be read as a difference in the AR definition.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8))
    fig.suptitle("AR-DATT — comparison of runs", fontsize=12, y=0.985)
    fig.text(0.5, 0.945, f"same criteria applied to every run — {criteria}",
             ha="center", fontsize=9.5, color="#8a2c2c")
    x = np.arange(len(table))
    labels = table["label"].astype(str)

    ax = axes[0, 0]
    width = 0.38
    ax.bar(x - width / 2, table["ar_tracks"], width, label="AR tracks", color="#1f4e79")
    ax.bar(x + width / 2, table["landfalling_ar_tracks"], width,
           label="reaching land", color="#2a7f62")
    ax.set_xticks(x, labels, rotation=20, fontsize=8)
    ax.set_ylabel("tracks", fontsize=9)
    ax.set_title("AR tracks per run (tracks meeting the criteria)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[0, 1]
    ax.plot(x, table["ar_detections"], "o-", color="#1f4e79", label="AR detections")
    ax.plot(x, table["detections"], "s--", color="#9aa0a6", label="all objects")
    ax.set_xticks(x, labels, rotation=20, fontsize=8)
    ax.set_ylabel("detections", fontsize=9)
    ax.set_title("Detections per run (objects vs those meeting the criteria)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 0]
    for col, marker, colour in [("median_duration_h", "o", "#1f4e79"),
                                ("median_speed_km_h", "s", "#8a4420")]:
        ax.plot(x, table[col], marker=marker, color=colour, label=col)
    ax.set_xticks(x, labels, rotation=20, fontsize=8)
    ax.set_title("Median AR duration (h) and speed (km/h)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1, 1]
    for label, ar in series.items():
        if ar is None or ar.empty:
            continue
        counts = ar.groupby(ar["time"].dt.floor("1D")).size()
        ax.plot(counts.index, counts.values, lw=1.4, label=str(label))
    ax.set_ylabel("AR detections per day", fontsize=9)
    ax.set_title("When the ARs were found", fontsize=10)
    ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objects", nargs="+", help="two or more AR-DATT *_objects.csv tables")
    p.add_argument("--by", default=None,
                   help="metadata key to label the runs with "
                        "(default: whichever settings differ)")
    p.add_argument("--labels", nargs="+", default=None, help="labels, one per table")
    p.add_argument("--min-length-km", type=float, default=2000.0)
    p.add_argument("--min-aspect-ratio", type=float, default=2.0)
    p.add_argument("--min-ar-steps", type=int, default=1)
    p.add_argument("--include-truncated", action="store_true")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--png-dir", default="png",
                   help="folder for the figures; relative paths are taken inside "
                        "--output-dir. Use '.' to write them beside the tables")
    p.add_argument("--no-figure", action="store_true")
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args(argv)

    paths = [f for f in args.objects if os.path.exists(f)]
    if len(paths) < 2:
        print("Give at least two existing *_objects.csv tables.", file=sys.stderr)
        return 2
    if args.labels and len(args.labels) != len(paths):
        print(f"--labels needs {len(paths)} values, got {len(args.labels)}", file=sys.stderr)
        return 2

    rows, metas, series = [], [], {}
    for path in paths:
        row, meta, ar = summarize_run(path, args)
        metas.append(meta)
        if row is None:
            print(f"(skipped, no usable detections: {path})")
            continue
        rows.append(row)
        series[path] = ar
    if len(rows) < 2:
        print("Fewer than two runs held usable detections.", file=sys.stderr)
        return 1

    table = pd.DataFrame(rows)
    varied = differing_settings(metas)

    # Label each run: an explicit label, a chosen key, or whatever varied.
    if args.labels:
        table["label"] = args.labels
    elif args.by:
        table["label"] = [m.get(args.by, "?") for m in metas]
    elif varied:
        table["label"] = ["; ".join(f"{k.split('.')[-1]}={m.get(k)}" for k in varied[:2])
                          for m in metas]
    else:
        table["label"] = table["file"]
    for key in varied:
        table[key] = [m.get(key) for m in metas]
    # Two runs can end up with the same label (a repeated setting, or the same
    # run given twice); make them unique so neither is hidden in the figure.
    if table["label"].duplicated().any():
        table["label"] = [f"{lab} [{i}]" if dup else lab for i, (lab, dup)
                          in enumerate(zip(table["label"], table["label"].duplicated(keep=False)))]
    series = {lab: s for lab, s in zip(table["label"], series.values())}

    criteria = criteria_label(args.min_length_km, args.min_aspect_ratio,
                              args.min_ar_steps, not args.include_truncated)
    print("=" * 78)
    print("AR-DATT — comparison of runs")
    print("=" * 78)
    print(f"runs compared : {len(table)}")
    print(f"promoted to AR by (same for every run): {criteria}")
    if varied:
        print(f"settings that differ between the runs: {', '.join(varied)}")
    else:
        print("no metadata difference found between these runs: they may differ only "
              "in the input data, or be duplicates")
    cols = ["label", "detections", "ar_detections", "tracks", "ar_tracks",
            "landfalling_ar_tracks", "ar_time_steps", "median_duration_h",
            "median_length_km", "median_ivt_max", "median_speed_km_h"]
    print()
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    ref = table.iloc[0]
    print(f"\nrelative to the first run ({ref['label']}):")
    for _, r in table.iloc[1:].iterrows():
        def rel(col):
            return (100 * (r[col] - ref[col]) / ref[col]) if ref[col] else np.nan
        print(f"   {r['label']:<28} AR tracks {rel('ar_tracks'):+6.1f}%   "
              f"AR detections {rel('ar_detections'):+6.1f}%   "
              f"landfalling {rel('landfalling_ar_tracks'):+6.1f}%")

    out_dir = args.output_dir or os.path.dirname(os.path.abspath(paths[0]))
    os.makedirs(out_dir, exist_ok=True)
    fig_dir = args.png_dir if os.path.isabs(args.png_dir) else os.path.join(out_dir, args.png_dir)
    written = [save_table(table, os.path.join(out_dir, "compare_runs.csv"),
                          source=paths[0], criteria=criteria,
                          extra={"runs_compared": len(table),
                                 "settings_that_differ": ", ".join(varied) or "none"})]
    if not args.no_figure:
        os.makedirs(fig_dir, exist_ok=True)
        written.append(make_figure(table, series, criteria, args,
                                   os.path.join(fig_dir, "compare_runs.png")))
    print("\nWritten:")
    for path in written:
        print(f"   {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
