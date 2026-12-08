#!/usr/bin/env python
"""
    AR-DATT post-processing -- landfall statistics compared with Viale et al. (2018)
    ================================================================================

    Reproduces, from AR-DATT *_objects.csv tables, the landfall statistics of

        Viale, M., R. Valenzuela, R. D. Garreaud and F. M. Ralph, 2018: Impacts of
        atmospheric rivers on precipitation in southern South America.
        J. Hydrometeor., 19, 1671-1687, doi:10.1175/JHM-D-18-0006.1

    so that one or more runs can be set against their published values.

    What is computed (per run, per period, per AR definition)
    ---------------------------------------------------------
    - AR landfall DAYS PER YEAR in 2-degree latitude bands along Chile (their
      Fig. 7a). As in Viale et al., a day counts for a band when at least one of
      the 6-hourly times (00, 06, 12, 18 UTC) of that day has a landfalling AR
      covering that latitude. By default only those four times are used, so
      3-hourly runs are counted like their 6-hourly CFSR; --all-hours uses
      every time step instead.
    - The same by season (DJF, MAM, JJA, SON; their Fig. 6) and by half-year
      (warm Oct-Mar, cold Apr-Sep; their Fig. 7), and the latitude where the
      summer+fall maximum to the south gives way to the winter+spring maximum
      to the north (about 43S in Viale et al.).
    - The fraction of 6-hourly time steps with a landfalling AR anywhere
      (3486 of 23 376, i.e. 14.9 %, in Viale et al.).
    - Mean IVT over land and mean AR length of the landfalling ARs, by
      latitude band (their Fig. 7c, d).

    Two AR definitions are reported
    -------------------------------
    all   -- every landfalling detection.
    geom  -- the geometric part of the Viale et al. criteria: length >= 2000 km
             when the landfall is south of 35S (1500 km north of it), and
             length / width >= 2.
    Their IVT-direction and frontal-zone criteria cannot be applied to AR-DATT
    output, and they were not applied here.

    How AR-DATT landfall differs from theirs (read before comparing)
    ----------------------------------------------------------------
    - Coverage of a latitude is taken from the land part of the object
      (ldf_lat_min .. ldf_lat_max). The objects' cell masks are not stored, so
      a gap in the land part inside that span would still count as covered.
    - AR-DATT counts landfall when ANY cell of the object is over the land mask
      (here continental Chile, any part of a cell); Viale et al. required an
      AXIS cell over land. Broad objects grazing the coast count here and not
      there, so frequencies are expected to be somewhat higher.
    - Objects cut by the domain edge (27S, 67W, 180W, 60S) ARE included: their
      landfall part is complete even when the rest is cut. Their length is not,
      so the 'geom' definition is biased low for ARs cut by the 27S edge.
    - ERA5 at 0.25 deg here; CFSR at 0.5 deg there. Landfall north of 27S is
      outside this domain (Viale et al. report landfalls from ~25S).

    Usage
    -----
        python postprocess_landfall_viale.py \\
            th400=runs/full_ov_th400/run_..._objects.csv \\
            p85=runs/full_ov_p85/run_..._objects.csv \\
            --output-dir runs/compare_viale

    Writes into --output-dir
        landfall_by_latitude.csv    one row per run, period, definition and band
        landfall_summary.csv        one row per run, period and definition
        landfall_vs_viale2018.png   the comparison figure
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# Values reported by Viale et al. (2018), section 3 and abstract
VIALE = {
    "period": (2001, 2016),
    "band_most_frequent": (-52.0, -38.0),       # 35-40 days per year
    "days_most_frequent": (35.0, 40.0),
    "lat_max": -48.0,                           # absolute maximum 40-45 days per year
    "days_max": (40.0, 45.0),
    "fraction_steps": 3486 / 23376,             # 6-hourly steps with a landfalling AR
    "seasonal_switch_lat": -43.0,               # summer/fall max to the S, winter/spring to the N
}
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
          6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
BAND_EDGES = np.arange(-27.0, -57.01, -2.0)      # 27S .. 57S in 2-degree bands


def read_objects(path: str) -> tuple[pd.DataFrame, dict]:
    """An AR-DATT objects table and the '# key: value' metadata above it."""
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, _, value = line[1:].partition(":")
            meta[key.strip()] = value.strip()
    df = pd.read_csv(path, comment="#", low_memory=False)
    df["time"] = pd.to_datetime(df["time"])
    df["landfall"] = df["landfall"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return df, meta


def ar_mask(df: pd.DataFrame, definition: str) -> pd.Series:
    """Detections that count as ARs under the chosen definition."""
    if definition == "all":
        return pd.Series(True, index=df.index)
    mid = (df["ldf_lat_min"] + df["ldf_lat_max"]) / 2
    min_len = np.where(mid < -35.0, 2000.0, 1500.0)
    return (df["length_km"] >= min_len) & (df["aspect_ratio"] >= 2.0)


def landfall_statistics(df: pd.DataFrame, years: tuple[int, int], definition: str,
                        synoptic_only: bool = True):
    """Per-band table and one-line summary for one run, period and definition."""
    t = df["time"]
    in_period = t.dt.year.between(*years)
    if synoptic_only:
        in_period &= t.dt.hour.isin([0, 6, 12, 18]) & (t.dt.minute == 0)
    lf = df[in_period & df["landfall"] & ar_mask(df, definition)].copy()
    n_years = years[1] - years[0] + 1
    lf["day"] = lf["time"].dt.normalize()
    lf["season"] = lf["time"].dt.month.map(SEASON)
    lf["warm"] = lf["time"].dt.month.isin([10, 11, 12, 1, 2, 3])

    rows = []
    for north, south in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        cov = lf[(lf["ldf_lat_min"] <= north) & (lf["ldf_lat_max"] >= south)]
        row = {"lat_north": north, "lat_south": south, "lat_center": (north + south) / 2,
               "days_per_year": cov["day"].nunique() / n_years,
               "detections": len(cov),
               "ivt_land_mean": cov["ldf_ivt_mean"].mean(),
               "ivt_land_max_mean": cov["ldf_ivt_max"].mean(),
               "length_km_mean": cov["length_km"].mean(),
               "length_km_mean_uncut": cov.loc[~cov["touches_boundary"].astype(bool), "length_km"].mean()
               if "touches_boundary" in cov else np.nan,
               "warm_days_per_year": cov.loc[cov["warm"], "day"].nunique() / n_years,
               "cold_days_per_year": cov.loc[~cov["warm"], "day"].nunique() / n_years}
        for s in ("DJF", "MAM", "JJA", "SON"):
            row[f"{s}_days_per_year"] = cov.loc[cov["season"] == s, "day"].nunique() / n_years
        rows.append(row)
    bands = pd.DataFrame(rows)

    # Fraction of synoptic (or all) steps with a landfalling AR anywhere.
    step_hours = 6 if synoptic_only else int(pd.Series(df["time"].sort_values().unique())
                                             .diff().dt.total_seconds().median() / 3600)
    all_steps = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31 23:59", freq=f"{step_hours}h")
    frac = lf["time"].nunique() / len(all_steps)

    # Latitude of the seasonal switch: summer+fall minus winter+spring changes
    # sign from negative (north) to positive (south).
    diff = (bands["DJF_days_per_year"] + bands["MAM_days_per_year"]
            - bands["JJA_days_per_year"] - bands["SON_days_per_year"]).values
    lat_c = bands["lat_center"].values
    switch = np.nan
    for i in range(len(diff) - 1):
        if diff[i] < 0 <= diff[i + 1]:
            switch = lat_c[i] + (lat_c[i + 1] - lat_c[i]) * (-diff[i]) / (diff[i + 1] - diff[i])
            break

    core = bands[(bands["lat_center"] <= VIALE["band_most_frequent"][1])
                 & (bands["lat_center"] >= VIALE["band_most_frequent"][0])]
    peak = bands.loc[bands["days_per_year"].idxmax()]
    summary = {"landfalling_steps_pct": 100 * frac,
               "peak_days_per_year": peak["days_per_year"],
               "peak_band": f"{-peak['lat_north']:.0f}-{-peak['lat_south']:.0f}S",
               "mean_days_per_year_38_52S": core["days_per_year"].mean(),
               "days_per_year_27_35S": bands.loc[bands["lat_center"] > -35, "days_per_year"].mean(),
               "days_per_year_south_of_52S": bands.loc[bands["lat_center"] < -52, "days_per_year"].mean(),
               "seasonal_switch_lat": switch,
               "landfall_detections": len(lf)}
    return bands, summary


def make_figure(results: dict, labels: list, periods: list, path: str, primary: str,
                dpi: int) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = dict(zip(labels, ["#1f4e79", "#c0504d", "#2a7f62", "#8064a2", "#d08a1c"]))
    vp = periods[0]                         # the comparison period (Viale et al.: 2001-2016)
    full = periods[1:]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharey=True)

    def ref(ax):
        lo, hi = VIALE["band_most_frequent"]
        d0, d1 = VIALE["days_most_frequent"]
        ax.fill_betweenx([lo, hi], d0, d1, color="0.85", zorder=0,
                         label="Viale et al.: 35-40 d/yr at 38-52S")
        ax.plot(np.mean(VIALE["days_max"]), VIALE["lat_max"], marker="*", ms=13,
                color="0.35", ls="none", label="Viale et al.: max 40-45 d/yr at ~48S")

    def panel(ax, period, title):
        ref(ax)
        for lab in labels:
            for definition, ls in (("geom", "-"), ("all", ":")):
                key = (lab, period, definition)
                if key in results:
                    b = results[key][0]
                    ax.plot(b["days_per_year"], b["lat_center"], ls=ls, marker="o", ms=3,
                            color=colors[lab], label=f"{lab} ({definition})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("AR landfall days per year")
        ax.grid(alpha=0.3)

    panel(axes[0, 0], vp, f"Annual landfall frequency, {vp[0]}-{vp[1]}\n(solid: Viale geometric criteria; dotted: all)")
    axes[0, 0].set_ylabel("latitude (deg)")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    if full:
        p = full[0]
        panel(axes[0, 1], p, f"Annual landfall frequency, {p[0]}-{p[1]}")
    else:
        axes[0, 1].set_visible(False)

    ax = axes[0, 2]
    for lab in labels:
        key = (lab, vp, primary)
        if key in results:
            b = results[key][0]
            ax.plot(b["warm_days_per_year"], b["lat_center"], "-", color=colors[lab], label=f"{lab} warm (Oct-Mar)")
            ax.plot(b["cold_days_per_year"], b["lat_center"], "--", color=colors[lab], label=f"{lab} cold (Apr-Sep)")
    ax.axhline(VIALE["seasonal_switch_lat"], color="0.4", lw=0.8, ls="-.")
    ax.text(0.02, VIALE["seasonal_switch_lat"], "~43S switch (Viale et al.)",
            transform=ax.get_yaxis_transform(), fontsize=7, va="bottom", ha="left", color="0.3")
    ax.set_title(f"Half-years, {vp[0]}-{vp[1]} ({primary})", fontsize=10)
    ax.set_xlabel("AR landfall days per half-year")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    styles = {"DJF": "-", "MAM": "--", "JJA": ":", "SON": "-."}
    for lab in labels:
        key = (lab, vp, primary)
        if key in results:
            b = results[key][0]
            for s, ls in styles.items():
                ax.plot(b[f"{s}_days_per_year"], b["lat_center"], ls=ls, color=colors[lab],
                        label=f"{lab} {s}")
    ax.axhline(VIALE["seasonal_switch_lat"], color="0.4", lw=0.8, ls="-.")
    ax.set_title(f"Seasons, {vp[0]}-{vp[1]} ({primary})", fontsize=10)
    ax.set_xlabel("AR landfall days per season")
    ax.set_ylabel("latitude (deg)")
    ax.legend(fontsize=6.5, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)

    for ax, col, title, xl in ((axes[1, 1], "ivt_land_mean", "Mean IVT over land", "kg m$^{-1}$ s$^{-1}$"),
                               (axes[1, 2], "length_km_mean", "Mean AR length (dotted: objects not cut by an edge)", "km")):
        for lab in labels:
            key = (lab, vp, primary)
            if key in results:
                b = results[key][0]
                ax.plot(b[col], b["lat_center"], "-o", ms=3, color=colors[lab], label=lab)
                if col == "length_km_mean":
                    ax.plot(b["length_km_mean_uncut"], b["lat_center"], ":", color=colors[lab])
        ax.set_title(f"{title}, {vp[0]}-{vp[1]} ({primary})", fontsize=10)
        ax.set_xlabel(xl)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    for ax in axes.flat:
        ax.set_ylim(-57, -27)
    fig.suptitle("AR-DATT landfall statistics along Chile vs. Viale et al. (2018, CFSR 2001-2016)\n"
                 "a day counts when any 6-hourly time has a landfalling AR covering that latitude; "
                 "IVT-direction and frontal criteria of Viale et al. not applied", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="label=path/to/*_objects.csv (one or more)")
    p.add_argument("--period", nargs=2, type=int, default=list(VIALE["period"]),
                   help="comparison period (default: Viale et al., 2001 2016)")
    p.add_argument("--full-period", nargs=2, type=int, default=[1980, 2025],
                   help="second period reported (default 1980 2025)")
    p.add_argument("--all-hours", action="store_true",
                   help="count every time step, not only 00/06/12/18 UTC")
    p.add_argument("--primary", choices=("geom", "all"), default="geom",
                   help="AR definition used in the seasonal, IVT and length panels")
    p.add_argument("--output-dir", default=".")
    p.add_argument("--dpi", type=int, default=130)
    args = p.parse_args(argv)

    runs = []
    for item in args.runs:
        if "=" not in item:
            print(f"Give runs as label=path, got '{item}'", file=sys.stderr)
            return 2
        label, path = item.split("=", 1)
        if not os.path.exists(path):
            print(f"Not found: {path}", file=sys.stderr)
            return 2
        runs.append((label, path))

    periods = [tuple(args.period)]
    if tuple(args.full_period) != tuple(args.period):
        periods.append(tuple(args.full_period))
    results, band_rows, sum_rows = {}, [], []
    for label, path in runs:
        df, meta = read_objects(path)
        for period in periods:
            for definition in ("geom", "all"):
                bands, summary = landfall_statistics(df, period, definition,
                                                     synoptic_only=not args.all_hours)
                results[(label, period, definition)] = (bands, summary)
                band_rows.append(bands.assign(run=label, period=f"{period[0]}-{period[1]}",
                                              definition=definition))
                sum_rows.append({"run": label, "period": f"{period[0]}-{period[1]}",
                                 "definition": definition,
                                 "threshold": meta.get("threshold", meta.get("detection.ivt_threshold", "?")),
                                 **summary})

    os.makedirs(args.output_dir, exist_ok=True)
    by_lat = pd.concat(band_rows, ignore_index=True)
    first = ["run", "period", "definition", "lat_north", "lat_south", "lat_center"]
    by_lat = by_lat[first + [c for c in by_lat.columns if c not in first]]
    summary = pd.DataFrame(sum_rows)
    by_lat.round(3).to_csv(os.path.join(args.output_dir, "landfall_by_latitude.csv"), index=False)
    summary.round(3).to_csv(os.path.join(args.output_dir, "landfall_summary.csv"), index=False)
    fig = make_figure(results, [r[0] for r in runs], periods,
                      os.path.join(args.output_dir, "landfall_vs_viale2018.png"),
                      args.primary, args.dpi)

    pd.set_option("display.width", 200)
    print("=" * 100)
    print("AR landfall along Chile vs. Viale et al. (2018)")
    print("=" * 100)
    print("Viale et al. (CFSR, 2001-2016): 35-40 days/yr at 38-52S, max 40-45 days/yr at ~48S, "
          f"{100 * VIALE['fraction_steps']:.1f}% of 6-hourly steps with a landfalling AR, "
          "seasonal switch near 43S")
    print(f"Counting: {'all time steps' if args.all_hours else '00/06/12/18 UTC only'}; "
          "geom = length >= 2000 km (1500 km north of 35S) and length/width >= 2\n")
    cols = ["run", "period", "definition", "landfalling_steps_pct", "mean_days_per_year_38_52S",
            "peak_days_per_year", "peak_band", "days_per_year_27_35S",
            "days_per_year_south_of_52S", "seasonal_switch_lat"]
    print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("\nWritten:")
    for name in ("landfall_by_latitude.csv", "landfall_summary.csv"):
        print(f"   {os.path.join(args.output_dir, name)}")
    print(f"   {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
