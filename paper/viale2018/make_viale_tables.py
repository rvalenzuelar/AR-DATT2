#!/usr/bin/env python
"""
Write the AR-DATT vs. Viale et al. (2018) comparison tables in LaTeX.

Input : the per-band table saved by cell 15 of ARDATT_run.ipynb
        (runs/compare_viale/fig7_ardatt_<period>_<definition>.csv)
        and the digitised Viale et al. Fig. 7 (viale2018_fig7_digitized.csv).
Output: comparison_tables.tex (three tables) and comparison_metrics.csv.

Usage:
    python make_viale_tables.py --ardatt runs/compare_viale/fig7_ardatt_2001-2016_geom.csv \
        --viale viale2018_fig7_digitized.csv --out runs/compare_viale
"""
import argparse
import os

import numpy as np
import pandas as pd

QUANT = [("freq", "freq", "Frequency", "days yr$^{-1}$", 1),
         ("dir", "dir", "Direction", "$^\\circ$", 1),
         ("ivt", "ivt", "IVT", "kg m$^{-1}$ s$^{-1}$", 0),
         ("length", "length", "Length", "km", 0)]


def fmt(x, nd):
    return "--" if not np.isfinite(x) else f"{x:.{nd}f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ardatt", required=True)
    p.add_argument("--viale", required=True)
    p.add_argument("--out", default=".")
    p.add_argument("--runs", nargs="*", default=None, help="run labels, in column order")
    a = p.parse_args()

    ar = pd.read_csv(a.ardatt)
    vi = pd.read_csv(a.viale)
    runs = a.runs or list(dict.fromkeys(ar["run"]))
    lats = sorted(vi["lat"].unique())                       # -55 .. -27
    V = {k: vi[vi.panel == k].set_index("lat") for k, *_ in QUANT}
    A = {r: ar[ar.run == r].set_index("lat").reindex(lats) for r in runs}
    tag = os.path.basename(a.ardatt).replace("fig7_ardatt_", "").replace(".csv", "")
    period, definition = (tag.split("_") + ["?"])[:2]

    # ---- metrics
    rows = []
    for r in runs:
        for vk, ak, name, unit, nd in QUANT:
            v = V[vk]["whole"].reindex(lats).values
            x = A[r][ak].values
            ok = np.isfinite(v) & np.isfinite(x)
            rows.append({"run": r, "quantity": name, "unit": unit,
                         "viale_mean": v[ok].mean(), "ardatt_mean": x[ok].mean(),
                         "bias": (x[ok] - v[ok]).mean(),
                         "rmse": np.sqrt(((x[ok] - v[ok]) ** 2).mean()),
                         "r": np.corrcoef(x[ok], v[ok])[0, 1] if ok.sum() > 2 else np.nan,
                         "ratio": x[ok].mean() / v[ok].mean(),
                         "viale_peak_S": -np.array(lats)[ok][np.argmax(v[ok])],
                         "ardatt_peak_S": -np.array(lats)[ok][np.argmax(x[ok])],
                         "n_bands": int(ok.sum())})
    m = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    m.round(3).to_csv(os.path.join(a.out, "comparison_metrics.csv"), index=False)

    T = []
    T.append(r"""\begin{table}[ht]
\centering\small
\caption{Whole-year latitude profiles of landfalling ARs, AR-DATT vs.\ Viale et al.\ (2018),
""" + f"{period}, AR definition ``{definition}''" + r""". Means over the 15 bands; bias and RMSE are
AR-DATT minus Viale et al.; $r$ is the correlation of the two profiles; ratio is
AR-DATT mean / Viale et al.\ mean; peaks in $^\circ$S. Direction is the AR-DATT axis
orientation (see text).}
\label{tab:metrics}
\begin{tabular}{llrrrrrrcc}
\toprule
Run & Quantity & Viale & AR-DATT & Bias & RMSE & $r$ & Ratio & \multicolumn{2}{c}{Peak ($^\circ$S)}\\
\cmidrule(lr){9-10}
 & & & & & & & & Viale & AR-DATT\\
\midrule""")
    for i, r in enumerate(runs):
        if i:
            T.append(r"\midrule")
        for _, q in m[m.run == r].iterrows():
            nd = 1 if q.quantity in ("Frequency", "Direction") else 0
            T.append(f"{r if q.quantity == 'Frequency' else ''} & {q.quantity} ({q.unit}) & "
                     f"{fmt(q.viale_mean, nd)} & {fmt(q.ardatt_mean, nd)} & {fmt(q.bias, nd)} & "
                     f"{fmt(q.rmse, nd)} & {fmt(q.r, 2)} & {fmt(q.ratio, 2)} & "
                     f"{q.viale_peak_S:.0f} & {q.ardatt_peak_S:.0f}\\\\")
    T.append(r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")

    # ---- per band, whole year
    ncol = 1 + len(runs)
    cols = "r" + ("r" * ncol) * 4
    head1 = " & " + " & ".join(f"\\multicolumn{{{ncol}}}{{c}}{{{name} ({unit})}}"
                               for _, _, name, unit, _ in QUANT) + r"\\" + "\n" + "".join(
        f"\\cmidrule(lr){{{2 + i * ncol}-{1 + (i + 1) * ncol}}}" for i in range(4))
    head2 = "Lat ($^\\circ$S) & " + " & ".join(["V18 & " + " & ".join(runs)] * 4) + r"\\"
    T.append(r"""\begin{table}[ht]
\centering\scriptsize
\caption{Whole-year band means, Viale et al.\ (2018) (V18) and AR-DATT runs, """ + period + r""".}
\label{tab:bands}
\begin{tabular}{""" + cols + "}\n\\toprule\n" + head1 + "\n" + head2 + "\n\\midrule")
    for lat in lats:
        cells = [f"{-lat:d}"]
        for vk, ak, _, _, nd in QUANT:
            cells.append(fmt(V[vk].loc[lat, "whole"], nd))
            cells += [fmt(A[r].loc[lat, ak], nd) for r in runs]
        T.append(" & ".join(cells) + r"\\")
    T.append(r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")

    # ---- frequency by half-year with IQR
    head = ("Lat ($^\\circ$S) & \\multicolumn{3}{c}{V18} & " +
            " & ".join(f"\\multicolumn{{3}}{{c}}{{{r}}}" for r in runs) + r"\\" + "\n" +
            " & " + " & ".join(["mean [IQR] & warm & cold"] * (1 + len(runs))) + r"\\")
    T.append(r"""\begin{table}[ht]
\centering\scriptsize
\caption{AR landfall frequency (days yr$^{-1}$) by band: whole-year mean with the
25th--75th percentile range of annual values, and warm (Oct--Mar) and cold (Apr--Sep)
semesters, """ + period + r""".}
\label{tab:freq}
\begin{tabular}{r""" + "lrr" * (1 + len(runs)) + "}\n\\toprule\n" + head + "\n\\midrule")
    for lat in lats:
        f = V["freq"].loc[lat]
        cells = [f"{-lat:d}", f"{f.whole:.1f} [{f.q25:.0f}--{f.q75:.0f}]", fmt(f.warm, 1), fmt(f.cold, 1)]
        for r in runs:
            x = A[r].loc[lat]
            cells += [f"{fmt(x.freq, 1)} [{fmt(x.freq_q25, 0)}--{fmt(x.freq_q75, 0)}]",
                      fmt(x.freq_warm, 1), fmt(x.freq_cold, 1)]
        T.append(" & ".join(cells) + r"\\")
    T.append(r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")

    with open(os.path.join(a.out, "comparison_tables.tex"), "w") as fh:
        fh.write("% Generated by make_viale_tables.py from " + os.path.basename(a.ardatt) + "\n")
        fh.write("\n".join(T))
    pd.set_option("display.width", 200)
    print(m.drop(columns="unit").round(2).to_string(index=False))
    print("\nWritten:", os.path.join(a.out, "comparison_tables.tex"), "and comparison_metrics.csv")


if __name__ == "__main__":
    main()
