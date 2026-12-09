# Reproducing the results of the AR-DATT software paper

Valenzuela, Valle and Martinez-Villalobos, *AR-DATT: A lightweight and extensible
object-based framework for Atmospheric River detection, tracking and landfall
diagnostics*, Computers & Geosciences (in preparation).

All results use AR-DATT v2.2 (this release), except the v1.1 column of the
computational benchmark, which uses AR-DATT v1.1 (https://github.com/rvalenzuelar/AR-DATT,
tag `v1.1`).

## Input data

| Data | Source | How to get it |
|---|---|---|
| ERA5 IVT, 0.25° | ARCO-ERA5 (Carver and Merose 2023) | `../era5_ivt_download.py` or `../ERA5_IVT_download.ipynb` |
| PIKART catalogue | Vallejo-Bernal et al. (2025), https://github.com/PIKART-Catalog/PIKART-algorithm | Public catalogue files |
| Viale et al. (2018) Fig. 7 | Digitized values | Written by `viale2018/ARDATT_run_viale2018_domain_minpole0.ipynb` (cell 6) |

## Results and the files that produce them

| Paper item | Content | Files |
|---|---|---|
| Fig. 2 | Detection example, 1200 UTC 9 July 2006 | `viale2018/ARDATT_case_viale2018_domain.ipynb` |
| Fig. 3 | Spatial frequency of landfalling ARs, Chile and California | PENDING: source script to confirm (candidate `../postprocess_spatial.py`) |
| Table 2 | January 2023 settings | `../config_chile.yml`, `../config_california.yml` |
| Table 3, Figs. 4–7 | January 2023 comparison with PIKART, thresholds 250, 450 and 500 | AR-DATT runs: `../config_*.yml` (commands below). Comparison with PIKART: `jan2023/` |
| Fig. 8 | Landfall climatology, 2001–2016, against Viale et al. (2018), run `viale_p85_dir0` | `viale2018/ARDATT_p85_viale2018_domain.ipynb` (p85 threshold), then `viale2018/ARDATT_run_viale2018_domain_minpole0.ipynb` (run, comparison, tables with `make_viale_tables.py`). Settings: `viale2018/config_viale2018_domain_viale_p85_dir0.yml` |
| Table 4, Fig. 9 | Computational benchmark, 2023, v1.1 and v2.2 | Benchmark harness: `benchmark/`. Figure: `figures/make_fig09_performance.py` |

## January 2023 runs

With the January 2023 IVT files in `../data/` (`ivt_chile_2023_01.nc`,
`ivt_california_2023_01.nc`):

    cd ..
    for r in chile california; do
      for t in 250 450 500; do
        python run_ardatt.py config_$r.yml --no-plots \
          --set detection.ivt_threshold=$t --set run.output_dir=./output/${r}_jan2023_th$t/
      done
    done

## Viale et al. (2018) comparison

The notebooks run on Google Colab with the files on Google Drive
(`MyDrive/ARDATT/code/v2.2` for this repository and `MyDrive/ERA5_IVT/...` for the IVT
files). Run them in this order:

1. `ARDATT_p85_viale2018_domain.ipynb`: downloads 3-hourly IVT components for
   10°N–60°S, 180–35°W (`MyDrive/ERA5_IVT/viale2018_domain_10N-60S_180W-35W_3h_0p25`) and
   writes the monthly 85th-percentile field for 2001–2016
   (`MyDrive/ARDATT/Threholds/ivt_p85_w2_2001-2016_viale2018_domain.nc`). With
   `HOURS = None` the percentile uses all 3-hourly steps. `HOURS = (0, 6, 12, 18)` uses the
   6-hourly sampling of Viale et al. PENDING: confirm the setting used for the paper (the
   `sampling` attribute of the threshold file records it).
   The run in step 2 reads 6-hourly files from
   `MyDrive/ERA5_IVT/viale2018_domain_10N-60S_180W-35W_6h_0p25`. PENDING: document how
   those files were produced.
2. `ARDATT_run_viale2018_domain_minpole0.ipynb`: writes the configuration, runs
   AR-DATT 2001–2016 every 6 h (run `viale_p85_dir0`), and writes the comparison figure,
   the per-band statistics and the tables.
3. `ARDATT_case_viale2018_domain.ipynb`: re-runs one case with maps (Fig. 2).

The paper run `viale_p85_dir0` uses the p85 threshold field of 2001–2016 and the v2.2
direction options. Cells with equatorward IVT (`min_poleward_ivt: 0`) are removed before
labelling, objects joined by thin bridges are split (`split_erosion: 1`), and objects
with mean IVT direction outside 270–360° or direction coherence below 0.5 are flagged.
The geometric AR definition (length ≥ 2000 km, aspect ratio ≥ 2) is applied in
post-processing.

Outside Colab, the same run is

    cd viale2018
    python ../../run_ardatt.py config_viale2018_domain_viale_p85_dir0.yml -q --no-plots

with the IVT components in `../data/viale2018_domain/` and the threshold file in
`../thresholds/` (both relative to the repository root).
