# AR-DATT v2.2 — Atmospheric River Detection and Tracking Tool

Object-based detection and tracking of atmospheric rivers (ARs) on gridded fields of
vertically integrated water vapour transport (IVT).

AR-DATT detects spatially coherent IVT objects, measures their spherical area, centroid
and equivalent-ellipse geometry, tracks them through time with a global assignment
(distance or overlap cost, optional split and merge lineage), diagnoses landfall over a
user-supplied region and writes metadata-rich tables. The AR definition (length, aspect
ratio, direction) is applied in post-processing, so one run supports many definitions.

The software paper is Valenzuela, Valle and Martinez-Villalobos, *AR-DATT: A lightweight
and extensible object-based framework for Atmospheric River detection, tracking and
landfall diagnostics*, Computers & Geosciences (in preparation). `paper/README.md`
explains how to reproduce its results.

This release (v2.2) is archived at Zenodo, DOI
[10.5281/zenodo.25016147](https://doi.org/10.5281/zenodo.25016147).

The earlier version v1.1 (6 January 2025) lives in
https://github.com/rvalenzuelar/AR-DATT (tag `v1.1`, DOI
[10.5281/zenodo.25012066](https://doi.org/10.5281/zenodo.25012066)).

## Installation

    micromamba create -f environment.yml
    micromamba activate ardatt
    pytest test_ar_datt_v2.py

All 66 tests pass on a correct installation. The tests use synthetic fields and need
no input data.

Requirements: numpy, scipy, pandas, xarray, netCDF4, pyyaml, shapely ≥ 2, fiona,
pyproj. Maps also need matplotlib, cartopy and ultraplot. The ERA5 downloader also needs
gcsfs and zarr.

## Quick start

1. Get monthly IVT files (`ivt_%Y_%m.nc`) with `era5_ivt_download.py` or
   `ERA5_IVT_download.ipynb` (ARCO-ERA5, Google Colab), and place them in `data/`.
2. Edit the period, input file and parameters in a configuration file, for example
   `config_chile.yml`.
3. Run

        python run_ardatt.py config_chile.yml
        python run_ardatt.py config_chile.yml --set detection.ivt_threshold=250 --no-plots
        python run_ardatt.py config_chile.yml --dry-run     # print the resolved configuration

Relative paths in a configuration file are resolved against the folder that holds the
file. Every run writes a per-step objects table (`*_objects.csv`), a track summary
(`*_stats.csv`), a lineage table when lineage is on (`*_lineage.csv`) and the resolved
configuration (`*_config_used.yml`). Each table starts with comment lines that record the AR-DATT version
(`# ar_datt_version: 2.2`), the input files and the full configuration.

## Files

| File | Role |
|---|---|
| `run_ardatt.py` | Command line: `python run_ardatt.py config.yml [--set section.key=value] [--no-plots] [--dry-run]` |
| `ar_datt_run.py` | Configuration (YAML) and experiment loop |
| `ar_datt_core.py` | Detection, tracking and geometry (no file input or output) |
| `ar_datt_io.py` | Reading IVT (magnitude and components) and shapefiles, writing tables |
| `ar_datt_plot.py` | One map per time step |
| `ar_datt_post.py` | Shared post-processing functions (AR criteria, track tables) |
| `postprocess_stats.py` | Track and object statistics from the output tables |
| `postprocess_spatial.py` | Spatial frequency and landfall maps |
| `postprocess_compare.py` | Comparison of several runs (for example, thresholds) |
| `diagnose_ar_datt.py` | Step-by-step timing and memory diagnosis of a configuration |
| `era5_ivt_download.py`, `ERA5_IVT_download.ipynb` | Monthly IVT files from ARCO-ERA5 (Colab, resumable) |
| `ivt_percentile_climatology.py` | Monthly percentile threshold field (Viale et al. 2018 method) |
| `test_ar_datt_v2.py` | Test suite (66 tests) |
| `config_chile.yml`, `config_california.yml` | January 2023 experiments of the paper (Table 2) |
| `config_swsa_era5_ov_th400.yml`, `config_swsa_era5_ov_p85.yml`, `config_swsa_era5_ov_p85_dir.yml` | Southwestern South America examples with a fixed threshold, a p85 threshold field and the v2.2 direction options (Google Drive layout) |
| `shp/` | Continental Chile and California boundaries for landfall |
| `paper/` | Scripts and notebooks for the results of the software paper |

`diagnose_ar_datt.py` reads the IVT magnitude only, so use it with configurations
without the direction options.

## Versions

See `CHANGELOG.md`. The version string in `ar_datt_core.__version__` matches the
release tag and is written to every output table.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
