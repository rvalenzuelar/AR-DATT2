# AR-DATT changelog

## v2.2 release package (2026-12)

First public release of the v2 line, in its own repository. Code identical to the
v2.2 delivery of 2026-11-06. Adds the post-processing scripts and the Chile and
California configurations (unchanged since v2.0 apart from the January 2023 settings),
shapefiles, `environment.yml`, `LICENSE` (MIT), `CITATION.cff` and `paper/` with the
material behind the software paper.

## v2.2 (2026-11-06)

New options for domains reaching the tropics (e.g. 10°N–60°S), where tropical
moisture transport forms large objects that join ("chain") with ARs. **All are
off by default: with the default configuration v2.2 gives exactly the v2.1
results** (checked on a 240-step synthetic sequence with distance and overlap
tracking: every v2.1 column, the lineage and the track summary are identical).

| Option (`detection:`) | What it does | Needs |
|---|---|---|
| `direction_filter`, `min_poleward_ivt` | Removes cells whose poleward IVT component is below the minimum (default 50 kg m⁻¹ s⁻¹) before labelling, so easterly or equatorward transport is cut away from ARs | IVT components |
| `direction_range` | Flags (`passes_direction`) objects whose mean IVT direction (where it comes from) is outside the range. Viale et al. (2018) used `[270, 360]` | IVT components |
| `min_direction_coherence` | Flags objects with less than this area fraction within 45° of their mean direction. Guan & Waliser (2015) used 0.5 | IVT components |
| `split_erosion` | Splits objects joined by thin bridges (erosion by N cells, cells reassigned to the nearest seed, no cell is lost) | nothing new |

New output columns (objects table): `lat_min`, `lat_max` (always filled),
`ivt_dir_mean`, `ivt_poleward_mean`, `dir_coherence`, `passes_direction`,
`ldf_ivt_dir_mean` (filled when the IVT files hold the components).

Input and download:
- `ar_datt_io.open_ivt_dataset` reads the magnitude and, if present, the components
  (`ivt_u`/`ivt_v`, `viwve`/`viwvn`, `p71.162`/`p72.162`, or the ARCO long names).
  it computes the magnitude when only the components are stored.
- **Fix:** v2.1 read a CDS file holding `p71.162` and `p72.162` as eastward IVT.
  It is now read correctly. A file with one component only, or with several
  unrecognised 3-D variables, is refused.
- `era5_ivt_download.py`: `store_vars = "magnitude" | "components" | "both"`.
- `ivt_percentile_climatology.py`: reads component-only files.
- The runner stops before processing when a direction option is set and the files
  hold only the magnitude.

Tests: 66 (53 + 13 new: direction convention, direction statistics, direction mask on
a tropical band and on two ARs joined by equatorward flow, missing components,
landfall direction, splitting, edge and dateline behaviour of the splitting,
component input, the CDS-name fix, and an end-to-end run through the runner).
Each new feature was deliberately broken once to check that the tests detect it.

## v2.1 (2026-10-25)

1. Overlap tracking ranks admissible pairs by intersection over union (fixes tracks
   following fragments, and the smaller parent surviving a merge).
2. Pixel arrays of past detections are released (memory on long runs).
3. Splits counted in one pass (`lineage_dataframe`).
4. `run.threshold_file` / `run.threshold_floor`: monthly threshold field (e.g. p85).
5. Map titles and file names state the threshold actually used.

## v2.0

Dateline-safe geometry, velocity gate, lineage, meteorological orientation,
domain-boundary flags and policies, YAML configuration.
