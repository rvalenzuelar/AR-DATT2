"""
AR-DATT v2.2 -- experiment runner
=================================

Ties the pieces together: read IVT, build the land mask, detect, track, plot,
write tables. One experiment is fully described by a `RunConfig`, which can be
written in Python or read from a YAML file.

Two ways to use it
------------------
From the command line (the usual way)::

    python run_ardatt.py config_california.yml
    python run_ardatt.py config_california.yml --set detection.ivt_threshold=300

From Python, for notebooks and custom experiments::

    from ar_datt_run import RunConfig, run_ardatt
    from ar_datt_core import DetectionConfig
    result = run_ardatt(RunConfig(dates=..., ivt_file=..., shapefile=...,
                                  detection=DetectionConfig(ivt_threshold=300)))
    result.per_step.head()

Nothing is hidden behind the YAML layer: it only builds the same `RunConfig`.

Changes in v2.1
---------------
- Threshold field from a file (`run.threshold_file`, `run.threshold_floor`).
  A NetCDF file with one IVT threshold per calendar month and grid cell, such
  as the monthly 85th percentile of Viale et al. (2018) written by
  `ivt_percentile_climatology.py`, replaces the single value
  `detection.ivt_threshold`. Each time step is detected with the field of its
  calendar month. `Detector.run` already accepted a 2-D threshold; v2.0 just
  offered no way to supply one from a configuration.
- Maps made with a threshold field say so: the title gives the field's name,
  the month and its range (e.g. "p85 field, Jun (231-512 kg m-1 s-1)"), and
  the PNG name carries "thp85" instead of the unused detection.ivt_threshold.

Changes in v2.2
---------------
- IVT files are read with `open_ivt_dataset`; when they hold the eastward and
  northward components (`ivt_u`, `ivt_v`), these are passed to the detector,
  which then fills the direction columns and can apply the v2.2 direction
  options (`detection.direction_filter`, `direction_range`,
  `min_direction_coherence`). Asking for those options with files that hold
  only the magnitude stops the run before any processing.
- `detection.split_erosion` (needs no new data) and the v2.2 detection keys
  are validated here like every other key.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass

import numpy as np
import pandas as pd

from ar_datt_core import (
    __version__ as AR_DATT_VERSION,
    DetectionConfig,
    Detector,
    Tracker,
    TrackingConfig,
    land_mask_from_geometry,
    summarize_tracks,
)
from ar_datt_io import (
    iter_ivt_files,
    load_land_geometry,
    match_lon_convention,
    open_ivt_dataset,
    write_table,
)
from ar_datt_plot import PlotConfig, draw_detected

log = logging.getLogger("ar_datt")


# ======================================================================
# Configuration of one experiment
# ======================================================================
@dataclass
class RunConfig:
    """Everything needed to reproduce one AR-DATT experiment.

    Paths and period
    ----------------
    dates       : the time steps to process (a pandas DatetimeIndex).
    ivt_file    : NetCDF path, optionally with strftime codes for monthly
                  files, e.g. '.../ivt_%Y_%m.nc'.
    shapefile   : coastline / region used for landfall. None = no landfall.
    output_dir  : where CSVs and PNGs are written.
    label       : short name appended to the output file names.

    Land mask
    ---------
    land_min_fraction : 0 = a cell counts as land if any part of it is land;
                  0.5 = at least half the cell. Affects landfall statistics on
                  coarse grids.
    land_subsamples : sample points per cell side used to estimate that
                  fraction.

    Domain filter
    -------------
    png_subdir : folder inside output_dir for the maps, so that one PNG per
                  time step does not bury the result tables. null = write them
                  directly in output_dir.

    domain_filter : "auto" reproduces the v1.1 behaviour of keeping only
                  objects whose centroid lies west of the shapefile's eastern
                  bound (and disables itself on global grids, where "west of"
                  does not partition the domain). A number sets that longitude
                  explicitly; None switches the filter off.

    Threshold field (v2.1)
    ----------------------
    threshold_file : NetCDF with a variable `ivt_threshold(month, lat, lon)`,
                  month = 1..12, on exactly the grid of the IVT files (e.g.
                  written by ivt_percentile_climatology.py). Every time step is
                  detected with the field of its calendar month, and
                  `detection.ivt_threshold` is then NOT used. None = use
                  `detection.ivt_threshold` everywhere (v2.0 behaviour).
    threshold_floor : optional lower bound applied to that field, in
                  kg m-1 s-1. Viale et al. (2018) used none; Guan and Waliser
                  (2015) used 100. None = no floor.

    Algorithm
    ---------
    detection, tracking, plot : the configuration objects of the detection,
                  tracking and plotting stages. See their own docstrings.
    """
    dates: pd.DatetimeIndex
    ivt_file: str
    shapefile: str | None = None
    output_dir: str = "./output/"
    label: str = "run"

    land_min_fraction: float = 0.0
    land_subsamples: int = 4
    domain_filter: str | float | None = "auto"
    png_subdir: str | None = "png"

    threshold_file: str | None = None
    threshold_floor: float | None = None

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)

    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Check everything that can be checked before any data is read.

        Catching a missing file or an impossible parameter here saves the user
        from a crash after minutes of processing.
        """
        problems = []
        if len(self.dates) == 0:
            problems.append("run.dates is empty")
        else:
            first = next(iter(iter_ivt_files(self.dates, self.ivt_file)))[0]
            if not os.path.exists(first):
                problems.append(f"IVT file for the first date does not exist: {first}")
        if self.shapefile and not os.path.exists(self.shapefile):
            problems.append(f"shapefile does not exist: {self.shapefile}")
        if self.threshold_file and not os.path.exists(self.threshold_file):
            problems.append(f"threshold_file does not exist: {self.threshold_file}")
        if self.threshold_floor is not None and self.threshold_floor < 0:
            problems.append("run.threshold_floor must be >= 0 (or null)")
        if self.threshold_floor is not None and not self.threshold_file:
            log.warning("run.threshold_floor is ignored without run.threshold_file")
        if self.detection.smooth_size is not None and self.detection.smooth_size < 1:
            problems.append("detection.smooth_size must be >= 1 (or null)")
        if self.detection.ivt_threshold <= 0:
            problems.append("detection.ivt_threshold must be positive")
        if self.detection.connectivity not in (4, 8):
            problems.append("detection.connectivity must be 4 or 8")
        if self.tracking.cost not in ("distance", "overlap"):
            problems.append("tracking.cost must be 'distance' or 'overlap'")
        if self.tracking.gate not in ("distance", "velocity"):
            problems.append("tracking.gate must be 'distance' or 'velocity'")
        if self.tracking.max_disappeared < 0:
            problems.append("tracking.max_disappeared must be >= 0")
        if self.tracking.boundary_policy not in ("flag", "close"):
            problems.append("tracking.boundary_policy must be 'flag' or 'close'")
        if not 0 <= self.land_min_fraction <= 1:
            problems.append("run.land_min_fraction must be between 0 and 1")
        d = self.detection
        if d.split_erosion is None or int(d.split_erosion) != d.split_erosion or d.split_erosion < 0:
            problems.append("detection.split_erosion must be an integer >= 0")
        if d.min_poleward_ivt is None or d.min_poleward_ivt < 0:
            problems.append("detection.min_poleward_ivt must be >= 0")
        if d.direction_range is not None and (
                len(d.direction_range) != 2
                or not all(0 <= float(x) <= 360 for x in d.direction_range)):
            problems.append("detection.direction_range must be [low, high] in degrees (0-360)")
        if d.min_direction_coherence is not None and not 0 <= d.min_direction_coherence <= 1:
            problems.append("detection.min_direction_coherence must be between 0 and 1")
        if self.needs_components() and len(self.dates):
            first = next(iter(iter_ivt_files(self.dates, self.ivt_file)))[0]
            if os.path.exists(first):
                with open_ivt_dataset(first) as ds:
                    if "ivt_u" not in ds:
                        problems.append(
                            f"the direction options (detection.direction_filter / direction_range / "
                            f"min_direction_coherence) need the IVT components, but {first} holds "
                            f"only the magnitude. Download with store_vars='components' or 'both'.")
        if self.tracking.cost == "overlap" and self.tracking.gate == "velocity":
            log.warning("tracking.gate is ignored when tracking.cost is 'overlap' "
                        "(the overlap criterion has its own gate, min_overlap)")
        if problems:
            raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(problems))

    def needs_components(self) -> bool:
        """Whether the configuration uses the IVT components (v2.2)."""
        d = self.detection
        return bool(d.direction_filter or d.direction_range is not None
                    or d.min_direction_coherence is not None)

    def describe(self) -> str:
        """The fully resolved configuration, defaults included, as text."""
        return to_yaml_text(self)

    def threshold_description(self) -> str:
        """What the detection threshold actually is, in words."""
        if self.threshold_file:
            floor = (f", floor {self.threshold_floor:g} kg m-1 s-1"
                     if self.threshold_floor is not None else ", no floor")
            return f"monthly field from {os.path.basename(self.threshold_file)}{floor}"
        return f"{self.detection.ivt_threshold:g} kg m-1 s-1 everywhere"

    def metadata(self, extra: dict | None = None) -> dict:
        """Flat 'key: value' dictionary written at the top of every CSV."""
        meta = {"tool": "Atmospheric River Detection and Tracking Tool (AR-DATT)",
                "period": f"{self.dates[0]} to {self.dates[-1]} ({len(self.dates)} steps)",
                "ivt_file": self.ivt_file,
                "shapefile": self.shapefile,
                "land_min_fraction": self.land_min_fraction,
                "land_subsamples": self.land_subsamples,
                "domain_filter": self.domain_filter,
                "threshold": self.threshold_description(),
                "threshold_file": self.threshold_file,
                "threshold_floor": self.threshold_floor}
        meta.update({f"detection.{k}": v for k, v in asdict(self.detection).items()})
        if self.threshold_file:
            meta["detection.ivt_threshold"] = "not used (threshold_file)"
        meta.update({f"tracking.{k}": v for k, v in asdict(self.tracking).items()})
        meta.update(extra or {})
        return meta


def png_dir(cfg: "RunConfig") -> str:
    """Where the maps go: a `png` folder inside the output folder by default.

    A month of 6-hourly maps is 120 files; keeping them apart from the four
    result tables makes the output folder readable.
    """
    return (os.path.join(cfg.output_dir, cfg.png_subdir) if cfg.png_subdir
            else cfg.output_dir)


@dataclass
class RunResult:
    """What an experiment produced, for further work in a notebook."""
    tracker: Tracker
    per_step: pd.DataFrame          # one row per track per time step
    summary: pd.DataFrame           # one row per track
    lineage: pd.DataFrame           # one row per track: splits, merges, ending
    files: list                     # paths written
    lat: np.ndarray = None
    lon: np.ndarray = None
    land_mask: np.ndarray = None


# ======================================================================
# Threshold field (v2.1)
# ======================================================================
def load_threshold_field(path: str, lat: np.ndarray, lon: np.ndarray,
                         floor: float | None = None) -> tuple[np.ndarray, str]:
    """Monthly threshold field as a (12, nlat, nlon) array, month 1 first,
    and a short name for it ("p85" when the file records its percentile,
    "field" otherwise), used in map titles and file names.

    The file must hold `ivt_threshold` with dimensions (month, lat/latitude,
    lon/longitude) and months 1..12, on the SAME grid as the IVT files: the
    coordinates are compared, and a mismatch is an error rather than a silent
    regridding. `floor`, if given, is applied as a lower bound.
    """
    import xarray as xr

    with xr.open_dataset(path) as ds:
        if "ivt_threshold" in ds:
            da = ds["ivt_threshold"]
        else:
            names = [n for n in ds.data_vars if ds[n].ndim == 3]
            if len(names) != 1:
                raise ValueError(f"{path}: expected a variable 'ivt_threshold'; found {list(ds.data_vars)}")
            da = ds[names[0]]
        da = da.rename({k: v for k, v in (("latitude", "lat"), ("longitude", "lon"))
                        if k in da.dims})
        missing = {"month", "lat", "lon"} - set(da.dims)
        if missing:
            raise ValueError(f"{path}: threshold field lacks dimension(s) {sorted(missing)}; "
                             f"found {da.dims}")
        da = da.transpose("month", "lat", "lon").sortby("month")
        months = da["month"].values.astype(int)
        if list(months) != list(range(1, 13)):
            raise ValueError(f"{path}: months must be 1..12, found {list(months)}")
        if (da.sizes["lat"] != len(lat) or da.sizes["lon"] != len(lon)
                or not np.allclose(da["lat"].values, lat, atol=1e-4)
                or not np.allclose(da["lon"].values, lon, atol=1e-4)):
            raise ValueError(f"{path}: the threshold grid ({da.sizes['lat']} x {da.sizes['lon']}) "
                             f"is not the IVT grid ({len(lat)} x {len(lon)}); they must match exactly")
        values = da.values.astype(float)
        attrs = dict(da.attrs)
        q = ds.attrs.get("percentile")
    name = f"p{float(q):g}" if q is not None else "field"
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: the threshold field has missing values")
    if floor is not None:
        values = np.maximum(values, floor)
    log.info("Threshold field %s: %s; range %.0f-%.0f kg m-1 s-1%s",
             os.path.basename(path), attrs.get("description", "monthly field"),
             values.min(), values.max(),
             f" (floor {floor:g})" if floor is not None else "")
    return values, name


# ======================================================================
# YAML front end
# ======================================================================
_SECTIONS = {"detection": DetectionConfig, "tracking": TrackingConfig, "plot": PlotConfig}


def _coerce(value, default):
    """Make a YAML value match the type of the dataclass default.

    Needed because YAML 1.1, as implemented by PyYAML, parses '1.2e5' as a
    STRING (an exponent needs an explicit sign to be read as a float). Students
    write 1.2e5 and would otherwise get a confusing failure deep inside numpy.
    Tuples are also restored from the lists that YAML produces.
    """
    if isinstance(value, list):
        # YAML has no tuple; every sequence-valued option here is a fixed pair
        # (latlims, lonlims, figsize).
        return tuple(value)
    if value is None or default is None:
        return value
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, tuple):
        return tuple(value)
    if isinstance(default, float) and isinstance(value, str):
        return float(value)
    if isinstance(default, float) and isinstance(value, int):
        return float(value)
    if isinstance(default, int) and not isinstance(default, bool) and isinstance(value, str):
        return int(float(value))
    return value


def _suggest(key: str, valid) -> str:
    """'did you mean' hint for a misspelled configuration key."""
    import difflib

    near = difflib.get_close_matches(key, list(valid), n=1, cutoff=0.6)
    return f"; did you mean '{near[0]}'?" if near else ""


def _build_section(name: str, cls, data: dict):
    """Build one configuration dataclass from a YAML mapping, strictly.

    Unknown keys raise instead of being ignored: a silent typo in a threshold
    is the single most expensive mistake a user of this tool can make.
    """
    valid = {f.name: f.default for f in fields(cls)}
    kwargs = {}
    for key, value in (data or {}).items():
        if key not in valid:
            raise ValueError(f"Unknown key '{name}.{key}'{_suggest(key, valid)}\n"
                             f"Valid keys in '{name}': {', '.join(sorted(valid))}")
        kwargs[key] = _coerce(value, valid[key])
    return cls(**kwargs)


def config_from_dict(data: dict, base_dir: str = "") -> RunConfig:
    """Build a `RunConfig` from a nested dictionary (as parsed from YAML).

    Relative paths are resolved against `base_dir`, normally the folder holding
    the config file, so a config works regardless of the directory the user
    runs the command from. '~' is expanded.
    """
    unknown = set(data) - ({"run"} | set(_SECTIONS))
    if unknown:
        raise ValueError(f"Unknown top-level section(s): {sorted(unknown)}. "
                         f"Expected: run, {', '.join(_SECTIONS)}")
    for name in ("run", *_SECTIONS):
        section = data.get(name)
        if section is not None and not isinstance(section, dict):
            raise ValueError(f"Section '{name}' must be a mapping of key: value pairs, "
                             f"got {type(section).__name__}. Check the indentation.")

    run = dict(data.get("run") or {})
    dates_spec = run.pop("dates", None)
    if not isinstance(dates_spec, dict) or not {"start", "end"} <= set(dates_spec):
        raise ValueError("run.dates must be a mapping with 'start', 'end' and "
                         "optionally 'freq', e.g.\n"
                         "  dates: {start: '2023-01-01 00:00', end: '2023-01-02 00:00', freq: '1h'}")
    dates = pd.date_range(dates_spec["start"], dates_spec["end"],
                          freq=dates_spec.get("freq", "6h"))

    def resolve(p):
        if not p:
            return p
        p = os.path.expanduser(str(p))
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base_dir, p))

    valid_run = {f.name: f.default for f in fields(RunConfig)
                 if f.name not in _SECTIONS and f.name != "dates"}
    kwargs = {}
    for key, value in run.items():
        if key not in valid_run:
            raise ValueError(f"Unknown key 'run.{key}'{_suggest(key, valid_run)}\n"
                             f"Valid keys in 'run': dates, {', '.join(sorted(valid_run))}")
        kwargs[key] = _coerce(value, valid_run[key])
    if kwargs.get("threshold_floor") is not None:
        kwargs["threshold_floor"] = float(kwargs["threshold_floor"])
    for key in ("ivt_file", "shapefile", "output_dir", "threshold_file"):
        if key in kwargs:
            kwargs[key] = resolve(kwargs[key])
    if "ivt_file" not in kwargs:
        raise ValueError("run.ivt_file is required")

    return RunConfig(dates=dates,
                     **kwargs,
                     **{name: _build_section(name, cls, data.get(name))
                        for name, cls in _SECTIONS.items()})


def apply_overrides(data: dict, overrides) -> dict:
    """Apply command-line '--set section.key=value' items to a config dict.

    Values are parsed as YAML, so 300, 0.5, true, null and [−80, 0] all work.
    Overrides are recorded in the saved configuration, so a sweep stays
    reproducible.
    """
    import yaml

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects section.key=value, got '{item}'")
        dotted, raw = item.split("=", 1)
        parts = dotted.strip().split(".")
        if len(parts) != 2:
            raise ValueError(f"--set expects section.key=value, got '{dotted}'. "
                             f"Sections: run, {', '.join(_SECTIONS)}")
        section, key = parts
        data.setdefault(section, {})[key] = yaml.safe_load(raw)
        log.info("Override: %s.%s = %r", section, key, data[section][key])
    return data


def _strict_loader():
    """A YAML loader that refuses duplicate keys.

    Plain YAML silently keeps the last of two identical keys, so a user who
    copies a block and ends up with two `run:` sections loses the first one
    without any message. That failure is invisible and expensive, so it is
    made an error here.
    """
    import yaml

    class StrictLoader(yaml.SafeLoader):
        pass

    def no_duplicates(loader, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.YAMLError(
                    f"duplicate key '{key}' at line {key_node.start_mark.line + 1}; "
                    f"YAML would silently keep only the last one")
            seen.add(key)
        return yaml.SafeLoader.construct_mapping(loader, node, deep=deep)

    StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
                                 no_duplicates)
    return StrictLoader


def load_config(path: str, overrides=None) -> RunConfig:
    """Read a YAML config file, apply --set overrides, and validate it."""
    import yaml

    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = yaml.load(f, Loader=_strict_loader()) or {}
        except yaml.YAMLError as err:
            raise ValueError(f"{path} is not valid YAML:\n{err}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping with sections "
                         f"'run', 'detection', 'tracking', 'plot'")
    cfg = config_from_dict(apply_overrides(data, overrides),
                           base_dir=os.path.dirname(os.path.abspath(path)))
    cfg.validate()
    log.info("Configuration file: %s", os.path.abspath(path))
    return cfg


def to_yaml_text(cfg: RunConfig) -> str:
    """Serialize a fully resolved `RunConfig` back to YAML text."""
    import yaml

    def plain(value):
        if is_dataclass(value):
            return {k: plain(v) for k, v in asdict(value).items()}
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        return value

    freq = getattr(cfg.dates, "freqstr", None)
    data = {"run": {"dates": {"start": str(cfg.dates[0]), "end": str(cfg.dates[-1]),
                              **({"freq": freq} if freq else {})}}}
    for f in fields(cfg):
        if f.name in ("dates",) or f.name in _SECTIONS:
            continue
        data["run"][f.name] = plain(getattr(cfg, f.name))
    for name in _SECTIONS:
        data[name] = plain(getattr(cfg, name))
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)


# ======================================================================
# The experiment
# ======================================================================
def run_ardatt(cfg: RunConfig, write_outputs: bool = True, max_steps: int | None = None) -> RunResult:
    """Run one full AR-DATT experiment and return its results.

    Sequence
    --------
    1. Validate the configuration and load the coastline.
    2. Open each monthly IVT file once; build the detector from the first
       file's grid (cell areas, land mask and longitude periodicity are
       properties of the grid, so they are computed once), and load the
       monthly threshold field if one is configured.
    3. For every requested time step: detect objects (with the threshold field
       of that calendar month, if any), update the tracker, and optionally
       draw the map.
    4. Write the three result tables plus the resolved configuration.

    `max_steps` limits the number of time steps (used by --dry-run), and
    `write_outputs=False` keeps everything in memory, which is convenient in a
    notebook.
    """
    cfg.validate()
    log.info("Detection: threshold=%s | smooth=%s | min_area=%g km2",
             cfg.threshold_description(), cfg.detection.smooth_size, cfg.detection.min_area_km2)
    d = cfg.detection
    if d.direction_filter or d.split_erosion or d.direction_range or d.min_direction_coherence:
        log.info("v2.2 options: direction_filter=%s (min poleward %g) | direction_range=%s | "
                 "min_direction_coherence=%s | split_erosion=%s", d.direction_filter,
                 d.min_poleward_ivt, d.direction_range, d.min_direction_coherence, d.split_erosion)
    log.info("Tracking: cost=%s | gate=%s (%g km, %g km/h) | lineage=%s | boundary=%s",
             cfg.tracking.cost, cfg.tracking.gate, cfg.tracking.max_distance_km,
             cfg.tracking.max_speed_km_h, cfg.tracking.lineage, cfg.tracking.boundary_policy)
    log.info("Period: %s to %s (%d steps) | output: %s%s",
             cfg.dates[0], cfg.dates[-1], len(cfg.dates), os.path.abspath(cfg.output_dir),
             f" (maps in {cfg.png_subdir}/)" if cfg.plot.make_plots and cfg.png_subdir else "")
    land_geom = load_land_geometry(cfg.shapefile) if cfg.shapefile else None

    tracker = Tracker(cfg.tracking)
    detector = None
    land_mask = None
    grid = None
    thr_by_month = None
    thr_name = None
    files: list = []
    n_done = 0

    for ncfile, wanted in iter_ivt_files(cfg.dates, cfg.ivt_file):
        if max_steps is not None and n_done >= max_steps:
            break
        log.info("Opening %s", ncfile)
        with open_ivt_dataset(ncfile) as ivt_ds:
            ivt_3d = ivt_ds["ivt"]
            has_components = "ivt_u" in ivt_ds
            if cfg.needs_components() and not has_components:
                raise ValueError(f"{ncfile} holds no IVT components, needed by the "
                                 f"direction options")
            lat = ivt_3d["lat"].values
            lon = ivt_3d["lon"].values

            # --- grid-dependent set-up, done once ----------------------
            if detector is None:
                if land_geom is not None:
                    land_geom = match_lon_convention(land_geom, lon)
                    land_mask = land_mask_from_geometry(
                        land_geom, lat, lon,
                        min_fraction=cfg.land_min_fraction, n_sub=cfg.land_subsamples)
                    log.info("Land mask: %d grid cells", int(land_mask.sum()))
                    if not land_mask.any():
                        log.warning("Land mask is empty: the shapefile does not overlap "
                                    "the IVT grid (check the longitude convention and the CRS)")
                detector = Detector(lat, lon, cfg.detection, land_mask=land_mask)
                grid = (lat, lon)
                if cfg.threshold_file:
                    thr_by_month, thr_name = load_threshold_field(
                        cfg.threshold_file, lat, lon, floor=cfg.threshold_floor)

                # The v1.1 "upstream of the coast" filter, applied only where
                # it is meaningful: on a periodic global grid "west of" does
                # not partition the domain.
                if cfg.domain_filter == "auto":
                    if detector.lon_periodic:
                        log.info("Global (periodic) longitude grid: objects crossing the "
                                 "dateline are handled as single objects; domain filter off")
                    elif land_geom is not None:
                        cfg.detection.centroid_lon_max = float(land_geom.bounds[2])
                        log.info("Domain filter: keeping centroids west of %.2f deg",
                                 cfg.detection.centroid_lon_max)
                elif cfg.domain_filter is not None:
                    cfg.detection.centroid_lon_max = float(cfg.domain_filter)
                    log.info("Domain filter: keeping centroids west of %.2f deg",
                             cfg.detection.centroid_lon_max)
            elif not (np.array_equal(lat, grid[0]) and np.array_equal(lon, grid[1])):
                raise ValueError(f"{ncfile} is on a different grid than the first file; "
                                 f"AR-DATT needs one common grid for the whole period")

            # --- time steps present in this file -----------------------
            file_times = pd.DatetimeIndex(ivt_3d["time"].values)
            missing = wanted.difference(file_times)
            if len(missing):
                log.warning("%d requested time step(s) are not in %s (e.g. %s); skipped",
                            len(missing), os.path.basename(ncfile), missing[0])

            for time in wanted.intersection(file_times):
                if max_steps is not None and n_done >= max_steps:
                    break
                threshold = (thr_by_month[time.month - 1] if thr_by_month is not None
                             else None)
                comps = ({"ivt_u": ivt_ds["ivt_u"].sel(time=time).values,
                          "ivt_v": ivt_ds["ivt_v"].sel(time=time).values}
                         if has_components else {})
                detections, labels = detector.run(ivt_3d.sel(time=time).values, time=time,
                                                  threshold=threshold, **comps)
                tracker.update(detections)
                n_done += 1
                log.info("%s  objects: %d  landfalling: %d  tracks so far: %d",
                         f"{time:%Y-%m-%d %H}UTC", len(detections),
                         sum(d.landfall for d in detections), len(tracker.tracks))

                if cfg.plot.make_plots:
                    track_of_label = {t.last.label: t.id for t in tracker.tracks
                                      if t.last.time == time}
                    thr_label = thr_tag = None          # fixed threshold: v2.0 title
                    if threshold is not None:
                        floor = (f", floor {cfg.threshold_floor:g}"
                                 if cfg.threshold_floor is not None else "")
                        thr_label = (f"{thr_name} field, {time:%b} ({threshold.min():.0f}-"
                                     f"{threshold.max():.0f} kg m-1 s-1{floor})")
                        thr_tag = thr_name
                    files.append(draw_detected(time, lat, lon, labels, detections,
                                               track_of_label, land_mask, cfg.detection,
                                               cfg.plot, png_dir(cfg),
                                               threshold_label=thr_label,
                                               threshold_tag=thr_tag))

    per_step = tracker.to_dataframe()
    summary = summarize_tracks(per_step) if not per_step.empty else pd.DataFrame()
    lineage = tracker.lineage_dataframe() if tracker.tracks else pd.DataFrame()

    if write_outputs:
        files += write_result_tables(cfg, per_step, summary, lineage,
                                     extra_metadata={"steps_processed": n_done,
                                                     "grid_shape": f"{len(grid[0])}x{len(grid[1])}"
                                                     if grid else "n/a"})
    if not per_step.empty and "touches_boundary" in per_step:
        n_truncated = int(per_step["touches_boundary"].sum())
        if n_truncated:
            edges = "".join(sorted(set("".join(per_step["boundary_edges"].astype(str)))))
            log.warning("%d of %d detections touch the edge of the domain (%s): their "
                        "centroid, shape and statistics describe only the part inside it. "
                        "Use the *_interior_* columns of the summary for propagation.",
                        n_truncated, len(per_step), edges)
    if per_step.empty:
        log.warning("No objects were detected in this period")
    return RunResult(tracker=tracker, per_step=per_step, summary=summary, lineage=lineage,
                     files=files, lat=grid[0] if grid else None,
                     lon=grid[1] if grid else None, land_mask=land_mask)


def write_result_tables(cfg: RunConfig, per_step, summary, lineage,
                        extra_metadata: dict | None = None) -> list:
    """Write the three CSVs plus the exact configuration used.

    File names carry the period, the threshold and the run label, so results
    from different experiments never overwrite each other. With a threshold
    field the name says 'thres_field' (the field itself is named in the
    metadata of every table).
    """
    fmt = "%Y%m%d%H"
    thres = "field" if cfg.threshold_file else f"{cfg.detection.ivt_threshold:g}"
    stem = (f"run_{cfg.dates[0].strftime(fmt)}_{cfg.dates[-1].strftime(fmt)}"
            f"_thres_{thres}_{cfg.label}")
    meta = cfg.metadata(extra_metadata)
    written = []

    if not per_step.empty:
        written.append(write_table(summary, os.path.join(cfg.output_dir, f"{stem}_stats.csv"),
                                   {**meta, "content": "along-time statistics per track"}))
        written.append(write_table(per_step, os.path.join(cfg.output_dir, f"{stem}_objects.csv"),
                                   {**meta, "content": "per time step statistics per track"}))
        if cfg.tracking.lineage:
            written.append(write_table(lineage, os.path.join(cfg.output_dir, f"{stem}_lineage.csv"),
                                       {**meta, "content": "track lineage: genesis/split/merge"}))

    # The resolved configuration, defaults and overrides included: this file
    # alone is enough to repeat the run.
    used = os.path.join(cfg.output_dir, f"{stem}_config_used.yml")
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(used, "w", encoding="utf-8") as f:
        f.write(f"# Configuration actually used by AR-DATT {AR_DATT_VERSION}\n")
        f.write(f"# Rerun with: python run_ardatt.py {os.path.basename(used)}\n")
        f.write(to_yaml_text(cfg))
    log.info("Wrote %s", used)
    written.append(used)
    return written


def setup_logging(verbose: bool = True) -> None:
    """Configure logging for a command-line run (never done on import)."""
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
