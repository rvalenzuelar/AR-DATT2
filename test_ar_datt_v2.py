"""Tests for AR-DATT v2.x: dateline handling, velocity gating, lineage,
orientation convention, general detection behaviour, the v2.1 tracking fixes
(section 6), and the v2.2 options: IVT direction, latitude extent, splitting by
erosion, component input and the runner (section 7).

Run with:  pytest test_ar_datt_v2.py -q
"""
import numpy as np
import pandas as pd
import pytest

from ar_datt_core import (
    Detection, DetectionConfig, Detector, R_EARTH_KM, Track, Tracker, TrackingConfig,
    azimuthal_equidistant_km, axial_mean_deg, cell_area_km2, interior_motion,
    shape_metrics, spherical_centroid, summarize_tracks,
)

LAT = np.arange(60, -60.01, -0.5)
LON_GLOBAL = np.arange(-180, 179.99, 0.5)
LON_REGIONAL = np.arange(-180, -59.99, 0.5)


def band(lon, lat, lon_c, lat_c, azimuth, L=1500, W=250, amp=600):
    LONg, LATg = np.meshgrid(lon, lat)
    x, y = azimuthal_equidistant_km(LATg, LONg, lat_c, lon_c)
    th = np.deg2rad(azimuth)
    u = x * np.sin(th) + y * np.cos(th)
    v = x * np.cos(th) - y * np.sin(th)
    return 100 + amp * np.exp(-(u / L) ** 2 - (v / W) ** 2)


def mkdet(lon, lat, time, pixels=None, label=1):
    return Detection(time=time, label=label, centroid_lon=lon, centroid_lat=lat,
                     area_km2=1e6, length_km=1e3, width_km=1e2, aspect_ratio=10,
                     orientation_deg=90, ivt_max=500, ivt_min=250, ivt_mean=300,
                     ivt_median=300, passes_geometry=True,
                     pixels=np.asarray(pixels if pixels is not None else [], int))


# ---------------------------------------------------------------- 1. dateline
def test_periodicity_detected():
    assert Detector(LAT, LON_GLOBAL, DetectionConfig()).lon_periodic
    assert not Detector(LAT, LON_REGIONAL, DetectionConfig()).lon_periodic
    lon360 = np.arange(0, 359.99, 0.5)
    assert Detector(LAT, lon360, DetectionConfig()).lon_periodic


def test_spherical_centroid_across_dateline():
    lon, lat = spherical_centroid([0, 0], [170, -170], [1, 1])
    assert abs(abs(lon) - 180) < 1e-6 and abs(lat) < 1e-9


def test_dateline_object_is_single_and_metrics_match_rotated_case():
    """An AR at the dateline must give the same metrics as the same AR
    elsewhere; only the centroid longitude differs by the rotation."""
    det = Detector(LAT, LON_GLOBAL, DetectionConfig(ivt_threshold=250), None)
    on_seam, _ = det.run(band(LON_GLOBAL, LAT, 180.0, 35, 60), time=0)
    away, _ = det.run(band(LON_GLOBAL, LAT, 0.0, 35, 60), time=0)
    assert len(on_seam) == 1 and len(away) == 1
    a, b = on_seam[0], away[0]
    assert a.crosses_dateline and not b.crosses_dateline
    assert abs(abs(a.centroid_lon) - 180) < 0.3
    assert a.centroid_lat == pytest.approx(b.centroid_lat, abs=1e-6)
    assert a.area_km2 == pytest.approx(b.area_km2, rel=1e-3)
    assert a.length_km == pytest.approx(b.length_km, rel=1e-3)
    assert a.aspect_ratio == pytest.approx(b.aspect_ratio, rel=1e-3)
    assert a.orientation_deg == pytest.approx(b.orientation_deg, abs=0.2)


def test_non_periodic_grid_does_not_wrap():
    """On a regional grid the two edges must NOT be joined."""
    lon = np.arange(-180, -59.99, 0.5)
    f = band(lon, LAT, -179.0, 0, 0, L=400, W=400) + band(lon, LAT, -61.0, 0, 0, L=400, W=400)
    d = Detector(LAT, lon, DetectionConfig(ivt_threshold=250))
    dets, _ = d.run(f, time=0)
    assert len(dets) == 2


def test_centroid_reported_in_grid_convention():
    lon360 = np.arange(0, 359.99, 0.5)
    d = Detector(LAT, lon360, DetectionConfig(ivt_threshold=250))
    dets, _ = d.run(band(lon360, LAT, 180.0, 35, 60), time=0)
    assert 0 <= dets[0].centroid_lon <= 360


def test_long_ar_length_accurate_in_tangent_plane():
    """A 3000 km AR must report ~3000 km, not a cos(lat)-distorted value."""
    d = Detector(LAT, LON_GLOBAL, DetectionConfig(ivt_threshold=250))
    for lat_c in (10, 45, -35):
        for az in (30, 90, 150):
            dets, _ = d.run(band(LON_GLOBAL, LAT, -100, lat_c, az, L=1500, W=250), time=0)
            # 4*sqrt(var) of a Gaussian band truncated at the threshold
            assert dets[0].length_km == pytest.approx(3537, rel=0.05)
            assert dets[0].aspect_ratio == pytest.approx(6.0, rel=0.05)


# ------------------------------------------------------------- 4. orientation
@pytest.mark.parametrize("azimuth", [0, 20, 45, 60, 90, 120, 135, 160])
def test_orientation_meteorological_convention(azimuth):
    d = Detector(LAT, LON_GLOBAL, DetectionConfig(ivt_threshold=250))
    dets, _ = d.run(band(LON_GLOBAL, LAT, -100, -35, azimuth), time=0)
    # axial difference: 0 and 180 are the same axis
    diff = (dets[0].orientation_deg - azimuth + 90) % 180 - 90
    assert abs(diff) < 0.5


def test_orientation_cardinal_directions():
    """0 = N-S axis, 90 = E-W axis; 270 and 180 fold onto 90 and 0."""
    d = Detector(LAT, LON_GLOBAL, DetectionConfig(ivt_threshold=250))
    ns, _ = d.run(band(LON_GLOBAL, LAT, -100, 0, 0), time=0)          # north-south
    ew, _ = d.run(band(LON_GLOBAL, LAT, -100, 0, 90), time=0)         # east-west
    assert abs((ns[0].orientation_deg + 90) % 180 - 90) < 0.5     # N-S axis -> 0
    assert ew[0].orientation_deg == pytest.approx(90, abs=0.5)    # E-W axis -> 90
    s180, _ = d.run(band(LON_GLOBAL, LAT, -100, 0, 180), time=0)
    w270, _ = d.run(band(LON_GLOBAL, LAT, -100, 0, 270), time=0)
    assert abs((s180[0].orientation_deg + 90) % 180 - 90) < 0.5
    assert w270[0].orientation_deg == pytest.approx(90, abs=0.5)


def test_axial_mean():
    assert axial_mean_deg([179, 1]) == pytest.approx(0, abs=1e-6)
    assert axial_mean_deg([80, 100]) == pytest.approx(90, abs=1e-6)


# ---------------------------------------------------------- 2. velocity gate
def _run_sampling(freq_hours, gate, **kw):
    """Same physical AR moving at 60 km/h, sampled at different intervals."""
    cfg = TrackingConfig(cost="distance", gate=gate, **kw)
    tr = Tracker(cfg)
    t0 = pd.Timestamp("2023-01-01")
    km_per_deg = 111.32 * np.cos(np.deg2rad(35))
    for k in range(4):
        dlon = 60.0 * freq_hours * k / km_per_deg      # 60 km/h eastward
        tr.update([mkdet(-120 + dlon, -35, t0 + pd.Timedelta(hours=freq_hours * k))])
    return tr


def test_velocity_gate_invariant_to_sampling():
    for freq in (1, 3, 6, 12):
        tr = _run_sampling(freq, "velocity", max_speed_km_h=70)
        assert len(tr.tracks) == 1, f"{freq}h sampling broke the track"
        assert len(tr.tracks[0].detections) == 4


def test_distance_gate_depends_on_sampling():
    """The same fixed-distance gate keeps the track at 3 h and loses it at 12 h."""
    assert len(_run_sampling(3, "distance", max_distance_km=400).tracks) == 1
    assert len(_run_sampling(12, "distance", max_distance_km=400).tracks) == 4


def test_velocity_gate_rejects_too_fast():
    tr = _run_sampling(6, "velocity", max_speed_km_h=30)   # AR moves at 60 km/h
    assert len(tr.tracks) == 4


def test_velocity_gate_widens_after_a_missed_step():
    """A track missing one step may have travelled twice as far."""
    tr = Tracker(TrackingConfig(gate="velocity", max_speed_km_h=70, max_disappeared=1))
    t0 = pd.Timestamp("2023-01-01")
    km_per_deg = 111.32
    tr.update([mkdet(0, 0, t0)])
    tr.update([])                                          # missed step
    tr.update([mkdet(2 * 6 * 60.0 / km_per_deg, 0, t0 + pd.Timedelta(hours=12))])
    assert len(tr.tracks) == 1 and len(tr.tracks[0].detections) == 2


def test_optimal_assignment_beats_greedy():
    """Track 0 must not steal the detection that belongs to track 1."""
    tr = Tracker(TrackingConfig(gate="distance", max_distance_km=800))
    t0 = pd.Timestamp("2023-01-01")
    tr.update([mkdet(0, 0, t0), mkdet(4, 0, t0)])
    tr.update([mkdet(3, 0, t0 + pd.Timedelta(hours=6)),
               mkdet(7, 0, t0 + pd.Timedelta(hours=6))])
    assert len(tr.tracks) == 2
    assert [round(d.centroid_lon) for d in tr.tracks[0].detections] == [0, 3]
    assert [round(d.centroid_lon) for d in tr.tracks[1].detections] == [4, 7]


def test_disappeared_counts_consecutive_misses():
    tr = Tracker(TrackingConfig(gate="distance", max_distance_km=500, max_disappeared=1))
    t0 = pd.Timestamp("2023-01-01")
    tr.update([mkdet(0, 0, t0)])
    tr.update([])                                                  # miss 1
    tr.update([mkdet(0, 0, t0 + pd.Timedelta(hours=12))])          # match -> reset
    tr.update([])                                                  # miss 1 again
    assert tr.tracks[0].disappeared == 1 and tr.tracks[0].active


# ------------------------------------------------------------ 3. split/merge
def test_split_tagged_with_parent():
    cfg = TrackingConfig(cost="overlap", min_overlap=0.5, lineage=True,
                         lineage_min_overlap=0.2)
    tr = Tracker(cfg)
    t0 = pd.Timestamp("2023-01-01")
    parent = np.arange(0, 100)
    tr.update([mkdet(0, 0, t0, pixels=parent)])
    # parent splits into a big piece (kept by the track) and a fragment
    big, frag = np.arange(0, 70), np.arange(70, 100)
    tr.update([mkdet(0, 0, t0 + pd.Timedelta(hours=6), pixels=big),
               mkdet(5, 0, t0 + pd.Timedelta(hours=6), pixels=frag)])
    assert len(tr.tracks) == 2
    child = tr.tracks[1]
    assert child.detections[0].event == "split"
    assert child.parent_track_ids == (0,)
    assert tr.tracks[0].detections[1].event == "continuation"
    lin = tr.lineage_dataframe().set_index("track_id")
    assert lin.loc[0, "n_splits_from_this_track"] == 1
    assert lin.loc[1, "origin"] == "split"


def test_merge_tagged_and_absorbed_track_closed():
    cfg = TrackingConfig(cost="overlap", min_overlap=0.5, lineage=True,
                         lineage_min_overlap=0.2)
    tr = Tracker(cfg)
    t0 = pd.Timestamp("2023-01-01")
    a, b = np.arange(0, 100), np.arange(100, 140)
    tr.update([mkdet(0, 0, t0, pixels=a), mkdet(5, 0, t0, pixels=b)])
    merged = np.arange(0, 140)
    tr.update([mkdet(2, 0, t0 + pd.Timedelta(hours=6), pixels=merged)])
    survivor = tr.tracks[0]
    absorbed = tr.tracks[1]
    assert survivor.last.event == "merge"
    assert set(survivor.last.parent_track_ids) == {0, 1}
    assert not absorbed.active and absorbed.end_reason == "merged into 0"
    assert len(tr.tracks) == 2          # no spurious new track


def test_lineage_off_by_default():
    tr = Tracker(TrackingConfig(cost="overlap", min_overlap=0.5))
    t0 = pd.Timestamp("2023-01-01")
    tr.update([mkdet(0, 0, t0, pixels=np.arange(0, 100))])
    tr.update([mkdet(0, 0, t0 + pd.Timedelta(hours=6), pixels=np.arange(0, 70)),
               mkdet(5, 0, t0 + pd.Timedelta(hours=6), pixels=np.arange(70, 100))])
    assert tr.tracks[1].detections[0].event == "genesis"
    assert tr.tracks[1].parent_track_ids == ()


def test_no_lineage_when_objects_do_not_overlap():
    cfg = TrackingConfig(cost="overlap", min_overlap=0.5, lineage=True)
    tr = Tracker(cfg)
    t0 = pd.Timestamp("2023-01-01")
    tr.update([mkdet(0, 0, t0, pixels=np.arange(0, 100))])
    tr.update([mkdet(0, 0, t0 + pd.Timedelta(hours=6), pixels=np.arange(0, 100)),
               mkdet(80, 0, t0 + pd.Timedelta(hours=6), pixels=np.arange(500, 600))])
    assert tr.tracks[1].detections[0].event == "genesis"


# ------------------------------------------------------------------- general
def test_cell_area_sums_to_sphere():
    glat = np.arange(89.875, -90, -0.25)
    glon = np.arange(0, 360, 0.25)
    total = cell_area_km2(glat, glon).sum()
    assert total == pytest.approx(4 * np.pi * R_EARTH_KM**2, rel=1e-5)


def test_statistics_come_from_raw_field_and_ignore_nan():
    lat = np.arange(10, -10.01, -0.5)
    lon = np.arange(-120, -99.99, 0.5)
    f = band(lon, lat, -110, 0, 45, L=600, W=600)
    f[0, 0] = np.nan
    d = Detector(lat, lon, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    dets, _ = d.run(f, time=0)
    assert dets[0].ivt_min >= 250
    assert np.isfinite([dets[0].ivt_max, dets[0].ivt_mean, dets[0].ivt_median]).all()


def test_geometry_criteria_flag_not_filter():
    lat = np.arange(10, -10.01, -0.5)
    lon = np.arange(-120, -99.99, 0.5)
    f = band(lon, lat, -110, 0, 45, L=400, W=400)          # round blob
    d = Detector(lat, lon, DetectionConfig(ivt_threshold=250, min_area_km2=0,
                                           min_aspect_ratio=2, min_length_km=2000))
    dets, _ = d.run(f, time=0)
    assert len(dets) == 1 and dets[0].passes_geometry is False


def test_2d_threshold_field():
    lat = np.arange(10, -10.01, -0.5)
    lon = np.arange(-120, -99.99, 0.5)
    f = band(lon, lat, -110, 0, 45, L=600, W=600)
    d = Detector(lat, lon, DetectionConfig(min_area_km2=0))
    n_low = len(d.run(f, time=0, threshold=np.full(f.shape, 200.0))[0])
    n_high = len(d.run(f, time=0, threshold=np.full(f.shape, 800.0))[0])
    assert n_low == 1 and n_high == 0


def test_shape_metrics_small_object_returns_nan():
    lon0, lat0, L, W, asp, ori = shape_metrics([0, 1], [10, 11], [1, 1])
    assert np.isfinite([lon0, lat0]).all() and np.isnan([L, W, asp, ori]).all()


def test_empty_update_is_safe():
    tr = Tracker(TrackingConfig())
    tr.update([])
    assert tr.tracks == []
    assert tr.to_dataframe().empty


# ------------------------------------- 3b. lineage end-to-end via the Detector
def _blobs(lat, lon, boxes, value=500.0):
    """IVT field with rectangular objects given as (lat0, lat1, lon0, lon1)."""
    f = np.full((lat.size, lon.size), 100.0)
    for la0, la1, lo0, lo1 in boxes:
        iy = (lat >= min(la0, la1)) & (lat <= max(la0, la1))
        ix = (lon >= lo0) & (lon <= lo1)
        f[np.ix_(iy, ix)] = value
    return f


def test_merge_and_split_end_to_end():
    lat = np.arange(-20, -50.01, -0.5)
    lon = np.arange(-120, -69.99, 0.5)
    det = Detector(lat, lon, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    trk = Tracker(TrackingConfig(cost="overlap", min_overlap=0.3, lineage=True,
                                 lineage_min_overlap=0.2, max_disappeared=0))
    t0 = pd.Timestamp("2023-01-01")
    steps = [
        [(-25, -30, -110, -100), (-35, -40, -110, -100)],   # two separate ARs
        [(-25, -40, -110, -100)],                           # they merge
        [(-25, -30, -110, -100), (-35, -40, -110, -100)],   # and split again
    ]
    for k, boxes in enumerate(steps):
        dets, _ = det.run(_blobs(lat, lon, boxes), time=t0 + pd.Timedelta(hours=6 * k))
        trk.update(dets)

    df = trk.to_dataframe()
    events = df.groupby("track_id")["event"].apply(list).to_dict()
    lineage = trk.lineage_dataframe().set_index("track_id")

    # one detection was tagged as a merge, with two parent tracks
    merged = df[df.event == "merge"]
    assert len(merged) == 1
    assert len(merged.iloc[0]["parent_track_ids"].split()) == 2
    # exactly one track was absorbed
    absorbed = lineage[lineage.end_reason.str.startswith("merged into")]
    assert len(absorbed) == 1
    # and one new track was born as a split of the merged one
    born = lineage[lineage.origin == "split"]
    assert len(born) == 1
    assert lineage.loc[int(born.parent_track_ids.iloc[0]), "n_splits_from_this_track"] == 1
    assert all(e in {"genesis", "continuation", "split", "merge"} for v in events.values() for e in v)


# --------------------------------------- 5. domain boundary (truncated objects)
LON_REG = np.arange(-110, -59.99, 0.5)      # regional: eastern edge at -60
LAT_REG = np.arange(-20, -60.01, -0.5)      # descending


def _exiting_ar(step, lon_c0=-112, speed_deg=4.5):
    """An AR that enters through the western edge and leaves through the east."""
    return band(LON_REG, LAT_REG, lon_c0 + speed_deg * step, -45, 80, L=700, W=260)


def test_interior_object_is_not_flagged():
    d = Detector(LAT_REG, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    dets, _ = d.run(band(LON_REG, LAT_REG, -85, -40, 80, L=700, W=260), time=0)
    assert dets[0].touches_boundary is False
    assert dets[0].boundary_edges == ""


@pytest.mark.parametrize("lon_c, lat_c, expected", [
    (-61, -40, "E"),        # eastern edge
    (-109, -40, "W"),       # western edge
    (-85, -21, "N"),        # northern edge (latitude descending)
    (-85, -59, "S"),        # southern edge
    (-61, -21, "NE"),       # corner
])
def test_boundary_edges_named_geographically(lon_c, lat_c, expected):
    d = Detector(LAT_REG, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    dets, _ = d.run(band(LON_REG, LAT_REG, lon_c, lat_c, 80, L=700, W=400), time=0)
    assert dets[0].boundary_edges == expected
    assert dets[0].touches_boundary is True


def test_boundary_edges_with_ascending_latitude():
    lat_up = LAT_REG[::-1]
    d = Detector(lat_up, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    dets, _ = d.run(band(LON_REG, lat_up, -85, -21, 80, L=700, W=400), time=0)
    assert dets[0].boundary_edges == "N"


def test_longitude_edges_are_not_boundaries_on_a_global_grid():
    d = Detector(LAT, LON_GLOBAL, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    dets, _ = d.run(band(LON_GLOBAL, LAT, 180.0, 35, 60), time=0)
    assert dets[0].crosses_dateline is True
    assert "E" not in dets[0].boundary_edges and "W" not in dets[0].boundary_edges


def test_truncation_biases_the_apparent_motion():
    """The centroid of a clipped object slows: interior-only motion must not."""
    d = Detector(LAT_REG, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    tr = Tracker(TrackingConfig(gate="velocity", max_speed_km_h=200))
    t0 = pd.Timestamp("2023-06-01")
    for k in range(13):
        dets, _ = d.run(_exiting_ar(k), time=t0 + pd.Timedelta(hours=6 * k))
        tr.update(dets)
    df = tr.to_dataframe()
    assert df["touches_boundary"].any() and not df["touches_boundary"].all()

    # true speed: 4.5 deg / 6 h at 45 S
    truth = 4.5 * 111.32 * np.cos(np.deg2rad(45)) / 6
    s = summarize_tracks(df).iloc[0]
    assert s["mean_speed_interior_km_h"] == pytest.approx(truth, rel=0.05)
    assert s["mean_speed_km_h"] < 0.9 * truth          # the naive value is biased low
    assert s["steps_at_boundary"] > 0
    assert set(s["edges_touched"]) == {"E", "W"}


def test_truncated_steps_shrink_the_object():
    """Area and length of the remnant fall while the AR is still a real AR."""
    d = Detector(LAT_REG, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    areas = []
    for k in range(13):
        dets, _ = d.run(_exiting_ar(k), time=k)
        areas.append((dets[0].area_km2, dets[0].touches_boundary))
    interior = [a for a, b in areas if not b]
    leaving = [a for a, b in areas[len(areas) // 2:] if b]
    assert min(leaving) < 0.5 * max(interior)


def test_close_policy_stops_measuring_and_makes_no_junk_tracks():
    d = Detector(LAT_REG, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    tr = Tracker(TrackingConfig(gate="velocity", max_speed_km_h=200,
                                boundary_policy="close"))
    t0 = pd.Timestamp("2023-06-01")
    for k in range(13):
        dets, _ = d.run(_exiting_ar(k), time=t0 + pd.Timedelta(hours=6 * k))
        tr.update(dets)
    assert len(tr.tracks) == 1                                  # no fragments
    track = tr.tracks[0]
    assert track.exited and track.end_reason == "left the domain (E)"
    # exactly one truncated step at the eastern edge was recorded, then nothing
    east = [d for d in track.detections if "E" in d.boundary_edges]
    assert len(east) == 1 and track.last is east[0]


def test_close_policy_does_not_close_an_entering_ar():
    """A track born in contact with the upstream edge must keep growing."""
    d = Detector(LAT_REG, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    tr = Tracker(TrackingConfig(gate="velocity", max_speed_km_h=200,
                                boundary_policy="close"))
    t0 = pd.Timestamp("2023-06-01")
    for k in range(4):                       # still entering through the west
        dets, _ = d.run(_exiting_ar(k), time=t0 + pd.Timedelta(hours=6 * k))
        tr.update(dets)
    assert tr.tracks[0].detections[0].boundary_edges == "W"
    assert not tr.tracks[0].exited
    assert len(tr.tracks[0].detections) == 4


def test_interior_motion_is_nan_when_never_fully_inside():
    df = pd.DataFrame({"track_id": [0, 0], "time": pd.to_datetime(["2023-01-01", "2023-01-02"]),
                       "centroid_lon": [-70.0, -65.0], "centroid_lat": [-40.0, -40.0],
                       "touches_boundary": [True, True]})
    out = interior_motion(df)
    assert np.isnan(out["mean_speed_interior_km_h"])


def test_summary_works_without_the_boundary_columns():
    """Tables written by an earlier version must still summarize."""
    d = Detector(LAT_REG, LON_REG, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    tr = Tracker(TrackingConfig(gate="velocity", max_speed_km_h=200))
    t0 = pd.Timestamp("2023-06-01")
    for k in range(4):
        dets, _ = d.run(_exiting_ar(k + 2), time=t0 + pd.Timedelta(hours=6 * k))
        tr.update(dets)
    legacy = tr.to_dataframe().drop(columns=["touches_boundary", "boundary_edges"])
    s = summarize_tracks(legacy)
    assert "mean_speed_interior_km_h" in s and "steps_at_boundary" not in s


# ------------------------------------------------- 6. v2.1 tracking fixes
def test_overlap_follows_main_body_not_contained_fragment():
    """Fix 1: a fragment inside the previous footprint must not take the track.

    The 100-cell AR moves on (main body: 90 cells, 70 shared) and leaves a
    20-cell fragment entirely inside its old footprint. Shared cells over the
    smaller object score the fragment 1.0 and the main body 0.78, so v2.0
    followed the fragment; intersection over union scores 0.2 and 0.58.
    """
    tr = Tracker(TrackingConfig(cost="overlap", min_overlap=0.1, lineage=True,
                                lineage_min_overlap=0.1))
    t0 = pd.Timestamp("2023-01-01")
    tr.update([mkdet(0, 0, t0, pixels=np.arange(0, 100))])
    main = mkdet(3, 0, t0 + pd.Timedelta(hours=3), pixels=np.arange(30, 120))
    frag = mkdet(-1, 0, t0 + pd.Timedelta(hours=3), pixels=np.arange(0, 20))
    tr.update([frag, main])                 # fragment listed first on purpose
    assert tr.tracks[0].last is main
    assert tr.tracks[0].last.event == "continuation"
    assert tr.tracks[1].detections[0] is frag
    assert tr.tracks[1].detections[0].event == "split"
    assert tr.tracks[1].parent_track_ids == (0,)


def test_merge_keeps_the_track_of_the_larger_parent():
    """Fix 1: after a merge the survivor is the parent most like the result.

    Both parents lie entirely inside the merged object, so shared cells over
    the smaller object tie at 1.0 and v2.0 kept whichever track came first --
    here the small one, whose centroid then jumped to the merged object.
    """
    tr = Tracker(TrackingConfig(cost="overlap", min_overlap=0.5, lineage=True,
                                lineage_min_overlap=0.2))
    t0 = pd.Timestamp("2023-01-01")
    small, large = np.arange(100, 140), np.arange(0, 100)
    tr.update([mkdet(20, 0, t0, pixels=small), mkdet(0, 0, t0, pixels=large)])
    tr.update([mkdet(2, 0, t0 + pd.Timedelta(hours=3), pixels=np.arange(0, 140))])
    small_track, large_track = tr.tracks
    assert large_track.last.event == "merge"
    assert set(large_track.last.parent_track_ids) == {0, 1}
    assert not small_track.active
    assert small_track.end_reason == f"merged into {large_track.id}"


def test_overlap_admission_gate_unchanged():
    """The gate is still shared cells over the smaller object >= min_overlap."""
    tr = Tracker(TrackingConfig(cost="overlap", min_overlap=0.5))
    t0 = pd.Timestamp("2023-01-01")
    tr.update([mkdet(0, 0, t0, pixels=np.arange(0, 100))])
    # 40 of the new object's 100 cells are shared: 0.4 < 0.5, not admissible
    tr.update([mkdet(1, 0, t0 + pd.Timedelta(hours=3), pixels=np.arange(60, 160))])
    assert len(tr.tracks) == 2


def test_pixels_released_except_where_still_needed():
    """Fix 2: only the latest detection of an open track keeps its cells."""
    tr = Tracker(TrackingConfig(cost="overlap", min_overlap=0.1, lineage=True,
                                max_disappeared=0))
    t0 = pd.Timestamp("2023-01-01")
    for k in range(5):
        dets = [mkdet(k, 0, t0 + pd.Timedelta(hours=3 * k), pixels=np.arange(10 * k, 10 * k + 100))]
        if k == 1:      # a short-lived object that disappears at k == 2
            dets.append(mkdet(50, 0, t0 + pd.Timedelta(hours=3 * k), pixels=np.arange(900, 950)))
        tr.update(dets)
    for t in tr.tracks:
        assert all(d.pixels is None for d in t.detections[:-1])
        assert (t.last.pixels is not None) == t.active
    assert sum(t.active for t in tr.tracks) == 1


def test_pixels_release_does_not_change_results():
    """Fix 2: a full detect-and-track run gives the same table as before."""
    lat = np.arange(-20, -50.01, -0.5)
    lon = np.arange(-120, -69.99, 0.5)
    det = Detector(lat, lon, DetectionConfig(ivt_threshold=250, min_area_km2=0))

    def run(release):
        trk = Tracker(TrackingConfig(cost="overlap", min_overlap=0.3, lineage=True,
                                     lineage_min_overlap=0.2, max_disappeared=0))
        t0 = pd.Timestamp("2023-01-01")
        steps = [[(-25, -30, -110, -100), (-35, -40, -110, -100)],
                 [(-25, -40, -110, -100)],
                 [(-25, -30, -110, -100), (-35, -40, -110, -100)],
                 [(-26, -31, -108, -98)]]
        for k, boxes in enumerate(steps):
            dets, _ = det.run(_blobs(lat, lon, boxes), time=t0 + pd.Timedelta(hours=6 * k))
            if not release:     # keep private copies, as v2.0 effectively did
                for d in dets:
                    d.pixels = d.pixels.copy()
            trk.update(dets)
        return trk.to_dataframe(), trk.lineage_dataframe()

    a, b = run(True), run(False)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])


def test_split_count_with_several_splits():
    """Fix 3: the one-pass count matches the definition for repeated splits."""
    tr = Tracker(TrackingConfig(cost="overlap", min_overlap=0.5, lineage=True,
                                lineage_min_overlap=0.2, max_disappeared=0))
    t0 = pd.Timestamp("2023-01-01")
    tr.update([mkdet(0, 0, t0, pixels=np.arange(0, 100))])
    tr.update([mkdet(0, 0, t0 + pd.Timedelta(hours=3), pixels=np.arange(0, 80)),
               mkdet(9, 0, t0 + pd.Timedelta(hours=3), pixels=np.arange(80, 100))])
    tr.update([mkdet(0, 0, t0 + pd.Timedelta(hours=6), pixels=np.arange(0, 60)),
               mkdet(8, 0, t0 + pd.Timedelta(hours=6), pixels=np.arange(60, 80))])
    lin = tr.lineage_dataframe().set_index("track_id")
    brute = {t.id: sum(1 for o in tr.tracks if o.detections[0].event == "split"
                       and t.id in o.parent_track_ids) for t in tr.tracks}
    assert lin["n_splits_from_this_track"].to_dict() == brute
    assert lin.loc[0, "n_splits_from_this_track"] == 2


# ------------------------------------------------- 7. v2.2 options
from ar_datt_core import direction_in_range, ivt_direction_deg, poleward_component

LAT7 = np.arange(-10, -50.01, -0.5)
LON7 = np.arange(-120, -69.99, 0.5)


def _boxes7(boxes, shape=(LAT7.size, LON7.size)):
    """Fields (ivt, u, v) from boxes (lat0, lat1, lon0, lon1, u, v); background IVT 100."""
    u = np.zeros(shape)
    v = np.full(shape, -100.0)
    for la0, la1, lo0, lo1, uu, vv in boxes:
        iy = (LAT7 >= min(la0, la1)) & (LAT7 <= max(la0, la1))
        ix = (LON7 >= lo0) & (LON7 <= lo1)
        u[np.ix_(iy, ix)], v[np.ix_(iy, ix)] = uu, vv
    return np.hypot(u, v), u, v


def test_direction_convention_and_poleward_sign():
    assert ivt_direction_deg(300, -300) == pytest.approx(315)      # toward SE, from NW
    assert ivt_direction_deg(0, -1) == pytest.approx(0)           # toward S, from N
    assert ivt_direction_deg(-1, 0) == pytest.approx(90)          # toward W, from E
    assert poleward_component(-200, -30) == pytest.approx(200)    # southward in the SH
    assert poleward_component(200, 30) == pytest.approx(200)      # northward in the NH
    assert poleward_component(200, -30) == pytest.approx(-200)    # equatorward in the SH
    assert direction_in_range(315, 270, 360) and direction_in_range(0, 270, 360)
    assert direction_in_range(10, 300, 30) and not direction_in_range(200, 300, 30)
    assert not direction_in_range(120, 270, 360)


def test_latitude_extent_columns():
    ivt, _, _ = _boxes7([(-25, -40, -110, -90, 400, -400)])
    d = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    dets, _ = d.run(ivt, time=0)
    assert dets[0].lat_min == pytest.approx(-40) and dets[0].lat_max == pytest.approx(-25)
    assert np.isnan(dets[0].ivt_dir_mean) and dets[0].passes_direction is None


def test_direction_statistics_of_a_uniform_nw_ar():
    ivt, u, v = _boxes7([(-25, -40, -110, -90, 400, -400)])
    d = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0,
                                             direction_range=(270, 360),
                                             min_direction_coherence=0.5))
    det = d.run(ivt, time=0, ivt_u=u, ivt_v=v)[0][0]
    assert det.ivt_dir_mean == pytest.approx(315)
    assert det.ivt_poleward_mean == pytest.approx(400)
    assert det.dir_coherence == pytest.approx(1.0)
    assert det.passes_direction is True
    d2 = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0,
                                              direction_range=(90, 180)))
    assert d2.run(ivt, time=0, ivt_u=u, ivt_v=v)[0][0].passes_direction is False


def test_direction_filter_cuts_tropical_easterly_band_from_the_ar():
    """An AR (poleward) touching an easterly band: one object without the
    filter, only the AR with it."""
    ivt, u, v = _boxes7([(-12, -30, -110, -80, -500, 0),        # tropical easterlies
                         (-30.5, -45, -110, -80, 300, -400)])   # AR, poleward
    plain = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    assert len(plain.run(ivt, time=0, ivt_u=u, ivt_v=v)[0]) == 1
    filt = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0,
                                                direction_filter=True, min_poleward_ivt=50))
    dets, _ = filt.run(ivt, time=0, ivt_u=u, ivt_v=v)
    assert len(dets) == 1
    assert dets[0].lat_max == pytest.approx(-30.5) and dets[0].ivt_poleward_mean > 0


def test_direction_filter_separates_two_ars_joined_by_equatorward_flow():
    ivt, u, v = _boxes7([(-20, -28, -110, -80, 300, -400),
                         (-28.5, -31, -110, -80, 300, 400),     # equatorward strip
                         (-31.5, -40, -110, -80, 300, -400)])
    plain = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    filt = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0,
                                                direction_filter=True))
    assert len(plain.run(ivt, time=0, ivt_u=u, ivt_v=v)[0]) == 1
    assert len(filt.run(ivt, time=0, ivt_u=u, ivt_v=v)[0]) == 2


def test_direction_options_need_the_components():
    ivt, _, _ = _boxes7([(-25, -40, -110, -90, 400, -400)])
    with pytest.raises(ValueError):
        Detector(LAT7, LON7, DetectionConfig(direction_filter=True)).run(ivt, time=0)
    with pytest.raises(ValueError):
        Detector(LAT7, LON7, DetectionConfig(direction_range=(270, 360))).run(ivt, time=0)


def test_landfall_direction():
    ivt, u, v = _boxes7([(-25, -40, -110, -72, 400, -400)])
    land = np.zeros_like(ivt, bool)
    land[:, LON7 >= -74] = True
    d = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0), land_mask=land)
    det = d.run(ivt, time=0, ivt_u=u, ivt_v=v)[0][0]
    assert det.landfall and det.ldf_ivt_dir_mean == pytest.approx(315)


def test_split_erosion_cuts_a_thin_bridge_and_keeps_every_cell():
    f = np.full((LAT7.size, LON7.size), 100.0)
    f[20:40, 10:30] = 500                      # blob 1
    f[20:40, 50:70] = 500                      # blob 2
    f[29:31, 30:50] = 500                      # 2-cell bridge
    whole = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    split = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0,
                                                 split_erosion=1))
    one, lab1 = whole.run(f, time=0)
    two, lab2 = split.run(f, time=0)
    assert len(one) == 1 and len(two) == 2
    assert sum(d.area_km2 for d in two) == pytest.approx(one[0].area_km2)
    assert np.array_equal(lab1 > 0, lab2 > 0)


def test_split_erosion_keeps_single_and_thin_objects_whole():
    f = np.full((LAT7.size, LON7.size), 100.0)
    f[20:40, 10:30] = 500                      # a blob
    f[0:2, 40:90] = 500                        # a 2-cell-wide band along the north edge
    whole = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0))
    split = Detector(LAT7, LON7, DetectionConfig(ivt_threshold=250, min_area_km2=0,
                                                 split_erosion=2))
    a = sorted(d.area_km2 for d in whole.run(f, time=0)[0])
    b = sorted(d.area_km2 for d in split.run(f, time=0)[0])
    assert a == pytest.approx(b)


def test_split_erosion_does_not_cut_an_object_at_the_dateline():
    split = Detector(LAT, LON_GLOBAL, DetectionConfig(ivt_threshold=250, split_erosion=1))
    dets, _ = split.run(band(LON_GLOBAL, LAT, 180.0, 35, 60), time=0)
    assert len(dets) == 1 and dets[0].crosses_dateline


def _write_month(path, times, lat, lon, ivt=None, u=None, v=None, names=("ivt", "ivt_u", "ivt_v")):
    import xarray as xr
    data = {}
    for name, x in zip(names, (ivt, u, v)):
        if x is not None:
            data[name] = (("time", "latitude", "longitude"),
                          np.broadcast_to(x, (len(times),) + x.shape).astype("f4"))
    xr.Dataset(data, coords={"time": times, "latitude": lat, "longitude": lon}).to_netcdf(path)


def test_io_reads_components_and_computes_the_magnitude(tmp_path):
    from ar_datt_io import open_ivt_dataset
    ivt, u, v = _boxes7([(-25, -40, -110, -90, 400, -400)])
    t = pd.date_range("2023-01-01", periods=2, freq="6h")
    _write_month(tmp_path / "c.nc", t, LAT7, LON7, None, u, v)
    with open_ivt_dataset(str(tmp_path / "c.nc")) as ds:
        assert set(ds.data_vars) == {"ivt", "ivt_u", "ivt_v"}
        assert ds["ivt"].dims == ("time", "lat", "lon")
        assert np.allclose(ds["ivt"].values[0], ivt)


def test_io_cds_component_names_are_not_mistaken_for_the_magnitude(tmp_path):
    """v2.1 read a file with p71.162 and p72.162 as eastward IVT."""
    from ar_datt_io import open_ivt_dataset, open_ivt_file
    ivt, u, v = _boxes7([(-25, -40, -110, -90, 400, -400)])
    t = pd.date_range("2023-01-01", periods=1, freq="6h")
    _write_month(tmp_path / "cds.nc", t, LAT7, LON7, None, u, v, names=(None, "p71.162", "p72.162"))
    assert np.allclose(open_ivt_file(str(tmp_path / "cds.nc")).values[0], ivt)
    _write_month(tmp_path / "one.nc", t, LAT7, LON7, None, u, None, names=(None, "p71.162", None))
    with pytest.raises(ValueError):
        open_ivt_dataset(str(tmp_path / "one.nc"))


def test_runner_uses_components_and_refuses_magnitude_only_files(tmp_path):
    from ar_datt_run import config_from_dict, run_ardatt
    ivt, u, v = _boxes7([(-12, -30, -110, -80, -500, 0), (-30.5, -45, -110, -80, 300, -400)])
    t = pd.date_range("2023-01-01", "2023-01-01 06:00", freq="3h")
    _write_month(tmp_path / "comp_2023_01.nc", t, LAT7, LON7, None, u, v)
    _write_month(tmp_path / "mag_2023_01.nc", t, LAT7, LON7, ivt)
    base = {"run": {"dates": {"start": "2023-01-01 00:00", "end": "2023-01-01 06:00", "freq": "3h"},
                    "output_dir": str(tmp_path / "out"), "domain_filter": None},
            "detection": {"ivt_threshold": 250, "min_area_km2": 0, "direction_filter": True},
            "tracking": {"cost": "overlap"}, "plot": {"make_plots": False}}
    cfg = config_from_dict({**base, "run": {**base["run"],
                                            "ivt_file": str(tmp_path / "comp_%Y_%m.nc")}})
    res = run_ardatt(cfg, write_outputs=False)
    assert len(res.per_step) == 3 and len(res.tracker.tracks) == 1
    assert res.per_step["ivt_dir_mean"].notna().all()
    assert (res.per_step["lat_max"] <= -30.5).all()
    bad = config_from_dict({**base, "run": {**base["run"],
                                            "ivt_file": str(tmp_path / "mag_%Y_%m.nc")}})
    with pytest.raises(ValueError, match="components"):
        bad.validate()
