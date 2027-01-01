"""Tests for Phase 1b accuracy, junction snapping, overlap removal, and error metrics on synthetic data."""

import numpy as np
from scan_to_bim.bim.models import ScanToBimModel, ScanMetadata, Level, Wall, Centerline, WallProvenance
from scan_to_bim.quality.benchmark import evaluate_against_ground_truth
from scan_to_bim.recognition.architectural.walls_phase1 import (
    _count_free_ends,
    refit_wall_faces_from_points,
    snap_l_and_t_junctions,
    remove_overlapping_walls,
)


def test_error_metric_on_known_synthetic_geometry():
    gt = ScanToBimModel(
        metadata=ScanMetadata(source_file="gt.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=[
            Wall(
                id="gt-1",
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                unconnected_height=3.0,
                thickness=0.20,
                centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[10.0, 0.0, 0.0]),
            ),
            Wall(
                id="gt-2",
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                unconnected_height=3.0,
                thickness=0.30,
                centerline=Centerline(start_point=[10.0, 0.0, 0.0], end_point=[10.0, 6.0, 0.0]),
            ),
        ],
    )
    # Predicted: wall 1 shifted by +0.10m in Y, length 9.5m, thickness 0.22m; wall 2 exact
    pred = ScanToBimModel(
        metadata=ScanMetadata(source_file="pred.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=[
            Wall(
                id="p-1",
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                unconnected_height=3.0,
                thickness=0.22,
                centerline=Centerline(start_point=[0.0, 0.10, 0.0], end_point=[9.5, 0.10, 0.0]),
            ),
            Wall(
                id="p-2",
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                unconnected_height=3.0,
                thickness=0.30,
                centerline=Centerline(start_point=[10.0, 0.0, 0.0], end_point=[10.0, 6.0, 0.0]),
            ),
        ],
    )
    m = evaluate_against_ground_truth(pred, gt)
    assert m.precision == 1.0
    assert m.recall == 1.0
    assert abs(m.mean_position_error_m - 0.05) < 1e-3
    assert abs(m.mean_length_error_m - 0.25) < 1e-3
    assert abs(m.mean_thickness_error_m - 0.01) < 1e-3
    assert m.mean_angle_error_deg == 0.0


def test_l_and_t_junction_snapping_and_overlap_removal():
    w1 = Wall(
        id="w1", category="ArchitecturalWall", base_level_id="lvl-01",
        unconnected_height=3.0, thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[5.0, 0.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True, confidence=0.95),
    )
    # T-junction wall stopping 0.35m short of w1
    w2 = Wall(
        id="w2", category="ArchitecturalWall", base_level_id="lvl-01",
        unconnected_height=3.0, thickness=0.20,
        centerline=Centerline(start_point=[2.5, 0.35, 0.0], end_point=[2.5, 4.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True, confidence=0.90),
    )
    # Overlapping duplicate of w1
    w1_dup = Wall(
        id="w1_dup", category="ArchitecturalWall", base_level_id="lvl-01",
        unconnected_height=3.0, thickness=0.20,
        centerline=Centerline(start_point=[0.2, 0.05, 0.0], end_point=[4.8, 0.05, 0.0]),
        provenance=WallProvenance(thickness_measured=False, confidence=0.70),
    )

    deduped = remove_overlapping_walls([w1, w2, w1_dup])
    assert len(deduped) == 2

    snapped, free_before, free_after = snap_l_and_t_junctions(deduped, max_dist=0.45)
    assert free_after < free_before
    # w2 start should now touch y=0.0
    w2_snapped = [w for w in snapped if w.id == "w2"][0]
    assert abs(w2_snapped.centerline.start_point[1] - 0.0) < 1e-3


def test_face_refit_preserves_a_prior_thickness_when_only_one_face_is_visible():
    wall = Wall(
        id="one-face",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[3.0, 0.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True),
    )
    x = np.linspace(0.1, 2.9, 400)
    points = np.column_stack((x, np.full_like(x, 0.10), np.zeros_like(x)))

    updated, cluttered, _ = refit_wall_faces_from_points([wall], points)

    assert cluttered == 1
    assert not updated[0].provenance.thickness_measured
    assert updated[0].thickness == 0.20
    assert updated[0].centerline.start_point[:2] == [0.0, 0.0]


def test_face_refit_preserves_a_prior_thickness_when_no_peak_is_supported():
    wall = Wall(
        id="no-peaks",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.24,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[3.0, 0.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True),
    )
    x = np.linspace(0.1, 2.9, 1000)
    y = np.linspace(-0.345, 0.345, 1000)
    points = np.column_stack((x, y, np.zeros_like(x)))

    updated, cluttered, _ = refit_wall_faces_from_points([wall], points)

    assert cluttered == 1
    assert not updated[0].provenance.thickness_measured
    assert updated[0].thickness == 0.24
    assert updated[0].centerline.start_point[:2] == [0.0, 0.0]


def test_face_refit_accepts_continuous_peaks_even_when_faces_move_over_10mm():
    wall = Wall(
        id="shifted-pair",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[3.0, 0.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True),
    )
    x = np.linspace(0.1, 2.9, 500)
    points = np.vstack(
        [
            np.column_stack((x, np.full_like(x, -0.25), np.zeros_like(x))),
            np.column_stack((x, np.full_like(x, 0.05), np.zeros_like(x))),
        ]
    )

    updated, cluttered, _ = refit_wall_faces_from_points([wall], points)

    assert cluttered == 0
    assert updated[0].provenance.thickness_measured
    assert updated[0].thickness == 0.30
    assert abs(updated[0].centerline.start_point[1] + 0.1025) < 1e-3
    assert abs(updated[0].centerline.end_point[1] + 0.1025) < 1e-3


def test_face_refit_does_not_measure_peaks_missing_from_part_of_the_wall():
    wall = Wall(
        id="discontinuous-pair",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[3.0, 0.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True),
    )
    x = np.linspace(0.1, 1.4, 400)
    points = np.vstack(
        [
            np.column_stack((x, np.full_like(x, -0.10), np.zeros_like(x))),
            np.column_stack((x, np.full_like(x, 0.10), np.zeros_like(x))),
        ]
    )

    updated, cluttered, _ = refit_wall_faces_from_points([wall], points)

    assert cluttered == 1
    assert not updated[0].provenance.thickness_measured
    assert updated[0].thickness == 0.20
    assert updated[0].centerline.start_point[:2] == [0.0, 0.0]


def test_refit_resnaps_junctions_without_shifting_fitted_faces():
    horizontal = Wall(
        id="horizontal",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[1.9, 0.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True),
    )
    vertical = Wall(
        id="vertical",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[2.0, 0.2, 0.0], end_point=[2.0, 3.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True),
    )
    h_axis = np.linspace(0.05, 1.85, 400)
    v_axis = np.linspace(0.25, 2.95, 400)
    points = np.vstack(
        [
            np.column_stack((h_axis, np.full_like(h_axis, -0.10), np.zeros_like(h_axis))),
            np.column_stack((h_axis, np.full_like(h_axis, 0.10), np.zeros_like(h_axis))),
            np.column_stack((np.full_like(v_axis, 1.90), v_axis, np.zeros_like(v_axis))),
            np.column_stack((np.full_like(v_axis, 2.10), v_axis, np.zeros_like(v_axis))),
        ]
    )
    walls = [horizontal, vertical]
    before_free_ends = _count_free_ends(walls)
    original_geometry = [
        (horizontal, np.array([0.0, 0.0]), np.array([1.9, 0.0]), np.array([0.0, 1.0])),
        (vertical, np.array([2.0, 0.2]), np.array([2.0, 3.0]), np.array([-1.0, 0.0])),
    ]

    refit_wall_faces_from_points(walls, points)

    assert _count_free_ends(walls) < before_free_ends
    for wall, start, end, normal in original_geometry:
        new_start = np.asarray(wall.centerline.start_point[:2])
        new_end = np.asarray(wall.centerline.end_point[:2])
        assert abs(float(np.dot(new_start - start, normal))) <= 0.01
        assert abs(float(np.dot(new_end - end, normal))) <= 0.01


def test_open_door_leaf_stub_is_filtered_out():
    from scan_to_bim.recognition.architectural.walls_phase1 import filter_open_door_leaf_stubs

    rng = np.random.default_rng(42)
    # Main wall along Y=0, X=[0, 6], full height 3.0m
    main_wall = Wall(
        id="w-main", category="ArchitecturalWall", base_level_id="lvl-01",
        unconnected_height=3.0, thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[6.0, 0.0, 0.0]),
        provenance=WallProvenance(thickness_measured=True, confidence=0.95),
    )
    # Open door leaf stub: 0.95m long, single-face, height 2.05m
    door_leaf = Wall(
        id="w-door-leaf", category="ArchitecturalWall", base_level_id="lvl-01",
        unconnected_height=3.0, thickness=0.20,
        centerline=Centerline(start_point=[2.0, 0.0, 0.0], end_point=[2.0, 0.95, 0.0]),
        provenance=WallProvenance(thickness_measured=False, confidence=0.70),
    )
    pts_leaf = np.column_stack([
        rng.normal(2.0, 0.01, 100),
        rng.uniform(0.05, 0.90, 100),
        rng.uniform(0.05, 2.05, 100),
    ])
    kept, removed = filter_open_door_leaf_stubs([main_wall, door_leaf], pts_leaf)
    assert len(kept) == 1
    assert kept[0].id == "w-main"
    assert len(removed) == 1
    assert removed[0].id == "w-door-leaf"
