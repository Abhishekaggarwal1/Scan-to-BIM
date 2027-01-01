"""Tests for real geometric deviation evaluation and data-driven confidence in quality reports."""

import numpy as np
import pytest

from scan_to_bim.bim.models import (
    ScanToBimModel,
    ScanMetadata,
    Level,
    Wall,
    Centerline,
    WallProvenance,
)
from scan_to_bim.datasets.synthetic.generator import _sample_planar_rectangle
from scan_to_bim.quality.deviation import evaluate_wall_deviations
from scan_to_bim.quality.reports import generate_quality_report


def test_deviation_does_not_ignore_points_far_from_wall():
    np.random.seed(42)
    # Point cloud wall at y = 0.0 (+/- 0.10m thickness)
    p1 = _sample_planar_rectangle(
        origin=np.array([0.0, -0.10, 0.0]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    p2 = _sample_planar_rectangle(
        origin=np.array([0.0, 0.10, 0.0]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    pts = np.vstack([p1, p2])

    # Reconstructed wall is shifted by +0.15m in Y (150mm error)
    shifted_wall = Wall(
        id="wall-shifted",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.15, 0.0], end_point=[6.0, 0.15, 0.0]),
    )

    metrics = evaluate_wall_deviations(shifted_wall, pts)
    assert metrics["sampleCount"] > 50
    assert metrics["rmse"] >= 0.10, f"Expected RMSE >= 0.10m for 0.15m shifted wall, got {metrics['rmse']}"


def test_quality_report_reflects_real_errors_and_confidence():
    np.random.seed(42)
    p1 = _sample_planar_rectangle(
        origin=np.array([0.0, -0.10, 0.0]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    p2 = _sample_planar_rectangle(
        origin=np.array([0.0, 0.10, 0.0]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    pts = np.vstack([p1, p2])

    good_wall = Wall(
        id="wall-good",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[6.0, 0.0, 0.0]),
    )
    bad_wall = Wall(
        id="wall-bad",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.15, 0.0], end_point=[6.0, 0.15, 0.0]),
    )
    ghost_wall = Wall(
        id="wall-ghost",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 10.0, 0.0], end_point=[6.0, 10.0, 0.0]),
    )

    good_model = ScanToBimModel(
        metadata=ScanMetadata(source_file="t.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=[good_wall],
    )
    bad_model = ScanToBimModel(
        metadata=ScanMetadata(source_file="t.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=[bad_wall],
    )
    ghost_model = ScanToBimModel(
        metadata=ScanMetadata(source_file="t.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=[ghost_wall],
    )

    good_report = generate_quality_report(good_model, pts)
    bad_report = generate_quality_report(bad_model, pts)
    ghost_report = generate_quality_report(ghost_model, pts)

    assert bad_report.mean_wall_rmse_mm >= 100.0
    assert bad_report.overall_quality_grade.startswith("C")
    assert bad_report.wall_details[0]["confidence"] < good_report.wall_details[0]["confidence"]

    assert ghost_report.wall_details[0]["confidence"] < 0.5
    assert not ghost_report.overall_quality_grade.startswith("A")


def test_shifted_wall_80mm_is_flagged_by_report():
    np.random.seed(42)
    p1 = _sample_planar_rectangle(
        origin=np.array([0.0, -0.10, 0.0]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    p2 = _sample_planar_rectangle(
        origin=np.array([0.0, 0.10, 0.0]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    pts = np.vstack([p1, p2])

    shifted_wall = Wall(
        id="wall-80mm",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.08, 0.0], end_point=[6.0, 0.08, 0.0]),
    )
    model = ScanToBimModel(
        metadata=ScanMetadata(source_file="t.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=[shifted_wall],
    )
    report = generate_quality_report(model, pts)
    assert report.mean_wall_rmse_mm >= 60.0
    assert report.overall_quality_grade.startswith("C")
    assert report.wall_details[0]["confidence"] < 0.50
