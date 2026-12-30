"""Tests for occlusion-aware door and window opening detection."""

import numpy as np
import pytest

from scan_to_bim.bim.models import Wall, Centerline
from scan_to_bim.datasets.synthetic.generator import (
    generate_synthetic_building,
    SyntheticBuildingConfig,
    _sample_planar_rectangle,
)
from scan_to_bim.recognition.architectural.openings import detect_openings


def _make_wall_points(
    length: float = 8.0,
    height: float = 3.2,
    thickness: float = 0.20,
    density: float = 150.0,
    void_bounds=None,
) -> np.ndarray:
    t = thickness
    p1 = _sample_planar_rectangle(
        origin=np.array([0.0, -t / 2, 0.0]),
        u_vec=np.array([length, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, height]),
        density=density,
        void_bounds=void_bounds,
    )
    p2 = _sample_planar_rectangle(
        origin=np.array([0.0, t / 2, 0.0]),
        u_vec=np.array([length, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, height]),
        density=density,
        void_bounds=void_bounds,
    )
    return np.vstack([p1, p2])


def test_detect_door_measures_dimensions_from_data():
    np.random.seed(42)
    # Door at offset=2.0, width=1.2, height=2.3 (non-default height!)
    pts = _make_wall_points(
        length=8.0,
        height=3.2,
        void_bounds=(2.0, 3.2, 0.0, 2.3),
    )
    wall = Wall(
        id="wall-001",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.2,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[8.0, 0.0, 0.0]),
    )
    openings = detect_openings(wall, pts)
    assert len(openings) == 1
    op = openings[0]
    assert op.category == "Door"
    assert abs(op.offset_from_start - 2.0) <= 0.20
    assert abs(op.width - 1.2) <= 0.25
    assert abs(op.height - 2.3) <= 0.25
    assert abs(op.sill_height - 0.0) <= 0.15


def test_detect_window_measures_dimensions_and_sill_from_data():
    np.random.seed(42)
    # Window at offset=3.0, width=1.6, sill=1.1, height=1.3 (non-default sill & height!)
    pts = _make_wall_points(
        length=8.0,
        height=3.2,
        void_bounds=(3.0, 4.6, 1.1, 2.4),
    )
    wall = Wall(
        id="wall-002",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.2,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[8.0, 0.0, 0.0]),
    )
    openings = detect_openings(wall, pts)
    assert len(openings) == 1
    op = openings[0]
    assert op.category == "Window"
    assert abs(op.offset_from_start - 3.0) <= 0.20
    assert abs(op.width - 1.6) <= 0.25
    assert abs(op.sill_height - 1.1) <= 0.20
    assert abs(op.height - 1.3) <= 0.25
