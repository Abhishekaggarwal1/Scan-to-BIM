"""Tests for collinear wall separation and overlapping face pairing in walls.py."""

import numpy as np
import pytest

from scan_to_bim.bim.models import Level
from scan_to_bim.datasets.synthetic.generator import _sample_planar_rectangle
from scan_to_bim.recognition.architectural.walls import extract_walls


def _make_two_sided_wall(x0: float, x1: float, y: float, thickness: float = 0.20, height: float = 3.0) -> np.ndarray:
    t = thickness
    length = x1 - x0
    p1 = _sample_planar_rectangle(
        origin=np.array([x0, y - t / 2, 0.0]),
        u_vec=np.array([length, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, height]),
        density=100.0,
    )
    p2 = _sample_planar_rectangle(
        origin=np.array([x0, y + t / 2, 0.0]),
        u_vec=np.array([length, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, height]),
        density=100.0,
    )
    return np.vstack([p1, p2])


def test_separate_collinear_walls_are_not_merged():
    np.random.seed(42)
    w1 = _make_two_sided_wall(0.0, 3.0, y=0.0)
    w2 = _make_two_sided_wall(6.0, 9.0, y=0.0)
    pts = np.vstack([w1, w2])

    levels = [
        Level(id="lvl-01", name="Level 1", elevation=0.0),
        Level(id="lvl-02", name="Level 2", elevation=3.0),
    ]
    walls = extract_walls(pts, levels, min_wall_length=1.0)
    assert len(walls) == 2, f"Expected 2 separate collinear walls, got {len(walls)}"
    lengths = sorted(
        np.linalg.norm(np.array(w.centerline.end_point[:2]) - np.array(w.centerline.start_point[:2]))
        for w in walls
    )
    assert all(abs(l - 3.0) < 0.3 for l in lengths), f"Unexpected wall lengths: {lengths}"


def test_non_overlapping_parallel_faces_are_not_paired():
    np.random.seed(42)
    # Face 1 at y=-0.1, x=[0, 3]; Face 2 at y=+0.1, x=[6, 9] (0.20m perpendicular gap, zero X overlap)
    f1 = _sample_planar_rectangle(
        origin=np.array([0.0, -0.1, 0.0]),
        u_vec=np.array([3.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    f2 = _sample_planar_rectangle(
        origin=np.array([6.0, 0.1, 0.0]),
        u_vec=np.array([3.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 3.0]),
        density=100.0,
    )
    pts = np.vstack([f1, f2])

    levels = [
        Level(id="lvl-01", name="Level 1", elevation=0.0),
        Level(id="lvl-02", name="Level 2", elevation=3.0),
    ]
    walls = extract_walls(pts, levels, min_wall_length=1.0)
    assert len(walls) == 2, f"Expected 2 unpaired walls, got {len(walls)}"
    for w in walls:
        length = np.linalg.norm(np.array(w.centerline.end_point[:2]) - np.array(w.centerline.start_point[:2]))
        assert abs(length - 3.0) < 0.3, f"Non-overlapping faces were wrongly paired into length {length}"
