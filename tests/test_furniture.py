"""Tests for deterministic interior furniture and equipment recognition."""

import numpy as np
from scan_to_bim.bim.models import Level, Wall, Centerline
from scan_to_bim.recognition.architectural.furniture import extract_furniture


def test_extract_furniture_detects_desk_and_ignores_walls():
    rng = np.random.default_rng(42)
    # Desk cluster at (3.0..4.5, 2.0..2.8, z=0.0..0.75)
    desk_x = rng.uniform(3.0, 4.5, 120)
    desk_y = rng.uniform(2.0, 2.8, 120)
    desk_z = rng.uniform(0.20, 0.78, 120)
    desk_pts = np.column_stack([desk_x, desk_y, desk_z])

    # Wall points along y=0.0 (should be ignored)
    wall_x = rng.uniform(0.0, 6.0, 200)
    wall_y = rng.normal(0.0, 0.01, 200)
    wall_z = rng.uniform(0.20, 2.80, 200)
    wall_pts = np.column_stack([wall_x, wall_y, wall_z])

    pts = np.vstack([desk_pts, wall_pts])
    levels = [Level(id="lvl-01", name="Level 1", elevation=0.0), Level(id="lvl-02", name="Level 2", elevation=3.0)]
    walls = [Wall(id="w1", category="ArchitecturalWall", base_level_id="lvl-01", unconnected_height=3.0, thickness=0.20, centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[6.0, 0.0, 0.0]))]

    furn = extract_furniture(pts, levels, walls)
    assert len(furn) == 1
    assert furn[0].category == "Furniture_Desk"
    assert 0.50 <= furn[0].confidence <= 0.95
