"""Tests for multi-storey level detection and wall extraction."""

import numpy as np
import pytest

from scan_to_bim.datasets.synthetic.generator import (
    generate_synthetic_building,
    SyntheticBuildingConfig,
)
from scan_to_bim.recognition.architectural.levels import detect_levels
from scan_to_bim.recognition.architectural.walls import extract_walls


def test_two_stacked_storeys_levels_and_walls():
    np.random.seed(42)
    cfg = SyntheticBuildingConfig(
        length_x=8.0,
        width_y=6.0,
        height_z=3.0,
        wall_thickness=0.20,
        point_density_per_sqm=80.0,
        noise_sigma=0.002,
    )
    pts_storey1, _ = generate_synthetic_building(cfg)
    pts_storey2, _ = generate_synthetic_building(cfg)
    pts_storey2[:, 2] += 3.0  # Stack second storey on top

    combined = np.vstack([pts_storey1, pts_storey2])

    levels = detect_levels(combined, bin_size=0.05)
    assert len(levels) == 3, f"Expected 3 levels (0, 3, 6), got {len(levels)}: {[l.elevation for l in levels]}"
    assert abs(levels[0].elevation - 0.0) < 0.15
    assert abs(levels[1].elevation - 3.0) < 0.15
    assert abs(levels[2].elevation - 6.0) < 0.15

    walls = extract_walls(combined, levels, min_wall_length=1.5)
    lvl1_walls = [w for w in walls if w.base_level_id == levels[0].id]
    lvl2_walls = [w for w in walls if w.base_level_id == levels[1].id]
    assert len(lvl1_walls) >= 4
    assert len(lvl2_walls) >= 4
