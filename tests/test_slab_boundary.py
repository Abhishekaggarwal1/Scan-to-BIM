"""Tests for concave slab boundary extraction following outer room edges."""

import numpy as np
from shapely.geometry import Polygon

from scan_to_bim.bim.models import Level
from scan_to_bim.recognition.architectural.floors import extract_floors


def _l_shape_floor_points() -> np.ndarray:
    rng = np.random.default_rng(42)
    # Bottom wing: x in [0, 10], y in [0, 4] (area = 40)
    a_x = rng.uniform(0.0, 10.0, 2000)
    a_y = rng.uniform(0.0, 4.0, 2000)
    # Left wing: x in [0, 4], y in [4, 10] (area = 24) -> total L-shape area = 64
    b_x = rng.uniform(0.0, 4.0, 1200)
    b_y = rng.uniform(4.0, 10.0, 1200)
    x = np.concatenate([a_x, b_x])
    y = np.concatenate([a_y, b_y])
    z = rng.normal(0.0, 0.005, len(x))
    return np.column_stack([x, y, z])


def test_l_shape_floor_follows_outer_edge_not_convex_hull():
    pts = _l_shape_floor_points()
    levels = [Level(id="lvl-01", name="Level 1", elevation=0.0)]
    floors = extract_floors(pts, levels)
    assert len(floors) == 1

    poly = Polygon([(p[0], p[1]) for p in floors[0].boundary])
    assert poly.is_valid
    # True L-shape area is 64 m^2; convex hull area is 82 m^2
    assert 56.0 <= poly.area <= 72.0, f"Expected concave L-shape area near 64 m^2, got {poly.area:.1f} m^2"
