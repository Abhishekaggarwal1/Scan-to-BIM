"""Tests for 1D Gaussian+Uniform mixture wall measurement under 0-50% clutter."""

import numpy as np
from scan_to_bim.bim.models import Wall, Centerline
from scan_to_bim.recognition.architectural.walls_phase1 import measure_wall_mixture


def _synth_wall_with_clutter(thickness: float, clutter_frac: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_wall = 1200
    n_clutter = int(n_wall * clutter_frac / max(1.0 - clutter_frac, 0.05))
    u = rng.uniform(0.0, 6.0, size=n_wall)
    z = rng.uniform(0.2, 2.8, size=n_wall)
    side = rng.choice([-0.5, 0.5], size=n_wall)
    v = side * thickness + rng.normal(0.0, 0.004, size=n_wall)
    pts_wall = np.column_stack([u, v, z])

    if n_clutter > 0:
        cu = rng.uniform(0.0, 6.0, size=n_clutter)
        cv = rng.uniform(-0.35, 0.35, size=n_clutter)
        cz = rng.uniform(0.2, 2.8, size=n_clutter)
        pts = np.vstack([pts_wall, np.column_stack([cu, cv, cz])])
    else:
        pts = pts_wall

    wall = Wall(
        id="w-test",
        category="ArchitecturalWall",
        base_level_id="lvl-01",
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[6.0, 0.0, 0.0]),
    )
    return wall, pts


def test_mixture_measurement_known_thickness_and_clutter():
    for clutter in (0.0, 0.25, 0.50):
        wall, pts = _synth_wall_with_clutter(thickness=0.24, clutter_frac=clutter)
        res = measure_wall_mixture(wall, pts)
        assert res["both_faces_visible"] is True
        assert abs(res["thickness"] - 0.24) <= 0.015, f"clutter={clutter}, got t={res['thickness']}"
        assert res["face_noise_mm"] <= 10.0
        assert res["clutter_share"] >= clutter * 0.6
        assert 0.0 <= res["score"] <= 1.0
