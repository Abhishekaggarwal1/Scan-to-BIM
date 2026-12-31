"""Tests for close_corners: L corner, T junction, doorway left open, separate storeys, and openings staying in place."""

from scan_to_bim.bim.models import Wall, Centerline, Opening
from scan_to_bim.recognition.architectural.walls_phase1 import close_corners


def _w(wid: str, x0: float, y0: float, x1: float, y1: float, lvl: str = "lvl-01", ops=None) -> Wall:
    return Wall(
        id=wid,
        category="ArchitecturalWall",
        base_level_id=lvl,
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(start_point=[x0, y0, 0.0], end_point=[x1, y1, 0.0]),
        openings=ops or [],
    )


def test_close_corners_l_and_t_junction():
    w1 = _w("w1", 0.0, 0.0, 4.8, 0.0)
    w2 = _w("w2", 5.0, 0.25, 5.0, 4.0)  # L corner gap <= 0.45m
    w3 = _w("w3", 2.5, 0.30, 2.5, 3.0)  # T junction gap <= 0.45m
    out, fb, fa = close_corners([w1, w2, w3], max_dist=0.45)
    assert fa < fb
    assert abs(out[0].centerline.end_point[0] - 5.0) < 1e-3
    assert abs(out[1].centerline.start_point[1] - 0.0) < 1e-3
    assert abs(out[2].centerline.start_point[1] - 0.0) < 1e-3


def test_close_corners_leaves_doorway_open():
    w1 = _w("w1", 0.0, 0.0, 2.0, 0.0)
    w2 = _w("w2", 2.9, 0.0, 5.0, 0.0)  # 0.90m doorway gap
    out, _, _ = close_corners([w1, w2], max_dist=1.0)
    assert abs(out[0].centerline.end_point[0] - 2.0) < 1e-3
    assert abs(out[1].centerline.start_point[0] - 2.9) < 1e-3


def test_close_corners_respects_separate_storeys():
    w1 = _w("w1", 0.0, 0.0, 4.8, 0.0, lvl="lvl-01")
    w2 = _w("w2", 5.0, 0.20, 5.0, 4.0, lvl="lvl-02")
    out, fb, fa = close_corners([w1, w2], max_dist=0.45)
    assert fb == fa
    assert abs(out[0].centerline.end_point[0] - 4.8) < 1e-3


def test_close_corners_keeps_openings_in_world_place():
    op = Opening(id="op-1", category="Door", offset_from_start=1.5, sill_height=0.0, width=1.0, height=2.1)
    w1 = _w("w1", 0.2, 0.0, 5.0, 0.0, ops=[op])  # world X of opening = 0.2 + 1.5 = 1.7
    w2 = _w("w2", 0.0, 0.0, 0.0, 4.0)
    out, _, _ = close_corners([w1, w2], max_dist=0.45)
    new_start_x = out[0].centerline.start_point[0]
    assert abs(new_start_x - 0.0) < 1e-3
    assert abs((new_start_x + out[0].openings[0].offset_from_start) - 1.7) < 1e-3
