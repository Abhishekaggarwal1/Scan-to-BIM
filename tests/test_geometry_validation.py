"""Unit tests for geometry validation and auto-correction."""

from scan_to_bim.bim.models import (
    Beam,
    Centerline,
    Column,
    Level,
    Opening,
    ScanMetadata,
    ScanToBimModel,
    Wall,
)
from scan_to_bim.geometry.validation import ValidationConfig, validate_and_correct_model


def _model(walls=None, columns=None, beams=None) -> ScanToBimModel:
    return ScanToBimModel(
        metadata=ScanMetadata(source_file="t.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=walls or [],
        columns=columns or [],
        beams=beams or [],
    )


def _wall(wid, x0, y0, x1, y1, t=0.20, ops=None, lvl="lvl-01") -> Wall:
    return Wall(
        id=wid, category="ArchitecturalWall", base_level_id=lvl,
        unconnected_height=3.0, thickness=t,
        centerline=Centerline(start_point=[x0, y0, 0.0], end_point=[x1, y1, 0.0]),
        openings=ops or [],
    )


def test_collinear_gap_and_offset_fixed():
    w1 = _wall("w1", 0.0, 0.0, 5.0, 0.0)
    w2 = _wall("w2", 5.004, 0.003, 8.0, 0.003)  # 4mm short, 3mm sideways offset
    out, issues = validate_and_correct_model(_model(walls=[w1, w2]))
    w2_out = out.walls[1]
    assert abs(w2_out.centerline.start_point[0] - 5.0) < 1e-4
    assert abs(w2_out.centerline.start_point[1] - 0.0) < 1e-4
    assert any(i.issue_type == "collinear_align" and i.action == "fixed" for i in issues)


def test_door_gap_stays_open():
    w1 = _wall("w1", 0.0, 0.0, 2.0, 0.0)
    w2 = _wall("w2", 2.90, 0.0, 6.0, 0.0)  # 900mm doorway
    out, _ = validate_and_correct_model(_model(walls=[w1, w2]))
    assert abs(out.walls[0].centerline.end_point[0] - 2.0) < 1e-4
    assert abs(out.walls[1].centerline.start_point[0] - 2.90) < 1e-4


def test_flush_walls_different_thickness_preserve_flush_face():
    w1 = _wall("w1", 0.0, 0.0, 5.0, 0.0, t=0.30)  # bottom face at y = -0.15
    w2 = _wall("w2", 5.004, 0.05, 8.0, 0.05, t=0.20)  # bottom face at y = -0.05? Wait: flush at +0.05 (0.15 - 0.10 = 0.05)
    out, _ = validate_and_correct_model(_model(walls=[w1, w2]))
    assert abs(out.walls[1].centerline.start_point[1] - 0.05) < 1e-4


def test_l_corner_and_t_junction_and_x_crossing():
    w1 = _wall("w1", 0.0, 0.0, 4.994, 0.0)
    w2 = _wall("w2", 5.0, 0.005, 5.0, 4.0)  # L-corner within 10mm
    w3 = _wall("w3", 2.5, 0.006, 2.5, 3.0)  # T-junction within 10mm
    w4 = _wall("w4", 1.0, -1.0, 1.0, 2.0)   # X-crossing with w1
    out, issues = validate_and_correct_model(_model(walls=[w1, w2, w3, w4]))
    assert abs(out.walls[0].centerline.end_point[0] - 5.0) < 1e-4
    assert abs(out.walls[2].centerline.start_point[1] - 0.0) < 1e-4
    assert any(i.issue_type == "x_crossing" and i.action == "flagged" for i in issues)


def test_opening_rehosting_keeps_world_position():
    op = Opening(id="op-1", category="Door", offset_from_start=1.5, sill_height=0.0, width=1.0, height=2.1)
    w1 = _wall("w1", 0.005, 0.0, 5.0, 0.0, ops=[op])  # world X = 1.505
    w2 = _wall("w2", 0.0, -1.0, 0.0, 3.0)
    out, issues = validate_and_correct_model(_model(walls=[w1, w2]))
    new_s = out.walls[0].centerline.start_point[0]
    assert abs((new_s + out.walls[0].openings[0].offset_from_start) - 1.505) < 1e-4
    assert any(i.issue_type == "opening_rehosted" for i in issues)


def test_unsupported_beam_flagged_and_dry_run_and_idempotent():
    bm = Beam(id="bm-1", level_id="lvl-01", start_point=[0.0, 5.0, 2.8], end_point=[4.0, 5.0, 2.8])
    w1 = _wall("w1", 0.0, 0.0, 5.0, 0.0)
    w2 = _wall("w2", 5.004, 0.003, 8.0, 0.003)
    m = _model(walls=[w1, w2], beams=[bm])

    dry_out, _ = validate_and_correct_model(m, ValidationConfig(dry_run=True))
    assert abs(dry_out.walls[1].centerline.start_point[0] - 5.004) < 1e-6

    out1, issues1 = validate_and_correct_model(m)
    out2, _ = validate_and_correct_model(out1)
    assert abs(out1.walls[1].centerline.start_point[0] - out2.walls[1].centerline.start_point[0]) < 1e-6
    assert any(i.issue_type.startswith("unsupported_beam") and i.action == "flagged" for i in issues1)


def test_thickness_rounding_and_corner_point_verification():
    import numpy as np
    from scan_to_bim.geometry.validation import round_wall_thickness, verify_corners_against_points

    assert round_wall_thickness(0.192) == 0.20
    assert round_wall_thickness(0.244) == 0.24
    assert round_wall_thickness(0.173) == 0.17

    w = _wall("w1", 0.0, 0.0, 5.0, 0.0)
    # Points only near start (0,0), none near end (5,0)
    pts = np.array([[0.05, 0.0, 1.0], [0.10, 0.05, 1.5], [0.0, -0.05, 2.0]])
    issues = verify_corners_against_points([w], pts, search_radius_m=0.30)
    assert len(issues) == 1
    assert issues[0].issue_type == "unsupported_corner_end"


def test_overlapping_parallel_walls_within_body_thickness_removed():
    w1 = _wall("w1", 0.0, 0.0, 6.0, 0.0, t=0.20)
    w2 = _wall("w2", 0.5, 0.22, 5.5, 0.22, t=0.20)  # 0.22m apart -> bodies touch/overlap
    out, issues = validate_and_correct_model(_model(walls=[w1, w2]))
    assert len(out.walls) == 1
    assert any(i.issue_type == "overlapping_wall_removed" and i.action == "fixed" for i in issues)
