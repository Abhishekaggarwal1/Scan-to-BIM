"""Tests for Phase 0 benchmark metrics and top-view overlay generation."""

import numpy as np
from scan_to_bim.bim.models import ScanToBimModel, ScanMetadata, Level, Wall, Centerline, Column
from scan_to_bim.quality.benchmark import evaluate_against_ground_truth, save_top_view_overlay


def test_benchmark_metrics_and_overlay(tmp_path):
    np.random.seed(42)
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
                centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[8.0, 0.0, 0.0]),
            ),
        ],
    )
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
                centerline=Centerline(start_point=[0.0, 0.05, 0.0], end_point=[7.9, 0.05, 0.0]),
            ),
            Wall(
                id="p-false",
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                unconnected_height=3.0,
                thickness=0.20,
                centerline=Centerline(start_point=[0.0, 5.0, 0.0], end_point=[3.0, 5.0, 0.0]),
            ),
        ],
        columns=[
            Column(
                id="c-false",
                base_level_id="lvl-01",
                height=3.0,
                profile="Rectangular",
                dimensions=[0.3, 0.3],
                location=[4.0, 3.0, 0.0],
            )
        ],
    )

    m = evaluate_against_ground_truth(pred, gt)
    assert m.precision == 0.5
    assert m.recall == 1.0
    assert m.false_walls == 1
    assert m.false_columns == 1
    assert abs(m.mean_position_error_m - 0.05) < 1e-3

    pts = np.random.uniform(-1.0, 9.0, size=(500, 3))
    png = save_top_view_overlay(pts, pred, tmp_path / "overlay.png", gt_model=gt)
    assert png.exists()
