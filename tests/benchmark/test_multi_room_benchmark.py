"""Multi-room complex building benchmark test evaluating runtime throughput and accuracy."""

import time
import numpy as np
import pytest

from scan_to_bim.datasets.synthetic.generator import generate_synthetic_building, SyntheticBuildingConfig
from scan_to_bim.pipeline.orchestrator import process_point_cloud


def test_multi_room_pipeline_benchmark():
    # Room 1: 0 to 6 in X, 0 to 6 in Y
    cfg_room1 = SyntheticBuildingConfig(length_x=6.0, width_y=6.0, height_z=3.0, point_density_per_sqm=50.0)
    pts1, _ = generate_synthetic_building(cfg_room1)

    # Room 2: 6 to 12 in X, 0 to 6 in Y (shifted by +6.0m in X)
    cfg_room2 = SyntheticBuildingConfig(length_x=6.0, width_y=6.0, height_z=3.0, point_density_per_sqm=50.0)
    pts2, _ = generate_synthetic_building(cfg_room2)
    pts2[:, 0] += 6.0

    combined_points = np.vstack((pts1, pts2))

    t_start = time.perf_counter()
    model, quality = process_point_cloud(
        combined_points,
        source_name="benchmark_multi_room.e57",
        voxel_size=0.08,
    )
    t_elapsed = time.perf_counter() - t_start

    throughput = len(combined_points) / t_elapsed
    print(f"\n[BENCHMARK] Ingested: {len(combined_points):,} points | Elapsed: {t_elapsed:.2f}s | Throughput: {throughput:,.0f} pts/sec")

    # Assertions on BIM reconstruction
    assert len(model.levels) >= 2
    assert len(model.walls) >= 4
    assert len(model.floors) >= 1
    assert len(model.ceilings) >= 1
    assert quality.mean_wall_rmse_mm < 25.0
    assert t_elapsed < 30.0  # Must complete under 30 seconds
