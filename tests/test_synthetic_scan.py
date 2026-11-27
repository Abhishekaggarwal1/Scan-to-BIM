"""Tests for synthetic scan generation, geometric preprocessing, architectural/structural BIM reconstruction, and quality verification."""

import json
import math
from pathlib import Path
import numpy as np
import pytest

from scan_to_bim.datasets.synthetic.generator import generate_synthetic_building, SyntheticBuildingConfig
from scan_to_bim.preprocessing.downsampling import voxel_downsample, stream_voxel_downsample
from scan_to_bim.preprocessing.cleaning import remove_statistical_outliers
from scan_to_bim.preprocessing.registration import compute_rigid_transform_svd, register_scans_icp
from scan_to_bim.recognition.architectural.levels import detect_levels
from scan_to_bim.recognition.architectural.walls import extract_walls
from scan_to_bim.recognition.architectural.spaces import extract_rooms_from_walls
from scan_to_bim.recognition.architectural.floors import extract_floors
from scan_to_bim.recognition.architectural.ceilings import extract_ceilings
from scan_to_bim.recognition.structural.columns import extract_columns
from scan_to_bim.quality.reports import generate_quality_report
from scan_to_bim.pipeline.orchestrator import process_point_cloud
from scan_to_bim.bim.json_export import export_model_to_json


def test_synthetic_building_generation():
    cfg = SyntheticBuildingConfig(
        length_x=10.0,
        width_y=8.0,
        height_z=3.0,
        wall_thickness=0.20,
        point_density_per_sqm=50.0,
    )
    points, gt = generate_synthetic_building(cfg)
    assert points.shape[1] == 3
    assert len(points) > 1000
    assert len(gt["walls"]) == 4
    assert len(gt["levels"]) == 2


def test_preprocessing_downsample_and_clean():
    cfg = SyntheticBuildingConfig(point_density_per_sqm=40.0)
    points, _ = generate_synthetic_building(cfg)
    
    downsampled = voxel_downsample(points, voxel_size=0.10)
    assert len(downsampled) <= len(points)
    assert len(downsampled) > 100

    cleaned, mask = remove_statistical_outliers(downsampled, nb_neighbors=10, std_ratio=2.5)
    assert len(cleaned) <= len(downsampled)
    assert len(cleaned) > 50


def test_streaming_voxel_downsample():
    # Test out-of-core chunk streaming
    pts_part1 = np.random.uniform(0, 5, size=(500, 3))
    pts_part2 = np.random.uniform(0, 5, size=(500, 3))

    def chunk_generator():
        yield pts_part1
        yield pts_part2

    downsampled = stream_voxel_downsample(chunk_generator(), voxel_size=0.20)
    assert len(downsampled) > 10
    assert len(downsampled) < 1000


def test_multi_scan_registration_icp():
    # Create target points and rigid transform source points
    target = np.random.uniform(-5, 5, size=(200, 3))
    # True rotation 15 degrees around Z axis + translation [0.2, -0.3, 0.0]
    angle = math.radians(15.0)
    r_true = np.array([
        [math.cos(angle), -math.sin(angle), 0],
        [math.sin(angle),  math.cos(angle), 0],
        [0, 0, 1]
    ])
    t_true = np.array([0.2, -0.3, 0.0])

    source = (r_true @ target.T).T + t_true

    # 1. Exact SVD Kabsch test
    r_est, t_est = compute_rigid_transform_svd(source, target)
    source_aligned = (r_est @ source.T).T + t_est
    assert np.allclose(source_aligned, target, atol=1e-5)

    # 2. ICP test with perturbation
    aligned_pts, transform_4x4, fitness = register_scans_icp(
        source, target, max_correspondence_distance=0.50, max_iterations=30
    )
    assert fitness > 0.80


def test_level_detection():
    cfg = SyntheticBuildingConfig(height_z=3.20, point_density_per_sqm=60.0)
    points, gt = generate_synthetic_building(cfg)
    levels = detect_levels(points, bin_size=0.05)
    
    assert len(levels) >= 2
    assert abs(levels[0].elevation - 0.0) < 0.15
    assert abs(levels[-1].elevation - 3.20) < 0.20


def test_wall_extraction():
    cfg = SyntheticBuildingConfig(
        length_x=8.0,
        width_y=6.0,
        height_z=3.0,
        wall_thickness=0.20,
        point_density_per_sqm=80.0,
        noise_sigma=0.002,
    )
    points, gt = generate_synthetic_building(cfg)
    levels = detect_levels(points)
    walls = extract_walls(points, levels, min_wall_length=1.5)
    
    assert len(walls) >= 4
    for w in walls:
        assert w.unconnected_height > 2.5
        assert 0.08 <= w.thickness <= 0.45
        assert w.provenance.confidence > 0.5


def test_room_and_space_detection():
    cfg = SyntheticBuildingConfig(
        length_x=8.0,
        width_y=6.0,
        height_z=3.0,
        wall_thickness=0.20,
        point_density_per_sqm=60.0,
    )
    points, _ = generate_synthetic_building(cfg)
    levels = detect_levels(points)
    walls = extract_walls(points, levels, min_wall_length=1.5)
    rooms = extract_rooms_from_walls(walls, levels)

    assert len(rooms) >= 1
    # 8.0m x 6.0m room should have area near 48 m²
    assert 40.0 <= rooms[0].area_sqm <= 55.0
    # Perimeter near 28m
    assert 24.0 <= rooms[0].perimeter_m <= 32.0
    assert len(rooms[0].boundary_polygon) >= 4


def test_curved_wall_detection():
    # Synthesize points along a cylindrical arc: R = 4.0m, theta in [0, pi/2], height 3.0m
    theta = np.linspace(0.1, 1.4, 200)
    z = np.linspace(0.3, 2.7, 40)
    theta_grid, z_grid = np.meshgrid(theta, z)
    
    r = 4.0
    x = r * np.cos(theta_grid).flatten()
    y = r * np.sin(theta_grid).flatten()
    z = z_grid.flatten()
    arc_points = np.column_stack((x, y, z))

    from scan_to_bim.bim.models import Level
    levels = [Level(id="lvl-01", name="Level 1", elevation=0.0), Level(id="lvl-02", name="Level 2", elevation=3.0)]

    walls = extract_walls(arc_points, levels, min_points_per_wall=30, detect_curved_walls=True)
    arc_walls = [w for w in walls if w.centerline.geometry_type == "Arc"]
    assert len(arc_walls) >= 1
    assert abs(arc_walls[0].centerline.radius - 4.0) < 0.20
    assert arc_walls[0].centerline.mid_point is not None


def test_floors_and_ceilings_extraction():
    cfg = SyntheticBuildingConfig(length_x=8.0, width_y=6.0, height_z=3.0, point_density_per_sqm=50.0)
    points, _ = generate_synthetic_building(cfg)
    levels = detect_levels(points)
    
    floors = extract_floors(points, levels)
    ceilings = extract_ceilings(points, levels)
    
    assert len(floors) >= 1
    assert len(ceilings) >= 1
    assert floors[0].thickness == 0.20
    assert len(floors[0].boundary) >= 4


def test_quality_assurance_evaluation():
    cfg = SyntheticBuildingConfig(length_x=8.0, width_y=6.0, height_z=3.0, point_density_per_sqm=60.0)
    points, _ = generate_synthetic_building(cfg)
    model, report = process_point_cloud(points, source_name="qa_test.e57", voxel_size=0.08)
    
    assert report.total_walls_evaluated >= 4
    assert report.mean_wall_rmse_mm < 25.0
    assert "A" in report.overall_quality_grade or "B" in report.overall_quality_grade


def test_end_to_end_pipeline_and_json_export(tmp_path):
    cfg = SyntheticBuildingConfig(
        length_x=8.0,
        width_y=6.0,
        height_z=3.0,
        wall_thickness=0.20,
        point_density_per_sqm=80.0,
    )
    points, _ = generate_synthetic_building(cfg)
    model, quality = process_point_cloud(points, source_name="test_scan.e57", voxel_size=0.08)
    
    assert len(model.levels) >= 2
    assert len(model.walls) >= 4
    assert len(model.floors) >= 1
    assert len(model.ceilings) >= 1
    assert len(model.rooms) >= 1

    out_file = tmp_path / "test_model.json"
    exported_path = export_model_to_json(model, out_file)
    assert exported_path.exists()

    with open(exported_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["version"] == "1.0.0"
    assert "metadata" in data
    assert "levels" in data
    assert "walls" in data
    assert "floors" in data
    assert "ceilings" in data
    assert "rooms" in data
    assert len(data["walls"]) >= 4
    assert len(data["rooms"]) >= 1
