"""Tests for synthetic scan generation, geometric preprocessing, architectural/structural BIM reconstruction, and quality verification."""

import json
from pathlib import Path
import numpy as np
import pytest

from scan_to_bim.datasets.synthetic.generator import generate_synthetic_building, SyntheticBuildingConfig
from scan_to_bim.preprocessing.downsampling import voxel_downsample
from scan_to_bim.preprocessing.cleaning import remove_statistical_outliers
from scan_to_bim.recognition.architectural.levels import detect_levels
from scan_to_bim.recognition.architectural.walls import extract_walls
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
    # RMSE for synthetic building with 3mm noise should be under 20mm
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
    assert len(data["walls"]) >= 4
