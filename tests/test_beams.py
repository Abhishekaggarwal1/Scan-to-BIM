"""Tests for structural beam recognition and wall false-positive rejection."""

import numpy as np
import pytest

from scan_to_bim.datasets.synthetic.generator import (
    generate_synthetic_building,
    SyntheticBuildingConfig,
    _sample_planar_rectangle,
)
from scan_to_bim.pipeline.orchestrator import process_point_cloud
from scan_to_bim.recognition.architectural.levels import detect_levels
from scan_to_bim.recognition.structural.beams import extract_beams


def test_no_false_positive_beams_in_synthetic_building():
    np.random.seed(42)
    cfg = SyntheticBuildingConfig()
    points, _ = generate_synthetic_building(cfg)
    model, _ = process_point_cloud(points, voxel_size=0.05)
    assert len(model.beams) == 0, f"Expected 0 beams in synthetic building, got {len(model.beams)}"


def test_detects_real_suspended_beam_below_ceiling():
    np.random.seed(42)
    cfg = SyntheticBuildingConfig(
        length_x=8.0,
        width_y=6.0,
        height_z=3.0,
        wall_thickness=0.20,
        point_density_per_sqm=80.0,
        noise_sigma=0.002,
    )
    points, _ = generate_synthetic_building(cfg)

    # Add a real beam spanning X=[1.0, 7.0] at Y=3.0, Z=[2.50, 2.90], width=0.30
    beam_soffit = _sample_planar_rectangle(
        origin=np.array([1.0, 2.85, 2.50]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.30, 0.0]),
        density=150.0,
    )
    beam_side1 = _sample_planar_rectangle(
        origin=np.array([1.0, 2.85, 2.50]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 0.40]),
        density=150.0,
    )
    beam_side2 = _sample_planar_rectangle(
        origin=np.array([1.0, 3.15, 2.50]),
        u_vec=np.array([6.0, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, 0.40]),
        density=150.0,
    )
    combined = np.vstack([points, beam_soffit, beam_side1, beam_side2])

    levels = detect_levels(combined)
    beams = extract_beams(combined, levels)
    assert len(beams) == 1
    assert abs(beams[0].start_point[1] - 3.0) < 0.25
    assert abs(beams[0].end_point[1] - 3.0) < 0.25
