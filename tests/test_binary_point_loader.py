"""Tests for the .s2bpts binary point cloud loader and CLI integration."""

import json
import struct
import numpy as np
import pytest

from scan_to_bim.datasets.synthetic.generator import generate_synthetic_building, SyntheticBuildingConfig
from scan_to_bim.pipeline.orchestrator import load_binary_points, main


def _write_s2bpts(path, points: np.ndarray) -> None:
    pts = np.ascontiguousarray(points, dtype="<f8")
    with open(path, "wb") as f:
        f.write(b"S2BPTS01")
        f.write(struct.pack("<Q", len(pts)))
        f.write(pts.tobytes())


def test_load_binary_points_roundtrip(tmp_path):
    np.random.seed(42)
    pts = np.random.uniform(-10.0, 20.0, size=(500, 3))
    bin_path = tmp_path / "cloud.s2bpts"
    _write_s2bpts(bin_path, pts)

    loaded = load_binary_points(bin_path)
    assert loaded.shape == (500, 3)
    assert np.allclose(loaded, pts)


def test_cli_accepts_s2bpts_and_exports_json(tmp_path):
    np.random.seed(42)
    cfg = SyntheticBuildingConfig(
        length_x=8.0,
        width_y=6.0,
        height_z=3.0,
        point_density_per_sqm=60.0,
    )
    pts, _ = generate_synthetic_building(cfg)
    bin_path = tmp_path / "building.s2bpts"
    out_json = tmp_path / "model.json"
    out_report = tmp_path / "report.json"
    _write_s2bpts(bin_path, pts)

    rc = main(["--input", str(bin_path), "--output", str(out_json), "--report", str(out_report)])
    assert rc == 0
    assert out_json.exists()
    assert out_report.exists()

    with open(out_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert len(data["walls"]) >= 4
