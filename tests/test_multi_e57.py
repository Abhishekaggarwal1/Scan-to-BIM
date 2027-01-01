"""Tests for loading and merging multiple E57 files via CLI."""

import json
import numpy as np
import pye57

from scan_to_bim.datasets.synthetic.generator import generate_synthetic_building, SyntheticBuildingConfig
from scan_to_bim.pipeline.orchestrator import main


def test_cli_merges_multiple_e57_files(tmp_path):
    np.random.seed(42)
    cfg = SyntheticBuildingConfig(length_x=6.0, width_y=6.0, height_z=3.0, point_density_per_sqm=50.0)
    pts1, _ = generate_synthetic_building(cfg)
    pts2, _ = generate_synthetic_building(cfg)
    pts2[:, 0] += 8.0  # Second building/wing shifted +8m in X

    f1 = tmp_path / "interior.e57"
    f2 = tmp_path / "exterior.e57"
    for fp, pts in ((f1, pts1), (f2, pts2)):
        with pye57.E57(str(fp), mode="w") as e57:
            e57.write_scan_raw({"cartesianX": pts[:, 0], "cartesianY": pts[:, 1], "cartesianZ": pts[:, 2]})

    out_json = tmp_path / "merged.json"
    out_rep = tmp_path / "report.json"
    rc = main(["--input", str(f1), str(f2), "--output", str(out_json), "--report", str(out_rep), "--voxel-size", "0.08"])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data["walls"]) >= 4
    assert "interior.e57" in data["metadata"]["sourceFile"]
    assert "exterior.e57" in data["metadata"]["sourceFile"]
