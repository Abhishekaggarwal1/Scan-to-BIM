"""Tests for E57Reader pose handling and point cloud reading."""

import math
import numpy as np
import pye57
import pytest

from scan_to_bim.e57.reader import E57Reader


def test_e57_reader_pose_not_crashed_or_double_applied(tmp_path):
    e57_path = tmp_path / "posed_scan.e57"
    raw_points = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ], dtype=float)

    # 90 degree rotation around Z axis: quaternion [w, x, y, z] = [cos(pi/4), 0, 0, sin(pi/4)]
    angle = math.pi / 2.0
    quat = np.array([math.cos(angle / 2.0), 0.0, 0.0, math.sin(angle / 2.0)], dtype=float)
    translation = np.array([10.0, 20.0, 5.0], dtype=float)

    with pye57.E57(str(e57_path), mode="w") as e57:
        e57.write_scan_raw(
            {
                "cartesianX": raw_points[:, 0],
                "cartesianY": raw_points[:, 1],
                "cartesianZ": raw_points[:, 2],
            },
            rotation=quat,
            translation=translation,
        )

    reader = E57Reader(e57_path)

    # 1. get_info() should parse 3x3 rotation_matrix and translation without crashing
    info = reader.get_info()
    assert info.scan_count == 1
    assert info.scans[0].pose.rotation_matrix.shape == (3, 3)
    expected_rot = np.array([
        [0.0, -1.0, 0.0],
        [1.0,  0.0, 0.0],
        [0.0,  0.0, 1.0],
    ])
    assert np.allclose(info.scans[0].pose.rotation_matrix, expected_rot, atol=1e-6)
    assert np.allclose(info.scans[0].pose.translation, translation, atol=1e-6)

    # 2. read_scan(transform_to_global=True) should apply pose ONCE (via pye57 transform=True)
    global_pts = reader.read_scan(0, transform_to_global=True)
    expected_global = (raw_points @ expected_rot.T) + translation
    assert np.allclose(global_pts, expected_global, atol=1e-6)

    # 3. read_scan(transform_to_global=False) should return raw local coordinates
    local_pts = reader.read_scan(0, transform_to_global=False)
    assert np.allclose(local_pts, raw_points, atol=1e-6)
