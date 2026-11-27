"""Coordinate transformations and math utilities for point cloud processing."""

import numpy as np
from typing import Tuple, Optional


def spherical_to_cartesian(
    range_arr: np.ndarray,
    azimuth_arr: np.ndarray,
    elevation_arr: np.ndarray,
) -> np.ndarray:
    """Converts spherical coordinates to 3D Cartesian coordinates (X, Y, Z)."""
    cos_elevation = np.cos(elevation_arr)
    x = range_arr * cos_elevation * np.cos(azimuth_arr)
    y = range_arr * cos_elevation * np.sin(azimuth_arr)
    z = range_arr * np.sin(elevation_arr)
    return np.column_stack((x, y, z))


def apply_transformation(
    points: np.ndarray,
    rotation_matrix: np.ndarray,
    translation_vector: np.ndarray,
) -> np.ndarray:
    """Applies a 3x3 rotation matrix and 1x3 translation vector to an Nx3 point array."""
    if points.shape[1] != 3:
        raise ValueError(f"Expected Nx3 array, got shape {points.shape}")
    
    transformed = (points @ rotation_matrix.T) + translation_vector.reshape(1, 3)
    return transformed


def compute_bounding_box(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes axis-aligned bounding box (min_bound, max_bound)."""
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)
    return min_bound, max_bound
