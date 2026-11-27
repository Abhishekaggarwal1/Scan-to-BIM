"""Point cloud downsampling techniques including voxel grid filtering and out-of-core streaming."""

from typing import Optional, Iterable, Dict, Tuple
import numpy as np

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.05) -> np.ndarray:
    """Downsamples a point cloud using a 3D voxel grid.
    
    Args:
        points: (N, 3) numpy array of point coordinates.
        voxel_size: Size of the voxel cube in meters.
        
    Returns:
        (M, 3) downsampled numpy array where M <= N.
    """
    if len(points) == 0:
        return points

    if HAS_OPEN3D:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        downsampled = pcd.voxel_down_sample(voxel_size=voxel_size)
        return np.asarray(downsampled.points)

    # Pure NumPy fallback: voxel grid index grouping
    grid_coords = np.floor(points / voxel_size).astype(np.int64)
    _, unique_indices = np.unique(grid_coords, axis=0, return_index=True)
    return points[unique_indices]


def stream_voxel_downsample(
    chunks: Iterable[np.ndarray],
    voxel_size: float = 0.05,
    compute_centroid: bool = True,
) -> np.ndarray:
    """Out-of-core streaming voxel downsampling for processing massive point clouds (50M+ points).
    
    Accumulates points across incoming streaming chunks in an efficient voxel hash map,
    computing the exact centroid for each voxel without loading all points into RAM at once.
    
    Args:
        chunks: Iterable/Generator producing (K, 3) numpy arrays of point batches.
        voxel_size: Size of voxel cube in meters.
        compute_centroid: If True, computes the average centroid per voxel; if False, uses the first point.
        
    Returns:
        (M, 3) downsampled unified point cloud.
    """
    voxel_accumulator: Dict[Tuple[int, int, int], Tuple[np.ndarray, int]] = {}

    for chunk in chunks:
        if len(chunk) == 0:
            continue

        # Filter out NaN/inf
        valid = np.isfinite(chunk).all(axis=1)
        if not np.all(valid):
            chunk = chunk[valid]
        if len(chunk) == 0:
            continue

        coords = np.floor(chunk / voxel_size).astype(np.int64)

        if not compute_centroid:
            # Fast first-seen assignment
            for i in range(len(chunk)):
                key = (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2]))
                if key not in voxel_accumulator:
                    voxel_accumulator[key] = (chunk[i], 1)
        else:
            # Centroid accumulator: sum of points and count
            for i in range(len(chunk)):
                key = (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2]))
                if key in voxel_accumulator:
                    curr_sum, curr_count = voxel_accumulator[key]
                    voxel_accumulator[key] = (curr_sum + chunk[i], curr_count + 1)
                else:
                    voxel_accumulator[key] = (chunk[i].astype(np.float64), 1)

    if not voxel_accumulator:
        return np.empty((0, 3), dtype=float)

    if compute_centroid:
        downsampled = np.array([sum_pt / count for sum_pt, count in voxel_accumulator.values()], dtype=float)
    else:
        downsampled = np.array([pt for pt, _ in voxel_accumulator.values()], dtype=float)

    return downsampled
