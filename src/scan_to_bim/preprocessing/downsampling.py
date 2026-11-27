"""Point cloud downsampling techniques including voxel grid filtering."""

from typing import Optional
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
    # Pack 3D grid coords into unique hash
    _, unique_indices = np.unique(grid_coords, axis=0, return_index=True)
    return points[unique_indices]
