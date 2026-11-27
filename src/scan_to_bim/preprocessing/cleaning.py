"""Statistical and radius outlier removal filters for noise reduction."""

from typing import Tuple
import numpy as np
from scipy.spatial import cKDTree

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


def remove_statistical_outliers(
    points: np.ndarray,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Removes statistical outliers where distance to k-NN exceeds mean + std_ratio * std.
    
    Returns:
        (filtered_points, inlier_indices)
    """
    if len(points) < nb_neighbors:
        return points, np.arange(len(points))

    if HAS_OPEN3D:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
        inlier_mask = np.asarray(ind)
        return np.asarray(cl.points), inlier_mask

    # SciPy cKDTree implementation
    tree = cKDTree(points)
    # Query distance to k+1 nearest neighbors (first neighbor is self)
    distances, _ = tree.query(points, k=nb_neighbors + 1, workers=-1)
    mean_dist = np.mean(distances[:, 1:], axis=1)

    mu = np.mean(mean_dist)
    sigma = np.std(mean_dist)
    threshold = mu + std_ratio * sigma

    inlier_mask = np.where(mean_dist <= threshold)[0]
    return points[inlier_mask], inlier_mask
