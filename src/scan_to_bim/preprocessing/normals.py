"""Surface normal estimation using local neighborhood covariance analysis."""

import numpy as np
from scipy.spatial import cKDTree

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


def estimate_normals(
    points: np.ndarray,
    knn: int = 30,
) -> np.ndarray:
    """Estimates surface normal vectors for an (N, 3) point cloud.
    
    Returns:
        (N, 3) array of unit normal vectors.
    """
    if len(points) == 0:
        return np.empty((0, 3), dtype=float)

    if HAS_OPEN3D:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamKNN(knn=knn)
        )
        return np.asarray(pcd.normals)

    # Vectorized / SciPy cKDTree neighborhood covariance (PCA)
    tree = cKDTree(points)
    _, indices = tree.query(points, k=min(knn, len(points)), workers=-1)

    normals = np.zeros_like(points)
    for i, idxs in enumerate(indices):
        neighborhood = points[idxs]
        centered = neighborhood - np.mean(neighborhood, axis=0)
        cov = centered.T @ centered
        # Smallest eigenvalue's eigenvector corresponds to normal
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        normal = eigenvectors[:, 0]
        # Normalize
        norm = np.linalg.norm(normal)
        normals[i] = normal / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0])

    return normals
