"""Multi-scan point cloud registration and alignment tools."""

from typing import List, Tuple, Optional, Dict, Any
import numpy as np

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


def check_bounding_box_overlap(box_a: Tuple[np.ndarray, np.ndarray], box_b: Tuple[np.ndarray, np.ndarray]) -> float:
    """Calculates 3D IoU (Intersection over Union) of two axis-aligned bounding boxes.
    
    Args:
        box_a: (min_xyz, max_xyz)
        box_b: (min_xyz, max_xyz)
        
    Returns:
        Intersection over Union volume ratio between 0.0 and 1.0.
    """
    min_a, max_a = box_a
    min_b, max_b = box_b

    overlap_min = np.maximum(min_a, min_b)
    overlap_max = np.minimum(max_a, max_b)
    overlap_dims = np.maximum(0.0, overlap_max - overlap_min)
    intersection_vol = float(np.prod(overlap_dims))

    if intersection_vol <= 0.0:
        return 0.0

    vol_a = float(np.prod(np.maximum(0.0, max_a - min_a)))
    vol_b = float(np.prod(np.maximum(0.0, max_b - min_b)))
    union_vol = vol_a + vol_b - intersection_vol

    return intersection_vol / union_vol if union_vol > 0.0 else 0.0


def compute_rigid_transform_svd(source: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes optimal rigid rotation (3x3) and translation (3,) aligning source to target using SVD (Kabsch algorithm).
    
    Requires source and target to have 1-to-1 correspondences of identical shape (N, 3).
    """
    if len(source) < 3 or len(source) != len(target):
        raise ValueError("Source and target must have identical shape (N >= 3, 3)")

    centroid_src = np.mean(source, axis=0)
    centroid_tgt = np.mean(target, axis=0)

    p_src = source - centroid_src
    p_tgt = target - centroid_tgt

    h = p_src.T @ p_tgt
    u, s, vt = np.linalg.svd(h)
    r = vt.T @ u.T

    # Special reflection check
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T

    t = centroid_tgt - r @ centroid_src
    return r, t


def register_scans_icp(
    source_points: np.ndarray,
    target_points: np.ndarray,
    max_correspondence_distance: float = 0.50,
    max_iterations: int = 50,
    initial_transform: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Registers source points onto target points using Iterative Closest Point (ICP).
    
    Args:
        source_points: (N, 3) moving point cloud.
        target_points: (M, 3) fixed reference point cloud.
        max_correspondence_distance: Search radius in meters for nearest-neighbor pairing.
        max_iterations: Maximum optimization iterations.
        initial_transform: Optional (4, 4) initial guess transformation matrix.
        
    Returns:
        Tuple of:
          - (N, 3) aligned source points
          - (4, 4) transformation matrix [R | t]
          - fitness score (inlier ratio)
    """
    if len(source_points) == 0 or len(target_points) == 0:
        return source_points, np.eye(4), 0.0

    init_trans = initial_transform if initial_transform is not None else np.eye(4)

    if HAS_OPEN3D:
        src_pcd = o3d.geometry.PointCloud()
        src_pcd.points = o3d.utility.Vector3dVector(source_points)

        tgt_pcd = o3d.geometry.PointCloud()
        tgt_pcd.points = o3d.utility.Vector3dVector(target_points)

        # Perform Point-to-Point ICP for general point cloud robustness
        reg_result = o3d.pipelines.registration.registration_icp(
            src_pcd,
            tgt_pcd,
            max_correspondence_distance=max_correspondence_distance,
            init=init_trans,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations),
        )

        transform_4x4 = np.asarray(reg_result.transformation)
        fitness = float(reg_result.fitness)

        # Apply transformation to source points
        src_homo = np.hstack((source_points, np.ones((len(source_points), 1))))
        aligned_points = (transform_4x4 @ src_homo.T).T[:, :3]

        return aligned_points, transform_4x4, fitness

    # Fallback nearest-neighbor ICP via SciPy KDTree
    from scipy.spatial import cKDTree

    tree = cKDTree(target_points)
    current_pts = np.copy(source_points)
    current_transform = np.copy(init_trans)

    # Apply initial transform if not identity
    if not np.allclose(init_trans, np.eye(4)):
        src_homo = np.hstack((current_pts, np.ones((len(current_pts), 1))))
        current_pts = (init_trans @ src_homo.T).T[:, :3]

    fitness = 0.0
    for _ in range(max_iterations):
        distances, indices = tree.query(current_pts, distance_upper_bound=max_correspondence_distance)
        valid = distances < max_correspondence_distance
        if np.sum(valid) < 10:
            break

        src_matched = current_pts[valid]
        tgt_matched = target_points[indices[valid]]

        r, t = compute_rigid_transform_svd(src_matched, tgt_matched)
        step_transform = np.eye(4)
        step_transform[:3, :3] = r
        step_transform[:3, 3] = t

        # Update points and cumulative transform
        current_pts = (r @ current_pts.T).T + t
        current_transform = step_transform @ current_transform
        fitness = float(np.sum(valid) / len(source_points))

        if np.linalg.norm(t) < 1e-4 and np.abs(np.trace(r) - 3.0) < 1e-4:
            break

    return current_pts, current_transform, fitness
