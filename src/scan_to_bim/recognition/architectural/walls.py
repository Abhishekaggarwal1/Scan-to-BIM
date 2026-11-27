"""Architectural wall detection using iterative RANSAC line fitting and dual-surface thickness estimation."""

from typing import List, Tuple, Optional
import numpy as np

from scan_to_bim.bim.models import Wall, Centerline, WallProvenance, Level
from scan_to_bim.geometry.intersections import snap_wall_intersections


def _fit_ransac_line_2d(
    points_xy: np.ndarray,
    distance_threshold: float = 0.15,
    max_trials: int = 200,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Finds the dominant 2D line using RANSAC.
    
    Returns:
        ((origin, unit_vector), inlier_indices)
    """
    n_points = len(points_xy)
    if n_points < 10:
        return None, np.array([], dtype=int)

    best_inliers = np.array([], dtype=int)
    best_origin = None
    best_dir = None

    for _ in range(max_trials):
        # Sample 2 random distinct points
        idx = np.random.choice(n_points, 2, replace=False)
        p1, p2 = points_xy[idx[0]], points_xy[idx[1]]
        v = p2 - p1
        v_len = np.linalg.norm(v)
        if v_len < 1e-4:
            continue
        v_unit = v / v_len

        # Distance from all points to line (p1, v_unit)
        diff = points_xy - p1
        # Perpendicular distance = |diff_x * v_y - diff_y * v_x|
        dist = np.abs(diff[:, 0] * v_unit[1] - diff[:, 1] * v_unit[0])
        inliers = np.where(dist <= distance_threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_origin = p1
            best_dir = v_unit

    if len(best_inliers) < 10 or best_origin is None or best_dir is None:
        return None, np.array([], dtype=int)

    # Refine origin and direction via PCA on inliers
    inlier_pts = points_xy[best_inliers]
    refined_origin = np.mean(inlier_pts, axis=0)
    centered = inlier_pts - refined_origin
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    refined_dir = eigvecs[:, 1]  # Dominant direction

    return (refined_origin, refined_dir), best_inliers


def extract_walls(
    points: np.ndarray,
    levels: List[Level],
    min_wall_length: float = 1.0,
    line_distance_threshold: float = 0.18,
    min_points_per_wall: int = 80,
    max_walls: int = 50,
) -> List[Wall]:
    """Extracts architectural walls by iteratively segmenting linear point clouds via RANSAC.
    
    Args:
        points: (N, 3) point cloud array.
        levels: List of detected building levels.
        min_wall_length: Minimum length in meters to qualify as a wall.
        line_distance_threshold: Half-thickness tolerance for RANSAC line fitting.
        min_points_per_wall: Minimum points needed to accept a wall candidate.
        max_walls: Maximum number of walls to extract.
        
    Returns:
        List of reconstructed Wall objects with snapped corners.
    """
    if len(points) < min_points_per_wall or len(levels) < 1:
        return []

    base_level = levels[0]
    top_level = levels[1] if len(levels) > 1 else None

    base_z = base_level.elevation
    top_z = top_level.elevation if top_level else (base_z + 3.0)
    story_height = top_z - base_z

    # Filter out floor and ceiling points
    z_clearance = 0.15
    vertical_mask = (points[:, 2] >= base_z + z_clearance) & (points[:, 2] <= top_z - z_clearance)
    candidate_pts = points[vertical_mask]

    if len(candidate_pts) < min_points_per_wall:
        return []

    remaining_pts_xy = candidate_pts[:, :2].copy()
    remaining_indices = np.arange(len(candidate_pts))

    raw_walls: List[Wall] = []
    wall_counter = 1

    for _ in range(max_walls):
        if len(remaining_pts_xy) < min_points_per_wall:
            break

        line_params, inliers = _fit_ransac_line_2d(
            remaining_pts_xy,
            distance_threshold=line_distance_threshold,
            max_trials=150,
        )

        if line_params is None or len(inliers) < min_points_per_wall:
            break

        origin, u_dir = line_params
        v_perp = np.array([-u_dir[1], u_dir[0]])

        inlier_pts_xy = remaining_pts_xy[inliers]
        diff = inlier_pts_xy - origin
        u_proj = diff @ u_dir
        v_proj = diff @ v_perp

        length = float(np.max(u_proj) - np.min(u_proj))
        if length >= min_wall_length:
            u_min = float(np.min(u_proj))
            u_max = float(np.max(u_proj))
            v_center = float(np.median(v_proj))

            # Wall thickness from spread across the transverse axis
            v_spread = float(np.percentile(v_proj, 95) - np.percentile(v_proj, 5))
            if 0.08 <= v_spread <= 0.50:
                wall_thickness = v_spread
                thickness_measured = True
            else:
                wall_thickness = 0.20
                thickness_measured = False

            p_start_2d = origin + u_min * u_dir + v_center * v_perp
            p_end_2d = origin + u_max * u_dir + v_center * v_perp

            start_pt = [float(p_start_2d[0]), float(p_start_2d[1]), float(base_z)]
            end_pt = [float(p_end_2d[0]), float(p_end_2d[1]), float(base_z)]

            # Calculate RMSE deviation
            dev = np.abs(np.abs(v_proj - v_center) - (wall_thickness / 2.0))
            rmse = float(np.sqrt(np.mean(dev ** 2)))
            conf = max(0.65, min(0.98, 1.0 - (rmse / 0.04)))

            wall = Wall(
                id=f"wall-{wall_counter:03d}",
                category="ArchitecturalWall",
                base_level_id=base_level.id,
                top_level_id=top_level.id if top_level else None,
                unconnected_height=round(float(story_height), 4),
                thickness=round(float(wall_thickness), 4),
                centerline=Centerline(start_point=start_pt, end_point=end_pt),
                structural=False,
                provenance=WallProvenance(
                    thickness_measured=thickness_measured,
                    sample_points_count=int(len(inliers)),
                    point_to_surface_deviation_rmse=round(rmse, 4),
                    confidence=round(conf, 4),
                ),
            )
            raw_walls.append(wall)
            wall_counter += 1

        # Remove inliers from remaining set
        keep_mask = np.ones(len(remaining_pts_xy), dtype=bool)
        keep_mask[inliers] = False
        remaining_pts_xy = remaining_pts_xy[keep_mask]
        remaining_indices = remaining_indices[keep_mask]

    # Snap wall intersections into clean corners
    walls = snap_wall_intersections(raw_walls)
    return walls
