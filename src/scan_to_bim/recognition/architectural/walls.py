"""Architectural wall detection with dual-face pairing, non-orthogonal and curved wall support."""

import math
from typing import List, Tuple, Optional
import numpy as np

from scan_to_bim.bim.models import Wall, Centerline, WallProvenance, Level
from scan_to_bim.geometry.intersections import snap_wall_intersections


def _fit_ransac_line_2d(
    points_xy: np.ndarray,
    distance_threshold: float = 0.08,
    max_trials: int = 200,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Finds a planar face line using RANSAC."""
    n_points = len(points_xy)
    if n_points < 10:
        return None, np.array([], dtype=int)

    best_inliers = np.array([], dtype=int)
    best_origin = None
    best_dir = None

    for _ in range(max_trials):
        idx = np.random.choice(n_points, 2, replace=False)
        p1, p2 = points_xy[idx[0]], points_xy[idx[1]]
        v = p2 - p1
        v_len = np.linalg.norm(v)
        if v_len < 1e-4:
            continue
        v_unit = v / v_len

        diff = points_xy - p1
        dist = np.abs(diff[:, 0] * v_unit[1] - diff[:, 1] * v_unit[0])
        inliers = np.where(dist <= distance_threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_origin = p1
            best_dir = v_unit

    if len(best_inliers) < 15 or best_origin is None or best_dir is None:
        return None, np.array([], dtype=int)

    inlier_pts = points_xy[best_inliers]
    refined_origin = np.mean(inlier_pts, axis=0)
    centered = inlier_pts - refined_origin
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    refined_dir = eigvecs[:, 1]

    return (refined_origin, refined_dir), best_inliers


def _fit_ransac_circle_2d(
    points_xy: np.ndarray,
    distance_threshold: float = 0.08,
    min_radius: float = 1.0,
    max_radius: float = 15.0,
    max_trials: int = 300,
) -> Tuple[Optional[Tuple[np.ndarray, float, float, float]], np.ndarray]:
    """Fits a 2D circular arc using RANSAC.
    
    Returns:
        ((center_xy, radius, theta_start, theta_end), inliers)
    """
    n_points = len(points_xy)
    if n_points < 25:
        return None, np.array([], dtype=int)

    best_inliers = np.array([], dtype=int)
    best_circle = None

    for _ in range(max_trials):
        idx = np.random.choice(n_points, 3, replace=False)
        p1, p2, p3 = points_xy[idx[0]], points_xy[idx[1]], points_xy[idx[2]]

        # Circumcircle calculation
        d = 2 * (p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]))
        if abs(d) < 1e-4:
            continue

        sq1 = p1[0] ** 2 + p1[1] ** 2
        sq2 = p2[0] ** 2 + p2[1] ** 2
        sq3 = p3[0] ** 2 + p3[1] ** 2

        cx = (sq1 * (p2[1] - p3[1]) + sq2 * (p3[1] - p1[1]) + sq3 * (p1[1] - p2[1])) / d
        cy = (sq1 * (p3[0] - p2[0]) + sq2 * (p1[0] - p3[0]) + sq3 * (p2[0] - p1[0])) / d
        radius = math.hypot(p1[0] - cx, p1[1] - cy)

        if not (min_radius <= radius <= max_radius):
            continue

        dist = np.abs(np.hypot(points_xy[:, 0] - cx, points_xy[:, 1] - cy) - radius)
        inliers = np.where(dist <= distance_threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_circle = (np.array([cx, cy]), radius)

    if len(best_inliers) < 30 or best_circle is None:
        return None, np.array([], dtype=int)

    center, r = best_circle
    inlier_pts = points_xy[best_inliers]
    angles = np.arctan2(inlier_pts[:, 1] - center[1], inlier_pts[:, 0] - center[0])

    # Find continuous angular range
    angles = np.sort(angles)
    diffs = np.diff(angles)
    # Check largest gap to handle wrap-around across -pi/pi
    wrap_gap = (angles[0] + 2 * math.pi) - angles[-1]
    all_gaps = list(diffs) + [wrap_gap]
    max_gap_idx = int(np.argmax(all_gaps))

    if max_gap_idx == len(diffs):
        theta_start = float(angles[0])
        theta_end = float(angles[-1])
    else:
        theta_start = float(angles[max_gap_idx + 1])
        theta_end = float(angles[max_gap_idx] + 2 * math.pi)

    # Wall arc length check (at least 1.0 meter long and significant curvature)
    arc_length = abs(theta_end - theta_start) * r
    if arc_length < 1.0 or abs(theta_end - theta_start) < 0.25:
        return None, np.array([], dtype=int)

    return (center, r, theta_start, theta_end), best_inliers


class _CandidateFace:
    def __init__(
        self,
        origin: np.ndarray,
        u_dir: np.ndarray,
        inliers_count: int,
        u_min: float,
        u_max: float,
        rmse: float = 0.0,
    ):
        self.origin = origin
        self.u_dir = u_dir
        self.v_perp = np.array([-u_dir[1], u_dir[0]])
        self.inliers_count = inliers_count
        self.u_min = u_min
        self.u_max = u_max
        self.rmse = rmse
        self.paired = False


def extract_walls(
    points: np.ndarray,
    levels: List[Level],
    min_wall_length: float = 1.0,
    face_distance_threshold: float = 0.08,
    min_points_per_wall: int = 50,
    max_iterations: int = 40,
    detect_curved_walls: bool = False,
) -> List[Wall]:
    """Extracts architectural walls by segmenting planar and cylindrical faces.
    
    Supports:
      - Orthogonal and non-orthogonal linear walls via dual-face pairing
      - Curved (circular arc) walls via cylindrical RANSAC fitting
      - Exact wall thickness solving and corner snapping
    
    Args:
        points: (N, 3) point cloud array.
        levels: List of detected building levels.
        min_wall_length: Minimum allowable wall length in meters.
        face_distance_threshold: Inlier threshold for individual wall face fitting.
        min_points_per_wall: Minimum points for a candidate wall face.
        max_iterations: Maximum RANSAC extraction iterations.
        detect_curved_walls: Whether to detect circular curved walls (default False to prevent false positives on flat facades).
        
    Returns:
        List of paired, reconstructed Wall objects with snapped corners.
    """
    if len(points) < min_points_per_wall or len(levels) < 1:
        return []

    story_pairs = (
        [(levels[i], levels[i + 1]) for i in range(len(levels) - 1)]
        if len(levels) > 1
        else [(levels[0], None)]
    )

    all_walls: List[Wall] = []
    wall_counter = 1

    for base_level, top_level in story_pairs:
        story_walls, wall_counter = _extract_walls_for_story(
            points=points,
            base_level=base_level,
            top_level=top_level,
            start_wall_counter=wall_counter,
            min_wall_length=min_wall_length,
            face_distance_threshold=face_distance_threshold,
            min_points_per_wall=min_points_per_wall,
            max_iterations=max_iterations,
            detect_curved_walls=detect_curved_walls,
        )
        all_walls.extend(story_walls)

    return all_walls


def _filter_vertical_wall_points(
    story_pts: np.ndarray,
    base_z: float,
    top_z: float,
    cell_size: float = 0.25,
) -> np.ndarray:
    """Keeps only vertical surfaces with sufficient height coverage to remove furniture and clutter."""
    story_height = max(top_z - base_z, 1.0)
    z_mask = (story_pts[:, 2] >= base_z + 0.15) & (story_pts[:, 2] <= top_z - 0.15)
    pts = story_pts[z_mask]
    if len(pts) < 50:
        return pts

    # 1. Normal filtering if enough points (keep |nz| <= 0.35)
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=15)
        )
        normals = np.asarray(pcd.normals)
        vert_mask = np.abs(normals[:, 2]) <= 0.35
        if int(np.sum(vert_mask)) >= 50:
            pts = pts[vert_mask]
    except Exception:
        pass

    # 2. Height coverage filter per 2D cell
    xy = pts[:, :2]
    ix = np.floor(xy[:, 0] / cell_size).astype(np.int64)
    iy = np.floor(xy[:, 1] / cell_size).astype(np.int64)
    keys = ix * 1_000_003 + iy
    order = np.argsort(keys)
    keys_sorted = keys[order]
    z_sorted = pts[order, 2]

    _, start_idx, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
    min_span = min(0.80, 0.35 * story_height)
    keep = np.zeros(len(pts), dtype=bool)
    for s, c in zip(start_idx, counts):
        if c < 2:
            continue
        z_slice = z_sorted[s : s + c]
        if float(np.max(z_slice) - np.min(z_slice)) >= min_span:
            keep[order[s : s + c]] = True

    return pts[keep] if int(np.sum(keep)) >= 30 else pts


def _extract_walls_for_story(
    points: np.ndarray,
    base_level: Level,
    top_level: Optional[Level],
    start_wall_counter: int,
    min_wall_length: float,
    face_distance_threshold: float,
    min_points_per_wall: int,
    max_iterations: int,
    detect_curved_walls: bool,
) -> Tuple[List[Wall], int]:
    """Extracts and snaps walls for a single building story."""
    base_z = base_level.elevation
    top_z = top_level.elevation if top_level else (base_z + 3.0)
    story_height = top_z - base_z

    z_clearance = 0.20
    vertical_mask = (points[:, 2] >= base_z + z_clearance) & (points[:, 2] <= top_z - z_clearance)
    candidate_pts = points[vertical_mask]

    if len(candidate_pts) < min_points_per_wall:
        return [], start_wall_counter

    candidate_pts = _filter_vertical_wall_points(candidate_pts, base_z, top_z)
    if len(candidate_pts) < min_points_per_wall:
        return [], start_wall_counter

    remaining_pts_xy = candidate_pts[:, :2].copy()
    wall_counter = start_wall_counter
    curved_walls: List[Wall] = []

    # Step 1: Detect curved (circular arc) walls if explicitly enabled
    if detect_curved_walls:
        for _ in range(5):
            if len(remaining_pts_xy) < min_points_per_wall:
                break
            circle_fit, inliers = _fit_ransac_circle_2d(
                remaining_pts_xy,
                distance_threshold=face_distance_threshold,
                max_trials=200,
            )
            if circle_fit is None or len(inliers) < min_points_per_wall:
                break

            center_2d, radius, theta_start, theta_end = circle_fit
            arc_length = abs(theta_end - theta_start) * radius
            if arc_length < 1.0 or abs(theta_end - theta_start) < 0.25:
                break

            theta_mid = (theta_start + theta_end) / 2.0
            p_start = [float(center_2d[0] + radius * math.cos(theta_start)), float(center_2d[1] + radius * math.sin(theta_start)), float(base_z)]
            p_end = [float(center_2d[0] + radius * math.cos(theta_end)), float(center_2d[1] + radius * math.sin(theta_end)), float(base_z)]
            p_mid = [float(center_2d[0] + radius * math.cos(theta_mid)), float(center_2d[1] + radius * math.sin(theta_mid)), float(base_z)]
            arc_center = [float(center_2d[0]), float(center_2d[1]), float(base_z)]

            inlier_arc_pts = remaining_pts_xy[inliers]
            arc_radii = np.hypot(inlier_arc_pts[:, 0] - center_2d[0], inlier_arc_pts[:, 1] - center_2d[1])
            arc_rmse = round(float(np.sqrt(np.mean((arc_radii - radius) ** 2))), 4)
            arc_conf = round(max(0.10, min(0.98, 0.95 * min(1.0, len(inliers) / 50.0) * math.exp(-arc_rmse / 0.05))), 3)

            curved_wall = Wall(
                id=f"wall-{wall_counter:03d}",
                category="ArchitecturalWall",
                base_level_id=base_level.id,
                top_level_id=top_level.id if top_level else None,
                unconnected_height=round(float(story_height), 4),
                thickness=0.20,
                centerline=Centerline(
                    start_point=p_start,
                    end_point=p_end,
                    geometry_type="Arc",
                    mid_point=p_mid,
                    radius=round(radius, 4),
                    center=arc_center,
                ),
                structural=False,
                provenance=WallProvenance(
                    thickness_measured=False,
                    sample_points_count=len(inliers),
                    point_to_surface_deviation_rmse=arc_rmse,
                    confidence=arc_conf,
                ),
            )
            curved_walls.append(curved_wall)
            wall_counter += 1

            keep_mask = np.ones(len(remaining_pts_xy), dtype=bool)
            keep_mask[inliers] = False
            remaining_pts_xy = remaining_pts_xy[keep_mask]

    # Step 2: Extract individual planar surface faces
    faces: List[_CandidateFace] = []
    for _ in range(max_iterations):
        if len(remaining_pts_xy) < min_points_per_wall:
            break

        line_params, inliers = _fit_ransac_line_2d(
            remaining_pts_xy,
            distance_threshold=face_distance_threshold,
            max_trials=120,
        )

        if line_params is None or len(inliers) < min_points_per_wall:
            break

        origin, u_dir = line_params
        inlier_pts_xy = remaining_pts_xy[inliers]
        diff = inlier_pts_xy - origin
        u_proj = diff @ u_dir

        # Split collinear points at gaps > 0.50m so separate collinear walls are not merged
        order = np.argsort(u_proj)
        u_sorted = u_proj[order]
        pts_sorted = inlier_pts_xy[order]
        gap_indices = np.where(np.diff(u_sorted) > 0.50)[0]
        splits = np.split(pts_sorted, gap_indices + 1)

        for seg_pts in splits:
            if len(seg_pts) < min_points_per_wall:
                continue
            seg_origin = np.mean(seg_pts, axis=0)
            seg_centered = seg_pts - seg_origin
            seg_cov = seg_centered.T @ seg_centered
            _, seg_eigvecs = np.linalg.eigh(seg_cov)
            seg_dir = seg_eigvecs[:, 1]
            seg_u = seg_centered @ seg_dir
            seg_v = seg_centered @ np.array([-seg_dir[1], seg_dir[0]])
            seg_rmse = float(np.sqrt(np.mean(seg_v ** 2)))
            seg_u_min = float(np.min(seg_u))
            seg_u_max = float(np.max(seg_u))
            if (seg_u_max - seg_u_min) >= min_wall_length:
                faces.append(_CandidateFace(
                    origin=seg_origin,
                    u_dir=seg_dir,
                    inliers_count=len(seg_pts),
                    u_min=seg_u_min,
                    u_max=seg_u_max,
                    rmse=seg_rmse,
                ))

        keep_mask = np.ones(len(remaining_pts_xy), dtype=bool)
        keep_mask[inliers] = False
        remaining_pts_xy = remaining_pts_xy[keep_mask]

    # Step 3: Pair opposing parallel faces to form true physical walls
    paired_walls: List[Wall] = []
    num_faces = len(faces)

    for i in range(num_faces):
        f1 = faces[i]
        if f1.paired:
            continue

        best_pair_idx = -1
        best_gap = 0.0
        best_overlap = -1.0
        best_f2_u_min = 0.0
        best_f2_u_max = 0.0

        f1_len = f1.u_max - f1.u_min
        for j in range(i + 1, num_faces):
            f2 = faces[j]
            if f2.paired:
                continue

            cos_angle = abs(float(np.dot(f1.u_dir, f2.u_dir)))
            if cos_angle < 0.96:
                continue

            gap = abs(float(np.dot(f2.origin - f1.origin, f1.v_perp)))
            if not (0.08 <= gap <= 0.45):
                continue

            p2_a = f2.origin + f2.u_min * f2.u_dir
            p2_b = f2.origin + f2.u_max * f2.u_dir
            f2_u_a = float(np.dot(p2_a - f1.origin, f1.u_dir))
            f2_u_b = float(np.dot(p2_b - f1.origin, f1.u_dir))
            f2_u_min = min(f2_u_a, f2_u_b)
            f2_u_max = max(f2_u_a, f2_u_b)

            overlap = min(f1.u_max, f2_u_max) - max(f1.u_min, f2_u_min)
            f2_len = f2_u_max - f2_u_min
            min_req_overlap = min(min_wall_length, 0.5 * min(f1_len, f2_len))
            if overlap >= min_req_overlap and overlap > best_overlap:
                best_pair_idx = j
                best_gap = gap
                best_overlap = overlap
                best_f2_u_min = f2_u_min
                best_f2_u_max = f2_u_max

        if best_pair_idx != -1:
            f2 = faces[best_pair_idx]
            f1.paired = True
            f2.paired = True

            wall_thickness = best_gap
            thickness_measured = True
            sample_count = f1.inliers_count + f2.inliers_count
            wall_rmse = round(float((f1.rmse + f2.rmse) / 2.0), 4)

            perp_offset = float(np.dot(f2.origin - f1.origin, f1.v_perp))
            mid_origin = f1.origin + 0.5 * perp_offset * f1.v_perp
            u_dir = f1.u_dir
            u_min = min(f1.u_min, best_f2_u_min)
            u_max = max(f1.u_max, best_f2_u_max)

            p_start_2d = mid_origin + u_min * u_dir
            p_end_2d = mid_origin + u_max * u_dir
        else:
            f1.paired = True
            wall_thickness = 0.20
            thickness_measured = False
            sample_count = f1.inliers_count
            wall_rmse = round(float(f1.rmse), 4)
            u_dir = f1.u_dir
            p_start_2d = f1.origin + f1.u_min * u_dir
            p_end_2d = f1.origin + f1.u_max * u_dir

        start_pt = [float(p_start_2d[0]), float(p_start_2d[1]), float(base_z)]
        end_pt = [float(p_end_2d[0]), float(p_end_2d[1]), float(base_z)]

        base_factor = 0.98 if thickness_measured else 0.85
        sample_factor = min(1.0, sample_count / 50.0)
        wall_conf = round(max(0.10, min(0.99, base_factor * sample_factor * math.exp(-wall_rmse / 0.05))), 3)

        wall = Wall(
            id=f"wall-{wall_counter:03d}",
            category="ArchitecturalWall",
            base_level_id=base_level.id,
            top_level_id=top_level.id if top_level else None,
            unconnected_height=round(float(story_height), 4),
            thickness=round(float(wall_thickness), 4),
            centerline=Centerline(start_point=start_pt, end_point=end_pt, geometry_type="Line"),
            structural=False,
            provenance=WallProvenance(
                thickness_measured=thickness_measured,
                sample_points_count=sample_count,
                point_to_surface_deviation_rmse=wall_rmse,
                confidence=wall_conf,
            ),
        )
        paired_walls.append(wall)
        wall_counter += 1

    # Step 4: Snap linear wall intersections
    linear_walls = snap_wall_intersections(paired_walls, snap_tolerance=0.35)

    return linear_walls + curved_walls, wall_counter
