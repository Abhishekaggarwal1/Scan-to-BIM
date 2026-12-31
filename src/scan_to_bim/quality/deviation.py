"""Geometric deviation calculations between reconstructed BIM elements and original point clouds."""

from typing import Dict, List, Tuple
import numpy as np
from scan_to_bim.bim.models import Wall


def evaluate_wall_deviations(
    wall: Wall,
    points: np.ndarray,
    max_search_distance: float = 0.25,
) -> Dict[str, float]:
    """Evaluates point-to-surface geometric deviation metrics for a single wall element.
    
    Filters out floor/ceiling points and corner intersections to accurately measure
    the physical wall surface deviation.
    """
    if len(points) == 0:
        return {
            "meanDeviation": 0.0,
            "medianDeviation": 0.0,
            "p95Deviation": 0.0,
            "rmse": 0.0,
            "sampleCount": 0,
        }

    p_start_3d = np.array(wall.centerline.start_point)
    p_end_3d = np.array(wall.centerline.end_point)
    base_z = p_start_3d[2]
    top_z = base_z + wall.unconnected_height
    half_t = wall.thickness / 2.0

    # 1. Height filter: exclude floor slab (bottom 0.20m) and ceiling slab (top 0.20m)
    z_mask = (points[:, 2] >= base_z + 0.20) & (points[:, 2] <= top_z - 0.20)
    vert_pts = points[z_mask]
    if len(vert_pts) < 10:
        return {
            "meanDeviation": 0.0,
            "medianDeviation": 0.0,
            "p95Deviation": 0.0,
            "rmse": 0.0,
            "sampleCount": 0,
        }

    p_start = p_start_3d[:2]
    p_end = p_end_3d[:2]
    line_vec = p_end - p_start
    line_len_sq = np.dot(line_vec, line_vec)
    if line_len_sq < 1e-6:
        return {
            "meanDeviation": 0.0,
            "medianDeviation": 0.0,
            "p95Deviation": 0.0,
            "rmse": 0.0,
            "sampleCount": 0,
        }

    line_len = np.sqrt(line_len_sq)
    u_axis = line_vec / line_len
    v_axis = np.array([-u_axis[1], u_axis[0]])

    # 2. Longitudinal coordinate (u) and transverse coordinate (v)
    rel_xy = vert_pts[:, :2] - p_start
    u_proj = rel_xy @ u_axis
    v_proj = rel_xy @ v_axis

    # 3. Interior wall span: exclude corner overlap (0.15m from both ends)
    u_margin = min(0.20, line_len * 0.1)
    span_mask = (u_proj >= u_margin) & (u_proj <= line_len - u_margin)
    # 4. Transverse span: points within wall thickness plus search capture band
    thick_mask = np.abs(v_proj) <= (half_t + max_search_distance)

    wall_mask = span_mask & thick_mask
    if np.sum(wall_mask) < 10:
        return {
            "meanDeviation": 0.0,
            "medianDeviation": 0.0,
            "p95Deviation": 0.0,
            "rmse": 0.0,
            "sampleCount": 0,
        }

    v_wall = np.abs(v_proj[wall_mask])
    surface_deviations = np.abs(v_wall - half_t)

    return {
        "meanDeviation": round(float(np.mean(surface_deviations)), 4),
        "medianDeviation": round(float(np.median(surface_deviations)), 4),
        "p95Deviation": round(float(np.percentile(surface_deviations, 95)), 4),
        "rmse": round(float(np.sqrt(np.mean(surface_deviations ** 2))), 4),
        "sampleCount": int(len(surface_deviations)),
    }
