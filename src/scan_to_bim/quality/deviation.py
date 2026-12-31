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

    # Distance-independent clutter exclusion:
    # 1. Exclude junction zones (0.35m from ends)
    u_junc = min(0.35, line_len * 0.15)
    junc_mask = (u_proj[wall_mask] >= u_junc) & (u_proj[wall_mask] <= line_len - u_junc)

    # 2. Vertical continuity per 0.25m u-column (z_span >= 0.40 * story_height)
    sel_pts = vert_pts[wall_mask]
    u_sel = u_proj[wall_mask]
    col_bins = np.floor(u_sel / 0.25).astype(np.int64)
    cont_mask = np.zeros(len(sel_pts), dtype=bool)
    min_z_span = 0.40 * max(wall.unconnected_height, 1.0)
    for cb in np.unique(col_bins):
        cm = col_bins == cb
        if int(np.sum(cm)) >= 2 and float(np.max(sel_pts[cm, 2]) - np.min(sel_pts[cm, 2])) >= min_z_span:
            cont_mask[cm] = True

    clean_mask = junc_mask & cont_mask
    if int(np.sum(clean_mask)) >= 10:
        clean_dev = surface_deviations[clean_mask]
        clean_rmse = round(float(np.sqrt(np.mean(clean_dev ** 2))), 4)
        clean_p95 = round(float(np.percentile(clean_dev, 95)), 4)
        excluded_pct = round((1.0 - float(np.mean(clean_mask))) * 100.0, 1)
    else:
        clean_rmse = round(float(np.sqrt(np.mean(surface_deviations ** 2))), 4)
        clean_p95 = round(float(np.percentile(surface_deviations, 95)), 4)
        excluded_pct = 0.0

    # Surface coverage (% of 0.25m u-bins with at least 1 clean point)
    n_ubins = max(1, int(np.ceil(line_len / 0.25)))
    cov_pct = round(float(np.mean(np.histogram(u_sel[clean_mask], bins=n_ubins, range=(0.0, line_len))[0] > 0)) * 100.0, 1) if np.any(clean_mask) else 0.0

    return {
        "meanDeviation": round(float(np.mean(surface_deviations)), 4),
        "medianDeviation": round(float(np.median(surface_deviations)), 4),
        "p95Deviation": round(float(np.percentile(surface_deviations, 95)), 4),
        "rmse": round(float(np.sqrt(np.mean(surface_deviations ** 2))), 4),
        "sampleCount": int(len(surface_deviations)),
        "cleanRmse": clean_rmse,
        "cleanP95": clean_p95,
        "excludedPct": excluded_pct,
        "surfaceCoveragePct": cov_pct,
    }
