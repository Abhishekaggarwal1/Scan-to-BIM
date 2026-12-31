"""Architectural ceiling recognition from upper horizontal point cloud surfaces."""

import math
from typing import List, Tuple, Optional
import numpy as np
from scipy.spatial import ConvexHull

from scan_to_bim.bim.models import Ceiling, Level


def extract_ceilings(
    points: np.ndarray,
    levels: List[Level],
    elevation_tolerance: float = 0.15,
    min_points_count: int = 50,
) -> List[Ceiling]:
    """Extracts ceiling elements located below upper story levels or roof boundaries.
    
    Args:
        points: (N, 3) point cloud array.
        levels: List of detected building levels.
        elevation_tolerance: Vertical distance around ceiling elevation to collect points.
        min_points_count: Minimum number of points required.
        
    Returns:
        List of reconstructed Ceiling elements.
    """
    if len(points) < min_points_count or len(levels) < 1:
        return []

    ceilings: List[Ceiling] = []

    # If multiple levels, ceilings are associated with the base level but positioned near the top level
    for idx in range(len(levels) - 1):
        base_lvl = levels[idx]
        top_lvl = levels[idx + 1]
        
        ceiling_z = top_lvl.elevation
        z_mask = np.abs(points[:, 2] - ceiling_z) <= elevation_tolerance
        cl_pts = points[z_mask]

        if len(cl_pts) < min_points_count:
            continue

        xy_pts = cl_pts[:, :2]

        try:
            hull = ConvexHull(xy_pts)
            boundary_vertices = xy_pts[hull.vertices]
            boundary_3d = [
                [float(pt[0]), float(pt[1]), float(ceiling_z)]
                for pt in boundary_vertices
            ]
            if len(boundary_3d) > 0:
                boundary_3d.append(boundary_3d[0])
        except Exception:
            x_min, y_min = np.min(xy_pts, axis=0)
            x_max, y_max = np.max(xy_pts, axis=0)
            boundary_3d = [
                [float(x_min), float(y_min), float(ceiling_z)],
                [float(x_max), float(y_min), float(ceiling_z)],
                [float(x_max), float(y_max), float(ceiling_z)],
                [float(x_min), float(y_max), float(ceiling_z)],
                [float(x_min), float(y_min), float(ceiling_z)],
            ]

        z_std = float(np.std(cl_pts[:, 2] - ceiling_z))
        pt_factor = min(1.0, len(cl_pts) / max(min_points_count * 4.0, 1.0))
        conf = round(max(0.40, min(0.99, 0.50 + 0.30 * pt_factor + 0.19 * math.exp(-z_std / 0.05))), 3)

        ceiling = Ceiling(
            id=f"ceiling-{idx + 1:02d}",
            level_id=base_lvl.id,
            elevation=round(float(ceiling_z), 4),
            boundary=boundary_3d,
            confidence=conf,
        )
        ceilings.append(ceiling)

    return ceilings
