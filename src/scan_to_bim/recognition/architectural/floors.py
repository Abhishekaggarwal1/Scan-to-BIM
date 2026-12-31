"""Architectural floor and slab recognition from horizontal point cloud planes."""

import math
from typing import List, Tuple, Optional
import numpy as np
from scipy.spatial import ConvexHull

from scan_to_bim.bim.models import Floor, Level


def compute_slab_boundary(
    xy_pts: np.ndarray,
    target_z: float,
    cell_size: float = 0.25,
    concave_ratio: float = 0.15,
    simplify_tol: float = 0.12,
) -> List[List[float]]:
    """Computes a closed 3D outer boundary polygon that follows the room/slab footprint."""
    # Downsample to unique 2D grid cells for speed and uniform boundary density
    cell_idx = np.floor(xy_pts / cell_size).astype(np.int64)
    _, unique_i = np.unique(cell_idx, axis=0, return_index=True)
    pts_sub = xy_pts[unique_i]

    try:
        from shapely import concave_hull
        from shapely.geometry import MultiPoint, Polygon

        if len(pts_sub) >= 4:
            geom = concave_hull(MultiPoint(pts_sub.tolist()), ratio=concave_ratio)
            if geom.geom_type == "MultiPolygon":
                geom = max(geom.geoms, key=lambda g: g.area)
            if geom.geom_type == "Polygon" and not geom.is_empty:
                poly = Polygon(geom.exterior).simplify(simplify_tol, preserve_topology=True)
                coords = list(poly.exterior.coords)
                if len(coords) >= 4:
                    return [[float(x), float(y), float(target_z)] for x, y in coords]
    except Exception:
        pass

    try:
        hull = ConvexHull(xy_pts)
        boundary_vertices = xy_pts[hull.vertices]
        boundary_3d = [
            [float(pt[0]), float(pt[1]), float(target_z)]
            for pt in boundary_vertices
        ]
        if len(boundary_3d) > 0:
            boundary_3d.append(boundary_3d[0])
        return boundary_3d
    except Exception:
        x_min, y_min = np.min(xy_pts, axis=0)
        x_max, y_max = np.max(xy_pts, axis=0)
        return [
            [float(x_min), float(y_min), float(target_z)],
            [float(x_max), float(y_min), float(target_z)],
            [float(x_max), float(y_max), float(target_z)],
            [float(x_min), float(y_max), float(target_z)],
            [float(x_min), float(y_min), float(target_z)],
        ]


def extract_floors(
    points: np.ndarray,
    levels: List[Level],
    elevation_tolerance: float = 0.12,
    min_points_count: int = 50,
) -> List[Floor]:
    """Extracts floor slabs by identifying horizontal planar point clusters near level elevations.
    
    Args:
        points: (N, 3) point cloud array.
        levels: List of detected building levels.
        elevation_tolerance: Vertical distance around level elevation to collect floor points.
        min_points_count: Minimum number of points required to form a valid floor slab.
        
    Returns:
        List of reconstructed Floor elements.
    """
    if len(points) < min_points_count or len(levels) == 0:
        return []

    floors: List[Floor] = []
    
    for idx, lvl in enumerate(levels):
        # Floors are located at story base elevations
        target_z = lvl.elevation
        z_mask = np.abs(points[:, 2] - target_z) <= elevation_tolerance
        slab_pts = points[z_mask]

        if len(slab_pts) < min_points_count:
            continue

        # Extract concave 2D boundary polygon following the actual outer room edge
        xy_pts = slab_pts[:, :2]
        boundary_3d = compute_slab_boundary(xy_pts, target_z)

        z_std = float(np.std(slab_pts[:, 2] - target_z))
        pt_factor = min(1.0, len(slab_pts) / max(min_points_count * 4.0, 1.0))
        conf = round(max(0.40, min(0.99, 0.50 + 0.30 * pt_factor + 0.19 * math.exp(-z_std / 0.05))), 3)

        floor = Floor(
            id=f"floor-{idx + 1:02d}",
            level_id=lvl.id,
            elevation=round(float(target_z), 4),
            thickness=0.20,  # Standard default physical slab thickness
            boundary=boundary_3d,
            confidence=conf,
        )
        floors.append(floor)

    return floors
