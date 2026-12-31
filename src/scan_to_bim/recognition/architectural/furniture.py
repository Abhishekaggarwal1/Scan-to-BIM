"""Deterministic geometric furniture and interior equipment recognition."""

from __future__ import annotations

import math
from typing import List, Tuple
import numpy as np
from sklearn.cluster import DBSCAN

from scan_to_bim.bim.models import DirectShapeFallback, Level, Wall


def _classify_furniture(length: float, width: float, top_height: float, z_min_rel: float) -> str:
    if top_height >= 1.40 and z_min_rel <= 0.25:
        return "Furniture_Bookcase"
    if 0.65 <= top_height <= 0.90 and length >= 0.90 and width >= 0.50:
        return "Furniture_Desk"
    if 0.40 <= top_height <= 1.05 and length <= 0.85 and width <= 0.85:
        return "Furniture_Chair"
    return "GenericModel"


def extract_furniture(
    points: np.ndarray,
    levels: List[Level],
    walls: List[Wall],
    eps: float = 0.25,
    min_points: int = 15,
) -> List[DirectShapeFallback]:
    """Detects interior furniture/equipment clusters away from walls and outputs DirectShapeFallback boxes."""
    if len(points) < min_points or not levels:
        return []

    base_z = levels[0].elevation
    top_z = levels[1].elevation if len(levels) > 1 else (base_z + 3.0)

    # Interior band: above floor slab, below ceiling/beams
    band_mask = (points[:, 2] >= base_z + 0.15) & (points[:, 2] <= top_z - 0.50)
    band_pts = points[band_mask]
    if len(band_pts) < min_points:
        return []

    # Exclude points within 0.25m of any reconstructed wall centerline
    keep = np.ones(len(band_pts), dtype=bool)
    for w in walls:
        p0 = np.array(w.centerline.start_point[:2], dtype=float)
        p1 = np.array(w.centerline.end_point[:2], dtype=float)
        v = p1 - p0
        vl_sq = float(np.dot(v, v))
        if vl_sq < 1e-6:
            continue
        rel = band_pts[:, :2] - p0
        t = np.clip((rel @ v) / vl_sq, 0.0, 1.0)
        proj = p0 + t[:, np.newaxis] * v
        dist = np.linalg.norm(band_pts[:, :2] - proj, axis=1)
        keep &= dist > (w.thickness * 0.5 + 0.20)

    interior_pts = band_pts[keep]
    if len(interior_pts) < min_points:
        return []

    labels = DBSCAN(eps=eps, min_samples=min_points).fit_predict(interior_pts[:, :2])
    results: List[DirectShapeFallback] = []
    idx = 1

    for lbl in set(labels):
        if lbl == -1:
            continue
        c_pts = interior_pts[labels == lbl]
        if len(c_pts) < min_points:
            continue

        z_min = float(np.min(c_pts[:, 2]))
        z_max = float(np.max(c_pts[:, 2]))
        height = z_max - z_min
        if height < 0.30 or height > 2.40:
            continue

        xy = c_pts[:, :2]
        centroid = np.mean(xy, axis=0)
        centered = xy - centroid
        _, eigvecs = np.linalg.eigh(np.cov(centered, rowvar=False))
        u_ax, v_ax = eigvecs[:, 1], eigvecs[:, 0]
        up = centered @ u_ax
        vp = centered @ v_ax
        length = float(np.max(up) - np.min(up))
        width = float(np.max(vp) - np.min(vp))

        if length < 0.30 or width < 0.25 or length > 4.0:
            continue

        cat = _classify_furniture(length, width, z_max - base_z, z_min - base_z)
        bmin = [float(np.min(xy[:, 0])), float(np.min(xy[:, 1])), z_min]
        bmax = [float(np.max(xy[:, 0])), float(np.max(xy[:, 1])), z_max]
        conf = round(min(0.95, max(0.50, 0.50 + 0.45 * min(1.0, len(c_pts) / (min_points * 4.0)))), 3)

        results.append(
            DirectShapeFallback(
                id=f"furn-{idx:03d}",
                category=cat,
                level_id=levels[0].id,
                bounding_box_min=bmin,
                bounding_box_max=bmax,
                confidence=conf,
            )
        )
        idx += 1

    return results
