"""Structural column recognition: vertical continuity and cross-section profile fitting."""

from typing import List, Tuple, Optional
import numpy as np
from sklearn.cluster import DBSCAN

from scan_to_bim.bim.models import Column, Level


def extract_columns(
    points: np.ndarray,
    levels: List[Level],
    max_column_cross_section: float = 0.80,
    min_column_cross_section: float = 0.15,
    min_points_per_column: int = 50,
) -> List[Column]:
    """Extracts structural columns by isolating compact vertical point clusters.
    
    Args:
        points: (N, 3) point cloud array.
        levels: List of detected building levels.
        max_column_cross_section: Maximum allowable diameter/width in meters for a column.
        min_column_cross_section: Minimum allowable diameter/width in meters.
        min_points_per_column: Minimum points to validate a column instance.
        
    Returns:
        List of reconstructed Column elements.
    """
    if len(points) < min_points_per_column or len(levels) < 1:
        return []

    base_level = levels[0]
    top_level = levels[1] if len(levels) > 1 else None
    
    base_z = base_level.elevation
    top_z = top_level.elevation if top_level else (base_z + 3.0)
    story_height = top_z - base_z

    # Filter points in middle 60% of the vertical story height
    z_min_band = base_z + 0.20 * story_height
    z_max_band = base_z + 0.80 * story_height
    band_mask = (points[:, 2] >= z_min_band) & (points[:, 2] <= z_max_band)
    band_pts = points[band_mask]

    if len(band_pts) < min_points_per_column:
        return []

    # 2D Euclidean clustering
    xy = band_pts[:, :2]
    db = DBSCAN(eps=0.15, min_samples=min_points_per_column)
    labels = db.fit_predict(xy)

    columns: List[Column] = []
    col_idx = 1

    for label in set(labels):
        if label == -1:
            continue

        c_pts = band_pts[labels == label]
        c_pts_xy = c_pts[:, :2]
        if len(c_pts_xy) < min_points_per_column:
            continue

        # Require near full-height support within the band
        z_span = float(np.max(c_pts[:, 2]) - np.min(c_pts[:, 2]))
        if z_span < 0.65 * (z_max_band - z_min_band):
            continue

        # Compute bounding dimensions via PCA
        centroid = np.mean(c_pts_xy, axis=0)
        centered = c_pts_xy - centroid
        cov = np.cov(centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        u_axis = eigenvectors[:, 1]
        v_axis = eigenvectors[:, 0]

        u_proj = centered @ u_axis
        v_proj = centered @ v_axis

        dim1 = float(np.max(u_proj) - np.min(u_proj))
        dim2 = float(np.max(v_proj) - np.min(v_proj))

        # Check aspect ratio: columns must be compact (aspect ratio <= 2.5)
        # Elongated elements are walls, not columns
        if dim2 <= 0.01:
            continue
        aspect_ratio = dim1 / dim2

        if aspect_ratio <= 2.0 and min_column_cross_section <= dim1 <= max_column_cross_section:
            # Check for circular vs rectangular profile
            radii = np.linalg.norm(centered, axis=1)
            mean_r = float(np.mean(radii))
            std_r = float(np.std(radii))

            if std_r / max(mean_r, 1e-4) < 0.15:
                # Circular profile
                profile = "Circular"
                dimensions = [round(mean_r * 2.0, 4)]
            else:
                # Rectangular profile
                profile = "Rectangular"
                dimensions = [round(dim1, 4), round(dim2, 4)]

            location = [float(centroid[0]), float(centroid[1]), float(base_z)]
            # Rotation angle of primary axis
            rotation_z = float(np.arctan2(u_axis[1], u_axis[0]))

            sample_score = min(1.0, len(c_pts_xy) / max(min_points_per_column * 3.0, 1.0))
            fit_score = max(0.0, 1.0 - (std_r / max(mean_r, 1e-4)) * 0.5) if profile == "Circular" else max(0.0, 1.0 - (aspect_ratio - 1.0) * 0.15)
            col_conf = round(max(0.45, min(0.98, 0.50 + 0.25 * sample_score + 0.23 * fit_score)), 3)

            col = Column(
                id=f"col-{col_idx:03d}",
                base_level_id=base_level.id,
                top_level_id=top_level.id if top_level else None,
                height=round(float(story_height), 4),
                profile=profile,
                dimensions=dimensions,
                location=location,
                rotation_z=round(rotation_z, 4),
                confidence=col_conf,
            )
            columns.append(col)
            col_idx += 1

    return columns
