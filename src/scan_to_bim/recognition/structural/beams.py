"""Structural beam recognition: longitudinal horizontal axis tracking near ceilings."""

from typing import List, Tuple, Optional
import numpy as np
from sklearn.cluster import DBSCAN

from scan_to_bim.bim.models import Beam, Level


def extract_beams(
    points: np.ndarray,
    levels: List[Level],
    beam_zone_depth: float = 0.60,
    min_beam_length: float = 1.20,
    min_points_count: int = 40,
) -> List[Beam]:
    """Extracts structural beams located directly below ceiling slabs.
    
    Args:
        points: (N, 3) point cloud array.
        levels: List of detected building levels.
        beam_zone_depth: Vertical depth below ceiling elevation where beams are located.
        min_beam_length: Minimum longitudinal span of a beam.
        min_points_count: Minimum points required to form a beam.
        
    Returns:
        List of reconstructed Beam elements.
    """
    if len(points) < min_points_count or len(levels) < 2:
        return []

    beams: List[Beam] = []
    beam_idx = 1

    for idx in range(len(levels) - 1):
        base_lvl = levels[idx]
        top_lvl = levels[idx + 1]
        ceiling_z = top_lvl.elevation

        # Collect points in the ceiling beam drop zone (e.g. 0.05m to 0.60m below ceiling)
        beam_mask = (points[:, 2] >= ceiling_z - beam_zone_depth) & (points[:, 2] <= ceiling_z - 0.05)
        candidates = points[beam_mask]

        if len(candidates) < min_points_count:
            continue

        # Points in the mid-story clearance zone below any suspended beam
        below_mask = (points[:, 2] >= base_lvl.elevation + 0.30) & (
            points[:, 2] < ceiling_z - beam_zone_depth - 0.10
        )
        below_xy = points[below_mask, :2]

        xy = candidates[:, :2]
        db = DBSCAN(eps=0.30, min_samples=min_points_count)
        labels = db.fit_predict(xy)

        for label in set(labels):
            if label == -1:
                continue

            b_pts = candidates[labels == label]
            if len(b_pts) < min_points_count:
                continue

            b_xy = b_pts[:, :2]
            centroid = np.mean(b_xy, axis=0)
            centered = b_xy - centroid
            cov = np.cov(centered, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)

            u_axis = eigenvectors[:, 1]
            u_proj = centered @ u_axis
            length = float(np.max(u_proj) - np.min(u_proj))

            # Beams must have a dominant longitudinal aspect ratio
            transverse_axis = eigenvectors[:, 0]
            v_proj = centered @ transverse_axis
            width = float(np.max(v_proj) - np.min(v_proj))

            if length >= min_beam_length and width <= 0.60:
                u_min = float(np.min(u_proj))
                u_max = float(np.max(u_proj))

                # Reject wall tops: a true suspended beam has open clearance below it
                if len(below_xy) > 0:
                    rel_below = below_xy - centroid
                    b_u = rel_below @ u_axis
                    b_v = rel_below @ transverse_axis
                    under_beam = (
                        (b_u >= u_min + 0.15)
                        & (b_u <= u_max - 0.15)
                        & (np.abs(b_v) <= max(width / 2.0, 0.15))
                    )
                    if int(np.sum(under_beam)) > max(10, int(0.20 * len(b_pts))):
                        continue

                start_xy = centroid + u_min * u_axis
                end_xy = centroid + u_max * u_axis

                elev_z = float(np.mean(b_pts[:, 2]))
                beam_depth = float(ceiling_z - np.min(b_pts[:, 2]))
                start_pt = [float(start_xy[0]), float(start_xy[1]), elev_z]
                end_pt = [float(end_xy[0]), float(end_xy[1]), elev_z]

                aspect_score = min(1.0, length / max(width * 3.0, 1.0))
                density_score = min(1.0, len(b_pts) / max(min_points_count * 3.0, 1.0))
                confidence = round(min(0.98, max(0.55, 0.5 + 0.25 * aspect_score + 0.23 * density_score)), 3)

                beam = Beam(
                    id=f"beam-{beam_idx:03d}",
                    level_id=base_lvl.id,
                    start_point=start_pt,
                    end_point=end_pt,
                    profile="Universal",
                    dimensions=[round(width, 3), round(beam_depth, 3)],
                    confidence=confidence,
                )
                beams.append(beam)
                beam_idx += 1

    return beams
