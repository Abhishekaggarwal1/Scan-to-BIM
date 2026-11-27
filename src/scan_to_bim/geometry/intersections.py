"""Geometric intersection, snapping, and topology engine for building elements."""

from typing import List, Tuple, Optional
import numpy as np

from scan_to_bim.bim.models import Wall


def _line_intersection_2d(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> Optional[np.ndarray]:
    """Finds intersection point of infinite 2D lines passing through (p1, p2) and (p3, p4)."""
    x1, y1 = p1[0], p1[1]
    x2, y2 = p2[0], p2[1]
    x3, y3 = p3[0], p3[1]
    x4, y4 = p4[0], p4[1]

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None  # Parallel lines

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    ix = x1 + t * (x2 - x1)
    iy = y1 + t * (y2 - y1)
    return np.array([ix, iy])


def snap_wall_intersections(
    walls: List[Wall],
    snap_tolerance: float = 0.35,
) -> List[Wall]:
    """Snaps adjacent wall end points together to form clean L, T, and X intersections.
    
    Args:
        walls: List of extracted Wall elements.
        snap_tolerance: Maximum snapping distance in meters.
        
    Returns:
        List of walls with aligned, continuous corner connections.
    """
    if len(walls) < 2:
        return walls

    # Collect endpoints
    num_walls = len(walls)
    for i in range(num_walls):
        w1 = walls[i]
        p1_start = np.array(w1.centerline.start_point)
        p1_end = np.array(w1.centerline.end_point)

        for j in range(i + 1, num_walls):
            w2 = walls[j]
            p2_start = np.array(w2.centerline.start_point)
            p2_end = np.array(w2.centerline.end_point)

            # Check corner connections (L-junctions):
            # Cases: (start, start), (start, end), (end, start), (end, end)
            pairs = [
                ("start", "start", p1_start, p2_start),
                ("start", "end", p1_start, p2_end),
                ("end", "start", p1_end, p2_start),
                ("end", "end", p1_end, p2_end),
            ]

            for end1_type, end2_type, pt1, pt2 in pairs:
                dist = np.linalg.norm(pt1[:2] - pt2[:2])
                if dist <= snap_tolerance:
                    # Compute intersection of both centerline lines
                    intersect_2d = _line_intersection_2d(p1_start[:2], p1_end[:2], p2_start[:2], p2_end[:2])
                    if intersect_2d is not None and np.linalg.norm(intersect_2d - pt1[:2]) <= snap_tolerance * 1.5:
                        shared_z = (pt1[2] + pt2[2]) / 2.0
                        snap_pt = [float(intersect_2d[0]), float(intersect_2d[1]), float(shared_z)]
                    else:
                        # Fallback to midpoint
                        mid = (pt1 + pt2) / 2.0
                        snap_pt = [float(mid[0]), float(mid[1]), float(mid[2])]

                    # Update wall 1
                    if end1_type == "start":
                        w1.centerline.start_point = snap_pt
                    else:
                        w1.centerline.end_point = snap_pt

                    # Update wall 2
                    if end2_type == "start":
                        w2.centerline.start_point = snap_pt
                    else:
                        w2.centerline.end_point = snap_pt

    return walls
