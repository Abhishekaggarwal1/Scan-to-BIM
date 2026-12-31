"""Room and space boundary detection from wall layout topology."""

import math
from typing import List, Tuple, Dict, Set, Optional
import numpy as np

from scan_to_bim.bim.models import Wall, Room, Level
from scan_to_bim.geometry.intersections import line_intersection_2d


def _point_key(pt: Tuple[float, float], tolerance: float = 0.05) -> Tuple[float, float]:
    """Snaps coordinates to a tolerance grid for numerical stability."""
    return (round(pt[0] / tolerance) * tolerance, round(pt[1] / tolerance) * tolerance)


def _compute_polygon_area_and_centroid(
    polygon: List[Tuple[float, float]]
) -> Tuple[float, float, Tuple[float, float]]:
    """Computes signed area, perimeter, and centroid of a 2D polygon using the Shoelace formula."""
    n = len(polygon)
    if n < 3:
        return 0.0, 0.0, (0.0, 0.0)

    area2 = 0.0
    cx = 0.0
    cy = 0.0
    perimeter = 0.0

    for i in range(n):
        x0, y0 = polygon[i]
        x1, y1 = polygon[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
        perimeter += math.hypot(x1 - x0, y1 - y0)

    area = area2 / 2.0
    if abs(area) < 1e-6:
        return 0.0, perimeter, (0.0, 0.0)

    cx = cx / (6.0 * area)
    cy = cy / (6.0 * area)
    return area, perimeter, (cx, cy)


def extract_rooms_from_walls(
    walls: List[Wall],
    levels: List[Level],
    min_room_area: float = 1.5,
    max_room_area: float = 5000.0,
) -> List[Room]:
    """Detects enclosed rooms and spaces formed by intersecting wall centerlines per building story.
    
    Implements planar graph face traversal (polygonization) to extract all enclosed 2D room boundaries,
    calculating exact net floor area, perimeter, and room centroid coordinates for native Revit placement.
    
    Args:
        walls: List of architectural/structural walls.
        levels: List of detected building levels.
        min_room_area: Minimum floor area in square meters to qualify as a room (filters wall junctions).
        max_room_area: Maximum floor area in square meters.
        
    Returns:
        List of Room entities ready for Revit Room creation.
    """
    rooms: List[Room] = []
    level_dict = {lvl.id: lvl for lvl in levels}
    default_elevation = levels[0].elevation if levels else 0.0

    # Group walls by base level
    walls_by_level: Dict[str, List[Wall]] = {}
    for w in walls:
        walls_by_level.setdefault(w.base_level_id, []).append(w)

    for level_id, lvl_walls in walls_by_level.items():
        lvl = level_dict.get(level_id)
        elevation = lvl.elevation if lvl else default_elevation

        # 1. Collect wall 2D centerline segments
        raw_segments: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for w in lvl_walls:
            p1 = (float(w.centerline.start_point[0]), float(w.centerline.start_point[1]))
            p2 = (float(w.centerline.end_point[0]), float(w.centerline.end_point[1]))
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 0.1:
                raw_segments.append((p1, p2))

        if len(raw_segments) < 3:
            continue

        # 2. Find all split points along segments (intersections and endpoints)
        segment_points: List[List[Tuple[float, float]]] = [list(seg) for seg in raw_segments]

        for i in range(len(raw_segments)):
            seg1_p1, seg1_p2 = raw_segments[i]
            for j in range(i + 1, len(raw_segments)):
                seg2_p1, seg2_p2 = raw_segments[j]
                ix = line_intersection_2d(
                    np.array(seg1_p1),
                    np.array(seg1_p2),
                    np.array(seg2_p1),
                    np.array(seg2_p2),
                    extend=False,
                )
                if ix is not None:
                    pt = (float(ix[0]), float(ix[1]))
                    segment_points[i].append(pt)
                    segment_points[j].append(pt)

        # 3. Build planar graph adjacency
        adj: Dict[Tuple[float, float], List[Tuple[float, float]]] = {}

        for pts in segment_points:
            # Sort points along the segment by projection distance from pts[0]
            base = np.array(pts[0])
            axis = np.array(pts[1]) - base
            axis_len = np.linalg.norm(axis)
            if axis_len < 1e-4:
                continue
            u = axis / axis_len

            # Project each point onto line
            proj = [float(np.dot(np.array(p) - base, u)) for p in pts]
            sorted_pts = [p for _, p in sorted(zip(proj, pts), key=lambda pair: pair[0])]

            # Deduplicate close points along segment
            unique_pts: List[Tuple[float, float]] = []
            for p in sorted_pts:
                p_snapped = _point_key(p)
                if not unique_pts or math.hypot(p_snapped[0] - unique_pts[-1][0], p_snapped[1] - unique_pts[-1][1]) > 0.02:
                    unique_pts.append(p_snapped)

            # Add consecutive sub-edges
            for k in range(len(unique_pts) - 1):
                u_pt = unique_pts[k]
                v_pt = unique_pts[k + 1]
                if u_pt != v_pt:
                    adj.setdefault(u_pt, []).append(v_pt)
                    adj.setdefault(v_pt, []).append(u_pt)

        # Deduplicate neighbor lists
        for v in adj:
            unique_nbrs: List[Tuple[float, float]] = []
            seen: Set[Tuple[float, float]] = set()
            for nbr in adj[v]:
                if nbr not in seen:
                    seen.add(nbr)
                    unique_nbrs.append(nbr)
            adj[v] = unique_nbrs

        # 4. Directed half-edge polygonization
        # Half-edge representation: (u, v)
        # Outgoing edges from u sorted by polar angle atan2(v_y - u_y, v_x - u_x)
        sorted_outgoing: Dict[Tuple[float, float], List[Tuple[float, float]]] = {}
        for u, nbrs in adj.items():
            sorted_outgoing[u] = sorted(nbrs, key=lambda v: math.atan2(v[1] - u[1], v[0] - u[0]))

        used_edges: Set[Tuple[Tuple[float, float], Tuple[float, float]]] = set()
        detected_faces: List[List[Tuple[float, float]]] = []

        for u, nbrs in sorted_outgoing.items():
            for v in nbrs:
                if (u, v) in used_edges:
                    continue

                # Trace face cycle
                cycle: List[Tuple[float, float]] = []
                curr_u, curr_v = u, v
                cycle_valid = True

                while True:
                    used_edges.add((curr_u, curr_v))
                    cycle.append(curr_u)

                    # At curr_v, find twin (curr_v, curr_u) and pick the next edge clockwise
                    v_outgoing = sorted_outgoing.get(curr_v, [])
                    if not v_outgoing:
                        cycle_valid = False
                        break

                    try:
                        twin_idx = v_outgoing.index(curr_u)
                    except ValueError:
                        cycle_valid = False
                        break

                    # Next edge turning leftmost (counterclockwise face interior)
                    next_idx = (twin_idx - 1) % len(v_outgoing)
                    next_v = v_outgoing[next_idx]

                    curr_u, curr_v = curr_v, next_v

                    if (curr_u, curr_v) == (u, v):
                        break

                    if len(cycle) > 100:  # Prevent infinite loops in degenerate topologies
                        cycle_valid = False
                        break

                if cycle_valid and len(cycle) >= 3:
                    detected_faces.append(cycle)

        # 5. Evaluate face polygons
        wall_confs = [w.provenance.confidence for w in lvl_walls] if lvl_walls else [0.5]
        mean_wall_conf = float(np.mean(wall_confs))
        room_counter = 1
        for face in detected_faces:
            area, perimeter, (cx, cy) = _compute_polygon_area_and_centroid(face)

            # Counter-clockwise cycle with positive area indicates an interior room face
            if min_room_area <= area <= max_room_area:
                room_id = f"room-{level_id}-{room_counter:02d}"
                room_name = f"Room {100 + room_counter}"
                room = Room(
                    id=room_id,
                    name=room_name,
                    level_id=level_id,
                    center=[round(cx, 4), round(cy, 4), round(elevation, 4)],
                    boundary_polygon=[[round(p[0], 4), round(p[1], 4)] for p in face],
                    area_sqm=round(area, 4),
                    perimeter_m=round(perimeter, 4),
                    confidence=round(mean_wall_conf, 3),
                )
                rooms.append(room)
                room_counter += 1

    return rooms
