"""Occlusion-aware door and window opening detection within wall planes."""

from typing import List, Tuple, Optional
import numpy as np

from scan_to_bim.bim.models import Wall, Opening


def detect_openings(
    wall: Wall,
    points: np.ndarray,
    bin_size: float = 0.10,
    min_door_width: float = 0.70,
    max_door_width: float = 1.60,
    min_window_width: float = 0.60,
) -> List[Opening]:
    """Detects doors and windows within a host wall by analyzing point occupancy grids.
    
    Args:
        wall: The host Wall object.
        points: (N, 3) point cloud points belonging to this wall.
        bin_size: Occupancy grid cell resolution in meters.
        min_door_width: Minimum width threshold for a door.
        max_door_width: Maximum width threshold for a standard single/double door.
        min_window_width: Minimum width threshold for a window.
        
    Returns:
        List of Opening elements associated with the wall.
    """
    if len(points) < 50:
        return []

    p_start = np.array(wall.centerline.start_point)
    p_end = np.array(wall.centerline.end_point)
    wall_vec = p_end[:2] - p_start[:2]
    wall_len = np.linalg.norm(wall_vec)

    if wall_len < 1.0:
        return []

    u_axis = wall_vec / wall_len
    # Transform points to local wall coordinates (u: along wall, z: elevation above base)
    rel_xy = points[:, :2] - p_start[:2]
    u_coords = rel_xy @ u_axis
    z_coords = points[:, 2] - p_start[2]

    # Filter points within wall span
    in_bounds = (u_coords >= 0.0) & (u_coords <= wall_len) & (z_coords >= 0.0) & (z_coords <= wall.unconnected_height)
    u_coords = u_coords[in_bounds]
    z_coords = z_coords[in_bounds]

    if len(u_coords) < 30:
        return []

    # 2D Occupancy Grid: (U bins along length, Z bins along height)
    u_bins = np.arange(0.0, wall_len + bin_size, bin_size)
    z_bins = np.arange(0.0, wall.unconnected_height + bin_size, bin_size)

    grid, _, _ = np.histogram2d(u_coords, z_coords, bins=[u_bins, z_bins])
    # Binary occupancy: cell is occupied if point density is above noise floor
    occupied = grid > 2

    openings: List[Opening] = []
    op_idx = 1

    # Search for consecutive empty vertical columns bounded by occupied wall columns
    u_cols = occupied.shape[0]
    z_rows = occupied.shape[1]

    col_empty = np.sum(occupied, axis=1) <= 1  # column has almost no points
    
    # Group contiguous empty columns
    in_void = False
    void_start_idx = 0

    for col in range(1, u_cols - 1):
        if col_empty[col] and not in_void:
            in_void = True
            void_start_idx = col
        elif not col_empty[col] and in_void:
            in_void = False
            void_end_idx = col
            void_width = (void_end_idx - void_start_idx) * bin_size
            u_offset = void_start_idx * bin_size

            # Check surrounding lintel (points above void)
            # Inspect column slice before and after void to ensure boundary support
            left_col = max(0, void_start_idx - 1)
            right_col = min(u_cols - 1, void_end_idx)

            has_left_jamb = np.sum(occupied[left_col, :]) >= 3
            has_right_jamb = np.sum(occupied[right_col, :]) >= 3

            if not (has_left_jamb and has_right_jamb):
                # Void is likely scanner occlusion or end of wall, not an opening
                continue

            # Classify Door vs Window
            if min_door_width <= void_width <= max_door_width:
                # Check sill elevation (bottom 0.4m)
                sill_occupied = np.sum(occupied[void_start_idx:void_end_idx, :4])
                if sill_occupied <= 2:
                    # Void extends to floor -> Door
                    openings.append(
                        Opening(
                            id=f"op-{op_idx:02d}",
                            category="Door",
                            offset_from_start=round(float(u_offset), 3),
                            sill_height=0.0,
                            width=round(float(void_width), 3),
                            height=2.10,
                            confidence=0.92,
                        )
                    )
                    op_idx += 1
                else:
                    # Bottom has sill -> Window
                    openings.append(
                        Opening(
                            id=f"op-{op_idx:02d}",
                            category="Window",
                            offset_from_start=round(float(u_offset), 3),
                            sill_height=0.90,
                            width=round(float(void_width), 3),
                            height=1.20,
                            confidence=0.88,
                        )
                    )
                    op_idx += 1

    return openings
