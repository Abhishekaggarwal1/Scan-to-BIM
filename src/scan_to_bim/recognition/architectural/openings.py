"""Occlusion-aware door and window opening detection within wall planes."""

from typing import List, Tuple, Optional
import numpy as np
from scipy.ndimage import binary_opening, label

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
    # Binary occupancy: cell is occupied if at least one point falls in it
    occupied = grid > 0
    empty = ~occupied

    # Remove isolated sparse-sampling holes smaller than 0.3m x 0.3m
    k = 3 if bin_size <= 0.15 else 2
    empty_clean = binary_opening(empty, structure=np.ones((k, k), dtype=bool))

    labeled, num_features = label(empty_clean)
    u_cols, z_rows = occupied.shape
    min_width = min(min_door_width, min_window_width)

    openings: List[Opening] = []
    op_idx = 1

    # Sort components left-to-right by offset for deterministic ordering
    components = []
    for comp_id in range(1, num_features + 1):
        u_idx, z_idx = np.where(labeled == comp_id)
        if len(u_idx) == 0:
            continue
        components.append((int(u_idx.min()), comp_id, u_idx, z_idx))
    components.sort(key=lambda c: c[0])

    for _, _, u_idx, z_idx in components:
        u_min_idx, u_max_idx = int(u_idx.min()), int(u_idx.max())
        z_min_idx, z_max_idx = int(z_idx.min()), int(z_idx.max())

        # Must be bounded inside the wall horizontally and have a lintel above
        if u_min_idx <= 0 or u_max_idx >= u_cols - 1 or z_max_idx >= z_rows - 1:
            continue

        offset = float(u_bins[u_min_idx])
        width = float(u_bins[u_max_idx + 1] - u_bins[u_min_idx])
        sill_height = float(z_bins[z_min_idx])
        height = float(z_bins[z_max_idx + 1] - z_bins[z_min_idx])

        if width < min_width or width >= wall_len - 2 * bin_size or height < 0.50:
            continue

        bbox_cells = (u_max_idx - u_min_idx + 1) * (z_max_idx - z_min_idx + 1)
        fill_ratio = float(len(u_idx)) / float(bbox_cells)
        if fill_ratio < 0.65:
            continue

        # Verify jambs and lintel support in occupied wall cells
        has_left_jamb = bool(np.any(occupied[max(0, u_min_idx - 2) : u_min_idx, z_min_idx : z_max_idx + 1]))
        has_right_jamb = bool(np.any(occupied[u_max_idx + 1 : min(u_cols, u_max_idx + 3), z_min_idx : z_max_idx + 1]))
        has_lintel = bool(np.any(occupied[u_min_idx : u_max_idx + 1, z_max_idx + 1 : min(z_rows, z_max_idx + 3)]))
        if not (has_left_jamb and has_right_jamb and has_lintel):
            continue

        if sill_height <= 0.25:
            if min_door_width <= width <= max_door_width and height >= 1.50:
                category = "Door"
                sill_out = 0.0 if z_min_idx == 0 else round(sill_height, 3)
            else:
                category = "Opening"
                sill_out = round(sill_height, 3)
        else:
            has_sill = bool(np.any(occupied[u_min_idx : u_max_idx + 1, max(0, z_min_idx - 2) : z_min_idx]))
            if not has_sill or width < min_window_width:
                continue
            category = "Window"
            sill_out = round(sill_height, 3)

        emptiness = float(np.mean(~occupied[u_min_idx : u_max_idx + 1, z_min_idx : z_max_idx + 1]))
        confidence = round(min(0.99, max(0.50, 0.5 * emptiness + 0.5 * fill_ratio)), 3)

        openings.append(
            Opening(
                id=f"op-{op_idx:02d}",
                category=category,
                offset_from_start=round(offset, 3),
                sill_height=sill_out,
                width=round(width, 3),
                height=round(height, 3),
                confidence=confidence,
            )
        )
        op_idx += 1

    return openings
