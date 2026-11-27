"""Calibrated synthetic point cloud generator with known ground-truth BIM parameters."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import numpy as np

try:
    import pye57
    HAS_PYE57 = True
except ImportError:
    HAS_PYE57 = False


@dataclass
class SyntheticBuildingConfig:
    length_x: float = 10.0
    width_y: float = 8.0
    height_z: float = 3.0
    wall_thickness: float = 0.20
    point_density_per_sqm: float = 200.0
    noise_sigma: float = 0.003  # 3 mm realistic LiDAR noise
    add_door: bool = True
    door_position_x: float = 2.0
    door_width: float = 1.0
    door_height: float = 2.1
    add_window: bool = True
    window_position_y: float = 3.0
    window_width: float = 1.8
    window_height: float = 1.2
    window_sill_height: float = 0.9


def _sample_planar_rectangle(
    origin: np.ndarray,
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    density: float,
    void_bounds: Optional[Tuple[float, float, float, float]] = None,
) -> np.ndarray:
    """Samples points on a 2D rectangle defined by origin + u*U + v*V with optional void exclusion."""
    u_len = np.linalg.norm(u_vec)
    v_len = np.linalg.norm(v_vec)
    area = u_len * v_len
    num_pts = int(area * density)
    if num_pts <= 0:
        return np.empty((0, 3), dtype=float)

    u_norm = u_vec / u_len
    v_norm = v_vec / v_len

    u_coords = np.random.uniform(0, u_len, num_pts)
    v_coords = np.random.uniform(0, v_len, num_pts)

    if void_bounds is not None:
        u_min, u_max, v_min, v_max = void_bounds
        in_void = (u_coords >= u_min) & (u_coords <= u_max) & (v_coords >= v_min) & (v_coords <= v_max)
        u_coords = u_coords[~in_void]
        v_coords = v_coords[~in_void]

    pts = (
        origin.reshape(1, 3)
        + u_coords[:, np.newaxis] * u_norm.reshape(1, 3)
        + v_coords[:, np.newaxis] * v_norm.reshape(1, 3)
    )
    return pts


def generate_synthetic_building(
    config: Optional[SyntheticBuildingConfig] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generates a synthetic building scan with ground-truth architectural elements."""
    cfg = config or SyntheticBuildingConfig()
    point_clouds: List[np.ndarray] = []

    # 1. Floor slab (Z = 0)
    floor_pts = _sample_planar_rectangle(
        origin=np.array([0.0, 0.0, 0.0]),
        u_vec=np.array([cfg.length_x, 0.0, 0.0]),
        v_vec=np.array([0.0, cfg.width_y, 0.0]),
        density=cfg.point_density_per_sqm,
    )
    point_clouds.append(floor_pts)

    # 2. Ceiling slab (Z = height_z)
    ceiling_pts = _sample_planar_rectangle(
        origin=np.array([0.0, 0.0, cfg.height_z]),
        u_vec=np.array([cfg.length_x, 0.0, 0.0]),
        v_vec=np.array([0.0, cfg.width_y, 0.0]),
        density=cfg.point_density_per_sqm,
    )
    point_clouds.append(ceiling_pts)

    # 3. Wall 1 (along X, Y=0), with inner and outer faces (thickness)
    t = cfg.wall_thickness
    # Outer face: Y = -t/2
    door_void = (
        (cfg.door_position_x, cfg.door_position_x + cfg.door_width, 0.0, cfg.door_height)
        if cfg.add_door
        else None
    )
    w1_out = _sample_planar_rectangle(
        origin=np.array([0.0, -t / 2, 0.0]),
        u_vec=np.array([cfg.length_x, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
        void_bounds=door_void,
    )
    # Inner face: Y = +t/2
    w1_in = _sample_planar_rectangle(
        origin=np.array([0.0, t / 2, 0.0]),
        u_vec=np.array([cfg.length_x, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
        void_bounds=door_void,
    )
    point_clouds.extend([w1_out, w1_in])

    # 4. Wall 2 (along Y, X=length_x), with window opening
    window_void = (
        (
            cfg.window_position_y,
            cfg.window_position_y + cfg.window_width,
            cfg.window_sill_height,
            cfg.window_sill_height + cfg.window_height,
        )
        if cfg.add_window
        else None
    )
    w2_out = _sample_planar_rectangle(
        origin=np.array([cfg.length_x + t / 2, 0.0, 0.0]),
        u_vec=np.array([0.0, cfg.width_y, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
        void_bounds=window_void,
    )
    w2_in = _sample_planar_rectangle(
        origin=np.array([cfg.length_x - t / 2, 0.0, 0.0]),
        u_vec=np.array([0.0, cfg.width_y, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
        void_bounds=window_void,
    )
    point_clouds.extend([w2_out, w2_in])

    # 5. Wall 3 (along X, Y=width_y)
    w3_out = _sample_planar_rectangle(
        origin=np.array([cfg.length_x, cfg.width_y + t / 2, 0.0]),
        u_vec=np.array([-cfg.length_x, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
    )
    w3_in = _sample_planar_rectangle(
        origin=np.array([cfg.length_x, cfg.width_y - t / 2, 0.0]),
        u_vec=np.array([-cfg.length_x, 0.0, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
    )
    point_clouds.extend([w3_out, w3_in])

    # 6. Wall 4 (along Y, X=0)
    w4_out = _sample_planar_rectangle(
        origin=np.array([-t / 2, cfg.width_y, 0.0]),
        u_vec=np.array([0.0, -cfg.width_y, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
    )
    w4_in = _sample_planar_rectangle(
        origin=np.array([t / 2, cfg.width_y, 0.0]),
        u_vec=np.array([0.0, -cfg.width_y, 0.0]),
        v_vec=np.array([0.0, 0.0, cfg.height_z]),
        density=cfg.point_density_per_sqm,
    )
    point_clouds.extend([w4_out, w4_in])

    # Combine all points
    all_pts = np.vstack(point_clouds)

    # Add Gaussian sensor measurement noise
    if cfg.noise_sigma > 0:
        noise = np.random.normal(0, cfg.noise_sigma, all_pts.shape)
        all_pts += noise

    ground_truth = {
        "levels": [
            {"id": "lvl-01", "name": "Level 1", "elevation": 0.0},
            {"id": "lvl-02", "name": "Level 2", "elevation": float(cfg.height_z)},
        ],
        "walls": [
            {
                "id": "gt-wall-1",
                "start": [0.0, 0.0, 0.0],
                "end": [float(cfg.length_x), 0.0, 0.0],
                "thickness": float(cfg.wall_thickness),
                "height": float(cfg.height_z),
            },
            {
                "id": "gt-wall-2",
                "start": [float(cfg.length_x), 0.0, 0.0],
                "end": [float(cfg.length_x), float(cfg.width_y), 0.0],
                "thickness": float(cfg.wall_thickness),
                "height": float(cfg.height_z),
            },
            {
                "id": "gt-wall-3",
                "start": [float(cfg.length_x), float(cfg.width_y), 0.0],
                "end": [0.0, float(cfg.width_y), 0.0],
                "thickness": float(cfg.wall_thickness),
                "height": float(cfg.height_z),
            },
            {
                "id": "gt-wall-4",
                "start": [0.0, float(cfg.width_y), 0.0],
                "end": [0.0, 0.0, 0.0],
                "thickness": float(cfg.wall_thickness),
                "height": float(cfg.height_z),
            },
        ],
    }

    return all_pts, ground_truth


def save_synthetic_e57(points: np.ndarray, output_path: str | Path) -> Path:
    """Saves points into an ASTM E57 file using pye57."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not HAS_PYE57:
        raise RuntimeError("pye57 is not available to export E57.")

    e57 = pye57.E57(str(path), mode="w")
    data = {
        "cartesianX": points[:, 0],
        "cartesianY": points[:, 1],
        "cartesianZ": points[:, 2],
    }
    e57.write_scan_raw(data)
    e57.close()
    return path
