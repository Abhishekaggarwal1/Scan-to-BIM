"""ASTM E57 point cloud file reader with support for chunking, streaming, and multi-scan setups."""

from pathlib import Path
from typing import Dict, Any, Generator, Optional, Tuple, List, Iterable
import numpy as np

from scan_to_bim.e57.metadata import E57FileInfo, SingleScanInfo, ScanPose
from scan_to_bim.e57.coordinates import apply_transformation, spherical_to_cartesian

try:
    import pye57
    HAS_PYE57 = True
except ImportError:
    HAS_PYE57 = False


class E57Reader:
    """Reads point cloud data and metadata from ASTM E57 files with streaming support."""

    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"E57 file does not exist: {self.filepath}")

    def get_info(self) -> E57FileInfo:
        """Inspects E57 header and returns structure and scan metadata."""
        if not HAS_PYE57:
            raise RuntimeError("pye57 is not installed in the active environment.")

        e57 = pye57.E57(str(self.filepath))
        scan_count = e57.scan_count
        scans: List[SingleScanInfo] = []
        total_pts = 0

        for i in range(scan_count):
            header = e57.get_header(i)
            point_count = header.point_count
            total_pts += point_count

            # Extract pose transformation if present
            pose = ScanPose()
            if hasattr(header, "rotation") and hasattr(header, "translation"):
                pose.rotation_matrix = np.array(header.rotation, dtype=float).reshape((3, 3))
                pose.translation = np.array(header.translation, dtype=float)

            scan_info = SingleScanInfo(
                index=i,
                name=getattr(header, "name", f"Scan_{i}"),
                point_count=point_count,
                pose=pose,
                has_color=getattr(header, "has_color", False),
                has_intensity=getattr(header, "has_intensity", False),
            )
            scans.append(scan_info)

        return E57FileInfo(
            filepath=str(self.filepath),
            guid=getattr(e57, "guid", ""),
            scan_count=scan_count,
            scans=scans,
            total_points=total_pts,
        )

    def read_scan(self, scan_index: int = 0, transform_to_global: bool = True) -> np.ndarray:
        """Reads all points from a specific scan index as an Nx3 numpy array (X, Y, Z)."""
        if not HAS_PYE57:
            raise RuntimeError("pye57 is not installed in the active environment.")

        e57 = pye57.E57(str(self.filepath))
        data = e57.read_scan(scan_index, ignore_missing_fields=True)

        if "cartesianX" in data:
            x = data["cartesianX"]
            y = data["cartesianY"]
            z = data["cartesianZ"]
            points = np.column_stack((x, y, z))
        elif "sphericalRange" in data:
            points = spherical_to_cartesian(
                data["sphericalRange"],
                data["sphericalAzimuth"],
                data["sphericalElevation"],
            )
        else:
            raise ValueError("Scan contains neither Cartesian nor Spherical coordinates.")

        # Filter out NaN or Infinite points
        valid_mask = np.isfinite(points).all(axis=1)
        points = points[valid_mask]

        if transform_to_global:
            header = e57.get_header(scan_index)
            if hasattr(header, "rotation") and hasattr(header, "translation"):
                rot = np.array(header.rotation, dtype=float).reshape((3, 3))
                trans = np.array(header.translation, dtype=float)
                points = apply_transformation(points, rot, trans)

        return points

    def read_scan_chunks(
        self,
        scan_index: int = 0,
        chunk_size: int = 1_000_000,
        transform_to_global: bool = True,
    ) -> Generator[np.ndarray, None, None]:
        """Streams points from a single scan in chunks to avoid high memory spikes."""
        pts = self.read_scan(scan_index=scan_index, transform_to_global=transform_to_global)
        n = len(pts)
        for i in range(0, n, chunk_size):
            yield pts[i : i + chunk_size]

    def stream_all_chunks(
        self,
        chunk_size: int = 1_000_000,
        transform_to_global: bool = True,
    ) -> Generator[np.ndarray, None, None]:
        """Streams points across all scans in the E57 file in chunks."""
        info = self.get_info()
        for s in info.scans:
            for chunk in self.read_scan_chunks(
                scan_index=s.index,
                chunk_size=chunk_size,
                transform_to_global=transform_to_global,
            ):
                yield chunk

    def read_all_scans(self) -> np.ndarray:
        """Reads and merges all scans from the E57 file into a unified global point cloud."""
        if not HAS_PYE57:
            raise RuntimeError("pye57 is not installed in the active environment.")

        e57 = pye57.E57(str(self.filepath))
        all_points: List[np.ndarray] = []

        for i in range(e57.scan_count):
            pts = self.read_scan(scan_index=i, transform_to_global=True)
            if len(pts) > 0:
                all_points.append(pts)

        if not all_points:
            return np.empty((0, 3), dtype=float)

        return np.vstack(all_points)
