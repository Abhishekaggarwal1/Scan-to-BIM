"""Metadata parsing and representation for ASTM E57 scan files."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class ScanPose:
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation_matrix: np.ndarray = field(default_factory=lambda: np.eye(3))


@dataclass
class SingleScanInfo:
    index: int
    name: str
    point_count: int
    pose: ScanPose = field(default_factory=ScanPose)
    has_color: bool = False
    has_intensity: bool = False
    bounds_min: Optional[np.ndarray] = None
    bounds_max: Optional[np.ndarray] = None


@dataclass
class E57FileInfo:
    filepath: str
    guid: str
    scan_count: int
    scans: List[SingleScanInfo] = field(default_factory=list)
    total_points: int = 0
