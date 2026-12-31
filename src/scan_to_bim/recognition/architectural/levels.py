"""Building level and story elevation detection from point cloud vertical histograms."""

from typing import List, Tuple
import numpy as np
from scipy.signal import find_peaks

from scan_to_bim.bim.models import Level


def detect_levels(
    points: np.ndarray,
    bin_size: float = 0.05,
    min_story_height: float = 2.2,
    peak_prominence_factor: float = 0.25,
) -> List[Level]:
    """Detects building story levels by analyzing peaks in the Z-axis point density histogram.
    
    Args:
        points: (N, 3) point cloud array.
        bin_size: Vertical histogram resolution in meters.
        min_story_height: Minimum expected clearance between distinct building levels.
        peak_prominence_factor: Relative prominence required for a histogram peak.
        
    Returns:
        List of detected Level objects sorted by elevation.
    """
    if len(points) == 0:
        return [Level(id="lvl-01", name="Level 1", elevation=0.0, confidence=0.5)]

    z_vals = points[:, 2]
    z_min, z_max = np.min(z_vals), np.max(z_vals)

    if z_max - z_min < min_story_height:
        # Single story scan
        return [
            Level(id="lvl-01", name="Level 1", elevation=round(float(z_min), 3), confidence=0.9),
            Level(id="lvl-02", name="Level 2", elevation=round(float(z_max), 3), confidence=0.8),
        ]

    bins = np.arange(z_min, z_max + bin_size, bin_size)
    counts, bin_edges = np.histogram(z_vals, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

    min_distance_bins = int(min_story_height / bin_size)
    max_count = np.max(counts) if len(counts) > 0 else 1
    prominence = max_count * peak_prominence_factor

    # Pad with zeros so floor/ceiling peaks at z_min and z_max are detected
    padded_counts = np.pad(counts, 1, mode="constant", constant_values=0)
    peaks, properties = find_peaks(
        padded_counts,
        distance=min_distance_bins,
        prominence=prominence,
    )
    peaks = peaks - 1
    peaks = peaks[(peaks >= 0) & (peaks < len(bin_centers))]

    detected_elevations = bin_centers[peaks]
    
    # If no distinct peaks found, default to lowest and highest bounds
    if len(detected_elevations) == 0:
        detected_elevations = np.array([z_min, z_max])

    # Ensure Level 1 corresponds to ground floor
    detected_elevations = np.sort(detected_elevations)

    levels: List[Level] = []
    for idx, elev in enumerate(detected_elevations):
        lvl_num = idx + 1
        lvl_id = f"lvl-{lvl_num:02d}"
        lvl_name = f"Level {lvl_num}"
        # Confidence derived from peak sharpness
        peak_idx = peaks[idx] if idx < len(peaks) else 0
        peak_height = counts[peak_idx] if len(peaks) > 0 else max_count
        conf = min(0.99, max(0.60, float(peak_height / max_count)))

        levels.append(
            Level(
                id=lvl_id,
                name=lvl_name,
                elevation=round(float(elev), 3),
                confidence=round(conf, 3),
            )
        )

    return levels
