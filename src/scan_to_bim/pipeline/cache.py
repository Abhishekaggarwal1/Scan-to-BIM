"""Stage-level disk cache with automatic invalidation on input, settings, or code changes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from scan_to_bim.bim.models import Level, Wall, Centerline, WallProvenance, Opening


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def compute_stage_key(
    input_path: Optional[Path],
    settings: Dict[str, Any],
    code_files: List[Path],
) -> str:
    """Computes a deterministic cache key from input metadata, settings, and code hashes."""
    payload: Dict[str, Any] = {
        "settings": settings,
        "code": {p.name: _file_sha256(p) for p in code_files},
    }
    if input_path is not None and input_path.exists():
        st = input_path.stat()
        payload["input"] = {"name": input_path.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class StageCache:
    """Manages cached points, levels, and detected walls on disk."""

    def __init__(self, cache_dir: str | Path = "output/cache"):
        self.root = Path(cache_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.manifest: Dict[str, str] = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.exists()
            else {}
        )

    def is_valid(self, stage: str, key: str) -> bool:
        return self.manifest.get(stage) == key

    def mark_valid(self, stage: str, key: str) -> None:
        self.manifest[stage] = key
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    def save_points(self, stage: str, pts: np.ndarray, key: str) -> None:
        np.save(self.root / f"{stage}.npy", pts)
        self.mark_valid(stage, key)

    def load_points(self, stage: str) -> np.ndarray:
        return np.load(self.root / f"{stage}.npy")

    def save_levels(self, levels: List[Level], key: str) -> None:
        data = [{"id": l.id, "name": l.name, "elevation": l.elevation, "confidence": l.confidence} for l in levels]
        (self.root / "levels.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.mark_valid("levels", key)

    def load_levels(self) -> List[Level]:
        data = json.loads((self.root / "levels.json").read_text(encoding="utf-8"))
        return [Level(**d) for d in data]

    def save_walls(self, stage: str, walls: List[Wall], key: str) -> None:
        data = []
        for w in walls:
            data.append({
                "id": w.id,
                "category": w.category,
                "base_level_id": w.base_level_id,
                "top_level_id": w.top_level_id,
                "unconnected_height": w.unconnected_height,
                "thickness": w.thickness,
                "structural": w.structural,
                "centerline": {
                    "start_point": w.centerline.start_point,
                    "end_point": w.centerline.end_point,
                    "geometry_type": w.centerline.geometry_type,
                },
                "provenance": {
                    "thickness_measured": w.provenance.thickness_measured,
                    "sample_points_count": w.provenance.sample_points_count,
                    "point_to_surface_deviation_rmse": w.provenance.point_to_surface_deviation_rmse,
                    "confidence": w.provenance.confidence,
                },
                "openings": [
                    {
                        "id": op.id,
                        "category": op.category,
                        "offset_from_start": op.offset_from_start,
                        "sill_height": op.sill_height,
                        "width": op.width,
                        "height": op.height,
                        "confidence": op.confidence,
                    }
                    for op in w.openings
                ],
            })
        (self.root / f"{stage}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.mark_valid(stage, key)

    def load_walls(self, stage: str) -> List[Wall]:
        data = json.loads((self.root / f"{stage}.json").read_text(encoding="utf-8"))
        walls: List[Wall] = []
        for d in data:
            walls.append(
                Wall(
                    id=d["id"],
                    category=d["category"],
                    base_level_id=d["base_level_id"],
                    top_level_id=d.get("top_level_id"),
                    unconnected_height=d["unconnected_height"],
                    thickness=d["thickness"],
                    structural=d.get("structural", False),
                    centerline=Centerline(**d["centerline"]),
                    provenance=WallProvenance(**d["provenance"]),
                    openings=[Opening(**op) for op in d.get("openings", [])],
                )
            )
        return walls
