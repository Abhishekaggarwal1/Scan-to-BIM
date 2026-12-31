"""Structured Quality Assurance and Accuracy Verification Reporting."""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

from scan_to_bim.bim.models import ScanToBimModel
from scan_to_bim.quality.deviation import evaluate_wall_deviations
from scan_to_bim.recognition.architectural.walls_phase1 import measure_wall_mixture


@dataclass
class QualityReport:
    model_version: str
    source_file: str
    generated_at: str
    total_walls_evaluated: int
    mean_wall_rmse_mm: float
    p95_wall_rmse_mm: float
    max_wall_rmse_mm: float
    wall_details: List[Dict[str, Any]] = field(default_factory=list)
    duplicate_elements_detected: int = 0
    overall_quality_grade: str = "A"


def generate_quality_report(
    model: ScanToBimModel,
    points: np.ndarray,
) -> QualityReport:
    """Generates an automated accuracy and validation report comparing BIM model to scan points."""
    wall_reports: List[Dict[str, Any]] = []
    rmse_list: List[float] = []
    unmatched_walls = 0

    for wall in model.walls:
        metrics = evaluate_wall_deviations(wall, points)
        mix = measure_wall_mixture(wall, points)
        sample_count = metrics["sampleCount"]
        if sample_count > 0:
            rmse_m = metrics["rmse"]
            rmse_mm = rmse_m * 1000.0  # Convert meters to millimeters
            rmse_list.append(rmse_mm)
            wall.provenance.point_to_surface_deviation_rmse = round(rmse_m, 4)
            wall.provenance.sample_points_count = sample_count
            mix_score = float(mix.get("score", 0.0))
            if not wall.provenance.thickness_measured:
                mix_score *= 0.85
            # Penalize displaced walls whose median deviation from fitted faces is large
            med_dev_m = float(metrics["medianDeviation"])
            shift_penalty = math.exp(-max(0.0, med_dev_m - 0.02) / 0.08)
            wall_score = round(max(0.10, min(0.99, mix_score * shift_penalty)), 3)
            wall.provenance.confidence = wall_score
        else:
            unmatched_walls += 1
            rmse_mm = 0.0
            wall.provenance.sample_points_count = 0
            wall_score = 0.10
            wall.provenance.confidence = wall_score

        wall_reports.append({
            "wallId": wall.id,
            "measurementStatus": wall.provenance.measurement_status,
            "length": round(float(np.linalg.norm(np.array(wall.centerline.end_point) - np.array(wall.centerline.start_point))), 3),
            "thickness": wall.thickness,
            "rmseMm": round(rmse_mm, 2),
            "meanDevMm": round(metrics["meanDeviation"] * 1000.0, 2),
            "p95DevMm": round(metrics["p95Deviation"] * 1000.0, 2),
            "faceNoiseMm": mix.get("face_noise_mm", 0.0),
            "clutterShare": mix.get("clutter_share", 1.0),
            "lengthCoverage": mix.get("length_coverage", 0.0),
            "heightCoverage": mix.get("height_coverage", 0.0),
            "bothFacesVisible": bool(mix.get("both_faces_visible", False)),
            "sampleCount": sample_count,
            "confidence": wall.provenance.confidence,
            "score": wall_score,
            "status": "validated" if wall.provenance.thickness_measured else "unverified",
        })

    # Detect duplicate walls on the same level with nearly identical centerlines
    duplicate_count = 0
    for i in range(len(model.walls)):
        w1 = model.walls[i]
        p1_s = np.array(w1.centerline.start_point[:2])
        p1_e = np.array(w1.centerline.end_point[:2])
        for j in range(i + 1, len(model.walls)):
            w2 = model.walls[j]
            if w1.base_level_id != w2.base_level_id:
                continue
            p2_s = np.array(w2.centerline.start_point[:2])
            p2_e = np.array(w2.centerline.end_point[:2])
            same_dir = np.linalg.norm(p1_s - p2_s) < 0.25 and np.linalg.norm(p1_e - p2_e) < 0.25
            rev_dir = np.linalg.norm(p1_s - p2_e) < 0.25 and np.linalg.norm(p1_e - p2_s) < 0.25
            if same_dir or rev_dir:
                duplicate_count += 1

    if len(rmse_list) > 0:
        mean_rmse = float(np.mean(rmse_list))
        p95_rmse = float(np.percentile(rmse_list, 95))
        max_rmse = float(np.max(rmse_list))
    else:
        mean_rmse = 0.0
        p95_rmse = 0.0
        max_rmse = 0.0

    # Determine Quality Grade based on standard BIM accuracy tiers
    # Grade A: RMSE < 15 mm (LOA 30 / USIBD specification) and all walls matched
    # Grade B: RMSE < 30 mm (LOA 20)
    # Grade C: RMSE >= 30 mm or unmatched/unsupported walls
    if unmatched_walls > 0 or len(rmse_list) == 0:
        grade = "C (Check Deviations)"
    elif mean_rmse < 15.0:
        grade = "A (High Accuracy / LOA 30)"
    elif mean_rmse < 30.0:
        grade = "B (Standard Accuracy / LOA 20)"
    else:
        grade = "C (Check Deviations)"

    report = QualityReport(
        model_version=model.version,
        source_file=model.metadata.source_file,
        generated_at=datetime.now(timezone.utc).isoformat(),
        total_walls_evaluated=len(model.walls),
        mean_wall_rmse_mm=round(mean_rmse, 2),
        p95_wall_rmse_mm=round(p95_rmse, 2),
        max_wall_rmse_mm=round(max_rmse, 2),
        wall_details=wall_reports,
        duplicate_elements_detected=duplicate_count,
        overall_quality_grade=grade,
    )
    return report


def save_quality_report_json(report: QualityReport, output_path: str | Path) -> Path:
    """Exports QualityReport to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2)
    return path
