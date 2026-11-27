"""Structured Quality Assurance and Accuracy Verification Reporting."""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np

from scan_to_bim.bim.models import ScanToBimModel
from scan_to_bim.quality.deviation import evaluate_wall_deviations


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

    for wall in model.walls:
        metrics = evaluate_wall_deviations(wall, points)
        rmse_mm = metrics["rmse"] * 1000.0  # Convert meters to millimeters
        rmse_list.append(rmse_mm)
        wall_reports.append({
            "wallId": wall.id,
            "length": round(float(np.linalg.norm(np.array(wall.centerline.end_point) - np.array(wall.centerline.start_point))), 3),
            "thickness": wall.thickness,
            "rmseMm": round(rmse_mm, 2),
            "meanDevMm": round(metrics["meanDeviation"] * 1000.0, 2),
            "p95DevMm": round(metrics["p95Deviation"] * 1000.0, 2),
            "sampleCount": metrics["sampleCount"],
            "confidence": wall.provenance.confidence,
        })

    if len(rmse_list) > 0:
        mean_rmse = float(np.mean(rmse_list))
        p95_rmse = float(np.percentile(rmse_list, 95))
        max_rmse = float(np.max(rmse_list))
    else:
        mean_rmse = 0.0
        p95_rmse = 0.0
        max_rmse = 0.0

    # Determine Quality Grade based on standard BIM accuracy tiers
    # Grade A: RMSE < 15 mm (LOA 30 / USIBD specification)
    # Grade B: RMSE < 30 mm (LOA 20)
    # Grade C: RMSE >= 30 mm
    if mean_rmse < 15.0:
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
        duplicate_elements_detected=0,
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
