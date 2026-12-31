"""Benchmarking metrics (precision, recall, geometric errors) and top-view overlay rendering."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from scan_to_bim.bim.models import ScanToBimModel, Wall


@dataclass
class WallBenchmarkMetrics:
    gt_walls: int
    pred_walls: int
    matched_walls: int
    precision: float
    recall: float
    f1: float
    mean_position_error_m: float
    mean_length_error_m: float
    mean_angle_error_deg: float
    mean_thickness_error_m: float
    false_walls: int
    gt_columns: int
    pred_columns: int
    false_columns: int


def _wall_props(w: Wall) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    p0 = np.array(w.centerline.start_point[:2], dtype=float)
    p1 = np.array(w.centerline.end_point[:2], dtype=float)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    u = vec / length if length > 1e-6 else np.array([1.0, 0.0])
    mid = 0.5 * (p0 + p1)
    angle = math.degrees(math.atan2(u[1], u[0])) % 180.0
    return p0, p1, mid, length, angle


def _point_to_segment_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab) / denom)))
    proj = a + t * ab
    return float(np.linalg.norm(pt - proj))


def evaluate_against_ground_truth(
    pred: ScanToBimModel,
    gt: ScanToBimModel,
    max_pos_dist_m: float = 0.50,
    max_angle_diff_deg: float = 15.0,
) -> WallBenchmarkMetrics:
    """Evaluates predicted walls and columns against a ground-truth ScanToBimModel."""
    gt_walls = gt.walls
    pred_walls = pred.walls

    matched_gt = set()
    matched_pred = set()
    pos_errors: List[float] = []
    len_errors: List[float] = []
    ang_errors: List[float] = []
    thick_errors: List[float] = []

    candidates: List[Tuple[float, int, int, float, float, float]] = []
    for gi, gw in enumerate(gt_walls):
        ga, gb, gmid, glen, gang = _wall_props(gw)
        for pi, pw in enumerate(pred_walls):
            pa, pb, pmid, plen, pang = _wall_props(pw)
            ang_diff = abs(gang - pang)
            ang_diff = min(ang_diff, 180.0 - ang_diff)
            if ang_diff > max_angle_diff_deg:
                continue
            pos_err = 0.5 * (_point_to_segment_dist(pa, ga, gb) + _point_to_segment_dist(pb, ga, gb))
            if pos_err <= max_pos_dist_m:
                candidates.append((pos_err, gi, pi, abs(plen - glen), ang_diff, abs(pw.thickness - gw.thickness)))

    candidates.sort(key=lambda x: x[0])
    for pos_err, gi, pi, len_err, ang_err, thick_err in candidates:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        pos_errors.append(pos_err)
        len_errors.append(len_err)
        ang_errors.append(ang_err)
        thick_errors.append(thick_err)

    tp = len(matched_pred)
    precision = tp / len(pred_walls) if pred_walls else (1.0 if not gt_walls else 0.0)
    recall = tp / len(gt_walls) if gt_walls else (1.0 if not pred_walls else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Column matching (2D center distance <= 0.50m)
    matched_cols = 0
    used_gt_cols = set()
    for pc in pred.columns:
        pxy = np.array(pc.location[:2], dtype=float)
        for gi, gc in enumerate(gt.columns):
            if gi in used_gt_cols:
                continue
            gxy = np.array(gc.location[:2], dtype=float)
            if float(np.linalg.norm(pxy - gxy)) <= 0.50:
                used_gt_cols.add(gi)
                matched_cols += 1
                break

    return WallBenchmarkMetrics(
        gt_walls=len(gt_walls),
        pred_walls=len(pred_walls),
        matched_walls=tp,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        mean_position_error_m=round(float(np.mean(pos_errors)) if pos_errors else 0.0, 4),
        mean_length_error_m=round(float(np.mean(len_errors)) if len_errors else 0.0, 4),
        mean_angle_error_deg=round(float(np.mean(ang_errors)) if ang_errors else 0.0, 3),
        mean_thickness_error_m=round(float(np.mean(thick_errors)) if thick_errors else 0.0, 4),
        false_walls=len(pred_walls) - tp,
        gt_columns=len(gt.columns),
        pred_columns=len(pred.columns),
        false_columns=len(pred.columns) - matched_cols,
    )


def save_top_view_overlay(
    points: np.ndarray,
    model: ScanToBimModel,
    output_png: str | Path,
    gt_model: Optional[ScanToBimModel] = None,
    width_px: int = 1200,
    max_points: int = 150_000,
) -> Path:
    """Renders a top-view (XY) overlay of the point cloud, predicted walls/columns, and optional GT."""
    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)

    if len(points) > max_points:
        idx = np.random.choice(len(points), max_points, replace=False)
        pts = points[idx]
    else:
        pts = points

    x_min, y_min = np.min(pts[:, :2], axis=0)
    x_max, y_max = np.max(pts[:, :2], axis=0)
    span_x = max(float(x_max - x_min), 1.0)
    span_y = max(float(y_max - y_min), 1.0)
    margin = 40
    scale = (width_px - 2 * margin) / span_x
    height_px = max(200, int(round(span_y * scale + 2 * margin)))

    def to_px(xy: Tuple[float, float]) -> Tuple[int, int]:
        px = int(round(margin + (xy[0] - x_min) * scale))
        py = int(round(height_px - margin - (xy[1] - y_min) * scale))
        return px, py

    img = Image.new("RGB", (width_px, height_px), (20, 22, 26))
    draw = ImageDraw.Draw(img)

    # 1. Point cloud in muted gray
    px_coords = margin + (pts[:, 0] - x_min) * scale
    py_coords = height_px - margin - (pts[:, 1] - y_min) * scale
    for x, y in zip(px_coords.astype(int), py_coords.astype(int)):
        if 0 <= x < width_px and 0 <= y < height_px:
            img.putpixel((x, y), (95, 100, 110))

    # 2. Optional GT walls in green
    if gt_model is not None:
        for w in gt_model.walls:
            p0 = to_px((w.centerline.start_point[0], w.centerline.start_point[1]))
            p1 = to_px((w.centerline.end_point[0], w.centerline.end_point[1]))
            draw.line([p0, p1], fill=(50, 210, 90), width=4)

    # 3. Predicted walls (blue for Line, orange for Arc)
    for w in model.walls:
        p0 = to_px((w.centerline.start_point[0], w.centerline.start_point[1]))
        p1 = to_px((w.centerline.end_point[0], w.centerline.end_point[1]))
        color = (255, 150, 40) if getattr(w.centerline, "geometry_type", "Line") == "Arc" else (60, 160, 255)
        draw.line([p0, p1], fill=color, width=3)

    # 4. Predicted columns in red
    for col in model.columns:
        cx, cy = to_px((col.location[0], col.location[1]))
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(255, 70, 70))

    img.save(out)
    return out
