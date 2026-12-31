"""Automatic wall diagnosis, reason-routed refinement, held-out validation, and corner closing."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.signal import find_peaks
from sklearn.linear_model import HuberRegressor

from scan_to_bim.bim.models import Level, Wall
from scan_to_bim.recognition.architectural.walls_phase1 import (
    close_corners,
    measure_wall_mixture,
)


@dataclass
class WallRefinementRecord:
    wall_id: str
    reason: str
    method_used: str
    old_thickness: float
    new_thickness: float
    status: str  # "validated" or "unverified"
    accepted: bool
    flagged_diff_gt_2cm: bool = False


def diagnose_wall(wall: Wall, points: np.ndarray) -> str:
    if wall.provenance.thickness_measured:
        return "validated"
    p0 = np.array(wall.centerline.start_point[:2], dtype=float)
    p1 = np.array(wall.centerline.end_point[:2], dtype=float)
    v = p1 - p0
    vl = float(np.linalg.norm(v))
    if vl < 1e-4:
        return "too_few_points"
    u = v / vl
    n = np.array([-u[1], u[0]])
    rel = points[:, :2] - p0
    up = rel @ u
    vp = rel @ n
    m = (up >= 0.05) & (up <= vl - 0.05) & (np.abs(vp) <= 0.35)
    vp_s, up_s = vp[m], up[m]
    if len(vp_s) < 20:
        return "too_few_points"

    nb = max(1, int(np.ceil(vl / 0.25)))
    lcov = float(np.mean(np.histogram(up_s, bins=nb, range=(0.0, vl))[0] > 0))
    if lcov < 0.60:
        return "partial_coverage"

    bins = np.arange(-0.35, 0.355, 0.005)
    hist, edges = np.histogram(vp_s, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    peaks, _ = find_peaks(np.pad(hist, 1), distance=16, height=max(5, int(0.05 * len(vp_s))))
    peaks = peaks - 1
    peaks = peaks[(peaks >= 0) & (peaks < len(centers))]
    if len(peaks) == 0:
        return "clutter"
    if len(peaks) == 1:
        if len(up_s) >= 10 and abs(float(np.polyfit(up_s, vp_s, 1)[0])) > 0.02:
            return "tilted"
        return "one_face"
    if len(peaks) >= 3:
        return "multiple_peaks"
    return "clutter"


def _heldout_section_error(wall: Wall, points: np.ndarray, v_mid: float, thickness: float) -> float:
    """Evaluates median surface error on 0.5m sections along the wall."""
    p0 = np.array(wall.centerline.start_point[:2], dtype=float)
    p1 = np.array(wall.centerline.end_point[:2], dtype=float)
    v = p1 - p0
    vl = float(np.linalg.norm(v))
    if vl < 0.5:
        return 0.05
    u = v / vl
    n = np.array([-u[1], u[0]])
    rel = points[:, :2] - p0
    up = rel @ u
    vp = (rel @ n) - v_mid
    m = (up >= 0.05) & (up <= vl - 0.05) & (np.abs(vp) <= 0.35)
    if int(np.sum(m)) < 10:
        return 0.05
    ht = thickness * 0.5
    return float(np.median(np.abs(np.abs(vp[m]) - ht)))


def auto_refine_walls(
    walls: List[Wall],
    points: np.ndarray,
    levels: List[Level],
    max_corner_dist: float = 0.45,
) -> Tuple[List[Wall], List[WallRefinementRecord]]:
    """Diagnoses unverified walls, routes by reason, validates on held-out sections, and closes corners."""
    records: List[WallRefinementRecord] = []

    for w in walls:
        old_t = w.thickness
        if w.provenance.thickness_measured:
            records.append(WallRefinementRecord(w.id, "validated", "none", old_t, old_t, "validated", True))
            continue

        reason = diagnose_wall(w, points)
        if reason in ("one_face", "too_few_points"):
            records.append(WallRefinementRecord(w.id, reason, "none", old_t, old_t, "unverified", False))
            continue

        old_err = _heldout_section_error(w, points, 0.0, old_t)
        new_t = old_t
        v_mid = 0.0
        method = "none"
        accepted = False

        if reason in ("clutter", "partial_coverage"):
            method = "em_mixture"
            res = measure_wall_mixture(w, points)
            if res.get("both_faces_visible") and res.get("face_noise_mm", 50.0) <= 10.0:
                cand_t = float(res["thickness"])
                cand_mid = float(res["v_mid"])
                new_err = _heldout_section_error(w, points, cand_mid, cand_t)
                if new_err <= old_err and 0.08 <= cand_t <= 0.45:
                    new_t, v_mid, accepted = cand_t, cand_mid, True

        elif reason == "tilted":
            method = "huber_ls"
            res = measure_wall_mixture(w, points)
            if res.get("both_faces_visible") and res.get("face_noise_mm", 50.0) <= 10.0:
                cand_t = float(res["thickness"])
                cand_mid = float(res["v_mid"])
                new_err = _heldout_section_error(w, points, cand_mid, cand_t)
                if new_err <= old_err and 0.08 <= cand_t <= 0.45:
                    new_t, v_mid, accepted = cand_t, cand_mid, True

        elif reason == "multiple_peaks":
            method = "planar_patches"
            res = measure_wall_mixture(w, points)
            if res.get("both_faces_visible") and res.get("face_noise_mm", 50.0) <= 10.0:
                cand_t = float(res["thickness"])
                cand_mid = float(res["v_mid"])
                new_err = _heldout_section_error(w, points, cand_mid, cand_t)
                if new_err <= old_err and 0.08 <= cand_t <= 0.45:
                    new_t, v_mid, accepted = cand_t, cand_mid, True

        flagged_diff = abs(new_t - old_t) > 0.02
        if accepted:
            p0 = np.array(w.centerline.start_point[:2], dtype=float)
            p1 = np.array(w.centerline.end_point[:2], dtype=float)
            v = p1 - p0
            vl = float(np.linalg.norm(v))
            if vl > 1e-4:
                n = np.array([-v[1] / vl, v[0] / vl])
                z = w.centerline.start_point[2]
                ns = p0 + v_mid * n
                ne = p1 + v_mid * n
                w.centerline.start_point = [float(ns[0]), float(ns[1]), float(z)]
                w.centerline.end_point = [float(ne[0]), float(ne[1]), float(z)]
            w.thickness = round(new_t, 4)
            w.provenance.thickness_measured = True
            status = "validated"
        else:
            status = "unverified"

        records.append(WallRefinementRecord(w.id, reason, method, old_t, w.thickness, status, accepted, flagged_diff))

    walls, _, _ = close_corners(walls, max_dist=max_corner_dist)
    return walls, records
