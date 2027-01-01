"""Geometry validation and auto-correction for walls, junctions, corners, openings, beams, and columns."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from scan_to_bim.bim.models import Beam, Column, Opening, ScanToBimModel, Wall
from scan_to_bim.geometry.intersections import line_intersection_2d


@dataclass
class ValidationConfig:
    gap_tol_mm: float = 10.0
    offset_tol_mm: float = 5.0
    angle_tol_deg: float = 0.5
    dry_run: bool = False
    max_passes: int = 4

    @property
    def gap_tol_m(self) -> float:
        return self.gap_tol_mm / 1000.0

    @property
    def offset_tol_m(self) -> float:
        return self.offset_tol_mm / 1000.0


@dataclass
class ValidationIssue:
    element_ids: List[str]
    issue_type: str
    measured_error: float
    action: str  # "fixed" or "flagged"
    before: Any = None
    after: Any = None


def _wall_vec(w: Wall) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    p0 = np.array(w.centerline.start_point[:2], dtype=float)
    p1 = np.array(w.centerline.end_point[:2], dtype=float)
    v = p1 - p0
    length = float(np.linalg.norm(v))
    u = v / length if length > 1e-8 else np.array([1.0, 0.0])
    return p0, p1, u, length


def _within_drift(orig_pt: np.ndarray, cand_pt: np.ndarray, max_drift: float) -> bool:
    return float(np.linalg.norm(cand_pt - orig_pt)) <= max_drift + 1e-9


def _validate_columns(
    cols: List[Column],
    walls: List[Wall],
    orig_walls: Dict[str, Tuple[np.ndarray, np.ndarray]],
    cfg: ValidationConfig,
    issues: List[ValidationIssue],
) -> bool:
    changed = False
    # 1. Flag duplicate columns on same level
    for i in range(len(cols)):
        p1 = np.array(cols[i].location[:2], dtype=float)
        for j in range(i + 1, len(cols)):
            if cols[i].base_level_id != cols[j].base_level_id:
                continue
            p2 = np.array(cols[j].location[:2], dtype=float)
            d = float(np.linalg.norm(p1 - p2))
            if d <= 0.10:
                issues.append(ValidationIssue([cols[i].id, cols[j].id], "duplicate_column", round(d, 4), "flagged"))

    # 2. Snap wall ends that stop just short of a column face (columns stay fixed)
    for w in walls:
        if getattr(w.centerline, "geometry_type", "Line") != "Line":
            continue
        p0, p1, u, l = _wall_vec(w)
        if l < 1e-4:
            continue
        orig_s, orig_e = orig_walls[w.id]
        for col in cols:
            if col.base_level_id != w.base_level_id:
                continue
            c_xy = np.array(col.location[:2], dtype=float)
            half_col = 0.5 * (col.dimensions[0] if col.dimensions else 0.30)
            for end_idx, pt, orig_pt, dir_sign in ((0, p0, orig_s, -1.0), (1, p1, orig_e, 1.0)):
                # Distance along wall axis to column center
                proj_u = float(np.dot(c_xy - pt, u))
                perp = abs(float(np.dot(c_xy - pt, np.array([-u[1], u[0]]))))
                if perp > half_col + w.thickness * 0.5:
                    continue
                gap = proj_u * dir_sign - half_col
                if 1e-4 < gap <= cfg.gap_tol_m:
                    cand = pt + (gap * dir_sign) * u
                    if _within_drift(orig_pt, cand, cfg.gap_tol_m + cfg.offset_tol_m):
                        before = list(w.centerline.start_point if end_idx == 0 else w.centerline.end_point)
                        z = before[2]
                        after = [float(cand[0]), float(cand[1]), float(z)]
                        if not cfg.dry_run:
                            if end_idx == 0:
                                w.centerline.start_point = after
                            else:
                                w.centerline.end_point = after
                            changed = True
                        issues.append(ValidationIssue([w.id, col.id], "wall_to_column_gap", round(gap, 4), "fixed" if not cfg.dry_run else "flagged", before, after))
    return changed


def _validate_straight_walls(
    walls: List[Wall],
    orig_walls: Dict[str, Tuple[np.ndarray, np.ndarray]],
    cfg: ValidationConfig,
    issues: List[ValidationIssue],
) -> bool:
    changed = False
    cos_tol = math.cos(math.radians(cfg.angle_tol_deg))

    for i in range(len(walls)):
        w1 = walls[i]
        p1_s, p1_e, u1, l1 = _wall_vec(w1)
        if l1 < 1e-4:
            continue
        n1 = np.array([-u1[1], u1[0]])

        for j in range(i + 1, len(walls)):
            w2 = walls[j]
            if w1.base_level_id != w2.base_level_id:
                continue
            p2_s, p2_e, u2, l2 = _wall_vec(w2)
            if l2 < 1e-4 or abs(float(np.dot(u1, u2))) < cos_tol:
                continue

            # Reference is the longer wall
            ref, mov = (w1, w2) if l1 >= l2 else (w2, w1)
            rs, re, ru, rl = _wall_vec(ref)
            rn = np.array([-ru[1], ru[0]])
            ms, me, _, _ = _wall_vec(mov)

            # Project moving wall onto reference local frame
            ua = float(np.dot(ms - rs, ru))
            ub = float(np.dot(me - rs, ru))
            va = float(np.dot(ms - rs, rn))
            vb = float(np.dot(me - rs, rn))
            v_mid = 0.5 * (va + vb)

            # Check end gap
            gap_right = min(ua, ub) - rl
            gap_left = -max(ua, ub)
            gap = max(gap_right, gap_left)

            # Preserve door/window/intentional gaps (> GAP_TOL)
            if gap > cfg.gap_tol_m or gap < -cfg.gap_tol_m:
                continue

            # Flush-face handling when thicknesses differ
            target_v = 0.0
            if abs(ref.thickness - mov.thickness) > 1e-3:
                dt = 0.5 * (ref.thickness - mov.thickness)
                if abs(v_mid - dt) <= cfg.offset_tol_m:
                    target_v = dt
                elif abs(v_mid + dt) <= cfg.offset_tol_m:
                    target_v = -dt

            sideways_err = abs(v_mid - target_v)
            if sideways_err > cfg.offset_tol_m:
                continue
            if sideways_err < 1e-5 and abs(gap) < 1e-5:
                continue

            # Align moving wall to target_v and close gap
            orig_ms, orig_me = orig_walls[mov.id]
            new_ua, new_ub = ua, ub
            if 0.0 < gap_right <= cfg.gap_tol_m:
                if ua < ub:
                    new_ua = rl
                else:
                    new_ub = rl
            elif 0.0 < gap_left <= cfg.gap_tol_m:
                if ua > ub:
                    new_ua = 0.0
                else:
                    new_ub = 0.0

            cand_ms = rs + new_ua * ru + target_v * rn
            cand_me = rs + new_ub * ru + target_v * rn
            max_drift = cfg.gap_tol_m + cfg.offset_tol_m
            if _within_drift(orig_ms, cand_ms, max_drift) and _within_drift(orig_me, cand_me, max_drift):
                before = {"start": list(mov.centerline.start_point), "end": list(mov.centerline.end_point)}
                z = mov.centerline.start_point[2]
                after = {
                    "start": [float(cand_ms[0]), float(cand_ms[1]), float(z)],
                    "end": [float(cand_me[0]), float(cand_me[1]), float(z)],
                }
                if not cfg.dry_run:
                    mov.centerline.start_point = after["start"]
                    mov.centerline.end_point = after["end"]
                    changed = True
                issues.append(ValidationIssue([ref.id, mov.id], "collinear_align", round(max(sideways_err, abs(gap)), 4), "fixed" if not cfg.dry_run else "flagged", before, after))

    return changed


def _validate_corners_and_junctions(
    walls: List[Wall],
    orig_walls: Dict[str, Tuple[np.ndarray, np.ndarray]],
    cfg: ValidationConfig,
    issues: List[ValidationIssue],
) -> bool:
    changed = False
    cos_tol = math.cos(math.radians(cfg.angle_tol_deg))

    for i in range(len(walls)):
        w1 = walls[i]
        p1_s, p1_e, u1, l1 = _wall_vec(w1)
        if l1 < 1e-4:
            continue
        orig1_s, orig1_e = orig_walls[w1.id]

        for j in range(i + 1, len(walls)):
            w2 = walls[j]
            if w1.base_level_id != w2.base_level_id:
                continue
            p2_s, p2_e, u2, l2 = _wall_vec(w2)
            if l2 < 1e-4 or abs(float(np.dot(u1, u2))) >= cos_tol:
                continue

            inter = line_intersection_2d(p1_s, p1_e, p2_s, p2_e, extend=True)
            if inter is None:
                continue
            orig2_s, orig2_e = orig_walls[w2.id]

            t1 = float(np.dot(inter - p1_s, p1_e - p1_s) / np.dot(p1_e - p1_s, p1_e - p1_s))
            t2 = float(np.dot(inter - p2_s, p2_e - p2_s) / np.dot(p2_e - p2_s, p2_e - p2_s))
            d1_s = float(np.linalg.norm(inter - p1_s))
            d1_e = float(np.linalg.norm(inter - p1_e))
            d2_s = float(np.linalg.norm(inter - p2_s))
            d2_e = float(np.linalg.norm(inter - p2_e))

            tol1 = cfg.gap_tol_m + 0.5 * w2.thickness
            tol2 = cfg.gap_tol_m + 0.5 * w1.thickness

            # L-corner: both walls have an end near inter
            e1_idx = 0 if d1_s <= d1_e else 1
            e2_idx = 0 if d2_s <= d2_e else 1
            d1_min = min(d1_s, d1_e)
            d2_min = min(d2_s, d2_e)

            if 1e-4 < d1_min <= tol1 and 1e-4 < d2_min <= tol2:
                o1 = orig1_s if e1_idx == 0 else orig1_e
                o2 = orig2_s if e2_idx == 0 else orig2_e
                if _within_drift(o1, inter, tol1) and _within_drift(o2, inter, tol2):
                    if not cfg.dry_run:
                        z1 = w1.centerline.start_point[2]
                        z2 = w2.centerline.start_point[2]
                        pt1 = [float(inter[0]), float(inter[1]), float(z1)]
                        pt2 = [float(inter[0]), float(inter[1]), float(z2)]
                        if e1_idx == 0: w1.centerline.start_point = pt1
                        else: w1.centerline.end_point = pt1
                        if e2_idx == 0: w2.centerline.start_point = pt2
                        else: w2.centerline.end_point = pt2
                        changed = True
                    issues.append(ValidationIssue([w1.id, w2.id], "l_corner", round(max(d1_min, d2_min), 4), "fixed" if not cfg.dry_run else "flagged"))
                    continue

            # T-junction: one wall end near inter, other wall spans across inter
            if 1e-4 < d1_min <= tol1 and 0.0 <= t2 <= 1.0:
                o1 = orig1_s if e1_idx == 0 else orig1_e
                if _within_drift(o1, inter, tol1):
                    if not cfg.dry_run:
                        z1 = w1.centerline.start_point[2]
                        pt1 = [float(inter[0]), float(inter[1]), float(z1)]
                        if e1_idx == 0: w1.centerline.start_point = pt1
                        else: w1.centerline.end_point = pt1
                        changed = True
                    issues.append(ValidationIssue([w1.id, w2.id], "t_junction", round(d1_min, 4), "fixed" if not cfg.dry_run else "flagged"))
            elif 1e-4 < d2_min <= tol2 and 0.0 <= t1 <= 1.0:
                o2 = orig2_s if e2_idx == 0 else orig2_e
                if _within_drift(o2, inter, tol2):
                    if not cfg.dry_run:
                        z2 = w2.centerline.start_point[2]
                        pt2 = [float(inter[0]), float(inter[1]), float(z2)]
                        if e2_idx == 0: w2.centerline.start_point = pt2
                        else: w2.centerline.end_point = pt2
                        changed = True
                    issues.append(ValidationIssue([w2.id, w1.id], "t_junction", round(d2_min, 4), "fixed" if not cfg.dry_run else "flagged"))
            elif 0.05 <= t1 <= 0.95 and 0.05 <= t2 <= 0.95:
                issues.append(ValidationIssue([w1.id, w2.id], "x_crossing", 0.0, "flagged"))

    return changed


def _validate_openings(
    walls: List[Wall],
    orig_opening_world: Dict[Tuple[str, str], np.ndarray],
    cfg: ValidationConfig,
    issues: List[ValidationIssue],
) -> None:
    for w in walls:
        p0, p1, u, l = _wall_vec(w)
        if l < 1e-4:
            continue
        for op in w.openings:
            key = (w.id, op.id)
            if key in orig_opening_world:
                world_pt = orig_opening_world[key]
                new_off = float(np.dot(world_pt - p0, u))
                if abs(new_off - op.offset_from_start) > 1e-4:
                    before = op.offset_from_start
                    if not cfg.dry_run:
                        op.offset_from_start = round(new_off, 4)
                    issues.append(ValidationIssue([w.id, op.id], "opening_rehosted", round(abs(new_off - before), 4), "fixed" if not cfg.dry_run else "flagged", before, new_off))
            if op.offset_from_start < 0.0 or (op.offset_from_start + op.width) > l:
                issues.append(ValidationIssue([w.id, op.id], "opening_out_of_bounds", round(op.offset_from_start, 4), "flagged"))


def _validate_beams(
    beams: List[Beam],
    walls: List[Wall],
    cols: List[Column],
    cfg: ValidationConfig,
    issues: List[ValidationIssue],
) -> None:
    for bm in beams:
        for end_idx, pt_list in ((0, bm.start_point), (1, bm.end_point)):
            pt = np.array(pt_list[:2], dtype=float)
            supported = False
            for col in cols:
                if col.base_level_id != bm.level_id:
                    continue
                if float(np.linalg.norm(pt - np.array(col.location[:2]))) <= 0.40:
                    supported = True
                    break
            if not supported:
                for w in walls:
                    if w.base_level_id != bm.level_id:
                        continue
                    p0, p1, _, l = _wall_vec(w)
                    if l < 1e-4:
                        continue
                    t = max(0.0, min(1.0, float(np.dot(pt - p0, p1 - p0) / np.dot(p1 - p0, p1 - p0))))
                    if float(np.linalg.norm(pt - (p0 + t * (p1 - p0)))) <= w.thickness * 0.5 + cfg.gap_tol_m + 0.10:
                        supported = True
                        break
            if not supported:
                issues.append(ValidationIssue([bm.id], f"unsupported_beam_end_{end_idx}", 1.0, "flagged"))


STANDARD_WALL_THICKNESSES_M = (0.10, 0.12, 0.15, 0.20, 0.24, 0.25, 0.30, 0.36, 0.40)


def round_wall_thickness(thickness_m: float, snap_tol_m: float = 0.010) -> float:
    """Rounds wall thickness to nearest standard architectural thickness within snap_tol_m, else nearest 10mm."""
    for std_t in STANDARD_WALL_THICKNESSES_M:
        if abs(thickness_m - std_t) <= snap_tol_m:
            return std_t
    return round(thickness_m, 2)


def verify_corners_against_points(
    walls: List[Wall],
    points: np.ndarray,
    search_radius_m: float = 0.30,
) -> List[ValidationIssue]:
    """Checks whether wall corner/junction endpoints have supporting scan points nearby."""
    issues: List[ValidationIssue] = []
    if len(points) == 0:
        return issues
    pts_xy = points[:, :2]
    for w in walls:
        for end_name, pt in (("start", w.centerline.start_point), ("end", w.centerline.end_point)):
            z_ok = (points[:, 2] >= pt[2] + 0.15) & (points[:, 2] <= pt[2] + w.unconnected_height - 0.15)
            sub_xy = pts_xy[z_ok]
            if len(sub_xy) == 0:
                continue
            d_min = float(np.min(np.linalg.norm(sub_xy - np.array(pt[:2]), axis=1)))
            if d_min > search_radius_m:
                issues.append(ValidationIssue([w.id], f"unsupported_corner_{end_name}", round(d_min, 4), "flagged"))
    return issues


def validate_and_correct_model(
    model: ScanToBimModel,
    config: Optional[ValidationConfig] = None,
) -> Tuple[ScanToBimModel, List[ValidationIssue]]:
    """Validates and auto-corrects model geometry in order: columns, straight walls, corners, junctions, openings, beams."""
    cfg = config or ValidationConfig()
    out_model = copy.deepcopy(model)
    issues: List[ValidationIssue] = []

    orig_walls: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        w.id: (np.array(w.centerline.start_point[:2], dtype=float), np.array(w.centerline.end_point[:2], dtype=float))
        for w in out_model.walls
    }
    orig_opening_world: Dict[Tuple[str, str], np.ndarray] = {}
    for w in out_model.walls:
        p0, _, u, _ = _wall_vec(w)
        for op in w.openings:
            orig_opening_world[(w.id, op.id)] = p0 + op.offset_from_start * u

    # 0. Remove parallel walls whose bodies overlap (within sum of half-thicknesses + 50mm)
    if not cfg.dry_run and len(out_model.walls) > 1:
        ordered = sorted(
            out_model.walls,
            key=lambda w: (w.provenance.thickness_measured, w.provenance.confidence),
            reverse=True,
        )
        deduped: List[Wall] = []
        for w in ordered:
            p1_s, p1_e, u1, l1 = _wall_vec(w)
            if l1 < 1e-4:
                continue
            n1 = np.array([-u1[1], u1[0]])
            is_dup = False
            for kw in deduped:
                if kw.base_level_id != w.base_level_id:
                    continue
                p2_s, p2_e, u2, l2 = _wall_vec(kw)
                if l2 < 1e-4 or abs(float(np.dot(u1, u2))) < 0.98:
                    continue
                perp = abs(float(np.dot(p2_s - p1_s, n1)))
                max_p = 0.5 * (w.thickness + kw.thickness) + 0.05
                if perp > max_p:
                    continue
                ua = float(np.dot(p2_s - p1_s, u1))
                ub = float(np.dot(p2_e - p1_s, u1))
                ov = min(l1, max(ua, ub)) - max(0.0, min(ua, ub))
                if ov >= 0.4 * min(l1, l2):
                    is_dup = True
                    issues.append(ValidationIssue([kw.id, w.id], "overlapping_wall_removed", round(perp, 4), "fixed"))
                    break
            if not is_dup:
                deduped.append(w)
        out_model.walls = deduped

    for _ in range(cfg.max_passes):
        c1 = _validate_columns(out_model.columns, out_model.walls, orig_walls, cfg, issues)
        c2 = _validate_straight_walls(out_model.walls, orig_walls, cfg, issues)
        c3 = _validate_corners_and_junctions(out_model.walls, orig_walls, cfg, issues)
        if not (c1 or c2 or c3) or cfg.dry_run:
            break

    _validate_openings(out_model.walls, orig_opening_world, cfg, issues)
    _validate_beams(out_model.beams, out_model.walls, out_model.columns, cfg, issues)

    if not cfg.dry_run:
        for w in out_model.walls:
            old_t = w.thickness
            new_t = round_wall_thickness(old_t)
            if abs(new_t - old_t) > 1e-4:
                w.thickness = new_t
                issues.append(ValidationIssue([w.id], "thickness_rounded", round(abs(new_t - old_t), 4), "fixed", old_t, new_t))

    return out_model, issues
