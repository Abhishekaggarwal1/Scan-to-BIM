"""Phase 1 wall detection: vertical-surface height-coverage mask, dominant-direction line extraction, and angled-wall reporting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.signal import find_peaks

from scan_to_bim.bim.models import Level, Wall, Centerline, WallProvenance, Opening
from scan_to_bim.e57.coordinates import orient_normals_towards_positions


@dataclass
class Phase1Result:
    walls: List[Wall]
    angled_walls: List[Wall]
    dominant_angles_deg: List[float]
    mask_cells_total: int
    mask_cells_kept: int
    opening_candidates: int
    paired_walls: List[Wall] = None  # type: ignore
    single_face_walls: List[Wall] = None  # type: ignore
    review_stubs: List[Wall] = None  # type: ignore
    flagged_gaps: int = 0


def extract_walls_phase1(
    points: np.ndarray,
    levels: List[Level],
    coverage_ratio: float = 0.60,
    cell_size: float = 0.20,
    min_wall_length: float = 1.0,
    min_points_per_wall: int = 40,
    gap_split_m: float = 0.30,
    mask_output_path: Optional[str | Path] = None,
    scanner_positions: Optional[np.ndarray] = None,
    scan_ids: Optional[np.ndarray] = None,
) -> Phase1Result:
    """Extracts walls from each storey using normal-filtered height coverage and gap splitting."""
    if (scanner_positions is None) != (scan_ids is None):
        raise ValueError("Scanner positions and scan IDs must be provided together.")
    if scanner_positions is not None and (
        scanner_positions.shape != points.shape or scan_ids.shape != (len(points),)
    ):
        raise ValueError("Scanner positions and scan IDs must align with the input points.")
    if len(points) < min_points_per_wall or not levels:
        return Phase1Result([], [], [], 0, 0, 0)

    storeys = list(zip(levels[:-1], levels[1:])) if len(levels) > 1 else [(levels[0], None)]
    walls: List[Wall] = []
    angled_walls: List[Wall] = []
    dominant_angles: List[float] = []
    mask_cells_total = 0
    mask_cells_kept = 0
    opening_candidates = 0
    wall_counter = 1
    angled_counter = 1

    for base_level, top_level in storeys:
        story_mask_path = mask_output_path
        if mask_output_path is not None and len(storeys) > 1:
            mask_path = Path(mask_output_path)
            story_mask_path = mask_path.with_name(
                f"{mask_path.stem}_{base_level.id}{mask_path.suffix}"
            )
        result = _extract_walls_phase1_single_storey(
            points,
            base_level,
            top_level,
            coverage_ratio=coverage_ratio,
            cell_size=cell_size,
            min_wall_length=min_wall_length,
            min_points_per_wall=min_points_per_wall,
            gap_split_m=gap_split_m,
            mask_output_path=story_mask_path,
            scanner_positions=scanner_positions,
            scan_ids=scan_ids,
        )
        for wall in result.walls:
            wall.id = f"wall-{wall_counter:03d}"
            wall_counter += 1
        for wall in result.angled_walls:
            wall.id = f"angled-{angled_counter:03d}"
            angled_counter += 1
        walls.extend(result.walls)
        angled_walls.extend(result.angled_walls)
        for angle in result.dominant_angles_deg:
            if angle not in dominant_angles:
                dominant_angles.append(angle)
        mask_cells_total += result.mask_cells_total
        mask_cells_kept += result.mask_cells_kept
        opening_candidates += result.opening_candidates

    return Phase1Result(
        walls=walls,
        angled_walls=angled_walls,
        dominant_angles_deg=dominant_angles,
        mask_cells_total=mask_cells_total,
        mask_cells_kept=mask_cells_kept,
        opening_candidates=opening_candidates,
    )


def _extract_walls_phase1_single_storey(
    points: np.ndarray,
    base_level: Level,
    top_level: Optional[Level],
    coverage_ratio: float,
    cell_size: float,
    min_wall_length: float,
    min_points_per_wall: int,
    gap_split_m: float,
    mask_output_path: Optional[str | Path],
    scanner_positions: Optional[np.ndarray] = None,
    scan_ids: Optional[np.ndarray] = None,
) -> Phase1Result:
    """Extracts walls from one storey."""
    if len(points) < min_points_per_wall:
        return Phase1Result([], [], [], 0, 0, 0)

    base_z = base_level.elevation
    top_z = top_level.elevation if top_level is not None else (base_z + 3.0)
    story_height = max(top_z - base_z, 1.0)

    z_mask = (points[:, 2] >= base_z + 0.15) & (points[:, 2] <= top_z - 0.15)
    pts = points[z_mask]
    story_scanner_positions = (
        scanner_positions[z_mask] if scanner_positions is not None else None
    )
    story_scan_ids = scan_ids[z_mask] if scan_ids is not None else None
    if len(pts) < min_points_per_wall:
        return Phase1Result([], [], [], 0, 0, 0)

    # 1. Estimate normals and keep vertical surfaces
    import open3d as o3d
    normals = np.zeros_like(pts)
    if story_scanner_positions is not None and story_scan_ids is not None:
        for scan_id in np.unique(story_scan_ids):
            scan_mask = story_scan_ids == scan_id
            scan_points = pts[scan_mask]
            if len(scan_points) < 3:
                continue
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(scan_points)
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.20, max_nn=20)
            )
            scan_normals = orient_normals_towards_positions(
                scan_points,
                np.asarray(pcd.normals),
                story_scanner_positions[scan_mask],
            )
            normals[scan_mask] = scan_normals
    else:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.20, max_nn=20))
        normals = np.asarray(pcd.normals)
    vert_mask = (np.abs(normals[:, 2]) <= 0.35) & (np.linalg.norm(normals, axis=1) > 0.5)
    pts = pts[vert_mask]
    normals = normals[vert_mask]
    if len(pts) < min_points_per_wall:
        return Phase1Result([], [], [], 0, 0, 0)

    # 2. 2D height-coverage mask
    xy = pts[:, :2]
    x_min, y_min = np.min(xy, axis=0)
    ix = np.floor((xy[:, 0] - x_min) / cell_size).astype(np.int64)
    iy = np.floor((xy[:, 1] - y_min) / cell_size).astype(np.int64)
    keys = ix * 1_000_003 + iy
    order = np.argsort(keys)
    keys_sorted = keys[order]
    z_sorted = pts[order, 2]

    _, start_idx, counts = np.unique(keys_sorted, return_index=True, return_counts=True)
    min_span = coverage_ratio * story_height
    keep = np.zeros(len(pts), dtype=bool)
    kept_cells: List[Tuple[int, int]] = []
    for s, c in zip(start_idx, counts):
        if c < 2:
            continue
        z_slice = z_sorted[s : s + c]
        if float(np.max(z_slice) - np.min(z_slice)) >= min_span:
            keep[order[s : s + c]] = True
            idx0 = order[s]
            kept_cells.append((int(ix[idx0]), int(iy[idx0])))

    if mask_output_path is not None:
        _save_mask_png(ix, iy, kept_cells, mask_output_path)

    pts_kept = pts[keep]
    normals_kept = normals[keep]
    if len(pts_kept) < min_points_per_wall:
        return Phase1Result([], [], [], len(start_idx), len(kept_cells), 0)

    # 3. Dominant wall directions from point normals
    norm_angles = np.mod(np.degrees(np.arctan2(normals_kept[:, 1], normals_kept[:, 0])), 180.0)
    hist, edges = np.histogram(norm_angles, bins=180, range=(0.0, 180.0))
    peaks, _ = find_peaks(np.pad(hist, 1), distance=15, prominence=max(10, int(0.05 * np.max(hist))))
    peaks = peaks - 1
    peaks = peaks[(peaks >= 0) & (peaks < 180)]
    if len(peaks) == 0:
        dom_norm_angles = [0.0, 90.0]
    else:
        # Take top 4 dominant normal angles
        top_peaks = sorted(peaks, key=lambda p: hist[p], reverse=True)[:4]
        dom_norm_angles = [float((edges[p] + edges[p + 1]) * 0.5) for p in top_peaks]

    # 4. Detect line segments along dominant directions, splitting at gaps > gap_split_m
    walls: List[Wall] = []
    used = np.zeros(len(pts_kept), dtype=bool)
    wall_idx = 1
    opening_candidates = 0

    for n_deg in dom_norm_angles:
        n_rad = math.radians(n_deg)
        n_vec = np.array([math.cos(n_rad), math.sin(n_rad)])
        u_vec = np.array([-n_vec[1], n_vec[0]])

        avail_idx = np.where(~used)[0]
        if len(avail_idx) < min_points_per_wall:
            break

        # Points whose normal is within 12 deg of this dominant normal
        ang_diff = np.abs(norm_angles[avail_idx] - n_deg)
        ang_diff = np.minimum(ang_diff, 180.0 - ang_diff)
        dir_idx = avail_idx[ang_diff <= 12.0]
        if len(dir_idx) < min_points_per_wall:
            continue

        d_vals = pts_kept[dir_idx, :2] @ n_vec
        d_min, d_max = float(np.min(d_vals)), float(np.max(d_vals))
        d_bins = np.arange(d_min, d_max + 0.12, 0.12)
        d_hist, d_edges = np.histogram(d_vals, bins=d_bins)
        d_peaks, _ = find_peaks(np.pad(d_hist, 1), distance=2, height=min_points_per_wall)
        d_peaks = d_peaks - 1
        d_peaks = d_peaks[(d_peaks >= 0) & (d_peaks < len(d_hist))]

        for dp in d_peaks:
            d_center = 0.5 * (d_edges[dp] + d_edges[dp + 1])
            band_mask = np.abs(d_vals - d_center) <= 0.12
            band_idx = dir_idx[band_mask]
            if len(band_idx) < min_points_per_wall:
                continue

            u_vals = pts_kept[band_idx, :2] @ u_vec
            u_order = np.argsort(u_vals)
            u_sorted = u_vals[u_order]
            idx_sorted = band_idx[u_order]

            gaps = np.diff(u_sorted)
            split_pos = np.where(gaps > gap_split_m)[0]
            # Count door-sized gaps as opening candidates
            for g in gaps[gaps > gap_split_m]:
                if 0.70 <= g <= 2.20:
                    opening_candidates += 1

            segments = np.split(idx_sorted, split_pos + 1)
            for seg in segments:
                if len(seg) < min_points_per_wall:
                    continue
                seg_xy = pts_kept[seg, :2]
                seg_center = np.mean(seg_xy, axis=0)
                centered_seg = seg_xy - seg_center
                _, seg_eigvecs = np.linalg.eigh(centered_seg.T @ centered_seg)
                seg_u_vec = seg_eigvecs[:, 1]
                if float(np.dot(seg_u_vec, u_vec)) < 0.0:
                    seg_u_vec = -seg_u_vec
                seg_n_vec = np.array([-seg_u_vec[1], seg_u_vec[0]])
                seg_u = centered_seg @ seg_u_vec
                seg_len = float(np.max(seg_u) - np.min(seg_u))
                if seg_len < min_wall_length:
                    continue

                p_start_2d = seg_center + float(np.min(seg_u)) * seg_u_vec
                p_end_2d = seg_center + float(np.max(seg_u)) * seg_u_vec
                rmse = float(np.sqrt(np.mean((centered_seg @ seg_n_vec) ** 2)))
                conf = round(max(0.10, min(0.99, 0.95 * min(1.0, len(seg) / 100.0) * math.exp(-rmse / 0.05))), 3)

                walls.append(
                    Wall(
                        id=f"wall-{wall_idx:03d}",
                        category="ArchitecturalWall",
                        base_level_id=base_level.id,
                        top_level_id=top_level.id if top_level else None,
                        unconnected_height=round(float(story_height), 4),
                        thickness=0.20,
                        centerline=Centerline(
                            start_point=[float(p_start_2d[0]), float(p_start_2d[1]), float(base_z)],
                            end_point=[float(p_end_2d[0]), float(p_end_2d[1]), float(base_z)],
                        ),
                        provenance=WallProvenance(
                            thickness_measured=False,
                            sample_points_count=len(seg),
                            point_to_surface_deviation_rmse=round(rmse, 4),
                            confidence=conf,
                        ),
                    )
                )
                used[seg] = True
                wall_idx += 1

    # 5. Detect non-dominant (angled) walls separately only when continuously supported
    angled_walls: List[Wall] = []
    rem_idx = np.where(~used)[0]
    if len(rem_idx) >= min_points_per_wall:
        rem_xy = pts_kept[rem_idx, :2]
        for _ in range(15):
            if len(rem_xy) < min_points_per_wall:
                break
            # Quick 2-point RANSAC on remaining points
            best_inliers = np.array([], dtype=int)
            best_p, best_u = None, None
            for _ in range(80):
                c = np.random.choice(len(rem_xy), 2, replace=False)
                v = rem_xy[c[1]] - rem_xy[c[0]]
                vl = float(np.linalg.norm(v))
                if vl < 0.5:
                    continue
                vu = v / vl
                diff = rem_xy - rem_xy[c[0]]
                dist = np.abs(diff[:, 0] * vu[1] - diff[:, 1] * vu[0])
                inl = np.where(dist <= 0.08)[0]
                if len(inl) > len(best_inliers):
                    best_inliers = inl
                    best_p, best_u = rem_xy[c[0]], vu
            if len(best_inliers) < min_points_per_wall or best_u is None:
                break
            u_proj = (rem_xy[best_inliers] - best_p) @ best_u
            u_sorted = np.sort(u_proj)
            seg_len = float(u_sorted[-1] - u_sorted[0])
            max_gap = float(np.max(np.diff(u_sorted))) if len(u_sorted) > 1 else 0.0
            if seg_len >= min_wall_length and max_gap <= gap_split_m:
                p_s = best_p + float(u_sorted[0]) * best_u
                p_e = best_p + float(u_sorted[-1]) * best_u
                angled_walls.append(
                    Wall(
                        id=f"angled-{len(angled_walls) + 1:03d}",
                        category="ArchitecturalWall",
                        base_level_id=base_level.id,
                        top_level_id=top_level.id if top_level else None,
                        unconnected_height=round(float(story_height), 4),
                        thickness=0.20,
                        centerline=Centerline(
                            start_point=[float(p_s[0]), float(p_s[1]), float(base_z)],
                            end_point=[float(p_e[0]), float(p_e[1]), float(base_z)],
                        ),
                    )
                )
            keep_rem = np.ones(len(rem_xy), dtype=bool)
            keep_rem[best_inliers] = False
            rem_xy = rem_xy[keep_rem]

    return Phase1Result(
        walls=walls,
        angled_walls=angled_walls,
        dominant_angles_deg=[round(a, 1) for a in dom_norm_angles],
        mask_cells_total=len(start_idx),
        mask_cells_kept=len(kept_cells),
        opening_candidates=opening_candidates,
    )


def _save_mask_png(
    ix: np.ndarray,
    iy: np.ndarray,
    kept_cells: List[Tuple[int, int]],
    output_path: str | Path,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = int(np.max(ix)) + 1
    h = int(np.max(iy)) + 1
    img = Image.new("RGB", (w, h), (15, 17, 20))
    for x, y in zip(ix, iy):
        img.putpixel((int(x), h - 1 - int(y)), (65, 70, 80))
    for x, y in kept_cells:
        img.putpixel((x, h - 1 - y), (60, 220, 120))
    img.save(out)
    return out


def refine_walls_phase1b(
    res: Phase1Result,
    points: np.ndarray,
    levels: List[Level],
    max_snap_dist: float = 0.25,
    min_stub_len: float = 0.40,
    remove_overlaps: bool = True,
    snap_junctions_after_refine: bool = True,
) -> Phase1Result:
    """Refines Phase 1 walls: merges collinear pieces across door/window gaps, pairs faces, snaps L/T junctions, and filters stubs."""
    from scan_to_bim.geometry.intersections import snap_wall_intersections

    default_base_z = levels[0].elevation if levels else 0.0
    level_elevations = {level.id: level.elevation for level in levels}
    walls = list(res.walls)

    # 1. Group collinear walls and merge across door/window gaps
    merged: List[Wall] = []
    used = [False] * len(walls)
    flagged_gaps = 0
    total_openings = 0

    for i, w1 in enumerate(walls):
        if used[i]:
            continue
        used[i] = True
        base_z = level_elevations.get(w1.base_level_id, default_base_z)
        p1_s = np.array(w1.centerline.start_point[:2])
        p1_e = np.array(w1.centerline.end_point[:2])
        v1 = p1_e - p1_s
        l1 = float(np.linalg.norm(v1))
        if l1 < 1e-4:
            continue
        u = v1 / l1
        n = np.array([-u[1], u[0]])

        group = [(0.0, l1, w1)]
        for j in range(i + 1, len(walls)):
            if used[j]:
                continue
            w2 = walls[j]
            if w2.base_level_id != w1.base_level_id:
                continue
            p2_s = np.array(w2.centerline.start_point[:2])
            p2_e = np.array(w2.centerline.end_point[:2])
            v2 = p2_e - p2_s
            l2 = float(np.linalg.norm(v2))
            if l2 < 1e-4:
                continue
            if abs(float(np.dot(u, v2 / l2))) < 0.995:
                continue
            perp = abs(float(np.dot(p2_s - p1_s, n)))
            if perp <= 0.12:
                used[j] = True
                ua = float(np.dot(p2_s - p1_s, u))
                ub = float(np.dot(p2_e - p1_s, u))
                group.append((min(ua, ub), max(ua, ub), w2))

        group.sort(key=lambda x: x[0])
        cur_s, cur_e, cur_w = group[0]
        cur_openings: List[Opening] = []
        cur_pts = cur_w.provenance.sample_points_count

        for nxt_s, nxt_e, nxt_w in group[1:]:
            gap = nxt_s - cur_e
            if gap <= 0.30:
                cur_e = max(cur_e, nxt_e)
                cur_pts += nxt_w.provenance.sample_points_count
            elif 0.60 <= gap <= 2.40:
                # Check points in gap above (lintel) and below (sill)
                rel = points[:, :2] - p1_s
                pu = rel @ u
                pn = np.abs(rel @ n)
                in_gap = (pu >= cur_e) & (pu <= nxt_s) & (pn <= 0.20)
                gap_z = points[in_gap, 2] - base_z
                lintel_pts = int(np.sum(gap_z >= 1.90))
                sill_pts = int(np.sum((gap_z >= 0.15) & (gap_z <= 0.80)))
                if lintel_pts >= 5:
                    below_pts = gap_z[gap_z <= 1.20]
                    above_pts = gap_z[gap_z >= 1.50]
                    sill_h = float(np.max(below_pts)) if len(below_pts) >= 3 else 0.0
                    if sill_h <= 0.15:
                        sill_h = 0.0
                    head_h = float(np.min(above_pts)) if len(above_pts) > 0 else 2.10
                    op_h = max(0.30, head_h - sill_h)
                    if sill_h == 0.0 and op_h >= 1.50:
                        cat = "Door"
                    elif sill_h >= 0.40 and op_h >= 0.40 and lintel_pts >= 8:
                        cat = "Window"
                    else:
                        cat = "unknown"
                    if cat != "unknown":
                        cur_openings.append(
                            Opening(
                                id=f"op-{len(cur_openings) + 1:02d}",
                                category=cat,
                                offset_from_start=round(float(cur_e - cur_s), 3),
                                sill_height=round(sill_h, 3),
                                width=round(float(gap), 3),
                                height=round(op_h, 3),
                                confidence=round(min(0.95, 0.60 + 0.02 * lintel_pts), 3),
                            )
                        )
                        total_openings += 1
                    cur_e = max(cur_e, nxt_e)
                    cur_pts += nxt_w.provenance.sample_points_count
                else:
                    flagged_gaps += 1
                    merged.append(_make_wall(cur_w, p1_s + cur_s * u, p1_s + cur_e * u, base_z, cur_pts, cur_openings))
                    cur_s, cur_e, cur_w = nxt_s, nxt_e, nxt_w
                    cur_openings = []
                    cur_pts = nxt_w.provenance.sample_points_count
            else:
                flagged_gaps += 1
                merged.append(_make_wall(cur_w, p1_s + cur_s * u, p1_s + cur_e * u, base_z, cur_pts, cur_openings))
                cur_s, cur_e, cur_w = nxt_s, nxt_e, nxt_w
                cur_openings = []
                cur_pts = nxt_w.provenance.sample_points_count

        merged.append(_make_wall(cur_w, p1_s + cur_s * u, p1_s + cur_e * u, base_z, cur_pts, cur_openings))

    # 2. Pair opposing faces into one centerline with measured thickness
    paired: List[Wall] = []
    single_face: List[Wall] = []
    p_used = [False] * len(merged)

    for i, w1 in enumerate(merged):
        if p_used[i]:
            continue
        p1_s = np.array(w1.centerline.start_point[:2])
        p1_e = np.array(w1.centerline.end_point[:2])
        v1 = p1_e - p1_s
        l1 = float(np.linalg.norm(v1))
        u = v1 / l1
        n = np.array([-u[1], u[0]])

        best_j, best_ov, best_gap, best_ua, best_ub = -1, -1.0, 0.20, 0.0, l1
        for j in range(i + 1, len(merged)):
            if p_used[j]:
                continue
            w2 = merged[j]
            if w2.base_level_id != w1.base_level_id:
                continue
            p2_s = np.array(w2.centerline.start_point[:2])
            p2_e = np.array(w2.centerline.end_point[:2])
            v2 = p2_e - p2_s
            l2 = float(np.linalg.norm(v2))
            if abs(float(np.dot(u, v2 / l2))) < 0.99:
                continue
            gap = abs(float(np.dot(p2_s - p1_s, n)))
            if not (0.08 <= gap <= 0.45):
                continue
            ua = float(np.dot(p2_s - p1_s, u))
            ub = float(np.dot(p2_e - p1_s, u))
            u_min2, u_max2 = min(ua, ub), max(ua, ub)
            ov = min(l1, u_max2) - max(0.0, u_min2)
            if ov >= min(1.0, 0.5 * min(l1, l2)) and ov > best_ov:
                best_j, best_ov, best_gap, best_ua, best_ub = j, ov, gap, u_min2, u_max2

        p_used[i] = True
        if best_j != -1:
            p_used[best_j] = True
            w2 = merged[best_j]
            p2_s = np.array(w2.centerline.start_point[:2])
            offset_n = 0.5 * float(np.dot(p2_s - p1_s, n)) * n
            ns = p1_s + offset_n + min(0.0, best_ua) * u
            ne = p1_s + offset_n + max(l1, best_ub) * u
            pw = _make_wall(w1, ns, ne, base_z, w1.provenance.sample_points_count + w2.provenance.sample_points_count, w1.openings or w2.openings)
            pw.thickness = round(best_gap, 4)
            pw.provenance.thickness_measured = True
            paired.append(pw)
        else:
            w1.provenance.thickness_measured = False
            single_face.append(w1)

    # 3. Remove overlapping walls, infer single-face thickness, snap L/T junctions, and filter stubs
    deduped = paired + single_face
    if remove_overlaps:
        deduped = remove_overlapping_walls(deduped)
    _infer_single_face_thickness(deduped)
    all_dom = deduped
    if snap_junctions_after_refine:
        all_dom, _, _ = snap_l_and_t_junctions(deduped, max_dist=max_snap_dist)
    kept_paired: List[Wall] = []
    kept_single: List[Wall] = []
    stubs: List[Wall] = []
    for w in all_dom:
        length = float(np.linalg.norm(np.array(w.centerline.end_point[:2]) - np.array(w.centerline.start_point[:2])))
        if length < min_stub_len:
            stubs.append(w)
        elif w.provenance.thickness_measured:
            kept_paired.append(w)
        else:
            kept_single.append(w)

    return Phase1Result(
        walls=kept_paired + kept_single,
        angled_walls=res.angled_walls,
        dominant_angles_deg=res.dominant_angles_deg,
        mask_cells_total=res.mask_cells_total,
        mask_cells_kept=res.mask_cells_kept,
        opening_candidates=total_openings,
        paired_walls=kept_paired,
        single_face_walls=kept_single,
        review_stubs=stubs,
        flagged_gaps=flagged_gaps,
    )


def _make_wall(
    template: Wall,
    p_s: np.ndarray,
    p_e: np.ndarray,
    base_z: float,
    sample_count: int,
    openings: List[Opening],
) -> Wall:
    return Wall(
        id=template.id,
        category=template.category,
        base_level_id=template.base_level_id,
        top_level_id=template.top_level_id,
        unconnected_height=template.unconnected_height,
        thickness=template.thickness,
        centerline=Centerline(
            start_point=[float(p_s[0]), float(p_s[1]), float(base_z)],
            end_point=[float(p_e[0]), float(p_e[1]), float(base_z)],
        ),
        provenance=WallProvenance(
            thickness_measured=template.provenance.thickness_measured,
            sample_points_count=sample_count,
            point_to_surface_deviation_rmse=template.provenance.point_to_surface_deviation_rmse,
            confidence=template.provenance.confidence,
        ),
        openings=list(openings),
    )


def save_phase1b_overlay(
    points: np.ndarray,
    res: Phase1Result,
    output_png: str | Path,
    width_px: int = 1200,
    max_points: int = 150_000,
) -> Path:
    """Renders paired (blue), single-face (cyan), angled (magenta), and opening candidates (yellow)."""
    from PIL import ImageDraw

    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    pts = points[np.random.choice(len(points), max_points, replace=False)] if len(points) > max_points else points
    x_min, y_min = np.min(pts[:, :2], axis=0)
    x_max, y_max = np.max(pts[:, :2], axis=0)
    span_x = max(float(x_max - x_min), 1.0)
    span_y = max(float(y_max - y_min), 1.0)
    margin = 40
    scale = (width_px - 2 * margin) / span_x
    height_px = max(200, int(round(span_y * scale + 2 * margin)))

    def to_px(xy: Tuple[float, float]) -> Tuple[int, int]:
        return int(round(margin + (xy[0] - x_min) * scale)), int(round(height_px - margin - (xy[1] - y_min) * scale))

    img = Image.new("RGB", (width_px, height_px), (20, 22, 26))
    draw = ImageDraw.Draw(img)

    for x, y in zip((margin + (pts[:, 0] - x_min) * scale).astype(int), (height_px - margin - (pts[:, 1] - y_min) * scale).astype(int)):
        if 0 <= x < width_px and 0 <= y < height_px:
            img.putpixel((x, y), (85, 90, 100))

    for w in (res.single_face_walls or []):
        draw.line([to_px((w.centerline.start_point[0], w.centerline.start_point[1])), to_px((w.centerline.end_point[0], w.centerline.end_point[1]))], fill=(0, 220, 220), width=3)
    for w in (res.paired_walls or []):
        draw.line([to_px((w.centerline.start_point[0], w.centerline.start_point[1])), to_px((w.centerline.end_point[0], w.centerline.end_point[1]))], fill=(60, 150, 255), width=4)
    for w in res.angled_walls:
        draw.line([to_px((w.centerline.start_point[0], w.centerline.start_point[1])), to_px((w.centerline.end_point[0], w.centerline.end_point[1]))], fill=(230, 80, 230), width=3)
    for w in res.walls:
        p0 = np.array(w.centerline.start_point[:2])
        p1 = np.array(w.centerline.end_point[:2])
        v = p1 - p0
        vl = float(np.linalg.norm(v))
        if vl < 1e-4:
            continue
        u = v / vl
        for op in w.openings:
            oc = to_px(tuple(p0 + (op.offset_from_start + 0.5 * op.width) * u))
            draw.ellipse([oc[0] - 4, oc[1] - 4, oc[0] + 4, oc[1] + 4], fill=(255, 230, 40))

    img.save(out)
    return out


def remove_overlapping_walls(walls: List[Wall], max_perp_dist: float = 0.15) -> List[Wall]:
    """Removes overlapping duplicate wall pairs on the same level, keeping the higher-confidence/measured one."""
    ordered = sorted(walls, key=lambda w: (w.provenance.thickness_measured, w.provenance.confidence), reverse=True)
    kept: List[Wall] = []
    for w in ordered:
        p1_s = np.array(w.centerline.start_point[:2])
        p1_e = np.array(w.centerline.end_point[:2])
        v1 = p1_e - p1_s
        l1 = float(np.linalg.norm(v1))
        if l1 < 1e-4:
            continue
        u1 = v1 / l1
        n1 = np.array([-u1[1], u1[0]])
        is_dup = False
        for kw in kept:
            if kw.base_level_id != w.base_level_id:
                continue
            p2_s = np.array(kw.centerline.start_point[:2])
            p2_e = np.array(kw.centerline.end_point[:2])
            v2 = p2_e - p2_s
            l2 = float(np.linalg.norm(v2))
            if l2 < 1e-4 or abs(float(np.dot(u1, v2 / l2))) < 0.98:
                continue
            if abs(float(np.dot(p2_s - p1_s, n1))) > max_perp_dist:
                continue
            ua = float(np.dot(p2_s - p1_s, u1))
            ub = float(np.dot(p2_e - p1_s, u1))
            ov = min(l1, max(ua, ub)) - max(0.0, min(ua, ub))
            if ov >= 0.5 * min(l1, l2):
                is_dup = True
                break
        if not is_dup:
            kept.append(w)
    return kept


def _infer_single_face_thickness(walls: List[Wall]) -> None:
    """Infers thickness for single-face walls from connected collinear measured walls."""
    measured = [w for w in walls if w.provenance.thickness_measured]
    for w in walls:
        if w.provenance.thickness_measured:
            continue
        p1_s = np.array(w.centerline.start_point[:2])
        p1_e = np.array(w.centerline.end_point[:2])
        v1 = p1_e - p1_s
        l1 = float(np.linalg.norm(v1))
        if l1 < 1e-4:
            continue
        u1 = v1 / l1
        n1 = np.array([-u1[1], u1[0]])
        for mw in measured:
            if mw.base_level_id != w.base_level_id:
                continue
            p2_s = np.array(mw.centerline.start_point[:2])
            p2_e = np.array(mw.centerline.end_point[:2])
            v2 = p2_e - p2_s
            l2 = float(np.linalg.norm(v2))
            if l2 < 1e-4 or abs(float(np.dot(u1, v2 / l2))) < 0.98:
                continue
            if abs(float(np.dot(p2_s - p1_s, n1))) <= 0.25:
                w.thickness = mw.thickness
                break


def _count_free_ends(walls: List[Wall], tol: float = 0.10) -> int:
    free = 0
    for i, w in enumerate(walls):
        for pt in (np.array(w.centerline.start_point[:2]), np.array(w.centerline.end_point[:2])):
            connected = False
            for j, ow in enumerate(walls):
                if i == j:
                    continue
                if ow.base_level_id != w.base_level_id:
                    continue
                a = np.array(ow.centerline.start_point[:2])
                b = np.array(ow.centerline.end_point[:2])
                ab = b - a
                denom = float(np.dot(ab, ab))
                if denom < 1e-8:
                    continue
                t = max(0.0, min(1.0, float(np.dot(pt - a, ab) / denom)))
                if float(np.linalg.norm(pt - (a + t * ab))) <= tol:
                    connected = True
                    break
            if not connected:
                free += 1
    return free


def snap_l_and_t_junctions(walls: List[Wall], max_dist: float = 0.45) -> Tuple[List[Wall], int, int]:
    """Extends or trims wall ends to L and T intersections within max_dist without closing doorways."""
    from scan_to_bim.geometry.intersections import line_intersection_2d

    free_before = _count_free_ends(walls)
    for i in range(len(walls)):
        w1 = walls[i]
        p1_s = np.array(w1.centerline.start_point[:2])
        p1_e = np.array(w1.centerline.end_point[:2])
        v1 = p1_e - p1_s
        l1 = float(np.linalg.norm(v1))
        if l1 < 1e-4:
            continue
        u1 = v1 / l1
        n1 = np.array([-u1[1], u1[0]])
        for end_idx, pt in ((0, p1_s), (1, p1_e)):
            best_pt = None
            best_d = max_dist
            for j in range(len(walls)):
                if i == j:
                    continue
                w2 = walls[j]
                if w2.base_level_id != w1.base_level_id:
                    continue
                p2_s = np.array(w2.centerline.start_point[:2])
                p2_e = np.array(w2.centerline.end_point[:2])
                inter = line_intersection_2d(p1_s, p1_e, p2_s, p2_e, extend=True)
                if inter is None:
                    continue
                if abs(float(np.dot(inter - pt, n1))) > 0.01:
                    continue
                d1 = float(np.linalg.norm(inter - pt))
                if d1 > best_d:
                    continue
                # Check if intersection falls on or near w2 segment (L or T junction)
                ab = p2_e - p2_s
                denom = float(np.dot(ab, ab))
                if denom < 1e-8:
                    continue
                t2 = float(np.dot(inter - p2_s, ab) / denom)
                if -0.15 <= t2 <= 1.15:
                    best_d = d1
                    best_pt = inter
            if best_pt is not None:
                z = w1.centerline.start_point[2]
                if end_idx == 0:
                    w1.centerline.start_point = [float(best_pt[0]), float(best_pt[1]), float(z)]
                else:
                    w1.centerline.end_point = [float(best_pt[0]), float(best_pt[1]), float(z)]
    free_after = _count_free_ends(walls)
    return walls, free_before, free_after


def save_wall_cross_sections(
    points: np.ndarray,
    walls: List[Wall],
    output_png: str | Path,
    num_walls: int = 10,
) -> Path:
    """Renders transverse cross-section histograms for up to 10 walls to verify thickness."""
    from PIL import ImageDraw

    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample = [w for w in walls if w.provenance.thickness_measured][:num_walls]
    if len(sample) < num_walls:
        sample += [w for w in walls if not w.provenance.thickness_measured][: num_walls - len(sample)]

    cols, rows = 2, 5
    cell_w, cell_h = 400, 140
    img = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 22, 26))
    draw = ImageDraw.Draw(img)

    for idx, w in enumerate(sample[:10]):
        cx = (idx % cols) * cell_w
        cy = (idx // cols) * cell_h
        p0 = np.array(w.centerline.start_point[:2])
        p1 = np.array(w.centerline.end_point[:2])
        v = p1 - p0
        vl = float(np.linalg.norm(v))
        if vl < 1e-4:
            continue
        u = v / vl
        n = np.array([-u[1], u[0]])
        rel = points[:, :2] - p0
        up = rel @ u
        vp = rel @ n
        mask = (up >= 0.1) & (up <= vl - 0.1) & (np.abs(vp) <= 0.35)
        hist, _ = np.histogram(vp[mask], bins=35, range=(-0.35, 0.35))
        max_h = max(1, int(np.max(hist)))
        for b, cnt in enumerate(hist):
            bx0 = cx + 20 + b * 10
            bh = int(round((cnt / max_h) * 80))
            draw.rectangle([bx0, cy + 115 - bh, bx0 + 8, cy + 115], fill=(80, 170, 255))
        # Draw thickness bounds
        ht = w.thickness / 2.0
        for sign in (-1, 1):
            tx = cx + 20 + int(round(((sign * ht + 0.35) / 0.70) * 350))
            draw.line([(tx, cy + 25), (tx, cy + 120)], fill=(255, 90, 90), width=2)
        tag = "M" if w.provenance.thickness_measured else "I"
        draw.text((cx + 20, cy + 6), f"{w.id} t={w.thickness:.2f}m ({tag})", fill=(230, 230, 230))

    img.save(out)
    return out


def _find_continuous_face_peaks(
    up_values: np.ndarray,
    vp_values: np.ndarray,
    wall_length: float,
    bin_size: float,
) -> Optional[Tuple[float, float]]:
    bins = np.arange(-0.35, 0.35 + bin_size, bin_size)
    centers = 0.5 * (bins[:-1] + bins[1:])
    section_edges = np.linspace(0.05, wall_length - 0.05, 5)
    section_pairs: List[Tuple[float, float]] = []

    for section_idx in range(4):
        section_mask = (up_values >= section_edges[section_idx]) & (up_values < section_edges[section_idx + 1])
        section_vp = vp_values[section_mask]
        if len(section_vp) < 20:
            return None
        hist, _ = np.histogram(section_vp, bins=bins)
        peaks, _ = find_peaks(
            np.pad(hist, 1),
            distance=int(0.08 / bin_size),
            height=max(5, int(0.05 * len(section_vp))),
        )
        peaks = peaks - 1
        peaks = peaks[(peaks >= 0) & (peaks < len(centers))]
        ranked = sorted(peaks, key=lambda peak: hist[peak], reverse=True)
        pair = None
        if ranked:
            first = centers[ranked[0]]
            for candidate in ranked[1:]:
                second = centers[candidate]
                if 0.08 <= abs(second - first) <= 0.45:
                    pair = tuple(sorted((float(first), float(second))))
                    break
        if pair is None:
            return None
        section_pairs.append(pair)

    first_face = float(np.median([pair[0] for pair in section_pairs]))
    second_face = float(np.median([pair[1] for pair in section_pairs]))
    continuity_tolerance = max(0.025, 5.0 * bin_size)
    if max(
        max(abs(pair[0] - first_face), abs(pair[1] - second_face))
        for pair in section_pairs
    ) > continuity_tolerance:
        return None
    return first_face, second_face


def validate_wall_face_measurements(
    walls: List[Wall],
    points: np.ndarray,
    bin_size: float = 0.005,
) -> int:
    """Downgrades measured walls whose current, post-snap point data no longer validates."""
    invalidated = 0
    for wall in walls:
        if not wall.provenance.thickness_measured:
            continue
        p0 = np.array(wall.centerline.start_point[:2], dtype=float)
        p1 = np.array(wall.centerline.end_point[:2], dtype=float)
        v = p1 - p0
        length = float(np.linalg.norm(v))
        if length < 1e-4:
            wall.provenance.thickness_measured = False
            invalidated += 1
            continue
        u = v / length
        n = np.array([-u[1], u[0]])
        rel = points[:, :2] - p0
        up = rel @ u
        vp = rel @ n
        mask = (up >= 0.05) & (up <= length - 0.05) & (np.abs(vp) <= 0.35)
        if _find_continuous_face_peaks(up[mask], vp[mask], length, bin_size) is None:
            wall.provenance.thickness_measured = False
            invalidated += 1
    return invalidated


def refit_wall_faces_from_points(
    walls: List[Wall],
    points: np.ndarray,
    bin_size: float = 0.005,
    snap_junctions_after_fit: bool = True,
) -> Tuple[List[Wall], int, float]:
    """Refits each wall's faces from raw points using 5mm bins, peak finding, and robust line fit.

    Returns:
        (updated_walls, cluttered_count, mean_face_to_peak_mm)
    """
    cluttered = 0
    face_errors_mm: List[float] = []

    for w in walls:
        w.provenance.thickness_measured = False
        p0 = np.array(w.centerline.start_point[:2], dtype=float)
        p1 = np.array(w.centerline.end_point[:2], dtype=float)
        v = p1 - p0
        vl = float(np.linalg.norm(v))
        if vl < 1e-4:
            continue
        u = v / vl
        n = np.array([-u[1], u[0]])
        rel = points[:, :2] - p0
        up = rel @ u
        vp = rel @ n

        mask = (up >= 0.05) & (up <= vl - 0.05) & (np.abs(vp) <= 0.35)
        vp_sub = vp[mask]
        up_sub = up[mask]
        if len(vp_sub) < 20:
            cluttered += 1
            continue

        face_pair = _find_continuous_face_peaks(up_sub, vp_sub, vl, bin_size)
        if face_pair is None:
            cluttered += 1
            continue

        first_face, second_face = face_pair
        in_a = np.abs(vp_sub - first_face) <= 0.02
        in_b = np.abs(vp_sub - second_face) <= 0.02
        mad_a = float(np.median(np.abs(vp_sub[in_a] - np.median(vp_sub[in_a])))) if np.any(in_a) else 0.05
        mad_b = float(np.median(np.abs(vp_sub[in_b] - np.median(vp_sub[in_b])))) if np.any(in_b) else 0.05
        err_mm = 0.5 * (mad_a + mad_b) * 1000.0
        face_errors_mm.append(err_mm)
        v_mid = 0.5 * (first_face + second_face)
        z = w.centerline.start_point[2]
        ns = p0 + v_mid * n
        ne = p1 + v_mid * n
        w.centerline.start_point = [float(ns[0]), float(ns[1]), float(z)]
        w.centerline.end_point = [float(ne[0]), float(ne[1]), float(z)]
        w.thickness = round(second_face - first_face, 4)
        w.provenance.thickness_measured = True
        w.provenance.point_to_surface_deviation_rmse = round(err_mm / 1000.0, 4)

    if snap_junctions_after_fit:
        snap_l_and_t_junctions(walls)
    cluttered += validate_wall_face_measurements(walls, points, bin_size)
    mean_err = float(np.mean(face_errors_mm)) if face_errors_mm else 0.0
    return walls, cluttered, round(mean_err, 2)


def _fit_1d_em_two_gauss_uniform(
    v: np.ndarray,
    mu1_init: float,
    mu2_init: float,
    width: float = 0.70,
    iters: int = 15,
) -> Tuple[float, float, float, float]:
    """Fits 2 Gaussians + 1 Uniform clutter component along wall normal v."""
    mu1, mu2 = float(mu1_init), float(mu2_init)
    sigma = 0.010
    pi1, pi2, pic = 0.40, 0.40, 0.20
    u_dens = 1.0 / max(width, 1e-3)

    for _ in range(iters):
        var = max(sigma * sigma, 1e-6)
        norm_c = 1.0 / math.sqrt(2.0 * math.pi * var)
        g1 = pi1 * norm_c * np.exp(-0.5 * ((v - mu1) ** 2) / var)
        g2 = pi2 * norm_c * np.exp(-0.5 * ((v - mu2) ** 2) / var)
        gu = pic * u_dens
        denom = g1 + g2 + gu + 1e-12
        r1 = g1 / denom
        r2 = g2 / denom
        ru = gu / denom

        n1 = float(np.sum(r1))
        n2 = float(np.sum(r2))
        nu = float(np.sum(ru))
        n_tot = max(float(len(v)), 1.0)
        if n1 < 3 or n2 < 3:
            break

        mu1 = float(np.sum(r1 * v) / n1)
        mu2 = float(np.sum(r2 * v) / n2)
        sigma = math.sqrt(float(np.sum(r1 * (v - mu1) ** 2 + r2 * (v - mu2) ** 2) / (n1 + n2)))
        sigma = max(0.002, min(0.050, sigma))
        pi1 = max(0.05, n1 / n_tot)
        pi2 = max(0.05, n2 / n_tot)
        pic = max(0.01, nu / n_tot)
        s_pi = pi1 + pi2 + pic
        pi1, pi2, pic = pi1 / s_pi, pi2 / s_pi, pic / s_pi

    return mu1, mu2, sigma, pic


def _fit_1d_em_one_gauss_uniform(
    v: np.ndarray,
    mu_init: float,
    width: float = 0.70,
    iters: int = 15,
) -> Tuple[float, float, float]:
    """Fits 1 Gaussian + 1 Uniform clutter component along wall normal v."""
    mu = float(mu_init)
    sigma = 0.010
    pi1, pic = 0.75, 0.25
    u_dens = 1.0 / max(width, 1e-3)

    for _ in range(iters):
        var = max(sigma * sigma, 1e-6)
        norm_c = 1.0 / math.sqrt(2.0 * math.pi * var)
        g1 = pi1 * norm_c * np.exp(-0.5 * ((v - mu) ** 2) / var)
        gu = pic * u_dens
        denom = g1 + gu + 1e-12
        r1 = g1 / denom
        ru = gu / denom

        n1 = float(np.sum(r1))
        nu = float(np.sum(ru))
        n_tot = max(float(len(v)), 1.0)
        if n1 < 3:
            break

        mu = float(np.sum(r1 * v) / n1)
        sigma = math.sqrt(float(np.sum(r1 * (v - mu) ** 2) / n1))
        sigma = max(0.002, min(0.050, sigma))
        pi1 = max(0.05, n1 / n_tot)
        pic = max(0.01, nu / n_tot)
        s_pi = pi1 + pic
        pi1, pic = pi1 / s_pi, pic / s_pi

    return mu, sigma, pic


def measure_wall_mixture(
    wall: Wall,
    points: np.ndarray,
    bin_size: float = 0.005,
    section_len: float = 1.0,
) -> Dict[str, Any]:
    """Measures a wall using short-section 1D Gaussian+Uniform mixture models."""
    p0 = np.array(wall.centerline.start_point[:2], dtype=float)
    p1 = np.array(wall.centerline.end_point[:2], dtype=float)
    v = p1 - p0
    vl = float(np.linalg.norm(v))
    if vl < 1e-4:
        return {"both_faces_visible": False, "face_noise_mm": 50.0, "clutter_share": 1.0, "length_coverage": 0.0, "height_coverage": 0.0, "score": 0.0}

    u = v / vl
    n = np.array([-u[1], u[0]])
    rel = points[:, :2] - p0
    up = rel @ u
    vp = rel @ n
    zp = points[:, 2] - wall.centerline.start_point[2]

    mask = (up >= 0.05) & (up <= vl - 0.05) & (np.abs(vp) <= 0.35)
    vp_sub = vp[mask]
    up_sub = up[mask]
    zp_sub = zp[mask]

    if len(vp_sub) < 20:
        return {"both_faces_visible": False, "face_noise_mm": 50.0, "clutter_share": 1.0, "length_coverage": 0.0, "height_coverage": 0.0, "score": 0.0}

    bins = np.arange(-0.35, 0.35 + bin_size, bin_size)
    hist, edges = np.histogram(vp_sub, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    peaks, _ = find_peaks(np.pad(hist, 1), distance=int(0.08 / bin_size), height=max(4, int(0.04 * len(vp_sub))))
    peaks = peaks - 1
    peaks = peaks[(peaks >= 0) & (peaks < len(centers))]

    both_faces = False
    mu_a_init = float(centers[peaks[0]]) if len(peaks) >= 1 else float(np.median(vp_sub))
    mu_b_init = None
    if len(peaks) >= 2:
        sorted_p = sorted(peaks, key=lambda p: hist[p], reverse=True)
        mu_a_init = float(centers[sorted_p[0]])
        for cand in sorted_p[1:]:
            if 0.08 <= abs(centers[cand] - mu_a_init) <= 0.45:
                mu_b_init = float(centers[cand])
                both_faces = True
                break

    # Fit in short sections along the wall and combine robustly via median
    n_sec = max(1, int(math.ceil(vl / section_len)))
    sec_mu1, sec_mu2, sec_sig, sec_pic = [], [], [], []
    for s in range(n_sec):
        u0 = s * (vl / n_sec)
        u1 = (s + 1) * (vl / n_sec)
        sm = (up_sub >= u0) & (up_sub <= u1)
        if int(np.sum(sm)) < 15:
            continue
        vs = vp_sub[sm]
        if both_faces and mu_b_init is not None:
            m1, m2, sig, pic = _fit_1d_em_two_gauss_uniform(vs, mu_a_init, mu_b_init)
            sec_mu1.append(min(m1, m2))
            sec_mu2.append(max(m1, m2))
            sec_sig.append(sig)
            sec_pic.append(pic)
        else:
            m1, sig, pic = _fit_1d_em_one_gauss_uniform(vs, mu_a_init)
            sec_mu1.append(m1)
            sec_sig.append(sig)
            sec_pic.append(pic)

    if not sec_sig:
        if both_faces and mu_b_init is not None:
            m1, m2, sig, pic = _fit_1d_em_two_gauss_uniform(vp_sub, mu_a_init, mu_b_init)
            sec_mu1, sec_mu2, sec_sig, sec_pic = [min(m1, m2)], [max(m1, m2)], [sig], [pic]
        else:
            m1, sig, pic = _fit_1d_em_one_gauss_uniform(vp_sub, mu_a_init)
            sec_mu1, sec_sig, sec_pic = [m1], [sig], [pic]

    mu1_med = float(np.median(sec_mu1))
    sig_med = float(np.median(sec_sig))
    pic_med = float(np.median(sec_pic))
    face_noise_mm = round(sig_med * 1000.0, 2)

    # Length and height coverage
    len_bins = max(1, int(math.ceil(vl / 0.25)))
    len_occ = np.histogram(up_sub, bins=len_bins, range=(0.0, vl))[0] > 0
    len_cov = float(np.mean(len_occ))

    h_tot = max(wall.unconnected_height, 1.0)
    h_bins = max(1, int(math.ceil(h_tot / 0.25)))
    h_occ = np.histogram(zp_sub, bins=h_bins, range=(0.0, h_tot))[0] > 0
    h_cov = float(np.mean(h_occ))

    score = (
        0.35 * max(0.0, 1.0 - face_noise_mm / 15.0)
        + 0.25 * max(0.0, 1.0 - pic_med)
        + 0.20 * len_cov
        + 0.20 * h_cov
    )
    score = round(max(0.0, min(1.0, score)), 3)

    out: Dict[str, Any] = {
        "both_faces_visible": both_faces,
        "face_noise_mm": face_noise_mm,
        "clutter_share": round(pic_med, 3),
        "length_coverage": round(len_cov, 3),
        "height_coverage": round(h_cov, 3),
        "score": score,
    }
    if both_faces and sec_mu2:
        mu2_med = float(np.median(sec_mu2))
        out["v_mid"] = 0.5 * (mu1_med + mu2_med)
        out["thickness"] = abs(mu2_med - mu1_med)
    else:
        out["v_mid"] = mu1_med
    return out


def close_corners(
    walls: List[Wall],
    max_dist: float = 0.45,
    doorway_min: float = 0.65,
    doorway_max: float = 1.40,
) -> Tuple[List[Wall], int, int]:
    """Closes L corners and T junctions within max_dist per storey without closing doorways or shifting openings."""
    from scan_to_bim.geometry.intersections import line_intersection_2d

    free_before = _count_free_ends(walls)
    for i in range(len(walls)):
        w1 = walls[i]
        p1_s = np.array(w1.centerline.start_point[:2], dtype=float)
        p1_e = np.array(w1.centerline.end_point[:2], dtype=float)
        v1 = p1_e - p1_s
        l1 = float(np.linalg.norm(v1))
        if l1 < 1e-4:
            continue
        u1 = v1 / l1

        for end_idx, pt in ((0, p1_s), (1, p1_e)):
            best_pt = None
            best_d = max_dist
            for j in range(len(walls)):
                if i == j:
                    continue
                w2 = walls[j]
                if w1.base_level_id != w2.base_level_id:
                    continue
                p2_s = np.array(w2.centerline.start_point[:2], dtype=float)
                p2_e = np.array(w2.centerline.end_point[:2], dtype=float)
                v2 = p2_e - p2_s
                l2 = float(np.linalg.norm(v2))
                if l2 < 1e-4:
                    continue
                u2 = v2 / l2

                # Do not bridge collinear doorway gaps
                if abs(float(np.dot(u1, u2))) > 0.98:
                    gap_d = min(float(np.linalg.norm(pt - p2_s)), float(np.linalg.norm(pt - p2_e)))
                    if doorway_min <= gap_d <= doorway_max:
                        continue

                inter = line_intersection_2d(p1_s, p1_e, p2_s, p2_e, extend=True)
                if inter is None:
                    continue
                d1 = float(np.linalg.norm(inter - pt))
                if d1 > best_d:
                    continue
                t2 = float(np.dot(inter - p2_s, v2) / np.dot(v2, v2))
                if -0.15 <= t2 <= 1.15:
                    best_d = d1
                    best_pt = inter

            if best_pt is not None:
                z = w1.centerline.start_point[2]
                if end_idx == 0:
                    delta = float(np.dot(p1_s - best_pt, u1))
                    w1.centerline.start_point = [float(best_pt[0]), float(best_pt[1]), float(z)]
                    for op in w1.openings:
                        op.offset_from_start = round(max(0.0, op.offset_from_start + delta), 4)
                else:
                    w1.centerline.end_point = [float(best_pt[0]), float(best_pt[1]), float(z)]

    free_after = _count_free_ends(walls)
    return walls, free_before, free_after


def filter_open_door_leaf_stubs(
    walls: List[Wall],
    points: np.ndarray,
    max_door_width: float = 1.35,
    max_door_height: float = 2.25,
) -> Tuple[List[Wall], List[Wall]]:
    """Removes single-face stubs that match a swung-open door leaf (0.65-1.35m long, z_top <= 2.25m, attached to a wall)."""
    kept: List[Wall] = []
    removed: List[Wall] = []

    for i, w in enumerate(walls):
        if w.provenance.thickness_measured:
            kept.append(w)
            continue
        p0 = np.array(w.centerline.start_point[:2], dtype=float)
        p1 = np.array(w.centerline.end_point[:2], dtype=float)
        v = p1 - p0
        length = float(np.linalg.norm(v))
        if not (0.65 <= length <= max_door_width):
            kept.append(w)
            continue

        # Check if attached to another longer wall at either end
        attached = False
        for j, ow in enumerate(walls):
            if i == j:
                continue
            q0 = np.array(ow.centerline.start_point[:2], dtype=float)
            q1 = np.array(ow.centerline.end_point[:2], dtype=float)
            qv = q1 - q0
            ql_sq = float(np.dot(qv, qv))
            if ql_sq < 2.25:  # >= 1.5m
                continue
            for pt in (p0, p1):
                t = max(0.0, min(1.0, float(np.dot(pt - q0, qv) / ql_sq)))
                if float(np.linalg.norm(pt - (q0 + t * qv))) <= 0.35:
                    attached = True
                    break
            if attached:
                break

        if not attached:
            kept.append(w)
            continue

        # Check actual point-cloud height on this stub
        u = v / length
        n = np.array([-u[1], u[0]])
        rel = points[:, :2] - p0
        up = rel @ u
        vp = np.abs(rel @ n)
        m = (up >= 0.05) & (up <= length - 0.05) & (vp <= 0.20)
        if int(np.sum(m)) >= 10:
            z_top = float(np.percentile(points[m, 2], 95)) - w.centerline.start_point[2]
            if z_top <= max_door_height:
                removed.append(w)
                continue

        kept.append(w)

    return kept, removed
