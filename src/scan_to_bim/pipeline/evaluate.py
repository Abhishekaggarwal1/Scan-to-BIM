"""Evaluate face fitting and scoring on the 30-wall point strip test set."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw

from scan_to_bim.bim.models import Wall, Centerline, WallProvenance
from scan_to_bim.recognition.architectural.walls_phase1 import refit_wall_faces_from_points


def run_evaluate(strips_dir: str | Path = "output/eval_strips") -> int:
    root = Path(strips_dir)
    meta_path = root / "strips.json"
    if not meta_path.exists():
        print(f"[ERROR] Test set not found at {meta_path}. Generate it first.")
        return 1

    items = json.loads(meta_path.read_text(encoding="utf-8"))
    walls_before: List[Wall] = []
    all_pts_list: List[np.ndarray] = []

    for item in items:
        pts = np.load(root / item["npy"])
        all_pts_list.append(pts)
        walls_before.append(
            Wall(
                id=item["id"],
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                unconnected_height=item["height"],
                thickness=item["thickness"],
                centerline=Centerline(start_point=item["start"], end_point=item["end"]),
                provenance=WallProvenance(
                    thickness_measured=item["measured_before"],
                    point_to_surface_deviation_rmse=item["rmse_before"],
                ),
            )
        )

    combined_pts = np.vstack(all_pts_list)
    walls_after = copy.deepcopy(walls_before)

    t0 = time.perf_counter()
    walls_after, cluttered, mean_err = refit_wall_faces_from_points(walls_after, combined_pts, bin_size=0.005)
    elapsed = time.perf_counter() - t0

    meas_before = sum(1 for w in walls_before if w.provenance.thickness_measured)
    meas_after = sum(1 for w in walls_after if w.provenance.thickness_measured)
    errs_after = [w.provenance.point_to_surface_deviation_rmse * 1000.0 for w in walls_after if w.provenance.thickness_measured]
    med_err = float(np.median(errs_after)) if errs_after else 0.0
    p95_err = float(np.percentile(errs_after, 95)) if errs_after else 0.0

    print(f"\n[EVALUATE] 30-wall strip test set ({len(walls_after)} walls) in {elapsed:.2f}s")
    print(f"{'Metric':<28} {'Before':>12} {'After':>12}")
    print("-" * 54)
    print(f"{'Validated (measured) walls':<28} {meas_before:>12} {meas_after:>12}")
    print(f"{'Cluttered / unverified':<28} {len(walls_before)-meas_before:>12} {cluttered:>12}")
    print(f"{'Median face-to-peak (mm)':<28} {'—':>12} {med_err:>12.2f}")
    print(f"{'P95 face-to-peak (mm)':<28} {'—':>12} {p95_err:>12.2f}")

    # Plot summary bar chart of face-to-peak errors
    img = Image.new("RGB", (900, 320), (20, 22, 26))
    draw = ImageDraw.Draw(img)
    draw.text((20, 10), f"30-Wall Strip Evaluation (median={med_err:.2f}mm, p95={p95_err:.2f}mm, validated={meas_after}/{len(walls_after)})", fill=(230, 230, 230))
    for idx, w in enumerate(walls_after):
        bx = 25 + idx * 28
        err_mm = w.provenance.point_to_surface_deviation_rmse * 1000.0
        bh = min(220, int(round(err_mm * 10)))
        col = (60, 200, 120) if w.provenance.thickness_measured else (255, 100, 90)
        draw.rectangle([bx, 280 - bh, bx + 20, 280], fill=col)
    # 10mm threshold line
    draw.line([(20, 180), (880, 180)], fill=(255, 220, 60), width=1)
    out_png = root / "eval_plot.png"
    img.save(out_png)
    print(f"[EVALUATE] Saved plot -> {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_evaluate())
