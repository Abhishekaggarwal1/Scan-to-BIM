"""End-to-end Scan-to-BIM pipeline orchestrator with full architectural and structural extraction."""

import argparse
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

from scan_to_bim.bim.models import Level, ScanToBimModel, ScanMetadata, CoordinateSystem, Wall
from scan_to_bim.bim.json_export import export_model_to_json
from scan_to_bim.preprocessing.downsampling import voxel_downsample
from scan_to_bim.preprocessing.cleaning import remove_statistical_outliers
from scan_to_bim.recognition.architectural.levels import detect_levels
from scan_to_bim.recognition.architectural.walls_phase1 import (
    Phase1Result,
    extract_walls_phase1,
    refine_walls_phase1b,
    remove_overlapping_walls,
    refit_wall_faces_from_points,
    snap_l_and_t_junctions,
    validate_wall_face_measurements,
)
from scan_to_bim.recognition.architectural.auto_refine import auto_refine_walls
from scan_to_bim.recognition.architectural.furniture import extract_furniture
from scan_to_bim.recognition.architectural.openings import detect_openings
from scan_to_bim.recognition.architectural.floors import extract_floors
from scan_to_bim.recognition.architectural.ceilings import extract_ceilings
from scan_to_bim.recognition.architectural.spaces import extract_rooms_from_walls
from scan_to_bim.recognition.structural.columns import extract_columns
from scan_to_bim.recognition.structural.beams import extract_beams
from scan_to_bim.quality.reports import generate_quality_report, save_quality_report_json, QualityReport
from scan_to_bim.geometry.validation import validate_and_correct_model
from scan_to_bim.datasets.synthetic.generator import generate_synthetic_building


def extract_phase1_walls(points: np.ndarray, levels: List[Level]) -> List[Wall]:
    """Runs the Phase 1 wall chain once per storey using the phase1e settings."""
    extracted = extract_walls_phase1(
        points,
        levels,
        coverage_ratio=0.60,
        cell_size=0.20,
        min_wall_length=1.0,
        min_points_per_wall=40,
        gap_split_m=0.30,
    )
    if not levels:
        return []

    storeys = list(zip(levels[:-1], levels[1:])) if len(levels) > 1 else [(levels[0], None)]
    all_walls: List[Wall] = []
    for base_level, top_level in storeys:
        story_walls = [
            wall for wall in extracted.walls if wall.base_level_id == base_level.id
        ]
        story_angled_walls = [
            wall for wall in extracted.angled_walls if wall.base_level_id == base_level.id
        ]
        if not story_walls and not story_angled_walls:
            continue

        if len(storeys) > 1 and top_level is not None:
            story_points = points[
                (points[:, 2] >= base_level.elevation + 0.15)
                & (points[:, 2] <= top_level.elevation - 0.15)
            ]
        else:
            story_points = points

        story_result = Phase1Result(
            walls=story_walls + story_angled_walls,
            angled_walls=[],
            dominant_angles_deg=extracted.dominant_angles_deg,
            mask_cells_total=extracted.mask_cells_total,
            mask_cells_kept=extracted.mask_cells_kept,
            opening_candidates=extracted.opening_candidates,
        )
        story_levels = [base_level] + ([top_level] if top_level is not None else [])
        refined = refine_walls_phase1b(
            story_result,
            story_points,
            story_levels,
            max_snap_dist=0.25,
            min_stub_len=0.40,
            remove_overlaps=False,
            snap_junctions_after_refine=False,
        )
        walls = remove_overlapping_walls(refined.walls + refined.angled_walls, max_perp_dist=0.15)
        walls, _, _ = refit_wall_faces_from_points(
            walls,
            story_points,
            bin_size=0.005,
            snap_junctions_after_fit=False,
        )
        walls, _ = auto_refine_walls(
            walls,
            story_points,
            story_levels,
            max_corner_dist=0.45,
        )
        walls, _, _ = snap_l_and_t_junctions(walls, max_dist=0.45)
        validate_wall_face_measurements(walls, story_points, bin_size=0.005)
        all_walls.extend(walls)

    return all_walls


def process_point_cloud(
    points: np.ndarray,
    source_name: str = "point_cloud.e57",
    voxel_size: float = 0.05,
    detect_curved_walls: bool = False,
) -> Tuple[ScanToBimModel, QualityReport]:
    """Processes a 3D point cloud and reconstructs a complete BIM model with quality verification.
    
    Args:
        points: (N, 3) raw point cloud coordinates.
        source_name: Name or path of the input file.
        voxel_size: Downsampling resolution in meters.
        detect_curved_walls: Whether to detect circular curved walls.
        
    Returns:
        (ScanToBimModel, QualityReport)
    """
    total_original = len(points)
    if total_original == 0:
        raise ValueError("Input point cloud is empty.")
    if detect_curved_walls:
        raise ValueError("Curved wall detection is not supported by the Phase 1 wall pipeline.")

    # 1. Preprocessing: Voxel downsampling
    downsampled = voxel_downsample(points, voxel_size=voxel_size)

    # 2. Preprocessing: Statistical outlier noise removal
    cleaned, _ = remove_statistical_outliers(downsampled, nb_neighbors=20, std_ratio=2.0)
    total_processed = len(cleaned)

    # 3. Levels
    levels = detect_levels(cleaned)

    # 4. Architectural Walls & Openings
    walls = extract_phase1_walls(cleaned, levels)
    for wall in walls:
        if getattr(wall.centerline, "geometry_type", "Line") != "Line":
            continue
        p_start = np.array(wall.centerline.start_point)[:2]
        p_end = np.array(wall.centerline.end_point)[:2]
        wall_vec = p_end - p_start
        wall_len = np.linalg.norm(wall_vec)
        if wall_len > 0:
            u_axis = wall_vec / wall_len
            rel_xy = cleaned[:, :2] - p_start
            u_proj = rel_xy @ u_axis
            v_proj = np.abs(rel_xy[:, 0] * u_axis[1] - rel_xy[:, 1] * u_axis[0])
            
            wall_mask = (u_proj >= -0.2) & (u_proj <= wall_len + 0.2) & (v_proj <= wall.thickness / 2.0 + 0.15)
            wall_pts = cleaned[wall_mask]
            
            openings = detect_openings(wall, wall_pts)
            wall.openings = openings

    # 5. Floors & Slabs
    floors = extract_floors(cleaned, levels)

    # 6. Ceilings
    ceilings = extract_ceilings(cleaned, levels)

    # 7. Rooms & Spaces (detected from enclosed wall centerlines)
    rooms = extract_rooms_from_walls(walls, levels)

    # 8. Structural Columns
    columns = extract_columns(cleaned, levels)

    # 9. Structural Beams
    beams = extract_beams(cleaned, levels)

    # 9b. Interior Furniture & Equipment
    direct_shapes = extract_furniture(cleaned, levels, walls)

    # 10. Assembled Model
    metadata = ScanMetadata(
        source_file=source_name,
        generated_at=datetime.now(timezone.utc).isoformat(),
        units="meters",
        coordinate_system=CoordinateSystem(),
        total_points_original=total_original,
        total_points_processed=total_processed,
    )

    model = ScanToBimModel(
        version="1.0.0",
        metadata=metadata,
        levels=levels,
        walls=walls,
        floors=floors,
        ceilings=ceilings,
        rooms=rooms,
        columns=columns,
        beams=beams,
        direct_shapes=direct_shapes,
    )

    # 10b. Geometry validation & auto-correction
    model, _ = validate_and_correct_model(model)

    # 11. Quality Assurance & Accuracy Verification
    quality_report = generate_quality_report(model, cleaned)

    return model, quality_report


def load_binary_points(filepath: str | Path) -> np.ndarray:
    """Loads an Nx3 float64 point cloud from a .s2bpts binary file (in meters)."""
    path = Path(filepath)
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"S2BPTS01":
            raise ValueError(f"Invalid binary point cloud header: {magic!r}")
        count_bytes = f.read(8)
        if len(count_bytes) < 8:
            raise ValueError("Truncated binary point cloud header.")
        (count,) = struct.unpack("<Q", count_bytes)
        data = np.fromfile(f, dtype="<f8", count=count * 3)
        if len(data) != count * 3:
            raise ValueError(f"Expected {count * 3} float64 values, got {len(data)}.")
    return data.reshape((count, 3))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Automated Scan-to-BIM Pipeline")
    parser.add_argument("--input", "-i", type=str, help="Path to input E57 point cloud")
    parser.add_argument("--output", "-o", type=str, default="output/ScanToBimModel.json", help="Output JSON path")
    parser.add_argument("--report", "-r", type=str, default="output/QualityReport.json", help="Output Quality Report path")
    parser.add_argument("--synthetic", action="store_true", help="Generate and run on synthetic building scan")
    parser.add_argument("--voxel-size", type=float, default=0.05, help="Voxel downsample size in meters")
    parser.add_argument("--curved", action="store_true", help="Enable curved (circular arc) wall detection")
    parser.add_argument("--ifc-output", type=str, help="Optional IFC4 output path")
    parser.add_argument("--csv-output", type=str, help="Optional quantity schedule CSV output path")
    parser.add_argument("--dxf-output", type=str, help="Optional 2D DXF floorplan output path")
    parser.add_argument(
        "--from-stage",
        choices=["ingest", "preprocess", "levels", "detect", "measure"],
        default="ingest",
        help="Resume pipeline from a cached stage",
    )
    parser.add_argument("--cache-dir", type=str, default="output/cache", help="Directory for stage caches")
    parser.add_argument("--evaluate", action="store_true", help="Run face fitting & scoring on the 30-wall strip test set")

    args = parser.parse_args(argv)
    if args.evaluate:
        from scan_to_bim.pipeline.evaluate import run_evaluate
        return run_evaluate()
    if args.curved:
        parser.error("--curved is not supported by the Phase 1 wall pipeline")

    if args.synthetic:
        print("[INFO] Generating calibrated synthetic building point cloud...")
        points, gt = generate_synthetic_building()
        source_name = "synthetic_building_scan.e57"
    elif args.input:
        in_path = Path(args.input)
        if not in_path.exists():
            print(f"[ERROR] Input file does not exist: {in_path}", file=sys.stderr)
            return 1
        source_name = in_path.name
        if in_path.suffix.lower() == ".e57":
            from scan_to_bim.e57.reader import E57Reader
            reader = E57Reader(in_path)
            points = reader.read_all_scans()
        elif in_path.suffix.lower() == ".npy":
            points = np.load(in_path)
        elif in_path.suffix.lower() == ".s2bpts":
            points = load_binary_points(in_path)
        else:
            print(f"[ERROR] Unsupported file extension: {in_path.suffix}", file=sys.stderr)
            return 1
    else:
        print("[ERROR] Please provide --input or --synthetic", file=sys.stderr)
        return 1

    print(f"[INFO] Ingested {len(points):,} points from {source_name}")
    print("[INFO] Executing Scan-to-BIM reconstruction pipeline...")
    model, quality = process_point_cloud(
        points,
        source_name=source_name,
        voxel_size=args.voxel_size,
        detect_curved_walls=args.curved,
    )

    out_file = export_model_to_json(model, args.output)
    report_file = save_quality_report_json(quality, args.report)
    ifc_file = None
    if args.ifc_output:
        try:
            from scan_to_bim.bim.ifc_export import export_model_to_ifc
        except ImportError as ex:
            parser.error(f"IFC export requires the optional 'ifc' dependencies: {ex}")
        ifc_file = export_model_to_ifc(model, Path(args.ifc_output))
    if args.csv_output:
        from scan_to_bim.bim.deliverables import export_quantity_schedule_csv
        export_quantity_schedule_csv(model, Path(args.csv_output))
    if args.dxf_output:
        from scan_to_bim.bim.deliverables import export_floorplan_dxf
        export_floorplan_dxf(model, Path(args.dxf_output))

    print(f"[SUCCESS] Reconstructed BIM model exported to: {out_file}")
    print(f"          - Levels detected:     {len(model.levels)}")
    print(f"          - Walls reconstructed: {len(model.walls)}")
    print(f"          - Floors/Slabs:        {len(model.floors)}")
    print(f"          - Ceilings:            {len(model.ceilings)}")
    print(f"          - Rooms & Spaces:      {len(model.rooms)}")
    print(f"          - Structural Columns:  {len(model.columns)}")
    print(f"          - Structural Beams:    {len(model.beams)}")
    total_openings = sum(len(w.openings) for w in model.walls)
    print(f"          - Openings detected:   {total_openings}")
    print(f"[QUALITY] Verification Report:  {report_file}")
    if ifc_file:
        print(f"[SUCCESS] IFC4 model exported to: {ifc_file}")
    print(f"          - Grade:               {quality.overall_quality_grade}")
    print(f"          - Mean Wall RMSE:      {quality.mean_wall_rmse_mm:.2f} mm")
    print(f"          - P95 Wall RMSE:       {quality.p95_wall_rmse_mm:.2f} mm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
