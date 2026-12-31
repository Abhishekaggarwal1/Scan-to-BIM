import sys
import types

import numpy as np

from scan_to_bim.bim.models import (
    Centerline,
    Level,
    ScanMetadata,
    ScanToBimModel,
    Wall,
    WallProvenance,
)
from scan_to_bim.pipeline import orchestrator
from scan_to_bim.quality.reports import QualityReport, generate_quality_report
from scan_to_bim.recognition.architectural import walls_phase1
from scan_to_bim.recognition.architectural.walls_phase1 import Phase1Result


def _wall(wall_id: str, level_id: str, measured: bool = False) -> Wall:
    return Wall(
        id=wall_id,
        category="ArchitecturalWall",
        base_level_id=level_id,
        unconnected_height=3.0,
        thickness=0.20,
        centerline=Centerline(
            start_point=[0.0, 0.0, 0.0],
            end_point=[3.0, 0.0, 0.0],
        ),
        provenance=WallProvenance(thickness_measured=measured),
    )


def test_phase1_extraction_visits_every_storey(monkeypatch):
    levels = [
        Level(id="lvl-01", name="Level 1", elevation=0.0),
        Level(id="lvl-02", name="Level 2", elevation=3.0),
        Level(id="lvl-03", name="Level 3", elevation=6.0),
    ]
    calls = []

    def extract_story(points, base_level, top_level, **kwargs):
        calls.append((base_level.id, top_level.id))
        return Phase1Result(
            walls=[_wall(f"local-{base_level.id}", base_level.id)],
            angled_walls=[],
            dominant_angles_deg=[],
            mask_cells_total=10,
            mask_cells_kept=5,
            opening_candidates=0,
        )

    monkeypatch.setattr(walls_phase1, "_extract_walls_phase1_single_storey", extract_story)

    result = walls_phase1.extract_walls_phase1(np.zeros((40, 3)), levels)

    assert calls == [("lvl-01", "lvl-02"), ("lvl-02", "lvl-03")]
    assert [wall.base_level_id for wall in result.walls] == ["lvl-01", "lvl-02"]
    assert len({wall.id for wall in result.walls}) == 2


def test_junction_snapping_does_not_connect_different_storeys():
    walls = [
        _wall("horizontal", "lvl-01"),
        Wall(
            id="vertical",
            category="ArchitecturalWall",
            base_level_id="lvl-02",
            unconnected_height=3.0,
            thickness=0.20,
            centerline=Centerline(
                start_point=[2.0, 0.20, 3.0],
                end_point=[2.0, 3.0, 3.0],
            ),
            provenance=WallProvenance(thickness_measured=False),
        ),
    ]

    snapped, free_before, free_after = walls_phase1.snap_l_and_t_junctions(walls)

    assert free_before == 4
    assert free_after == 4
    assert snapped[1].centerline.start_point == [2.0, 0.20, 3.0]


def test_pipeline_runs_the_phase1_chain_in_order(monkeypatch):
    levels = [
        Level(id="lvl-01", name="Level 1", elevation=0.0),
        Level(id="lvl-02", name="Level 2", elevation=3.0),
    ]
    points = np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 1.0], [2.0, 0.0, 1.5]])
    wall = _wall("wall-001", "lvl-01")
    calls = []

    monkeypatch.setattr(orchestrator, "voxel_downsample", lambda data, voxel_size: data)
    monkeypatch.setattr(
        orchestrator,
        "remove_statistical_outliers",
        lambda data, **kwargs: (data, np.arange(len(data))),
    )
    monkeypatch.setattr(orchestrator, "detect_levels", lambda data: levels)

    def extract(data, detected_levels, **kwargs):
        calls.append("extract")
        assert kwargs == {
            "coverage_ratio": 0.60,
            "cell_size": 0.20,
            "min_wall_length": 1.0,
            "min_points_per_wall": 40,
            "gap_split_m": 0.30,
        }
        return Phase1Result([wall], [], [], 0, 0, 0)

    def refine(result, data, detected_levels, **kwargs):
        calls.append("refine")
        assert kwargs == {
            "max_snap_dist": 0.25,
            "min_stub_len": 0.40,
            "remove_overlaps": False,
            "snap_junctions_after_refine": False,
        }
        return result

    def remove_overlaps(candidates, **kwargs):
        calls.append("overlap removal")
        assert kwargs == {"max_perp_dist": 0.15}
        return candidates

    def refit(candidates, data, **kwargs):
        calls.append("face refit")
        assert kwargs == {"bin_size": 0.005, "snap_junctions_after_fit": False}
        return candidates, 0, 0.0

    def snap(candidates, **kwargs):
        calls.append("junction snapping")
        assert kwargs == {"max_dist": 0.45}
        return candidates, 0, 0

    def validate(candidates, data, **kwargs):
        calls.append("post-snap validation")
        assert kwargs == {"bin_size": 0.005}
        return 0

    monkeypatch.setattr(orchestrator, "extract_walls_phase1", extract)
    monkeypatch.setattr(orchestrator, "refine_walls_phase1b", refine)
    monkeypatch.setattr(orchestrator, "remove_overlapping_walls", remove_overlaps)
    monkeypatch.setattr(orchestrator, "refit_wall_faces_from_points", refit)
    monkeypatch.setattr(orchestrator, "snap_l_and_t_junctions", snap)
    monkeypatch.setattr(orchestrator, "validate_wall_face_measurements", validate)
    monkeypatch.setattr(
        orchestrator,
        "extract_walls",
        lambda *args, **kwargs: calls.append("legacy extractor"),
        raising=False,
    )
    monkeypatch.setattr(orchestrator, "detect_openings", lambda wall, data: [])
    monkeypatch.setattr(orchestrator, "extract_floors", lambda data, levels: [])
    monkeypatch.setattr(orchestrator, "extract_ceilings", lambda data, levels: [])
    monkeypatch.setattr(orchestrator, "extract_rooms_from_walls", lambda walls, levels: [])
    monkeypatch.setattr(orchestrator, "extract_columns", lambda data, levels: [])
    monkeypatch.setattr(orchestrator, "extract_beams", lambda data, levels: [])
    monkeypatch.setattr(
        orchestrator,
        "generate_quality_report",
        lambda model, data: QualityReport(
            model_version=model.version,
            source_file=model.metadata.source_file,
            generated_at="now",
            total_walls_evaluated=len(model.walls),
            mean_wall_rmse_mm=0.0,
            p95_wall_rmse_mm=0.0,
            max_wall_rmse_mm=0.0,
        ),
    )

    orchestrator.process_point_cloud(points)

    assert calls == [
        "extract",
        "refine",
        "overlap removal",
        "face refit",
        "junction snapping",
        "post-snap validation",
    ]


def test_wall_measurement_status_is_serialized_in_model_and_report():
    model = ScanToBimModel(
        metadata=ScanMetadata(source_file="test.e57", generated_at="now"),
        walls=[
            _wall("validated-wall", "lvl-01", measured=True),
            _wall("unverified-wall", "lvl-01", measured=False),
        ],
    )

    model_statuses = [
        wall["provenance"]["measurementStatus"] for wall in model.to_dict()["walls"]
    ]
    report = generate_quality_report(model, np.empty((0, 3)))
    report_statuses = [item["measurementStatus"] for item in report.wall_details]

    assert model_statuses == ["validated", "unverified"]
    assert report_statuses == ["validated", "unverified"]


def test_cli_ifc_output_option_exports_the_model(monkeypatch, tmp_path):
    model = ScanToBimModel(
        metadata=ScanMetadata(source_file="input.e57", generated_at="now")
    )
    report = QualityReport(
        model_version=model.version,
        source_file=model.metadata.source_file,
        generated_at="now",
        total_walls_evaluated=0,
        mean_wall_rmse_mm=0.0,
        p95_wall_rmse_mm=0.0,
        max_wall_rmse_mm=0.0,
    )
    monkeypatch.setattr(
        orchestrator,
        "process_point_cloud",
        lambda points, **kwargs: (model, report),
    )
    exported = []

    def export_ifc(export_model, output_path):
        exported.append((export_model, output_path))
        return output_path

    ifc_module = types.ModuleType("scan_to_bim.bim.ifc_export")
    ifc_module.export_model_to_ifc = export_ifc
    monkeypatch.setitem(sys.modules, "scan_to_bim.bim.ifc_export", ifc_module)

    input_path = tmp_path / "input.npy"
    np.save(input_path, np.zeros((3, 3)))
    ifc_path = tmp_path / "model.ifc"

    result = orchestrator.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(tmp_path / "model.json"),
            "--report",
            str(tmp_path / "report.json"),
            "--ifc-output",
            str(ifc_path),
        ]
    )

    assert result == 0
    assert exported == [(model, ifc_path)]
