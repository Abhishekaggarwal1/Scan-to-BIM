"""Tests for quantity schedule CSV and 2D DXF floorplan export."""

import csv
from scan_to_bim.bim.deliverables import export_quantity_schedule_csv, export_floorplan_dxf
from scan_to_bim.bim.models import ScanToBimModel, ScanMetadata, Level, Wall, Centerline, Opening, Room, WallProvenance


def test_export_quantity_schedule_and_dxf(tmp_path):
    model = ScanToBimModel(
        metadata=ScanMetadata(source_file="test.e57", generated_at="now"),
        levels=[Level(id="lvl-01", name="Level 1", elevation=0.0)],
        walls=[
            Wall(
                id="wall-001",
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                unconnected_height=3.0,
                thickness=0.20,
                centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[5.0, 0.0, 0.0]),
                provenance=WallProvenance(thickness_measured=True),
                openings=[Opening(id="op-01", category="Door", offset_from_start=1.0, sill_height=0.0, width=1.0, height=2.1)],
            )
        ],
        rooms=[Room(id="room-1", name="Room 101", level_id="lvl-01", center=[2.5, 2.5, 0.0], area_sqm=25.0, perimeter_m=20.0)],
    )

    csv_path = export_quantity_schedule_csv(model, tmp_path / "quantities.csv")
    assert csv_path.exists()
    rows = list(csv.reader(csv_path.open(encoding="utf-8")))
    assert rows[0][0] == "Category"
    assert any(r[0] == "Wall" and r[3] == "5.000" and r[7] == "validated" for r in rows)
    assert any(r[0] == "Door" for r in rows)
    assert any(r[0] == "Room" and r[6] == "25.00" for r in rows)

    dxf_path = export_floorplan_dxf(model, tmp_path / "plan.dxf")
    assert dxf_path.exists()
    dxf_text = dxf_path.read_text(encoding="utf-8")
    assert "WALLS_VALIDATED" in dxf_text
    assert "EOF" in dxf_text
