"""Tests for IFC4 export and schema validation using IfcOpenShell."""

import ifcopenshell
import ifcopenshell.validate
import numpy as np
import pytest

from scan_to_bim.bim.ifc_export import export_model_to_ifc
from scan_to_bim.bim.models import (
    ScanToBimModel,
    ScanMetadata,
    Level,
    Wall,
    Centerline,
    Opening,
    Floor,
)


def test_export_model_to_ifc_and_validate(tmp_path):
    model = ScanToBimModel(
        metadata=ScanMetadata(source_file="test.e57", generated_at="2026-01-01T00:00:00Z"),
        levels=[
            Level(id="lvl-01", name="Level 1", elevation=0.0),
            Level(id="lvl-02", name="Level 2", elevation=3.0),
        ],
        walls=[
            Wall(
                id="wall-001",
                category="ArchitecturalWall",
                base_level_id="lvl-01",
                top_level_id="lvl-02",
                unconnected_height=3.0,
                thickness=0.20,
                centerline=Centerline(start_point=[0.0, 0.0, 0.0], end_point=[8.0, 0.0, 0.0]),
                openings=[
                    Opening(
                        id="op-01",
                        category="Door",
                        offset_from_start=2.0,
                        sill_height=0.0,
                        width=1.0,
                        height=2.1,
                    ),
                    Opening(
                        id="op-02",
                        category="Window",
                        offset_from_start=5.0,
                        sill_height=0.9,
                        width=1.5,
                        height=1.2,
                    ),
                ],
            ),
        ],
        floors=[
            Floor(
                id="floor-01",
                level_id="lvl-01",
                elevation=0.0,
                thickness=0.20,
                boundary=[[0.0, 0.0, 0.0], [8.0, 0.0, 0.0], [8.0, 6.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 0.0]],
            ),
        ],
    )

    ifc_path = tmp_path / "model.ifc"
    out = export_model_to_ifc(model, ifc_path)
    assert out.exists()

    ifc = ifcopenshell.open(str(out))
    assert len(ifc.by_type("IfcBuildingStorey")) == 2
    assert len(ifc.by_type("IfcWall")) == 1
    assert len(ifc.by_type("IfcSlab")) == 1
    assert len(ifc.by_type("IfcOpeningElement")) == 2
    assert len(ifc.by_type("IfcDoor")) == 1
    assert len(ifc.by_type("IfcWindow")) == 1

    # Validate IFC4 schema & rules
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(ifc, logger)
    assert len(logger.statements) == 0, f"IFC validation errors: {logger.statements}"
