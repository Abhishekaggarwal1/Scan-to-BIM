"""IFC4 export for ScanToBimModel using IfcOpenShell."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import ifcopenshell
import ifcopenshell.api
import numpy as np

from scan_to_bim.bim.models import ScanToBimModel, Wall, Floor, Opening


def _unit_dir_and_length(start: List[float], end: List[float]) -> tuple[np.ndarray, float]:
    vec = np.array([end[0] - start[0], end[1] - start[1]], dtype=float)
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return np.array([1.0, 0.0]), 0.0
    return vec / length, length


def _create_box_representation(
    ifc: ifcopenshell.file,
    context: ifcopenshell.entity_instance,
    length: float,
    thickness: float,
    height: float,
) -> ifcopenshell.entity_instance:
    """Creates an extruded rectangular solid along +X (0..length), centered in Y (-t/2..t/2), Z (0..height)."""
    rect = ifc.create_entity(
        "IfcRectangleProfileDef",
        ProfileType="AREA",
        Position=ifc.create_entity(
            "IfcAxis2Placement2D",
            Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(length / 2.0, 0.0)),
        ),
        XDim=float(length),
        YDim=float(thickness),
    )
    solid = ifc.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=rect,
        Position=ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, 0.0)),
        ),
        ExtrudedDirection=ifc.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)),
        Depth=float(height),
    )
    shape = ifc.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=context,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )
    return ifc.create_entity("IfcProductDefinitionShape", Representations=[shape])


def _create_slab_representation(
    ifc: ifcopenshell.file,
    context: ifcopenshell.entity_instance,
    boundary: List[List[float]],
    thickness: float,
) -> ifcopenshell.entity_instance:
    """Creates an extruded polygon solid downward by `thickness` from its top elevation."""
    pts_2d = [(float(p[0]), float(p[1])) for p in boundary]
    if len(pts_2d) >= 2 and pts_2d[0] != pts_2d[-1]:
        pts_2d.append(pts_2d[0])
    polyline = ifc.create_entity(
        "IfcPolyline",
        Points=[ifc.create_entity("IfcCartesianPoint", Coordinates=pt) for pt in pts_2d],
    )
    profile = ifc.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA", OuterCurve=polyline)
    solid = ifc.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=profile,
        Position=ifc.create_entity(
            "IfcAxis2Placement3D",
            Location=ifc.create_entity("IfcCartesianPoint", Coordinates=(0.0, 0.0, -float(thickness))),
        ),
        ExtrudedDirection=ifc.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)),
        Depth=float(thickness),
    )
    shape = ifc.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=context,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )
    return ifc.create_entity("IfcProductDefinitionShape", Representations=[shape])


def _local_placement(
    ifc: ifcopenshell.file,
    origin: tuple[float, float, float],
    x_dir: tuple[float, float, float] = (1.0, 0.0, 0.0),
    relative_to: Optional[ifcopenshell.entity_instance] = None,
) -> ifcopenshell.entity_instance:
    placement = ifc.create_entity(
        "IfcAxis2Placement3D",
        Location=ifc.create_entity("IfcCartesianPoint", Coordinates=origin),
        Axis=ifc.create_entity("IfcDirection", DirectionRatios=(0.0, 0.0, 1.0)),
        RefDirection=ifc.create_entity("IfcDirection", DirectionRatios=x_dir),
    )
    return ifc.create_entity("IfcLocalPlacement", PlacementRelTo=relative_to, RelativePlacement=placement)


def export_model_to_ifc(model: ScanToBimModel, output_path: str | Path) -> Path:
    """Exports a ScanToBimModel to an IFC4 file using IfcOpenShell."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ifc = ifcopenshell.api.run("project.create_file", version="IFC4")
    project = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcProject", name="ScanToBIM")
    ifcopenshell.api.run("unit.assign_unit", ifc, length={"is_metric": True, "raw": "METERS"})

    model_ctx = ifcopenshell.api.run("context.add_context", ifc, context_type="Model")
    body_ctx = ifcopenshell.api.run(
        ifc,
        "context.add_context",
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=model_ctx,
    ) if False else ifcopenshell.api.run(
        "context.add_context",
        ifc,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=model_ctx,
    )

    site = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcSite", name="Site")
    building = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcBuilding", name="Building")
    ifcopenshell.api.run("aggregate.assign_object", ifc, products=[site], relating_object=project)
    ifcopenshell.api.run("aggregate.assign_object", ifc, products=[building], relating_object=site)

    # 1. Storeys
    storey_map: Dict[str, ifcopenshell.entity_instance] = {}
    for lvl in model.levels:
        storey = ifcopenshell.api.run(
            "root.create_entity",
            ifc,
            ifc_class="IfcBuildingStorey",
            name=lvl.name,
        )
        storey.Elevation = float(lvl.elevation)
        storey.ObjectPlacement = _local_placement(ifc, (0.0, 0.0, float(lvl.elevation)))
        ifcopenshell.api.run("aggregate.assign_object", ifc, products=[storey], relating_object=building)
        storey_map[lvl.id] = storey

    default_storey = next(iter(storey_map.values()), None)
    if default_storey is None:
        default_storey = ifcopenshell.api.run(
            "root.create_entity", ifc, ifc_class="IfcBuildingStorey", name="Level 1"
        )
        default_storey.Elevation = 0.0
        default_storey.ObjectPlacement = _local_placement(ifc, (0.0, 0.0, 0.0))
        ifcopenshell.api.run("aggregate.assign_object", ifc, products=[default_storey], relating_object=building)

    # 2. Walls & their Openings / Doors / Windows
    for wall in model.walls:
        storey = storey_map.get(wall.base_level_id, default_storey)
        u_dir, wall_len = _unit_dir_and_length(wall.centerline.start_point, wall.centerline.end_point)
        if wall_len < 1e-4:
            continue

        ifc_wall = ifcopenshell.api.run(
            "root.create_entity",
            ifc,
            ifc_class="IfcWall",
            name=wall.id,
        )
        wall_origin = (
            float(wall.centerline.start_point[0]),
            float(wall.centerline.start_point[1]),
            0.0,
        )
        ifc_wall.ObjectPlacement = _local_placement(
            ifc,
            origin=wall_origin,
            x_dir=(float(u_dir[0]), float(u_dir[1]), 0.0),
            relative_to=storey.ObjectPlacement,
        )
        ifc_wall.Representation = _create_box_representation(
            ifc,
            body_ctx,
            length=wall_len,
            thickness=wall.thickness,
            height=wall.unconnected_height,
        )
        ifcopenshell.api.run("spatial.assign_container", ifc, products=[ifc_wall], relating_structure=storey)

        # Openings, Doors, Windows
        for op in wall.openings:
            ifc_opening = ifcopenshell.api.run(
                "root.create_entity",
                ifc,
                ifc_class="IfcOpeningElement",
                name=f"{wall.id}_{op.id}",
            )
            op_origin = (float(op.offset_from_start), 0.0, float(op.sill_height))
            ifc_opening.ObjectPlacement = _local_placement(
                ifc,
                origin=op_origin,
                relative_to=ifc_wall.ObjectPlacement,
            )
            ifc_opening.Representation = _create_box_representation(
                ifc,
                body_ctx,
                length=op.width,
                thickness=wall.thickness + 0.04,
                height=op.height,
            )
            ifc.create_entity(
                "IfcRelVoidsElement",
                GlobalId=ifcopenshell.guid.new(),
                RelatingBuildingElement=ifc_wall,
                RelatedOpeningElement=ifc_opening,
            )

            if op.category == "Door":
                ifc_fill = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcDoor", name=op.id)
                ifc_fill.OverallHeight = float(op.height)
                ifc_fill.OverallWidth = float(op.width)
            elif op.category == "Window":
                ifc_fill = ifcopenshell.api.run("root.create_entity", ifc, ifc_class="IfcWindow", name=op.id)
                ifc_fill.OverallHeight = float(op.height)
                ifc_fill.OverallWidth = float(op.width)
            else:
                continue

            ifc_fill.ObjectPlacement = _local_placement(
                ifc,
                origin=(0.0, 0.0, 0.0),
                relative_to=ifc_opening.ObjectPlacement,
            )
            ifc_fill.Representation = _create_box_representation(
                ifc,
                body_ctx,
                length=op.width,
                thickness=max(0.05, wall.thickness * 0.5),
                height=op.height,
            )
            ifc.create_entity(
                "IfcRelFillsElement",
                GlobalId=ifcopenshell.guid.new(),
                RelatingOpeningElement=ifc_opening,
                RelatedBuildingElement=ifc_fill,
            )
            ifcopenshell.api.run("spatial.assign_container", ifc, products=[ifc_fill], relating_structure=storey)

    # 3. Slabs (Floors)
    for fl in model.floors:
        if len(fl.boundary) < 3:
            continue
        storey = storey_map.get(fl.level_id, default_storey)
        ifc_slab = ifcopenshell.api.run(
            "root.create_entity",
            ifc,
            ifc_class="IfcSlab",
            name=fl.id,
        )
        ifc_slab.PredefinedType = "FLOOR"
        ifc_slab.ObjectPlacement = _local_placement(
            ifc,
            origin=(0.0, 0.0, 0.0),
            relative_to=storey.ObjectPlacement,
        )
        ifc_slab.Representation = _create_slab_representation(
            ifc,
            body_ctx,
            boundary=fl.boundary,
            thickness=fl.thickness,
        )
        ifcopenshell.api.run("spatial.assign_container", ifc, products=[ifc_slab], relating_structure=storey)

    ifc.write(str(path))
    return path
