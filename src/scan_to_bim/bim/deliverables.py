"""Quantity takeoff (CSV) and 2D DXF floorplan export for ScanToBimModel."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict

from scan_to_bim.bim.models import ScanToBimModel


def export_quantity_schedule_csv(model: ScanToBimModel, output_path: str | Path) -> Path:
    """Exports wall, floor, room, column, and opening quantities to a CSV schedule."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Category", "Id", "LevelId", "Length_m", "Thickness_m", "Height_m", "Area_sqm", "Status"])

        for w in model.walls:
            dx = w.centerline.end_point[0] - w.centerline.start_point[0]
            dy = w.centerline.end_point[1] - w.centerline.start_point[1]
            length = math.hypot(dx, dy)
            area = length * w.unconnected_height
            status = "validated" if w.provenance.thickness_measured else "unverified"
            writer.writerow([
                "Wall", w.id, w.base_level_id,
                f"{length:.3f}", f"{w.thickness:.3f}", f"{w.unconnected_height:.3f}", f"{area:.2f}", status,
            ])
            for op in w.openings:
                writer.writerow([
                    op.category, f"{w.id}_{op.id}", w.base_level_id,
                    f"{op.width:.3f}", "", f"{op.height:.3f}", f"{op.width * op.height:.2f}", "opening",
                ])

        for rm in model.rooms:
            writer.writerow([
                "Room", rm.id, rm.level_id,
                f"{rm.perimeter_m:.3f}", "", "", f"{rm.area_sqm:.2f}", "room",
            ])

        for fl in model.floors:
            writer.writerow([
                "Floor", fl.id, fl.level_id,
                "", f"{fl.thickness:.3f}", "", "", "slab",
            ])

        for col in model.columns:
            writer.writerow([
                "Column", col.id, col.base_level_id,
                "", "", f"{col.height:.3f}", "", col.profile,
            ])

    return path


def export_floorplan_dxf(model: ScanToBimModel, output_path: str | Path) -> Path:
    """Exports 2D wall centerlines and room boundaries to a minimal ASCII DXF file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$INSUNITS", "70", "6",  # meters
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ]

    for w in model.walls:
        layer = "WALLS_VALIDATED" if w.provenance.thickness_measured else "WALLS_UNVERIFIED"
        s = w.centerline.start_point
        e = w.centerline.end_point
        lines.extend([
            "0", "LINE",
            "8", layer,
            "10", f"{s[0]:.4f}",
            "20", f"{s[1]:.4f}",
            "30", f"{s[2]:.4f}",
            "11", f"{e[0]:.4f}",
            "21", f"{e[1]:.4f}",
            "31", f"{e[2]:.4f}",
        ])

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
