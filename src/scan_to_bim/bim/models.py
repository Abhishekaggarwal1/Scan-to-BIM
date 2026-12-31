"""Data structures for the intermediate Scan-to-BIM representation."""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Dict, Any


@dataclass
class CoordinateSystem:
    origin: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation_matrix: List[List[float]] = field(
        default_factory=lambda: [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


@dataclass
class ScanMetadata:
    source_file: str
    generated_at: str
    units: str = "meters"
    coordinate_system: CoordinateSystem = field(default_factory=CoordinateSystem)
    total_points_original: int = 0
    total_points_processed: int = 0


@dataclass
class Level:
    id: str
    name: str
    elevation: float  # in meters
    confidence: float = 1.0


@dataclass
class Centerline:
    start_point: List[float]  # [x, y, z]
    end_point: List[float]    # [x, y, z]
    geometry_type: str = "Line"  # "Line" or "Arc"
    mid_point: Optional[List[float]] = None  # Point on arc for Revit Arc.Create(start, end, mid)
    radius: Optional[float] = None
    center: Optional[List[float]] = None     # [x, y, z] arc center


@dataclass
class Opening:
    id: str
    category: str  # "Door", "Window", "Opening"
    offset_from_start: float
    sill_height: float
    width: float
    height: float
    confidence: float = 0.9


@dataclass
class WallProvenance:
    thickness_measured: bool = True
    sample_points_count: int = 0
    point_to_surface_deviation_rmse: float = 0.0
    confidence: float = 0.95

    @property
    def measurement_status(self) -> str:
        return "validated" if self.thickness_measured else "unverified"


@dataclass
class Wall:
    id: str
    category: str  # "ArchitecturalWall" or "StructuralWall"
    base_level_id: str
    unconnected_height: float
    thickness: float
    centerline: Centerline
    structural: bool = False
    top_level_id: Optional[str] = None
    provenance: WallProvenance = field(default_factory=WallProvenance)
    openings: List[Opening] = field(default_factory=list)


@dataclass
class Column:
    id: str
    base_level_id: str
    height: float
    profile: str  # "Rectangular", "Circular"
    dimensions: List[float]  # [width, depth] or [diameter]
    location: List[float]  # [x, y, z]
    top_level_id: Optional[str] = None
    rotation_z: float = 0.0
    confidence: float = 0.9


@dataclass
class Beam:
    id: str
    level_id: str
    start_point: List[float]
    end_point: List[float]
    profile: str = "Universal"
    dimensions: List[float] = field(default_factory=lambda: [0.3, 0.5])
    confidence: float = 0.85


@dataclass
class Floor:
    id: str
    level_id: str
    elevation: float
    thickness: float = 0.20
    boundary: List[List[float]] = field(default_factory=list)
    confidence: float = 0.95


@dataclass
class Ceiling:
    id: str
    level_id: str
    elevation: float
    boundary: List[List[float]] = field(default_factory=list)
    confidence: float = 0.90


@dataclass
class Room:
    id: str
    name: str
    level_id: str
    center: List[float]  # [x, y, z] for Revit room placement
    boundary_polygon: List[List[float]] = field(default_factory=list)  # [[x, y], ...]
    area_sqm: float = 0.0
    perimeter_m: float = 0.0
    confidence: float = 0.95


@dataclass
class DirectShapeFallback:
    id: str
    category: str = "GenericModel"  # BuiltInCategory name (e.g. GenericModel, StructuralFraming)
    level_id: Optional[str] = None
    bounding_box_min: List[float] = field(default_factory=list)
    bounding_box_max: List[float] = field(default_factory=list)
    mesh_vertices: List[List[float]] = field(default_factory=list)
    mesh_triangles: List[List[int]] = field(default_factory=list)
    confidence: float = 0.70


@dataclass
class ScanToBimModel:
    version: str = "1.0.0"
    metadata: ScanMetadata = field(default_factory=lambda: ScanMetadata(source_file="", generated_at=""))
    levels: List[Level] = field(default_factory=list)
    walls: List[Wall] = field(default_factory=list)
    columns: List[Column] = field(default_factory=list)
    beams: List[Beam] = field(default_factory=list)
    floors: List[Floor] = field(default_factory=list)
    ceilings: List[Ceiling] = field(default_factory=list)
    rooms: List[Room] = field(default_factory=list)
    direct_shapes: List[DirectShapeFallback] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert the BIM model to a dictionary suitable for JSON serialization."""
        return {
            "version": self.version,
            "metadata": {
                "sourceFile": self.metadata.source_file,
                "generatedAt": self.metadata.generated_at,
                "units": self.metadata.units,
                "coordinateSystem": {
                    "origin": self.metadata.coordinate_system.origin,
                    "rotationMatrix": self.metadata.coordinate_system.rotation_matrix,
                },
                "totalPointsOriginal": self.metadata.total_points_original,
                "totalPointsProcessed": self.metadata.total_points_processed,
            },
            "levels": [
                {
                    "id": lvl.id,
                    "name": lvl.name,
                    "elevation": round(lvl.elevation, 4),
                    "confidence": round(lvl.confidence, 4),
                }
                for lvl in self.levels
            ],
            "walls": [
                {
                    "id": w.id,
                    "category": w.category,
                    "baseLevelId": w.base_level_id,
                    "topLevelId": w.top_level_id,
                    "unconnectedHeight": round(w.unconnected_height, 4),
                    "thickness": round(w.thickness, 4),
                    "centerline": {
                        "geometryType": w.centerline.geometry_type,
                        "startPoint": [round(c, 4) for c in w.centerline.start_point],
                        "endPoint": [round(c, 4) for c in w.centerline.end_point],
                        **({"midPoint": [round(c, 4) for c in w.centerline.mid_point]} if w.centerline.mid_point else {}),
                        **({"radius": round(w.centerline.radius, 4)} if w.centerline.radius else {}),
                        **({"center": [round(c, 4) for c in w.centerline.center]} if w.centerline.center else {}),
                    },
                    "structural": w.structural,
                    "status": "validated" if w.provenance.thickness_measured else "unverified",
                    "provenance": {
                        "thicknessMeasured": w.provenance.thickness_measured,
                        "measurementStatus": w.provenance.measurement_status,
                        "samplePointsCount": w.provenance.sample_points_count,
                        "pointToSurfaceDeviationRmse": round(w.provenance.point_to_surface_deviation_rmse, 4),
                        "confidence": round(w.provenance.confidence, 4),
                    },
                    "openings": [
                        {
                            "id": op.id,
                            "category": op.category,
                            "offsetFromStart": round(op.offset_from_start, 4),
                            "sillHeight": round(op.sill_height, 4),
                            "width": round(op.width, 4),
                            "height": round(op.height, 4),
                            "confidence": round(op.confidence, 4),
                        }
                        for op in w.openings
                    ],
                }
                for w in self.walls
            ],
            "columns": [
                {
                    "id": col.id,
                    "baseLevelId": col.base_level_id,
                    "topLevelId": col.top_level_id,
                    "height": round(col.height, 4),
                    "profile": col.profile,
                    "dimensions": [round(d, 4) for d in col.dimensions],
                    "location": [round(c, 4) for c in col.location],
                    "rotationZ": round(col.rotation_z, 4),
                    "confidence": round(col.confidence, 4),
                }
                for col in self.columns
            ],
            "beams": [
                {
                    "id": bm.id,
                    "levelId": bm.level_id,
                    "startPoint": [round(c, 4) for c in bm.start_point],
                    "endPoint": [round(c, 4) for c in bm.end_point],
                    "profile": bm.profile,
                    "dimensions": [round(d, 4) for d in bm.dimensions],
                    "confidence": round(bm.confidence, 4),
                }
                for bm in self.beams
            ],
            "floors": [
                {
                    "id": fl.id,
                    "levelId": fl.level_id,
                    "elevation": round(fl.elevation, 4),
                    "thickness": round(fl.thickness, 4),
                    "boundary": [[round(c, 4) for c in pt] for pt in fl.boundary],
                    "confidence": round(fl.confidence, 4),
                }
                for fl in self.floors
            ],
            "ceilings": [
                {
                    "id": cl.id,
                    "levelId": cl.level_id,
                    "elevation": round(cl.elevation, 4),
                    "boundary": [[round(c, 4) for c in pt] for pt in cl.boundary],
                    "confidence": round(cl.confidence, 4),
                }
                for cl in self.ceilings
            ],
            "rooms": [
                {
                    "id": rm.id,
                    "name": rm.name,
                    "levelId": rm.level_id,
                    "center": [round(c, 4) for c in rm.center],
                    "boundaryPolygon": [[round(c, 4) for c in pt] for pt in rm.boundary_polygon],
                    "areaSqm": round(rm.area_sqm, 4),
                    "perimeterM": round(rm.perimeter_m, 4),
                    "confidence": round(rm.confidence, 4),
                }
                for rm in self.rooms
            ],
            "directShapes": [
                {
                    "id": ds.id,
                    "category": ds.category,
                    "levelId": ds.level_id,
                    "boundingBoxMin": [round(c, 4) for c in ds.bounding_box_min],
                    "boundingBoxMax": [round(c, 4) for c in ds.bounding_box_max],
                    "meshVertices": [[round(c, 4) for c in pt] for pt in ds.mesh_vertices],
                    "meshTriangles": ds.mesh_triangles,
                    "confidence": round(ds.confidence, 4),
                }
                for ds in self.direct_shapes
            ],
        }
