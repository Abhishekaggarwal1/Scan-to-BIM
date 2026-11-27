# Automated Scan-to-BIM: E57 Point Cloud to Native Revit BIM

Automated Scan-to-BIM is an independent, standalone engineering application that converts raw ASTM E57 3D laser-scan point clouds into structured, editable, native Autodesk Revit BIM models.

---

## Key Features

- **Direct E57 Ingestion:** Robust extraction of Cartesian coordinates, scan headers, scanner sensor poses, and transformation matrices.
- **Deterministic Geometry-First Pipeline:** 
  - Voxel downsampling and statistical noise removal.
  - Histogram-based story level extraction and ceiling/floor plane separation.
  - 2D orthographic slicing with RANSAC line fitting and dual-face wall pairing for exact thickness determination.
  - Occlusion-aware door and window opening detection with lintel/sill verification.
  - Structural column axial fitting and beam orientation tracking.
- **Topology & Relationship Engine:** Resolves wall-to-wall intersections (L-, T-, and X-junctions), binds walls to levels, and associates hosted openings.
- **Intermediate Versioned Schema (`ScanToBimModel` JSON v1.0):** Clean decoupling between Python computational geometry processing and Revit API execution.
- **Native Revit Add-in:** Generates editable native Revit elements (`Level.Create`, `Wall.Create`, `Floor.Create`, `FamilyInstance`) across Revit 2024 (.NET Framework 4.8) and Revit 2025/2026 (.NET 8 CoreCLR).
- **Quality Assurance & Verification:** Automated point-to-surface deviation, RMSE reporting, and confidence scoring.

---

## Architecture Overview

```
[ ASTM E57 File ]
        │
        ▼
Layer 1: E57 Ingestion & Coordinate Transformation
        │
        ▼
Layer 2: Preprocessing (Voxel Grid & Noise Filtering)
        │
        ▼
Layer 3 & 4: Level Detection & Architectural Wall Extraction
        │
        ▼
Layer 5 & 6: Topology Snapping & Deviation Scoring
        │
        ▼
Layer 7: Intermediate JSON Model (ScanToBimModel.json)
        │
        ▼
Revit C# Multi-target Add-in (.NET 4.8 / .NET 8)
        │
        ▼
[ Native Editable Revit Model (.rvt) ]
```

---

## Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install dependencies
pip install -e .
```

### 2. Run Pipeline

```bash
python -m scan_to_bim.pipeline.orchestrator --input path/to/scan.e57 --output output/ScanToBimModel.json
```

### 3. Build Revit Add-in

Open `revit/ScanToBimRevit/ScanToBimRevit.csproj` with Visual Studio or build with the .NET CLI:

```bash
dotnet build revit/ScanToBimRevit/ScanToBimRevit.csproj -c Release
```
