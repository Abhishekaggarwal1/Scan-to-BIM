# Automated Scan-to-BIM: E57 Point Cloud to Native Revit BIM

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.10-3.13](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Revit: 2024 | 2025 | 2026](https://img.shields.io/badge/Revit-2024%20%7C%202025%20%7C%202026-orange.svg)](https://www.autodesk.com/products/revit/overview)
[![.NET: net48 | net8.0](https://img.shields.io/badge/.NET-net48%20%7C%20net8.0--windows-purple.svg)](https://dotnet.microsoft.com/)
[![Tests: 12 Passed](https://img.shields.io/badge/Tests-12%20Passed-brightgreen.svg)](tests/)

**Automated Scan-to-BIM** is an independent, standalone, fully automated software application that converts raw ASTM E57 3D terrestrial laser scans into accurate, editable, native Autodesk Revit BIM models.

The system uses a **deterministic geometry-first approach** (RANSAC, DBSCAN, PCA, SVD, and planar graph half-edge polygonization) to reconstruct building elements with exact physical dimensions, and exports a standardized JSON intermediate representation consumed by a multi-target native Revit Add-in.

---

## Table of Contents

- [Reconstructed Building Elements](#reconstructed-building-elements)
- [System Architecture](#system-architecture)
- [Prerequisites & System Requirements](#prerequisites--system-requirements)
- [Installation Guide](#installation-guide)
  - [1. Python Processing Engine](#1-python-processing-engine)
  - [2. Multi-Target Revit Add-in Compilation](#2-multi-target-revit-add-in-compilation)
  - [3. Deploying the Add-in to Autodesk Revit](#3-deploying-the-add-in-to-autodesk-revit)
- [How to Use the Pipeline](#how-to-use-the-pipeline)
  - [Step 1: Process Point Clouds via CLI](#step-1-process-point-clouds-via-cli)
  - [Step 2: Generate Native BIM Model in Autodesk Revit](#step-2-generate-native-bim-model-in-autodesk-revit)
  - [Step 3: Inspect Traceability & Quality Metadata](#step-3-inspect-traceability--quality-metadata)
- [Quality Assurance & Accuracy Verification](#quality-assurance--accuracy-verification)
- [Intermediate JSON Exchange Schema](#intermediate-json-exchange-schema)
- [Running Tests & Benchmarks](#running-tests--benchmarks)
- [Repository Structure](#repository-structure)
- [Strict Independence & Licensing](#strict-independence--licensing)

---

## Reconstructed Building Elements

The application recognizes and reconstructs building elements into native Revit families—**not** static visualization meshes:

### Architectural Components
- **Linear Walls:** Reconstructed via iterative 2D RANSAC planar face detection paired with opposing dual-face analysis to calculate the exact physical wall thickness and centerline axis.
- **Curved (Arc) Walls:** Reconstructed via 2D circumcircle RANSAC fitting ($1.0\text{ m} \le R \le 15.0\text{ m}$) producing native Revit `Arc` walls.
- **Wall Corner Snapping:** Automatically aligns and connects L-, T-, and X-wall intersections.
- **Doors & Windows:** Extracted via 2D local occupancy grid slicing with lintel and sill height validation.
- **Floors & Slabs:** Extracted from horizontal planar point clusters bounded by 2D convex hull loops.
- **Ceilings:** Identified at story clearance elevations.
- **Enclosed Rooms & Spaces:** Extracted via planar straight-line graph half-edge polygonization, computing exact net floor area ($m^2$), perimeter ($m$), and centroid coordinates for native Revit room placement.

### Structural Components
- **Structural Columns:** Vertical axial clustering supporting both rectangular ($W \times D$) and circular ($\varnothing$) cross-sections.
- **Structural Beams:** Longitudinal horizontal axis tracking below slab elevations.
- **DirectShape Fallbacks:** Applied strictly as an explicit fallback for unclassified or organic geometries that cannot be mapped to standard parametric families.

---

## System Architecture

The pipeline follows a cleanroom decoupled architecture separating computational geometry in Python from model generation in C#:

```
+-----------------------------------------------------------------------------------+
|                            ASTM E57 Point Cloud Scan                              |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| Layer 1: E57 Ingestion & Out-of-Core Chunk Streaming                              |
| - Cartesian & Spherical coordinate parsing (pye57 / libE57Format)                 |
| - Scanner pose matrices & origin transformations                                  |
| - Chunked generator streaming for 50M+ point clouds                               |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| Layer 2: Deterministic Preprocessing                                              |
| - Memory-bounded hash map voxel grid downsampling                                 |
| - Statistical Outlier Removal (SOR noise cleaning)                                |
| - PCA surface normal estimation                                                   |
| - Multi-station alignment & Point-to-Point ICP registration                        |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| Layer 3 & 4: Architectural & Structural Recognition                               |
| - Story Levels: Z-histogram peak detection                                        |
| - Dual-Face Wall Pairing: Solves physical wall thickness from opposing face planes|
| - Curved Wall Detection: 2D circular arc RANSAC fitting                           |
| - Openings: 2D occupancy grid void analysis (Doors vs. Windows)                   |
| - Rooms & Spaces: Planar graph face polygonization (Shoelace area & centroid)     |
| - Structural Columns & Beams: Vertical/horizontal axial PCA clustering            |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| Layer 5: Automated Quality Assurance (USIBD LOA Verification)                     |
| - Point-to-surface orthogonal distance evaluation across all elements             |
| - Wall RMSE (mm), P95 deviation (mm), and confidence scoring                      |
| - Quality Grade assignment: Grade A (LOA 40/50), Grade B, Grade C, Grade D       |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| Layer 6: Standard Intermediate JSON Exchange (ScanToBimModel.json v1.0.0)        |
| - Strict JSON Schema Draft-07 specification                                       |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| Layer 7: Autodesk Revit Native Multi-Target Add-in (.NET 4.8 / .NET 8)            |
| - LevelFactory: Level.Create                                                      |
| - WallFactory: Linear Line & Curved Arc Wall.Create with matched thickness        |
| - FloorFactory: Floor.Create with CurveLoops                                      |
| - FamilyInstanceFactory: Hosted doors, windows, and structural columns            |
| - RoomFactory: doc.Create.NewRoom at centroid UV                                  |
| - DirectShapeFactory: TessellatedShapeBuilder fallback                            |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
|                    Native Editable Autodesk Revit BIM Project                     |
+-----------------------------------------------------------------------------------+
```

---

## Prerequisites & System Requirements

- **Operating System:** Windows 10 or Windows 11 (64-bit).
- **Python:** Python 3.10 to 3.13 (64-bit).
- **.NET SDK:** Microsoft .NET 8.0 SDK (required to build both `net48` and `net8.0-windows` targets).
- **Autodesk Revit:** Revit 2024 (.NET Framework 4.8), Revit 2025 (.NET 8), or Revit 2026 (.NET 8).

---

## Installation Guide

### 1. Python Processing Engine

Clone the repository and configure the virtual environment:

```powershell
# 1. Clone the repository
git clone https://github.com/Abhishekaggarwal1/Scan-to-BIM.git
cd Scan-to-BIM

# 2. Create and activate a Python virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade build tools and install the package in editable mode
pip install --upgrade pip setuptools wheel
pip install -e .
```

### 2. Multi-Target Revit Add-in Compilation

The C# Revit Add-in uses SDK-style multi-targeting (`net48;net8.0-windows`) and decoupled NuGet references (`Nice3point.Revit.Api`). It can be compiled on any development machine without needing a local Revit installation:

```powershell
dotnet build revit/ScanToBimRevit/ScanToBimRevit.csproj -c Release
```

This compiles two distinct target assemblies:
- **Revit 2024:** `revit/ScanToBimRevit/bin/Release/net48/ScanToBimRevit.dll`
- **Revit 2025 / 2026:** `revit/ScanToBimRevit/bin/Release/net8.0-windows/ScanToBimRevit.dll`

### 3. Deploying the Add-in to Autodesk Revit

Copy the add-in manifest to the Autodesk Revit Addins folder:

1. Locate the Revit Addins directory:
   - **Revit 2024:** `%APPDATA%\Autodesk\Revit\Addins\2024\`
   - **Revit 2025:** `%APPDATA%\Autodesk\Revit\Addins\2025\`
   - **Revit 2026:** `%APPDATA%\Autodesk\Revit\Addins\2026\`

2. Copy `revit/ScanToBimRevit/ScanToBimRevit.addin` into that directory.

3. Edit the copied `.addin` file so that `<Assembly>` points to the absolute path of your compiled DLL:
   ```xml
   <!-- For Revit 2024 -->
   <Assembly>D:\python\BIM Scan\revit\ScanToBimRevit\bin\Release\net48\ScanToBimRevit.dll</Assembly>

   <!-- For Revit 2025 or 2026 -->
   <Assembly>D:\python\BIM Scan\revit\ScanToBimRevit\bin\Release\net8.0-windows\ScanToBimRevit.dll</Assembly>
   ```

---

## How to Use the Pipeline

### Step 1: Process Point Clouds via CLI

Run the automated Scan-to-BIM reconstruction pipeline from the terminal.

#### Processing a Real E57 Laser Scan:
```powershell
scan-to-bim --input "path\to\building_scan.e57" --output "output\ScanToBimModel.json" --report "output\QualityReport.json" --voxel-size 0.05
```

#### Processing with Curved Wall Detection Enabled:
```powershell
scan-to-bim --input "path\to\scan.e57" --output "output\ScanToBimModel.json" --report "output\QualityReport.json" --curved
```

#### Running on Calibrated Synthetic Benchmark:
```powershell
scan-to-bim --synthetic --output "output\FullBimModel.json" --report "output\FullQualityReport.json"
```

CLI Arguments Reference:
- `--input`, `-i`: Path to the input `.e57` point cloud file.
- `--output`, `-o`: Destination path for the reconstructed `ScanToBimModel.json` (default: `output/ScanToBimModel.json`).
- `--report`, `-r`: Destination path for the quality assurance report (default: `output/QualityReport.json`).
- `--voxel-size`: Resolution of 3D voxel downsampling in meters (default: `0.05` = 5 cm).
- `--curved`: Enables circular arc detection for curved walls (default: `False`).
- `--synthetic`: Generates an internal calibrated multi-room building scan with sensor noise for testing.

---

### Step 2: Generate Native BIM Model in Autodesk Revit

1. Launch **Autodesk Revit** (2024, 2025, or 2026).
2. Open a new or existing Revit project using any Architectural template.
3. In the top ribbon bar, switch to the **Scan to BIM** tab.
4. Click the **Import Model** button.
5. In the file browser dialog, select the `ScanToBimModel.json` file generated in Step 1.
6. The add-in executes a single transaction (`Import Scan-to-BIM Model`):
   - Creates or matches building **Levels**.
   - Generates native **Walls** with matching wall types, measured thickness, and corner snapping.
   - Generates native **Curved Walls** using Revit `Arc` curves.
   - Generates native **Floors & Slabs** using boundary `CurveLoop`s.
   - Places native hosted **Doors** and **Windows** at detected offsets and sill heights.
   - Places native **Structural Columns**.
   - Places native Revit **Rooms & Spaces** at each enclosed room's centroid with calculated area and perimeter.
   - Creates **DirectShape** objects for any unclassified geometries.
7. A completion summary dialog displays the count of all generated elements.

---

### Step 3: Inspect Traceability & Quality Metadata

Every element generated by the add-in includes full traceability back to the source point cloud:

1. Select any generated wall, room, or element in the Revit 3D or floorplan view.
2. In the **Properties Palette**, inspect the `Comments` parameter:
   ```text
   [Scan-to-BIM] ID: wall-001 | MeasuredThick: True | RMSE: 2.8mm | Conf: 96%
   [Scan-to-BIM] Area: 48.0 m² | Perimeter: 28.0 m | Conf: 96%
   ```
This provides auditability for BIM managers and surveyors without modifying proprietary Revit schemas.

---

## Quality Assurance & Accuracy Verification

The pipeline incorporates an automated verification engine aligned with **USIBD (U.S. Institute of Building Documentation) Level of Accuracy (LOA)** standards:

- **Metric Calculation:** For every reconstructed element, the original scan points are orthogonally projected onto the element surface to compute exact point-to-surface deviations and Root-Mean-Square Error (RMSE):
  $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N d_i^2}$$
- **Quality Grading Matrix:**
  - **Grade A (LOA 40 / 50):** $\text{RMSE} \le 5\text{ mm}$ (Sub-centimeter precision).
  - **Grade B (LOA 30):** $5\text{ mm} < \text{RMSE} \le 15\text{ mm}$.
  - **Grade C (LOA 20):** $15\text{ mm} < \text{RMSE} \le 25\text{ mm}$.
  - **Grade D (LOA 10):** $\text{RMSE} > 25\text{ mm}$ (Flags geometry for manual inspection).

Sample Output from `QualityReport.json`:
```json
{
  "modelVersion": "1.0.0",
  "sourceFile": "synthetic_building_scan.e57",
  "totalWallsEvaluated": 4,
  "meanWallRmseMm": 2.88,
  "p95WallRmseMm": 2.98,
  "maxWallRmseMm": 3.12,
  "overallQualityGrade": "Grade A (High Accuracy / LOA 30)",
  "wallDetails": [
    {
      "wallId": "wall-001",
      "length": 8.0,
      "thickness": 0.20,
      "rmseMm": 2.85,
      "p95DevMm": 2.95,
      "sampleCount": 1824,
      "confidence": 0.96
    }
  ]
}
```

---

## Intermediate JSON Exchange Schema

The exchange format between the Python geometric pipeline and the Revit Add-in is defined by a formal JSON Schema Draft-07 specification located at:
[`src/scan_to_bim/schemas/scan_to_bim_schema_v1.json`](file:///d:/python/BIM%20Scan/src/scan_to_bim/schemas/scan_to_bim_schema_v1.json)

Key JSON structure:
```json
{
  "version": "1.0.0",
  "metadata": {
    "sourceFile": "building_scan.e57",
    "generatedAt": "2026-11-27T14:12:11Z",
    "units": "meters",
    "totalPointsOriginal": 12500000,
    "totalPointsProcessed": 350000
  },
  "levels": [
    { "id": "level-00", "name": "Level 1", "elevation": 0.0, "confidence": 1.0 }
  ],
  "walls": [
    {
      "id": "wall-001",
      "category": "ArchitecturalWall",
      "baseLevelId": "level-00",
      "unconnectedHeight": 3.0,
      "thickness": 0.20,
      "centerline": {
        "geometryType": "Line",
        "startPoint": [0.0, 0.0, 0.0],
        "endPoint": [8.0, 0.0, 0.0]
      },
      "structural": false,
      "provenance": {
        "thicknessMeasured": true,
        "samplePointsCount": 1824,
        "pointToSurfaceDeviationRmse": 0.0028,
        "confidence": 0.96
      },
      "openings": [
        {
          "id": "op-001",
          "category": "Door",
          "offsetFromStart": 2.5,
          "sillHeight": 0.0,
          "width": 0.90,
          "height": 2.10,
          "confidence": 0.92
        }
      ]
    }
  ],
  "rooms": [
    {
      "id": "room-001",
      "name": "Room 101",
      "levelId": "level-00",
      "center": [4.0, 3.0, 0.0],
      "boundaryPolygon": [[0.0, 0.0], [8.0, 0.0], [8.0, 6.0], [0.0, 6.0]],
      "areaSqm": 48.0,
      "perimeterM": 28.0,
      "confidence": 0.96
    }
  ]
}
```

---

## Running Tests & Benchmarks

The project contains a comprehensive automated test and benchmark suite:

```powershell
# Run the complete test suite (unit tests and benchmarks)
.\.venv\Scripts\pytest tests/ -v -p no:dash

# Run only the multi-room complex benchmark
.\.venv\Scripts\pytest tests/benchmark/ -v -p no:dash
```

Tested & verified test coverage:
1. `test_synthetic_building_generation`: Calibrated multi-wall room generation with sensor noise.
2. `test_preprocessing_downsample_and_clean`: Voxel downsampling and statistical noise removal.
3. `test_streaming_voxel_downsample`: Out-of-core memory-bounded streaming downsampler.
4. `test_multi_scan_registration_icp`: SVD Kabsch rigid alignment and Point-to-Point ICP registration.
5. `test_level_detection`: Z-histogram peak detection for story elevations.
6. `test_wall_extraction`: Dual-face wall pairing and thickness solving.
7. `test_room_and_space_detection`: Planar graph polygonization for room area, perimeter, and centroid.
8. `test_curved_wall_detection`: 2D circumcircle RANSAC arc wall extraction.
9. `test_floors_and_ceilings_extraction`: Horizontal planar slab extraction and boundary loops.
10. `test_quality_assurance_evaluation`: Point-to-surface RMSE and USIBD LOA grading.
11. `test_end_to_end_pipeline_and_json_export`: End-to-end model reconstruction and schema compliance.
12. `test_multi_room_pipeline_benchmark`: Multi-room complex floorplan benchmark evaluating runtime throughput ($> 50,000$ pts/sec).

---

## Repository Structure

```
Scan-to-BIM/
├── docs/                                 # Comprehensive documentation
│   ├── architecture.md                   # Detailed algorithmic specification
│   ├── installation.md                   # Environment and build setup
│   └── revit_setup.md                    # Revit Add-in installation and usage
├── revit/
│   └── ScanToBimRevit/                   # C# Multi-target Revit Add-in
│       ├── App.cs                        # Ribbon UI setup & tab initialization
│       ├── Command.cs                    # Transaction executor & model importer
│       ├── ScanToBimRevit.addin          # Revit Add-in manifest file
│       ├── ScanToBimRevit.csproj         # SDK-style project (net48;net8.0-windows)
│       ├── Factories/                    # Revit Native Element Builders
│       │   ├── LevelFactory.cs           # Native Level.Create
│       │   ├── WallFactory.cs            # Linear & Arc native Wall.Create
│       │   ├── FloorFactory.cs           # Native Floor.Create with CurveLoops
│       │   ├── FamilyInstanceFactory.cs  # Columns, hosted doors & windows
│       │   ├── RoomFactory.cs            # Native Room creation at centroid
│       │   └── DirectShapeFactory.cs     # TessellatedShapeBuilder fallback
│       └── Models/
│           └── ScanToBimModel.cs         # JSON DTO deserialization models
├── src/
│   └── scan_to_bim/                      # Python Computational Geometry Engine
│       ├── bim/                          # Intermediate representation
│       │   ├── models.py                 # Dataclasses matching Schema v1.0
│       │   └── json_export.py            # JSON serialization utilities
│       ├── datasets/
│       │   └── synthetic/generator.py    # Calibrated synthetic scan generator
│       ├── e57/                          # ASTM E57 Ingestion & Streaming
│       │   ├── reader.py                 # Chunked & multi-scan streaming
│       │   ├── metadata.py               # Header & pose dataclasses
│       │   └── coordinates.py            # Coordinate transformations
│       ├── geometry/
│       │   └── intersections.py          # Line intersection & wall corner snapping
│       ├── pipeline/
│       │   └── orchestrator.py           # End-to-end pipeline & CLI
│       ├── preprocessing/                # Filtering & Registration
│       │   ├── downsampling.py           # Voxel grid & out-of-core streaming
│       │   ├── cleaning.py               # Statistical outlier removal
│       │   ├── normals.py                # PCA normal estimation
│       │   └── registration.py           # ICP multi-scan alignment
│       ├── quality/                      # Quality Assurance Engine
│       │   ├── deviation.py              # 3D orthogonal point-to-surface distance
│       │   └── reports.py                # RMSE & USIBD LOA grading
│       ├── recognition/                  # Element Recognition
│       │   ├── architectural/            # Architectural extraction
│       │   │   ├── levels.py             # Z-histogram story detector
│       │   │   ├── walls.py              # Dual-face pairing & curved arc RANSAC
│       │   │   ├── openings.py           # 2D occupancy grid void detection
│       │   │   ├── floors.py             # Floor slab convex hull
│       │   │   ├── ceilings.py           # Ceiling plane extraction
│       │   │   └── spaces.py             # Planar graph room polygonization
│       │   └── structural/               # Structural extraction
│       │       ├── columns.py            # Rectangular & circular column fitting
│       │       └── beams.py              # Longitudinal beam axis fitting
│       └── schemas/
│           └── scan_to_bim_schema_v1.json# JSON Schema Draft-07 specification
├── tests/                                # Automated Test Suite
│   ├── test_synthetic_scan.py            # Unit tests for all recognition stages
│   └── benchmark/
│       └── test_multi_room_benchmark.py  # Throughput & accuracy benchmarks
├── pyproject.toml                        # Project configuration & dependencies
├── README.md                             # Project overview & documentation
└── .gitignore                            # Standard gitignore (Python, .NET, E57)
```

---

## Strict Independence & Licensing

- **Strict Project Independence:** This project is completely standalone. It has no external submodules, no proprietary personal dependencies, and no linkages to external private repositories.
- **No Cloud AI / Subscription Lock-in:** All geometric reconstruction algorithms (RANSAC, DBSCAN, PCA, SVD, Half-Edge traversal) run 100% locally and deterministically.
- **Licensing:** Released under the [MIT License](LICENSE). Third-party libraries (`pye57`, `open3d`, `scipy`, `numpy`, `scikit-learn`, `Nice3point.Revit.Api`) are used strictly under permissible open-source licenses (MIT, Apache 2.0, BSD-3-Clause).
