# Automated Scan-to-BIM: System Architecture & Technical Specification

## 1. Architectural Philosophy: Geometry First, Native BIM Second

The system is designed with strict modular cleanroom separation between the **Point Cloud Processing Engine (Python)** and the **Native Revit Generator (C# .NET)**.

```
+-------------------------------------------------------------+
|                ASTM E57 Point Cloud Scan                     |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|  Stage 1: Ingestion & Out-of-Core Chunk Streaming           |
|  - Cartesian & Spherical Coordinate Unification             |
|  - Header & Scanner Station Pose Matrix Extraction          |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|  Stage 2: Deterministic Preprocessing                       |
|  - Memory-bounded Voxel Grid Downsampling                   |
|  - Statistical Outlier Removal (SOR Filtering)              |
|  - PCA Surface Normal Estimation                            |
|  - Multi-Station Alignment & ICP Registration               |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|  Stage 3: Architectural & Structural Recognition Engine     |
|  - Story Levels: Z-Histogram Peak Detection                 |
|  - Walls: Iterative 2D RANSAC + Dual-Face Pairing           |
|  - Curved Walls: 2D RANSAC Circular Arc Fitting             |
|  - Openings: 2D Wall Occupancy Grid Slicing (Doors/Windows) |
|  - Floors & Ceilings: Horizontal Slabs + Convex Hull Loops  |
|  - Rooms: Planar Graph Half-Edge Polygonization             |
|  - Structural Columns: Vertical Axial Clustering + Profile  |
|  - Structural Beams: Sub-Slab Longitudinal Axis Fitting     |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|  Stage 4: Automated Quality Verification (USIBD LOA)        |
|  - 3D Point-to-Surface Orthogonal Deviation Analysis        |
|  - Wall RMSE, Floor Planarity, Mean/P95 Deviation          |
|  - Quality Grade Assignment (LOA 10 through LOA 50)         |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|  Standard Intermediate JSON Exchange Schema (v1.0.0)        |
|  - ScanToBimModel.json (Draft-07 Compliant)                 |
+-------------------------------------------------------------+
                              |
                              v
+-------------------------------------------------------------+
|  Stage 5: Native Revit Add-in (.NET Framework 4.8 / .NET 8) |
|  - LevelFactory: Level.Create / Level Matching              |
|  - WallFactory: Linear & Arc Native Wall.Create             |
|  - FloorFactory: CurveLoop Floor.Create                     |
|  - FamilyInstanceFactory: Columns, Hosted Doors & Windows   |
|  - RoomFactory: doc.Create.NewRoom Centroid Placement       |
|  - DirectShapeFactory: Non-parametric Mesh Fallback         |
+-------------------------------------------------------------+
```

---

## 2. Deep Dive into Algorithmic Components

### A. Level Detection (`recognition/architectural/levels.py`)
Computes a discrete density histogram along the Z-axis with configurable bin widths (default 5 cm). Peak detection isolates building story floor slabs ($Z_{\text{floor}}$) and ceilings ($Z_{\text{ceiling}}$), sorting elevations and calculating story heights.

### B. Dual-Face Wall Pairing (`recognition/architectural/walls.py`)
In physical laser scans, walls are captured as two opposing parallel faces separated by thickness $t$.
- Iterative 2D RANSAC isolates planar face lines.
- Opposing candidate faces with matching orientation ($|\mathbf{u}_1 \cdot \mathbf{u}_2| \ge 0.96$) and physical gap ($0.08\text{ m} \le \text{gap} \le 0.45\text{ m}$) are paired.
- Centerline is computed as the exact mid-axis:
  $$\mathbf{C} = \frac{\mathbf{o}_1 + \mathbf{o}_2}{2} + t \mathbf{u}$$
- Measured thickness is stored directly on the wall provenance. If only a single face was observed (occluded side), nominal default thickness (20 cm) is assigned with `thickness_measured = False`.

### C. Curved Wall Support
Points remaining after planar extraction are subjected to circular RANSAC fitting:
$$\| (x - x_c, y - y_c) \| = R$$
Extracts arc center $(x_c, y_c)$, radius $R$, start point, end point, and midpoint for native Revit `Arc.Create(start, end, mid)`.

### D. Enclosed Room Extraction (`recognition/architectural/spaces.py`)
Wall centerlines form a planar straight-line graph.
- All pairwise wall intersection points are computed and sorted.
- Directed half-edges are sorted by polar angle at each vertex.
- Leftmost-turn cycle tracing extracts all enclosed 2D polygonal faces.
- Shoelace formula calculates signed area and centroid. Positive area faces with $\text{area} \ge 1.5\text{ m}^2$ are classified as interior rooms and spaces.

### E. Openings Detection (`recognition/architectural/openings.py`)
Projects wall points onto a 2D local occupancy grid $(U, Z)$. Missing point clusters bounded by lintel and jamb points indicate doors and windows. Sill elevation distinguishing:
- Floor-level sill ($Z_{\text{sill}} < 0.25\text{ m}$) $\implies$ **Door**.
- Elevated sill ($Z_{\text{sill}} \ge 0.40\text{ m}$) $\implies$ **Window**.

### F. Quality Verification (`quality/deviation.py` & `reports.py`)
Measures exact orthogonal point-to-surface distance $d_i$ across all reconstructed elements:
$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N d_i^2}$$
Assigns quality grades:
- **Grade A (LOA 40-50):** $\text{RMSE} \le 5\text{ mm}$ (Sub-centimeter BIM).
- **Grade B (LOA 30):** $5\text{ mm} < \text{RMSE} \le 15\text{ mm}$.
- **Grade C (LOA 20):** $15\text{ mm} < \text{RMSE} \le 25\text{ mm}$.
- **Grade D (LOA 10):** $\text{RMSE} > 25\text{ mm}$.
