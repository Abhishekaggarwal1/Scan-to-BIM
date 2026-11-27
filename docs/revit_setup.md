# Autodesk Revit Add-in: Setup & Operation Manual

## 1. Supported Revit Versions

The Scan-to-BIM Revit Add-in supports:
- **Autodesk Revit 2024** (built on `.NET Framework 4.8`)
- **Autodesk Revit 2025** (built on `.NET 8`)
- **Autodesk Revit 2026** (built on `.NET 8`)

---

## 2. Ribbon Interface

When Revit launches with the add-in installed, a dedicated Ribbon Tab is added:
- **Tab Name:** `Scan to BIM`
- **Panel Name:** `Import`
- **Push Button:** `Import Model` (Icon: Scan-to-BIM logo, Tooltip: *Reconstruct native Revit BIM model from point cloud JSON specification*)

---

## 3. Step-by-Step Workflow

1. **Process Point Cloud:**
   Run the Python pipeline on your E57 file:
   ```powershell
   scan-to-bim --input my_building.e57 --output output/ScanToBimModel.json --report output/QualityReport.json
   ```

2. **Open Autodesk Revit:**
   Open a new or existing Revit project using an Architectural template (Imperial or Metric).

3. **Trigger Add-in Command:**
   - Click the **Scan to BIM** tab on the Revit ribbon.
   - Click **Import Model**.
   - In the Open File Dialog, browse and select `output/ScanToBimModel.json`.

4. **Automated Transaction Execution:**
   The add-in executes a unified transaction (`Import Scan-to-BIM Model`):
   - **Levels:** Matches existing levels by elevation or creates new native `Level`s.
   - **Walls:** Creates native basic walls (`Wall.Create`), matching wall types to the scan-measured physical thickness. Curved walls are created as native `Arc` walls.
   - **Floors:** Creates floor slabs (`Floor.Create`) using the exact boundary polygon loops.
   - **Columns:** Inserts native structural columns (`FamilyInstanceFactory`).
   - **Doors & Windows:** Places hosted family instances inside their respective parent walls at the detected offsets and sill heights.
   - **Rooms:** Places native Revit `Room` objects at each enclosed room's centroid with name, number, and calculated area.
   - **DirectShapes:** Creates explicit DirectShape fallbacks only for unclassified or organic geometries.

5. **Metadata Inspection:**
   Select any generated wall, room, or element in Revit:
   - Check the `Comments` parameter in the Properties Palette.
   - Contains: Element ID, Measured Thickness flag, Point-to-surface RMSE deviation in millimeters, and Reconstruction Confidence.
