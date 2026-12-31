using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using Autodesk.Revit.Attributes;
using Autodesk.Revit.DB;
using Autodesk.Revit.DB.PointClouds;
using Autodesk.Revit.UI;
using Autodesk.Revit.UI.Selection;
using Newtonsoft.Json;
using ScanToBimRevit.Factories;
using ScanToBimRevit.Models;

namespace ScanToBimRevit
{
    internal class PointCloudSelectionFilter : ISelectionFilter
    {
        public bool AllowElement(Element elem) => elem is PointCloudInstance;
        public bool AllowReference(Reference reference, XYZ position) => false;
    }

    [Transaction(TransactionMode.Manual)]
    [Regeneration(RegenerationOption.Manual)]
    public class PointCloudCommand : IExternalCommand
    {
        private const int MaxPointsPerCall = 1_000_000;
        private const double FeetToMeters = 0.3048;
        private const double MinTileSizeFeet = 0.25;

        public Result Execute(ExternalCommandData commandData, ref string message, ElementSet elements)
        {
            var uiApp = commandData.Application;
            var uiDoc = uiApp.ActiveUIDocument;
            var doc = uiDoc?.Document;

            if (uiDoc == null || doc == null)
            {
                message = "No active Revit document opened.";
                return Result.Failed;
            }

            // 1. Let user select a linked PointCloudInstance
            PointCloudInstance? pcInstance;
            try
            {
                Reference picked = uiDoc.Selection.PickObject(
                    ObjectType.Element,
                    new PointCloudSelectionFilter(),
                    "Select a linked RCP PointCloudInstance"
                );
                pcInstance = doc.GetElement(picked) as PointCloudInstance;
            }
            catch (Autodesk.Revit.Exceptions.OperationCanceledException)
            {
                return Result.Cancelled;
            }

            if (pcInstance == null)
            {
                TaskDialog.Show("Error", "Selected element is not a PointCloudInstance.");
                return Result.Failed;
            }

            // 2. Determine bounding box in model coordinates (optionally limited by 3D view Section Box)
            BoundingBoxXYZ? targetBox = null;
            if (doc.ActiveView is View3D view3d && view3d.IsSectionBoxActive)
            {
                var dlg = new TaskDialog("Section Box Active")
                {
                    MainInstruction = "Limit point cloud extraction to the active 3D view's Section Box?",
                    CommonButtons = TaskDialogCommonButtons.Yes | TaskDialogCommonButtons.No
                };
                if (dlg.Show() == TaskDialogResult.Yes)
                {
                    BoundingBoxXYZ sb = view3d.GetSectionBox();
                    Transform sbTf = sb.Transform ?? Transform.Identity;
                    XYZ c0 = sbTf.OfPoint(sb.Min);
                    XYZ c1 = sbTf.OfPoint(sb.Max);
                    targetBox = new BoundingBoxXYZ
                    {
                        Min = new XYZ(Math.Min(c0.X, c1.X), Math.Min(c0.Y, c1.Y), Math.Min(c0.Z, c1.Z)),
                        Max = new XYZ(Math.Max(c0.X, c1.X), Math.Max(c0.Y, c1.Y), Math.Max(c0.Z, c1.Z))
                    };
                }
            }

            if (targetBox == null)
            {
                targetBox = pcInstance.get_BoundingBox(null);
            }

            if (targetBox == null)
            {
                TaskDialog.Show("Error", "Could not determine bounding box for the selected point cloud.");
                return Result.Failed;
            }

            // 3. Extract points in tiles, subdividing any tile that hits the 1,000,000 point limit
            Transform instTransform = pcInstance.GetTotalTransform();
            var extractedMeters = new List<double>();
            CollectPointsInBox(pcInstance, instTransform, targetBox.Min, targetBox.Max, extractedMeters);

            int pointCount = extractedMeters.Count / 3;
            if (pointCount == 0)
            {
                TaskDialog.Show("Scan to BIM", "No points were extracted from the selected region.");
                return Result.Cancelled;
            }

            // 4. Write binary .s2bpts file (meters)
            string workDir = Path.Combine(Path.GetTempPath(), "ScanToBim_" + DateTime.UtcNow.ToString("yyyyMMdd_HHmmss"));
            Directory.CreateDirectory(workDir);
            string binPath = Path.Combine(workDir, "cloud.s2bpts");
            string jsonPath = Path.Combine(workDir, "ScanToBimModel.json");
            string reportPath = Path.Combine(workDir, "QualityReport.json");

            WriteBinaryPoints(binPath, extractedMeters, pointCount);

            // 5. Run Python CLI
            if (!RunScanToBimCli(binPath, jsonPath, reportPath, out string cliError))
            {
                TaskDialog.Show("Scan to BIM - CLI Error", cliError);
                return Result.Failed;
            }

            // 6. Import resulting JSON into Revit in the same coordinates as the linked cloud
            ScanToBimModel? model = JsonConvert.DeserializeObject<ScanToBimModel>(File.ReadAllText(jsonPath));
            if (model == null)
            {
                TaskDialog.Show("Error", "Failed to deserialize Scan-to-BIM JSON output.");
                return Result.Failed;
            }

            using (var transaction = new Transaction(doc, "Reconstruct BIM from RCP Point Cloud"))
            {
                transaction.Start();
                try
                {
                    var levelFactory = new LevelFactory(doc);
                    var levelMap = levelFactory.CreateLevels(model.Levels);

                    var wallFactory = new WallFactory(doc);
                    var wallMap = wallFactory.CreateWalls(model.Walls, levelMap);

                    var floorFactory = new FloorFactory(doc);
                    var floors = floorFactory.CreateFloors(model.Floors, levelMap);

                    var familyFactory = new FamilyInstanceFactory(doc);
                    var columns = familyFactory.CreateColumns(model.Columns, levelMap);
                    var openings = familyFactory.CreateOpenings(model.Walls, wallMap, levelMap);

                    var roomFactory = new RoomFactory(doc);
                    var rooms = roomFactory.CreateRooms(model.Rooms, levelMap);

                    var directShapeFactory = new DirectShapeFactory(doc);
                    var directShapes = directShapeFactory.CreateDirectShapes(model.DirectShapes);

                    transaction.Commit();

                    TaskDialog.Show(
                        "Scan to BIM - Success",
                        $"Extracted {pointCount:N0} points and reconstructed:\n\n" +
                        $"• Levels: {levelMap.Count}\n" +
                        $"• Walls: {wallMap.Count}\n" +
                        $"• Floors: {floors.Count}\n" +
                        $"• Columns: {columns.Count}\n" +
                        $"• Openings: {openings.Count}\n" +
                        $"• Rooms: {rooms.Count}\n" +
                        $"• DirectShapes: {directShapes.Count}"
                    );
                    return Result.Succeeded;
                }
                catch (Exception ex)
                {
                    transaction.RollBack();
                    message = $"Model generation failed: {ex.Message}\n{ex.StackTrace}";
                    return Result.Failed;
                }
            }
        }

        private static void CollectPointsInBox(
            PointCloudInstance pcInstance,
            Transform instTransform,
            XYZ min,
            XYZ max,
            List<double> outMeters)
        {
            var planes = new List<Plane>
            {
                Plane.CreateByNormalAndOrigin(XYZ.BasisX, min),
                Plane.CreateByNormalAndOrigin(-XYZ.BasisX, max),
                Plane.CreateByNormalAndOrigin(XYZ.BasisY, min),
                Plane.CreateByNormalAndOrigin(-XYZ.BasisY, max),
                Plane.CreateByNormalAndOrigin(XYZ.BasisZ, min),
                Plane.CreateByNormalAndOrigin(-XYZ.BasisZ, max)
            };

            PointCloudFilter filter = PointCloudFilterFactory.CreateMultiPlaneFilter(planes);
            PointCollection pts = pcInstance.GetPoints(filter, 0.01, MaxPointsPerCall);

            XYZ size = max - min;
            bool canSubdivide = size.X > MinTileSizeFeet && size.Y > MinTileSizeFeet && size.Z > MinTileSizeFeet;

            if (pts.Count >= MaxPointsPerCall && canSubdivide)
            {
                XYZ mid = (min + max) * 0.5;
                for (int ix = 0; ix < 2; ix++)
                {
                    double x0 = ix == 0 ? min.X : mid.X;
                    double x1 = ix == 0 ? mid.X : max.X;
                    for (int iy = 0; iy < 2; iy++)
                    {
                        double y0 = iy == 0 ? min.Y : mid.Y;
                        double y1 = iy == 0 ? mid.Y : max.Y;
                        for (int iz = 0; iz < 2; iz++)
                        {
                            double z0 = iz == 0 ? min.Z : mid.Z;
                            double z1 = iz == 0 ? mid.Z : max.Z;
                            CollectPointsInBox(
                                pcInstance,
                                instTransform,
                                new XYZ(x0, y0, z0),
                                new XYZ(x1, y1, z1),
                                outMeters
                            );
                        }
                    }
                }
                return;
            }

            foreach (CloudPoint cp in pts)
            {
                XYZ worldPt = instTransform.OfPoint(new XYZ(cp.X, cp.Y, cp.Z));
                outMeters.Add(worldPt.X * FeetToMeters);
                outMeters.Add(worldPt.Y * FeetToMeters);
                outMeters.Add(worldPt.Z * FeetToMeters);
            }
        }

        private static void WriteBinaryPoints(string path, List<double> coordsMeters, int pointCount)
        {
            using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
            using var bw = new BinaryWriter(fs, Encoding.ASCII);
            bw.Write(Encoding.ASCII.GetBytes("S2BPTS01"));
            bw.Write((ulong)pointCount);
            for (int i = 0; i < coordsMeters.Count; i++)
            {
                bw.Write(coordsMeters[i]);
            }
        }

        private static bool RunScanToBimCli(string binPath, string jsonPath, string reportPath, out string error)
        {
            var psi = new ProcessStartInfo
            {
                FileName = "scan-to-bim",
                Arguments = $"--input \"{binPath}\" --output \"{jsonPath}\" --report \"{reportPath}\"",
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };

            try
            {
                using var proc = Process.Start(psi);
                if (proc == null)
                {
                    error = "Failed to start scan-to-bim CLI process.";
                    return false;
                }
                string stderr = proc.StandardError.ReadToEnd();
                proc.WaitForExit();
                if (proc.ExitCode != 0 || !File.Exists(jsonPath))
                {
                    error = $"scan-to-bim exited with code {proc.ExitCode}:\n{stderr}";
                    return false;
                }
                error = string.Empty;
                return true;
            }
            catch (Exception ex)
            {
                error = $"Could not launch scan-to-bim CLI: {ex.Message}";
                return false;
            }
        }
    }
}
