using System;
using System.Linq;
using Autodesk.Revit.Attributes;
using Autodesk.Revit.DB;
using Autodesk.Revit.UI;

namespace ScanToBimRevit
{
    [Transaction(TransactionMode.Manual)]
    [Regeneration(RegenerationOption.Manual)]
    public class DrawingCommand : IExternalCommand
    {
        public Result Execute(ExternalCommandData commandData, ref string message, ElementSet elements)
        {
            var doc = commandData.Application.ActiveUIDocument?.Document;
            if (doc == null)
            {
                message = "No active Revit document opened.";
                return Result.Failed;
            }

            var floorPlanType = new FilteredElementCollector(doc)
                .OfClass(typeof(ViewFamilyType))
                .Cast<ViewFamilyType>()
                .FirstOrDefault(v => v.ViewFamily == ViewFamily.FloorPlan);

            var sectionType = new FilteredElementCollector(doc)
                .OfClass(typeof(ViewFamilyType))
                .Cast<ViewFamilyType>()
                .FirstOrDefault(v => v.ViewFamily == ViewFamily.Section);

            var levels = new FilteredElementCollector(doc)
                .OfClass(typeof(Level))
                .Cast<Level>()
                .OrderBy(l => l.Elevation)
                .ToList();

            var existingViewNames = new FilteredElementCollector(doc)
                .OfClass(typeof(View))
                .Cast<View>()
                .Select(v => v.Name)
                .ToHashSet(StringComparer.OrdinalIgnoreCase);

            int plansCreated = 0;
            int sectionsCreated = 0;

            using (var tx = new Transaction(doc, "Generate Scan-to-BIM Drawings"))
            {
                tx.Start();
                try
                {
                    if (floorPlanType != null)
                    {
                        foreach (var lvl in levels)
                        {
                            string targetName = $"S2B - {lvl.Name}";
                            if (existingViewNames.Contains(targetName)) continue;
                            ViewPlan plan = ViewPlan.Create(doc, floorPlanType.Id, lvl.Id);
                            plan.Name = targetName;
                            plansCreated++;
                        }
                    }

                    if (sectionType != null && levels.Count > 0)
                    {
                        string secName = "S2B - Longitudinal Section";
                        if (!existingViewNames.Contains(secName))
                        {
                            var wallBoxes = new FilteredElementCollector(doc)
                                .OfClass(typeof(Wall))
                                .Select(w => w.get_BoundingBox(null))
                                .Where(b => b != null)
                                .ToList();

                            if (wallBoxes.Count > 0)
                            {
                                double minX = wallBoxes.Min(b => b!.Min.X);
                                double maxX = wallBoxes.Max(b => b!.Max.X);
                                double minY = wallBoxes.Min(b => b!.Min.Y);
                                double maxY = wallBoxes.Max(b => b!.Max.Y);
                                double minZ = levels.First().Elevation - 2.0;
                                double maxZ = levels.Last().Elevation + 12.0;

                                XYZ mid = new XYZ(0.5 * (minX + maxX), 0.5 * (minY + maxY), 0.5 * (minZ + maxZ));
                                Transform tf = Transform.Identity;
                                tf.Origin = mid;
                                tf.BasisX = XYZ.BasisX;
                                tf.BasisY = XYZ.BasisZ;
                                tf.BasisZ = -XYZ.BasisY;

                                var secBox = new BoundingBoxXYZ
                                {
                                    Transform = tf,
                                    Min = new XYZ(-0.5 * (maxX - minX) - 2.0, minZ - mid.Z, -5.0),
                                    Max = new XYZ(0.5 * (maxX - minX) + 2.0, maxZ - mid.Z, 5.0)
                                };

                                ViewSection sec = ViewSection.CreateSection(doc, sectionType.Id, secBox);
                                sec.Name = secName;
                                sectionsCreated++;
                            }
                        }
                    }

                    tx.Commit();
                    TaskDialog.Show(
                        "Scan to BIM - Drawings",
                        $"Generated {plansCreated} Floor Plan(s) and {sectionsCreated} Section View(s)."
                    );
                    return Result.Succeeded;
                }
                catch (Exception ex)
                {
                    tx.RollBack();
                    message = $"Drawing generation failed: {ex.Message}";
                    return Result.Failed;
                }
            }
        }
    }
}
