using System;
using System.Collections.Generic;
using System.Linq;
using Autodesk.Revit.DB;
using ScanToBimRevit.Models;

namespace ScanToBimRevit.Factories
{
    public class WallFactory
    {
        private const double MetersToFeet = 3.280839895013123;
        private readonly Document _doc;

        public WallFactory(Document doc)
        {
            _doc = doc ?? throw new ArgumentNullException(nameof(doc));
        }

        public List<Wall> CreateWalls(IEnumerable<WallDto> wallDtos, Dictionary<string, Level> levelMap)
        {
            var createdWalls = new List<Wall>();

            // Collect available WallTypes
            var wallTypes = new FilteredElementCollector(_doc)
                .OfClass(typeof(WallType))
                .Cast<WallType>()
                .ToList();

            if (!wallTypes.Any())
            {
                throw new InvalidOperationException("No WallTypes found in the active Revit project.");
            }

            // Find default generic wall type
            var defaultWallType = wallTypes.FirstOrDefault(wt => wt.Kind == WallKind.Basic) ?? wallTypes.First();

            foreach (var wDto in wallDtos)
            {
                if (!levelMap.TryGetValue(wDto.BaseLevelId, out var baseLevel))
                {
                    baseLevel = levelMap.Values.FirstOrDefault();
                    if (baseLevel == null) continue;
                }

                // Convert endpoints from meters to Revit internal feet
                var startPt = new XYZ(
                    wDto.Centerline.StartPoint[0] * MetersToFeet,
                    wDto.Centerline.StartPoint[1] * MetersToFeet,
                    baseLevel.Elevation
                );

                var endPt = new XYZ(
                    wDto.Centerline.EndPoint[0] * MetersToFeet,
                    wDto.Centerline.EndPoint[1] * MetersToFeet,
                    baseLevel.Elevation
                );

                // Ensure non-zero line length (minimum 10 mm)
                if (startPt.DistanceTo(endPt) < (0.01 * MetersToFeet))
                {
                    continue;
                }

                Line wallLine = Line.CreateBound(startPt, endPt);
                double heightInFeet = wDto.UnconnectedHeight * MetersToFeet;
                double thicknessInFeet = wDto.Thickness * MetersToFeet;

                // Match WallType closest to scanned thickness
                var selectedWallType = wallTypes
                    .Where(wt => wt.Kind == WallKind.Basic)
                    .OrderBy(wt => Math.Abs(wt.Width - thicknessInFeet))
                    .FirstOrDefault() ?? defaultWallType;

                // Native Revit API wall creation
                Wall newWall = Wall.Create(
                    _doc,
                    wallLine,
                    selectedWallType.Id,
                    baseLevel.Id,
                    heightInFeet,
                    0.0,
                    false,
                    wDto.Structural
                );

                // Assign provenance and confidence metadata into Comments parameter
                Parameter commentsParam = newWall.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS);
                if (commentsParam != null && !commentsParam.IsReadOnly)
                {
                    string provenanceInfo = $"Scan2BIM | Conf: {wDto.Provenance.Confidence:P0} | RMSE: {wDto.Provenance.PointToSurfaceDeviationRmse * 1000:F1}mm";
                    commentsParam.Set(provenanceInfo);
                }

                createdWalls.Add(newWall);
            }

            return createdWalls;
        }
    }
}
