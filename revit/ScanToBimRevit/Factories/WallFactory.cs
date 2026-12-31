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

        public Dictionary<string, Wall> CreateWalls(IEnumerable<WallDto> wallDtos, Dictionary<string, Level> levelMap)
        {
            var wallMap = new Dictionary<string, Wall>();

            // Collect available WallTypes
            var wallTypes = new FilteredElementCollector(_doc)
                .OfClass(typeof(WallType))
                .Cast<WallType>()
                .ToList();

            if (wallTypes.Count == 0)
            {
                throw new InvalidOperationException("No WallTypes found in the active Revit project.");
            }

            var defaultWallType = wallTypes.FirstOrDefault(wt => wt.Kind == WallKind.Basic) ?? wallTypes.First();

            foreach (var wDto in wallDtos)
            {
                // Resolve Level
                if (!levelMap.TryGetValue(wDto.BaseLevelId, out var baseLevel))
                {
                    baseLevel = levelMap.Values.FirstOrDefault();
                    if (baseLevel == null) continue;
                }

                var startPt = new XYZ(
                    wDto.Centerline.StartPoint[0] * MetersToFeet,
                    wDto.Centerline.StartPoint[1] * MetersToFeet,
                    wDto.Centerline.StartPoint[2] * MetersToFeet
                );
                var endPt = new XYZ(
                    wDto.Centerline.EndPoint[0] * MetersToFeet,
                    wDto.Centerline.EndPoint[1] * MetersToFeet,
                    wDto.Centerline.EndPoint[2] * MetersToFeet
                );

                if (startPt.DistanceTo(endPt) < 0.1)
                {
                    continue;
                }

                // Choose best-matching wall type based on measured thickness
                var selectedWallType = defaultWallType;
                var targetWidthFeet = wDto.Thickness * MetersToFeet;
                var closestType = wallTypes
                    .Where(wt => wt.Kind == WallKind.Basic && wt.Width > 0.01)
                    .OrderBy(wt => Math.Abs(wt.Width - targetWidthFeet))
                    .FirstOrDefault();

                if (closestType != null)
                {
                    selectedWallType = closestType;
                }

                var heightFeet = wDto.UnconnectedHeight * MetersToFeet;

                Curve wallCurve;
                if (string.Equals(wDto.Centerline.GeometryType, "Arc", StringComparison.OrdinalIgnoreCase) &&
                    wDto.Centerline.MidPoint != null && wDto.Centerline.MidPoint.Count >= 3)
                {
                    var midPt = new XYZ(
                        wDto.Centerline.MidPoint[0] * MetersToFeet,
                        wDto.Centerline.MidPoint[1] * MetersToFeet,
                        wDto.Centerline.MidPoint[2] * MetersToFeet
                    );
                    wallCurve = Arc.Create(startPt, endPt, midPt);
                }
                else
                {
                    wallCurve = Line.CreateBound(startPt, endPt);
                }

                // Create Native Revit Wall
                var wall = Wall.Create(
                    _doc,
                    wallCurve,
                    selectedWallType.Id,
                    baseLevel.Id,
                    heightFeet,
                    0.0,
                    false,
                    wDto.Structural
                );

                // Attach metadata to comments parameter
                var commentsParam = wall.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS);
                if (commentsParam != null && !commentsParam.IsReadOnly)
                {
                    var prov = wDto.Provenance;
                    string statusTag = prov.ThicknessMeasured ? "validated" : "unverified";
                    commentsParam.Set(
                        $"[Scan-to-BIM] ID: {wDto.Id} | Status: {statusTag} | MeasuredThick: {prov.ThicknessMeasured} | " +
                        $"RMSE: {prov.PointToSurfaceDeviationRmse * 1000.0:F1}mm | Score: {prov.Confidence:P0}"
                    );
                }

                wallMap[wDto.Id] = wall;
            }

            return wallMap;
        }
    }
}
