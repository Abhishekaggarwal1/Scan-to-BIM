using System;
using System.Collections.Generic;
using System.Linq;
using Autodesk.Revit.DB;
using ScanToBimRevit.Models;

namespace ScanToBimRevit.Factories
{
    public class FloorFactory
    {
        private const double MetersToFeet = 3.280839895013123;
        private readonly Document _doc;

        public FloorFactory(Document doc)
        {
            _doc = doc ?? throw new ArgumentNullException(nameof(doc));
        }

        public List<Floor> CreateFloors(IEnumerable<FloorDto> floorDtos, Dictionary<string, Level> levelMap)
        {
            var createdFloors = new List<Floor>();

            // Collect available FloorTypes
            var floorTypes = new FilteredElementCollector(_doc)
                .OfClass(typeof(FloorType))
                .Cast<FloorType>()
                .ToList();

            if (!floorTypes.Any())
            {
                return createdFloors;
            }

            var defaultFloorType = floorTypes.First();

            foreach (var dto in floorDtos)
            {
                if (dto.Boundary == null || dto.Boundary.Count < 3)
                {
                    continue;
                }

                if (!levelMap.TryGetValue(dto.LevelId, out var level))
                {
                    level = levelMap.Values.FirstOrDefault();
                    if (level == null) continue;
                }

                // Construct closed boundary curve loop
                var curveLoop = new CurveLoop();
                int ptCount = dto.Boundary.Count;

                for (int i = 0; i < ptCount - 1; i++)
                {
                    var p1 = new XYZ(
                        dto.Boundary[i][0] * MetersToFeet,
                        dto.Boundary[i][1] * MetersToFeet,
                        level.Elevation
                    );
                    var p2 = new XYZ(
                        dto.Boundary[i + 1][0] * MetersToFeet,
                        dto.Boundary[i + 1][1] * MetersToFeet,
                        level.Elevation
                    );

                    if (p1.DistanceTo(p2) > (0.01 * MetersToFeet))
                    {
                        curveLoop.Append(Line.CreateBound(p1, p2));
                    }
                }

                // Check if loop is closed; if not, close from last to first
                if (curveLoop.IsOpen())
                {
                    var firstPt = new XYZ(
                        dto.Boundary[0][0] * MetersToFeet,
                        dto.Boundary[0][1] * MetersToFeet,
                        level.Elevation
                    );
                    var lastPt = curveLoop.Last().GetEndPoint(1);
                    if (lastPt.DistanceTo(firstPt) > (0.01 * MetersToFeet))
                    {
                        curveLoop.Append(Line.CreateBound(lastPt, firstPt));
                    }
                }

                try
                {
                    // Floor.Create API supported in modern Revit (2022+)
                    Floor newFloor = Floor.Create(
                        _doc,
                        new List<CurveLoop> { curveLoop },
                        defaultFloorType.Id,
                        level.Id
                    );

                    createdFloors.Add(newFloor);
                }
                catch
                {
                    // If complex boundary fails, proceed without aborting entire model
                }
            }

            return createdFloors;
        }
    }
}
