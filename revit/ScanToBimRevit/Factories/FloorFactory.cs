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

                // Construct closed, continuous boundary curve loop
                double minSegLen = 0.01 * MetersToFeet;
                var vertices = new List<XYZ>();
                foreach (var bPt in dto.Boundary)
                {
                    var pt = new XYZ(bPt[0] * MetersToFeet, bPt[1] * MetersToFeet, level.Elevation);
                    if (vertices.Count == 0 || pt.DistanceTo(vertices[vertices.Count - 1]) > minSegLen)
                    {
                        vertices.Add(pt);
                    }
                }
                if (vertices.Count > 1 && vertices[0].DistanceTo(vertices[vertices.Count - 1]) <= minSegLen)
                {
                    vertices.RemoveAt(vertices.Count - 1);
                }
                if (vertices.Count < 3) continue;

                var curveLoop = new CurveLoop();
                for (int i = 0; i < vertices.Count; i++)
                {
                    var p1 = vertices[i];
                    var p2 = vertices[(i + 1) % vertices.Count];
                    curveLoop.Append(Line.CreateBound(p1, p2));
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
