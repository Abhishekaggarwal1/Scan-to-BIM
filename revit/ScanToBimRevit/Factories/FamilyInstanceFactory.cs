using System;
using System.Collections.Generic;
using System.Linq;
using Autodesk.Revit.DB;
using Autodesk.Revit.DB.Structure;
using ScanToBimRevit.Models;

namespace ScanToBimRevit.Factories
{
    public class FamilyInstanceFactory
    {
        private const double MetersToFeet = 3.280839895013123;
        private readonly Document _doc;

        public FamilyInstanceFactory(Document doc)
        {
            _doc = doc ?? throw new ArgumentNullException(nameof(doc));
        }

        public List<FamilyInstance> CreateColumns(IEnumerable<ColumnDto> columnDtos, Dictionary<string, Level> levelMap)
        {
            var createdColumns = new List<FamilyInstance>();

            // Find an active structural column FamilySymbol
            var columnSymbols = new FilteredElementCollector(_doc)
                .OfClass(typeof(FamilySymbol))
                .OfCategory(BuiltInCategory.OST_StructuralColumns)
                .Cast<FamilySymbol>()
                .ToList();

            var colSymbol = columnSymbols.FirstOrDefault();
            if (colSymbol == null)
            {
                return createdColumns;
            }

            if (!colSymbol.IsActive)
            {
                colSymbol.Activate();
            }

            foreach (var dto in columnDtos)
            {
                if (!levelMap.TryGetValue(dto.BaseLevelId, out var level))
                {
                    level = levelMap.Values.FirstOrDefault();
                    if (level == null) continue;
                }

                var point = new XYZ(
                    dto.Location[0] * MetersToFeet,
                    dto.Location[1] * MetersToFeet,
                    level.Elevation
                );

                try
                {
                    FamilyInstance col = _doc.Create.NewFamilyInstance(
                        point,
                        colSymbol,
                        level,
                        StructuralType.Column
                    );
                    createdColumns.Add(col);
                }
                catch
                {
                    // Continue with remaining elements
                }
            }

            return createdColumns;
        }

        public List<FamilyInstance> CreateOpenings(
            IEnumerable<WallDto> wallDtos,
            Dictionary<string, Wall> createdWallMap,
            Dictionary<string, Level> levelMap)
        {
            var createdOpenings = new List<FamilyInstance>();

            var doorSymbols = new FilteredElementCollector(_doc)
                .OfClass(typeof(FamilySymbol))
                .OfCategory(BuiltInCategory.OST_Doors)
                .Cast<FamilySymbol>()
                .ToList();

            var windowSymbols = new FilteredElementCollector(_doc)
                .OfClass(typeof(FamilySymbol))
                .OfCategory(BuiltInCategory.OST_Windows)
                .Cast<FamilySymbol>()
                .ToList();

            var doorSymbol = doorSymbols.FirstOrDefault();
            var windowSymbol = windowSymbols.FirstOrDefault();

            if (doorSymbol != null && !doorSymbol.IsActive) doorSymbol.Activate();
            if (windowSymbol != null && !windowSymbol.IsActive) windowSymbol.Activate();

            foreach (var wDto in wallDtos)
            {
                if (!createdWallMap.TryGetValue(wDto.Id, out var hostWall) || wDto.Openings == null)
                {
                    continue;
                }

                if (!levelMap.TryGetValue(wDto.BaseLevelId, out var level))
                {
                    level = levelMap.Values.FirstOrDefault();
                    if (level == null) continue;
                }

                var pStart = new XYZ(
                    wDto.Centerline.StartPoint[0] * MetersToFeet,
                    wDto.Centerline.StartPoint[1] * MetersToFeet,
                    level.Elevation
                );
                var pEnd = new XYZ(
                    wDto.Centerline.EndPoint[0] * MetersToFeet,
                    wDto.Centerline.EndPoint[1] * MetersToFeet,
                    level.Elevation
                );

                var wallDir = (pEnd - pStart).Normalize();

                foreach (var op in wDto.Openings)
                {
                    FamilySymbol? targetSymbol = (op.Category == "Door") ? doorSymbol : windowSymbol;
                    if (targetSymbol == null) continue;

                    // Calculate insertion location along host wall centerline, clamped safely inside wall ends
                    double wallLenFeet = pStart.DistanceTo(pEnd);
                    double halfWidthFeet = (op.Width / 2.0) * MetersToFeet;
                    double endMarginFeet = 0.10 * MetersToFeet;
                    if (wallLenFeet < (2.0 * halfWidthFeet + 2.0 * endMarginFeet))
                    {
                        continue;
                    }
                    double offsetInFeet = (op.OffsetFromStart + (op.Width / 2.0)) * MetersToFeet;
                    offsetInFeet = Math.Max(halfWidthFeet + endMarginFeet, Math.Min(wallLenFeet - halfWidthFeet - endMarginFeet, offsetInFeet));
                    double sillInFeet = Math.Max(0.0, op.SillHeight) * MetersToFeet;
                    XYZ insertPt = pStart + wallDir * offsetInFeet + new XYZ(0, 0, sillInFeet);

                    try
                    {
                        FamilyInstance inst = _doc.Create.NewFamilyInstance(
                            insertPt,
                            targetSymbol,
                            hostWall,
                            level,
                            StructuralType.NonStructural
                        );
                        createdOpenings.Add(inst);
                    }
                    catch
                    {
                        // Proceed gracefully if specific family constraint differs
                    }
                }
            }

            return createdOpenings;
        }
    }
}
