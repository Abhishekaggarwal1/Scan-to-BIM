using System;
using System.Collections.Generic;
using System.Linq;
using Autodesk.Revit.DB;
using ScanToBimRevit.Models;

namespace ScanToBimRevit.Factories
{
    public class LevelFactory
    {
        private const double MetersToFeet = 3.280839895013123;
        private readonly Document _doc;

        public LevelFactory(Document doc)
        {
            _doc = doc ?? throw new ArgumentNullException(nameof(doc));
        }

        public Dictionary<string, Level> CreateLevels(IEnumerable<LevelDto> levelDtos)
        {
            var levelMap = new Dictionary<string, Level>();

            // Collect existing levels in document
            var existingLevels = new FilteredElementCollector(_doc)
                .OfClass(typeof(Level))
                .Cast<Level>()
                .ToList();

            foreach (var dto in levelDtos)
            {
                double elevationInFeet = dto.Elevation * MetersToFeet;

                // Check if a level already exists close to this elevation (within 50 mm)
                var matched = existingLevels.FirstOrDefault(l => Math.Abs(l.Elevation - elevationInFeet) < (0.05 * MetersToFeet));

                if (matched != null)
                {
                    levelMap[dto.Id] = matched;
                }
                else
                {
                    // Create new native Level
                    Level newLevel = Level.Create(_doc, elevationInFeet);
                    try
                    {
                        newLevel.Name = dto.Name;
                    }
                    catch
                    {
                        // Name may collide with existing level, keep auto-generated name
                    }
                    levelMap[dto.Id] = newLevel;
                }
            }

            return levelMap;
        }
    }
}
