using System;
using System.Collections.Generic;
using System.Linq;
using Autodesk.Revit.DB;
using Autodesk.Revit.DB.Architecture;
using ScanToBimRevit.Models;

namespace ScanToBimRevit.Factories
{
    public class RoomFactory
    {
        private const double MetersToFeet = 3.280839895013123;
        private readonly Document _doc;

        public RoomFactory(Document doc)
        {
            _doc = doc ?? throw new ArgumentNullException(nameof(doc));
        }

        public List<Room> CreateRooms(IEnumerable<RoomDto> roomDtos, Dictionary<string, Level> levelMap)
        {
            var createdRooms = new List<Room>();

            foreach (var rDto in roomDtos)
            {
                if (!levelMap.TryGetValue(rDto.LevelId, out var level))
                {
                    level = levelMap.Values.FirstOrDefault();
                    if (level == null) continue;
                }

                if (rDto.Center == null || rDto.Center.Count < 2) continue;

                var uvPoint = new UV(rDto.Center[0] * MetersToFeet, rDto.Center[1] * MetersToFeet);

                try
                {
                    var room = _doc.Create.NewRoom(level, uvPoint);
                    if (room != null)
                    {
                        room.Name = rDto.Name;
                        var numParam = room.get_Parameter(BuiltInParameter.ROOM_NUMBER);
                        if (numParam != null && !numParam.IsReadOnly)
                        {
                            numParam.Set(rDto.Id);
                        }

                        var commentsParam = room.get_Parameter(BuiltInParameter.ALL_MODEL_INSTANCE_COMMENTS);
                        if (commentsParam != null && !commentsParam.IsReadOnly)
                        {
                            commentsParam.Set($"[Scan-to-BIM] Area: {rDto.AreaSqm:F1} m² | Perimeter: {rDto.PerimeterM:F1} m | Conf: {rDto.Confidence:P0}");
                        }
                        createdRooms.Add(room);
                    }
                }
                catch
                {
                    // If room boundary is not fully closed at UV location, catch and continue
                }
            }

            return createdRooms;
        }
    }
}
