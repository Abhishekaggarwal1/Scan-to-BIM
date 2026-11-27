using System;
using System.IO;
using Autodesk.Revit.Attributes;
using Autodesk.Revit.DB;
using Autodesk.Revit.UI;
using Microsoft.Win32;
using Newtonsoft.Json;
using ScanToBimRevit.Factories;
using ScanToBimRevit.Models;

namespace ScanToBimRevit
{
    [Transaction(TransactionMode.Manual)]
    [Regeneration(RegenerationOption.Manual)]
    public class Command : IExternalCommand
    {
        public Result Execute(ExternalCommandData commandData, ref string message, ElementSet elements)
        {
            var uiApp = commandData.Application;
            var doc = uiApp.ActiveUIDocument?.Document;

            if (doc == null)
            {
                message = "No active Revit document opened.";
                return Result.Failed;
            }

            var openFileDialog = new OpenFileDialog
            {
                Title = "Select Scan-to-BIM JSON Model",
                Filter = "BIM Model JSON (*.json)|*.json|All Files (*.*)|*.*",
                Multiselect = false
            };

            if (openFileDialog.ShowDialog() != true)
            {
                return Result.Cancelled;
            }

            string jsonFilePath = openFileDialog.FileName;
            if (!File.Exists(jsonFilePath))
            {
                TaskDialog.Show("Error", $"File not found: {jsonFilePath}");
                return Result.Failed;
            }

            ScanToBimModel? model;
            try
            {
                string jsonContent = File.ReadAllText(jsonFilePath);
                model = JsonConvert.DeserializeObject<ScanToBimModel>(jsonContent);
                if (model == null)
                {
                    TaskDialog.Show("Error", "Failed to deserialize Scan-to-BIM JSON model.");
                    return Result.Failed;
                }
            }
            catch (Exception ex)
            {
                TaskDialog.Show("Error", $"JSON Parsing error: {ex.Message}");
                return Result.Failed;
            }

            using (var transaction = new Transaction(doc, "Import Scan-to-BIM Model"))
            {
                transaction.Start();

                try
                {
                    // 1. Levels
                    var levelFactory = new LevelFactory(doc);
                    var levelMap = levelFactory.CreateLevels(model.Levels);

                    // 2. Architectural Walls
                    var wallFactory = new WallFactory(doc);
                    var wallMap = wallFactory.CreateWalls(model.Walls, levelMap);

                    // 3. Floors & Slabs
                    var floorFactory = new FloorFactory(doc);
                    var floors = floorFactory.CreateFloors(model.Floors, levelMap);

                    // 4. Structural Columns & Hosted Openings
                    var familyFactory = new FamilyInstanceFactory(doc);
                    var columns = familyFactory.CreateColumns(model.Columns, levelMap);
                    var openings = familyFactory.CreateOpenings(model.Walls, wallMap, levelMap);

                    // 5. Enclosed Rooms & Spaces
                    var roomFactory = new RoomFactory(doc);
                    var rooms = roomFactory.CreateRooms(model.Rooms, levelMap);

                    // 6. DirectShape Fallback Elements
                    var directShapeFactory = new DirectShapeFactory(doc);
                    var directShapes = directShapeFactory.CreateDirectShapes(model.DirectShapes);

                    transaction.Commit();

                    TaskDialog.Show(
                        "Scan to BIM - Success",
                        $"Reconstructed native Revit BIM model:\n\n" +
                        $"• Source: {model.Metadata.SourceFile}\n" +
                        $"• Levels: {levelMap.Count}\n" +
                        $"• Walls: {wallMap.Count}\n" +
                        $"• Floors: {floors.Count}\n" +
                        $"• Columns: {columns.Count}\n" +
                        $"• Hosted Openings (Doors/Windows): {openings.Count}\n" +
                        $"• Rooms & Spaces: {rooms.Count}\n" +
                        $"• DirectShape Fallbacks: {directShapes.Count}"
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
    }
}
