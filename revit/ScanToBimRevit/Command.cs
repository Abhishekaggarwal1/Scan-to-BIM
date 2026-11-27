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

            // Prompt user to select ScanToBimModel.json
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
                    // 1. Create / match Levels
                    var levelFactory = new LevelFactory(doc);
                    var levelMap = levelFactory.CreateLevels(model.Levels);

                    // 2. Create Walls
                    var wallFactory = new WallFactory(doc);
                    var createdWalls = wallFactory.CreateWalls(model.Walls, levelMap);

                    transaction.Commit();

                    TaskDialog.Show(
                        "Scan to BIM - Success",
                        $"Reconstructed native Revit elements from scan:\n\n" +
                        $"• Source: {model.Metadata.SourceFile}\n" +
                        $"• Levels matched/created: {levelMap.Count}\n" +
                        $"• Walls generated: {createdWalls.Count}"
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
