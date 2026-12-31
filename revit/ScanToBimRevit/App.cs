using System;
using System.Reflection;
using Autodesk.Revit.UI;

namespace ScanToBimRevit
{
    public class App : IExternalApplication
    {
        public Result OnStartup(UIControlledApplication application)
        {
            string tabName = "Scan to BIM";
            try
            {
                application.CreateRibbonTab(tabName);
            }
            catch
            {
                // Tab may already exist
            }

            RibbonPanel panel = application.CreateRibbonPanel(tabName, "Reconstruction");
            string assemblyPath = Assembly.GetExecutingAssembly().Location;

            var buttonData = new PushButtonData(
                "btnImportScanToBim",
                "Import Scan\nto BIM",
                assemblyPath,
                "ScanToBimRevit.Command"
            )
            {
                ToolTip = "Import automated Scan-to-BIM JSON model into native Revit elements"
            };

            panel.AddItem(buttonData);

            var rcpButtonData = new PushButtonData(
                "btnReconstructFromRcp",
                "Reconstruct\nfrom RCP",
                assemblyPath,
                "ScanToBimRevit.PointCloudCommand"
            )
            {
                ToolTip = "Extract points from a linked RCP PointCloudInstance and reconstruct BIM elements"
            };
            panel.AddItem(rcpButtonData);

            var drawButtonData = new PushButtonData(
                "btnGenerateDrawings",
                "Generate\nDrawings",
                assemblyPath,
                "ScanToBimRevit.DrawingCommand"
            )
            {
                ToolTip = "Generate floor plans and section views for the reconstructed BIM model"
            };
            panel.AddItem(drawButtonData);

            return Result.Succeeded;
        }

        public Result OnShutdown(UIControlledApplication application)
        {
            return Result.Succeeded;
        }
    }
}
