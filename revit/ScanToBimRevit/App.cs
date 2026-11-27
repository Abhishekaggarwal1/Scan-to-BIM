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
            return Result.Succeeded;
        }

        public Result OnShutdown(UIControlledApplication application)
        {
            return Result.Succeeded;
        }
    }
}
