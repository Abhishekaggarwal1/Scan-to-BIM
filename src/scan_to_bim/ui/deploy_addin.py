"""Automated Revit Add-in detection and 1-click deployment engine."""

import os
import shutil
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import xml.etree.ElementTree as ET


def get_project_root() -> Path:
    """Returns the absolute root directory of the Scan-to-BIM repository."""
    # Assuming this file is in src/scan_to_bim/ui/
    return Path(__file__).resolve().parent.parent.parent.parent


def find_revit_addins_folders() -> Dict[str, Path]:
    """Finds or creates Autodesk Revit Addin folders across user AppData and ProgramData."""
    appdata = os.environ.get("APPDATA")
    programdata = os.environ.get("ProgramData")

    detected_targets: Dict[str, Path] = {}

    for year in ["2024", "2025", "2026", "2027"]:
        # Check User AppData first (preferred for per-user addins without admin rights)
        if appdata:
            user_path = Path(appdata) / "Autodesk" / "Revit" / "Addins" / year
            detected_targets[f"Revit {year} (User)"] = user_path

        # Also check ProgramData
        if programdata:
            all_users_path = Path(programdata) / "Autodesk" / "Revit" / "Addins" / year
            if all_users_path.exists():
                detected_targets[f"Revit {year} (All Users)"] = all_users_path

    return detected_targets


def deploy_revit_addin() -> List[Tuple[str, bool, str]]:
    """Automatically deploys the Scan-to-BIM Addin manifest to all supported Revit installations.
    
    Returns:
        List of tuples: (Revit Version, Success, Description message)
    """
    root = get_project_root()
    addin_source = root / "revit" / "ScanToBimRevit" / "ScanToBimRevit.addin"
    bin_net48 = root / "revit" / "ScanToBimRevit" / "bin" / "Release" / "net48" / "ScanToBimRevit.dll"
    bin_net8 = root / "revit" / "ScanToBimRevit" / "bin" / "Release" / "net8.0-windows" / "ScanToBimRevit.dll"

    if not addin_source.exists():
        return [("All", False, f"Source addin manifest missing: {addin_source}")]

    addins_folders = find_revit_addins_folders()
    results: List[Tuple[str, bool, str]] = []

    for name, folder in addins_folders.items():
        # Only deploy to folders for detected or standard Revit years
        year = None
        for y in ["2024", "2025", "2026", "2027"]:
            if y in name:
                year = y
                break

        if not year:
            continue

        # Select matching assembly based on Revit runtime
        if year == "2024":
            assembly_path = bin_net48
        else:
            assembly_path = bin_net8

        if not assembly_path.exists():
            results.append((name, False, f"Target DLL not built: {assembly_path.name}"))
            continue

        try:
            folder.mkdir(parents=True, exist_ok=True)
            target_manifest = folder / "ScanToBimRevit.addin"

            # Parse and update <Assembly> path in XML
            tree = ET.parse(addin_source)
            xml_root = tree.getroot()

            # Find all <Assembly> tags and set the absolute path
            for elem in xml_root.iter("Assembly"):
                elem.text = str(assembly_path.resolve())

            tree.write(target_manifest, encoding="utf-8", xml_declaration=True)
            results.append((name, True, f"Deployed successfully -> {target_manifest}"))
        except Exception as ex:
            results.append((name, False, f"Deployment error: {str(ex)}"))

    return results


if __name__ == "__main__":
    print("Deploying Revit Addin...")
    res = deploy_revit_addin()
    for name, success, msg in res:
        status = "SUCCESS" if success else "FAILED"
        print(f"[{status}] {name}: {msg}")
