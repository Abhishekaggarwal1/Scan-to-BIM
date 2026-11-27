# Automated Scan-to-BIM: Installation & Environment Setup Guide

## System Requirements

- **Operating System:** Windows 10 / Windows 11 (64-bit).
- **Python:** Python 3.10 to 3.13 (64-bit).
- **.NET SDK:** Microsoft .NET 8.0 SDK (required to build the multi-target Revit Add-in for both .NET Framework 4.8 and .NET 8).
- **Autodesk Revit:** Autodesk Revit 2024 (.NET Framework 4.8), Revit 2025 (.NET 8), or Revit 2026 (.NET 8).

---

## 1. Python Engine Installation

### Step 1.1: Clone Repository & Create Virtual Environment
```powershell
git clone https://github.com/Abhishekaggarwal1/Scan-to-BIM.git
cd Scan-to-BIM

# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1
```

### Step 1.2: Install Dependencies & Editable Package
```powershell
pip install --upgrade pip setuptools wheel
pip install -e .
```

Verified core dependencies installed:
- `numpy >= 1.24.0`
- `scipy >= 1.10.0`
- `scikit-learn >= 1.2.0`
- `pye57 >= 0.4.0`
- `open3d >= 0.17.0`
- `pytest >= 7.0.0`

---

## 2. Compiling the C# Revit Add-in

The Revit Add-in uses SDK-style multi-targeting (`net48;net8.0-windows`) and NuGet reference packages (`Nice3point.Revit.Api.RevitAPI`), enabling compilation without requiring local Autodesk installations during build time.

### Step 2.1: Build Release Assemblies
```powershell
dotnet build revit/ScanToBimRevit/ScanToBimRevit.csproj -c Release
```

The build produces two independent binaries:
- **Revit 2024 (.NET Framework 4.8):**  
  `revit/ScanToBimRevit/bin/Release/net48/ScanToBimRevit.dll`
- **Revit 2025 / 2026 (.NET 8):**  
  `revit/ScanToBimRevit/bin/Release/net8.0-windows/ScanToBimRevit.dll`

---

## 3. Deploying the Add-in to Autodesk Revit

Revit discovers external applications via `.addin` manifest files in Autodesk's Addins directory:
`%APPDATA%\Autodesk\Revit\Addins\<Revit_Version>\`

### For Revit 2024:
1. Copy `revit/ScanToBimRevit/ScanToBimRevit.addin` to:  
   `%APPDATA%\Autodesk\Revit\Addins\2024\`
2. Update the `<Assembly>` tag inside `ScanToBimRevit.addin` to point to:  
   `D:\python\BIM Scan\revit\ScanToBimRevit\bin\Release\net48\ScanToBimRevit.dll`

### For Revit 2025 or 2026:
1. Copy `revit/ScanToBimRevit/ScanToBimRevit.addin` to:  
   `%APPDATA%\Autodesk\Revit\Addins\2025\` (or `2026\`)
2. Update the `<Assembly>` tag inside `ScanToBimRevit.addin` to point to:  
   `D:\python\BIM Scan\revit\ScanToBimRevit\bin\Release\net8.0-windows\ScanToBimRevit.dll`

---

## 4. Running Verification Tests

Run the full pytest test suite:
```powershell
.\.venv\Scripts\pytest tests/ -v -p no:dash
```
