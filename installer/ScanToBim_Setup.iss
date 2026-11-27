; Inno Setup Script for Scan-to-BIM Studio
; Compiles a standalone Windows Setup Wizard installer (ScanToBim_Setup.exe)

#define MyAppName "Scan-to-BIM Studio"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "Abhishek Aggarwal"
#define MyAppURL "https://github.com/Abhishekaggarwal1/Scan-to-BIM"
#define MyAppExeName "Run_ScanToBim.bat"

[Setup]
AppId={{9C7D4A8E-2E3B-4C92-A57E-82C365B201EF}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\ScanToBimStudio
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
OutputDir=dist
OutputBaseFilename=ScanToBim_Setup_v1.0.0
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: ".venv,output,__pycache__,*.pyc,*.git*,bin,obj"

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\setup.bat"; Description: "Run Initial Setup and Launch Scan-to-BIM Studio"; Flags: postinstall shellexec
