; Inno Setup 6 — установщик Stagewright
; Сборка: ISCC.exe /DAppVersion=1.0.7 installer\stagewright.iss   (после pyinstaller -> dist\Stagewright)
#ifndef AppVersion
  #define AppVersion "1.0.7"
#endif

[Setup]
AppId={{B7D2A1E4-5C93-4F0A-8E61-3A9C4D7F1B20}
AppName=Stagewright
AppVersion={#AppVersion}
AppPublisher=Stagewright
DefaultDirName={autopf}\Stagewright
DefaultGroupName=Stagewright
UninstallDisplayIcon={app}\Stagewright.exe
SetupIconFile=..\assets\stagewright.ico
OutputDir=..\installer_output
OutputBaseFilename=Stagewright-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\assets\stagewright.ico"; DestDir: "{app}\assets"; Flags: ignoreversion
Source: "..\dist\Stagewright\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Stagewright"; Filename: "{app}\Stagewright.exe"; IconFilename: "{app}\assets\stagewright.ico"
Name: "{group}\{cm:UninstallProgram,Stagewright}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Stagewright"; Filename: "{app}\Stagewright.exe"; IconFilename: "{app}\assets\stagewright.ico"; Comment: "Time & phase alignment for car audio"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.ppilot"; ValueType: string; ValueData: "Stagewright.Project"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\Stagewright.Project"; ValueType: string; ValueData: "Проект Stagewright"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Stagewright.Project\DefaultIcon"; ValueType: string; ValueData: "{app}\assets\stagewright.ico"
Root: HKA; Subkey: "Software\Classes\Stagewright.Project\shell\open\command"; ValueType: string; ValueData: """{app}\Stagewright.exe"" ""%1"""

[Run]
Filename: "{app}\Stagewright.exe"; Description: "{cm:LaunchProgram,Stagewright}"; Flags: nowait postinstall skipifsilent
