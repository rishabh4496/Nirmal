#define AppName "Nirmal Studio"
#define AppVersion "1.7.1"
#define AppPublisher "Nirmal Contributors"

[Setup]
AppId={{D51D9F19-18B5-4D73-B9CA-5E3776728B40}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={localappdata}\Programs\Nirmal Studio
DefaultGroupName=Nirmal Studio
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
WizardBackColor=#090A0D
WizardImageFile=art\wizard-banner.bmp
WizardSmallImageFile=art\wizard-small.bmp
SetupIconFile=..\..\nirmal-studio\src-tauri\icons\icon.ico
OutputDir=..\out\installer
OutputBaseFilename=NirmalStudioSetup-{#AppVersion}-x64
Compression=lzma2/ultra64
SolidCompression=yes
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\nirmal-studio.exe
CloseApplications=force
RestartApplications=no
LicenseFile=..\..\licenses\INSTALLER_LICENSE.txt
VersionInfoCompany={#AppPublisher}
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
VersionInfoVersion={#AppVersion}.0
WizardResizable=no
Uninstallable=yes
SetupLogging=yes

#ifdef SignToolCommand
SignTool=SignToolCommand
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "offline"; Description: "Install from the adjacent offline payload bundle"; GroupDescription: "Bootstrap mode:"; Flags: unchecked
Name: "patch"; Description: "Reuse validated runtime and model assets from this installation"; GroupDescription: "Bootstrap mode:"; Flags: unchecked
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "..\..\nirmal-studio\src-tauri\target\release\nirmal-studio.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bootstrapper\publish\NirmalBootstrapper.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bootstrapper\runtime-assets.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bootstrapper\model-assets.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bootstrapper\bootstrapper-theme.json"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "..\bootstrapper\payloads\*"; DestDir: "{app}\payloads"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "art\wizard-banner.bmp"; Flags: dontcopy
Source: "art\wizard-small.bmp"; Flags: dontcopy

[Icons]
Name: "{autoprograms}\Nirmal Studio"; Filename: "{app}\nirmal-studio.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Nirmal Studio"; Filename: "{app}\nirmal-studio.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--mode=auto"; Description: "Prepare Nirmal Studio runtime"; Flags: postinstall nowait; Check: not IsTaskSelected('offline') and not IsTaskSelected('patch')
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--mode=offline"; Description: "Install Nirmal Studio from the offline bundle"; Flags: postinstall nowait; Check: IsTaskSelected('offline')
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--mode=patch"; Description: "Reuse validated local runtime and model assets"; Flags: postinstall nowait; Check: IsTaskSelected('patch')

[UninstallDelete]
Type: files; Name: "{localappdata}\Nirmal\bootstrap-state.json.new"

[Code]
procedure InitializeWizard();
begin
  WizardForm.Color := $000D0A09;
  WizardForm.Font.Color := clWhite;
  WizardForm.PageNameLabel.Font.Color := clWhite;
  WizardForm.PageDescriptionLabel.Font.Color := $00B8C0CA;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  KeepCaches: Integer;
begin
  if CurUninstallStep = usUninstall then
  begin
    KeepCaches := MsgBox(
      'Keep downloaded Nirmal model weights and TensorRT-RTX engine caches for a later reinstall?' + #13#10 + #13#10 +
      'Choose No to remove %LOCALAPPDATA%\Nirmal and %LOCALAPPDATA%\NirmalStudio\trt_cache.',
      mbConfirmation, MB_YESNO or MB_DEFBUTTON1);
    if KeepCaches = IDNO then
    begin
      DelTree(ExpandConstant('{localappdata}\Nirmal'), True, True, True);
      DelTree(ExpandConstant('{localappdata}\NirmalStudio\trt_cache'), True, True, True);
    end;
  end;
end;
