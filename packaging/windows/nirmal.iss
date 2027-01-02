#define AppName "Nirmal Studio"
#define AppVersion "2.0.6"
#define AppPublisher "Nirmal Contributors"

#ifndef IncludeRuntime
  #define IncludeRuntime "no"
#endif
#ifndef IncludeOfflineModels
  #define IncludeOfflineModels "no"
#endif
#ifndef IsPatch
  #define IsPatch "no"
#endif
#ifndef PatchFromVersion
  #define PatchFromVersion ""
#endif
#ifndef StudioExe
  #define StudioExe "..\..\nirmal-studio\src-tauri\target\release\nirmal-studio.exe"
#endif
#ifndef CoreStage
  #define CoreStage "..\out\nirmal-core-stage"
#endif
#ifndef StageDir
  #define StageDir "..\bootstrapper\dist"
#endif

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
; Optical Prism surface #090A0D is set in InitializeWizard.
WizardImageFile=art\wizard-banner.bmp
WizardSmallImageFile=art\wizard-small.bmp
SetupIconFile=..\..\nirmal-studio\src-tauri\icons\icon.ico
OutputDir=..\out\installer
OutputBaseFilename=NirmalStudioSetup-{#AppVersion}-x64
#if (IncludeRuntime == "yes") || (IncludeOfflineModels == "yes")
DiskSpanning=yes
DiskSliceSize=1950000000
SlicesPerDisk=1
Compression=lzma2/fast
SolidCompression=no
#else
Compression=lzma2/ultra64
SolidCompression=yes
#endif
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\nirmal-studio.exe
CloseApplications=yes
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
#if (IncludeRuntime == "yes") && (IncludeOfflineModels == "yes")
Name: "online"; Description: "Offline full bundle mode (use bundled runtime and models)"; GroupDescription: "Bootstrap mode:"; Flags: exclusive
#else
Name: "online"; Description: "Online/automatic mode (download missing runtime and models)"; GroupDescription: "Bootstrap mode:"; Flags: exclusive
#endif
Name: "offline"; Description: "Install from the adjacent offline payload bundle"; GroupDescription: "Bootstrap mode:"; Flags: exclusive unchecked
Name: "patch"; Description: "Reuse validated runtime and model assets from this installation"; GroupDescription: "Bootstrap mode:"; Flags: exclusive unchecked
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[InstallDelete]
Type: filesandordirs; Name: "{app}\nirmal-core-runtime"

[Files]
Source: "{#StudioExe}"; DestDir: "{app}"; DestName: "nirmal-studio.exe"; Flags: ignoreversion
Source: "{#CoreStage}\*"; DestDir: "{app}\nirmal-core-runtime"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\NirmalBootstrapper.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bootstrapper\runtime-assets.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\bootstrapper\model-assets.json"; DestDir: "{app}"; Flags: ignoreversion
Source: "art\bootstrapper-theme.json"; DestDir: "{app}"; Flags: ignoreversion
#if IncludeRuntime == "yes"
Source: "{#StageDir}\runtime\*"; DestDir: "{app}\payloads"; Flags: ignoreversion
#endif
#if IncludeOfflineModels == "yes"
Source: "{#StageDir}\model\*"; DestDir: "{app}\payloads"; Flags: ignoreversion
#endif

[Icons]
Name: "{autoprograms}\Nirmal Studio"; Filename: "{app}\nirmal-studio.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Nirmal Studio"; Filename: "{app}\nirmal-studio.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
#if IsPatch == "yes"
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--maintenance --mode=patch"; Flags: nowait; Check: not IsBootstrapMode and not IsInPlaceMode
#else
#if (IncludeRuntime == "yes") && (IncludeOfflineModels == "yes")
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--maintenance --mode=offline"; Flags: nowait; Check: not IsBootstrapMode and not IsInPlaceMode and not WizardIsTaskSelected('offline') and not WizardIsTaskSelected('patch')
#else
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--maintenance --mode=auto"; Flags: nowait; Check: not IsBootstrapMode and not IsInPlaceMode and not WizardIsTaskSelected('offline') and not WizardIsTaskSelected('patch')
#endif
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--maintenance --mode=offline --bundle=""{src}"""; Flags: nowait; Check: not IsBootstrapMode and not IsInPlaceMode and WizardIsTaskSelected('offline')
Filename: "{app}\NirmalBootstrapper.exe"; Parameters: "--maintenance --mode=patch"; Flags: nowait; Check: not IsBootstrapMode and not IsInPlaceMode and WizardIsTaskSelected('patch') and not WizardIsTaskSelected('offline')
#endif

[UninstallDelete]
Type: files; Name: "{localappdata}\Nirmal\bootstrap-state.json.new"
Type: files; Name: "{localappdata}\Nirmal\bootstrap-state.json.*.tmp"

[Code]
var
  ModelPage: TInputDirWizardPage;
  PackPage: TInputOptionWizardPage;
  PatchFolder: String;

function IsBootstrapMode: Boolean;
begin
  Result := ExpandConstant('{param:BOOTSTRAP|0}') = '1';
end;

function IsInPlaceMode: Boolean;
begin
  Result := ExpandConstant('{param:INPLACE|0}') = '1';
end;

function ValidFolder(const Value: String): Boolean;
begin
  Result := (Length(Value) > 3) and (Copy(Value, 2, 2) = ':\') and
    (Pos(#10, Value) = 0) and (Pos(#13, Value) = 0);
end;

function DecodeTextFileContent(const Raw: AnsiString): String;
var
  I, RawLen, CodeUnit: Integer;
  Decoded: String;
  Utf8: AnsiString;
begin
  RawLen := Length(Raw);
  if (RawLen >= 2) and (Ord(Raw[1]) = $FF) and (Ord(Raw[2]) = $FE) then
  begin
    Decoded := '';
    I := 3;
    while I + 1 <= RawLen do
    begin
      CodeUnit := (Ord(Raw[I]) and $FF) or ((Ord(Raw[I + 1]) and $FF) shl 8);
      if CodeUnit <> 0 then
        Decoded := Decoded + Chr(CodeUnit);
      I := I + 2;
    end;
    Result := Decoded;
    exit;
  end;
  if (RawLen >= 2) and (Ord(Raw[1]) = $FE) and (Ord(Raw[2]) = $FF) then
  begin
    Decoded := '';
    I := 3;
    while I + 1 <= RawLen do
    begin
      CodeUnit := ((Ord(Raw[I]) and $FF) shl 8) or (Ord(Raw[I + 1]) and $FF);
      if CodeUnit <> 0 then
        Decoded := Decoded + Chr(CodeUnit);
      I := I + 2;
    end;
    Result := Decoded;
    exit;
  end;
  Utf8 := Raw;
  if (RawLen >= 3) and (Ord(Utf8[1]) = $EF) and (Ord(Utf8[2]) = $BB) and (Ord(Utf8[3]) = $BF) then
    Delete(Utf8, 1, 3);
  Result := Utf8Decode(Utf8);
end;

function NormalizeLineEndings(const Value: String): String;
begin
  Result := Value;
  StringChangeEx(Result, #13#10, #10, True);
  StringChangeEx(Result, #13, #10, True);
end;

function ReadModelPath: String;
var
  Raw: AnsiString;
  Rest, Line: String;
  NewLinePos: Integer;
begin
  Result := ExpandConstant('{localappdata}\Nirmal\models');
  if LoadStringFromFile(ExpandConstant('{localappdata}\Nirmal\models.path'), Raw) then
  begin
    Rest := NormalizeLineEndings(DecodeTextFileContent(Raw));
    while Rest <> '' do
    begin
      NewLinePos := Pos(#10, Rest);
      if NewLinePos > 0 then
      begin
        Line := Trim(Copy(Rest, 1, NewLinePos - 1));
        Delete(Rest, 1, NewLinePos);
      end
      else
      begin
        Line := Trim(Rest);
        Rest := '';
      end;
      if (Line <> '') and ValidFolder(Line) then
      begin
        Result := Line;
        exit;
      end;
    end;
  end;
end;

function BuildUpdatedModelsPathContent(const ExistingPath, NewFolder: String): String;
var
  Raw: AnsiString;
  Rest, RawLine, Trimmed, Prefix, Tail: String;
  NewLinePos: Integer;
  Replaced: Boolean;
begin
  if not LoadStringFromFile(ExistingPath, Raw) then
  begin
    Result := NewFolder + #13#10;
    exit;
  end;
  Rest := NormalizeLineEndings(DecodeTextFileContent(Raw));
  Prefix := '';
  Tail := '';
  Replaced := False;
  while Rest <> '' do
  begin
    NewLinePos := Pos(#10, Rest);
    if NewLinePos > 0 then
    begin
      RawLine := Copy(Rest, 1, NewLinePos - 1);
      Delete(Rest, 1, NewLinePos);
    end
    else
    begin
      RawLine := Rest;
      Rest := '';
    end;
    Trimmed := Trim(RawLine);
    if (not Replaced) and (Trimmed <> '') and ValidFolder(Trimmed) then
    begin
      Prefix := Prefix + NewFolder + #13#10;
      Tail := Rest;
      Replaced := True;
      break;
    end
    else
    begin
      Prefix := Prefix + RawLine + #13#10;
    end;
  end;
  if Replaced then
  begin
    if Tail <> '' then
    begin
      StringChangeEx(Tail, #10, #13#10, True);
      Result := Prefix + Tail;
    end
    else
      Result := Prefix;
  end
  else
  begin
    if Trim(Prefix) <> '' then
      Result := NewFolder + #13#10 + Prefix
    else
      Result := NewFolder + #13#10;
  end;
end;

function InitializeSetup: Boolean;
var
  Key, ExistingVersion, ModelDirArg: String;
  FoundPatch: Boolean;
begin
  Result := True;
  if IsBootstrapMode and not IsInPlaceMode then
  begin
    ModelDirArg := ExpandConstant('{param:MODELDIR|}');
    Result := ValidFolder(ModelDirArg);
    if not Result then
      SuppressibleMsgBox('Invalid /MODELDIR path: "' + ModelDirArg + '". Provide a full local folder path such as D:\NirmalModels.', mbError, MB_OK, IDOK);
  end;
#if IsPatch == "yes"
  Key := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{D51D9F19-18B5-4D73-B9CA-5E3776728B40}_is1';
  FoundPatch := RegQueryStringValue(HKCU, Key, 'InstallLocation', PatchFolder) and
    RegQueryStringValue(HKCU, Key, 'DisplayVersion', ExistingVersion) and
    (ExistingVersion = '{#PatchFromVersion}') and FileExists(AddBackslash(PatchFolder) + 'nirmal-studio.exe');
  if not FoundPatch then
    FoundPatch := RegQueryStringValue(HKLM, Key, 'InstallLocation', PatchFolder) and
      RegQueryStringValue(HKLM, Key, 'DisplayVersion', ExistingVersion) and
      (ExistingVersion = '{#PatchFromVersion}') and FileExists(AddBackslash(PatchFolder) + 'nirmal-studio.exe');
  Result := Result and FoundPatch;
  if not FoundPatch then
    SuppressibleMsgBox('This patch requires the existing Nirmal Studio {#PatchFromVersion} folder.', mbError, MB_OK, IDOK);
#endif
end;

procedure InitializeWizard;
begin
  // Inno Setup TColor uses BGR ($00BBGGRR): #090A0D -> $000D0A09, #12151C -> $001C1512, #B8C0CA -> $00CAC0B8.
  WizardForm.Color := $000D0A09;
  WizardForm.MainPanel.Color := $000D0A09;
  WizardForm.InnerPage.Color := $000D0A09;
  WizardForm.WelcomePage.Color := $000D0A09;
  WizardForm.FinishedPage.Color := $000D0A09;
  WizardForm.Font.Color := clWhite;
  WizardForm.PageNameLabel.Font.Color := clWhite;
  WizardForm.PageDescriptionLabel.Font.Color := $00CAC0B8;
  WizardForm.WelcomeLabel1.Font.Color := clWhite;
  WizardForm.WelcomeLabel2.Font.Color := $00CAC0B8;
  WizardForm.FinishedHeadingLabel.Font.Color := clWhite;
  WizardForm.FinishedLabel.Font.Color := $00CAC0B8;
  WizardForm.LicenseLabel1.Font.Color := clWhite;
  WizardForm.LicenseAcceptedRadio.Font.Color := clWhite;
  WizardForm.LicenseNotAcceptedRadio.Font.Color := clWhite;
  WizardForm.SelectDirLabel.Font.Color := clWhite;
  WizardForm.SelectDirBrowseLabel.Font.Color := $00CAC0B8;
  WizardForm.DiskSpaceLabel.Font.Color := $00CAC0B8;
  WizardForm.SelectTasksLabel.Font.Color := clWhite;
  WizardForm.ReadyLabel.Font.Color := clWhite;
  WizardForm.LicenseMemo.Color := $001C1512;
  WizardForm.LicenseMemo.Font.Color := clWhite;
  WizardForm.ReadyMemo.Color := $001C1512;
  WizardForm.ReadyMemo.Font.Color := clWhite;
  WizardForm.InfoBeforeMemo.Color := $001C1512;
  WizardForm.InfoBeforeMemo.Font.Color := clWhite;
  WizardForm.InfoAfterMemo.Color := $001C1512;
  WizardForm.InfoAfterMemo.Font.Color := clWhite;
  WizardForm.DirEdit.Color := $001C1512;
  WizardForm.DirEdit.Font.Color := clWhite;
  WizardForm.GroupEdit.Color := $001C1512;
  WizardForm.GroupEdit.Font.Color := clWhite;
  WizardForm.TasksList.Color := $001C1512;
  WizardForm.TasksList.Font.Color := clWhite;
  WizardForm.ComponentsList.Color := $001C1512;
  WizardForm.ComponentsList.Font.Color := clWhite;
#if IsPatch == "yes"
  WizardForm.DirEdit.Text := PatchFolder;
  WizardForm.DirEdit.Enabled := False;
  WizardForm.DirBrowseButton.Enabled := False;
#else
  ModelPage := CreateInputDirPage(wpSelectDir, 'Model storage', 'Choose the model destination.',
    'Keep this folder separate from the application. Setup preserves existing weights.', False, SetupMessage(msgNewFolderName));
  ModelPage.Add('Model files');
  ModelPage.Values[0] := ReadModelPath;
  ModelPage.Surface.Color := $000D0A09;
  ModelPage.SubCaptionLabel.Font.Color := $00CAC0B8;
  ModelPage.PromptLabels[0].Font.Color := clWhite;
  ModelPage.Edits[0].Color := $001C1512;
  ModelPage.Edits[0].Font.Color := clWhite;
  PackPage := CreateInputOptionPage(ModelPage.ID, 'Restoration pack', 'Select initial models.',
    'Review the selection and licenses in Nirmal Studio Setup.', True, False);
  PackPage.Add('Starter Fast');
  PackPage.Add('Pro Studio');
  PackPage.Add('Full Cinema & Identity');
  PackPage.Values[0] := True;
  PackPage.Surface.Color := $000D0A09;
  PackPage.SubCaptionLabel.Font.Color := $00CAC0B8;
  PackPage.CheckListBox.Color := $001C1512;
  PackPage.CheckListBox.Font.Color := clWhite;
#endif
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
#if IsPatch != "yes"
  Result := (IsBootstrapMode or IsInPlaceMode) and ((PageID = ModelPage.ID) or (PageID = PackPage.ID));
#endif
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Folder: String;
begin
  Result := '';
#if IsPatch == "yes"
  if CompareText(RemoveBackslashUnlessRoot(WizardDirValue), RemoveBackslashUnlessRoot(PatchFolder)) <> 0 then
    Result := 'Patch location does not match the installed Studio folder.';
#else
  if IsInPlaceMode then
    exit;
  if IsBootstrapMode then Folder := ExpandConstant('{param:MODELDIR|}')
  else Folder := Trim(ModelPage.Values[0]);
  if not ValidFolder(Folder) or not ForceDirectories(Folder) then
    Result := 'Choose a writable local model folder.';
#endif
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Folder, Picks, DataDir: String;
begin
#if IsPatch != "yes"
  if CurStep <> ssPostInstall then exit;
  if IsInPlaceMode then exit;
  DataDir := ExpandConstant('{localappdata}\Nirmal\');
  ForceDirectories(DataDir);
  if IsBootstrapMode then Folder := ExpandConstant('{param:MODELDIR|}')
  else Folder := Trim(ModelPage.Values[0]);
  if not SaveStringToFile(DataDir + 'models.path', Utf8Encode(BuildUpdatedModelsPathContent(DataDir + 'models.path', Folder)), False) then
    RaiseException('Could not save the model destination.');
  if IsBootstrapMode then exit;
  Picks := 'kiyo-v4'#13#10'rfdetr-seg-medium'#13#10'fast.span'#13#10;
  if PackPage.Values[1] or PackPage.Values[2] then
    Picks := Picks + 'kiyo-ltx-v1.2'#13#10'restormer-motion'#13#10'fast.realplksr'#13#10;
  if PackPage.Values[2] then
    Picks := Picks + 'codeformer-face'#13#10'gfpgan-v1.4'#13#10'faster-whisper-small'#13#10'fast.realesrgan-x4plus'#13#10;
  if not SaveStringToFile(DataDir + 'initial-model-picks.txt', Utf8Encode(Picks), False) then
    RaiseException('Could not save the initial model selection.');
#endif
end;

function IsSameOrAncestorPath(const Candidate, ProtectedPath: String): Boolean;
var
  CandNorm, ProtNorm, CandPrefix: String;
begin
  Result := False;
  CandNorm := RemoveBackslashUnlessRoot(Trim(Candidate));
  ProtNorm := RemoveBackslashUnlessRoot(Trim(ProtectedPath));
  if (CandNorm = '') or (ProtNorm = '') then exit;
  if CompareText(CandNorm, ProtNorm) = 0 then
  begin
    Result := True;
    exit;
  end;
  CandPrefix := AddBackslash(CandNorm);
  if (Length(ProtNorm) > Length(CandPrefix)) and
     (CompareText(Copy(ProtNorm, 1, Length(CandPrefix)), CandPrefix) = 0) then
    Result := True;
end;

function IsSafeCacheDeletePath(const Target: String): Boolean;
var
  Norm: String;
begin
  Result := False;
  Norm := RemoveBackslashUnlessRoot(Trim(Target));
  if not ValidFolder(Norm) then exit;
  if Length(Norm) <= 3 then exit;
  if IsSameOrAncestorPath(Norm, ExpandConstant('{app}')) then exit;
  if IsSameOrAncestorPath(Norm, ExpandConstant('{localappdata}')) then exit;
  if IsSameOrAncestorPath(Norm, ExpandConstant('{userappdata}')) then exit;
  if IsSameOrAncestorPath(Norm, ExpandConstant('{userprofile}')) then exit;
  if IsSameOrAncestorPath(Norm, ExpandConstant('{win}')) then exit;
  if IsSameOrAncestorPath(Norm, ExpandConstant('{sys}')) then exit;
  Result := True;
end;

function HasReparsePointInPath(const Target: String): Boolean;
var
  FindRec: TFindRec;
  Norm, Parent: String;
begin
  Result := False;
  Norm := RemoveBackslashUnlessRoot(Trim(Target));
  while Length(Norm) > 3 do
  begin
    if FindFirst(Norm, FindRec) then
    begin
      try
        if (FindRec.Attributes and $00000400) <> 0 then
        begin
          Result := True;
          exit;
        end;
      finally
        FindClose(FindRec);
      end;
    end;
    Parent := RemoveBackslashUnlessRoot(ExtractFileDir(Norm));
    if (Parent = '') or (CompareText(Parent, Norm) = 0) then break;
    Norm := Parent;
  end;
end;

procedure SafeDeleteDir(const Target: String);
begin
  if IsSafeCacheDeletePath(Target) and DirExists(Target) and not HasReparsePointInPath(Target) then
    DelTree(Target, True, True, True);
end;

procedure DeleteMatchingFiles(const Dir, Pattern: String);
var
  FindRec: TFindRec;
begin
  if FindFirst(AddBackslash(Dir) + Pattern, FindRec) then
  begin
    try
      repeat
        if FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY = 0 then
          DeleteFile(AddBackslash(Dir) + FindRec.Name);
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  KeepCaches: Integer;
  CustomModels, DefaultModels, DataDir, PromptText: String;
begin
  if (CurUninstallStep = usUninstall) and not UninstallSilent then
  begin
    DataDir := ExpandConstant('{localappdata}\Nirmal');
    DefaultModels := ExpandConstant('{localappdata}\Nirmal\models');
    CustomModels := ReadModelPath;
    PromptText := 'Keep downloaded Nirmal model weights and TensorRT-RTX engine caches for a later reinstall?' + #13#10 + #13#10 +
      'Choose No to remove:' + #13#10;
    if CompareText(RemoveBackslashUnlessRoot(CustomModels), RemoveBackslashUnlessRoot(DefaultModels)) <> 0 then
      PromptText := PromptText + '  - ' + CustomModels + #13#10;
    PromptText := PromptText +
      '  - ' + DefaultModels + #13#10 +
      '  - ' + DataDir + '\downloads' + #13#10 +
      '  - ' + DataDir + '\SetupCache' + #13#10 +
      '  - ' + ExpandConstant('{localappdata}\NirmalStudio\trt_cache') + #13#10 +
      '  - Nirmal bootstrap state and model path metadata';
    KeepCaches := MsgBox(PromptText, mbConfirmation, MB_YESNO or MB_DEFBUTTON1);
    if KeepCaches = IDNO then
    begin
      if CompareText(RemoveBackslashUnlessRoot(CustomModels), RemoveBackslashUnlessRoot(DefaultModels)) <> 0 then
        SafeDeleteDir(CustomModels);
      SafeDeleteDir(DefaultModels);
      SafeDeleteDir(DataDir + '\downloads');
      SafeDeleteDir(DataDir + '\SetupCache');
      SafeDeleteDir(ExpandConstant('{localappdata}\NirmalStudio\trt_cache'));
      DeleteFile(DataDir + '\models.path');
      DeleteFile(DataDir + '\initial-model-picks.txt');
      DeleteFile(DataDir + '\bootstrap-state.json');
      DeleteFile(DataDir + '\bootstrap-state.json.new');
      DeleteMatchingFiles(DataDir, 'bootstrap-state.json.*.tmp');
    end;
  end;
end;
