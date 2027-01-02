using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Interop;
using System.Windows.Threading;

namespace Nirmal.Bootstrapper.UI
{
    internal sealed partial class SetupWindow
    {
        readonly string[] args;
        readonly string[] packs = { "Starter", "Pro", "Full", "Custom" };
        readonly CancellationTokenSource lifetime = new CancellationTokenSource();
        readonly DispatcherTimer scanDelay = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(450) };
        CancellationTokenSource scanning;
        LocalWeights local = new LocalWeights();
        bool initializing = true, profileChanged, scanningNow;
        string scanProblem;
        string bundleProblem;
        InstallMode mode;
        string bundle;
        bool maintenance;
        bool Checked(string key) { return Get<ToggleButton>(key).IsChecked == true; }
        int Tier { get { return Array.FindIndex(packs, Checked); } }

        void ShowWelcomeFacts()
        {
            if (!Enum.TryParse(Program.Arg(args, "mode") ?? "Auto", true, out mode) || !Enum.IsDefined(typeof(InstallMode), mode))
                throw new ArgumentException("Use --mode=auto, online, offline or patch.");
            maintenance = args.Contains("--maintenance") && !demo;
            string bundleArg = Program.Arg(args, "bundle");
            if (String.IsNullOrWhiteSpace(bundleArg)) bundleArg = null;
            bundle = Path.GetFullPath(bundleArg ?? AppDomain.CurrentDomain.BaseDirectory);
            string home = demo ? @"C:\Users\Studio\AppData\Local" : Preflight.LocalData();
            string installed = demo ? null : Preflight.ExistingInstall();
            Path_("AppPath").Text = maintenance ? AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\') :
                installed ?? Path.Combine(home, "Programs", "Nirmal Studio");
            Path_("AppPath").IsReadOnly = maintenance;
            Part("AppBrowse").IsEnabled = !maintenance;
            Part("Shortcut").Visibility = maintenance ? Visibility.Collapsed : Visibility.Visible;
            string models = demo ? Path.Combine(home, "Nirmal", "models") : Preflight.SavedModelPath();
            Path_("ModelPath").Text = Program.Arg(args, "model-dir") ?? models;
            Path_("TempPath").Text = Path.Combine(home, "Nirmal", "SetupCache");
            Path_("AdoptPath").Text = Program.Arg(args, "adopt") ?? (demo ? @"D:\Restoration\weights" :
                Environment.GetEnvironmentVariable("NIRMAL_ADOPT_WEIGHTS") ?? (Directory.Exists(models) ? models : ""));
            Get<CheckBox>("Accept").IsChecked = args.Contains("--accept-licenses");
            Get<CheckBox>("Restricted").IsChecked = args.Contains("--accept-restricted");
            Get<RadioButton>("Starter").IsChecked = true;
            Label("WelcomeText").Text = "Set up Nirmal Studio, its CUDA engine and the models you choose. Your footage stays on this computer.";
            Label("WelcomeGpu").Text = Label("OptionsGpu").Text = "Checking NVIDIA hardware…";
            if (demo)
            {
                local = new LocalWeights();
                foreach (Asset a in catalog.All.Where(a => a.Model == "kiyo-v4").Take(3)) local.ByHash[a.Sha256] = a.FileName;
            }
            string picks = Preflight.LocalData("Nirmal", "initial-model-picks.txt");
            if (!demo && (maintenance || mode == InstallMode.Patch) && File.Exists(picks))
                SetPicks(File.ReadAllLines(picks));
            if (!demo && (!maintenance || bundleArg != null) && (mode == InstallMode.Auto || mode == InstallMode.Offline) &&
                File.Exists(Path.Combine(bundle, "model-assets.json")) && Directory.Exists(Path.Combine(bundle, "payloads")))
            {
                try
                {
                    var available = AssetManifest.Parse(File.ReadAllText(Path.Combine(bundle, "model-assets.json")), "model");
                    SetPicks(available.Assets.Select(a => a.Model));
                }
                catch (Exception error)
                {
                    bundleProblem = "Offline bundle manifest could not be read: " + Preflight.Reason(error);
                }
            }
            initializing = false;
            RefreshOptions();
            if (!demo) QueueScan();
            window.Closed += delegate { driveDelay.Stop(); scanDelay.Stop(); lifetime.Cancel(); };
            window.Loaded += async delegate
            {
                try
                {
                    var gpu = demo ? PreflightChecker.Parse(Program.Arg(args, "demo-gpu") ?? "NVIDIA GeForce RTX 4070,12282,621.47,WDDM")
                        : await Task.Run(() => PreflightChecker.Detect(lifetime.Token));
                    if (lifetime.IsCancellationRequested) return;
                    Label("WelcomeGpu").Text = Label("OptionsGpu").Text = gpu.Banner;
                    Label("WelcomeGpu").ToolTip = Label("OptionsGpu").ToolTip = gpu.Nvidia ? "Driver " + gpu.Driver + " · " + gpu.Mode +
                        (gpu.Wddm ? " · CUDA availability is verified after setup" : "") : "CUDA unavailable";
                    if (!gpu.Wddm || gpu.MiB < 5900) Label("WelcomeGpu").Foreground = Label("OptionsGpu").Foreground = Row.Warn;
                    if (!profileChanged && !busy && gpu.Pro && gpu.Wddm) Get<RadioButton>("Pro").IsChecked = true;
                }
                catch (OperationCanceledException) { }
            };
        }

        void SetPicks(IEnumerable<string> keys)
        {
            var chosen = new HashSet<string>(keys);
            foreach (var pair in extras) pair.Value.IsChecked = chosen.Contains(pair.Key);
            int tier = Array.FindIndex(new[] { 0, 1, 2 }, i => new HashSet<string>(Catalog.Pack(i)).SetEquals(chosen.Where(extras.ContainsKey)));
            Get<RadioButton>(tier < 0 ? "Custom" : packs[tier]).IsChecked = true;
            profileChanged = true;
        }

        void WireOptions()
        {
            foreach (var model in Catalog.Tiles)
            {
                var size = Units.Size(catalog.All.Where(a => a.Model == model.Key).Sum(a => a.Bytes));
                var text = new StackPanel();
                text.Children.Add(new TextBlock { Text = model.Title, FontWeight = FontWeights.SemiBold, TextWrapping = TextWrapping.Wrap });
                text.Children.Add(new TextBlock { Text = model.Role + " · " + size, FontSize = 12, Foreground = Row.Ink2, TextWrapping = TextWrapping.Wrap });
                text.Children.Add(new TextBlock { Text = model.Badge, FontSize = 11.5, Foreground = model.Badge.Contains("§") ||
                    model.Badge.Contains("Non-commercial") ? Row.Warn : Row.Accent, TextWrapping = TextWrapping.Wrap });
                var tile = new CheckBox { Content = text, Style = (Style)window.FindResource("Tile"), IsChecked = model.Tier == 0 };
                AutomationProperties.SetName(tile, model.Title + ", " + size + ", " + model.Badge);
                tile.Checked += delegate { RefreshOptions(); };
                tile.Unchecked += delegate { RefreshOptions(); };
                extras.Add(model.Key, tile);
                Get<UniformGrid>("Extras").Children.Add(tile);
            }
            foreach (string name in packs)
            {
                var radio = Get<RadioButton>(name);
                radio.Click += delegate { profileChanged = true; };
                radio.Checked += delegate
                {
                    bool custom = name == "Custom";
                    Part("Extras").Visibility = custom ? Visibility.Visible : Visibility.Collapsed;
                    foreach (string card in packs.Take(3))
                    {
                        var content = (StackPanel)Get<RadioButton>(card).Content;
                        content.Children[1].Visibility = custom ? Visibility.Collapsed : Visibility.Visible;
                    }
                    RefreshOptions();
                };
            }
            for (int i = 0; i < 3; i++)
                Label(packs[i] + "Size").Text = Units.Size(catalog.Select(Catalog.Pack(i)).Where(a => a.Model != null)
                    .GroupBy(a => a.Sha256, StringComparer.OrdinalIgnoreCase).Sum(g => g.First().Bytes)) + " models";
            foreach (string id in new[] { "Accept", "Restricted", "KeepCache" })
            {
                Get<CheckBox>(id).Checked += delegate { RefreshOptions(); };
                Get<CheckBox>(id).Unchecked += delegate { RefreshOptions(); };
            }
            Click("Terms", delegate { OpticalPrismForm.ShowTerms(window, catalog.Select(SelectedKeys())); });
            driveDelay.Interval = TimeSpan.FromMilliseconds(250);
            driveDelay.Tick += delegate { driveDelay.Stop(); RefreshDrives(); };
            scanDelay.Tick += delegate { scanDelay.Stop(); ScanAsync(); };
            foreach (string folder in new[] { "App", "Model", "Temp", "Adopt" })
            {
                var box = Path_(folder + "Path");
                box.TextChanged += delegate { if (folder == "Adopt" && !initializing) QueueScan(); RefreshOptions(); };
                Click(folder + "Browse", delegate
                {
                    try
                    {
                        string picked = FolderPicker.Pick(new WindowInteropHelper(window).Handle, "Choose a folder", box.Text);
                        if (picked != null) box.Text = picked;
                    }
                    catch (COMException e) { ShowProblem(e.Message); }
                });
            }
            Path_("Mirror").TextChanged += delegate { RefreshOptions(); };
            Click("Customize", delegate { Get<RadioButton>("Custom").IsChecked = true; profileChanged = true; Show(Screen.Options); });
            Click("Mode", delegate
            {
                mode = (InstallMode)(((int)mode + 1) % 4);
                RefreshOptions();
            });
            Click("Back", delegate { Show(Screen.Welcome); });
            Click("QuickInstall", delegate { Show(Screen.Options); });
            Click("Install", async delegate { await InstallAsync(); });
        }

        void QueueScan()
        {
            if (scanning != null) scanning.Cancel();
            scanDelay.Stop();
            local = new LocalWeights();
            scanProblem = null;
            scanningNow = !String.IsNullOrWhiteSpace(Path_("AdoptPath").Text);
            if (scanningNow) scanDelay.Start();
            RefreshOptions();
        }

        async void ScanAsync()
        {
            var current = scanning = CancellationTokenSource.CreateLinkedTokenSource(lifetime.Token);
            string folder = Path_("AdoptPath").Text.Trim();
            try
            {
                var result = await Task.Run(() => LocalWeights.Scan(PathPolicy.Folder(folder), catalog.All, current.Token));
                if (!current.IsCancellationRequested) local = result;
            }
            catch (Exception e) { if (!current.IsCancellationRequested) scanProblem = e.Message; }
            finally
            {
                if (!current.IsCancellationRequested) { scanningNow = false; RefreshOptions(); }
                if (scanning == current) scanning = null;
                current.Dispose();
            }
        }

        string[] SelectedKeys()
        {
            return Tier < 3 ? Catalog.Pack(Tier) : extras.Where(pair => pair.Value.IsChecked == true).Select(pair => pair.Key).ToArray();
        }

        InstallOptions ReadOptions()
        {
            var chosen = Preflight.Folders(version, Path_("AppPath").Text, Path_("TempPath").Text, Path_("ModelPath").Text);
            chosen.ModelKeys = SelectedKeys();
            chosen.Mode = mode; chosen.BundleRoot = bundle; chosen.Maintenance = maintenance;
            string adopt = Path_("AdoptPath").Text.Trim();
            try { chosen.AdoptDir = adopt == "" ? null : PathPolicy.Folder(adopt); }
            catch (ArgumentException) { throw new PreflightException("Choose a full local path for existing weights."); }
            chosen.KeepCache = Checked("KeepCache");
            chosen.Accepted = Checked("Accept"); chosen.RestrictedAccepted = Checked("Restricted");
            chosen.DesktopShortcut = Checked("Shortcut");
            try { chosen.Mirror = Transfer.Mirror(Path_("Mirror").Text); }
            catch (InvalidDataException e) { throw new PreflightException(e.Message); }
            return chosen;
        }

        void RefreshOptions()
        {
            if (busy || initializing) return;
            Get<Button>("Mode").Content = "Mode · " + mode;
            var selected = catalog.Select(SelectedKeys());
            var found = selected.Where(local.Found).ToArray();
            long saved = found.GroupBy(a => a.Sha256).Sum(group => group.First().Bytes);
            long bytes = selected.GroupBy(a => a.Sha256).Sum(group => group.First().Bytes) - saved;
            string problem = scanProblem;
            if (problem == null && bundleProblem != null && (mode == InstallMode.Auto || mode == InstallMode.Offline))
                problem = bundleProblem;
            InstallOptions chosen = null;
            try { chosen = ReadOptions(); problem = problem ?? Preflight.Overlap(chosen); }
            catch (PreflightException e) { problem = e.Message; }
            bool restricted = selected.Any(a => a.Model != null && a.Restricted);
            Part("Restricted").Visibility = restricted ? Visibility.Visible : Visibility.Collapsed;
            ShowProblem(problem);
            Part("Install").IsEnabled = problem == null && !scanningNow && Checked("Accept") && (!restricted || Checked("Restricted"));
            Label("Found").Text = scanningNow ? "Checking local SHA-256 pins…" :
                found.Select(a => a.Sha256).Distinct().Count() + " models already found locally (saves " + Units.Size(saved) + ")" +
                (local.Imports.Any() ? " · " + local.Imports.Count() + " GPEN imports" : "") +
                (local.Unverified.Count == 0 ? "" : " · " + local.Unverified.Count + " unverified");
            Label("WelcomeFolder").Text = chosen == null ? problem : "Install location   " + chosen.AppDir;
            bool offline = chosen != null && BootstrapInstaller.Offline(chosen);
            Label("WelcomeDownload").Text = Units.Size(offline ? 0 : bytes);
            Label("DownloadSummary").Text = (offline ? "Offline bundle" : mode == InstallMode.Patch ? "Patch" : "Estimated download")
                + "   ·   " + Units.Size(bytes) + "   ·   " + selected.Count(a => a.Model != null) + " model files";
            if (chosen != null)
                Get<CheckBox>("KeepCache").ToolTip = Preflight.Staging(chosen);
            Label("CustomSize").Text = Units.Size(extras.Where(pair => pair.Value.IsChecked == true)
                .SelectMany(pair => catalog.All.Where(a => a.Model == pair.Key))
                .Concat(catalog.All.Where(a => a.Model != null && a.Required))
                .GroupBy(a => a.Sha256, StringComparer.OrdinalIgnoreCase)
                .Sum(g => g.First().Bytes)) + " models";
            driveRequest++;
            driveDelay.Stop(); driveDelay.Start();
        }
    }
}
