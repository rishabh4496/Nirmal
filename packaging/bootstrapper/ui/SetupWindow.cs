using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Automation.Peers;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Shell;
using System.Windows.Threading;

namespace Nirmal.Bootstrapper.UI
{
    internal sealed partial class SetupWindow
    {
        internal enum Screen { Welcome, Options, Installing, Finished, Failed }

        private const int TerminalLimit = 5000;

        private readonly Window window;
        private readonly IInstallRunner runner;
        private readonly Catalog catalog;
        private readonly string version;
        private readonly bool demo;
        private readonly Dictionary<string, CheckBox> extras = new Dictionary<string, CheckBox>();
        private readonly ObservableCollection<DownloadRow> downloads = new ObservableCollection<DownloadRow>();
        private readonly Dictionary<string, DownloadRow> downloadById = new Dictionary<string, DownloadRow>(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<DownloadRow, int> rowRank = new Dictionary<DownloadRow, int>();
        private readonly ObservableCollection<TerminalLine> terminal = new ObservableCollection<TerminalLine>();
        private readonly List<StageRow> stages = new List<StageRow>();
        private readonly DispatcherTimer repaint = new DispatcherTimer(DispatcherPriority.Background);
        private readonly DispatcherTimer driveDelay = new DispatcherTimer();
        private readonly Stopwatch elapsed = new Stopwatch();
        private readonly ScaleTransform prismScale = new ScaleTransform(1, 1);
        private readonly TranslateTransform prismMove = new TranslateTransform();
        private readonly BitmapCache prismCache = new BitmapCache();
        private readonly TranslateTransform prismFloat = new TranslateTransform();

        private StatusInbox inbox;
        private CancellationTokenSource cancellation;
        private InstallOptions options;
        private SetupStatus status = new SetupStatus();
        private Screen screen;
        private bool busy, closeWhenStopped, closing, shownOnce, terminalTab, followTerminal = true;
        private int percent, driveRequest, ticks, prismMoves;
        private double speedSum;
        private int speedCount;
        private string stageId;
        private string terminalStageId;

        // Typed shortcuts to the named parts of SetupWindow.xaml.
        private T Get<T>(string name) where T : class
        {
            T found = window.FindName(name) as T;
            if (found == null) throw new InvalidOperationException("SetupWindow.xaml has no " + typeof(T).Name + " called " + name);
            return found;
        }
        private FrameworkElement Part(string name) { return Get<FrameworkElement>(name); }
        private TextBlock Label(string name) { return Get<TextBlock>(name); }
        private TextBox Path_(string name) { return Get<TextBox>(name); }
        private PrismView Prism { get { return Get<PrismView>("Prism"); } }

        internal Window Window { get { return window; } }
        internal Screen Current { get { return screen; } }
        internal bool Verified { get { return screen == Screen.Finished && options != null && options.Report.Ready; } }
        internal int Percent { get { return percent; } }
        internal string LastError { get; private set; }

        public SetupWindow(IInstallRunner runner, Catalog catalog, string[] args, bool demo)
        {
            this.runner = runner; this.catalog = catalog; this.version = "2.0.1"; this.args = args; this.demo = demo;
            var theme = (ResourceDictionary)LoadXaml("Theme.xaml");
            OpticalPrismForm.Apply(theme);
            Application.Current.Resources.MergedDictionaries.Add(theme);
            window = (Window)LoadXaml("SetupWindow.xaml");
            window.Title = "Nirmal v" + version + " Setup";
            Label("TitleText").Text = "Nirmal Studio Setup   /   v" + version + (demo ? "     ·     Preview" : "");
            window.MinWidth = Math.Min(760, SystemParameters.WorkArea.Width);
            window.MinHeight = Math.Min(480, SystemParameters.WorkArea.Height);
            window.Width = Math.Min(1120, SystemParameters.WorkArea.Width - 24);
            window.Height = Math.Min(740, SystemParameters.WorkArea.Height - 24);
            window.TaskbarItemInfo = new TaskbarItemInfo();

            TransformGroup place = new TransformGroup();
            place.Children.Add(prismScale); place.Children.Add(prismMove);
            Part("PrismHost").RenderTransform = place;
            Part("PrismFloat").RenderTransform = prismFloat;
            Prism.CacheMode = prismCache;
            window.DpiChanged += delegate { Arrange(); };

            WireWindow();
            WireOptions();
            WireInstall();
            Part("WelcomeTitle").Focusable = false;
            ShowWelcomeFacts();
            window.Loaded += delegate { Arrange(); Show(Screen.Welcome); Assemble(); };
        }

        private static object LoadXaml(string name)
        {
            string xaml = Program.ReadEmbeddedText(name)
                .Replace("__ASSEMBLY__", typeof(SetupWindow).Assembly.GetName().Name);
            return XamlReader.Parse(xaml);
        }

        // ---- window, screens and the travelling prism ----

        private void WireWindow()
        {
            Click("Minimize", delegate { SystemCommands.MinimizeWindow(window); });
            Click("Maximize", delegate
            {
                if (window.WindowState == WindowState.Maximized) SystemCommands.RestoreWindow(window); else SystemCommands.MaximizeWindow(window);
            });
            Click("CloseButton", delegate { window.Close(); });
            window.StateChanged += delegate
            {
                bool full = window.WindowState == WindowState.Maximized;
                // A maximized window hangs over the screen edge by its resize border.
                Thickness edge = SystemParameters.WindowResizeBorderThickness;
                Part("Root").Margin = full ? new Thickness(edge.Left + 4, edge.Top + 4, edge.Right + 4, edge.Bottom + 4) : new Thickness(0);
                Get<Button>("Maximize").Content = full ? "\uE923" : "\uE922";
                AutomationProperties.SetName(Get<Button>("Maximize"), full ? "Restore" : "Maximize");
            };
            window.SourceInitialized += delegate
            {
                int round = 2, dark = 1; // Windows 11 rounds the corners; older versions ignore both.
                IntPtr handle = new WindowInteropHelper(window).Handle;
                DwmSetWindowAttribute(handle, 33, ref round, 4);
                DwmSetWindowAttribute(handle, 20, ref dark, 4);
            };
            window.SizeChanged += delegate { Arrange(); };
            window.Closing += OnClosing;
            if (Application.Current != null)
            {
                Application.Current.SessionEnding += OnSessionEnding;
                window.Closed += delegate
                {
                    if (Application.Current != null) Application.Current.SessionEnding -= OnSessionEnding;
                };
            }
            window.PreviewKeyDown += delegate(object sender, KeyEventArgs e)
            {
                if (e.Key != Key.Escape) return;
                if (Part("Dialog").IsVisible) { CloseDialog(); e.Handled = true; }
                else if (busy) { AskCancel(false); e.Handled = true; }
                else if (screen == Screen.Options) { Show(Screen.Welcome); e.Handled = true; }
            };
            Click("DialogKeep", delegate { CloseDialog(); });
            Click("DialogStop", delegate { StopInstall(); });
        }

        private void OnSessionEnding(object sender, SessionEndingCancelEventArgs e)
        {
            closing = true;
            CancellationTokenSource source = cancellation;
            if (source != null)
            {
                try { source.Cancel(); }
                catch (ObjectDisposedException) { }
            }
        }

        private void Click(string name, Action action) { Get<Button>(name).Click += delegate { action(); }; }

        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr window, int attribute, ref int value, int size);

        internal void Show(Screen next)
        {
            bool first = !shownOnce;
            shownOnce = true;
            screen = next;
            foreach (Screen each in Enum.GetValues(typeof(Screen)))
            {
                FrameworkElement view = Part(each + "Screen");
                view.BeginAnimation(UIElement.OpacityProperty, null);
                view.Visibility = each == next ? Visibility.Visible : Visibility.Collapsed;
            }
            FrameworkElement shown = Part(next + "Screen");
            MovePrism(!first);
            if (!Motion.Reduced)
            {
                shown.Opacity = 0;
                Motion.To(shown, UIElement.OpacityProperty, 1, 320);
            }
            bool floating = (next == Screen.Welcome || next == Screen.Finished) && !Motion.Reduced;
            prismFloat.BeginAnimation(TranslateTransform.YProperty, floating ? Motion.Loop(-7, 7, 4.5, true) : null);
            Get<PrismScan>("Scan").Run(next == Screen.Installing);
            string focus;
            if (next == Screen.Welcome) focus = "QuickInstall";
            else if (next == Screen.Options) focus = Part("Install").IsEnabled ? "Install" : "Starter";
            else if (next == Screen.Installing) focus = "Cancel";
            else if (next == Screen.Finished) focus = Part("OpenNirmal").IsVisible ? "OpenNirmal" : "FinishedClose";
            else focus = "Retry";
            Part(focus).Focus();
            Get<Button>("QuickInstall").IsDefault = next == Screen.Welcome;
            Get<Button>("Install").IsDefault = next == Screen.Options;
        }

        // The opening shot: loose facets fly together into the Nirmal prism.
        private void Assemble()
        {
            if (Motion.Reduced) return;
            Prism.BeginAnimation(PrismView.ScatterProperty, new System.Windows.Media.Animation.DoubleAnimation(1.3, 0, TimeSpan.FromSeconds(1.5)) {
                EasingFunction = new System.Windows.Media.Animation.QuinticEase { EasingMode = System.Windows.Media.Animation.EasingMode.EaseOut }
            });
        }

        private void MovePrism(bool animate)
        {
            FrameworkElement slot = Part(screen == Screen.Installing ? "InstallSlot" : screen + "Slot");
            window.UpdateLayout();
            Rect at = slot.IsVisible && slot.ActualWidth > 1 && slot.ActualHeight > 1
                ? slot.TransformToAncestor((Visual)Part("Root")).TransformBounds(new Rect(slot.RenderSize)) : Rect.Empty;
            FrameworkElement host = Part("PrismHost");
            int move = ++prismMoves;
            if (at.IsEmpty) { Motion.To(host, UIElement.OpacityProperty, 0, animate ? 200 : 0); return; }
            double size = Math.Min(at.Width, at.Height), scale = size / 400;
            int time = animate ? 750 : 0;
            Motion.To(host, UIElement.OpacityProperty, 1, time);
            Motion.To(prismScale, ScaleTransform.ScaleXProperty, scale, time);
            Motion.To(prismScale, ScaleTransform.ScaleYProperty, scale, time);
            Motion.To(prismMove, TranslateTransform.XProperty, at.Left + (at.Width - size) / 2, time);
            Motion.To(prismMove, TranslateTransform.YProperty, at.Top + (at.Height - size) / 2, time);
            // The scan light and the floating move over a cached picture of the prism; without it every frame redraws the mesh.
            double sharp = scale * VisualTreeHelper.GetDpi(window).DpiScaleX;
            prismCache.RenderAtScale = animate ? Math.Max(sharp, prismCache.RenderAtScale) : sharp;
            if (animate)
            {
                DispatcherTimer landed = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(time + 50) };
                landed.Tick += delegate { landed.Stop(); if (prismMoves == move) prismCache.RenderAtScale = sharp; };
                landed.Start();
            }
            Prism.LineWidth = Math.Max(0.8, Math.Min(2.2, 0.8 / scale)); // hairlines stay visible when the prism is small
        }

        // Small screens and high scaling: less room, same content.
        private void Arrange()
        {
            double width = window.ActualWidth, height = window.ActualHeight;
            bool low = height < 620, narrow = width < 860, tiny = width < 860 || height < 490;
            Part("InstallSlot").Width = Part("InstallSlot").Height = low ? 104 : narrow ? 120 : 150;
            Label("PercentText").FontSize = low ? 46 : 64;
            Label("PercentText").LineHeight = low ? 44 : 60;
            Part("SpeedPanel").Width = narrow ? 210 : 270;
            Part("Graph").Height = low ? 52 : 78;
            Part("FinishedSlot").Height = Part("FinishedSlot").Width = tiny ? 92 : low ? 115 : 184;
            Part("FinishBody").Margin = new Thickness(32, 0, 32, low ? 4 : 24);
            Part("FinishButtons").Margin = new Thickness(0, low ? 8 : 28, 0, 0);
            Part("ChecksBox").Margin = new Thickness(0, low ? 8 : 20, 0, 0);
            Part("FinishedStats").Margin = new Thickness(0, low ? 8 : 22, 0, 0);
            Label("FinishedTitle").FontSize = low ? 28 : 36;
            Label("WelcomeTitle").Text = low ? "Restore video on your own PC." : "Restore video\non your own PC.";
            Label("WelcomeTitle").FontSize = tiny ? 31 : low ? 36 : 46;
            Label("WelcomeTitle").LineHeight = tiny ? 35 : low ? 40 : 50;
            Get<ColumnDefinition>("WelcomeColumn").Width = new GridLength(tiny ? 1.9 : 1.15, GridUnitType.Star);
            Part("WelcomeScreen").Margin = tiny ? new Thickness(30, 0, 20, 14) : new Thickness(56, 0, 40, 28);
            Get<ColumnDefinition>("FailedPrismColumn").Width = new GridLength(narrow ? 0.45 : 0.7, GridUnitType.Star);

            bool stacked = width < 820;
            Get<ColumnDefinition>("OptionsSplit").Width = new GridLength(stacked ? 0 : 28);
            Get<ColumnDefinition>("OptionsSecond").Width = new GridLength(stacked ? 0 : 1, stacked ? GridUnitType.Pixel : GridUnitType.Star);
            Grid.SetColumn(Part("FolderColumn"), stacked ? 0 : 2);
            Grid.SetRow(Part("FolderColumn"), stacked ? 1 : 0);
            Part("FolderColumn").Margin = new Thickness(0, stacked ? 18 : 0, 0, 0);

            Part("ShowTerminal").Visibility = Part("ShowDownloads").Visibility = narrow ? Visibility.Visible : Visibility.Collapsed;
            bool showDownloads = !narrow || !terminalTab, showTerminal = !narrow || terminalTab;
            Part("DownloadsPanel").Visibility = showDownloads ? Visibility.Visible : Visibility.Collapsed;
            Part("TerminalPanel").Visibility = showTerminal ? Visibility.Visible : Visibility.Collapsed;
            Get<ColumnDefinition>("DownloadsColumn").Width = new GridLength(showDownloads ? 1 : 0, GridUnitType.Star);
            Get<ColumnDefinition>("TerminalColumn").Width = new GridLength(!showTerminal ? 0 : narrow ? 1 : 1.25, GridUnitType.Star);
            Get<ColumnDefinition>("PanelSplit").Width = new GridLength(narrow ? 0 : 14);
            if (window.IsLoaded) MovePrism(false);
        }

        // ---- welcome and options ----

        private async void RefreshDrives()
        {
            int request = ++driveRequest;
            InstallOptions chosen;
            try { chosen = ReadOptions(); }
            catch (PreflightException) { Get<StackPanel>("DriveList").Children.Clear(); return; }
            List<DriveNeed> drives;
            try { drives = await Task.Run(() => demo ? new List<DriveNeed> { new DriveNeed { Root = "C:", Free = 186000000000, Needed = catalog.RuntimeMinimum + 2 * catalog.Select(chosen.ModelKeys).Sum(a => a.Bytes), Uses = "Studio, runtime, models and downloads" } } : Preflight.Drives(chosen, catalog)); }
            catch (Exception error)
            {
                if (lifetime.IsCancellationRequested) return;
                if (request == driveRequest) ShowProblem(Preflight.Reason(error));
                return;
            }
            if (lifetime.IsCancellationRequested || request != driveRequest) return;
            Label("WelcomeSpace").Text = Units.Size(drives.Sum(drive => drive.Needed));
            StackPanel list = Get<StackPanel>("DriveList");
            list.Children.Clear();
            foreach (DriveNeed drive in drives)
            {
                bool fits = drive.Free >= drive.Needed;
                DockPanel line = new DockPanel { Margin = new Thickness(0, 0, 0, 5) };
                TextBlock free = new TextBlock {
                    Text = drive.Free < 0 ? "Not available" : Units.Size(drive.Free) + " free" + (fits ? "" : ", not enough"),
                    Foreground = fits ? Row.Ink2 : Row.Bad, FontSize = 12.5
                };
                DockPanel.SetDock(free, Dock.Right);
                line.Children.Add(free);
                line.Children.Add(new TextBlock { Text = drive.Root.TrimEnd('\\') + "  needs " + Units.Size(drive.Needed), FontSize = 13 });
                list.Children.Add(line);
                NeonBar bar = new NeonBar { Height = 6, Margin = new Thickness(0, 0, 0, 4), Tone = fits ? Palette.Accent : Palette.Bad };
                bar.Value = drive.Free > 0 ? Math.Min(1, (double)drive.Needed / drive.Free) : 1;
                AutomationProperties.SetName(bar, "Share of the free space on " + drive.Root + " this install needs");
                list.Children.Add(bar);
                list.Children.Add(new TextBlock { Text = "For " + drive.Uses, Foreground = Row.Ink3, FontSize = 12, Margin = new Thickness(0, 0, 0, 12), TextWrapping = TextWrapping.Wrap });
            }
        }

        private void ShowProblem(string text)
        {
            Label("ProblemText").Text = text ?? "";
            Part("Problem").Visibility = text == null ? Visibility.Collapsed : Visibility.Visible;
        }

        // ---- installing ----

        private void WireInstall()
        {
            int number = 0;
            foreach (StageInfo stage in BootstrapInstaller.Stages) stages.Add(new StageRow(stage, ++number));
            Get<ItemsControl>("StageList").ItemsSource = stages;
            Get<ItemsControl>("DownloadList").ItemsSource = downloads;
            ListBox output = Get<ListBox>("Terminal");
            output.ItemsSource = terminal;
            output.AddHandler(ScrollViewer.ScrollChangedEvent, new ScrollChangedEventHandler(delegate(object sender, ScrollChangedEventArgs e)
            {
                if (e.ExtentHeightChange != 0 || e.ViewportHeightChange != 0)
                {
                    if (followTerminal) ((ScrollViewer)e.OriginalSource).ScrollToEnd();
                }
                else if (e.VerticalChange != 0) followTerminal = e.VerticalOffset >= e.ExtentHeight - e.ViewportHeight - 1;
                Part("JumpToEnd").Visibility = followTerminal ? Visibility.Collapsed : Visibility.Visible;
            }));
            output.PreviewKeyDown += delegate(object sender, KeyEventArgs e)
            {
                if (e.Key != Key.C || Keyboard.Modifiers != ModifierKeys.Control) return;
                Copy(String.Join(Environment.NewLine, output.Items.Cast<TerminalLine>().Where(output.SelectedItems.Contains).Select(l => l.Text)));
                e.Handled = true;
            };
            Click("JumpToEnd", delegate { followTerminal = true; if (terminal.Count > 0) output.ScrollIntoView(terminal[terminal.Count - 1]); });
            Click("ShowTerminal", delegate { terminalTab = true; Arrange(); Part("ShowDownloads").Focus(); });
            Click("ShowDownloads", delegate { terminalTab = false; Arrange(); Part("ShowTerminal").Focus(); });
            Click("Pause", delegate
            {
                if (!busy) return;
                var control = options.Control;
                control.Pause(!control.Paused);
                Get<Button>("Pause").Content = control.Paused ? "_Resume" : "_Pause";
                window.TaskbarItemInfo.ProgressState = control.Paused ? TaskbarItemProgressState.Paused : TaskbarItemProgressState.Normal;
            });
            Click("Limit", delegate
            {
                if (!busy) return;
                var control = options.Control;
                int[] limits = TransferControl.Limits;
                control.SetLimit(limits[(Array.IndexOf(limits, control.Limit) + 1) % limits.Length]);
                Get<Button>("Limit").Content = "Speed limit · " + (control.Limit == 0 ? "Unlimited" : control.Limit + " MB/s");
            });
            Click("Cancel", delegate { AskCancel(false); });
            CheckBox launch = Get<CheckBox>("Launch"), live = Get<CheckBox>("LaunchLive");
            live.SetBinding(CheckBox.IsCheckedProperty, new System.Windows.Data.Binding("IsChecked") { Source = launch, Mode = System.Windows.Data.BindingMode.TwoWay });
            foreach (string name in new string[] { "CopyLogLive", "CopyLog" })
            {
                Button button = Get<Button>(name);
                button.Click += delegate { CopyLog(button); };
            }
            foreach (string name in new string[] { "OpenLogLive", "OpenLog", "FinishedLog" }) Click(name, OpenLog);
            Click("Retry", async delegate { await InstallAsync(); });
            Click("ChangeOptions", delegate { Show(Screen.Options); RefreshOptions(); });
            Click("FailedClose", delegate { window.Close(); });
            Click("FinishedClose", delegate { window.Close(); });
            Click("OpenNirmal", delegate { if (LaunchNirmal()) window.Close(); });
            repaint.Interval = TimeSpan.FromMilliseconds(125);
            repaint.Tick += delegate { Repaint(false); };
        }

        internal async Task InstallAsync()
        {
            if (busy) return;
            LastError = null;
            try
            {
                options = ReadOptions();
                Catalog.RequireConsent(options, catalog.Select(options.ModelKeys));
            }
            catch (PreflightException error) { LastError = error.Message; Show(Screen.Options); ShowProblem(error.Message); return; }

            busy = true; closeWhenStopped = false;
            cancellation = new CancellationTokenSource();
            StatusInbox box = inbox = new StatusInbox();
            BeginInstallScreen();
            Exception failure = null;
            CancellationToken token = cancellation.Token;
            try
            {
                await Task.Run(delegate { runner.Check(options, token); }, token);
                token.ThrowIfCancellationRequested();
                await runner.Run(options, box, token);
            }
            catch (Exception error) { failure = error; }

            repaint.Stop();
            Repaint(true);
            elapsed.Stop();
            // Killing child processes can surface as some other error; what counts is that the person asked to stop.
            bool cancelled = failure != null && token.IsCancellationRequested;
            busy = false;
            cancellation.Dispose();
            cancellation = null;
            CloseDialog();
            if (closing || (closeWhenStopped && cancelled)) { closing = true; window.Close(); return; }
            if (failure == null)
            {
                if (options != null && !options.Report.Ready) LastError = "One or more local readiness checks failed.";
                ShowFinished();
            }
            else if (failure is PreflightException)
            {
                LastError = failure.Message;
                window.TaskbarItemInfo.ProgressState = TaskbarItemProgressState.None;
                Motion.To(Prism, PrismView.BuildProperty, 1, 900);
                Show(Screen.Options);
                RefreshOptions();
                ShowProblem(failure.Message);
            }
            else
            {
                LastError = cancelled ? "Setup was cancelled." : Preflight.Reason(failure);
                ShowStopped(cancelled ? null : failure);
            }
        }

        private void BeginInstallScreen()
        {
            percent = 0; stageId = terminalStageId = null; ticks = 0; speedSum = 0; speedCount = 0;
            followTerminal = true;
            status = new SetupStatus();
            Get<Button>("Pause").Content = "_Pause";
            Get<Button>("Limit").Content = "Speed limit · Unlimited";
            elapsed.Restart();
            downloads.Clear(); downloadById.Clear(); rowRank.Clear(); terminal.Clear();
            foreach (ItemProgress item in runner.Plan(options)) UpdateDownload(item);
            foreach (StageRow stage in stages) stage.Set(StageRow.Phase.Waiting, -1);
            Get<NeonBar>("OverallBar").Target = 0;
            Get<SpeedGraph>("Graph").Clear();
            Get<ScrollViewer>("DownloadScroll").ScrollToTop();
            Label("PercentText").Text = "0%";
            Label("StatusText").Text = "Checking folders and free space...";
            Get<Button>("Cancel").IsEnabled = true;
            Get<Button>("Cancel").Content = "_Cancel";
            window.TaskbarItemInfo.ProgressState = TaskbarItemProgressState.Indeterminate;
            Motion.To(Prism, PrismView.ScatterProperty, 0, 400);
            Motion.To(Prism, PrismView.BuildProperty, 0, 1100);
            ShowNumbers();
            Show(Screen.Installing);
            repaint.Start();
        }

        // Runs eight times a second at most, however much the engine reports.
        private void Repaint(bool everything)
        {
            StatusInbox.Batch batch = inbox.Take(everything);
            foreach (ItemProgress item in batch.Items) UpdateDownload(item);
            SetupStatus latest = batch.Latest;
            bool percentChanged = false;
            if (latest != null)
            {
                status = latest;
                int clamped = Math.Max(0, Math.Min(100, latest.Percent));
                if (clamped > percent)
                {
                    percent = clamped;
                    percentChanged = true;
                    Label("PercentText").Text = percent + "%";
                    Get<NeonBar>("OverallBar").Target = percent / 100.0;
                    Motion.Slow(Prism, PrismView.BuildProperty, percent / 100.0, 500);
                    window.TaskbarItemInfo.ProgressState = options.Control.Paused ? TaskbarItemProgressState.Paused : TaskbarItemProgressState.Normal;
                    window.TaskbarItemInfo.ProgressValue = percent / 100.0;
                }
                if (!String.IsNullOrWhiteSpace(latest.Message) && !cancellation.IsCancellationRequested) Label("StatusText").Text = latest.Message;
                ShowStage(latest);
            }
            foreach (KeyValuePair<string, string> line in batch.Lines)
            {
                if (line.Key != null && line.Key != terminalStageId)
                {
                    terminalStageId = line.Key;
                    StageRow stage = stages.FirstOrDefault(s => s.Id == terminalStageId);
                    if (stage != null) terminal.Add(TerminalLine.Stage(stage.Title));
                }
                terminal.Add(TerminalLine.From(line.Value));
            }
            while (terminal.Count > TerminalLimit) terminal.RemoveAt(0);

            if (++ticks % 4 == 0)
            {
                Get<SpeedGraph>("Graph").Push(options.Control.Paused ? 0 : status.BytesPerSecond);
                if (!options.Control.Paused && status.BytesPerSecond > 0) { speedSum += status.BytesPerSecond; speedCount++; }
            }
            // Keep header PercentText and terminal LiveText in lockstep whenever percent advances.
            if (percentChanged || ticks % 2 == 0 || everything) ShowNumbers();
        }

        private void ShowStage(SetupStatus latest)
        {
            int index = stages.FindIndex(stage => stage.Id == latest.StageId);
            if (index < 0) return;
            for (int i = 0; i < stages.Count; i++)
                stages[i].Set(i < index || percent == 100 ? StageRow.Phase.Done : i == index ? StageRow.Phase.Active : StageRow.Phase.Waiting,
                    i == index && percent < 100 ? latest.StagePercent : -1);
            if (stageId == latest.StageId) return;
            stageId = latest.StageId;
            AutomationPeer peer = UIElementAutomationPeer.FromElement(Label("StatusText"));
            if (peer != null) peer.RaiseAutomationEvent(AutomationEvents.LiveRegionChanged);
        }

        private void ShowNumbers()
        {
            double speed = options.Control.Paused ? 0 : status.BytesPerSecond;
            bool files = status.StageId == "engine" || status.StageId == "models";
            Label("SpeedText").Text = Units.Speed(speed);
            Label("BitsText").Text = speed <= 0 ? "Idle" : Units.Bits(speed);
            Label("EtaText").Text = options.Control.Paused ? "Paused" : files && status.EtaSeconds >= 0 ? "About " + Units.Time(status.EtaSeconds) + " left"
                : status.StageId == null ? "Getting ready" : Step();
            Label("TotalText").Text = status.DownloadTotalBytes > 0
                ? Units.Pair(status.DownloadedBytes, status.DownloadTotalBytes) + " processed" : "Nothing downloaded yet";
            Label("ElapsedText").Text = "Running for " + Units.Time((long)elapsed.Elapsed.TotalSeconds);
            int active = downloads.Count(row => row.Active), done = downloads.Count(row => row.Finished);
            Label("DownloadCounts").Text = done + " of " + downloads.Count + " done" + (active > 0 ? ", " + active + " active" : "");
            ShowLiveBars();
        }

        private string Step()
        {
            int index = stages.FindIndex(stage => stage.Id == status.StageId);
            return index < 0 ? "" : "Step " + (index + 1) + " of " + stages.Count + ": " + stages[index].Title;
        }

        // The pinned dashboard under the log, drawn with block characters like the Pinokio terminal.
        private void ShowLiveBars()
        {
            TextBlock live = Label("LiveText");
            if (!live.IsVisible) return;
            int columns = (int)((live.ActualWidth > 40 ? live.ActualWidth : 480) / 7.05);
            int nameWidth = columns < 70 ? 14 : 22, barWidth = Math.Max(8, Math.Min(34, columns - nameWidth - 34));
            live.Inlines.Clear();
            List<DownloadRow> active = downloads.Where(row => row.Active).Take(4).ToList();
            foreach (DownloadRow row in active)
            {
                string numbers = row.Item.State == ItemState.Verifying ? " " + row.Detail
                    : !row.Known ? " " + row.Detail
                    : " " + ((int)(row.Part * 100)).ToString().PadLeft(3) + "%  " + Units.Speed(options.Control.Paused ? 0 : row.Item.BytesPerSecond).PadLeft(9);
                LiveBar(live, row.Name, nameWidth, row.Busy ? -1 : row.Part, barWidth, Row.Accent, numbers);
            }
            LiveBar(live, "Total", nameWidth, percent / 100.0, barWidth, Row.Hot, " " + percent.ToString().PadLeft(3) + "%  "
                + (!options.Control.Paused && status.BytesPerSecond > 0 ? Units.Bits(status.BytesPerSecond).PadLeft(9) : ""));
        }

        private void LiveBar(TextBlock live, string name, int nameWidth, double part, int barWidth, Brush brush, string numbers)
        {
            if (live.Inlines.Count > 0) live.Inlines.Add(new LineBreak());
            live.Inlines.Add(new Run((name.Length > nameWidth - 1 ? name.Substring(0, nameWidth - 2) + "\u2026" : name).PadRight(nameWidth)) { Foreground = Row.Ink });
            string bar;
            if (part < 0)
            {
                int at = ticks / 2 % barWidth; // a short block that walks along: working, amount unknown
                bar = new string('\u2591', at) + new string('\u2588', Math.Min(3, barWidth - at)) + new string('\u2591', Math.Max(0, barWidth - at - 3));
                live.Inlines.Add(new Run(bar) { Foreground = brush });
            }
            else
            {
                int filled = (int)Math.Round(part * barWidth);
                live.Inlines.Add(new Run(new string('\u2588', filled)) { Foreground = brush });
                live.Inlines.Add(new Run(new string('\u2591', barWidth - filled)) { Foreground = Row.Ink3 });
            }
            live.Inlines.Add(new Run(numbers) { Foreground = Row.Ink2 });
        }

        // Running downloads stay on top, then the waiting ones, then the finished ones (newest first).
        private void UpdateDownload(ItemProgress item)
        {
            DownloadRow row;
            if (!downloadById.TryGetValue(item.Id, out row))
            {
                row = new DownloadRow(item);
                downloadById[item.Id] = row;
                downloads.Add(row);
            }
            row.Update(item);
            int from = downloads.IndexOf(row);
            int to = downloads.Count(other => other != row && (other.Rank < row.Rank || (other.Rank == row.Rank && !row.Finished)));
            if (rowRank.ContainsKey(row) && rowRank[row] == row.Rank) return;
            rowRank[row] = row.Rank;
            if (from != to) downloads.Move(from, to);
        }

        // ---- cancel, finish, fail ----

        private void AskCancel(bool thenClose)
        {
            if (!busy || cancellation.IsCancellationRequested) { closeWhenStopped |= thenClose; return; }
            closeWhenStopped = thenClose;
            Label("DialogText").Text = "Files that are already downloaded and verified are kept, so setup can continue from there next time."
                + (thenClose ? " Setup closes as soon as it has stopped." : "");
            Part("InstallingScreen").IsEnabled = false;
            Part("Dialog").Visibility = Visibility.Visible;
            Part("DialogKeep").Focus();
        }

        private void CloseDialog()
        {
            if (!Part("Dialog").IsVisible) return;
            closeWhenStopped = false;
            Part("Dialog").Visibility = Visibility.Collapsed;
            Part("InstallingScreen").IsEnabled = true;
            if (screen == Screen.Installing) Part("Cancel").Focus();
        }

        private void StopInstall()
        {
            Part("Dialog").Visibility = Visibility.Collapsed;
            Part("InstallingScreen").IsEnabled = true;
            if (!busy || cancellation.IsCancellationRequested) return;
            Get<Button>("Cancel").IsEnabled = false;
            Get<Button>("Cancel").Content = "Cancelling...";
            Label("StatusText").Text = "Stopping safely...";
            CancellationTokenSource source = cancellation;
            Task.Run(delegate { try { source.Cancel(); } catch (ObjectDisposedException) { } }); // stopping child processes can take seconds
        }

        private void OnClosing(object sender, CancelEventArgs e)
        {
            if (!busy || closing) return;
            e.Cancel = true;
            AskCancel(true);
        }

        private void ShowFinished()
        {
            window.TaskbarItemInfo.ProgressState = TaskbarItemProgressState.None;
            var report = options.Report;
            bool launched = report.Ready && !demo && Checked("Launch") && LaunchNirmal();
            Label("FinishedTitle").Text = report.Ready ? "Nirmal Studio is ready" : "Setup needs attention";
            Label("FinishedText").Text = report.Ready ? (options.KeepCache ? "Offline bundle saved in " + Preflight.Staging(options)
                : "Local checks passed. Your selected model files match their SHA-256 pins.")
                : "Some local checks failed. Open the setup log before processing video.";
            var card = Get<System.Windows.Controls.Primitives.UniformGrid>("Readiness");
            card.Children.Clear();
            Action<string, bool> check = (name, ok) => card.Children.Add(new TextBlock {
                Text = (ok ? "✓   " : "!   ") + name, Foreground = ok ? Row.Ok : Row.Warn, FontSize = 13,
                Margin = new Thickness(0, 4, 16, 4), TextWrapping = TextWrapping.Wrap });
            check("App Shell", report.App);
            check("Python 3.12 CUDA Engine", report.Python);
            check("FFmpeg Media Tools", report.Media);
            check("SHA-256 Model Pins", report.Models);
            check("Core imports", report.Service);
            check(report.Ready ? "Offline Mode Ready" : "Offline checks incomplete", report.Ready);
            Part("OpenNirmal").Visibility = launched ? Visibility.Collapsed : Visibility.Visible;
            Get<Button>("FinishedClose").Style = (Style)window.FindResource(launched ? "Primary" : "Quiet");
            StackPanel stats = Get<StackPanel>("FinishedStats");
            stats.Children.Clear();
            AddStat(stats, Units.Size(report.Bytes), "Tools & Models");
            AddStat(stats, report.Adopted.ToString(), "Adopted Locally");
            AddStat(stats, Units.Time((long)elapsed.Elapsed.TotalSeconds), "Total Time");
            AddStat(stats, speedCount > 0 ? Units.Speed(speedSum / speedCount) : "—", "Average Speed");
            Motion.To(Prism, PrismView.BuildProperty, 1, 900);
            Show(Screen.Finished);
        }

        private static void AddStat(StackPanel stats, string value, string label)
        {
            StackPanel stat = new StackPanel { Margin = new Thickness(22, 0, 22, 0) };
            stat.Children.Add(new TextBlock { Text = value, FontFamily = Row.Text, FontSize = 24, HorizontalAlignment = HorizontalAlignment.Center });
            stat.Children.Add(new TextBlock { Text = label, Foreground = Row.Ink2, FontSize = 13, HorizontalAlignment = HorizontalAlignment.Center });
            stats.Children.Add(stat);
        }

        private void ShowStopped(Exception failure)
        {
            Motion.To(Prism, PrismView.BuildProperty, 1, 550);
            StageRow at = stages.FirstOrDefault(stage => stage.State == StageRow.Phase.Active);
            if (at != null && failure != null) at.Set(StageRow.Phase.Failed, -1);
            window.TaskbarItemInfo.ProgressState = failure == null ? TaskbarItemProgressState.None : TaskbarItemProgressState.Error;
            Label("FailedTitle").Text = failure == null ? "Setup was cancelled" : "Setup could not finish";
            Label("FailedText").Text = (failure == null ? "Nirmal is not fully installed yet." : at == null ? "It stopped before the first step." : "It stopped at step "
                + (stages.IndexOf(at) + 1) + " of " + stages.Count + ", " + at.Title + ".")
                + " Files that were downloaded and verified are kept, so " + (failure == null ? "continuing" : "trying again") + " picks up from there.";
            Part("FailedBox").Visibility = failure == null ? Visibility.Collapsed : Visibility.Visible;
            Path_("FailedDetail").Text = failure == null ? "" : Preflight.Reason(failure);
            Get<Button>("Retry").Content = failure == null ? "_Continue setup" : "_Try again";
            Motion.To(Prism, PrismView.ScatterProperty, failure == null ? 0 : 0.17, 700);
            Show(Screen.Failed);
        }

        private bool LaunchNirmal()
        {
            if (demo) return true;
            string executable = Path.Combine(options.AppDir, "nirmal-studio.exe");
            try
            {
                if (!File.Exists(executable)) return false;
                var start = new ProcessStartInfo(executable) { WorkingDirectory = options.AppDir, UseShellExecute = false };
                start.EnvironmentVariables["NIRMAL_MODELS_ROOT"] = options.ModelsDir;
                Process.Start(start);
                return true;
            }
            catch (Win32Exception) { return false; }
        }

        // ---- log ----

        private string TerminalText()
        {
            return "Nirmal Setup v" + version + Environment.NewLine + String.Join(Environment.NewLine, terminal.Select(line => line.Text));
        }

        private void CopyLog(Button button)
        {
            string text = TerminalText();
            if (Path_("FailedDetail").Text.Length > 0 && screen == Screen.Failed) text += Environment.NewLine + "Error: " + Path_("FailedDetail").Text;
            object before = button.Tag ?? (button.Tag = button.Content);
            button.Content = Copy(text) ? "Copied" : "Clipboard is busy";
            DispatcherTimer back = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1.6) };
            back.Tick += delegate { back.Stop(); button.Content = before; };
            back.Start();
        }

        private static bool Copy(string text)
        {
            try { Clipboard.SetDataObject(text, true); return true; }
            catch (ExternalException) { return false; } // another program is holding the clipboard
        }

        private void OpenLog()
        {
            string file = Preflight.LocalData("Nirmal", "data", "logs", "setup.log");
            try
            {
                if (demo || !File.Exists(file))
                {
                    file = Path.Combine(Path.GetTempPath(), "nirmal-setup-log.txt");
                    File.WriteAllText(file, TerminalText(), new UTF8Encoding(false));
                }
                Process.Start(new ProcessStartInfo(file) { UseShellExecute = true });
            }
            catch (Exception error)
            {
                if (!(error is IOException || error is UnauthorizedAccessException || error is Win32Exception)) throw;
                try { Process.Start("explorer.exe", "/select,\"" + file + "\""); } catch (Win32Exception) { }
            }
        }

        // ---- developer hooks used by UiDemo ----

        internal void DemoCustom(bool on)
        {
            Get<RadioButton>(on ? "Custom" : "Pro").IsChecked = true;
            if (on)
            {
                foreach (var pair in extras) pair.Value.IsChecked = Catalog.Pack(1).Contains(pair.Key);
                Get<CheckBox>("Accept").IsChecked = Get<CheckBox>("Restricted").IsChecked = true;
            }
        }
        internal void DemoProblem(bool on) { Path_("ModelPath").Text = on ? Path.Combine(Path_("AppPath").Text, "models") : @"C:\Users\Studio\AppData\Local\Nirmal\models"; }
        internal void DemoCancelDialog(bool on) { if (on) AskCancel(false); else CloseDialog(); }
        internal void DemoTerminal(bool on) { terminalTab = on; Arrange(); }
    }
}
