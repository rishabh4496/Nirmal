using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Shell;
using System.Windows.Threading;
using Nirmal.Bootstrapper;
using Nirmal.Bootstrapper.UI;

internal static partial class BootstrapperTests
{
    static void Until(Func<bool> condition)
    {
        var frame = new DispatcherFrame();
        var timeout = DateTime.UtcNow.AddSeconds(8);
        var timer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(25) };
        timer.Tick += delegate { if (condition() || DateTime.UtcNow >= timeout) frame.Continue = false; };
        timer.Start();
        Dispatcher.PushFrame(frame);
        timer.Stop();
        Check(condition(), "WPF timed out");
    }

    sealed class UiFlow : IInstallRunner
    {
        readonly InstallerRunner runner = new InstallerRunner(catalog, true, false);
        internal TaskCompletionSource<bool> Done;
        internal InstallOptions Options;
        public System.Collections.Generic.IList<ItemProgress> Plan(InstallOptions options) { return runner.Plan(options); }
        public void Check(InstallOptions options, CancellationToken token) { runner.Check(options, token); }
        public Task Run(InstallOptions options, IProgress<SetupStatus> output, CancellationToken token)
        {
            Done = new TaskCompletionSource<bool>();
            Options = options;
            token.Register(() => Done.TrySetCanceled());
            for (int i = 0; i < 501; i++)
                output.Report(new SetupStatus { StageId = "models", LogLine = "Verified " + i, Percent = 45, BytesPerSecond = 20000000 });
            return Done.Task;
        }
    }

    static void TestWindow()
    {
        var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
        SynchronizationContext.SetSynchronizationContext(new DispatcherSynchronizationContext());
        var flow = new UiFlow();
        var setup = new SetupWindow(flow, catalog, new[] { "--ui-demo", "--demo-gpu=NVIDIA RTX 3060,6144,600,WDDM" }, true);
        Window window = setup.Window;
        window.ShowActivated = false; window.ShowInTaskbar = false;
        window.WindowStartupLocation = WindowStartupLocation.Manual;
        window.Left = window.Top = -6000;
        window.Show();
        Func<string, object> part = window.FindName;
        Action<string> click = name => ((Button)part(name)).RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        Check(setup.Current == SetupWindow.Screen.Welcome && ((TextBlock)part("WelcomeGpu")).Text.Contains("Starter"), "welcome GPU");
        click("QuickInstall");
        Check(setup.Current == SetupWindow.Screen.Options && !((Button)part("Install")).IsEnabled, "options consent");
        Check(((TextBlock)part("StarterSize")).Text.EndsWith(" models") && ((TextBlock)part("ProSize")).Text.EndsWith(" models") &&
            ((TextBlock)part("FullSize")).Text.EndsWith(" models") && ((TextBlock)part("CustomSize")).Text.EndsWith(" models"), "pack model badges");
        // Verify nested theme parsing does not overwrite Panel with backgroundVoid
        var themeDict = new ResourceDictionary();
        themeDict["Panel"] = new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromArgb(0xC0, 0x11, 0x17, 0x24));
        string themeFile = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "bootstrapper-theme.json");
        string priorTheme = File.Exists(themeFile) ? File.ReadAllText(themeFile) : null;
        try
        {
            File.WriteAllText(themeFile, "{\"backgroundVoid\":\"#090A0D\",\"accents\":{\"demosaic\":\"#22D3EE\"}}");
            OpticalPrismForm.Apply(themeDict);
            var panelBrush = (System.Windows.Media.SolidColorBrush)themeDict["Panel"];
            Check(panelBrush.Color.A == 0xC0, "Panel glass brush preserved");
        }
        finally
        {
            if (priorTheme == null) { if (File.Exists(themeFile)) File.Delete(themeFile); }
            else File.WriteAllText(themeFile, priorTheme);
        }
        foreach (string mode in new[] { "Online", "Offline", "Patch", "Auto" })
        {
            click("Mode");
            Check(((Button)part("Mode")).Content.ToString().Contains(mode), "install mode");
        }
        ((CheckBox)part("Accept")).IsChecked = true;
        Check(((Button)part("Install")).IsEnabled, "starter terms");
        ((RadioButton)part("Full")).IsChecked = true;
        Check(!((Button)part("Install")).IsEnabled, "non-commercial gate");
        setup.DemoCustom(true);
        Check(((UniformGrid)part("Extras")).Children.Count == 10 && ((UniformGrid)part("Extras")).IsVisible, "tile picker");
        ((CheckBox)part("KeepCache")).IsChecked = true;
        ((TextBox)part("Mirror")).Text = "http://bad.invalid";
        Check(!((Button)part("Install")).IsEnabled, "HTTP mirror accepted");
        ((TextBox)part("Mirror")).Text = "https://cdn.example.invalid";
        setup.DemoProblem(true);
        Check(((Border)part("Problem")).IsVisible, "overlap");
        setup.DemoProblem(false);
        Task first = setup.InstallAsync();
        Until(() => setup.Percent == 45 && ((ListBox)part("Terminal")).Items.Count == 502);
        Check(setup.Current == SetupWindow.Screen.Installing && flow.Options.KeepCache && flow.Options.Mirror.Scheme == "https", "install options");
        Check(((NeonBar)part("OverallBar")).Target == 0.45, "progress");
        click("Pause");
        Check(flow.Options.Control.Paused && window.TaskbarItemInfo.ProgressState == TaskbarItemProgressState.Paused, "paused");
        foreach (int limit in new[] { 50, 20, 5, 0 }) { click("Limit"); Check(flow.Options.Control.Limit == limit, "limit selection"); }
        click("Pause");
        Check(!flow.Options.Control.Paused, "resume");
        window.Width = 760; window.Height = 480;
        window.UpdateLayout();
        click("ShowTerminal");
        Check(((ListBox)part("Terminal")).IsVisible, "narrow terminal");
        click("Cancel");
        Check(((Grid)part("Dialog")).IsVisible && !((Grid)part("InstallingScreen")).IsEnabled, "cancel modal");
        click("DialogKeep");
        Check(!((Grid)part("Dialog")).IsVisible, "keep installing");
        flow.Done.TrySetException(new IOException("network interruption"));
        Until(() => first.IsCompleted);
        Check(setup.Current == SetupWindow.Screen.Failed && ((TextBox)part("FailedDetail")).Text.Contains("network interruption"), "failure detail");
        var previous = flow.Done;
        Task retry = setup.InstallAsync();
        Until(() => flow.Done != previous);
        flow.Options.Report = new InstallReport { App = true, Python = true, Media = true, Models = true, Service = true };
        flow.Done.SetResult(true);
        Until(() => retry.IsCompleted);
        Check(setup.Current == SetupWindow.Screen.Finished && ((UniformGrid)part("Readiness")).Children.Count == 6, "Finished checklist");
        Check(((StackPanel)part("FinishedStats")).Children.Count == 4, "stats");
        previous = flow.Done;
        Task cancelled = setup.InstallAsync();
        Until(() => flow.Done != previous);
        click("Pause");
        click("Cancel");
        click("DialogStop");
        Until(() => cancelled.IsCompleted);
        Check(setup.Current == SetupWindow.Screen.Failed && ((TextBlock)part("FailedTitle")).Text.Contains("cancelled"),
            "cancellation from pause");
        window.Close();
        app.Shutdown();
        Console.WriteLine("PASS WPF welcome, packs, terms, cache, mirror, install, taskbar, terminal, cancel, failure, retry, finished");
    }
}
