using System;
using System.IO;
using System.Linq;
using System.Net;
using System.Reflection;
using System.Runtime.Versioning;
using System.Text;
using System.Threading;
using System.Windows;
using System.Windows.Threading;
using Nirmal.Bootstrapper.UI;

#if !NET8_0_OR_GREATER
[assembly: TargetFramework(".NETFramework,Version=v4.8", FrameworkDisplayName = ".NET Framework 4.8")]
[assembly: AssemblyTitle("Nirmal Studio Setup")]
[assembly: AssemblyProduct("Nirmal Studio")]
#endif

namespace Nirmal.Bootstrapper
{
    internal static class Program
    {
        private const string SetupMutexName = @"Local\NirmalOnlineSetup";

        internal static Stream Payload() { return typeof(Program).Assembly.GetManifestResourceStream("app-setup.exe"); }
        internal static string ReadEmbeddedText(string name)
        {
            using (var stream = typeof(Program).Assembly.GetManifestResourceStream(name))
            {
                if (stream == null) throw new InvalidDataException("Missing setup resource " + name);
                using (var reader = new StreamReader(stream)) return reader.ReadToEnd();
            }
        }

        internal static string Arg(string[] args, string key)
        {
            string value = args.FirstOrDefault(a => a.StartsWith("--" + key + "=", StringComparison.OrdinalIgnoreCase));
            return value == null ? null : value.Substring(key.Length + 3);
        }

        internal static void LogSetupFailure(string message)
        {
            try
            {
                string logPath = Preflight.LocalData("Nirmal", "data", "logs", "setup.log");
                string dir = Path.GetDirectoryName(logPath);
                if (!String.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
                string stamped = "[" + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + "] " + message + Environment.NewLine;
                File.AppendAllText(logPath, stamped, new UTF8Encoding(false));
            }
            catch { }
        }

        [STAThread]
        static int Main(string[] args)
        {
            args = args ?? new string[0];
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            string shots = Arg(args, "ui-shots");
            bool silent = args.Any(a => String.Equals(a, "--silent", StringComparison.OrdinalIgnoreCase));
            bool help = args.Any(a => String.Equals(a, "--help", StringComparison.OrdinalIgnoreCase) || String.Equals(a, "-h", StringComparison.OrdinalIgnoreCase));
            bool demo = shots != null || args.Any(a => String.Equals(a, "--ui-demo", StringComparison.OrdinalIgnoreCase)) || Arg(args, "ui-demo") != null;

            if (help)
            {
                Console.WriteLine("Nirmal Studio Setup [--mode=auto|online|offline|patch] [--model-dir=PATH] [--adopt=PATH] [--bundle=PATH] [--silent] [--accept-licenses] [--accept-restricted] [--ui-demo[=fail]] [--ui-shots=DIR]");
                return 0;
            }

            // Skip single-instance mutex for preview/screenshot capture so parallel renders work cleanly.
            bool useMutex = !demo;
            Mutex setupMutex = null;
            bool ownsMutex = false;
            try
            {
                if (useMutex)
                {
                    setupMutex = new Mutex(false, SetupMutexName);
                    try { ownsMutex = setupMutex.WaitOne(0); }
                    catch (AbandonedMutexException) { ownsMutex = true; }
                    if (!ownsMutex)
                    {
                        string msg = "Another Nirmal Studio Setup is already running. Finish or close it before starting another setup.";
                        LogSetupFailure("Single-instance check blocked launch: " + msg);
                        if (silent) Console.Error.WriteLine(msg);
                        else MessageBox.Show(msg, "Nirmal Studio Setup", MessageBoxButton.OK, MessageBoxImage.Information);
                        return 1;
                    }
                }

                AppDomain.CurrentDomain.AssemblyResolve += delegate(object sender, ResolveEventArgs e)
                {
                    var self = typeof(Program).Assembly;
                    return new AssemblyName(e.Name).Name == self.GetName().Name ? self : null;
                };
                var catalog = new Catalog();
                var runner = new InstallerRunner(catalog, demo, shots != null || Arg(args, "ui-demo") == "fail");
                var app = new Application { ShutdownMode = ShutdownMode.OnMainWindowClose };
                app.DispatcherUnhandledException += delegate(object sender, DispatcherUnhandledExceptionEventArgs e)
                {
                    string reason = Preflight.Reason(e.Exception);
                    LogSetupFailure("Unhandled UI exception: " + e.Exception);
                    if (silent)
                    {
                        Console.Error.WriteLine("FAILED: " + reason);
                        e.Handled = true;
                        app.Shutdown(1);
                        return;
                    }
                    OpticalPrismForm.ShowError(app.MainWindow, "Nirmal Studio Setup encountered an unexpected error", reason);
                    if (app.MainWindow != null && app.MainWindow.IsLoaded) e.Handled = true;
                    else { e.Handled = true; app.Shutdown(1); }
                };
                var setup = new SetupWindow(runner, catalog, args, demo);
                if (shots != null) UiDemo.Shoot(setup, shots);
                if (silent && !demo)
                {
                    setup.Window.ShowActivated = setup.Window.ShowInTaskbar = false;
                    setup.Window.Opacity = 0;
                    setup.Window.Loaded += async delegate
                    {
                        try
                        {
                            await setup.InstallAsync();
                            if (!setup.Verified)
                            {
                                string reason = setup.LastError ?? "Preflight, consent, or verification did not complete.";
                                Console.Error.WriteLine("FAILED: " + reason);
                                LogSetupFailure("Silent setup failed: " + reason);
                                app.Shutdown(1);
                                return;
                            }
                            app.Shutdown(0);
                        }
                        catch (Exception ex)
                        {
                            string reason = Preflight.Reason(ex);
                            Console.Error.WriteLine("FAILED: " + reason);
                            LogSetupFailure("Silent setup exception: " + ex);
                            app.Shutdown(1);
                        }
                    };
                }
                return app.Run(setup.Window);
            }
            catch (Exception error)
            {
                string reason = Preflight.Reason(error);
                LogSetupFailure("Fatal startup error: " + error);
                if (!String.IsNullOrWhiteSpace(shots))
                {
                    Directory.CreateDirectory(shots);
                    File.WriteAllText(Path.Combine(shots, "error.txt"), error.ToString());
                }
                else if (silent)
                {
                    Console.Error.WriteLine("FAILED: " + reason);
                }
                else
                {
                    try { OpticalPrismForm.ShowError(null, "Nirmal Studio Setup could not start", reason); }
                    catch { MessageBox.Show(reason, "Nirmal Studio Setup", MessageBoxButton.OK, MessageBoxImage.Error); }
                }
                return 1;
            }
            finally
            {
                if (setupMutex != null)
                {
                    if (ownsMutex)
                    {
                        try { setupMutex.ReleaseMutex(); }
                        catch (ApplicationException) { }
                    }
                    setupMutex.Dispose();
                }
            }
        }
    }
}
