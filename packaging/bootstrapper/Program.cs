using System;
using System.Diagnostics;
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
        private const string StudioInstanceMutexName = @"Local\NirmalStudioInstance";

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

        private const int WaitParentTimeoutMs = 20000;
        private const int StudioInstanceMutexWaitTimeoutMs = 10000;
        private const int SetupMutexWaitTimeoutMs = 30000;
        private const int SetupInstallerTimeoutMs = 300000;

        internal static string ResolveFailedVersionArg(string[] args)
        {
            string raw = Arg(args, "update-version");
            if (String.IsNullOrWhiteSpace(raw)) return "unknown";
            string trimmed = raw.Trim();
            foreach (char ch in trimmed)
            {
                bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')
                    || ch == '.' || ch == '-' || ch == '+';
                if (!ok) return "unknown";
            }
            return trimmed;
        }

        internal static string ResolveInPlaceInstallDir(string[] args)
        {
            string installDir = Arg(args, "install-dir");
            if (String.IsNullOrWhiteSpace(installDir))
                installDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "Nirmal Studio");
            return Path.GetFullPath(installDir.Trim().Trim('"'));
        }

        internal static string BuildInPlaceUpdateArguments(string installDir, string modelDir)
        {
            string args = "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /INPLACE=1 "
                + ProcessRunner.QuoteArgument("/DIR=" + installDir);
            if (!String.IsNullOrWhiteSpace(modelDir) && Directory.Exists(modelDir))
                args += " " + ProcessRunner.QuoteArgument("/MODELDIR=" + modelDir);
            return args;
        }

        private static void KillProcessTree(Process process)
        {
            try
            {
                if (process == null || process.HasExited) return;
                try
                {
                    var killer = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "taskkill.exe"),
                        "/PID " + process.Id + " /T /F")
                    {
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                    using (var killProc = Process.Start(killer))
                    {
                        if (killProc != null) killProc.WaitForExit(5000);
                    }
                }
                catch { }
                if (!process.HasExited) process.Kill();
            }
            catch { }
        }

        internal static void TryRelaunchStudio(string installDir, string arguments = null)
        {
            try
            {
                string studioExe = Path.Combine(installDir, "nirmal-studio.exe");
                if (File.Exists(studioExe) && new FileInfo(studioExe).Length > 0)
                {
                    var psi = new ProcessStartInfo(studioExe)
                    {
                        UseShellExecute = true,
                        WorkingDirectory = installDir
                    };
                    if (!String.IsNullOrWhiteSpace(arguments))
                        psi.Arguments = arguments;
                    Process.Start(psi);
                }
            }
            catch (Exception relaunchError)
            {
                LogSetupFailure("Failed to relaunch existing Studio executable: " + relaunchError);
            }
        }

        internal static int RunInPlaceUpdate(string[] args, out bool parentExited)
        {
            parentExited = true;
            string installDir = ResolveInPlaceInstallDir(args);

            string waitPidRaw = Arg(args, "wait-pid");
            int waitPid;
            if (!String.IsNullOrWhiteSpace(waitPidRaw) && Int32.TryParse(waitPidRaw.Trim(), out waitPid) && waitPid > 0)
            {
                bool exited = true;
                try
                {
                    using (var proc = Process.GetProcessById(waitPid))
                    {
                        exited = proc.WaitForExit(WaitParentTimeoutMs);
                    }
                }
                catch (ArgumentException)
                {
                    // Process already exited before we could open it.
                    exited = true;
                }
                catch (InvalidOperationException)
                {
                    exited = true;
                }
                if (!exited)
                {
                    parentExited = false;
                    throw new TimeoutException("Timed out waiting for Nirmal Studio (PID " + waitPid + ") to exit before updating.");
                }
                // Give Windows a brief moment to release the executable image mapping after process exit.
                Thread.Sleep(350);
            }

            bool relaunch = args.Any(a => String.Equals(a, "--relaunch", StringComparison.OrdinalIgnoreCase));
            using (var setupMutex = new Mutex(false, SetupMutexName))
            using (var studioMutex = new Mutex(false, StudioInstanceMutexName))
            {
                bool ownsMutex = false;
                bool ownsStudioMutex = false;
                try
                {
                    try { ownsMutex = setupMutex.WaitOne(SetupMutexWaitTimeoutMs); }
                    catch (AbandonedMutexException) { ownsMutex = true; }
                    if (!ownsMutex)
                        throw new IOException("Another Nirmal Studio Setup is already running. Finish or close it before updating.");

                    try { ownsStudioMutex = studioMutex.WaitOne(StudioInstanceMutexWaitTimeoutMs); }
                    catch (AbandonedMutexException) { ownsStudioMutex = true; }
                    if (!ownsStudioMutex)
                        throw new IOException("Another Nirmal Studio instance is still running. Close it before updating.");

                    using (var input = Payload())
                    {
                        if (input == null || input.Length < 1024)
                            throw new IOException("In-place update requires a full installer build with embedded payload.");
                        string modelDir = null;
                        try
                        {
                            string candidate = Preflight.SavedModelPath();
                            if (!String.IsNullOrWhiteSpace(candidate) && Directory.Exists(candidate))
                                modelDir = candidate;
                        }
                        catch { }

                        string staging = Path.Combine(Path.GetTempPath(), "NirmalUpdate-" + Guid.NewGuid().ToString("N"));
                        Directory.CreateDirectory(staging);
                        string file = Path.Combine(staging, "NirmalUpdateSetup.exe");
                        try
                        {
                            using (var output = new FileStream(file, FileMode.CreateNew, FileAccess.Write))
                                input.CopyTo(output, 131072);
                            var startInfo = new ProcessStartInfo(file)
                            {
                                UseShellExecute = false,
                                CreateNoWindow = true,
                                WorkingDirectory = staging,
                                Arguments = BuildInPlaceUpdateArguments(installDir, modelDir)
                            };
                            using (var setupProc = Process.Start(startInfo))
                            {
                                if (setupProc == null) throw new IOException("Could not launch silent update payload.");
                                if (!setupProc.WaitForExit(SetupInstallerTimeoutMs))
                                {
                                    KillProcessTree(setupProc);
                                    throw new TimeoutException("In-place update installer timed out after " + (SetupInstallerTimeoutMs / 1000) + " seconds.");
                                }
                                if (setupProc.ExitCode != 0)
                                    throw new IOException("In-place update installer exited with code " + setupProc.ExitCode + ".");
                            }
                        }
                        finally
                        {
                            try { if (Directory.Exists(staging)) Directory.Delete(staging, true); } catch { }
                        }
                    }
                }
                finally
                {
                    if (ownsStudioMutex)
                    {
                        try { studioMutex.ReleaseMutex(); }
                        catch (ApplicationException) { }
                    }
                    if (ownsMutex)
                    {
                        try { setupMutex.ReleaseMutex(); }
                        catch (ApplicationException) { }
                    }
                }
            }

            if (relaunch)
                TryRelaunchStudio(installDir);
            return 0;
        }

        [STAThread]
        static int Main(string[] args)
        {
            args = args ?? new string[0];
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            string shots = Arg(args, "ui-shots");
            bool silent = args.Any(a => String.Equals(a, "--silent", StringComparison.OrdinalIgnoreCase));
            bool inPlaceUpdate = args.Any(a => String.Equals(a, "--in-place-update", StringComparison.OrdinalIgnoreCase));
            bool help = args.Any(a => String.Equals(a, "--help", StringComparison.OrdinalIgnoreCase) || String.Equals(a, "-h", StringComparison.OrdinalIgnoreCase));
            bool demo = shots != null || args.Any(a => String.Equals(a, "--ui-demo", StringComparison.OrdinalIgnoreCase)) || Arg(args, "ui-demo") != null;

            if (help)
            {
                Console.WriteLine("Nirmal Studio Setup [--mode=auto|online|offline|patch] [--model-dir=PATH] [--adopt=PATH] [--bundle=PATH] [--silent] [--in-place-update --install-dir=DIR --wait-pid=PID --relaunch] [--accept-licenses] [--accept-restricted] [--ui-demo[=fail]] [--ui-shots=DIR]");
                return 0;
            }

            if (inPlaceUpdate && !demo)
            {
                bool parentExited = true;
                try { return RunInPlaceUpdate(args, out parentExited); }
                catch (Exception ex)
                {
                    string reason = Preflight.Reason(ex);
                    LogSetupFailure("In-place update failed: " + ex);
                    bool relaunch = args.Any(a => String.Equals(a, "--relaunch", StringComparison.OrdinalIgnoreCase));
                    string installDir = ResolveInPlaceInstallDir(args);
                    string studioExe = Path.Combine(installDir, "nirmal-studio.exe");
                    bool canRelaunch = parentExited && relaunch && File.Exists(studioExe) && new FileInfo(studioExe).Length > 0;
                    string message = "Nirmal Studio could not finish updating automatically:\n\n" + reason
                        + (canRelaunch ? "\n\nThe existing version of Nirmal Studio will be reopened." : "");
                    if (silent) Console.Error.WriteLine("FAILED: " + reason);
                    else MessageBox.Show(message, "Nirmal Studio Update", MessageBoxButton.OK, MessageBoxImage.Error);
                    if (canRelaunch)
                        TryRelaunchStudio(installDir, "--update-failed=" + ResolveFailedVersionArg(args));
                    return 1;
                }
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
