using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace Nirmal.Bootstrapper
{
    public static class PathPolicy
    {
        internal static string Folder(string value)
        {
            string text = value.Trim().Trim('"').Replace('/', '\\');
            if (text.StartsWith(@"\\") || text.Contains("\"") || text.IndexOfAny(Path.GetInvalidPathChars()) >= 0)
                throw new ArgumentException("Choose a local folder.");
            string root = Path.GetPathRoot(text);
            if (String.IsNullOrEmpty(root) || root.Length < 3)
                throw new ArgumentException("An absolute folder path is required.");
            string full = Path.GetFullPath(text);
            string trimmed = full.TrimEnd('\\');
            return trimmed.Length <= Path.GetPathRoot(full).Length ? full : trimmed;
        }

        internal static bool IsLegacyModels(string app, string models)
        {
            return String.Equals(Path.Combine(app, "app", "models"), models, StringComparison.OrdinalIgnoreCase)
                && Directory.Exists(models);
        }

        public static string ResolveUnder(string root, string relative)
        {
            if (String.IsNullOrWhiteSpace(root) || String.IsNullOrWhiteSpace(relative))
                throw new InvalidDataException("A relative path is empty.");
            string normalized = relative.Replace('\\', '/');
            if (normalized.StartsWith("/", StringComparison.Ordinal) || normalized.IndexOf(':') >= 0
                || normalized.IndexOf('\0') >= 0)
                throw new InvalidDataException("A relative path must stay inside its selected folder.");
            string[] parts = normalized.Split('/');
            if (parts.Any(part => String.IsNullOrWhiteSpace(part) || part == "." || part == ".." || part.EndsWith(".") || part.EndsWith(" ") || part.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0))
                throw new InvalidDataException("A path contains an unsafe directory component.");

            string fullRoot = Path.GetFullPath(root);
            string fullPath = Path.GetFullPath(Path.Combine(fullRoot, Path.Combine(parts)));
            string rootPrefix = fullRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
                + Path.DirectorySeparatorChar;
            if (String.Equals(fullPath, fullRoot, StringComparison.OrdinalIgnoreCase)
                || !fullPath.StartsWith(rootPrefix, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("A path escapes its selected folder.");
            return fullPath;
        }
    }

    public sealed class ProcessRunResult
    {
        public int ExitCode { get; set; }
        public string StandardOutput { get; set; }
        public string StandardError { get; set; }
    }

    public static class ProcessRunner
    {
        public static async Task<ProcessRunResult> RunAsync(
            string fileName,
            IEnumerable<string> arguments,
            string workingDirectory,
            Dictionary<string, string> envOverrides,
            IEnumerable<string> envRemovals,
            Action<string> onOutputLine,
            CancellationToken cancellationToken,
            int timeoutMs = 1800000)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string argLine = String.Join(" ", (arguments ?? Enumerable.Empty<string>()).Select(QuoteArgument));
            ProcessStartInfo start = new ProcessStartInfo(fileName, argLine) {
                WorkingDirectory = String.IsNullOrWhiteSpace(workingDirectory) ? Environment.CurrentDirectory : workingDirectory,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };
            if (envRemovals != null)
            {
                foreach (string key in envRemovals) start.EnvironmentVariables.Remove(key);
            }
            if (envOverrides != null)
            {
                foreach (KeyValuePair<string, string> pair in envOverrides)
                    start.EnvironmentVariables[pair.Key] = pair.Value;
            }

            using (Process process = Process.Start(start))
            {
                if (process == null) throw new IOException("Windows did not start " + Path.GetFileName(fileName) + ".");
                StringBuilder stdout = new StringBuilder();
                StringBuilder stderr = new StringBuilder();
                object sync = new object();

                Exception callbackError = null;
                Action<string> forward = delegate(string line)
                {
                    lock (sync)
                    {
                        if (onOutputLine == null || callbackError != null) return;
                        try { onOutputLine(line); }
                        catch (Exception error) { callbackError = error; }
                    }
                };
                // Framework pipe handles can block a ReadLineAsync caller before the second
                // reader starts. Give each stream its own pump and bound the EOF wait too
                // (a child can outlive the process while holding its pipe handles open).
                Task readOut = Drain(process.StandardOutput, stdout, forward);
                Task readErr = Drain(process.StandardError, stderr, forward);
                Task drained = Task.WhenAll(readOut, readErr);
                // A grandchild can keep a pipe alive beyond the timeout. Suppress
                // further callback delivery once this run has returned.
                try
                {
                    Stopwatch clock = Stopwatch.StartNew();
                    await Task.Run(delegate
                    {
                        while (!process.WaitForExit(100))
                        {
                            if (cancellationToken.IsCancellationRequested || (timeoutMs >= 0 && clock.ElapsedMilliseconds >= timeoutMs))
                            {
                                KillTree(process);
                                cancellationToken.ThrowIfCancellationRequested();
                                throw new TimeoutException(Path.GetFileName(fileName) + " timed out.");
                            }
                        }
                    }).ConfigureAwait(false);
                    int remaining = timeoutMs < 0 ? 5000 : (int)Math.Max(0, Math.Min(5000, timeoutMs - clock.ElapsedMilliseconds));
                    if (await Task.WhenAny(drained, Task.Delay(remaining, cancellationToken)).ConfigureAwait(false) != drained)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        throw new TimeoutException("Timed out reading output from " + Path.GetFileName(fileName) + ".");
                    }
                    await drained.ConfigureAwait(false);
                    if (callbackError != null) throw new IOException("Failed to report process output.", callbackError);
                    cancellationToken.ThrowIfCancellationRequested();
                    return new ProcessRunResult {
                        ExitCode = process.ExitCode,
                        StandardOutput = stdout.ToString(),
                        StandardError = stderr.ToString()
                    };
                }
                finally { lock (sync) onOutputLine = null; }
            }
        }

        private static Task Drain(StreamReader reader, StringBuilder buffer, Action<string> forward)
        {
            return Task.Factory.StartNew(delegate
            {
                string line;
                while ((line = reader.ReadLine()) != null)
                {
                    buffer.AppendLine(line);
                    // Keep the tail, where setup and Python put the cause of a failure.
                    if (buffer.Length > 128 * 1024) buffer.Remove(0, buffer.Length - 96 * 1024);
                    if (!String.IsNullOrWhiteSpace(line)) forward(line);
                }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        }

        public static string QuoteArgument(string value)
        {
            if (String.IsNullOrEmpty(value)) return "\"\"";
            if (!value.Any(c => Char.IsWhiteSpace(c) || c == '"')) return value;
            StringBuilder builder = new StringBuilder();
            builder.Append('"');
            int backslashes = 0;
            foreach (char ch in value)
            {
                if (ch == '\\') { backslashes++; }
                else if (ch == '"')
                {
                    builder.Append('\\', backslashes * 2 + 1);
                    builder.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0) { builder.Append('\\', backslashes); backslashes = 0; }
                    builder.Append(ch);
                }
            }
            if (backslashes > 0) builder.Append('\\', backslashes * 2);
            builder.Append('"');
            return builder.ToString();
        }

        private static void KillTree(Process process)
        {
            try
            {
                if (process == null || process.HasExited) return;
                try
                {
                    ProcessStartInfo killer = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "taskkill.exe"),
                        "/PID " + process.Id.ToString(CultureInfo.InvariantCulture) + " /T /F") {
                        UseShellExecute = false, CreateNoWindow = true
                    };
                    using (Process killProc = Process.Start(killer))
                    {
                        if (killProc != null) killProc.WaitForExit(5000);
                    }
                }
                catch { }
                if (!process.HasExited) process.Kill();
            }
            catch { }
        }
    }

    public enum ItemState { Queued, Downloading, Verifying, Done, Failed, Skipped }

    public sealed class ItemProgress
    {
        public string Id;
        public string DisplayName;
        public string Kind;
        public string Sha256;
        public long ReceivedBytes;
        public long TotalBytes;
        public double BytesPerSecond;
        public ItemState State;
        public string Error;

        internal ItemProgress Snapshot() { return (ItemProgress)MemberwiseClone(); }
    }

    public sealed class StageInfo
    {
        public string Id;
        public string Title;
    }

    public sealed class SetupStatus
    {
        public int Percent { get; set; }
        public string Message { get; set; }
        public string StageId;
        public int StagePercent = -1;
        public ItemProgress Item;
        public double BytesPerSecond;
        public long DownloadedBytes;
        public long DownloadTotalBytes;
        public long EtaSeconds = -1;
        public string LogLine;
    }

    internal sealed class InstallOptions
    {
        public string Version { get; set; }
        public string AppDir { get; set; }
        public string TempRoot { get; set; }
        public string ModelsDir { get; set; }
        public string[] ModelKeys;
        public InstallMode Mode;
        public string AdoptDir, BundleRoot;
        public Uri Mirror;
        public bool KeepCache, Accepted, RestrictedAccepted, Maintenance;
        public TransferControl Control = new TransferControl();
        public InstallReport Report = new InstallReport();
        public bool DesktopShortcut { get; set; }
    }

}
