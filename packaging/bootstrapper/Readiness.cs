using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace Nirmal.Bootstrapper
{
    public sealed class StudioRuntime
    {
        public string pythonExecutable { get; set; }
        public string[] weightsRoots { get; set; }
        public string ltxWorkerPython { get; set; }
    }

    internal sealed class InstallReport
    {
        internal bool App, Python, Media, Models, Service;
        internal bool Ready { get { return App && Python && Media && Models && Service; } }
        internal int Adopted;
        internal long Bytes;

        // The desktop shell resolves this exact per-user path and camelCase schema (deny_unknown_fields).
        // Preserve manually configured interpreters and merge the newly installed/adopted modelsDir into weightsRoots.
        internal void ConnectStudio(InstallOptions options, Action<string> log)
        {
            if (!App || !Service || !Python) return;
            string python = Path.Combine(options.AppDir, "runtime", "python312", "python.exe");
            string settings = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "app.nirmal.studio", "runtime_config.json");
            ConnectStudioConfig(settings, python, options.ModelsDir, log);
        }

        internal static bool ConnectStudioConfig(string settingsPath, string python, string modelsDir, Action<string> log)
        {
            Action<string> emit = log ?? delegate { };
            if (!File.Exists(settingsPath))
            {
                Files.Text(settingsPath, Json.Write(new StudioRuntime {
                    pythonExecutable = python,
                    weightsRoots = new[] { modelsDir }
                }));
                return true;
            }

            StudioRuntime current;
            try
            {
                current = Json.Read<StudioRuntime>(File.ReadAllText(settingsPath));
            }
            catch (System.Runtime.Serialization.SerializationException)
            {
                emit("Warning: preserved unreadable Studio runtime settings. Check interpreter and model roots in Studio.");
                return false;
            }
            if (current == null)
            {
                emit("Warning: preserved empty Studio runtime settings. Check interpreter and model roots in Studio.");
                return false;
            }

            bool changed = false;
            string existingPython = String.IsNullOrWhiteSpace(current.pythonExecutable) ? null : current.pythonExecutable;
            if (existingPython == null)
            {
                current.pythonExecutable = python;
                changed = true;
            }
            else if (!String.Equals(existingPython, python, StringComparison.OrdinalIgnoreCase))
            {
                emit("Warning: preserved existing Studio pythonExecutable. Check interpreter path in Studio.");
            }

            var roots = new List<string>();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            if (current.weightsRoots != null)
            {
                foreach (string root in current.weightsRoots)
                {
                    string key = NormalizeRootKey(root);
                    if (key.Length > 0 && seen.Add(key))
                        roots.Add(root);
                }
            }
            string modelKey = NormalizeRootKey(modelsDir);
            if (modelKey.Length > 0 && seen.Add(modelKey))
            {
                roots.Add(modelsDir);
                current.weightsRoots = roots.ToArray();
                changed = true;
            }
            else if (current.weightsRoots == null)
            {
                current.weightsRoots = roots.ToArray();
                changed = true;
            }

            if (changed)
            {
                Files.Text(settingsPath, Json.Write(new StudioRuntime {
                    pythonExecutable = current.pythonExecutable,
                    weightsRoots = current.weightsRoots,
                    ltxWorkerPython = current.ltxWorkerPython
                }));
                emit("Updated Studio runtime_config.json while preserving existing interpreter settings.");
            }
            return changed;
        }

        internal async Task Verify(InstallOptions options, Action<string> log, CancellationToken token)
        {
            string app = Path.Combine(options.AppDir, "nirmal-studio.exe");
            string core = Path.Combine(options.AppDir, "nirmal-core-runtime", "nirmal-core");
            string python = Path.Combine(options.AppDir, "runtime", "python312", "python.exe");
            string tools = Path.Combine(options.AppDir, "runtime", "ffmpeg");
            App = File.Exists(app) && new FileInfo(app).Length > 0 && PreflightChecker.WebView2() &&
                File.Exists(Path.Combine(core, "nirmal", "api", "server.py")) &&
                File.Exists(Path.Combine(options.AppDir, "nirmal-core-runtime", "stage-manifest.json"));
            Python = await Probe(python, new[] { "-I", "-B", "-c",
                "import sys,torch,onnxruntime as ort; sys.exit(0 if sys.version_info[:2]==(3,12) and torch.cuda.is_available() and 'CUDAExecutionProvider' in ort.get_available_providers() else 1)" }, log, token);
            string managed = UI.Preflight.LocalData("Nirmal Studio", "tools", "ffmpeg", "bin");
            if (Directory.Exists(tools))
            {
                string exe = Directory.EnumerateFiles(tools, "ffmpeg.exe", SearchOption.AllDirectories).FirstOrDefault();
                if (exe != null)
                {
                    SyncManagedFfmpegBin(Path.GetDirectoryName(exe), managed, log, token);
                }
            }
            Media = Directory.Exists(managed);
            foreach (var name in new[] { "ffmpeg.exe", "ffprobe.exe" })
            {
                string file = Path.Combine(managed, name);
                Media = Media && await Probe(file, new[] { "-version" }, log, token);
            }
            // An import check is separate from the shell and CUDA checks. Never claim a running inference worker.
            Service = App && await Probe(python, new[] { "-I", "-B", "-c",
                "import nirmal.api.server, av, safetensors, spandrel" }, log, token);
            log(Ready ? "Verified local prerequisites" : "Warning: some offline prerequisites need attention.");
        }

        internal static Dictionary<string, string> BuildProbeEnv(string executablePath)
        {
            string baseDir = Path.GetDirectoryName(executablePath);
            if (String.IsNullOrEmpty(baseDir)) return null;
            string sitePackages = Path.Combine(baseDir, "Lib", "site-packages");
            if (!Directory.Exists(sitePackages)) return null;
            var dllDirs = new List<string>();
            foreach (string candidate in new[]
            {
                Path.Combine(sitePackages, "torch", "lib"),
                Path.Combine(sitePackages, "tensorrt_rtx"),
                Path.Combine(sitePackages, "tensorrt_rtx", "lib"),
                Path.Combine(sitePackages, "tensorrt_rtx", "bin"),
                Path.Combine(sitePackages, "tensorrt_rtx_libs"),
                Path.Combine(sitePackages, "tensorrt_rtx_libs", "lib"),
                Path.Combine(sitePackages, "tensorrt_rtx_libs", "bin"),
                Path.Combine(sitePackages, "tensorrt_libs"),
                Path.Combine(sitePackages, "tensorrt"),
                Path.Combine(sitePackages, "tensorrt", "lib"),
                Path.Combine(sitePackages, "tensorrt", "bin"),
                Path.Combine(sitePackages, "onnxruntime", "capi")
            })
            {
                if (Directory.Exists(candidate)) dllDirs.Add(candidate);
            }
            string nvidiaDir = Path.Combine(sitePackages, "nvidia");
            if (Directory.Exists(nvidiaDir))
            {
                foreach (string pkgDir in Directory.EnumerateDirectories(nvidiaDir))
                {
                    string binDir = Path.Combine(pkgDir, "bin");
                    if (Directory.Exists(binDir)) dllDirs.Add(binDir);
                }
            }
            if (dllDirs.Count == 0) return null;
            var deduped = dllDirs.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
            string existingPath = Environment.GetEnvironmentVariable("PATH") ?? String.Empty;
            string combined = String.IsNullOrEmpty(existingPath)
                ? String.Join(Path.PathSeparator.ToString(), deduped)
                : String.Join(Path.PathSeparator.ToString(), deduped) + Path.PathSeparator + existingPath;
            return new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { { "PATH", combined } };
        }

        private static string NormalizeRootKey(string path)
        {
            if (String.IsNullOrWhiteSpace(path)) return String.Empty;
            string trimmed = path.Trim().Trim('"').Replace('/', '\\');
            if (trimmed.Length <= 3) return trimmed;
            return trimmed.TrimEnd('\\');
        }

        internal static int SyncManagedFfmpegBin(string sourceBinDir, string managedBinDir, Action<string> log, CancellationToken token)
        {
            Action<string> emit = log ?? delegate { };
            var expectedNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string file in Directory.EnumerateFiles(sourceBinDir))
            {
                token.ThrowIfCancellationRequested();
                string name = Path.GetFileName(file);
                expectedNames.Add(name);
                string dest = Path.Combine(managedBinDir, name);
                if (NeedsBinaryRefresh(file, dest, token))
                {
                    Files.CheckPath(file);
                    Files.Atomic(dest, output => { using (var input = File.OpenRead(file)) input.CopyTo(output); }, null, token);
                    emit("Refreshed managed " + name);
                }
            }
            int removed = 0;
            if (Directory.Exists(managedBinDir))
            {
                foreach (string existing in Directory.EnumerateFiles(managedBinDir))
                {
                    token.ThrowIfCancellationRequested();
                    string name = Path.GetFileName(existing);
                    if (expectedNames.Contains(name)) continue;
                    string ext = Path.GetExtension(name);
                    if (!String.Equals(ext, ".dll", StringComparison.OrdinalIgnoreCase)
                        && !String.Equals(ext, ".exe", StringComparison.OrdinalIgnoreCase))
                        continue;
                    try
                    {
                        if ((File.GetAttributes(existing) & FileAttributes.ReparsePoint) != 0) continue;
                        File.Delete(existing);
                        removed++;
                        emit("Removed stale managed " + name);
                    }
                    catch (IOException)
                    {
                        emit("Warning: could not remove stale managed " + name);
                    }
                    catch (UnauthorizedAccessException)
                    {
                        emit("Warning: could not remove stale managed " + name);
                    }
                }
            }
            return removed;
        }

        internal static bool NeedsBinaryRefresh(string source, string destination, CancellationToken token)
        {
            if (!File.Exists(destination)) return true;
            if (new FileInfo(source).Length != new FileInfo(destination).Length) return true;
            return !String.Equals(Files.Digest(source, token), Files.Digest(destination, token), StringComparison.OrdinalIgnoreCase);
        }

        static async Task<bool> Probe(string path, string[] args, Action<string> log, CancellationToken token)
        {
            if (!File.Exists(path)) return false;
            Files.CheckPath(path);
            try
            {
                var result = await ProcessRunner.RunAsync(path, args, Path.GetDirectoryName(path), BuildProbeEnv(path),
                    new[] { "PYTHONPATH", "PYTHONHOME" }, null, token, 45000);
                bool ok = result.ExitCode == 0;
                log((ok ? "Verified " : "Warning: failed ") + Path.GetFileName(path) + (ok ? "" : " " + result.StandardError.Trim()));
                return ok;
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex) { log("Warning: " + ex.Message); return false; }
        }
    }
}
