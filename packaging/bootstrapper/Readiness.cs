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

        // The desktop shell resolves this exact per-user path and camelCase schema.
        // Leave manually configured interpreters and roots alone on updates.
        internal void ConnectStudio(InstallOptions options, Action<string> log)
        {
            if (!App || !Service || !Python) return;
            string python = Path.Combine(options.AppDir, "runtime", "python312", "python.exe");
            string settings = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                "app.nirmal.studio", "runtime_config.json");
            if (!File.Exists(settings))
            {
                Files.Text(settings, Json.Write(new StudioRuntime { pythonExecutable = python, weightsRoots = new[] { options.ModelsDir } }));
            }
            else
            {
                try
                {
                    var current = Json.Read<StudioRuntime>(File.ReadAllText(settings));
                    if (current != null && String.Equals(current.pythonExecutable, python, StringComparison.OrdinalIgnoreCase) &&
                        current.weightsRoots != null && current.weightsRoots.Contains(options.ModelsDir, StringComparer.OrdinalIgnoreCase)) return;
                }
                catch (System.Runtime.Serialization.SerializationException) { }
                log("Warning: preserved existing Studio runtime settings. Check interpreter and model roots in Studio.");
            }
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
            if (Directory.Exists(tools) && (!File.Exists(Path.Combine(managed, "ffmpeg.exe")) || !File.Exists(Path.Combine(managed, "ffprobe.exe"))))
            {
                string exe = Directory.EnumerateFiles(tools, "ffmpeg.exe", SearchOption.AllDirectories).FirstOrDefault();
                if (exe != null)
                {
                    foreach (string file in Directory.EnumerateFiles(Path.GetDirectoryName(exe)))
                    {
                        token.ThrowIfCancellationRequested();
                        string dest = Path.Combine(managed, Path.GetFileName(file));
                        Files.Atomic(dest, output => { using (var input = File.OpenRead(file)) input.CopyTo(output); }, null, token);
                    }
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

        static Dictionary<string, string> BuildProbeEnv(string executablePath)
        {
            string baseDir = Path.GetDirectoryName(executablePath);
            if (String.IsNullOrEmpty(baseDir)) return null;
            string sitePackages = Path.Combine(baseDir, "Lib", "site-packages");
            if (!Directory.Exists(sitePackages)) return null;
            var dllDirs = new List<string>();
            foreach (string candidate in new[]
            {
                Path.Combine(sitePackages, "torch", "lib"),
                Path.Combine(sitePackages, "tensorrt_libs"),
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
