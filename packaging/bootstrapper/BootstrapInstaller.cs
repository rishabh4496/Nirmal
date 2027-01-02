using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
using Nirmal.Bootstrapper.UI;

namespace Nirmal.Bootstrapper
{
    // Keep the Stage 4 installed-file ledger readable for patch upgrades.
    public sealed class InstalledFile { public string Path, Sha256; }
    public sealed class InstalledAsset { public string Id, Sha256; public InstalledFile[] Files; }
    public sealed class BootstrapState
    {
        public int SchemaVersion = 1;
        public Dictionary<string, InstalledAsset> Assets = new Dictionary<string, InstalledAsset>();
    }

    internal sealed class BootstrapInstaller
    {
        internal static readonly StageInfo[] Stages = {
            new StageInfo { Id = "shell", Title = "App shell" },
            new StageInfo { Id = "engine", Title = "CUDA engine" },
            new StageInfo { Id = "models", Title = "Models" },
            new StageInfo { Id = "verify", Title = "Verification" },
            new StageInfo { Id = "finish", Title = "Finish" }
        };
        readonly Catalog catalog;
        readonly InstallOptions options;
        readonly IProgress<SetupStatus> progress;
        readonly CancellationToken token;
        readonly string ledger, cache;
        readonly HashSet<string> counted = new HashSet<string>();
        readonly HashSet<string> countedBytes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        readonly HashSet<string> localPins = new HashSet<string>();
        readonly Dictionary<string, string> sources = new Dictionary<string, string>();
        readonly List<string> temporary = new List<string>();
        BootstrapState state = new BootstrapState();
        long total, completed;
        string stage = "shell";

        internal static long UniqueBytes(IEnumerable<Asset> assets)
        {
            return assets.GroupBy(a => a.Sha256, StringComparer.OrdinalIgnoreCase).Sum(g => g.First().Bytes);
        }

        internal static string QuarantineCorrupt(string path)
        {
            if (!File.Exists(path)) return null;
            string quarantined = path + ".corrupt-" + DateTime.UtcNow.ToString("yyyyMMddHHmmss") + "-" + Guid.NewGuid().ToString("N").Substring(0, 6);
            try
            {
                File.Move(path, quarantined);
                return quarantined;
            }
            catch (IOException)
            {
                try { File.Delete(path); } catch { }
                return null;
            }
            catch (UnauthorizedAccessException)
            {
                try { File.Delete(path); } catch { }
                return null;
            }
        }

        internal BootstrapInstaller(Catalog catalog, InstallOptions options, IProgress<SetupStatus> progress, CancellationToken token)
        {
            this.catalog = catalog; this.options = options; this.progress = progress; this.token = token;
            ledger = Preflight.LocalData("Nirmal", "bootstrap-state.json");
            cache = Path.Combine(Preflight.Staging(options), "payloads");
        }

        internal static bool Offline(InstallOptions options)
        {
            return options.Mode == InstallMode.Offline ||
                (options.Mode == InstallMode.Auto && !options.Maintenance && Directory.Exists(Path.Combine(options.BundleRoot, "payloads")) &&
                 File.Exists(Path.Combine(options.BundleRoot, "runtime-assets.json")) &&
                 File.Exists(Path.Combine(options.BundleRoot, "model-assets.json")));
        }

        internal async Task Run()
        {
            var plan = catalog.Select(options.ModelKeys);
            Catalog.RequireConsent(options, plan);
            total = UniqueBytes(plan);
            Send(1, "Preparing Nirmal Studio");
            if (File.Exists(ledger))
            {
                try { state = Json.Read<BootstrapState>(File.ReadAllText(ledger)); }
                catch (System.Runtime.Serialization.SerializationException) { Send(1, "Warning: rebuilding unreadable setup state"); }
                if (state == null || state.Assets == null) state = new BootstrapState();
            }
            if (!String.IsNullOrEmpty(options.AdoptDir)) Send(1, "Checking existing model files");
            var local = LocalWeights.Scan(options.AdoptDir, plan, token);
            foreach (var pair in local.ByHash) { sources.Add(pair.Key, pair.Value); localPins.Add(pair.Key); }
            var imports = local.Imports.ToArray();
            total = UniqueBytes(plan.Concat(imports));
            options.Control.Wait(0, token);
            if (!options.Maintenance) await InstallShell();
            if (!File.Exists(Path.Combine(options.AppDir, "nirmal-studio.exe"))) throw new IOException("Missing Nirmal Studio app shell.");
            Files.CheckPath(cache);
            Directory.CreateDirectory(cache);
            using (var http = new HttpClient(new HttpClientHandler { AllowAutoRedirect = false }))
            {
                foreach (var asset in plan.Concat(imports))
                {
                    options.Control.Wait(0, token);
                    stage = asset.Model == null ? "engine" : "models";
                    await InstallOne(http, asset);
                }
            }

            options.Control.Wait(0, token);
            stage = "verify";
            Send(94, "Verifying SHA-256 model pins");
            options.Report.Models = plan.Concat(imports).Where(a => a.Model != null)
                .All(a => Files.Pinned(a.Destination(options), a, token));
            if (!options.Report.Models) throw new InvalidDataException("Installed models failed SHA-256 verification.");
            var whisper = plan.FirstOrDefault(a => a.Model == "faster-whisper-small");
            if (whisper != null) Files.Text(Path.Combine(Path.GetDirectoryName(whisper.Destination(options)), "nirmal-revision.txt"), whisper.Version);
            await options.Report.Verify(options, line => Send(96, line), token);
            options.Control.Wait(0, token);
            stage = "finish";
            Send(99, "Saving installation preferences");
            options.Report.ConnectStudio(options, line => Send(99, line));
            Files.Text(Preflight.LocalData("Nirmal", "models.path"), options.ModelsDir + Environment.NewLine);
            Files.Text(Preflight.LocalData("Nirmal", "initial-model-picks.txt"), String.Join(Environment.NewLine, options.ModelKeys));
            if (options.KeepCache)
            {
                SaveBundle(Preflight.Staging(options), plan, token);
                Send(99, "Verified portable bundle in " + Preflight.Staging(options));
            }
            else foreach (string downloaded in temporary) File.Delete(downloaded);
            options.Report.Bytes = total;
            Send(100, "Installed Nirmal Studio");
        }

        async Task InstallShell()
        {
            using (var input = Program.Payload())
            {
                if (input == null || input.Length < 1024) throw new IOException("Preview build. Build with Inno Setup for a real installation.");
                string file = Path.Combine(Preflight.Staging(options), "Nirmal-" + Guid.NewGuid().ToString("N") + ".exe");
                try
                {
                    using (var output = new FileStream(file, FileMode.CreateNew, FileAccess.Write))
                        await input.CopyToAsync(output, 131072, token);
                    var result = await ProcessRunner.RunAsync(file, new[] { "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART",
                        "/BOOTSTRAP=1", "/MODELDIR=" + options.ModelsDir, "/DIR=" + options.AppDir,
                        options.DesktopShortcut ? "/TASKS=desktopicon" : "/TASKS=" }, Path.GetDirectoryName(file), null, null, null, token);
                    if (result.ExitCode != 0) throw new IOException("App installation failed (Inno exit " + result.ExitCode + ").");
                }
                finally { if (File.Exists(file)) File.Delete(file); }
            }
        }

        async Task InstallOne(HttpClient client, Asset a)
        {
            var row = a.Row();
            string dest = a.Destination(options);
            string saved = Path.Combine(cache, a.FileName);
            bool reuse = options.Mode == InstallMode.Patch || options.Mode == InstallMode.Auto;
            Files.CheckPath(dest);
            Files.CheckPath(saved);
            bool installed = a.Model != null ? Files.Pinned(dest, a, token) : reuse && Reusable(a, dest, state, token);
            bool adopted = installed || (a.Model != null && localPins.Contains(a.Sha256));
            bool skipped = installed;
            if (!installed || options.KeepCache)
            {
                string source;
                if (installed && a.Model != null) source = dest;
                else if (sources.TryGetValue(a.Sha256, out source)) skipped = true;
                else if (Files.Pinned(saved, a, token)) { source = saved; skipped = true; }
                else
                {
                    string bundle = Path.Combine(options.BundleRoot, "payloads", a.FileName);
                    string included = Path.Combine(options.AppDir, "payloads", a.FileName);
                    string old = Preflight.LocalData("Nirmal", "downloads", a.Sha256, a.FileName);
                    source = new[] { bundle, included, old }.FirstOrDefault(p => Files.Pinned(p, a, token));
                    if (source == null)
                    {
                        if (Offline(options)) throw new InvalidDataException("Missing or unverified offline payload: " + a.FileName);
                        if (File.Exists(saved))
                        {
                            string moved = QuarantineCorrupt(saved);
                            Send(Percent(0), moved != null
                                ? "Warning: quarantined mismatched cache file " + a.FileName + "; re-downloading"
                                : "Warning: removed mismatched cache file " + a.FileName + "; re-downloading");
                        }
                        bool countCurrent = !countedBytes.Contains(a.Sha256);
                        row.State = ItemState.Downloading;
                        Send(Percent(0), "Downloading " + a.FileName, row);
                        await Transfer.Fetch(client, a, saved, options, (bytes, speed) => {
                            row.ReceivedBytes = bytes;
                            row.BytesPerSecond = speed;
                            Send(Percent(countCurrent ? bytes : 0), "Downloading " + a.FileName, row, false);
                        }, token);
                        temporary.Add(saved);
                        source = saved;
                    }
                    else skipped = true;
                }
                row.State = ItemState.Verifying; row.BytesPerSecond = 0;
                Send(Percent(0), "Checking " + a.FileName, row);
                if (options.KeepCache && source != saved && !a.Id.StartsWith("gpen-")) Files.Adopt(source, saved, a, token);
                if (!installed)
                {
                    if (a.Model != null) Files.Adopt(source, dest, a, token);
                    else
                    {
                        InstalledAsset previous;
                        state.Assets.TryGetValue(a.Id, out previous);
                        InstalledAsset extracted = Extract(a, source, dest, token);
                        PruneSupersededFiles(previous, extracted, dest);
                        state.Assets[a.Id] = extracted;
                        Files.Text(ledger, Json.Write(state));
                    }
                }
            }
            if (a.Model != null)
            {
                sources[a.Sha256] = dest;
                if (adopted && counted.Add(a.Sha256)) options.Report.Adopted++;
            }
            if (countedBytes.Add(a.Sha256)) completed += a.Bytes;
            row.State = skipped ? ItemState.Skipped : ItemState.Done;
            row.ReceivedBytes = a.Bytes;
            Send(Percent(0), "Verified " + a.FileName + (skipped ? " · Skipped (already here)" : ""), row);
        }

        internal static bool Reusable(Asset asset, string root, BootstrapState state, CancellationToken token)
        {
            InstalledAsset previous;
            if (!state.Assets.TryGetValue(asset.Id, out previous) || previous == null || previous.Sha256 != asset.Sha256 ||
                previous.Files == null || previous.Files.Length == 0) return false;
            foreach (var file in previous.Files)
            {
                if (file == null || !File.Exists(file.Path) ||
                    !Path.GetFullPath(file.Path).StartsWith(root.TrimEnd('\\') + "\\", StringComparison.OrdinalIgnoreCase)) return false;
                Files.CheckPath(file.Path);
                if (Files.Digest(file.Path, token) != file.Sha256) return false;
            }
            return true;
        }

        internal static int PruneSupersededFiles(InstalledAsset previous, InstalledAsset current, string root)
        {
            if (previous == null || previous.Files == null || previous.Files.Length == 0 || String.IsNullOrWhiteSpace(root))
                return 0;
            string fullRoot = Path.GetFullPath(root);
            string rootPrefix = fullRoot.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
                + Path.DirectorySeparatorChar;
            var keep = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            if (current != null && current.Files != null)
            {
                foreach (var file in current.Files)
                {
                    if (file != null && !String.IsNullOrWhiteSpace(file.Path))
                        keep.Add(Path.GetFullPath(file.Path));
                }
            }
            int removed = 0;
            foreach (var old in previous.Files)
            {
                if (old == null || String.IsNullOrWhiteSpace(old.Path)) continue;
                string fullOld;
                try { fullOld = Path.GetFullPath(old.Path); }
                catch { continue; }
                if (!fullOld.StartsWith(rootPrefix, StringComparison.OrdinalIgnoreCase)) continue;
                if (keep.Contains(fullOld)) continue;
                try
                {
                    if (!File.Exists(fullOld)) continue;
                    if ((File.GetAttributes(fullOld) & FileAttributes.ReparsePoint) != 0) continue;
                    File.Delete(fullOld);
                    removed++;
                    string dir = Path.GetDirectoryName(fullOld);
                    while (!String.IsNullOrEmpty(dir)
                        && dir.StartsWith(rootPrefix, StringComparison.OrdinalIgnoreCase)
                        && !String.Equals(dir.TrimEnd('\\'), fullRoot.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                    {
                        if (Directory.Exists(dir) && !Directory.EnumerateFileSystemEntries(dir).Any())
                        {
                            Directory.Delete(dir);
                            dir = Path.GetDirectoryName(dir);
                        }
                        else break;
                    }
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            return removed;
        }

        internal static InstalledAsset Extract(Asset asset, string source, string dest, CancellationToken token)
        {
            const int WindowsFileAttributeReparsePoint = 0x0400;
            var files = new List<InstalledFile>();
            using (var archive = ZipFile.OpenRead(source))
            {
                foreach (var entry in archive.Entries)
                {
                    token.ThrowIfCancellationRequested();
                    if (((entry.ExternalAttributes >> 16) & 0xF000) == 0xA000)
                        throw new InvalidDataException("Symlink in archive.");
                    if ((entry.ExternalAttributes & WindowsFileAttributeReparsePoint) != 0)
                        throw new InvalidDataException("Reparse point in archive.");
                    if (entry.Name.Length == 0) continue;
                    string path = PathPolicy.ResolveUnder(dest, entry.FullName);
                    using (var input = entry.Open())
                        Files.Atomic(path, output => input.CopyToAsync(output, 131072, token).GetAwaiter().GetResult(), null, token);
                    if (asset.Id == "python312-runtime" && entry.Name == "python312._pth")
                    {
                        string config = File.ReadAllText(path).Replace("#import site", "import site");
                        Files.Text(path, config.TrimEnd() + "\r\nLib\\site-packages\r\n..\\..\\nirmal-core-runtime\\nirmal-core\r\n");
                    }
                    files.Add(new InstalledFile { Path = path, Sha256 = Files.Digest(path, token) });
                }
            }
            if (files.Count == 0) throw new InvalidDataException("Empty archive: " + asset.Id);
            return new InstalledAsset { Id = asset.Id, Sha256 = asset.Sha256, Files = files.ToArray() };
        }

        internal static void SaveBundle(string root, Asset[] plan, CancellationToken token)
        {
            string payloads = Path.Combine(root, "payloads");
            foreach (var asset in plan)
            {
                string path = Path.Combine(payloads, asset.FileName);
                if (!Files.Pinned(path, asset, token))
                    throw new InvalidDataException("Missing or mismatched bundle payload: " + asset.FileName);
            }
            var sums = new List<string>();
            foreach (string kind in new[] { "runtime", "model" })
            {
                string file = kind + "-assets.json";
                var manifest = AssetManifest.Parse(Program.ReadEmbeddedText(file), kind);
                manifest.Assets = plan.Where(a => a.Kind == kind).ToArray();
                string path = Path.Combine(root, file);
                Files.Text(path, Json.Write(manifest));
                sums.Add(Files.Digest(path, token) + "  " + file);
            }
            sums.AddRange(plan.Select(a => a.Sha256 + "  payloads/" + a.FileName)
                .Distinct(StringComparer.Ordinal));
            Files.Text(Path.Combine(root, "SHA256SUMS"), String.Join("\n", sums.OrderBy(line => line.Substring(66), StringComparer.Ordinal)) + "\n");
        }

        int Percent(long current)
        {
            if (total <= 0) return 3;
            long clamped = Math.Min(total, completed + Math.Max(0, current));
            return Math.Min(93, 3 + (int)(clamped * 90 / total));
        }

        void Send(int percent, string text, ItemProgress row = null, bool log = true)
        {
            long extra = row != null && row.State == ItemState.Downloading && !countedBytes.Contains(row.Sha256 ?? "") ? row.ReceivedBytes : 0;
            long done = Math.Min(total, completed + extra);
            double speed = row == null ? 0 : row.BytesPerSecond;
            progress.Report(new SetupStatus { Percent = percent, Message = text, StageId = stage,
                Item = row == null ? null : row.Snapshot(), BytesPerSecond = speed, DownloadedBytes = done, DownloadTotalBytes = total,
                EtaSeconds = speed > 0 ? Math.Max(0L, (long)((total - done) / speed)) : -1, LogLine = log ? text : null });
        }
    }
}
