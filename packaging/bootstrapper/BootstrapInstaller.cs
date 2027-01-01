using System.Diagnostics;
using System.IO.Compression;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text.Json;

namespace Nirmal.Bootstrapper;

public sealed class BootstrapInstaller
{
    private static readonly HttpClient Http = new(new HttpClientHandler
    {
        AutomaticDecompression = DecompressionMethods.GZip | DecompressionMethods.Deflate,
        AllowAutoRedirect = true
    }) { Timeout = Timeout.InfiniteTimeSpan };

    private static readonly JsonSerializerOptions StateJson = new() { WriteIndented = true };
    private readonly string _installRoot;
    private readonly string _dataRoot;
    private readonly string _bundleRoot;
    private readonly AssetCatalog _catalog;
    private readonly string _statePath;

    public BootstrapInstaller(string installRoot, string bundleRoot, AssetCatalog catalog)
    {
        _installRoot = Path.GetFullPath(installRoot);
        _dataRoot = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Nirmal");
        _bundleRoot = Path.GetFullPath(bundleRoot);
        _catalog = catalog;
        _statePath = Path.Combine(_dataRoot, "bootstrap-state.json");
    }

    public string DataRoot => _dataRoot;

    public static bool HasOfflinePayloads(string bundleRoot) =>
        Directory.Exists(Path.Combine(bundleRoot, "payloads")) &&
        File.Exists(Path.Combine(bundleRoot, "runtime-assets.json")) &&
        File.Exists(Path.Combine(bundleRoot, "model-assets.json"));

    public async Task RunAsync(
        InstallMode requestedMode,
        IProgress<InstallProgress> progress,
        Func<AssetDefinition, Task<bool>> acceptLicense,
        CancellationToken cancellationToken)
    {
        var mode = ResolveMode(requestedMode);
        if (mode == InstallMode.Offline && !HasOfflinePayloads(_bundleRoot))
            throw new DirectoryNotFoundException("Offline mode needs payloads plus both asset manifests beside the installer.");

        Directory.CreateDirectory(_installRoot);
        Directory.CreateDirectory(_dataRoot);
        var state = ReadState();
        var selectedAssets = _catalog.Assets;
        var totalBytes = selectedAssets.Where(a => a.Required).Sum(a => a.SizeBytes);
        long completedBytes = 0;
        var timer = Stopwatch.StartNew();

        foreach (var asset in selectedAssets)
        {
            cancellationToken.ThrowIfCancellationRequested();
            // Reuse an existing runtime or model only after every recorded installed file passes SHA-256.
            if (mode == InstallMode.Patch && await IsReusableAsync(asset, state, cancellationToken))
            {
                completedBytes += asset.SizeBytes;
                progress.Report(new InstallProgress("Reusing verified asset", asset.Id, completedBytes, totalBytes, Percent(completedBytes, totalBytes), TimeSpan.Zero));
                continue;
            }
            if (asset.RequiresAcceptance && !await acceptLicense(asset))
            {
                if (asset.Required)
                    throw new OperationCanceledException($"The required license was not accepted: {asset.LicenseName}");
                continue;
            }

            var source = mode == InstallMode.Offline
                ? Path.Combine(_bundleRoot, "payloads", asset.FileName)
                : await EnsureOnlinePayloadAsync(asset, progress, completedBytes, totalBytes, timer, cancellationToken);
            if (mode == InstallMode.Offline)
                await VerifyFileAsync(source, asset, cancellationToken);

            progress.Report(new InstallProgress("Installing", asset.Id, completedBytes, totalBytes, Percent(completedBytes, totalBytes), Remaining(completedBytes, totalBytes, timer.Elapsed)));
            var installed = await InstallPayloadAsync(asset, source, progress, completedBytes, totalBytes, timer, cancellationToken);
            state.Assets[asset.Id] = installed;
            await SaveStateAsync(state, cancellationToken);
            completedBytes += asset.SizeBytes;
        }

        EnableEmbeddedSitePackages();
        progress.Report(new InstallProgress("Complete", "", totalBytes, totalBytes, 100, TimeSpan.Zero));
    }

    private InstallMode ResolveMode(InstallMode mode)
    {
        if (mode != InstallMode.Auto)
            return mode;
        if (File.Exists(_statePath))
            return InstallMode.Patch;
        return HasOfflinePayloads(_bundleRoot) ? InstallMode.Offline : InstallMode.Online;
    }

    private async Task<string> EnsureOnlinePayloadAsync(
        AssetDefinition asset,
        IProgress<InstallProgress> progress,
        long completedBefore,
        long total,
        Stopwatch timer,
        CancellationToken cancellationToken)
    {
        var assetCache = Path.Combine(_dataRoot, "downloads", asset.Sha256.ToLowerInvariant());
        Directory.CreateDirectory(assetCache);
        var finalPath = Path.Combine(assetCache, asset.FileName);
        if (await IsFilePinnedAsync(finalPath, asset, cancellationToken))
            return finalPath;

        var partialPath = finalPath + ".part";
        for (var attempt = 0; attempt < 2; attempt++)
        {
            long offset = File.Exists(partialPath) ? new FileInfo(partialPath).Length : 0;
            if (offset > asset.SizeBytes)
            {
                File.Delete(partialPath);
                offset = 0;
            }

            using var request = new HttpRequestMessage(HttpMethod.Get, asset.Url);
            if (offset > 0)
                request.Headers.Range = new RangeHeaderValue(offset, null);
            using var response = await Http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken);
            if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable && attempt == 0)
            {
                File.Delete(partialPath);
                continue;
            }
            response.EnsureSuccessStatusCode();

            var append = offset > 0 && response.StatusCode == HttpStatusCode.PartialContent;
            if (!append)
                offset = 0;
            await using var output = new FileStream(partialPath, append ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan);
            await using var input = await response.Content.ReadAsStreamAsync(cancellationToken);
            var buffer = new byte[1024 * 1024];
            var bytesForAsset = offset;
            while (true)
            {
                var read = await input.ReadAsync(buffer, cancellationToken);
                if (read == 0)
                    break;
                await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken);
                bytesForAsset += read;
                var current = completedBefore + bytesForAsset;
                progress.Report(new InstallProgress("Downloading", asset.Id, current, total, Percent(current, total), Remaining(current, total, timer.Elapsed)));
            }
            await output.FlushAsync(cancellationToken);
            break;
        }

        if (!await IsFilePinnedAsync(partialPath, asset, cancellationToken))
            throw new InvalidDataException($"Downloaded payload failed size or SHA-256 verification: {asset.Id}");
        File.Move(partialPath, finalPath, true);
        return finalPath;
    }

    private async Task<bool> IsReusableAsync(AssetDefinition asset, BootstrapState state, CancellationToken cancellationToken)
    {
        if (state.Assets.TryGetValue(asset.Id, out var saved) && saved.Sha256.Equals(asset.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            foreach (var file in saved.Files)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!File.Exists(file.Path) || !string.Equals(await HashFileAsync(file.Path, cancellationToken), file.Sha256, StringComparison.OrdinalIgnoreCase))
                    return false;
            }
            if (saved.Files.Length > 0)
                return true;
        }

        if (asset.ArchiveFormat == "file")
        {
            var target = ResolveTarget(asset);
            if (File.Exists(target) && await IsFilePinnedAsync(target, asset, cancellationToken))
            {
                state.Assets[asset.Id] = new InstalledAsset(asset.Id, asset.Sha256, [new InstalledFile(target, asset.Sha256.ToLowerInvariant())]);
                await SaveStateAsync(state, cancellationToken);
                return true;
            }
        }
        return false;
    }

    private async Task<InstalledAsset> InstallPayloadAsync(
        AssetDefinition asset,
        string payloadPath,
        IProgress<InstallProgress> progress,
        long completedBefore,
        long total,
        Stopwatch timer,
        CancellationToken cancellationToken)
    {
        var target = ResolveTarget(asset);
        if (asset.ArchiveFormat == "file")
        {
            Directory.CreateDirectory(Path.GetDirectoryName(target)!);
            var temporary = target + ".installing";
            await using (var input = File.OpenRead(payloadPath))
            await using (var output = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
                await input.CopyToAsync(output, cancellationToken);
            File.Move(temporary, target, true);
            var digest = await HashFileAsync(target, cancellationToken);
            progress.Report(new InstallProgress("Verifying installed file", asset.Id, completedBefore + asset.SizeBytes, total, Percent(completedBefore + asset.SizeBytes, total), Remaining(completedBefore + asset.SizeBytes, total, timer.Elapsed)));
            if (!digest.Equals(asset.Sha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Installed file failed SHA-256 verification: {asset.Id}");
            return new InstalledAsset(asset.Id, asset.Sha256.ToLowerInvariant(), [new InstalledFile(target, digest)]);
        }

        Directory.CreateDirectory(target);
        var records = new List<InstalledFile>();
        using var archive = ZipFile.OpenRead(payloadPath);
        foreach (var entry in archive.Entries)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (string.IsNullOrEmpty(entry.Name))
                continue;
            if (((entry.ExternalAttributes >> 16) & 0xF000) == 0xA000)
                throw new InvalidDataException($"Archive contains a symbolic link: {entry.FullName}");
            var relative = entry.FullName.Replace('/', Path.DirectorySeparatorChar).Replace('\\', Path.DirectorySeparatorChar);
            if (Path.IsPathRooted(relative) || relative.Split(Path.DirectorySeparatorChar).Any(part => part is ".." or "." or ""))
                throw new InvalidDataException($"Archive contains an unsafe path: {entry.FullName}");
            var destination = Path.GetFullPath(Path.Combine(target, relative));
            var prefix = target.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            if (!destination.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Archive entry escaped its target directory: {entry.FullName}");
            Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
            var temporary = destination + ".installing";
            await using (var input = entry.Open())
            await using (var output = new FileStream(temporary, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan))
                await input.CopyToAsync(output, cancellationToken);
            File.Move(temporary, destination, true);
            records.Add(new InstalledFile(destination, await HashFileAsync(destination, cancellationToken)));
            var current = completedBefore + Math.Min(asset.SizeBytes, new FileInfo(payloadPath).Length);
            progress.Report(new InstallProgress("Installing", asset.Id, current, total, Percent(current, total), Remaining(current, total, timer.Elapsed)));
        }
        if (records.Count == 0)
            throw new InvalidDataException($"Archive has no files: {asset.Id}");
        return new InstalledAsset(asset.Id, asset.Sha256.ToLowerInvariant(), records.ToArray());
    }

    private string ResolveTarget(AssetDefinition asset)
    {
        var root = asset.Kind == "model" ? _dataRoot : _installRoot;
        var relative = asset.TargetPath.Replace('/', Path.DirectorySeparatorChar).Replace('\\', Path.DirectorySeparatorChar);
        var full = Path.GetFullPath(Path.Combine(root, relative));
        var prefix = root.TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
        if (!full.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"Asset target escapes its root: {asset.Id}");
        if (asset.ArchiveFormat == "file")
            return full;
        return full;
    }

    private static async Task<bool> IsFilePinnedAsync(string path, AssetDefinition asset, CancellationToken cancellationToken)
    {
        if (!File.Exists(path))
            return false;
        var info = new FileInfo(path);
        return info.Length == asset.SizeBytes && string.Equals(await HashFileAsync(path, cancellationToken), asset.Sha256, StringComparison.OrdinalIgnoreCase);
    }

    private static async Task VerifyFileAsync(string path, AssetDefinition asset, CancellationToken cancellationToken)
    {
        if (!await IsFilePinnedAsync(path, asset, cancellationToken))
            throw new InvalidDataException($"Offline payload failed size or SHA-256 verification: {asset.Id}");
    }

    private async Task SaveStateAsync(BootstrapState state, CancellationToken cancellationToken)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(_statePath)!);
        var temporary = _statePath + ".new";
        await File.WriteAllTextAsync(temporary, JsonSerializer.Serialize(state, StateJson), cancellationToken);
        File.Move(temporary, _statePath, true);
    }

    private BootstrapState ReadState()
    {
        try
        {
            return File.Exists(_statePath)
                ? JsonSerializer.Deserialize<BootstrapState>(File.ReadAllText(_statePath)) ?? new BootstrapState()
                : new BootstrapState();
        }
        catch (JsonException)
        {
            return new BootstrapState();
        }
    }

    private void EnableEmbeddedSitePackages()
    {
        var pth = Path.Combine(_installRoot, "runtime", "python312", "python312._pth");
        if (!File.Exists(pth))
            return;
        var lines = File.ReadAllLines(pth).ToList();
        if (!lines.Any(line => line.Trim().Equals("Lib\\site-packages", StringComparison.OrdinalIgnoreCase)))
            lines.Add("Lib\\site-packages");
        for (var index = 0; index < lines.Count; index++)
            if (lines[index].TrimStart().Equals("#import site", StringComparison.OrdinalIgnoreCase))
                lines[index] = "import site";
        File.WriteAllLines(pth, lines);
    }

    private static async Task<string> HashFileAsync(string path, CancellationToken cancellationToken)
    {
        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.Asynchronous | FileOptions.SequentialScan);
        var digest = await SHA256.HashDataAsync(stream, cancellationToken);
        return Convert.ToHexString(digest).ToLowerInvariant();
    }

    private static double Percent(long done, long total) => total <= 0 ? 0 : Math.Clamp(done * 100d / total, 0, 100);

    private static TimeSpan? Remaining(long done, long total, TimeSpan elapsed)
    {
        if (done <= 0 || total <= done || elapsed <= TimeSpan.Zero)
            return null;
        var bytesPerSecond = done / elapsed.TotalSeconds;
        return bytesPerSecond <= 0 ? null : TimeSpan.FromSeconds((total - done) / bytesPerSecond);
    }

    private sealed class BootstrapState
    {
        public int SchemaVersion { get; set; } = 1;
        public Dictionary<string, InstalledAsset> Assets { get; set; } = new(StringComparer.OrdinalIgnoreCase);
    }

    private sealed record InstalledAsset(string Id, string Sha256, InstalledFile[] Files);
    private sealed record InstalledFile(string Path, string Sha256);
}
