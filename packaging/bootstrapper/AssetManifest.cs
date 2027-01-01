using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nirmal.Bootstrapper;

public sealed class AssetManifest
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = false,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
    };

    [JsonRequired]
    [JsonPropertyName("schema_version")]
    public int SchemaVersion { get; init; }

    [JsonRequired]
    [JsonPropertyName("platform")]
    public string Platform { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("minimum_free_bytes")]
    public long MinimumFreeBytes { get; init; }

    [JsonRequired]
    [JsonPropertyName("assets")]
    public AssetDefinition[] Assets { get; init; } = [];

    public static AssetCatalog LoadCatalog(string directory)
    {
        var runtime = Load(Path.Combine(directory, "runtime-assets.json"), "runtime");
        var models = Load(Path.Combine(directory, "model-assets.json"), "model");
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var asset in runtime.Assets.Concat(models.Assets))
        {
            if (!ids.Add(asset.Id))
                throw new InvalidDataException($"Asset ID is duplicated: {asset.Id}");
        }

        return new AssetCatalog(
            runtime.Assets.Concat(models.Assets).ToArray(),
            checked(runtime.MinimumFreeBytes + models.MinimumFreeBytes));
    }

    public static AssetManifest Load(string path, string expectedKind)
    {
        var manifest = JsonSerializer.Deserialize<AssetManifest>(File.ReadAllText(path), JsonOptions)
            ?? throw new InvalidDataException($"Manifest is empty: {path}");
        if (manifest.SchemaVersion != 1 || manifest.Platform != "windows-x64")
            throw new InvalidDataException($"Unsupported asset manifest header: {path}");
        if (manifest.MinimumFreeBytes <= 0 || manifest.Assets.Length == 0)
            throw new InvalidDataException($"Manifest has no usable assets: {path}");

        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var asset in manifest.Assets)
        {
            if (string.IsNullOrWhiteSpace(asset.Id) || !ids.Add(asset.Id))
                throw new InvalidDataException($"Manifest has an empty or duplicate asset ID: {path}");
            if (!string.Equals(asset.Kind, expectedKind, StringComparison.Ordinal))
                throw new InvalidDataException($"Asset {asset.Id} has the wrong kind.");
            if (asset.SizeBytes <= 0 || asset.Sha256.Length != 64 || asset.Sha256.Any(c => !Uri.IsHexDigit(c)))
                throw new InvalidDataException($"Asset {asset.Id} does not have a size and pinned SHA-256.");
            if (!Uri.TryCreate(asset.Url, UriKind.Absolute, out var uri) || uri.Scheme != Uri.UriSchemeHttps || !string.IsNullOrEmpty(uri.UserInfo))
                throw new InvalidDataException($"Asset {asset.Id} must use a credential-free HTTPS URL.");
            if (string.IsNullOrWhiteSpace(asset.FileName) || asset.FileName != Path.GetFileName(asset.FileName))
                throw new InvalidDataException($"Asset {asset.Id} has an unsafe file name.");
            if (!IsSafeRelativePath(asset.TargetPath))
                throw new InvalidDataException($"Asset {asset.Id} has an unsafe target path.");
            if (asset.ArchiveFormat is not ("zip" or "wheel" or "file"))
                throw new InvalidDataException($"Asset {asset.Id} has an unsupported archive format.");
            if (asset.RequiresAcceptance &&
                (string.IsNullOrWhiteSpace(asset.LicenseName) || !Uri.TryCreate(asset.LicenseUrl, UriKind.Absolute, out var licenseUri) || licenseUri.Scheme != Uri.UriSchemeHttps))
                throw new InvalidDataException($"Asset {asset.Id} requires a license name and HTTPS license URL.");
        }
        return manifest;
    }

    private static bool IsSafeRelativePath(string value)
    {
        if (string.IsNullOrWhiteSpace(value) || Path.IsPathRooted(value) || value.Contains(':'))
            return false;
        var segments = value.Replace('\\', '/').Split('/');
        return segments.All(segment => segment.Length > 0 && segment is not ("." or ".."));
    }
}

public sealed record AssetCatalog(AssetDefinition[] Assets, long MinimumFreeBytes);

public sealed class AssetDefinition
{
    [JsonRequired]
    [JsonPropertyName("id")]
    public string Id { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("kind")]
    public string Kind { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("version")]
    public string Version { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("file_name")]
    public string FileName { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("url")]
    public string Url { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("sha256")]
    public string Sha256 { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("size_bytes")]
    public long SizeBytes { get; init; }

    [JsonRequired]
    [JsonPropertyName("target_path")]
    public string TargetPath { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("archive_format")]
    public string ArchiveFormat { get; init; } = "";

    [JsonRequired]
    [JsonPropertyName("required")]
    public bool Required { get; init; }

    [JsonRequired]
    [JsonPropertyName("requires_acceptance")]
    public bool RequiresAcceptance { get; init; }

    [JsonPropertyName("license_name")]
    public string? LicenseName { get; init; }

    [JsonPropertyName("license_url")]
    public string? LicenseUrl { get; init; }

    [JsonPropertyName("model_id")]
    public string? ModelId { get; init; }
}

public enum InstallMode
{
    Auto,
    Online,
    Offline,
    Patch
}

public sealed record InstallProgress(string Stage, string AssetId, long CompletedBytes, long TotalBytes, double Percent, TimeSpan? Eta);

public sealed record PreflightReport(
    string GpuName,
    string DriverVersion,
    string DriverMode,
    bool WebView2Installed,
    string? WebView2Version,
    long AvailableBytes,
    long RequiredBytes,
    string? Error)
{
    public bool IsReady => Error is null && DriverMode.Equals("WDDM", StringComparison.OrdinalIgnoreCase) && AvailableBytes >= RequiredBytes;
}
