using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Win32;

namespace Nirmal.Bootstrapper;

public sealed class PreflightChecker
{
    private const string WebView2ClientId = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}";
    private const int DxgiAdapterFlagSoftware = 2;

    public async Task<PreflightReport> CheckAsync(string installPath, long requiredBytes, CancellationToken cancellationToken)
    {
        string gpuName = "Not detected";
        string driverVersion = "Unknown";
        string driverMode = "Unknown";
        string? error = null;

        try
        {
            var output = await RunProcessAsync("nvidia-smi", ["--query-gpu=name,driver_version,driver_model.current,memory.total", "--format=csv,noheader,nounits"], cancellationToken);
            var line = output.Split(["\r\n", "\n"], StringSplitOptions.RemoveEmptyEntries).FirstOrDefault()?.Trim();
            var fields = line?.Split(',', StringSplitOptions.TrimEntries);
            if (fields is { Length: >= 4 })
            {
                gpuName = fields[0];
                driverVersion = fields[1];
                driverMode = fields[2];
                if (!gpuName.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase))
                    error = "No NVIDIA GPU was reported by nvidia-smi.";
                else if (!driverMode.Equals("WDDM", StringComparison.OrdinalIgnoreCase))
                    error = $"NVIDIA display driver must be in WDDM mode; detected {driverMode}.";
            }
            else
            {
                error = "nvidia-smi did not return a complete GPU, driver, and WDDM report.";
            }
        }
        catch (Exception ex) when (ex is Win32Exception or InvalidOperationException or TimeoutException)
        {
            var adapters = TryReadDxgiAdapters();
            gpuName = adapters.FirstOrDefault(name => name.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase)) ?? "Not detected";
            error = adapters.Count == 0
                ? "NVIDIA GPU detection failed through nvidia-smi and DXGI."
                : "DXGI found an NVIDIA GPU, but driver version and WDDM/TCC mode could not be verified with nvidia-smi.";
        }

        var (webView2Installed, webView2Version) = ReadWebView2Runtime();
        var root = Path.GetPathRoot(Path.GetFullPath(installPath)) ?? throw new InvalidOperationException("Could not resolve the install drive.");
        var availableBytes = new DriveInfo(root).AvailableFreeSpace;
        if (error is null && availableBytes < requiredBytes)
            error = $"The target drive has {availableBytes / 1024 / 1024:N0} MiB free; {requiredBytes / 1024 / 1024:N0} MiB is required.";
        if (error is null && !webView2Installed)
            error = "Microsoft Edge WebView2 Evergreen Runtime is missing. Install it before starting Nirmal Studio.";

        return new PreflightReport(gpuName, driverVersion, driverMode, webView2Installed, webView2Version, availableBytes, requiredBytes, error);
    }

    private static async Task<string> RunProcessAsync(string fileName, IReadOnlyList<string> arguments, CancellationToken cancellationToken)
    {
        using var process = new Process
        {
            StartInfo = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = string.Join(' ', arguments.Select(QuoteArgument)),
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            }
        };
        process.Start();
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(10));
        var stdout = process.StandardOutput.ReadToEndAsync(timeout.Token);
        var stderr = process.StandardError.ReadToEndAsync(timeout.Token);
        try
        {
            await process.WaitForExitAsync(timeout.Token);
        }
        catch
        {
            try
            {
                if (!process.HasExited)
                    process.Kill(entireProcessTree: true);
            }
            catch (InvalidOperationException)
            {
                // The process exited between the state check and Kill.
            }
            throw;
        }
        if (process.ExitCode != 0)
            throw new InvalidOperationException(await stderr);
        return await stdout;
    }

    private static string QuoteArgument(string value) => "\"" + value.Replace("\"", "\\\"") + "\"";

    private static (bool Installed, string? Version) ReadWebView2Runtime()
    {
        foreach (var hive in new[] { RegistryHive.CurrentUser, RegistryHive.LocalMachine })
        foreach (var view in new[] { RegistryView.Registry64, RegistryView.Registry32 })
        {
            try
            {
                using var baseKey = RegistryKey.OpenBaseKey(hive, view);
                using var key = baseKey.OpenSubKey($@"SOFTWARE\Microsoft\EdgeUpdate\Clients\{WebView2ClientId}");
                var version = key?.GetValue("pv") as string;
                if (!string.IsNullOrWhiteSpace(version) && version != "0.0.0.0")
                    return (true, version);
            }
            catch (UnauthorizedAccessException)
            {
                // A user install may not be able to inspect the machine-wide key.
            }
        }
        return (false, null);
    }

    private static IReadOnlyList<string> TryReadDxgiAdapters()
    {
        var names = new List<string>();
        IDXGIFactory1? factory = null;
        try
        {
            var iid = typeof(IDXGIFactory1).GUID;
            if (CreateDXGIFactory1(ref iid, out var pointer) < 0)
                return names;
            factory = (IDXGIFactory1)Marshal.GetObjectForIUnknown(pointer);
            Marshal.Release(pointer);
            for (uint index = 0; factory.EnumAdapters1(index, out var adapter) >= 0; index++)
            {
                try
                {
                    if (adapter.GetDesc1(out var description) >= 0 && (description.Flags & DxgiAdapterFlagSoftware) == 0)
                        names.Add(description.Description.TrimEnd('\0'));
                }
                finally
                {
                    Marshal.ReleaseComObject(adapter);
                }
            }
        }
        catch (COMException)
        {
            return names;
        }
        finally
        {
            if (factory is not null)
                Marshal.ReleaseComObject(factory);
        }
        return names;
    }

    [DllImport("dxgi.dll", ExactSpelling = true)]
    private static extern int CreateDXGIFactory1(ref Guid riid, out nint factory);

    [ComImport]
    [Guid("770AAE78-F26F-4DBA-A829-253C83D1B387")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDXGIFactory1
    {
        [PreserveSig] int SetPrivateData();
        [PreserveSig] int SetPrivateDataInterface();
        [PreserveSig] int GetPrivateData();
        [PreserveSig] int GetParent();
        [PreserveSig] int EnumAdapters(uint index, out IDXGIAdapter adapter);
        [PreserveSig] int MakeWindowAssociation();
        [PreserveSig] int GetWindowAssociation();
        [PreserveSig] int CreateSwapChain();
        [PreserveSig] int CreateSoftwareAdapter();
        [PreserveSig] int EnumAdapters1(uint index, out IDXGIAdapter1 adapter);
        [PreserveSig] bool IsCurrent();
    }

    [ComImport]
    [Guid("2411E7E1-12AC-4CCF-BD14-9798E8534DC0")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDXGIAdapter
    {
        [PreserveSig] int SetPrivateData();
        [PreserveSig] int SetPrivateDataInterface();
        [PreserveSig] int GetPrivateData();
        [PreserveSig] int GetParent();
        [PreserveSig] int CheckInterfaceSupport();
        [PreserveSig] int GetDesc(out DxgiAdapterDescription description);
    }

    [ComImport]
    [Guid("29038F61-3839-4626-91FD-086879011A05")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDXGIAdapter1 : IDXGIAdapter
    {
        [PreserveSig] int GetDesc1(out DxgiAdapterDescription description);
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct DxgiAdapterDescription
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)] public string Description;
        public uint VendorId;
        public uint DeviceId;
        public uint SubsystemId;
        public uint Revision;
        public nuint DedicatedVideoMemory;
        public nuint DedicatedSystemMemory;
        public nuint SharedSystemMemory;
        public long AdapterLuid;
        public uint Flags;
    }
}
