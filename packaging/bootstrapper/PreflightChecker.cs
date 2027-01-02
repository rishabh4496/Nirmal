using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using Microsoft.Win32;

namespace Nirmal.Bootstrapper
{
    internal sealed class Hardware
    {
        public string Name, Mode, Driver;
        public int MiB;
        public bool Nvidia { get { return Name != null; } }
        public bool Wddm { get { return String.Equals(Mode, "WDDM", StringComparison.OrdinalIgnoreCase); } }
        public bool Pro { get { return MiB >= 12000; } }
        public string Banner
        {
            get
            {
                if (!Nvidia) return "No NVIDIA GPU  ·  Diagnostic CPU mode only";
                return Name + (MiB == 0 ? "  ·  VRAM unknown" : "  ·  " + (MiB / 1024.0).ToString("0.0", CultureInfo.InvariantCulture) + " GB VRAM")
                    + (Wddm && MiB < 5900 ? "  ·  Below the 6 GB profile" : Wddm ? "  ·  " +
                        (Pro ? "Pro Studio" : "Starter Fast") + " recommended" : "  ·  Check WDDM driver");
            }
        }
    }

    internal static class PreflightChecker
    {
        const int DxgiAdapterFlagSoftware = 2;
        internal static Hardware Parse(string csv)
        {
            Hardware best = new Hardware();
            foreach (string line in csv.Split('\n'))
            {
                string[] f = line.Split(',').Select(x => x.Trim()).ToArray();
                int mib;
                if (f.Length != 4 || f[0].IndexOf("NVIDIA", StringComparison.OrdinalIgnoreCase) < 0 ||
                    !Int32.TryParse(f[1], out mib) || mib < 1) continue;
                Hardware candidate = new Hardware { Name = f[0], MiB = mib, Driver = f[2], Mode = f[3] };
                if (!best.Nvidia || (candidate.Wddm && !best.Wddm) || (candidate.Wddm == best.Wddm && mib > best.MiB)) best = candidate;
            }
            return best;
        }

        internal static Hardware Detect(CancellationToken token)
        {
            try
            {
                var result = ProcessRunner.RunAsync(Path.Combine(Environment.SystemDirectory, "nvidia-smi.exe"),
                    new[] { "--query-gpu=name,memory.total,driver_version,driver_model.current", "--format=csv,noheader,nounits" },
                    Environment.SystemDirectory, null, null, null, token, 6000).GetAwaiter().GetResult();
                Hardware gpu = Parse(result.StandardOutput);
                if (result.ExitCode == 0 && gpu.Nvidia) return gpu;
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception) { /* Fall back to the local hardware inventory. */ }
            var adapters = TryReadDxgiAdapters();
            try
            {
                dynamic wmi = Activator.CreateInstance(Type.GetTypeFromProgID("WbemScripting.SWbemLocator"));
                foreach (dynamic card in wmi.ConnectServer(".", @"root\cimv2").ExecQuery(
                    "SELECT Name, AdapterRAM, DriverVersion FROM Win32_VideoController WHERE Name LIKE '%NVIDIA%'"))
                {
                    // AdapterRAM is a uint32 and wraps on modern cards. Never infer 6/12 GB from it.
                    string name = (string)card.Name;
                    var match = adapters.FirstOrDefault(a => a.Name == name) ?? new Hardware { Name = name };
                    match.Driver = (string)card.DriverVersion;
                    return match;
                }
            }
            catch (Exception) { /* DXGI still works on machines without WMI. */ }
            return adapters.Where(a => a.Nvidia && a.Name.Contains("NVIDIA")).OrderByDescending(a => a.MiB).FirstOrDefault() ?? new Hardware();
        }

        internal static bool WebView2()
        {
            foreach (var hive in new[] { RegistryHive.CurrentUser, RegistryHive.LocalMachine })
            foreach (var view in new[] { RegistryView.Registry64, RegistryView.Registry32 })
            {
                using (var root = RegistryKey.OpenBaseKey(hive, view))
                using (var key = root.OpenSubKey(@"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"))
                {
                    string version = key == null ? null : key.GetValue("pv") as string;
                    if (!String.IsNullOrWhiteSpace(version) && version != "0.0.0.0") return true;
                }
            }
            return false;
        }

        internal static long Free(string root) { return new DriveInfo(root).AvailableFreeSpace; }

        private static IReadOnlyList<Hardware> TryReadDxgiAdapters()
        {
            var names = new List<Hardware>();
            IDXGIFactory1 factory = null;
            try
            {
                var iid = typeof(IDXGIFactory1).GUID;
                IntPtr pointer;
                IDXGIAdapter1 adapter;
                DxgiAdapterDescription description;
                if (CreateDXGIFactory1(ref iid, out pointer) < 0)
                    return names;
                factory = (IDXGIFactory1)Marshal.GetObjectForIUnknown(pointer);
                Marshal.Release(pointer);
                for (uint index = 0; factory.EnumAdapters1(index, out adapter) >= 0; index++)
                {
                    try
                    {
                        if (adapter.GetDesc1(out description) >= 0 && (description.Flags & DxgiAdapterFlagSoftware) == 0)
                            names.Add(new Hardware { Name = description.Description.TrimEnd('\0'),
                                MiB = (int)(description.DedicatedVideoMemory.ToUInt64() / 1048576) });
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
                if (factory != null)
                    Marshal.ReleaseComObject(factory);
            }
            return names;
        }

        [DllImport("dxgi.dll", ExactSpelling = true)]
        private static extern int CreateDXGIFactory1(ref Guid riid, out IntPtr factory);

        [ComImport]
        [Guid("770AAE78-F26F-4DBA-A829-253C83D1B387")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IDXGIFactory1
        {
            [PreserveSig] int SetPrivateData();
            [PreserveSig] int SetPrivateDataInterface();
            [PreserveSig] int GetPrivateData();
            [PreserveSig] int GetParent();
            [PreserveSig] int EnumAdapters(uint index, out IntPtr adapter);
            [PreserveSig] int MakeWindowAssociation();
            [PreserveSig] int GetWindowAssociation();
            [PreserveSig] int CreateSwapChain();
            [PreserveSig] int CreateSoftwareAdapter();
            [PreserveSig] int EnumAdapters1(uint index, out IDXGIAdapter1 adapter);
            [PreserveSig] bool IsCurrent();
        }

        [ComImport]
        [Guid("29038F61-3839-4626-91FD-086879011A05")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IDXGIAdapter1
        {
            [PreserveSig] int SetPrivateData();
            [PreserveSig] int SetPrivateDataInterface();
            [PreserveSig] int GetPrivateData();
            [PreserveSig] int GetParent();
            [PreserveSig] int CheckInterfaceSupport();
            [PreserveSig] int GetDesc(out DxgiAdapterDescription description);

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
            public UIntPtr DedicatedVideoMemory;
            public UIntPtr DedicatedSystemMemory;
            public UIntPtr SharedSystemMemory;
            public long AdapterLuid;
            public uint Flags;
        }
    }
}
